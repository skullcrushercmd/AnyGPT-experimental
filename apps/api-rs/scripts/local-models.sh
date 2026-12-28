#!/usr/bin/env bash
# Local models on this machine's GPU.
#
#   local-models.sh pull MODEL       get a model and everything it needs, for AnyGPT to serve
#   local-models.sh search WORDS     look for models (--kind text|image|video|speech|transcription)
#   local-models.sh list             show what was pulled
#   local-models.sh remove NAME      delete a model that was pulled
#   local-models.sh check            show the GPU and the models that were found
#   local-models.sh test [models]    measure how fast AnyGPT switches between models
#   local-models.sh install          get llama-server (llama.cpp) for this GPU
#
# MODEL is a name from `search` (z-image-turbo, whisper-large-v3-turbo, kokoro), any GGUF
# repository of Hugging Face (unsloth/Qwen3-8B-GGUF, or with a version: ...:Q5_K_M), a
# link to one, or a name of Ollama's library (llama3.2:3b). `pull --plan MODEL` only says
# what it would download. A model whose owner asks for it needs your Hugging Face token,
# as HF_TOKEN in apps/api/.env.
#
# `test` installs llama-server when it is missing, builds AnyGPT, and measures with two
# of your models (the two smallest, unless you name them). With fewer than two on the
# machine it downloads two small ones first (1.2 GB). Everything it gets goes into
# apps/api/.control-plane/local-models; deleting that folder undoes it.
#
# LLAMA_BUILD picks another build of llama.cpp, such as `vulkan` or `cuda-13.5`.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rust="$(dirname "$here")"
api="$(cd "$rust/../api" && pwd)"
state="${LOCAL_MODELS_STATE_DIR:-$api/.control-plane/local-models}"
releases="https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=30"

say() { printf '%s\n' "$*"; }
fail() { printf '%s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || fail "$1 is needed. $2"; }

work=""
trap '[ -z "$work" ] || rm -rf -- "$work"' EXIT

# The builds to try, best first, as they stand in the file names of the releases.
builds() {
    if [ -n "${LLAMA_BUILD:-}" ]; then
        say "$LLAMA_BUILD"
        return
    fi
    case "$(uname -s)-$(uname -m)" in
        Darwin-arm64) say macos-arm64 ;;
        Darwin-*) say macos-x64 ;;
        Linux-x86_64)
            local driver=0
            if command -v nvidia-smi >/dev/null 2>&1; then
                driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | cut -d . -f 1)"
                case "$driver" in '' | *[!0-9]*) driver=0 ;; esac
            fi
            if [ "$driver" -ge 570 ]; then
                say cuda-12
            elif [ "$driver" -gt 0 ]; then
                say "The NVIDIA driver is version $driver. From 570 on models run faster and switch much faster; using Vulkan for now." >&2
            fi
            if [ -e /dev/dri ] || [ "$driver" -gt 0 ]; then say vulkan; fi
            say cpu
            ;;
        Linux-aarch64) say cpu ;;
        *) fail "There is no ready-made llama-server for $(uname -s) $(uname -m). Build llama.cpp and set LOCAL_MODELS_LLAMA_SERVER." ;;
    esac
}

# Prints "<address> <sha256>" of the newest file whose name fits.
asset() {
    awk -v name="$1" '
        /"digest":/ { split($0, d, "\""); digest = d[4] }
        /"browser_download_url":/ {
            split($0, u, "\"")
            n = split(u[4], p, "/")
            if (p[n] ~ name) { sub(/^sha256:/, "", digest); print u[4], digest; exit }
            digest = ""
        }' "$work/releases.json"
}

download() { # address, sha256, file
    say "Getting ${1##*/} ..."
    # Under another name until it is whole, so a stopped download isn't taken for a file.
    curl -fL --retry 3 --progress-bar -o "$3.part" "$1"
    if [ -n "$2" ]; then
        local got
        if command -v sha256sum >/dev/null 2>&1; then got="$(sha256sum "$3.part" | cut -d ' ' -f 1)"; else got="$(shasum -a 256 "$3.part" | cut -d ' ' -f 1)"; fi
        [ "$got" = "$2" ] || fail "${1##*/} arrived damaged. Try again."
    fi
    mv -f "$3.part" "$3"
}

install() {
    need curl ""
    need tar ""
    work="$(mktemp -d)"
    # Without a token GitHub answers 60 times an hour, which is plenty for one machine.
    { [ -z "${GITHUB_TOKEN:-}" ] || printf 'header = "Authorization: Bearer %s"\n' "$GITHUB_TOKEN"; } |
        curl -fsSL --retry 3 --config - -H "Accept: application/vnd.github+json" -o "$work/releases.json" "$releases" ||
        fail "GitHub didn't answer. Try again in a while."
    local arch system main="" build address sum
    case "$(uname -m)" in arm64 | aarch64) arch=arm64 ;; *) arch=x64 ;; esac
    system=ubuntu
    for build in $(builds); do
        case "$build" in
            macos-*) main="-bin-$build[.]tar[.]gz$" ;;
            cpu) main="-bin-$system-$arch[.]tar[.]gz$" ;;
            cuda-*) main="^llama-.*-bin-$system-$build[0-9.]*-$arch[.]tar[.]gz$" ;;
            *) main="-bin-$system-$build[-0-9.]*-?$arch[.]tar[.]gz$" ;;
        esac
        read -r address sum <<<"$(asset "$main")" || true
        [ -n "${address:-}" ] || continue
        download "$address" "${sum:-}" "$work/main.tar.gz"
        mkdir -p "$work/files"
        tar -xzf "$work/main.tar.gz" -C "$work/files"
        local version="${build#cuda-}"
        if [ "$version" != "$build" ]; then
            # The CUDA libraries come in a file of their own, for the same version.
            version="$(sed -n 's/.*-cuda-\([0-9.]*\)-.*/\1/p' <<<"$address")"
            read -r address sum <<<"$(asset "^cudart-.*-$system-cuda-$version-$arch[.]tar[.]gz$")" || true
            [ -n "${address:-}" ] || fail "The CUDA libraries for llama.cpp weren't found in its releases."
            download "$address" "${sum:-}" "$work/cuda.tar.gz"
            mkdir -p "$work/cuda"
            tar -xzf "$work/cuda.tar.gz" -C "$work/cuda"
        fi
        local program
        program="$(find "$work/files" -name llama-server -type f | head -n 1)"
        [ -n "$program" ] || fail "There is no llama-server in the download."
        mkdir -p "$state"
        rm -rf -- "${state:?}/llama.cpp.new"
        mv "$(dirname "$program")" "$state/llama.cpp.new"
        if [ -d "$work/cuda" ]; then
            find "$work/cuda" -name 'lib*.so*' -exec cp -a {} "$state/llama.cpp.new/" \;
        fi
        rm -rf -- "${state:?}/llama.cpp"
        mv "$state/llama.cpp.new" "$state/llama.cpp"
        say "llama-server is in $state/llama.cpp:"
        LD_LIBRARY_PATH="$state/llama.cpp${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$state/llama.cpp/llama-server" --list-devices 2>&1 | tail -n 4
        return
    done
    fail "The releases of llama.cpp hold no build for this machine (looked for: $(builds | tr '\n' ' '))."
}

have_server() {
    [ -n "${LOCAL_MODELS_LLAMA_SERVER:-}" ] || [ -x "$state/llama.cpp/llama-server" ] || command -v llama-server >/dev/null 2>&1
}

build() {
    need cargo "Get Rust from https://rustup.rs first."
    say "Building AnyGPT ..."
    (cd "$rust" && cargo build --release --bin local_models --bin anygpt-api)
}

# The small program is enough to get models. Cargo sees by itself when nothing changed.
build_tool() {
    need cargo "Get Rust from https://rustup.rs first."
    [ -x "$rust/target/release/local_models" ] || say "Building AnyGPT's tool for local models (only the first time) ..." >&2
    (cd "$rust" && cargo build --release --quiet --bin local_models)
}

local_models() {
    (cd "$api" && LOCAL_MODELS_STATE_DIR="$state" "$rust/target/release/local_models" "$@")
}

small_models() {
    local folder="$state/test-models" base=https://huggingface.co
    mkdir -p "$folder"
    say "There are fewer than two models here, so two small ones are downloaded (1.2 GB)."
    [ -s "$folder/Qwen3-0.6B-Q4_K_M.gguf" ] || download "$base/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf" "" "$folder/Qwen3-0.6B-Q4_K_M.gguf"
    [ -s "$folder/Llama-3.2-1B-Instruct-Q4_K_M.gguf" ] || download "$base/unsloth/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf" "" "$folder/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
    export LOCAL_MODELS_DIRS="${LOCAL_MODELS_DIRS:+$LOCAL_MODELS_DIRS:}$folder"
}

case "${1:-}" in
    install) install ;;
    pull)
        # The programs for pictures and speech come with the first model that needs them.
        have_server || install
        build_tool
        local_models "$@"
        ;;
    search | list | remove)
        build_tool
        local_models "$@"
        ;;
    check)
        have_server || install
        build
        local_models check
        ;;
    test)
        shift
        have_server || install
        build
        if [ "$#" -eq 0 ] && [ "$(local_models check | grep -c '  chat$')" -lt 2 ]; then small_models; fi
        result="$state/test-$(date +%Y%m%d-%H%M%S)"
        local_models bench "$@" --json "$result.json" | tee "$result.txt"
        say ""
        say "Everything above is also in $result.txt."
        ;;
    *)
        sed -n '2,25s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"
        exit 2
        ;;
esac
