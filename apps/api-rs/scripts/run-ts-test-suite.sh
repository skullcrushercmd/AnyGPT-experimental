#!/usr/bin/env bash
# Run the original TypeScript API test suite (apps/api `bun run test`) against the Rust
# server binary instead of `server.bun.ts`.
#
# Mirrors apps/api/package.json `test` + dev/runTestServer.sh:
#   1. dev/cleanupTestPorts.sh
#   2. mock provider (dev/mockProvider.ts) on MOCK_PROVIDER_PORT (3101)
#   3. dev/testSetupCli.ts setup, then the API server on TEST_DEV_PORT (3100) with the
#      runTestServer.sh environment -- here: the Rust `anygpt-api` binary
#   4. wait for both ports, then test:run (dev/testApi.ts), test:sdk
#      (dev/testOpenAISdk.ts against /v1) and test:sdk:native (against /native/openai)
#   5. dev/testSetupCli.ts restore, stop everything
#
# Unlike `concurrently --success first`, every suite runs even when an earlier one
# fails, and a summary is printed. Exit status: 0 only when all suites passed.
#
# Env: ANYGPT_API_BIN (prebuilt binary; default: build target/release/anygpt-api),
#      CARGO_PROFILE (release|debug, default release), TEST_DEV_PORT, MOCK_PROVIDER_PORT,
#      SUITES (default "run sdk sdk-native").
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CRATE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
API_DIR="$(cd "${CRATE_DIR}/../api" && pwd)"
REPO_BUN="${API_DIR}/../../bun.sh"
BUN=(bash "${REPO_BUN}")
if [[ ! -f "${REPO_BUN}" ]]; then
  BUN=(bun)
fi

TEST_DEV_PORT="${TEST_DEV_PORT:-3100}"
MOCK_PROVIDER_PORT="${MOCK_PROVIDER_PORT:-3101}"
SUITES="${SUITES:-run sdk sdk-native}"
LOG_DIR="${LOG_DIR:-${CRATE_DIR}/target/ts-suite-logs}"
mkdir -p "${LOG_DIR}"

if [[ -z "${ANYGPT_API_BIN:-}" ]]; then
  profile="${CARGO_PROFILE:-release}"
  flag=()
  [[ "${profile}" == "release" ]] && flag=(--release)
  echo "[TS-SUITE] Building anygpt-api (${profile})..."
  (cd "${CRATE_DIR}" && cargo build "${flag[@]}" --bin anygpt-api) || exit 1
  target_dir="${CARGO_TARGET_DIR:-${CRATE_DIR}/target}"
  ANYGPT_API_BIN="${target_dir}/${profile}/anygpt-api"
fi
[[ -x "${ANYGPT_API_BIN}" ]] || { echo "[TS-SUITE] Binary not found: ${ANYGPT_API_BIN}" >&2; exit 1; }

cd "${API_DIR}"
export TEST_DEV_PORT MOCK_PROVIDER_PORT
bash ./dev/cleanupTestPorts.sh || true

pids=()
cleanup() {
  for pid in "${pids[@]:-}"; do
    [[ -n "${pid}" ]] && kill "${pid}" 2>/dev/null || true
  done
  sleep 1
  for pid in "${pids[@]:-}"; do
    [[ -n "${pid}" ]] && kill -9 "${pid}" 2>/dev/null || true
  done
  (export NODE_ENV="${NODE_ENV:-test}"; "${BUN[@]}" run ./dev/testSetupCli.ts restore >/dev/null 2>&1) || true
}
trap cleanup EXIT INT TERM

echo "[TS-SUITE] Starting mock provider on ${MOCK_PROVIDER_PORT} (log: ${LOG_DIR}/mock.log)"
(
  export NODE_ENV="${NODE_ENV:-test}" MOCK_PROVIDER_PORT
  exec "${BUN[@]}" run ./dev/mockProvider.ts
) >"${LOG_DIR}/mock.log" 2>&1 &
pids+=("$!")

echo "[TS-SUITE] Starting Rust API on ${TEST_DEV_PORT} (log: ${LOG_DIR}/api.log)"
(
  # dev/runTestServer.sh environment
  export NODE_ENV="${NODE_ENV:-test}"
  export DATA_SOURCE_PREFERENCE="${DATA_SOURCE_PREFERENCE:-filesystem}"
  export DATA_CACHE_TTL_MS="${DATA_CACHE_TTL_MS:-600000}"
  export ALLOW_MOCK_PROVIDERS="${ALLOW_MOCK_PROVIDERS:-1}"
  export API_PROVIDERS_FILE="${API_PROVIDERS_FILE:-.tmp/test-data/providers.json}"
  export API_KEYS_FILE="${API_KEYS_FILE:-.tmp/test-data/keys.json}"
  export API_MODELS_FILE="${API_MODELS_FILE:-.tmp/test-data/models.json}"
  export API_TIERS_FILE="${API_TIERS_FILE:-.test-data/tiers.json}"
  export PORT="${TEST_DEV_PORT}"
  export CLUSTER_WORKERS="${TEST_CLUSTER_WORKERS:-0}"
  export PORT_RETRY_COUNT="${TEST_PORT_RETRY_COUNT:-0}"
  export REDIS_URL="" REDIS_USERNAME="" REDIS_PASSWORD="" REDIS_TLS="false" REDIS_DB="0"
  export REDIS_STARTUP_WAIT="${REDIS_STARTUP_WAIT:-0}"
  export SKIP_ADMIN_KEY_SYNC="${SKIP_ADMIN_KEY_SYNC:-1}"
  export ANYGPT_RUNTIME_DIR="${ANYGPT_RUNTIME_DIR:-${API_DIR}/.tmp/test-runtime}"
  "${BUN[@]}" run ./dev/testSetupCli.ts setup || exit 1
  exec "${ANYGPT_API_BIN}"
) >"${LOG_DIR}/api.log" 2>&1 &
pids+=("$!")

wait_port() {
  local port="$1" deadline=$((SECONDS + 120))
  until (exec 3<>"/dev/tcp/127.0.0.1/${port}") 2>/dev/null; do
    if (( SECONDS > deadline )); then
      echo "[TS-SUITE] Timed out waiting for port ${port}" >&2
      return 1
    fi
    sleep 0.5
  done
}
wait_port "${MOCK_PROVIDER_PORT}" || { tail -50 "${LOG_DIR}/mock.log"; exit 1; }
wait_port "${TEST_DEV_PORT}" || { tail -80 "${LOG_DIR}/api.log"; exit 1; }

suite_env() {
  export NODE_ENV="${NODE_ENV:-test}"
  export TEST_SETUP_MODE="${TEST_SETUP_MODE:-external}"
  export API_PROVIDERS_FILE="${SUITE_PROVIDERS_FILE:-.test-data/providers.json}"
  export API_KEYS_FILE="${SUITE_KEYS_FILE:-.test-data/keys.json}"
  export API_MODELS_FILE="${SUITE_MODELS_FILE:-.test-data/models.json}"
  export API_TIERS_FILE="${SUITE_TIERS_FILE:-.test-data/tiers.json}"
}

declare -A results
overall=0
run_suite() {
  local name="$1" base="$2" script="$3"
  echo "[TS-SUITE] === ${name} (${script} against ${base}) ==="
  if (suite_env; export TEST_API_BASE_URL="${base}"; "${BUN[@]}" run "${script}") 2>&1 | tee "${LOG_DIR}/${name}.log"; then
    results[${name}]="PASS"
  else
    results[${name}]="FAIL"
    overall=1
  fi
}

for suite in ${SUITES}; do
  case "${suite}" in
    run) run_suite "test:run" "${TEST_API_BASE_URL:-http://localhost:${TEST_DEV_PORT}}" ./dev/testApi.ts ;;
    sdk) run_suite "test:sdk" "${TEST_API_BASE_URL:-http://localhost:${TEST_DEV_PORT}}" ./dev/testOpenAISdk.ts ;;
    sdk-native) run_suite "test:sdk:native" "${TEST_NATIVE_API_BASE_URL:-http://localhost:${TEST_DEV_PORT}/native/openai}" ./dev/testOpenAISdk.ts ;;
    *) echo "[TS-SUITE] Unknown suite: ${suite}" >&2; overall=1 ;;
  esac
done

echo "[TS-SUITE] ===== Summary (logs in ${LOG_DIR}) ====="
for k in "${!results[@]}"; do
  echo "  ${k}: ${results[$k]}"
done
exit "${overall}"
