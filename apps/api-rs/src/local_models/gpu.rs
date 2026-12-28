//! Reads what the tools on the machine say about its GPUs. Parsing only; the calls are
//! made in `engine`.

pub const MIB: u64 = 1024 * 1024;

/// A device models can be put on, under the name the engine uses for it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Gpu {
    /// `CUDA0`, `Vulkan0`, `ROCm0`, `MTL0`, ... (`CPU` when there is no GPU).
    pub name: String,
    pub label: String,
    pub total: u64,
    pub free: u64,
}

impl Gpu {
    pub fn is_cuda(&self) -> bool {
        self.name.starts_with("CUDA")
    }
    pub fn is_cpu(&self) -> bool {
        self.name == "CPU"
    }
}

/// `llama-server --list-devices`: `  CUDA0: NVIDIA GeForce RTX 3090 (24576 MiB, 23819 MiB free)`.
/// Devices without memory of their own (BLAS) and software renderers are left out, and a
/// card that shows up both as CUDA and as Vulkan counts once.
pub fn parse_list_devices(out: &str) -> Vec<Gpu> {
    let mut found: Vec<Gpu> = Vec::new();
    for line in out.lines() {
        let line = line.trim();
        let Some((name, rest)) = line.split_once(": ") else { continue };
        if name.is_empty() || name.contains(char::is_whitespace) {
            continue;
        }
        let Some(open) = rest.rfind(" (") else { continue };
        let Some(memory) = rest[open + 2..].strip_suffix(" free)") else { continue };
        let mut sizes = memory.split(", ").map(|p| p.trim().strip_suffix(" MiB").and_then(|n| n.trim().parse::<u64>().ok()));
        let (Some(Some(total)), Some(Some(free))) = (sizes.next(), sizes.next()) else { continue };
        let label = rest[..open].trim().to_string();
        if total == 0 || label.to_lowercase().contains("llvmpipe") {
            continue;
        }
        found.push(Gpu { name: name.to_string(), label, total: total * MIB, free: free.min(total) * MIB });
    }
    if found.iter().any(Gpu::is_cuda) {
        found.retain(|g| !g.name.starts_with("Vulkan"));
    }
    found
}

/// One line of `nvidia-smi --query-gpu=memory.total,memory.free,driver_version --format=csv,noheader,nounits`.
#[derive(Debug, Clone, PartialEq)]
pub struct Nvidia {
    pub total: u64,
    pub free: u64,
    pub driver: u32,
}

/// All lines, in the order of the cards on the bus; `None` when a card doesn't say.
pub fn parse_nvidia_smi(out: &str) -> Option<Vec<Nvidia>> {
    let mut cards = Vec::new();
    for line in out.lines().filter(|l| !l.trim().is_empty()) {
        let mut parts = line.split(',').map(str::trim);
        let total = parts.next()?.parse::<u64>().ok()?;
        let free = parts.next()?.parse::<u64>().ok()?;
        let driver = parts.next()?.split('.').next()?.parse::<u32>().ok()?;
        cards.push(Nvidia { total: total * MIB, free: free * MIB, driver });
    }
    (!cards.is_empty()).then_some(cards)
}

/// The number in a `/proc/meminfo` line such as `MemAvailable:   12345 kB`, in bytes.
pub fn meminfo(text: &str, key: &str) -> Option<u64> {
    let rest = text.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix(':'))?;
    rest.trim().strip_suffix("kB")?.trim().parse::<u64>().ok().map(|kb| kb * 1024)
}

/// What a line of the engine's log says it put on a device:
/// `load_tensors:        CUDA0 model buffer size =  4403.49 MiB` -> (`CUDA0`, bytes).
pub fn parse_buffer_line(line: &str) -> Option<(String, u64)> {
    let (left, right) = line.split_once(" buffer size")?;
    let mib: f64 = right.trim_start().strip_prefix('=')?.trim_start().split(' ').next()?.parse().ok()?;
    if !(0.0..1e9).contains(&mib) {
        return None;
    }
    // "... <function>:  <device>  <kind of buffer>"
    let device = left.rsplit(": ").next()?.split_whitespace().next()?;
    Some((device.to_string(), (mib * MIB as f64) as u64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn devices() {
        let out = "ggml_cuda_init: found 2 CUDA devices\nAvailable devices:\n  CUDA0: NVIDIA GeForce RTX 3090 (24576 MiB, 23819 MiB free)\n  CUDA1: NVIDIA GeForce RTX 3060 (12GB) (12288 MiB, 12000 MiB free)\n  Vulkan0: NVIDIA GeForce RTX 3090 (24576 MiB, 23819 MiB free)\n  BLAS: OpenBLAS (0 MiB, 0 MiB free)\n";
        let g = parse_list_devices(out);
        assert_eq!(g.iter().map(|g| g.name.as_str()).collect::<Vec<_>>(), ["CUDA0", "CUDA1"]);
        assert_eq!((g[1].label.as_str(), g[1].total, g[1].free), ("NVIDIA GeForce RTX 3060 (12GB)", 12288 * MIB, 12000 * MIB));
        let mac = parse_list_devices("Available devices:\n  MTL0: Apple M2 (10922 MiB, 10900 MiB free)\n  BLAS: Accelerate (0 MiB, 0 MiB free)\n");
        assert_eq!((mac.len(), mac[0].name.as_str()), (1, "MTL0"));
        assert!(parse_list_devices("Available devices:\n  (none)\n").is_empty());
        assert!(parse_list_devices("  Vulkan0: llvmpipe (LLVM 17.0.6, 256 bits) (15990 MiB, 15990 MiB free)").is_empty());
        assert!(parse_list_devices("error: something (1 MiB\nx: y (a MiB, b MiB free)").is_empty());
    }

    #[test]
    fn nvidia() {
        let v = parse_nvidia_smi("24576, 23819, 570.86.10\n12288, 11000, 570.86.10\n").unwrap();
        assert_eq!(v, vec![Nvidia { total: 24576 * MIB, free: 23819 * MIB, driver: 570 }, Nvidia { total: 12288 * MIB, free: 11000 * MIB, driver: 570 }]);
        assert_eq!(parse_nvidia_smi("[N/A], [N/A], 570.1"), None);
        assert_eq!(parse_nvidia_smi(""), None);
    }

    #[test]
    fn memory() {
        let t = "MemTotal:       16384000 kB\nMemFree:         1 kB\nMemAvailable:    8192000 kB\n";
        assert_eq!(meminfo(t, "MemAvailable"), Some(8192000 * 1024));
        assert_eq!(meminfo(t, "Mem"), None);
    }

    #[test]
    fn buffers() {
        assert_eq!(parse_buffer_line("load_tensors:        CUDA0 model buffer size =  4403.50 MiB"), Some(("CUDA0".into(), (4403.5 * MIB as f64) as u64)));
        assert_eq!(parse_buffer_line("0.01.234.567 I llama_kv_cache:      CUDA0 KV buffer size =   896.00 MiB"), Some(("CUDA0".into(), 896 * MIB)));
        assert_eq!(parse_buffer_line("sched_reserve:  CUDA_Host compute buffer size =    16.01 MiB").unwrap().0, "CUDA_Host");
        assert_eq!(parse_buffer_line("buffer size is unknown"), None);
        assert_eq!(parse_buffer_line("x: CPU_Mapped model buffer size = lots MiB"), None);
    }
}
