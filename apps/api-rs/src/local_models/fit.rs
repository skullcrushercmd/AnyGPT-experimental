//! How much memory a model needs, and how much context it can have on this machine.

use super::plan::Want;
use super::store::Kind;

pub const MIB: u64 = 1024 * 1024;
/// What a model takes beside its weights and its context: working memory, and what the
/// GPU driver keeps per program.
const OVERHEAD: u64 = 700 * MIB;
/// The smallest context worth running a model with.
const SMALLEST: u64 = 4096;
/// The context of a model that runs partly on the CPU, where each token costs speed.
const SHARED_CONTEXT: u64 = 8192;

/// What a model costs.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Cost {
    /// Weights, with a projector for images if it has one.
    pub weights: u64,
    pub cache_per_token: u64,
    /// Layers that only look back `window` tokens: their cache stops growing.
    pub window_per_token: u64,
    pub window: u64,
    /// The context it was trained for (0 = not known).
    pub max_context: u64,
    /// Measured: context and bytes of an earlier run with the same settings.
    pub measured: Option<(u64, u64)>,
}

impl Cost {
    pub fn bytes(&self, context: u64) -> u64 {
        match self.measured {
            Some((at, bytes)) if at == context => bytes + bytes / 50,
            _ => {
                // The engine keeps the window for four requests at a time and one batch.
                let window = self.window_per_token.saturating_mul(context.min(self.window * 4 + 768));
                self.weights + self.weights / 50 + self.cache_per_token.saturating_mul(context) + window + OVERHEAD
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Choice {
    pub want: Want,
    pub context: u64,
    /// Part of the model stays on the CPU.
    pub partly: bool,
}

pub fn gb(bytes: u64) -> String {
    if bytes < 100 << 20 {
        return format!("{} MB", bytes.div_ceil(1 << 20));
    }
    format!("{:.1} GB", bytes as f64 / (1u64 << 30) as f64)
}

/// The biggest context up to `wanted` that fits, on one device if any can hold it. When
/// not even a small one fits, the GPU and the CPU share the model, if there is memory for
/// that; if not, the error says what is missing.
pub fn choose(cost: &Cost, wanted: u64, capacity: &[u64], ram_free: u64, may_share: bool, too_tight: bool) -> Result<Choice, String> {
    let top = if cost.max_context > 0 { wanted.min(cost.max_context) } else { wanted }.max(1);
    let largest = capacity.iter().copied().max().unwrap_or(0);
    let total: u64 = capacity.iter().sum();
    if !too_tight {
        let mut context = top;
        loop {
            let bytes = cost.bytes(context);
            if bytes <= largest {
                return Ok(Choice { want: Want::One(bytes), context, partly: false });
            }
            // Split over several devices, each one needs working memory of its own.
            let spread = bytes + OVERHEAD * (capacity.len() as u64).saturating_sub(1);
            if capacity.len() > 1 && spread <= total {
                return Ok(Choice { want: Want::Spread(spread), context, partly: false });
            }
            if context <= SMALLEST {
                break;
            }
            context = (context / 2).max(SMALLEST);
        }
    }
    let context = top.min(SHARED_CONTEXT);
    let need = cost.bytes(context);
    if may_share && total > 0 && need <= total.saturating_add(ram_free) {
        return Ok(Choice { want: Want::All, context, partly: true });
    }
    let have = if may_share { format!("{} on the GPU and {} of free system memory", gb(total), gb(ram_free)) } else { gb(total) };
    Err(format!("it needs about {} and there is {have} for local models", gb(cost.bytes(top.min(SMALLEST)))))
}

/// The room for a model that isn't a text model. Models of pictures and videos work with
/// less than they would like: their program keeps to its share and moves parts in and out.
pub fn choose_other(kind: Kind, weights: u64, capacity: &[u64], ram_free: u64, may_share: bool) -> Result<Choice, String> {
    const GB: u64 = 1 << 30;
    let largest = capacity.iter().copied().max().unwrap_or(0);
    let need = match kind {
        Kind::Image => weights + weights / 50 + 4 * GB,
        Kind::Video => weights + weights / 50 + 6 * GB,
        _ => weights + weights / 5 + 800 * MIB,
    };
    if need <= largest {
        return Ok(Choice { want: Want::One(need), context: 0, partly: false });
    }
    let moves_parts = matches!(kind, Kind::Image | Kind::Video);
    if moves_parts && may_share && largest >= 3 * GB && weights + 2 * GB <= largest.saturating_add(ram_free) {
        return Ok(Choice { want: Want::One(largest), context: 0, partly: true });
    }
    let more = if moves_parts && may_share { format!(" and {} of free system memory", gb(ram_free)) } else { String::new() };
    Err(format!("it needs about {} and there is {} on the GPU{more} for local models", gb(need), gb(largest)))
}

#[cfg(test)]
mod tests {
    use super::*;
    const GB: u64 = 1 << 30;

    fn cost(weights_gb: u64) -> Cost {
        // 128 KiB a token: 4 GB for 32768 tokens.
        Cost { weights: weights_gb * GB, cache_per_token: 128 * 1024, max_context: 131_072, ..Cost::default() }
    }

    #[test]
    fn the_context_shrinks_before_the_model_leaves_the_gpu() {
        let at = |w: u64, cap: u64| choose(&cost(w), 32_768, &[cap * GB], 32 * GB, true, false).unwrap();
        assert_eq!((at(8, 24).context, at(8, 24).partly), (32_768, false));
        assert_eq!(at(18, 22).context, 16_384);
        assert_eq!(at(18, 20).context, 4_096);
        let c = at(18, 18);
        assert_eq!((c.want, c.context, c.partly), (Want::All, 8_192, true));
    }

    #[test]
    fn pictures_and_speech() {
        let of = |kind, w: u64, ram: u64| choose_other(kind, w * GB, &[23 * GB, 8 * GB], ram * GB, true);
        assert_eq!(of(Kind::Image, 10, 64).map(|c| c.partly), Ok(false));
        // 32 GB of FLUX.2 on a card with 23: the rest waits in system memory.
        assert_eq!(of(Kind::Image, 32, 48).map(|c| (c.want, c.partly)), Ok((Want::One(23 * GB), true)));
        assert!(of(Kind::Image, 32, 4).is_err());
        assert!(matches!(of(Kind::Speech, 1, 64), Ok(Choice { want: Want::One(b), .. }) if b < 3 * GB));
        assert!(of(Kind::Transcription, 30, 64).is_err());
    }

    #[test]
    fn a_window_stops_growing() {
        // A 27B with 62 layers of which 10 see everything: 32768 tokens fit in 24 GB.
        let c = Cost { weights: 33 * GB / 2, cache_per_token: 80 * 1024, window_per_token: 416 * 1024, window: 1024, max_context: 131_072, measured: None };
        assert_eq!(choose(&c, 32_768, &[23 * GB], 0, true, false).unwrap().context, 32_768);
        assert_eq!(c.bytes(2048) - c.bytes(1024), 1024 * 496 * 1024);
        assert_eq!(c.bytes(20_000) - c.bytes(10_000), 10_000 * 80 * 1024);
    }

    #[test]
    fn a_trained_context_is_the_limit() {
        let c = Cost { max_context: 2_048, ..cost(1) };
        assert_eq!(choose(&c, 32_768, &[24 * GB], 0, true, false).unwrap().context, 2_048);
        let unknown = Cost { max_context: 0, ..cost(1) };
        assert_eq!(choose(&unknown, 32_768, &[24 * GB], 0, true, false).unwrap().context, 32_768);
    }

    #[test]
    fn several_devices() {
        let two = [24 * GB, 24 * GB];
        assert!(matches!(choose(&cost(30), 32_768, &two, 0, true, false).unwrap().want, Want::Spread(_)));
        assert!(matches!(choose(&cost(10), 32_768, &two, 0, true, false).unwrap().want, Want::One(_)));
    }

    #[test]
    fn what_can_not_run_says_why() {
        let e = choose(&cost(100), 32_768, &[24 * GB], 16 * GB, true, false).unwrap_err();
        assert!(e.contains("needs about 103.2 GB") && e.contains("24.0 GB on the GPU and 16.0 GB of free system memory"), "{e}");
        let e = choose(&cost(20), 32_768, &[8 * GB], 16 * GB, false, false).unwrap_err();
        assert!(e.contains("there is 8.0 GB for local models"), "{e}");
        assert!(choose(&cost(1), 1_000, &[0], 16 * GB, true, false).is_err());
    }

    #[test]
    fn measurements_replace_the_estimate() {
        let c = Cost { measured: Some((32_768, 9 * GB)), ..cost(8) };
        assert!(c.bytes(32_768) < 10 * GB);
        assert_eq!(choose(&c, 32_768, &[10 * GB], 0, false, false).unwrap().context, 32_768);
        // It ran out of memory once: the GPU and the CPU share it now.
        assert!(choose(&c, 32_768, &[10 * GB], 8 * GB, true, true).unwrap().partly);
    }
}
