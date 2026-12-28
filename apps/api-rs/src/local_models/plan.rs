//! Decides which local models are on the GPU. Pure: it looks at a picture of every model
//! and says what to do next, so the rules can be tested without a GPU or a process.
//!
//! The rules:
//! - A model that is on the GPU answers at once. Several stay there while they fit.
//! - The model that has waited longest is seen to first. To make room, idle models go
//!   first, the one unused longest before the others. A model that is answering is never
//!   cut off: it takes no new requests, finishes the ones it has, and then goes.
//! - A busy model may stay at least as long as its own last switch took, so two busy
//!   models take turns instead of spending their time on moving.
//! - A model that leaves the GPU is parked in system memory when the GPU can do that and
//!   there is room; otherwise it is stopped and comes back from its file.
//! - When models compete for the GPU, one that falls idle is parked ahead of time, so the
//!   next switch only has to bring the other one in.

/// Where a model is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Off,
    Starting,
    Ready,
    Parking,
    Parked,
    Waking,
    Stopping,
}

impl Phase {
    /// Holds memory on the GPU.
    pub fn on_gpu(self) -> bool {
        matches!(self, Phase::Starting | Phase::Ready | Phase::Parking | Phase::Waking | Phase::Stopping)
    }
    pub fn leaving(self) -> bool {
        matches!(self, Phase::Parking | Phase::Stopping)
    }
}

/// The room a stopped model asks for.
#[derive(Debug, Clone, PartialEq)]
pub enum Want {
    /// This many bytes on any one device.
    One(u64),
    /// This many bytes over all devices together.
    Spread(u64),
    /// Everything there is: the model is bigger than the GPU and runs partly on the CPU.
    All,
}

/// One model as the plan sees it. Times are milliseconds on any steady clock.
#[derive(Debug, Clone)]
pub struct Slot {
    pub phase: Phase,
    /// Bytes per device, now or (parked) once it is back. Zero for a parked model that is
    /// being stopped: it holds nothing on the GPU.
    pub share: Vec<u64>,
    pub in_flight: usize,
    pub waiting: usize,
    pub waiting_since: u64,
    pub ready_at: u64,
    pub last_used: u64,
    pub stay_ms: u64,
    pub can_park: bool,
    pub pinned: bool,
    /// Takes no new requests (decided by the last plan).
    pub held: bool,
    /// Competed with another model for the GPU not long ago.
    pub contended: bool,
    /// Set for a stopped model that is waited for.
    pub want: Option<Want>,
}

impl Slot {
    fn bytes(&self) -> u64 {
        self.share.iter().sum()
    }
    fn idle_since(&self) -> u64 {
        self.last_used.max(self.ready_at)
    }
}

#[derive(Debug, Clone, Default)]
pub struct Limits {
    /// Most models on the GPU at once (0 = as many as fit).
    pub max_loaded: usize,
    /// System memory that parked models may still take.
    pub ram_free: i64,
    /// Park an idle model that competes for the GPU after this long (0 = never).
    pub park_idle_ms: u64,
    /// Clear any idle model off the GPU after this long (0 = never).
    pub unload_idle_ms: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    Start { slot: usize, share: Vec<u64> },
    Wake(usize),
    Park(usize),
    Stop(usize),
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Plan {
    pub actions: Vec<Action>,
    /// Per model: takes no new requests, because another one is waiting for its place.
    pub held: Vec<bool>,
    /// Models that can't be placed even on an empty GPU.
    pub impossible: Vec<usize>,
    /// Look again after this long even if nothing happens.
    pub again_in: Option<u64>,
}

struct Room {
    /// Free per device right now.
    now: Vec<i64>,
    /// Free per device once the models that are leaving are gone.
    soon: Vec<i64>,
    count_now: usize,
    count_soon: usize,
}

impl Room {
    fn take(&mut self, share: &[u64]) {
        for (d, s) in share.iter().enumerate() {
            self.now[d] -= *s as i64;
            self.soon[d] -= *s as i64;
        }
        self.count_now += 1;
        self.count_soon += 1;
    }
}

fn fits(share: &[u64], free: &[i64]) -> bool {
    share.iter().zip(free).all(|(s, f)| *s == 0 || *s as i64 <= *f)
}

/// Every way to place `want` on devices with these capacities.
fn placements(want: &Want, capacity: &[u64]) -> Vec<Vec<u64>> {
    match want {
        Want::One(bytes) => (0..capacity.len())
            .filter(|d| capacity[*d] >= *bytes)
            .map(|d| (0..capacity.len()).map(|i| if i == d { *bytes } else { 0 }).collect())
            .collect(),
        Want::Spread(bytes) => {
            let total: u64 = capacity.iter().sum();
            if total < *bytes || total == 0 {
                return Vec::new();
            }
            let part = |c: &u64| ((u128::from(*bytes) * u128::from(*c)).div_ceil(u128::from(total)) as u64).min(*c);
            vec![capacity.iter().map(part).collect()]
        }
        Want::All => {
            if capacity.iter().all(|c| *c == 0) {
                return Vec::new();
            }
            vec![capacity.to_vec()]
        }
    }
}

/// The placement that leaves the smallest gap, so big gaps stay for big models.
fn tightest<'a>(options: &'a [Vec<u64>], free: &[i64]) -> Option<&'a Vec<u64>> {
    options.iter().filter(|s| fits(s, free)).min_by_key(|s| s.iter().zip(free).filter(|(b, _)| **b > 0).map(|(b, f)| f - *b as i64).sum::<i64>())
}

fn sooner(again: &mut Option<u64>, ms: u64) {
    *again = Some(again.map_or(ms, |a| a.min(ms)));
}

/// What to do next. `capacity` is what local models may use of each device in total.
pub fn plan(now: u64, capacity: &[u64], slots: &[Slot], limits: &Limits) -> Plan {
    let mut out = Plan { held: vec![false; slots.len()], ..Plan::default() };
    let mut room = Room { now: capacity.iter().map(|c| *c as i64).collect(), soon: Vec::new(), count_now: 0, count_soon: 0 };
    room.soon = room.now.clone();
    let mut ram = limits.ram_free;
    for s in slots.iter().filter(|s| s.phase.on_gpu()) {
        room.count_now += 1;
        room.count_soon += usize::from(!s.phase.leaving());
        for (d, b) in s.share.iter().enumerate() {
            room.now[d] -= *b as i64;
            if !s.phase.leaving() {
                room.soon[d] -= *b as i64;
            }
        }
        if s.phase == Phase::Parking {
            ram -= s.bytes() as i64;
        }
    }
    let count_ok = |n: usize| limits.max_loaded == 0 || n < limits.max_loaded;
    // Models this plan sends away.
    let mut leaving = vec![false; slots.len()];

    let mut queue: Vec<usize> = (0..slots.len()).filter(|i| slots[*i].waiting > 0 && matches!(slots[*i].phase, Phase::Off | Phase::Parked)).collect();
    queue.sort_by_key(|i| (slots[*i].waiting_since, *i));
    let mut may_evict = true;
    for i in queue {
        let s = &slots[i];
        if s.phase == Phase::Parked && s.share.iter().zip(capacity).any(|(b, c)| b > c) {
            // Something else took its place on the GPU for good: start it anew, smaller.
            leaving[i] = true;
            out.actions.push(Action::Stop(i));
            continue;
        }
        let options = match (s.phase, &s.want) {
            (Phase::Parked, _) => vec![s.share.clone()],
            (_, Some(w)) => placements(w, capacity),
            (_, None) => Vec::new(),
        };
        if options.is_empty() {
            out.impossible.push(i);
            continue;
        }
        if count_ok(room.count_now) {
            if let Some(share) = tightest(&options, &room.now) {
                room.take(share);
                out.actions.push(if s.phase == Phase::Parked { Action::Wake(i) } else { Action::Start { slot: i, share: share.clone() } });
                continue;
            }
        }
        if count_ok(room.count_soon) {
            if let Some(share) = tightest(&options, &room.soon) {
                room.take(share);
                continue;
            }
        }
        if !may_evict {
            continue;
        }
        may_evict = false;

        // Who would have to go, for each way to place it.
        let mut best: Option<((usize, u64), Vec<usize>, &Vec<u64>)> = None;
        for with_pinned in [false, true] {
            for share in &options {
                let mut free = room.soon.clone();
                let mut count = room.count_soon;
                let mut order: Vec<usize> = (0..slots.len())
                    .filter(|v| slots[*v].phase == Phase::Ready && !leaving[*v] && (with_pinned || !slots[*v].pinned))
                    .collect();
                order.sort_by_key(|v| (slots[*v].pinned, slots[*v].in_flight > 0, !slots[*v].held, slots[*v].idle_since()));
                let mut victims = Vec::new();
                for v in order {
                    if fits(share, &free) && count_ok(count) {
                        break;
                    }
                    let helps = !count_ok(count) || share.iter().enumerate().any(|(d, b)| *b as i64 > free[d] && slots[v].share[d] > 0);
                    if helps {
                        for (d, b) in slots[v].share.iter().enumerate() {
                            free[d] += *b as i64;
                        }
                        count = count.saturating_sub(1);
                        victims.push(v);
                    }
                }
                if !(fits(share, &free) && count_ok(count)) {
                    continue;
                }
                let cost = (victims.iter().filter(|v| slots[**v].in_flight > 0).count(), victims.iter().map(|v| slots[*v].bytes()).sum());
                if best.as_ref().map_or(true, |(c, _, _)| cost < *c) {
                    best = Some((cost, victims, share));
                }
            }
            if best.is_some() {
                break;
            }
        }
        let Some((_, victims, share)) = best else {
            // Models on their way in hold the room: look again when they are up.
            sooner(&mut out.again_in, 250);
            continue;
        };
        // A busy one may stay for a moment. Nobody is sent away before that is over.
        let protected = victims.iter().filter(|v| slots[**v].in_flight > 0).map(|v| (slots[*v].ready_at + slots[*v].stay_ms).saturating_sub(now)).max().unwrap_or(0);
        if protected > 0 {
            sooner(&mut out.again_in, protected);
            continue;
        }
        for v in &victims {
            let victim = &slots[*v];
            if victim.in_flight > 0 {
                out.held[*v] = true;
                continue;
            }
            out.held[*v] = true;
            leaving[*v] = true;
            let bytes = victim.bytes() as i64;
            if victim.can_park && bytes > ram {
                // Make room in system memory: drop the parked models unused longest.
                let mut parked: Vec<usize> = (0..slots.len()).filter(|p| slots[*p].phase == Phase::Parked && slots[*p].waiting == 0 && !leaving[*p]).collect();
                parked.sort_by_key(|p| slots[*p].last_used);
                let mut would = ram;
                let mut drop = Vec::new();
                for p in parked {
                    if would >= bytes {
                        break;
                    }
                    would += slots[p].bytes() as i64;
                    drop.push(p);
                }
                if would >= bytes {
                    for p in drop {
                        leaving[p] = true;
                        out.actions.push(Action::Stop(p));
                    }
                    // The victim is parked in the next round, when that memory is free.
                    sooner(&mut out.again_in, 250);
                    continue;
                }
            }
            if victim.can_park && bytes <= ram {
                ram -= bytes;
                out.actions.push(Action::Park(*v));
            } else {
                out.actions.push(Action::Stop(*v));
            }
        }
        for v in &victims {
            for (d, b) in slots[*v].share.iter().enumerate() {
                room.soon[d] += *b as i64;
            }
            room.count_soon = room.count_soon.saturating_sub(1);
        }
        room.take(share);
    }

    // Idle models.
    for (i, s) in slots.iter().enumerate() {
        if s.phase != Phase::Ready || s.in_flight > 0 || s.waiting > 0 || leaving[i] || s.pinned {
            continue;
        }
        let idle = now.saturating_sub(s.idle_since());
        let parks = s.can_park && s.bytes() as i64 <= ram;
        if limits.park_idle_ms > 0 && s.contended && parks {
            if idle >= limits.park_idle_ms {
                ram -= s.bytes() as i64;
                out.actions.push(Action::Park(i));
                continue;
            }
            sooner(&mut out.again_in, limits.park_idle_ms - idle);
        }
        if limits.unload_idle_ms > 0 {
            if idle >= limits.unload_idle_ms {
                if parks {
                    ram -= s.bytes() as i64;
                    out.actions.push(Action::Park(i));
                } else {
                    out.actions.push(Action::Stop(i));
                }
                continue;
            }
            sooner(&mut out.again_in, limits.unload_idle_ms - idle);
        }
    }

    // The machine needs its memory back.
    if ram < 0 {
        let parked = (0..slots.len()).filter(|p| slots[*p].phase == Phase::Parked && slots[*p].waiting == 0 && !leaving[*p]);
        if let Some(p) = parked.min_by_key(|p| slots[*p].last_used) {
            out.actions.push(Action::Stop(p));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;

    fn slot(phase: Phase, gb: u64) -> Slot {
        Slot {
            phase,
            share: vec![gb * GB],
            in_flight: 0,
            waiting: 0,
            waiting_since: 0,
            ready_at: 0,
            last_used: 0,
            stay_ms: 0,
            can_park: true,
            pinned: false,
            held: false,
            contended: false,
            want: None,
        }
    }
    fn wanted(gb: u64, since: u64) -> Slot {
        Slot { waiting: 1, waiting_since: since, share: vec![0], want: Some(Want::One(gb * GB)), ..slot(Phase::Off, 0) }
    }
    fn limits() -> Limits {
        Limits { max_loaded: 0, ram_free: 64 * GB as i64, park_idle_ms: 5_000, unload_idle_ms: 0 }
    }
    fn start(slot: usize, gb: u64) -> Action {
        Action::Start { slot, share: vec![gb * GB] }
    }

    #[test]
    fn models_share_the_gpu_while_they_fit() {
        let p = plan(100, &[24 * GB], &[slot(Phase::Ready, 10), wanted(10, 1), wanted(6, 2)], &limits());
        assert_eq!(p.actions, vec![start(1, 10), Action::Park(0)], "the first one fits beside the idle model, the second needs its place");
        let p = plan(100, &[24 * GB], &[slot(Phase::Ready, 10), wanted(10, 1), wanted(4, 2)], &limits());
        assert_eq!((p.actions, p.held), (vec![start(1, 10), start(2, 4)], vec![false; 3]));
    }

    #[test]
    fn the_idle_model_unused_longest_makes_room() {
        let mut old = slot(Phase::Ready, 10);
        old.last_used = 10;
        let mut recent = slot(Phase::Ready, 10);
        recent.last_used = 90;
        let p = plan(100, &[24 * GB], &[recent.clone(), old.clone(), wanted(10, 1)], &limits());
        assert_eq!(p.actions, vec![Action::Park(1)]);
        // While it leaves, nothing else is asked for.
        old.phase = Phase::Parking;
        let p = plan(101, &[24 * GB], &[recent.clone(), old.clone(), wanted(10, 1)], &limits());
        assert_eq!(p.actions, vec![]);
        old.phase = Phase::Parked;
        let p = plan(102, &[24 * GB], &[recent, old, wanted(10, 1)], &limits());
        assert_eq!(p.actions, vec![start(2, 10)]);
    }

    #[test]
    fn a_model_that_is_answering_is_never_cut_off() {
        let mut busy = slot(Phase::Ready, 20);
        busy.in_flight = 2;
        busy.ready_at = 1_000;
        busy.stay_ms = 500;
        let p = plan(1_200, &[24 * GB], &[busy.clone(), wanted(20, 1)], &limits());
        assert_eq!((p.actions, p.held, p.again_in), (vec![], vec![false, false], Some(300)), "it may stay as long as its switch took");
        let p = plan(1_500, &[24 * GB], &[busy.clone(), wanted(20, 1)], &limits());
        assert_eq!((p.actions, p.held), (vec![], vec![true, false]), "then it takes nothing new but finishes");
        busy.in_flight = 0;
        busy.waiting = 3;
        busy.waiting_since = 1_501;
        busy.held = true;
        let p = plan(1_600, &[24 * GB], &[busy, wanted(20, 1)], &limits());
        assert_eq!(p.actions, vec![Action::Park(0)], "the one that waited longer gets its turn");
    }

    #[test]
    fn idle_models_go_before_busy_ones() {
        let mut busy = slot(Phase::Ready, 10);
        busy.in_flight = 1;
        let mut idle = slot(Phase::Ready, 10);
        idle.last_used = 99;
        let p = plan(100, &[24 * GB], &[busy, idle, wanted(10, 1)], &limits());
        assert_eq!((p.actions, p.held), (vec![Action::Park(1)], vec![false, true, false]));
    }

    #[test]
    fn without_parking_or_memory_it_is_stopped() {
        let mut idle = slot(Phase::Ready, 20);
        idle.can_park = false;
        assert_eq!(plan(100, &[24 * GB], &[idle, wanted(20, 1)], &limits()).actions, vec![Action::Stop(0)]);
        let l = Limits { ram_free: 10 * GB as i64, ..limits() };
        assert_eq!(plan(100, &[24 * GB], &[slot(Phase::Ready, 20), wanted(20, 1)], &l).actions, vec![Action::Stop(0)]);
        // An older parked model gives up its memory for the one that leaves now.
        let p = plan(100, &[24 * GB], &[slot(Phase::Ready, 20), wanted(20, 1), slot(Phase::Parked, 12)], &l);
        assert_eq!(p.actions, vec![Action::Stop(2)]);
    }

    #[test]
    fn a_parked_model_comes_back_to_its_place() {
        let mut parked = slot(Phase::Parked, 20);
        parked.waiting = 1;
        assert_eq!(plan(1, &[24 * GB], &[parked.clone()], &limits()).actions, vec![Action::Wake(0)]);
        assert_eq!(plan(1, &[16 * GB], &[parked.clone()], &limits()).actions, vec![Action::Stop(0)], "its place is gone");
        parked.share = vec![0, 20 * GB];
        let mut other = slot(Phase::Ready, 0);
        other.share = vec![20 * GB, 0];
        assert_eq!(plan(1, &[24 * GB, 24 * GB], &[parked, other], &limits()).actions, vec![Action::Wake(0)]);
    }

    #[test]
    fn several_gpus() {
        let caps = [24 * GB, 12 * GB];
        let mut small = wanted(8, 1);
        small.share = vec![0, 0];
        // The smallest gap that fits.
        assert_eq!(plan(1, &caps, &[small.clone()], &limits()).actions, vec![Action::Start { slot: 0, share: vec![0, 8 * GB] }]);
        let mut big = small.clone();
        big.want = Some(Want::Spread(30 * GB));
        let p = plan(1, &caps, &[big], &limits());
        assert_eq!(p.actions, vec![Action::Start { slot: 0, share: vec![20 * GB, 10 * GB] }]);
        // Only the device with the cheaper guest is cleared.
        let mut a = slot(Phase::Ready, 0);
        a.share = vec![24 * GB, 0];
        a.in_flight = 1;
        let mut b = slot(Phase::Ready, 0);
        b.share = vec![0, 12 * GB];
        assert_eq!(plan(1, &caps, &[a, b, small], &limits()).actions, vec![Action::Park(1)]);
    }

    #[test]
    fn a_model_bigger_than_the_gpu_gets_all_of_it() {
        let mut w = wanted(0, 1);
        w.want = Some(Want::All);
        assert_eq!(plan(1, &[24 * GB], &[slot(Phase::Ready, 2), w.clone()], &limits()).actions, vec![Action::Park(0)]);
        assert_eq!(plan(1, &[24 * GB], &[slot(Phase::Parked, 2), w], &limits()).actions, vec![start(1, 24)]);
        assert_eq!(plan(1, &[24 * GB], &[wanted(30, 1)], &limits()).impossible, vec![0]);
    }

    #[test]
    fn a_limit_on_the_number_of_models() {
        let l = Limits { max_loaded: 1, ..limits() };
        let p = plan(1, &[24 * GB], &[slot(Phase::Ready, 2), wanted(2, 1)], &l);
        assert_eq!(p.actions, vec![Action::Park(0)]);
        assert_eq!(plan(1, &[24 * GB], &[slot(Phase::Parking, 2), wanted(2, 1)], &l).actions, vec![]);
        assert_eq!(plan(1, &[24 * GB], &[slot(Phase::Parked, 2), wanted(2, 1)], &l).actions, vec![start(1, 2)]);
    }

    #[test]
    fn idle_models_are_parked_ahead_of_time_only_when_models_compete() {
        let mut s = slot(Phase::Ready, 10);
        s.last_used = 1_000;
        let p = plan(9_000, &[24 * GB], &[s.clone()], &limits());
        assert_eq!((p.actions, p.again_in), (vec![], None));
        s.contended = true;
        assert_eq!(plan(5_000, &[24 * GB], &[s.clone()], &limits()).again_in, Some(1_000));
        assert_eq!(plan(6_000, &[24 * GB], &[s.clone()], &limits()).actions, vec![Action::Park(0)]);
        s.pinned = true;
        assert_eq!(plan(6_000, &[24 * GB], &[s.clone()], &limits()).actions, vec![]);
        s.pinned = false;
        s.contended = false;
        s.can_park = false;
        let l = Limits { unload_idle_ms: 10_000, ..limits() };
        assert_eq!(plan(11_000, &[24 * GB], &[s], &l).actions, vec![Action::Stop(0)]);
    }

    #[test]
    fn a_pinned_model_leaves_only_when_nothing_else_helps() {
        let mut pinned = slot(Phase::Ready, 10);
        pinned.pinned = true;
        let mut other = slot(Phase::Ready, 10);
        other.last_used = 50;
        assert_eq!(plan(100, &[24 * GB], &[pinned.clone(), other, wanted(10, 1)], &limits()).actions, vec![Action::Park(1)]);
        assert_eq!(plan(100, &[24 * GB], &[pinned, wanted(20, 1)], &limits()).actions, vec![Action::Park(0)]);
    }

    #[test]
    fn low_memory_drops_a_parked_model() {
        let l = Limits { ram_free: -1, ..limits() };
        let mut newer = slot(Phase::Parked, 4);
        newer.last_used = 9;
        assert_eq!(plan(10, &[24 * GB], &[newer, slot(Phase::Parked, 4)], &l).actions, vec![Action::Stop(1)]);
    }

    /// Runs the plan against made-up models and requests and checks what must always hold.
    fn simulate(seed: u64, capacity: Vec<u64>, sizes: &[Want], can_park: bool, ram: u64, max_loaded: usize) -> (u64, usize) {
        let mut x = seed | 1;
        let mut rnd = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let n = sizes.len();
        let mut slots: Vec<Slot> = sizes
            .iter()
            .map(|w| Slot { share: vec![0; capacity.len()], can_park, want: Some(w.clone()), ..slot(Phase::Off, 0) })
            .collect();
        let mut waiting: Vec<Vec<u64>> = vec![Vec::new(); n];
        let mut running: Vec<(u64, usize)> = Vec::new();
        let mut moves: Vec<(u64, usize)> = Vec::new();
        let (mut served, mut longest, mut switches) = (0, 0u64, 0usize);
        let mut now = 0u64;
        while served < 400 {
            now += 10;
            assert!(now < 4_000_000, "requests are stuck: {slots:?}");
            if now < 60_000 && rnd(20) == 0 {
                let m = rnd(n as u64) as usize;
                waiting[m].push(now);
            } else if now >= 60_000 && waiting.iter().all(Vec::is_empty) && running.is_empty() {
                break;
            }
            running.retain(|(end, m)| {
                let on = *end > now;
                if !on {
                    slots[*m].in_flight -= 1;
                    slots[*m].last_used = now;
                }
                on
            });
            moves.retain(|(end, m)| {
                let on = *end > now;
                if !on {
                    slots[*m].phase = match slots[*m].phase {
                        Phase::Starting | Phase::Waking => {
                            slots[*m].ready_at = now;
                            Phase::Ready
                        }
                        Phase::Parking => Phase::Parked,
                        Phase::Stopping => Phase::Off,
                        p => p,
                    };
                }
                on
            });
            for m in 0..n {
                if slots[m].phase == Phase::Ready && !slots[m].held {
                    for since in waiting[m].drain(..) {
                        longest = longest.max(now - since);
                        served += 1;
                        slots[m].in_flight += 1;
                        running.push((now + 50 + rnd(3_000), m));
                    }
                }
                slots[m].waiting = waiting[m].len();
                slots[m].waiting_since = waiting[m].first().copied().unwrap_or(0);
            }
            let parked: u64 = slots.iter().filter(|s| s.phase == Phase::Parked).map(Slot::bytes).sum();
            let l = Limits { max_loaded, ram_free: ram as i64 - parked as i64, park_idle_ms: 500, unload_idle_ms: 20_000 };
            let p = plan(now, &capacity, &slots, &l);
            assert!(p.impossible.is_empty(), "{p:?}");
            for m in 0..n {
                slots[m].held = p.held[m];
            }
            for a in p.actions {
                let (m, phase, ms) = match a {
                    Action::Start { slot, share } => {
                        assert_eq!(slots[slot].phase, Phase::Off);
                        slots[slot].share = share;
                        switches += 1;
                        (slot, Phase::Starting, 1_000)
                    }
                    Action::Wake(m) => {
                        assert_eq!(slots[m].phase, Phase::Parked);
                        switches += 1;
                        (m, Phase::Waking, 200)
                    }
                    Action::Park(m) => {
                        assert!(slots[m].phase == Phase::Ready && can_park);
                        (m, Phase::Parking, 200)
                    }
                    Action::Stop(m) => {
                        assert!(matches!(slots[m].phase, Phase::Ready | Phase::Parked));
                        if slots[m].phase == Phase::Parked {
                            slots[m].share = vec![0; capacity.len()];
                        }
                        (m, Phase::Stopping, 50)
                    }
                };
                assert_eq!(slots[m].in_flight, 0, "a model that answers must not be moved");
                slots[m].phase = phase;
                slots[m].stay_ms = 1_000;
                moves.push((now + ms, m));
            }
            for d in 0..capacity.len() {
                let used: u64 = slots.iter().filter(|s| s.phase.on_gpu()).map(|s| s.share[d]).sum();
                assert!(used <= capacity[d], "device {d} is over its size");
            }
            assert!(max_loaded == 0 || slots.iter().filter(|s| s.phase.on_gpu()).count() <= max_loaded);
            let in_ram: u64 = slots.iter().filter(|s| matches!(s.phase, Phase::Parked | Phase::Parking)).map(Slot::bytes).sum();
            assert!(in_ram <= ram, "system memory is over its limit");
        }
        (longest, switches)
    }

    #[test]
    fn nothing_is_starved_cut_off_or_overfilled() {
        let one = |gb: u64| Want::One(gb * GB);
        for seed in 1..60 {
            simulate(seed, vec![24 * GB], &[one(10), one(10), one(20), one(3)], true, 64 * GB, 0);
            simulate(seed, vec![24 * GB], &[one(20), one(18), one(20)], false, 0, 0);
            simulate(seed, vec![24 * GB], &[one(20), one(18), one(20), Want::All], true, 21 * GB, 0);
            simulate(seed, vec![24 * GB, 12 * GB], &[one(10), one(12), Want::Spread(30 * GB), one(20), one(5)], true, 40 * GB, 0);
            simulate(seed, vec![64 * GB], &[one(1), one(1), one(1)], true, 64 * GB, 1);
        }
    }

    #[test]
    fn two_busy_models_take_turns() {
        // Both are asked for all the time and only one fits.
        let (longest, switches) = simulate(7, vec![24 * GB], &[Want::One(20 * GB), Want::One(20 * GB)], true, 64 * GB, 0);
        assert!(longest < 12_000, "waited {longest} ms");
        assert!(switches > 4);
    }
}
