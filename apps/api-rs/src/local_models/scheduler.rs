//! Keeps track of every local model and moves them on and off the GPU as requests come
//! in. What to do next is decided by `plan`; how it is done is up to `Ops` (`engine` in
//! the gateway, a stand-in in the tests).
//!
//! A request takes a `Lease` on its model. Models are only moved when nobody holds one,
//! so a switch never cuts off a request that is being answered.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use indexmap::IndexMap;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{oneshot, watch};
use tokio::time::Instant;

use super::config::ModelSettings;
use super::discover::Found;
use super::fit::{self, Cost};
use super::park::ParkError;
use super::plan::{self, Action, Limits, Phase, Slot, Want};
use super::store::Kind;

const MIB: u64 = 1024 * 1024;
/// Requests for a model that didn't start fail right away for this long.
const COOL_OFF_MS: u64 = 30_000;
/// Models competed for the GPU when one made way for another in this time.
const CONTENTION_MS: u64 = 600_000;
const LONGEST_STAY_MS: u64 = 30_000;
/// After running out of GPU memory twice, a model shares the work with the CPU this long.
const TIGHT_MS: u64 = 600_000;
/// Look at the free GPU memory again before a start when the last look is older.
const MEMORY_AGE_MS: u64 = 30_000;
/// What a program needs on the GPU besides what the engine reports.
const PROGRAM_BYTES: u64 = 450 * MIB;
const SWITCHES_KEPT: usize = 100;
const PAUSES_KEPT: usize = 6;
/// Requests that may wait for models at the same time.
const MOST_WAITING: usize = 2_000;

/// A model that can be served.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub id: String,
    pub found: Found,
    pub settings: ModelSettings,
    /// Arguments for the engine, from the general settings and its own.
    pub args: Vec<String>,
    /// The context to aim for.
    pub context: u64,
}

impl Model {
    pub fn custom(&self) -> bool {
        !self.settings.command.is_empty()
    }
    fn cost(&self, measured: Option<Measured>) -> Cost {
        let projector = self.found.projector.as_ref().and_then(|p| std::fs::metadata(p).ok()).map_or(0, |m| m.len());
        let info = &self.found.info;
        let mut cost = Cost {
            weights: self.found.bytes + projector,
            cache_per_token: info.cache_bytes_per_token,
            window_per_token: info.window_bytes_per_token,
            window: info.window,
            max_context: info.context_length,
            measured: measured.map(|m| (m.context, m.bytes)),
        };
        // It may keep less for each token than its header lets one think.
        if let Some(seen) = measured.filter(|m| m.cache > 0 && m.context > 0).map(|m| m.cache.div_ceil(m.context)) {
            if seen < cost.cache_per_token {
                cost.cache_per_token = seen;
                cost.window_per_token = 0;
            }
        }
        cost
    }
}

/// What a model took on the GPU when it ran before.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Measured {
    pub context: u64,
    pub bytes: u64,
    /// The part of `bytes` that remembers the context.
    #[serde(default)]
    pub cache: u64,
}

/// What the engine is asked to start.
#[derive(Debug, Clone)]
pub struct Start {
    pub serial: u64,
    pub model: Arc<Model>,
    pub context: u64,
    /// The CPU does a part of the work.
    pub partly: bool,
    /// Bytes per device.
    pub share: Vec<u64>,
}

/// A model that is up.
#[derive(Debug, Clone)]
pub struct Running {
    pub url: String,
    pub key: String,
    /// What it holds per device, as the engine reported it (empty = not known).
    pub bytes: Vec<u64>,
    /// The part of it that remembers the context.
    pub cache: u64,
    /// Turns to how it ended.
    pub ended: watch::Receiver<Option<String>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StartError {
    pub out_of_memory: bool,
    pub message: String,
}

/// Total and free bytes per device.
pub type Memory = Vec<(u64, u64)>;

#[async_trait]
pub trait Ops: Send + Sync + 'static {
    async fn start(&self, start: &Start) -> Result<Running, StartError>;
    async fn stop(&self, serial: u64);
    async fn park(&self, serial: u64) -> Result<(), ParkError>;
    async fn wake(&self, serial: u64) -> Result<(), ParkError>;
    /// Whether models can be parked on this machine.
    fn can_park(&self) -> bool;
    async fn memory(&self) -> Option<Memory>;
    /// System memory that may still be used.
    fn ram_free(&self) -> i64;
    /// A model will be started soon: get its file into memory.
    fn prefetch(&self, _model: &Arc<Model>) {}
    fn measured(&self, _model: &Model) -> Option<Measured> {
        None
    }
    fn remember(&self, _model: &Model, _measured: Measured) {}
}

/// Why a request can't be served, in words for the person who sent it.
#[derive(Debug, Clone, PartialEq)]
pub struct Fail {
    pub status: u16,
    pub code: &'static str,
    pub message: String,
}

impl Fail {
    pub fn unknown(id: &str) -> Fail {
        Fail { status: 404, code: "local_model_not_found", message: format!("There is no local model {id}.") }
    }
    fn too_large(id: &str, why: &str) -> Fail {
        Fail { status: 422, code: "local_model_too_large", message: format!("{id} doesn't fit on this machine: {why}.") }
    }
    fn failed(id: &str, why: &str) -> Fail {
        Fail { status: 502, code: "local_model_failed", message: format!("{id} could not be loaded: {why}.") }
    }
    fn waited(id: &str, ms: u64) -> Fail {
        Fail { status: 503, code: "local_model_busy", message: format!("{id} was not free within {} seconds because other local models are in use. Try again later.", ms / 1000) }
    }
    fn closing() -> Fail {
        Fail { status: 503, code: "local_models_stopping", message: "The server is shutting down.".into() }
    }
}

#[derive(Debug, Clone)]
pub struct Options {
    pub max_loaded: usize,
    pub park: bool,
    pub park_idle_ms: u64,
    pub idle_ms: u64,
    pub cpu_offload: bool,
    pub queue_timeout_ms: u64,
    pub gpu_memory: Option<u64>,
    pub gpu_reserve: u64,
}

struct Grant {
    serial: u64,
    url: String,
    key: String,
    ended: watch::Receiver<Option<String>>,
}

struct Waiter {
    tx: oneshot::Sender<Result<Grant, Fail>>,
}

struct Entry {
    model: Arc<Model>,
    /// The file changed: the model as it is now, taken once the old one is gone.
    next: Option<Arc<Model>>,
    /// Stop it as soon as nobody uses it.
    leave: bool,
    /// Its file is gone.
    gone: bool,
    phase: Phase,
    share: Vec<u64>,
    serial: u64,
    running: Option<Running>,
    in_flight: usize,
    waiters: VecDeque<Waiter>,
    waiting_since: u64,
    prefetched: bool,
    ready_at: u64,
    last_used: u64,
    began: u64,
    move_ms: u64,
    contended_at: Option<u64>,
    held: bool,
    context: u64,
    partly: bool,
    out_of_memory: u32,
    tight_until: u64,
    park_failures: u32,
    failed: Option<(u64, Fail)>,
}

impl Entry {
    fn new(model: Arc<Model>, devices: usize) -> Entry {
        Entry {
            model,
            next: None,
            leave: false,
            gone: false,
            phase: Phase::Off,
            share: vec![0; devices],
            serial: 0,
            running: None,
            in_flight: 0,
            waiters: VecDeque::new(),
            waiting_since: 0,
            prefetched: false,
            ready_at: 0,
            last_used: 0,
            began: 0,
            move_ms: 0,
            contended_at: None,
            held: false,
            context: 0,
            partly: false,
            out_of_memory: 0,
            tight_until: 0,
            park_failures: 0,
            failed: None,
        }
    }

    fn off(&mut self) {
        self.phase = Phase::Off;
        self.share.iter_mut().for_each(|b| *b = 0);
        self.running = None;
        self.in_flight = 0;
        self.held = false;
        self.leave = false;
        if let Some(next) = self.next.take() {
            self.model = next;
            self.failed = None;
        }
    }

    fn fail_all(&mut self, fail: &Fail) {
        for w in self.waiters.drain(..) {
            let _ = w.tx.send(Err(fail.clone()));
        }
    }

    /// Lets everyone who waits in.
    fn grant(&mut self) {
        let Some(running) = &self.running else { return };
        for w in self.waiters.drain(..) {
            let grant = Grant { serial: self.serial, url: running.url.clone(), key: running.key.clone(), ended: running.ended.clone() };
            if w.tx.send(Ok(grant)).is_ok() {
                self.in_flight += 1;
            }
        }
        self.prefetched = false;
    }
}

struct State {
    entries: IndexMap<String, Entry>,
    /// What local models may use of each device.
    capacity: Vec<u64>,
    memory_at: Option<u64>,
    looking: bool,
    serial: u64,
    closing: bool,
    switches: VecDeque<Value>,
    /// The model of the last request, and when the GPU was last busy.
    last: Option<String>,
    busy_at: u64,
    /// For the last pauses: was the next request for another model?
    turns: VecDeque<bool>,
}

impl State {
    /// Remembers whether a pause was followed by a request for another model.
    fn note_turn(&mut self, id: &str, now: u64, pause_ms: u64) {
        let quiet = self.entries.values().all(|e| e.in_flight == 0 && e.waiters.is_empty());
        if let Some(last) = self.last.as_deref().filter(|_| quiet && pause_ms > 0 && now >= self.busy_at + pause_ms) {
            if self.turns.len() >= PAUSES_KEPT {
                self.turns.pop_front();
            }
            self.turns.push_back(last != id);
        }
        if self.last.as_deref() != Some(id) {
            self.last = Some(id.to_string());
        }
    }

    /// Whether another model is as likely to be next as the one that is up. Only then is
    /// it worth clearing the GPU ahead of time.
    fn takes_turns(&self) -> bool {
        let others = self.turns.iter().filter(|t| **t).count();
        others > 0 && others * 2 >= self.turns.len()
    }
}

pub struct Scheduler {
    ops: Arc<dyn Ops>,
    options: Options,
    state: Mutex<State>,
    devices: usize,
    begin: Instant,
    runtime: tokio::runtime::Handle,
    alarm: watch::Sender<Option<Instant>>,
}

/// A model that stays up at least until this is dropped.
pub struct Lease {
    scheduler: Arc<Scheduler>,
    id: String,
    serial: u64,
    pub url: String,
    pub key: String,
    /// Turns to how the model server ended, if it does.
    pub ended: watch::Receiver<Option<String>>,
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.scheduler.release(&self.id, self.serial);
    }
}

/// A place in the queue; leaving it early gives the place up.
struct Waiting {
    scheduler: Arc<Scheduler>,
    id: String,
    rx: Option<oneshot::Receiver<Result<Grant, Fail>>>,
}

impl Drop for Waiting {
    fn drop(&mut self) {
        let Some(mut rx) = self.rx.take() else { return };
        rx.close();
        match rx.try_recv() {
            Ok(Ok(grant)) => self.scheduler.release(&self.id, grant.serial),
            _ => self.scheduler.tick(),
        }
    }
}

impl Scheduler {
    /// `memory`: total and free bytes per device at the start. Call it inside a runtime.
    pub fn new(ops: Arc<dyn Ops>, options: Options, memory: &Memory) -> Arc<Scheduler> {
        let (alarm, alarms) = watch::channel(None);
        let scheduler = Arc::new(Scheduler {
            ops,
            options,
            state: Mutex::new(State {
                entries: IndexMap::new(),
                capacity: vec![0; memory.len()],
                memory_at: None,
                looking: false,
                serial: 0,
                closing: false,
                switches: VecDeque::new(),
                last: None,
                busy_at: 0,
                turns: VecDeque::new(),
            }),
            devices: memory.len(),
            begin: Instant::now(),
            runtime: tokio::runtime::Handle::current(),
            alarm,
        });
        scheduler.set_memory(&mut scheduler.state.lock(), memory);
        scheduler.runtime.spawn(ring(Arc::downgrade(&scheduler), alarms));
        scheduler
    }

    fn now(&self) -> u64 {
        self.begin.elapsed().as_millis() as u64
    }

    /// The models there are now. Running ones that changed or are gone make way when idle.
    pub fn set_models(self: &Arc<Self>, models: Vec<Model>) {
        let mut st = self.state.lock();
        let ids: std::collections::HashSet<&str> = models.iter().map(|m| m.id.as_str()).collect();
        for (id, e) in &mut st.entries {
            if !ids.contains(id.as_str()) {
                e.gone = true;
                e.leave = true;
            }
        }
        for model in models {
            let model = Arc::new(model);
            match st.entries.get_mut(&model.id) {
                Some(e) => {
                    let was_gone = std::mem::replace(&mut e.gone, false);
                    if *e.model == *model {
                        if e.next.take().is_some() || was_gone {
                            e.leave = false;
                        }
                    } else if e.phase == Phase::Off {
                        e.model = model;
                        e.failed = None;
                    } else {
                        e.next = Some(model);
                        e.leave = true;
                    }
                }
                None => {
                    st.entries.insert(model.id.clone(), Entry::new(model.clone(), self.devices));
                }
            }
        }
        self.tick_locked(&mut st);
    }

    /// Waits until the model is up and returns the right to use it.
    pub async fn acquire(self: &Arc<Self>, id: &str) -> Result<Lease, Fail> {
        let rx = {
            let mut st = self.state.lock();
            let now = self.now();
            if st.closing {
                return Err(Fail::closing());
            }
            if st.entries.get(id).map_or(true, |e| e.gone) {
                return Err(Fail::unknown(id));
            }
            st.note_turn(id, now, self.options.park_idle_ms);
            let waiting: usize = st.entries.values().map(|e| e.waiters.len()).sum();
            let Some(e) = st.entries.get_mut(id) else { return Err(Fail::unknown(id)) };
            if let (Phase::Ready, false, Some(running)) = (e.phase, e.held, &e.running) {
                e.in_flight += 1;
                e.leave = e.next.is_some();
                return Ok(Lease { scheduler: self.clone(), id: id.to_string(), serial: e.serial, url: running.url.clone(), key: running.key.clone(), ended: running.ended.clone() });
            }
            if let Some((at, fail)) = &e.failed {
                if now < at + COOL_OFF_MS {
                    return Err(fail.clone());
                }
                e.failed = None;
            }
            if waiting >= MOST_WAITING {
                return Err(Fail { status: 503, code: "local_model_busy", message: "Too many requests are waiting for local models. Try again later.".into() });
            }
            let (tx, rx) = oneshot::channel();
            if e.waiters.is_empty() {
                e.waiting_since = now;
                e.prefetched = false;
            }
            e.waiters.push_back(Waiter { tx });
            self.tick_locked(&mut st);
            rx
        };
        let mut waiting = Waiting { scheduler: self.clone(), id: id.to_string(), rx: Some(rx) };
        let limit = self.options.queue_timeout_ms;
        let Some(rx) = waiting.rx.as_mut() else { return Err(Fail::closing()) };
        let answer = tokio::time::timeout(Duration::from_millis(limit), rx).await;
        match answer {
            Ok(Ok(Ok(grant))) => {
                waiting.rx = None;
                Ok(Lease { scheduler: self.clone(), id: id.to_string(), serial: grant.serial, url: grant.url, key: grant.key, ended: grant.ended })
            }
            Ok(Ok(Err(fail))) => {
                waiting.rx = None;
                Err(fail)
            }
            Ok(Err(_)) => {
                waiting.rx = None;
                Err(Fail::closing())
            }
            Err(_) => Err(Fail::waited(id, limit)),
        }
    }

    fn release(self: &Arc<Self>, id: &str, serial: u64) {
        let mut st = self.state.lock();
        let now = self.now();
        if let Some(e) = st.entries.get_mut(id).filter(|e| e.serial == serial) {
            e.in_flight = e.in_flight.saturating_sub(1);
            e.last_used = now;
        }
        st.busy_at = now;
        self.tick_locked(&mut st);
    }

    /// Clears a model off the GPU and out of memory once nobody uses it.
    pub fn unload(self: &Arc<Self>, id: &str) -> Result<(), Fail> {
        let mut st = self.state.lock();
        let e = st.entries.get_mut(id).ok_or_else(|| Fail::unknown(id))?;
        e.leave = e.phase != Phase::Off;
        e.failed = None;
        self.tick_locked(&mut st);
        Ok(())
    }

    /// Whether a model holds nothing: no process, no memory.
    pub fn is_off(&self, id: &str) -> bool {
        self.state.lock().entries.get(id).map_or(true, |e| e.phase == Phase::Off)
    }

    /// Ends every model.
    pub async fn shutdown(&self) {
        let running: Vec<u64> = {
            let mut st = self.state.lock();
            st.closing = true;
            for e in st.entries.values_mut() {
                e.fail_all(&Fail::closing());
            }
            st.entries.values().filter(|e| e.phase != Phase::Off).map(|e| e.serial).collect()
        };
        futures_util::future::join_all(running.into_iter().map(|serial| self.ops.stop(serial))).await;
    }

    pub fn tick(self: &Arc<Self>) {
        self.tick_locked(&mut self.state.lock());
    }

    fn set_memory(&self, st: &mut State, memory: &Memory) {
        st.memory_at = Some(self.now());
        // While models move, nobody can say what is theirs and what is someone else's.
        let moving = st.entries.values().any(|e| matches!(e.phase, Phase::Starting | Phase::Parking | Phase::Waking | Phase::Stopping));
        if moving || memory.len() != self.devices {
            return;
        }
        for (d, (total, free)) in memory.iter().enumerate() {
            let ours: u64 = st.entries.values().filter(|e| e.phase == Phase::Ready).map(|e| e.share[d]).sum();
            let others = total.saturating_sub(*free).saturating_sub(ours);
            let capacity = total.saturating_sub(others).saturating_sub(self.options.gpu_reserve);
            st.capacity[d] = self.options.gpu_memory.map_or(capacity, |most| capacity.min(most));
        }
    }

    fn look_at_memory(self: &Arc<Self>, st: &mut State) {
        st.looking = true;
        let this = self.clone();
        self.runtime.spawn(async move {
            let memory = tokio::time::timeout(Duration::from_secs(3), this.ops.memory()).await.ok().flatten();
            let mut st = this.state.lock();
            st.looking = false;
            match memory {
                Some(memory) => this.set_memory(&mut st, &memory),
                None => st.memory_at = Some(this.now()),
            }
            this.tick_locked(&mut st);
        });
    }

    fn tick_locked(self: &Arc<Self>, st: &mut State) {
        if st.closing {
            return;
        }
        let now = self.now();
        for e in st.entries.values_mut() {
            e.waiters.retain(|w| !w.tx.is_closed());
            if e.phase == Phase::Ready && !e.held && !e.waiters.is_empty() {
                e.grant();
            }
        }
        let mut stops = Vec::new();
        for (i, e) in st.entries.values_mut().enumerate() {
            if e.leave && e.in_flight == 0 && matches!(e.phase, Phase::Ready | Phase::Parked) && (e.waiters.is_empty() || e.next.is_some() || e.gone) {
                stops.push(i);
            }
            if e.gone && !e.waiters.is_empty() {
                let fail = Fail::unknown(&e.model.id);
                e.fail_all(&fail);
            }
        }
        for i in stops {
            self.act(st, &Action::Stop(i), now);
        }
        st.entries.retain(|_, e| !(e.gone && e.phase == Phase::Off));

        let cold = st.entries.values().any(|e| e.phase == Phase::Off && !e.waiters.is_empty());
        if cold && !st.looking && st.memory_at.map_or(true, |at| now >= at + MEMORY_AGE_MS) {
            self.look_at_memory(st);
        }
        if cold && st.looking {
            // It ticks again in a moment.
            return;
        }

        let ram_free = self.ops.ram_free();
        let can_park = self.options.park && self.ops.can_park();
        let capacity = st.capacity.clone();
        let takes_turns = st.takes_turns();
        let mut slots = Vec::with_capacity(st.entries.len());
        for e in st.entries.values_mut() {
            let mut want = None;
            if e.phase == Phase::Off && !e.waiters.is_empty() {
                match self.choose(e, &capacity, ram_free.max(0) as u64, now) {
                    Ok(w) => want = Some(w),
                    Err(fail) => {
                        tracing::warn!("[LocalModels] {}", fail.message);
                        e.fail_all(&fail);
                    }
                }
            }
            slots.push(Slot {
                phase: e.phase,
                share: e.share.clone(),
                in_flight: e.in_flight,
                waiting: e.waiters.len(),
                waiting_since: e.waiting_since,
                ready_at: e.ready_at,
                last_used: e.last_used,
                stay_ms: e.move_ms.min(LONGEST_STAY_MS),
                can_park: can_park && e.park_failures < 2 && !e.model.custom() && !e.leave,
                pinned: e.model.settings.keep,
                held: e.held,
                contended: takes_turns && e.contended_at.is_some_and(|at| now < at + CONTENTION_MS),
                want,
            });
        }
        let limits = Limits { max_loaded: self.options.max_loaded, ram_free, park_idle_ms: self.options.park_idle_ms, unload_idle_ms: self.options.idle_ms };
        let plan = plan::plan(now, &capacity, &slots, &limits);

        let competing = plan.held.iter().any(|h| *h);
        for (i, e) in st.entries.values_mut().enumerate() {
            e.held = plan.held[i];
            if competing && (e.held || (slots[i].waiting > 0 && matches!(e.phase, Phase::Off | Phase::Parked))) {
                e.contended_at = Some(now);
            }
            if plan.impossible.contains(&i) {
                let fail = Fail::too_large(&e.model.id, &format!("it needs {} on the GPU", fit::gb(want_bytes(&slots[i]))));
                e.fail_all(&fail);
            }
            if e.phase == Phase::Ready && !e.held && !e.waiters.is_empty() {
                e.grant();
            }
        }
        for action in &plan.actions {
            self.act(st, action, now);
        }
        for e in st.entries.values_mut() {
            if e.phase == Phase::Off && !e.waiters.is_empty() && !e.prefetched {
                e.prefetched = true;
                self.ops.prefetch(&e.model);
            }
        }
        let next = plan.again_in.map(|ms| Instant::now() + Duration::from_millis(ms.max(1)));
        self.alarm.send_if_modified(|at| std::mem::replace(at, next) != next);
    }

    /// The room to ask for, and with it the context the model gets.
    fn choose(&self, e: &mut Entry, capacity: &[u64], ram_free: u64, now: u64) -> Result<Want, Fail> {
        let model = &e.model;
        if let Some(problem) = &model.found.problem {
            if !model.custom() {
                return Err(Fail::failed(&model.id, problem));
            }
        }
        if model.custom() {
            e.context = model.context;
            e.partly = false;
            return Ok(model.settings.memory_gb.map_or(Want::All, |gb| Want::One((gb * (1u64 << 30) as f64) as u64)));
        }
        let kind = model.found.kind();
        if kind != Kind::Text {
            let choice = fit::choose_other(kind, model.found.bytes, capacity, ram_free, self.options.cpu_offload).map_err(|why| Fail::too_large(&model.id, &why))?;
            e.context = 0;
            e.partly = choice.partly;
            return Ok(choice.want);
        }
        let cost = model.cost(self.ops.measured(model));
        let choice = fit::choose(&cost, model.context, capacity, ram_free, self.options.cpu_offload, now < e.tight_until).map_err(|why| Fail::too_large(&model.id, &why))?;
        e.context = choice.context;
        e.partly = choice.partly;
        Ok(choice.want)
    }

    fn act(self: &Arc<Self>, st: &mut State, action: &Action, now: u64) {
        let (Action::Start { slot, .. } | Action::Wake(slot) | Action::Park(slot) | Action::Stop(slot)) = action;
        let next_serial = st.serial + 1;
        let Some((_, e)) = st.entries.get_index_mut(*slot) else { return };
        let this = self.clone();
        let id = e.model.id.clone();
        e.began = now;
        match action {
            Action::Start { share, .. } => {
                e.phase = Phase::Starting;
                e.share = share.clone();
                e.serial = next_serial;
                e.in_flight = 0;
                let start = Start { serial: next_serial, model: e.model.clone(), context: e.context, partly: e.partly, share: share.clone() };
                st.serial = next_serial;
                self.runtime.spawn(async move {
                    let result = this.ops.start(&start).await;
                    let memory = match &result {
                        Err(StartError { out_of_memory: true, .. }) => this.ops.memory().await,
                        _ => None,
                    };
                    this.started(&id, &start, result, memory);
                });
            }
            Action::Wake(_) => {
                e.phase = Phase::Waking;
                let serial = e.serial;
                self.runtime.spawn(async move {
                    let result = this.ops.wake(serial).await;
                    this.woken(&id, serial, result);
                });
            }
            Action::Park(_) => {
                e.phase = Phase::Parking;
                let serial = e.serial;
                self.runtime.spawn(async move {
                    let result = this.ops.park(serial).await;
                    this.parked(&id, serial, result);
                });
            }
            Action::Stop(_) => {
                if e.phase == Phase::Parked {
                    // It holds nothing on the GPU.
                    e.share.iter_mut().for_each(|b| *b = 0);
                }
                e.phase = Phase::Stopping;
                let serial = e.serial;
                self.runtime.spawn(async move {
                    this.ops.stop(serial).await;
                    this.stopped(&id, serial);
                });
            }
        }
    }

    fn started(self: &Arc<Self>, id: &str, start: &Start, result: Result<Running, StartError>, memory: Option<Memory>) {
        let mut st = self.state.lock();
        let now = self.now();
        let closing = st.closing;
        let Some(e) = st.entries.get_mut(id).filter(|e| e.serial == start.serial) else { return };
        if closing {
            let (ops, serial) = (self.ops.clone(), start.serial);
            self.runtime.spawn(async move { ops.stop(serial).await });
            return;
        }
        match result {
            Ok(running) => {
                e.phase = Phase::Ready;
                e.ready_at = now;
                e.last_used = now;
                e.move_ms = now.saturating_sub(e.began);
                e.failed = None;
                e.out_of_memory = 0;
                let known: u64 = running.bytes.iter().sum();
                if known > 0 && running.bytes.len() == e.share.len() {
                    let one = running.bytes.iter().filter(|b| **b > 0).count() == 1;
                    if one && !start.partly {
                        self.ops.remember(&start.model, Measured { context: start.context, bytes: known + PROGRAM_BYTES, cache: running.cache });
                    }
                    for (share, bytes) in e.share.iter_mut().zip(&running.bytes) {
                        let measured = if *bytes > 0 { bytes + PROGRAM_BYTES } else { 0 };
                        // With the CPU in play the engine fills the GPU as it sees fit.
                        *share = if start.partly { measured.min(*share) } else { measured };
                    }
                }
                let ended = running.ended.clone();
                e.running = Some(running);
                e.grant();
                let took = format!("{} ms", e.move_ms);
                if start.model.found.kind() == Kind::Text {
                    tracing::info!("[LocalModels] {id} is up after {took} (context {}{}).", start.context, if start.partly { ", partly on the CPU" } else { "" });
                } else {
                    tracing::info!("[LocalModels] {id} is up after {took}{}.", if start.partly { " (parts of it wait in system memory)" } else { "" });
                }
                self.note(&mut st, id, "file", None);
                self.watch_for_end(id, start.serial, ended);
            }
            Err(error) => {
                let retry = error.out_of_memory && e.out_of_memory < 2 && !start.partly;
                e.off();
                if retry {
                    // Something else took memory, or the estimate was off: look again,
                    // and share the work with the CPU if that doesn't help either.
                    e.out_of_memory += 1;
                    if e.out_of_memory == 2 {
                        e.tight_until = now + TIGHT_MS;
                    }
                    tracing::warn!("[LocalModels] {id} didn't fit ({}), trying again.", error.message);
                } else {
                    e.out_of_memory = 0;
                    let fail = Fail::failed(id, &error.message);
                    tracing::error!("[LocalModels] {}", fail.message);
                    e.fail_all(&fail);
                    e.failed = Some((now, fail));
                }
                self.note(&mut st, id, "file", Some(&error.message));
            }
        }
        if let Some(memory) = memory {
            self.set_memory(&mut st, &memory);
        }
        self.tick_locked(&mut st);
    }

    fn woken(self: &Arc<Self>, id: &str, serial: u64, result: Result<(), ParkError>) {
        let mut st = self.state.lock();
        let now = self.now();
        let Some(e) = st.entries.get_mut(id).filter(|e| e.serial == serial && e.phase == Phase::Waking) else { return };
        match result {
            Ok(()) => {
                e.phase = Phase::Ready;
                e.ready_at = now;
                e.last_used = now;
                e.move_ms = now.saturating_sub(e.began);
                e.grant();
                tracing::info!("[LocalModels] {id} is back on the GPU after {} ms.", e.move_ms);
                self.note(&mut st, id, "memory", None);
            }
            Err(error) => {
                tracing::warn!("[LocalModels] {id} didn't come back from system memory ({error}), starting it again from its file.");
                e.park_failures += 1;
                self.note(&mut st, id, "memory", Some(&error.message));
                self.stop_now(&mut st, id, now);
            }
        }
        self.tick_locked(&mut st);
    }

    fn parked(self: &Arc<Self>, id: &str, serial: u64, result: Result<(), ParkError>) {
        let mut st = self.state.lock();
        let now = self.now();
        let Some(e) = st.entries.get_mut(id).filter(|e| e.serial == serial && e.phase == Phase::Parking) else { return };
        match result {
            Ok(()) => {
                e.phase = Phase::Parked;
                tracing::info!("[LocalModels] {id} is parked in system memory after {} ms.", now.saturating_sub(e.began));
            }
            Err(error) => {
                tracing::warn!("[LocalModels] {id} could not be parked in system memory: {error}.");
                e.park_failures += 1;
                if error.broken {
                    self.stop_now(&mut st, id, now);
                } else {
                    e.phase = Phase::Ready;
                }
            }
        }
        self.tick_locked(&mut st);
    }

    fn stop_now(self: &Arc<Self>, st: &mut State, id: &str, now: u64) {
        if let Some(i) = st.entries.get_index_of(id) {
            self.act(st, &Action::Stop(i), now);
        }
    }

    fn stopped(self: &Arc<Self>, id: &str, serial: u64) {
        let mut st = self.state.lock();
        if let Some(e) = st.entries.get_mut(id).filter(|e| e.serial == serial && e.phase == Phase::Stopping) {
            e.off();
        }
        self.tick_locked(&mut st);
    }

    /// Notices when a model server ends on its own.
    fn watch_for_end(self: &Arc<Self>, id: &str, serial: u64, mut ended: watch::Receiver<Option<String>>) {
        let (this, id) = (Arc::downgrade(self), id.to_string());
        self.runtime.spawn(async move {
            let how = ended.wait_for(Option::is_some).await.ok().and_then(|v| v.clone()).unwrap_or_default();
            let Some(this) = this.upgrade() else { return };
            if this.ended(&id, serial, &how) {
                // Lets go of what is left of it.
                this.ops.stop(serial).await;
            }
        });
    }

    /// Whether the model ended while nobody was moving or stopping it: whoever does that
    /// sees the end too.
    fn ended(self: &Arc<Self>, id: &str, serial: u64, how: &str) -> bool {
        let mut st = self.state.lock();
        if st.closing {
            return false;
        }
        let Some(e) = st.entries.get_mut(id).filter(|e| e.serial == serial && matches!(e.phase, Phase::Ready | Phase::Parked)) else { return false };
        tracing::error!("[LocalModels] {id} ended by itself: {how}. It starts again with the next request.");
        e.off();
        self.tick_locked(&mut st);
        true
    }

    /// Writes a switch down for the status page.
    fn note(&self, st: &mut State, id: &str, from: &str, error: Option<&str>) {
        let now = self.now();
        let Some(e) = st.entries.get(id) else { return };
        let mut line = json!({
            "model": id,
            "from": from,
            "at": chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
            "waitedMs": e.began.saturating_sub(e.waiting_since),
            "movedMs": now.saturating_sub(e.began),
        });
        if let (Some(error), Some(line)) = (error, line.as_object_mut()) {
            line.insert("error".into(), json!(error));
        }
        if st.switches.len() >= SWITCHES_KEPT {
            st.switches.pop_front();
        }
        st.switches.push_back(line);
    }

    /// Where every model is, for the status page.
    pub fn status(&self) -> Value {
        let st = self.state.lock();
        let models: Vec<Value> = st
            .entries
            .values()
            .map(|e| {
                let state = match e.phase {
                    Phase::Off if e.failed.is_some() => "failed",
                    Phase::Off if !e.waiters.is_empty() => "waiting",
                    Phase::Off => "on disk",
                    Phase::Starting | Phase::Waking => "loading",
                    Phase::Ready => "on the GPU",
                    Phase::Parking => "parking",
                    Phase::Parked => "in system memory",
                    Phase::Stopping => "stopping",
                };
                let mut m = json!({
                    "id": e.model.id,
                    "kind": e.model.found.kind(),
                    "state": state,
                    "bytes": e.model.found.bytes,
                    "requests": e.in_flight,
                    "waiting": e.waiters.len(),
                });
                if let Some(m) = m.as_object_mut() {
                    if e.phase != Phase::Off {
                        if e.context > 0 {
                            m.insert("context".into(), json!(e.context));
                        }
                        m.insert("gpuBytes".into(), json!(e.share.iter().sum::<u64>()));
                        m.insert("partlyOnCpu".into(), json!(e.partly));
                        m.insert("lastMoveMs".into(), json!(e.move_ms));
                    }
                    if let Some(problem) = &e.model.found.problem {
                        if !e.model.custom() {
                            m.insert("problem".into(), json!(problem));
                        }
                    }
                    if let Some((_, fail)) = &e.failed {
                        m.insert("error".into(), json!(fail.message));
                    }
                }
                m
            })
            .collect();
        json!({
            "capacityBytes": st.capacity,
            "parking": self.options.park && self.ops.can_park(),
            "models": models,
            "switches": st.switches.iter().rev().take(20).collect::<Vec<_>>(),
        })
    }

    #[cfg(test)]
    fn phase(&self, id: &str) -> Phase {
        self.state.lock().entries[id].phase
    }
}

fn want_bytes(slot: &Slot) -> u64 {
    match slot.want {
        Some(Want::One(b) | Want::Spread(b)) => b,
        _ => slot.share.iter().sum(),
    }
}

/// Ticks when the last plan asked for it.
async fn ring(scheduler: std::sync::Weak<Scheduler>, mut alarms: watch::Receiver<Option<Instant>>) {
    loop {
        let at = *alarms.borrow_and_update();
        let changed = match at {
            Some(at) => tokio::select! {
                changed = alarms.changed() => Some(changed),
                () = tokio::time::sleep_until(at) => None,
            },
            None => Some(alarms.changed().await),
        };
        match changed {
            Some(Ok(())) => continue,
            Some(Err(_)) => return,
            None => {}
        }
        let Some(scheduler) = scheduler.upgrade() else { return };
        scheduler.alarm.send_if_modified(|at| at.take().is_some());
        scheduler.tick();
    }
}

#[cfg(test)]
mod tests {
    use super::super::gguf::GgufInfo;
    use super::*;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    const GB: u64 = 1 << 30;

    /// A GPU that only counts: it notices when a model is moved while it answers, or when
    /// more is put on it than it holds.
    struct Fake {
        total: u64,
        parks: AtomicBool,
        load_ms: u64,
        park_ms: u64,
        world: Mutex<World>,
        starts: AtomicUsize,
        prefetched: AtomicUsize,
    }

    #[derive(Default)]
    struct World {
        on_gpu: HashMap<u64, u64>,
        parked: HashMap<u64, u64>,
        names: HashMap<u64, String>,
        ends: HashMap<u64, watch::Sender<Option<String>>>,
        busy: HashMap<u64, usize>,
        others: u64,
        fail: HashMap<String, StartError>,
        partly: Vec<bool>,
        log: Vec<String>,
    }

    impl World {
        fn check(&self, total: u64) {
            let used: u64 = self.on_gpu.values().sum();
            assert!(used + self.others <= total, "too much on the GPU: {:?}", self.on_gpu);
        }
        fn idle(&self, serial: u64) {
            assert_eq!(self.busy.get(&serial).copied().unwrap_or(0), 0, "{} was moved while it answered", self.names[&serial]);
        }
    }

    #[async_trait]
    impl Ops for Fake {
        async fn start(&self, s: &Start) -> Result<Running, StartError> {
            self.starts.fetch_add(1, Ordering::SeqCst);
            let bytes: u64 = s.share.iter().sum();
            let fits = {
                let mut w = self.world.lock();
                w.log.push(format!("start {}", s.model.id));
                w.partly.push(s.partly);
                w.names.insert(s.serial, s.model.id.clone());
                let fits = w.on_gpu.values().sum::<u64>() + bytes + w.others <= self.total;
                if fits {
                    w.on_gpu.insert(s.serial, bytes);
                } else {
                    w.log.push("out of memory".into());
                }
                fits
            };
            if !fits {
                tokio::time::sleep(Duration::from_millis(50)).await;
                return Err(StartError { out_of_memory: true, message: "out of memory".into() });
            }
            tokio::time::sleep(Duration::from_millis(self.load_ms)).await;
            let (tx, ended) = watch::channel(None);
            let mut w = self.world.lock();
            if let Some(e) = w.fail.get(&s.model.id).cloned() {
                w.on_gpu.remove(&s.serial);
                return Err(e);
            }
            w.ends.insert(s.serial, tx);
            Ok(Running { url: format!("fake://{}", s.serial), key: String::new(), bytes: Vec::new(), cache: 0, ended })
        }
        async fn stop(&self, serial: u64) {
            self.world.lock().idle(serial);
            tokio::time::sleep(Duration::from_millis(20)).await;
            let mut w = self.world.lock();
            let name = w.names[&serial].clone();
            w.log.push(format!("stop {name}"));
            w.on_gpu.remove(&serial);
            w.parked.remove(&serial);
            if let Some(tx) = w.ends.remove(&serial) {
                let _ = tx.send(Some("stopped".into()));
            }
        }
        async fn park(&self, serial: u64) -> Result<(), ParkError> {
            if !self.parks.load(Ordering::SeqCst) {
                return Err(ParkError { unsupported: true, broken: false, message: "no".into() });
            }
            self.world.lock().idle(serial);
            tokio::time::sleep(Duration::from_millis(self.park_ms)).await;
            let mut w = self.world.lock();
            let bytes = w.on_gpu.remove(&serial).unwrap();
            w.parked.insert(serial, bytes);
            let name = w.names[&serial].clone();
            w.log.push(format!("park {name}"));
            Ok(())
        }
        async fn wake(&self, serial: u64) -> Result<(), ParkError> {
            {
                let mut w = self.world.lock();
                let bytes = w.parked.remove(&serial).unwrap();
                w.on_gpu.insert(serial, bytes);
                let name = w.names[&serial].clone();
                w.log.push(format!("wake {name}"));
                w.check(self.total);
            }
            tokio::time::sleep(Duration::from_millis(self.park_ms)).await;
            Ok(())
        }
        fn can_park(&self) -> bool {
            self.parks.load(Ordering::SeqCst)
        }
        async fn memory(&self) -> Option<Memory> {
            let w = self.world.lock();
            Some(vec![(self.total, self.total - w.others - w.on_gpu.values().sum::<u64>())])
        }
        fn ram_free(&self) -> i64 {
            64 * GB as i64 - self.world.lock().parked.values().sum::<u64>() as i64
        }
        fn prefetch(&self, _: &Arc<Model>) {
            self.prefetched.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn model(id: &str, gb: u64) -> Model {
        Model {
            id: id.into(),
            found: Found {
                id: id.into(),
                path: format!("/{id}.gguf").into(),
                files: Vec::new(),
                projector: None,
                bytes: gb * GB,
                modified_ms: 1,
                info: GgufInfo { architecture: "llama".into(), context_length: 8192, ..GgufInfo::default() },
                problem: None,
                record: None,
            },
            settings: ModelSettings::default(),
            args: Vec::new(),
            context: 8192,
        }
    }

    fn options() -> Options {
        Options { max_loaded: 0, park: true, park_idle_ms: 5_000, idle_ms: 1_800_000, cpu_offload: true, queue_timeout_ms: 600_000, gpu_memory: None, gpu_reserve: 0 }
    }

    fn setup(gb: u64, parks: bool, options: Options, models: Vec<Model>) -> (Arc<Fake>, Arc<Scheduler>) {
        let fake = Arc::new(Fake {
            total: gb * GB,
            parks: AtomicBool::new(parks),
            load_ms: 3_000,
            park_ms: 700,
            world: Mutex::new(World::default()),
            starts: AtomicUsize::new(0),
            prefetched: AtomicUsize::new(0),
        });
        let s = Scheduler::new(fake.clone(), options, &vec![(gb * GB, gb * GB)]);
        s.set_models(models);
        (fake, s)
    }

    /// A request that takes `ms` to answer.
    async fn ask(fake: &Fake, s: &Arc<Scheduler>, id: &str, ms: u64) -> Result<u64, Fail> {
        let t = Instant::now();
        let lease = s.acquire(id).await?;
        assert_eq!(lease.url, format!("fake://{}", lease.serial));
        let waited = t.elapsed().as_millis() as u64;
        {
            let mut w = fake.world.lock();
            assert!(w.on_gpu.contains_key(&lease.serial), "{id} isn't on the GPU");
            assert_eq!(w.names[&lease.serial], id);
            *w.busy.entry(lease.serial).or_default() += 1;
        }
        tokio::time::sleep(Duration::from_millis(ms)).await;
        *fake.world.lock().busy.get_mut(&lease.serial).unwrap() -= 1;
        Ok(waited)
    }

    #[test]
    fn what_was_measured_corrects_the_header() {
        let mut m = model("a", 8);
        m.found.info.cache_bytes_per_token = 1000;
        assert_eq!(m.cost(None).cache_per_token, 1000);
        let seen = |cache| Some(Measured { context: 100, bytes: 5, cache });
        assert_eq!((m.cost(seen(25_000)).cache_per_token, m.cost(seen(25_000)).measured), (250, Some((100, 5))));
        assert_eq!(m.cost(seen(0)).cache_per_token, 1000);
        assert_eq!(m.cost(seen(900_000)).cache_per_token, 1000);
    }

    #[tokio::test(start_paused = true)]
    async fn loads_once_and_switches_when_idle() {
        let (f, s) = setup(24, false, options(), vec![model("a", 14), model("b", 14)]);
        assert_eq!(ask(&f, &s, "a", 10).await.unwrap(), 3_000);
        assert_eq!(ask(&f, &s, "a", 10).await.unwrap(), 0);
        // `a` still answers when `b` is asked for: it finishes first.
        let (x, y) = tokio::join!(ask(&f, &s, "a", 5_000), async {
            tokio::time::sleep(Duration::from_millis(1)).await;
            ask(&f, &s, "b", 10).await
        });
        assert_eq!(x.unwrap(), 0);
        assert!((8_000..8_100).contains(&y.unwrap()));
        assert_eq!(f.world.lock().log, ["start a", "stop a", "start b"]);
        assert!(f.prefetched.load(Ordering::SeqCst) >= 1);
        assert_eq!(s.acquire("c").await.err().unwrap().status, 404);
    }

    #[tokio::test(start_paused = true)]
    async fn small_models_share_the_gpu() {
        let (f, s) = setup(24, true, options(), vec![model("a", 8), model("b", 8)]);
        ask(&f, &s, "a", 10).await.unwrap();
        ask(&f, &s, "b", 10).await.unwrap();
        for _ in 0..10 {
            assert_eq!(ask(&f, &s, "a", 10).await.unwrap(), 0);
            assert_eq!(ask(&f, &s, "b", 10).await.unwrap(), 0);
        }
        assert_eq!(f.world.lock().log, ["start a", "start b"]);
    }

    #[tokio::test(start_paused = true)]
    async fn parked_models_come_back_fast() {
        let (f, s) = setup(24, true, options(), vec![model("a", 14), model("b", 14)]);
        ask(&f, &s, "a", 10).await.unwrap();
        assert_eq!(ask(&f, &s, "b", 10).await.unwrap(), 3_700);
        assert_eq!(ask(&f, &s, "a", 10).await.unwrap(), 1_400);
        // Nothing says yet that the other one comes next after a pause.
        tokio::time::sleep(Duration::from_millis(6_000)).await;
        assert_eq!(s.phase("a"), Phase::Ready);
        assert_eq!(ask(&f, &s, "b", 10).await.unwrap(), 1_400);
        // Now it does: `b` is parked ahead of time, and only the way back is left.
        tokio::time::sleep(Duration::from_millis(6_000)).await;
        assert_eq!(s.phase("b"), Phase::Parked);
        assert_eq!(ask(&f, &s, "a", 10).await.unwrap(), 700);
        assert_eq!(f.starts.load(Ordering::SeqCst), 2);
        let status = s.status();
        assert_eq!(status["models"][1]["state"], "in system memory");
        assert_eq!(status["switches"][0]["from"], "memory");
        assert_eq!(status["switches"][0]["movedMs"], 700);
    }

    #[tokio::test(start_paused = true)]
    async fn a_model_somebody_stays_with_is_left_alone() {
        let (f, s) = setup(24, true, options(), vec![model("a", 14), model("b", 14)]);
        ask(&f, &s, "a", 10).await.unwrap();
        ask(&f, &s, "b", 10).await.unwrap();
        // A conversation with `b`, with time to read and to write in between.
        for _ in 0..5 {
            tokio::time::sleep(Duration::from_millis(20_000)).await;
            assert_eq!(ask(&f, &s, "b", 2_000).await.unwrap(), 0);
        }
        // One look at the other model doesn't change that.
        tokio::time::sleep(Duration::from_millis(20_000)).await;
        ask(&f, &s, "a", 10).await.unwrap();
        ask(&f, &s, "b", 10).await.unwrap();
        tokio::time::sleep(Duration::from_millis(20_000)).await;
        assert_eq!(s.phase("b"), Phase::Ready);
    }

    #[tokio::test(start_paused = true)]
    async fn what_does_not_fit_or_fails_says_so_and_harms_nobody() {
        let (f, s) = setup(24, true, options(), vec![model("a", 8), model("huge", 400), model("bad", 8)]);
        f.world.lock().fail.insert("bad".into(), StartError { out_of_memory: false, message: "the file is damaged".into() });
        ask(&f, &s, "a", 10).await.unwrap();
        let e = ask(&f, &s, "huge", 10).await.unwrap_err();
        assert_eq!((e.status, e.code), (422, "local_model_too_large"));
        assert!(e.message.contains("needs about"), "{}", e.message);
        let e = ask(&f, &s, "bad", 10).await.unwrap_err();
        assert_eq!((e.status, e.message.as_str()), (502, "bad could not be loaded: the file is damaged."));
        // Not tried again for each request...
        let n = f.starts.load(Ordering::SeqCst);
        assert!(ask(&f, &s, "bad", 10).await.is_err());
        assert_eq!(f.starts.load(Ordering::SeqCst), n);
        assert_eq!(ask(&f, &s, "a", 10).await.unwrap(), 0);
        // ... but after a while.
        f.world.lock().fail.clear();
        tokio::time::sleep(Duration::from_millis(COOL_OFF_MS)).await;
        ask(&f, &s, "bad", 10).await.unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn a_crash_is_noticed_and_repaired() {
        let (f, s) = setup(24, true, options(), vec![model("a", 8)]);
        ask(&f, &s, "a", 10).await.unwrap();
        let lease = s.acquire("a").await.unwrap();
        {
            let mut w = f.world.lock();
            w.on_gpu.clear();
            for (_, tx) in w.ends.drain() {
                tx.send(Some("it crashed".into())).unwrap();
            }
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
        assert_eq!(s.phase("a"), Phase::Off);
        assert_eq!(ask(&f, &s, "a", 10).await.unwrap(), 3_000);
        // The old lease ends without counting for the new run.
        drop(lease);
        assert_eq!(s.status()["models"][0]["requests"], 0);
    }

    #[tokio::test(start_paused = true)]
    async fn who_leaves_or_waits_too_long() {
        let (f, s) = setup(24, true, Options { queue_timeout_ms: 2_000, ..options() }, vec![model("a", 14), model("b", 14)]);
        let e = ask(&f, &s, "a", 10).await.unwrap_err();
        assert_eq!((e.status, e.code), (503, "local_model_busy"));
        tokio::time::sleep(Duration::from_millis(2_000)).await;
        // It finished loading meanwhile and serves the next one.
        let lease = s.acquire("a").await.unwrap();
        // Somebody asks for `b` and hangs up: `a` isn't sent away for that.
        let _ = tokio::time::timeout(Duration::from_millis(500), s.acquire("b")).await;
        drop(lease);
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!((s.phase("a"), s.phase("b")), (Phase::Ready, Phase::Off));
        assert_eq!(ask(&f, &s, "a", 10).await.unwrap(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn other_programs_on_the_gpu() {
        let (f, s) = setup(24, true, options(), vec![model("a", 14)]);
        // A game took 16 GB after the start. The look before a start sees it.
        f.world.lock().others = 16 * GB;
        tokio::time::sleep(Duration::from_millis(MEMORY_AGE_MS)).await;
        ask(&f, &s, "a", 10).await.unwrap();
        assert_eq!(f.world.lock().partly, [true]);
    }

    #[tokio::test(start_paused = true)]
    async fn out_of_memory_is_tried_again() {
        let (f, s) = setup(24, true, options(), vec![model("a", 14)]);
        f.world.lock().others = 16 * GB;
        // The last look was a moment ago, so the first start fails and has it look again.
        ask(&f, &s, "a", 10).await.unwrap();
        assert_eq!(f.world.lock().partly, [false, true]);
    }

    #[tokio::test(start_paused = true)]
    async fn without_parking_it_stops_and_starts() {
        let (f, s) = setup(24, true, options(), vec![model("a", 14), model("b", 14)]);
        ask(&f, &s, "a", 10).await.unwrap();
        // The driver says no the first time it is asked.
        f.parks.store(false, Ordering::SeqCst);
        assert_eq!(ask(&f, &s, "b", 10).await.unwrap(), 3_020);
        assert_eq!(f.world.lock().log, ["start a", "stop a", "start b"]);
    }

    #[tokio::test(start_paused = true)]
    async fn files_that_change_or_go() {
        let (f, s) = setup(24, true, options(), vec![model("a", 8), model("b", 8)]);
        ask(&f, &s, "a", 10).await.unwrap();
        let lease = s.acquire("b").await.unwrap();
        let newer = Model { context: 4096, ..model("a", 8) };
        s.set_models(vec![newer]);
        tokio::time::sleep(Duration::from_millis(100)).await;
        // The idle one was stopped to be read again, the busy one may finish.
        assert_eq!(f.world.lock().log, ["start a", "start b", "stop a"]);
        assert_eq!(s.acquire("b").await.err().unwrap().status, 404);
        drop(lease);
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(s.status()["models"].as_array().unwrap().len(), 1);
        ask(&f, &s, "a", 10).await.unwrap();
        assert_eq!(s.status()["models"][0]["context"], 4096);
        s.unload("a").unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(s.phase("a"), Phase::Off);
        assert!(s.unload("x").is_err());
    }

    #[tokio::test(start_paused = true)]
    async fn shutting_down_stops_everything() {
        let (f, s) = setup(24, true, options(), vec![model("a", 8), model("b", 8)]);
        ask(&f, &s, "a", 10).await.unwrap();
        let waiting = tokio::spawn({
            let s = s.clone();
            async move { s.acquire("b").await.map(|_| ()) }
        });
        tokio::time::sleep(Duration::from_millis(100)).await;
        s.shutdown().await;
        assert_eq!(waiting.await.unwrap().unwrap_err().code, "local_models_stopping");
        assert!(f.world.lock().on_gpu.is_empty());
        assert_eq!(s.acquire("a").await.err().unwrap().status, 503);
    }

    #[tokio::test(start_paused = true)]
    async fn many_requests_at_once() {
        use rand::{Rng, SeedableRng};
        for (seed, parks) in [(1u64, true), (2, false), (3, true), (4, false)] {
            let models = vec![model("a", 14), model("b", 14), model("c", 6), model("d", 6), model("e", 20)];
            let (f, s) = setup(24, parks, options(), models);
            let mut tasks = Vec::new();
            for n in 0..60u64 {
                let (f, s) = (f.clone(), s.clone());
                tasks.push(tokio::spawn(async move {
                    let mut rng = rand::rngs::StdRng::seed_from_u64(seed * 1000 + n);
                    let mut longest = 0;
                    for _ in 0..8 {
                        tokio::time::sleep(Duration::from_millis(rng.gen_range(0..20_000))).await;
                        let id = ["a", "b", "c", "d", "e"][rng.gen_range(0..5)];
                        longest = longest.max(ask(&f, &s, id, rng.gen_range(1..4_000)).await.unwrap());
                    }
                    longest
                }));
            }
            let mut longest = 0;
            for t in tasks {
                longest = longest.max(t.await.unwrap());
            }
            assert!(longest < 120_000, "somebody waited {longest} ms (seed {seed})");
            assert!(!f.world.lock().log.contains(&"out of memory".to_string()));
        }
    }
}
