//! Pulls that are under way, for the admin routes; and what they share with the command
//! line: working out a pull for this machine, and doing it.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;
use serde_json::{json, Value};

use super::config::Config;
use super::download::{Progress, STOPPED};
use super::engine::{self, Machine};
use super::hub::Hub;
use super::programs;
use super::pull::{self, Plan, Planner, Room, Wish};
use super::store::{self, Kind};

/// Finished pulls that are still shown.
const KEPT: usize = 50;

/// What models may use here.
pub fn room(config: &Config, machine: &Machine) -> Room {
    let (ram, _) = engine::system_memory();
    let on_cpu = machine.on_cpu();
    let largest = machine.devices.iter().map(|d| d.total).max().unwrap_or(0);
    let card = if on_cpu { ram / 10 * 7 } else { largest.saturating_sub(config.gpu_reserve) };
    Room { card: config.gpu_memory.map_or(card, |most| most.min(card)), ram, on_cpu }
}

/// The address of Hugging Face and the user's token come from the environment each time:
/// a token can be added while the gateway runs (`hf auth login`).
pub fn hub() -> Result<Hub, String> {
    Hub::new(&|name| std::env::var(name).ok())
}

pub async fn plan(hub: &Hub, config: &Config, machine: &Machine, wish: &Wish) -> Result<Plan, String> {
    let taken = store::records(&config.downloads);
    Planner::new(hub, room(config, machine)).plan(wish, &taken).await
}

/// The plan as it is shown, with the program that comes along.
pub fn shown(plan: &Plan, config: &Config, machine: &Machine) -> Value {
    let mut out = plan.to_json(&config.downloads);
    out["id"] = json!(format!("{}{}", config.prefix, plan.record.id));
    if let Some((name, bytes)) = programs::needs(config, machine, plan.record.kind.runner()) {
        out["program"] = json!({ "name": name, "bytes": bytes });
    }
    out
}

/// Gets the program first: it's the smaller download, and without it the model is no use.
pub async fn run(hub: &Hub, plan: &Plan, config: &Config, machine: &Machine, progress: &Arc<Progress>) -> Result<(), String> {
    programs::install(hub.http(), config, machine, plan.record.kind.runner(), progress).await?;
    pull::run(hub, plan, &config.downloads, progress).await
}

#[derive(Debug, Clone, PartialEq)]
enum State {
    Running,
    Done,
    Stopped,
    Failed(String),
}

pub struct Pull {
    number: u64,
    model: String,
    kind: Kind,
    source: String,
    progress: Arc<Progress>,
    state: Mutex<State>,
    begun: Instant,
}

impl Pull {
    fn running(&self) -> bool {
        *self.state.lock() == State::Running
    }

    pub fn show(&self) -> Value {
        let state = self.state.lock().clone();
        let (total, done) = (self.progress.total.load(Ordering::Relaxed), self.progress.done.load(Ordering::Relaxed));
        let mut out = json!({
            "pull": self.number,
            "model": self.model,
            "kind": self.kind,
            "source": self.source,
            "state": match &state { State::Running => "downloading", State::Done => "done", State::Stopped => "stopped", State::Failed(_) => "failed" },
            "bytes": total,
            "doneBytes": done.min(total),
        });
        if state == State::Running {
            out["seconds"] = json!(self.begun.elapsed().as_secs());
        }
        if let State::Failed(why) = state {
            out["error"] = json!(why);
        }
        out
    }
}

#[derive(Default)]
pub struct Pulls {
    list: Mutex<Vec<Arc<Pull>>>,
    last: AtomicU64,
}

impl Pulls {
    /// Starts a pull, or returns the one that gets the same model already. `after` runs
    /// when the model is there.
    pub fn start<F>(&self, hub: Hub, plan: Plan, config: Config, machine: Machine, after: F) -> Arc<Pull>
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        let model = format!("{}{}", config.prefix, plan.record.id);
        let mut list = self.list.lock();
        if let Some(same) = list.iter().find(|p| p.model == model && p.running()) {
            return same.clone();
        }
        let pull = Arc::new(Pull {
            number: self.last.fetch_add(1, Ordering::Relaxed) + 1,
            model,
            kind: plan.record.kind,
            source: plan.record.source.clone(),
            progress: Arc::default(),
            state: Mutex::new(State::Running),
            begun: Instant::now(),
        });
        while list.len() >= KEPT {
            let Some(i) = list.iter().position(|p| !p.running()) else { break };
            list.remove(i);
        }
        list.push(pull.clone());
        let this = pull.clone();
        tokio::spawn(async move {
            let result = run(&hub, &plan, &config, &machine, &this.progress).await;
            if result.is_ok() {
                after.await;
            }
            *this.state.lock() = match result {
                Ok(()) => {
                    tracing::info!("[LocalModels] {} was pulled in {} s.", this.model, this.begun.elapsed().as_secs());
                    State::Done
                }
                Err(why) if why.contains(STOPPED) => State::Stopped,
                Err(why) => {
                    tracing::warn!("[LocalModels] {} was not pulled: {why}", this.model);
                    State::Failed(why)
                }
            };
        });
        pull
    }

    pub fn show(&self) -> Vec<Value> {
        self.list.lock().iter().rev().map(|p| p.show()).collect()
    }

    /// Stops a pull. What it has stays for the next try.
    pub fn stop(&self, number: u64) -> bool {
        let list = self.list.lock();
        let found = list.iter().find(|p| p.number == number && p.running());
        found.map(|p| p.progress.stop()).is_some()
    }
}
