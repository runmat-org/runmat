//! The processes a run has started, also those that left the process group of its leader.
//!
//! A process belongs to a run when its parent does, when it was seen to belong to it before, or
//! when it carries the launch nonce of the run in its environment. A process escapes only if it
//! clears its environment and loses its parent between two looks at the process table.
//!
//! On Windows the job object of the leader holds the whole tree, so nothing is collected here.
use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use sysinfo::{Pid, Process, ProcessRefreshKind, ProcessStatus, Signal, System, UpdateKind};

use crate::{AgentError, AgentResult};

/// How long an ended process may take to disappear.
const DISAPPEARANCE_BOUND: Duration = Duration::from_secs(5);
/// Every look finds the processes started before their parent stopped; one look usually suffices.
const MAXIMUM_LOOKS: usize = 100;

/// Reading the table takes longer the more threads the machine runs. The pause after each regular
/// look is this many times as long as the look, which keeps the cost below 5 % of one core.
const PAUSE_PER_LOOK: u32 = 20;

#[derive(Default)]
pub(super) struct ProcessTable {
    system: System,
    next_look: Option<Instant>,
    /// Processes that ended after the last look at all of them.
    gone: BTreeSet<Pid>,
}

fn details() -> ProcessRefreshKind {
    ProcessRefreshKind::new()
        .with_memory()
        .with_environ(UpdateKind::OnlyIfNotSet)
}

impl ProcessTable {
    /// Read the table for the regular check, unless the last look was too recent.
    pub(super) fn refresh_if_due(&mut self) -> bool {
        let started = Instant::now();
        if self.next_look.is_some_and(|next| started < next) {
            return false;
        }
        self.refresh();
        let ended = Instant::now();
        self.next_look = Some(ended + (ended - started) * PAUSE_PER_LOOK);
        true
    }

    pub(super) fn refresh(&mut self) {
        self.system.refresh_processes_specifics(details());
        self.gone.clear();
    }

    /// Between the looks at all processes, bring the table up to date for these processes and
    /// their children. A process that left its parent before anyone saw it is found by the next
    /// look at all of them.
    pub(super) fn refresh_for(&mut self, processes: impl Iterator<Item = Pid>) {
        if self.refresh_if_due() {
            return;
        }
        let mut waiting = processes.collect::<Vec<_>>();
        let mut seen = BTreeSet::new();
        while let Some(process) = waiting.pop() {
            if !seen.insert(process) {
                continue;
            }
            if self.system.refresh_process_specifics(process, details()) {
                self.gone.remove(&process);
                waiting.extend(children(process));
            } else {
                self.gone.insert(process);
            }
        }
    }

    pub(super) fn memory_bytes(&self, process_id: u32) -> Option<u64> {
        Some(self.system.process(Pid::from_u32(process_id))?.memory())
    }

    /// The memory of this machine and the part of it that a program can still get.
    pub(super) fn machine_memory_bytes(&mut self) -> (u64, u64) {
        self.system.refresh_memory();
        (self.system.total_memory(), self.system.available_memory())
    }

    /// Read the table with everything that identifies a process.
    pub(super) fn refresh_with(&mut self, identity: UpdateKind) {
        self.system.refresh_processes_specifics(
            ProcessRefreshKind::new()
                .with_exe(identity)
                .with_user(identity)
                .with_cmd(identity)
                .with_environ(identity),
        );
    }

    /// Read what identifies this one process.
    pub(super) fn look_at(&mut self, process: Pid) {
        let kind = ProcessRefreshKind::new().with_exe(UpdateKind::Always);
        self.system.refresh_process_specifics(process, kind);
    }

    pub(super) fn process(&self, process: Pid) -> Option<&Process> {
        self.system.process(process)
    }

    pub(super) fn living(&self) -> impl Iterator<Item = (Pid, &Process)> {
        let processes = self.system.processes().iter();
        processes
            .filter(|(_, process)| living(process))
            .map(|(id, process)| (*id, process))
    }

    /// Send `signal` to the process that started at `started`. The number is looked up again
    /// right before, because the system may have given it to another process since.
    fn signal(&mut self, process: Pid, started: u64, signal: Signal) {
        let kind = ProcessRefreshKind::new();
        if !self.system.refresh_process_specifics(process, kind) {
            return;
        }
        if let Some(process) = self.system.process(process) {
            if process.start_time() == started {
                process.kill_with(signal);
            }
        }
    }
}

pub(super) fn living(process: &Process) -> bool {
    process.thread_kind().is_none()
        && !matches!(
            process.status(),
            ProcessStatus::Zombie | ProcessStatus::Dead
        )
}

/// The children that the threads of a process started. Only Linux lists them.
fn children(process: Pid) -> Vec<Pid> {
    #[cfg(target_os = "linux")]
    {
        let Ok(threads) = std::fs::read_dir(format!("/proc/{process}/task")) else {
            return Vec::new();
        };
        threads
            .flatten()
            .filter_map(|thread| std::fs::read_to_string(thread.path().join("children")).ok())
            .flat_map(|children| {
                children
                    .split_whitespace()
                    .filter_map(|child| child.parse().ok())
                    .map(Pid::from_u32)
                    .collect::<Vec<_>>()
            })
            .collect()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = process;
        Vec::new()
    }
}

pub(super) struct Descendants {
    /// The environment entry, unique for each launch, that the leader was started with.
    marker: String,
    /// Each process with its start time, so that a reused process number is not taken for it.
    members: BTreeMap<Pid, u64>,
}

impl Descendants {
    pub(super) fn new(nonce_variable: &str, nonce: &str) -> Self {
        Self::with_marker(format!("{nonce_variable}={nonce}"))
    }

    pub(super) fn with_marker(marker: String) -> Self {
        Self {
            marker,
            members: BTreeMap::new(),
        }
    }

    pub(super) fn marker(&self) -> &str {
        &self.marker
    }

    pub(super) fn insert(&mut self, process: Pid, started: u64) {
        self.members.insert(process, started);
    }

    /// The numbers and names of the members, for the log.
    pub(super) fn names(&self, table: &ProcessTable) -> Vec<String> {
        let names = self.members.keys().map(|id| {
            let name = table.process(*id).map_or("ended", Process::name);
            format!("{id} ({name})")
        });
        names.collect()
    }

    /// Bring the members up to date and return the new ones. `leader` is the process the agent
    /// started, as long as it has not been reaped.
    pub(super) fn observe(&mut self, table: &ProcessTable, leader: Option<u32>) -> Vec<Pid> {
        if cfg!(windows) {
            return Vec::new();
        }
        let leader = leader.map(Pid::from_u32);
        let agent = Pid::from_u32(std::process::id());
        let processes = table.system.processes();
        self.members.retain(|id, started| {
            !table.gone.contains(id)
                && processes
                    .get(id)
                    .is_some_and(|process| living(process) && process.start_time() == *started)
        });
        let mut added = Vec::new();
        loop {
            let before = added.len();
            for (id, process) in processes {
                if Some(*id) == leader
                    || *id == agent
                    || table.gone.contains(id)
                    || self.members.contains_key(id)
                    || !living(process)
                {
                    continue;
                }
                let related = process.parent().is_some_and(|parent| {
                    Some(parent) == leader || self.members.contains_key(&parent)
                }) || process.environ().contains(&self.marker);
                if related {
                    self.members.insert(*id, process.start_time());
                    added.push(*id);
                }
            }
            if added.len() == before {
                return added;
            }
        }
    }

    pub(super) fn members(&self) -> impl Iterator<Item = Pid> + '_ {
        self.members.keys().copied()
    }

    /// How many processes the run had when its members were last observed, leader included.
    pub(super) fn process_count(&self) -> u64 {
        self.members.len() as u64 + 1
    }

    /// Stop the leader and all members, so that none starts another process unseen.
    pub(super) fn stop(&mut self, table: &mut ProcessTable, leader: u32) {
        if cfg!(windows) {
            return;
        }
        table.refresh();
        self.observe(table, Some(leader));
        let leader_id = Pid::from_u32(leader);
        // The leader is a child that has not been reaped, so its number cannot be another's.
        if let Some(started) = table.process(leader_id).map(Process::start_time) {
            table.signal(leader_id, started, Signal::Stop);
        }
        for (member, started) in &self.members {
            table.signal(*member, *started, Signal::Stop);
        }
        for _ in 0..MAXIMUM_LOOKS {
            table.refresh();
            let added = self.observe(table, Some(leader));
            if added.is_empty() {
                return;
            }
            for member in added {
                table.signal(member, self.members[&member], Signal::Stop);
            }
        }
    }

    /// End all members, also those whose parent has ended since the last look.
    ///
    /// This comes before the group of the leader is ended: a member outside that group can be
    /// the parent of a process in it, and would keep the ended process in the process table.
    pub(super) fn kill(&mut self, table: &mut ProcessTable) {
        if cfg!(windows) {
            return;
        }
        table.refresh();
        self.observe(table, None);
        for (member, started) in &self.members {
            table.signal(*member, *started, Signal::Kill);
        }
    }

    /// End all members and wait until they are gone. The leader has ended before.
    pub(super) async fn end(&mut self, table: &mut ProcessTable) -> AgentResult<()> {
        let deadline = Instant::now() + DISAPPEARANCE_BOUND;
        loop {
            table.refresh();
            self.observe(table, None);
            if self.members.is_empty() {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(AgentError::AllocationRejected(format!(
                    "{} processes of the run did not end",
                    self.members.len()
                )));
            }
            for (member, started) in &self.members {
                table.signal(*member, *started, Signal::Kill);
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regular_looks_pause_in_proportion_to_their_cost() {
        let mut table = ProcessTable::default();
        let started = Instant::now();
        assert!(table.refresh_if_due());
        let look = started.elapsed();
        let next = table.next_look.unwrap();
        assert!(next <= started + look * (PAUSE_PER_LOOK + 1));
        // A look that ends a run is never put off.
        table.next_look = Some(Instant::now() + Duration::from_secs(600));
        assert!(!table.refresh_if_due());
        table.refresh();
        assert!(table.memory_bytes(std::process::id()).is_some());
    }
}
