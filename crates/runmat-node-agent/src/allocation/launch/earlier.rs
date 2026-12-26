//! What a node agent writes down about its runs, so that the next one can end them.
//!
//! If the node agent is killed, its runs may go on: nobody counts what they use or ends them at
//! their time, and the server may give their place away. The next node agent ends them first.
//!
//! A process number alone never decides, because the system uses numbers again. The start time,
//! the program and the process group must be the same as well. Without a record, the user, the
//! state directory and a launch number in the environment, and the start argument decide. What cannot be recognized with
//! certainty is left alone and logged.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use runmat_process_host::HiddenMode;
use sysinfo::{Pid, Process, UpdateKind};

use super::descendants::{living, Descendants, ProcessTable};
use super::{DRIVER_NONCE, IDENTITY_FILE, WORKER_NONCE};
use crate::{own_state, AgentError, AgentResult};

/// The system computes the start of a process from its own start, which can move by a second.
const START_TOLERANCE_SECONDS: u64 = 2;

/// The extension of the file with the first start of a driver.
const STARTED: &str = "started";

#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct Record {
    #[serde(flatten)]
    run: EarlierRun,
    process_id: u32,
    started_at_seconds: u64,
    program: PathBuf,
    process_group: Option<u32>,
    /// The environment entry that only the processes of this launch have.
    marker: String,
}

/// A run of an earlier node agent, of which no process is left.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EarlierRun {
    pub allocation_id: String,
    pub driver: bool,
}

/// The directory with one file for each run that has not been retired.
#[derive(Clone)]
pub(super) struct Records(PathBuf);

impl Records {
    pub(super) fn new(state_directory: &Path) -> Self {
        Self(state_directory.join("run-processes"))
    }

    fn path(&self, allocation_id: &str) -> PathBuf {
        self.0.join(format!("{allocation_id}.json"))
    }

    /// Write down the leader that was just started. One that has ended already needs no record.
    pub(super) fn write(
        &self,
        table: &mut ProcessTable,
        run: EarlierRun,
        process_id: u32,
        marker: &str,
    ) -> AgentResult<()> {
        let pid = Pid::from_u32(process_id);
        table.look_at(pid);
        let Some((process, program)) = table
            .process(pid)
            .and_then(|process| Some((process, process.exe()?.to_owned())))
        else {
            return Ok(());
        };
        let record = Record {
            process_id,
            started_at_seconds: process.start_time(),
            program,
            process_group: runmat_process_host::process_group(process_id),
            marker: marker.to_owned(),
            run,
        };
        let path = self.path(&record.run.allocation_id);
        own_state(&path, self.publish(&path, &record))
    }

    fn publish(&self, path: &Path, record: &impl serde::Serialize) -> AgentResult<()> {
        std::fs::create_dir_all(&self.0)?;
        let staged = path.with_extension("pending");
        let mut file = std::fs::File::create(&staged)?;
        std::io::Write::write_all(&mut file, &serde_json::to_vec(record)?)?;
        file.sync_all()?;
        runmat_process_host::durable_file::publish_synced_file(&staged, path)?;
        Ok(())
    }

    pub(super) fn remove(&self, allocation_id: &str) -> AgentResult<()> {
        let path = self.path(allocation_id);
        match std::fs::remove_file(&path) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                own_state(path, Err(error.into()))
            }
            _ => Ok(()),
        }
    }

    /// When a driver was first started for this allocation, which is now unless it is written
    /// down. A later start on the same allocation, also by another node agent, does not get the
    /// cluster time again.
    pub(super) fn first_start(&self, allocation_id: &str, now_millis: i64) -> AgentResult<i64> {
        let path = self.0.join(format!("{allocation_id}.{STARTED}"));
        let written = match std::fs::read_to_string(&path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            written => own_state(&path, written.map_err(AgentError::from))?
                .parse()
                .ok(),
        };
        if let Some(earlier) = written.filter(|earlier| *earlier <= now_millis) {
            return Ok(earlier);
        }
        own_state(&path, self.publish(&path, &now_millis))?;
        Ok(now_millis)
    }

    pub(super) fn forget_starts(&self, kept: impl Fn(&str) -> bool) -> AgentResult<()> {
        let entries = match std::fs::read_dir(&self.0) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            entries => own_state(&self.0, entries.map_err(AgentError::from))?,
        };
        for entry in entries {
            let path = own_state(&self.0, entry.map_err(AgentError::from))?.path();
            let id = path.file_stem().and_then(|id| id.to_str());
            let started = path
                .extension()
                .is_some_and(|extension| extension == STARTED);
            if started && id.is_some_and(|id| !kept(id)) {
                own_state(&path, std::fs::remove_file(&path).map_err(AgentError::from))?;
            }
        }
        Ok(())
    }

    fn read(&self) -> AgentResult<Vec<Record>> {
        let entries = match std::fs::read_dir(&self.0) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            entries => entries?,
        };
        let mut records = Vec::new();
        for entry in entries {
            let path = entry?.path();
            if path.extension().is_none_or(|extension| extension != "json") {
                continue;
            }
            match std::fs::read(&path)
                .map_err(AgentError::from)
                .and_then(|bytes| Ok(serde_json::from_slice(&bytes)?))
            {
                Ok(record) => records.push(record),
                Err(error) => eprintln!(
                    "the record {} of an earlier run cannot be read, so its processes are left \
                     alone: {error}",
                    path.display()
                ),
            }
        }
        Ok(records)
    }
}

/// How a node agent ends the runs of an earlier one.
#[async_trait::async_trait]
pub trait EarlierRuns: Send + Sync {
    /// See `end_earlier_runs`.
    async fn end(
        &mut self,
        state_directory: &Path,
        runmat_executable: &Path,
    ) -> AgentResult<(Vec<EarlierRun>, Option<AgentError>)>;
}

pub struct SystemProcesses;

#[async_trait::async_trait]
impl EarlierRuns for SystemProcesses {
    async fn end(
        &mut self,
        state_directory: &Path,
        runmat_executable: &Path,
    ) -> AgentResult<(Vec<EarlierRun>, Option<AgentError>)> {
        end_earlier_runs(state_directory, runmat_executable).await
    }
}

/// End the runs of an earlier node agent. Returns those that have no process any more, and the
/// error if others still have one. The caller must own the state directory, so that no other node agent has runs in it.
///
/// On Windows the system ends the runs together with the node agent.
pub async fn end_earlier_runs(
    state_directory: &Path,
    runmat_executable: &Path,
) -> AgentResult<(Vec<EarlierRun>, Option<AgentError>)> {
    let mut table = ProcessTable::default();
    table.refresh_with(UpdateKind::OnlyIfNotSet);
    let mut ended = Vec::new();
    let mut failure = None;
    let records = Records::new(state_directory);
    // Its presence tells an installer that this node agent writes records.
    own_state(
        &records.0,
        std::fs::create_dir_all(&records.0).map_err(AgentError::from),
    )?;
    for record in own_state(&records.0, records.read())? {
        let mut processes = Descendants::with_marker(record.marker.clone());
        let pid = Pid::from_u32(record.process_id);
        if let Some(process) = table.process(pid).filter(|process| living(process)) {
            if is_recorded(&record, process) {
                processes.insert(pid, process.start_time());
            } else {
                eprintln!(
                    "process {pid} is left alone: it is not the one that run {} was started as",
                    record.run.allocation_id
                );
            }
        }
        match end(&mut table, processes, &record.run.allocation_id).await {
            Ok(()) => ended.push(record.run),
            Err(error) => failure = Some(error),
        }
    }
    // A node agent before this record existed left nothing but the environment of its runs.
    for (run, marker, pid, started) in unrecorded(&table, state_directory) {
        let mut processes = Descendants::with_marker(marker);
        processes.insert(pid, started);
        match end(&mut table, processes, &run.allocation_id).await {
            Ok(()) => ended.push(run),
            Err(error) => failure = Some(error),
        }
    }
    if failure.is_none() {
        report_uncertain(&mut table, state_directory, runmat_executable);
    }
    Ok((ended, failure))
}

/// The programs of cluster runs that a node agent has started and that still run, for example
/// before its service is replaced. `None` if the system cannot tell: Windows does not show those
/// of a node agent that wrote no records.
pub fn active_runs(state_directory: &Path) -> AgentResult<Option<Vec<EarlierRun>>> {
    let records = Records::new(state_directory);
    if cfg!(windows) && !records.0.is_dir() {
        return Ok(None);
    }
    let mut table = ProcessTable::default();
    table.refresh_with(UpdateKind::OnlyIfNotSet);
    let recorded = own_state(&records.0, records.read())?
        .into_iter()
        .filter(|record| {
            table
                .process(Pid::from_u32(record.process_id))
                .is_some_and(|process| living(process) && is_recorded(record, process))
        })
        .map(|record| record.run);
    let unrecorded = unrecorded(&table, state_directory);
    let runs = recorded
        .chain(unrecorded.into_iter().map(|(run, ..)| run))
        .map(|run| (run.allocation_id.clone(), run))
        .collect::<BTreeMap<_, _>>();
    Ok(Some(runs.into_values().collect()))
}

/// Forget runs that no node agent has to end any more.
pub fn forget_earlier_runs(state_directory: &Path, runs: &[EarlierRun]) -> AgentResult<()> {
    let records = Records::new(state_directory);
    runs.iter()
        .try_for_each(|run| records.remove(&run.allocation_id))
}

async fn end(
    table: &mut ProcessTable,
    mut processes: Descendants,
    allocation_id: &str,
) -> AgentResult<()> {
    processes.observe(table, None);
    let names = processes.names(table);
    if names.is_empty() {
        return Ok(());
    }
    processes.end(table).await?;
    for name in names {
        eprintln!("allocation {allocation_id}: ended {name}, left behind by an earlier node agent");
    }
    Ok(())
}

fn is_recorded(record: &Record, process: &Process) -> bool {
    process.start_time().abs_diff(record.started_at_seconds) <= START_TOLERANCE_SECONDS
        && runs_program(process, &record.program)
        && runmat_process_host::process_group(record.process_id) == record.process_group
}

/// Whether `process` runs `program`, also when the file has been replaced since by an update.
fn runs_program(process: &Process, program: &Path) -> bool {
    process.exe().is_some_and(|running| {
        let running = running.to_string_lossy();
        Path::new(running.trim_end_matches(" (deleted)")) == program
    })
}

/// `None` if the system does not show the user.
fn is_of_this_user(table: &ProcessTable, process: &Process) -> Option<bool> {
    let own = table.process(Pid::from_u32(std::process::id()))?;
    Some(own.user_id()? == process.user_id()?)
}

/// The part of `environment` after `prefix`, up to the next `/`.
fn allocation_of<'a>(environment: &'a [String], prefix: &str) -> Option<&'a str> {
    let sandbox = environment
        .iter()
        .find_map(|entry| entry.strip_prefix(prefix))?;
    sandbox.split('/').next().filter(|id| !id.is_empty())
}

fn sandbox_prefix(state_directory: &Path) -> String {
    let allocations = state_directory.join("allocations");
    format!("{IDENTITY_FILE}={}/", allocations.display())
}

/// What a process without a record is, as far as the system shows it.
#[derive(Debug, PartialEq)]
enum Unrecorded {
    /// The program that a node agent with this state directory started for a run, and its
    /// environment entry with the launch number.
    Leader(EarlierRun, String),
    /// Perhaps a part of an earlier run, but not certainly, for this reason.
    Uncertain(&'static str),
    Other,
}

/// The program file may be any, because an update by hand can put the new RunMat elsewhere.
/// `environment` and `arguments` are empty if the system does not show them.
fn recognize(
    of_this_user: Option<bool>,
    environment: &[String],
    arguments: &[String],
    prefix: &str,
    runs_runmat: bool,
) -> Unrecorded {
    if of_this_user == Some(false) {
        return Unrecorded::Other;
    }
    let started_as = |mode: HiddenMode| {
        arguments.len() > 1 && arguments.last().is_some_and(|last| last == mode.marker())
    };
    let [driver, worker] = [HiddenMode::ExecutionDriver, HiddenMode::ExecutionWorker];
    if environment.is_empty() {
        return if runs_runmat || started_as(driver) || started_as(worker) {
            Unrecorded::Uncertain("the system does not show its environment")
        } else {
            Unrecorded::Other
        };
    }
    let Some(allocation_id) = allocation_of(environment, prefix) else {
        return Unrecorded::Other;
    };
    if of_this_user.is_none() {
        return Unrecorded::Uncertain("the system does not show its user");
    }
    let launch = [(DRIVER_NONCE, driver), (WORKER_NONCE, worker)]
        .into_iter()
        .find_map(|(name, mode)| {
            let entry = environment
                .iter()
                .find(|entry| entry.split('=').next() == Some(name))?;
            Some((entry, mode))
        });
    let Some((marker, mode)) = launch else {
        return Unrecorded::Uncertain("it has no launch number");
    };
    if arguments.is_empty() {
        return Unrecorded::Uncertain("the system does not show its arguments");
    }
    if !started_as(mode) {
        return Unrecorded::Uncertain("a node agent starts its programs with another argument");
    }
    let run = EarlierRun {
        allocation_id: allocation_id.to_owned(),
        driver: mode == driver,
    };
    Unrecorded::Leader(run, marker.clone())
}

/// The programs of runs without a record.
fn unrecorded(table: &ProcessTable, state_directory: &Path) -> Vec<(EarlierRun, String, Pid, u64)> {
    let prefix = sandbox_prefix(state_directory);
    let agent = Pid::from_u32(std::process::id());
    let others = table.living().filter(|(pid, _)| *pid != agent);
    others
        .filter_map(|(pid, process)| {
            let user = is_of_this_user(table, process);
            match recognize(user, process.environ(), process.cmd(), &prefix, false) {
                Unrecorded::Leader(run, marker) => Some((run, marker, pid, process.start_time())),
                _ => None,
            }
        })
        .collect()
}

/// Log what may belong to an earlier run, but not certainly.
fn report_uncertain(table: &mut ProcessTable, state_directory: &Path, runmat_executable: &Path) {
    table.refresh_with(UpdateKind::OnlyIfNotSet);
    let prefix = sandbox_prefix(state_directory);
    for (pid, process) in table.living() {
        if pid.as_u32() == std::process::id() {
            continue;
        }
        let user = is_of_this_user(table, process);
        let runs_runmat = runs_program(process, runmat_executable);
        if let Unrecorded::Uncertain(reason) =
            recognize(user, process.environ(), process.cmd(), &prefix, runs_runmat)
        {
            eprintln!(
                "process {pid} ({}) may belong to an earlier node agent, but this is not certain, \
                 so it is left alone: {reason}",
                process.name()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_process_without_a_record_is_ended_only_if_everything_is_shown_and_fits() {
        let prefix = sandbox_prefix(Path::new("/state"));
        let text = |entries: &[&str]| entries.iter().map(|e| e.to_string()).collect::<Vec<_>>();
        let sandbox = format!("{prefix}lease-1/endpoint-identity.json");
        let elsewhere = sandbox.replace("/state/", "/state-of-another/");
        let number = format!("{DRIVER_NONCE}=7");
        let environment = text(&["HOME=/", &sandbox, &number]);
        let driver = HiddenMode::ExecutionDriver.marker();
        let arguments = text(&["/old/runmat", driver]);
        let own = Some(true);
        let look = |user, environment: &[String], arguments: &[String]| {
            recognize(user, environment, arguments, &prefix, false)
        };

        let run = EarlierRun {
            allocation_id: "lease-1".into(),
            driver: true,
        };
        assert_eq!(
            look(own, &environment, &arguments),
            Unrecorded::Leader(run, number.clone())
        );

        let worker = HiddenMode::ExecutionWorker.marker();
        for (user, environment, arguments) in [
            // Not shown.
            (None, environment.clone(), arguments.clone()),
            (own, Vec::new(), arguments.clone()),
            (own, environment.clone(), Vec::new()),
            // Something else.
            (own, text(&[sandbox.as_str()]), arguments.clone()),
            (own, environment.clone(), text(&["/old/runmat"])),
            (own, environment.clone(), text(&["/old/runmat", "run.m"])),
            (own, environment.clone(), text(&["/old/runmat", worker])),
        ] {
            let found = look(user, &environment, &arguments);
            assert!(matches!(found, Unrecorded::Uncertain(_)), "{found:?}");
        }
        for (user, environment) in [
            (Some(false), environment.clone()),
            (own, text(&[elsewhere.as_str(), number.as_str()])),
        ] {
            assert_eq!(look(user, &environment, &arguments), Unrecorded::Other);
        }
    }
}
