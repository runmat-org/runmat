//! Live run progress for local CLI runs.
//!
//! With `RUNMAT_FEA_PROGRESS=json`, a local `runmat run` of a `.fea` study writes each progress event to
//! standard error as one JSON object per line, prefixed with the milliseconds since the run
//! started (`{"t_ms":1234,"event":{...}}`). Standard output keeps only the run result.
//!
//! Without that variable, a study with one analysis names each step on standard error when it
//! begins, if standard error is a terminal that does not already show the run log.
use runmat_analysis_fea::progress::rate::HEARTBEAT_METADATA;
use runmat_analysis_fea::{FeaProgressEvent, FeaProgressPhase, FeaProgressStatus};
use runmat_execution::cancellation::CancellationToken;
use std::collections::BTreeSet;
use std::io::{IsTerminal as _, Write as _};
use std::sync::{Arc, Mutex};

pub(super) const PROGRESS_ENV: &str = "RUNMAT_FEA_PROGRESS";

pub(super) fn observer_from_env() -> Option<runmat_execution_runner_native::LocalFeaProgressObserver>
{
    if std::env::var(PROGRESS_ENV).ok()? != "json" {
        return None;
    }
    let started = std::time::Instant::now();
    Some(Arc::new(move |event| {
        let line = serde_json::json!({
            "t_ms": started.elapsed().as_millis() as u64,
            "event": event,
        });
        let _ = writeln!(std::io::stderr().lock(), "{line}");
    }))
}

/// Prints one line per step of a local study, or nothing where the output is read by a program,
/// goes to a file, or already names the steps. Nothing follows once `stop` is cancelled.
pub(super) fn terminal_steps(
    study: &runmat_analysis_language::ResolvedAnalysisStudy,
    json: bool,
    stop: CancellationToken,
) -> Option<runmat_execution_runner_native::LocalFeaProgressObserver> {
    if json
        || !std::io::stderr().is_terminal()
        || crate::observability::terminal_shows("runmat::solve", log::Level::Info)
        || !runmat_execution_runner_native::runs_one_staged_analysis(study)
    {
        return None;
    }
    let steps = Mutex::new(StepLines::default());
    Some(Arc::new(move |event| {
        let mut steps = steps.lock().unwrap_or_else(|error| error.into_inner());
        if let Some(line) = steps.begin(&event) {
            show(&mut std::io::stderr().lock(), &stop, &line);
        }
    }))
}

/// Writes one whole line. `terminal` must be locked: Ctrl-C cancels before it writes its own
/// message, so a line that finds the run uncancelled here comes before that message.
fn show(terminal: &mut impl std::io::Write, stop: &CancellationToken, line: &str) {
    if !stop.is_cancelled() {
        let _ = terminal.write_all(format!("{line}\n").as_bytes());
    }
}

/// The steps already shown. A coupled solve goes back and forth between assembly and solution,
/// so a step is shown only the first time it begins.
#[derive(Default)]
struct StepLines(BTreeSet<String>);

impl StepLines {
    fn begin(&mut self, event: &FeaProgressEvent) -> Option<String> {
        if !matches!(
            event.status,
            FeaProgressStatus::Started | FeaProgressStatus::Advanced
        ) || event.metadata.contains_key(HEARTBEAT_METADATA)
        {
            return None;
        }
        let line = match event.phase {
            FeaProgressPhase::GeometryLoad => "Loading the geometry",
            FeaProgressPhase::MeshPrep => "Meshing",
            FeaProgressPhase::ModelAssembly => "Assembling the equations",
            FeaProgressPhase::Solve => "Solving",
            // After the solve every step has a message of its own; counts belong to no new step.
            FeaProgressPhase::Postprocess | FeaProgressPhase::ArtifactPersistence
                if event.current.is_none() =>
            {
                event.message.as_str()
            }
            _ => return None,
        };
        self.0.insert(line.to_string()).then(|| line.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(
        phase: FeaProgressPhase,
        status: FeaProgressStatus,
        message: &str,
        count: Option<u64>,
    ) -> FeaProgressEvent {
        FeaProgressEvent {
            operation: "fea.typed_study".into(),
            phase,
            status,
            message: message.into(),
            current: count,
            total: count,
            fraction: None,
            metadata: Default::default(),
            solver: None,
        }
    }

    #[test]
    fn a_cancelled_run_shows_no_further_line() {
        let run = runmat_execution::cancellation::CancellationSource::new();
        let mut terminal = Vec::new();
        show(&mut terminal, &run.token(), "Meshing");
        run.cancel(runmat_execution::CancellationReason::User);
        show(&mut terminal, &run.token(), "Solving");
        assert_eq!(terminal, b"Meshing\n");
    }

    #[test]
    fn each_step_is_named_once_in_a_run_that_alternates() {
        use FeaProgressPhase::{ArtifactPersistence, ModelAssembly, Postprocess, Solve};
        use FeaProgressStatus::{Advanced, Completed, Started};
        let mut heartbeat = event(Postprocess, Advanced, "Still computing", None);
        heartbeat
            .metadata
            .insert(HEARTBEAT_METADATA.into(), "true".into());
        let mut steps = StepLines::default();
        let shown = [
            event(ModelAssembly, Started, "a", None),
            event(Solve, Started, "b", None),
            event(ModelAssembly, Advanced, "40 of 40 elements", Some(40)),
            event(Solve, Advanced, "Iteration 3", Some(3)),
            event(ModelAssembly, Advanced, "40 of 40 elements", Some(40)),
            event(Solve, Advanced, "Iteration 9", Some(9)),
            heartbeat,
            event(Postprocess, Advanced, "Computing fields", None),
            event(Postprocess, Advanced, "2 of 7", Some(2)),
            event(Solve, Completed, "Solved", Some(1)),
            event(Postprocess, Started, "Checking the results", None),
            event(Postprocess, Completed, "Results checked", None),
            event(ArtifactPersistence, Advanced, "Saving the results", None),
            event(ArtifactPersistence, Advanced, "Saving the results", None),
        ]
        .iter()
        .filter_map(|event| steps.begin(event))
        .collect::<Vec<_>>();
        assert_eq!(
            shown,
            [
                "Assembling the equations",
                "Solving",
                "Computing fields",
                "Checking the results",
                "Saving the results",
            ]
        );
    }
}
