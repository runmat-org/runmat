use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use runmat_execution::value::{
    ExceptionFrameSource, ExceptionValue, InlineValue, ValueLimits, ValuePayload,
};
use runmat_execution::Digest;
use serde::{Deserialize, Serialize};

use crate::discovery::FrozenTestRunSnapshot;
use crate::event::TestEventPayload;
use crate::identity::TestId;
use crate::plan::TestPlan;

use super::{ParallelTestAssignment, SettledParallelAssignment};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TestEvidenceOptions {
    pub diagnostic_records: bool,
    pub passing_diagnostics: bool,
}

impl TestEvidenceOptions {
    pub fn validate(self) -> Result<(), &'static str> {
        if self.passing_diagnostics && !self.diagnostic_records {
            return Err("passing diagnostics require observed diagnostic recording");
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ObservedTestDuration {
    pub test_id: TestId,
    pub seconds: u64,
    pub nanoseconds: u32,
}

impl ObservedTestDuration {
    pub fn new(test_id: TestId, duration: Duration) -> Self {
        Self {
            test_id,
            seconds: duration.as_secs(),
            nanoseconds: duration.subsec_nanos(),
        }
    }

    pub fn duration(&self) -> Option<Duration> {
        (self.nanoseconds < 1_000_000_000).then(|| Duration::new(self.seconds, self.nanoseconds))
    }
}

/// Exact frozen source binding for one detached presentation-only frame.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TestExceptionSource {
    pub owner_identity: String,
    pub relative_path: String,
    pub content_revision: Digest,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PortableTestException {
    pub event_sequence: u64,
    pub exception: ExceptionValue,
    /// One slot per frame. A source-less frame never receives a source ordinal.
    pub sources: Vec<Option<TestExceptionSource>>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ObservedTestAssignment {
    pub settlement: SettledParallelAssignment,
    pub durations: Vec<ObservedTestDuration>,
    pub exceptions: Vec<PortableTestException>,
}

impl ObservedTestAssignment {
    pub fn validate(
        &self,
        snapshot: &FrozenTestRunSnapshot,
        plan: &TestPlan,
        assignment: &ParallelTestAssignment,
        options: TestEvidenceOptions,
    ) -> Result<(), String> {
        options.validate()?;
        self.settlement.check_selection(plan, assignment)?;
        if snapshot.program_revision != plan.program_revision {
            return Err("observed test receipt has a different frozen program revision".into());
        }
        let attempts = self.settlement.attempts();
        let ids = attempts
            .iter()
            .map(|attempt| &attempt.test_id)
            .collect::<BTreeSet<_>>();
        let mut measured = BTreeSet::new();
        for duration in &self.durations {
            if !ids.contains(&duration.test_id)
                || !measured.insert(&duration.test_id)
                || duration.duration().is_none()
            {
                return Err(
                    "observed test duration has a foreign, invalid or duplicate case".into(),
                );
            }
        }
        let events = self.settlement.events();
        if attempts.iter().any(|attempt| {
            !attempt.artifacts.is_empty()
                || attempt
                    .diagnostics
                    .iter()
                    .any(super::Diagnostic::has_local_artifact_receipts)
        }) || events.iter().any(|event| match &event.payload {
            TestEventPayload::Artifact { .. } => true,
            TestEventPayload::Diagnostic { diagnostic, .. }
            | TestEventPayload::Qualification { diagnostic, .. } => {
                diagnostic.has_local_artifact_receipts()
            }
            _ => false,
        }) {
            return Err(
                "observed native tests cannot publish worker-local artifact authority".into(),
            );
        }
        let expected = events.iter().filter_map(|event| match &event.payload {
            TestEventPayload::Diagnostic { diagnostic, .. }
                if options.diagnostic_records
                    && diagnostic.identifier == "runmat:test:UncaughtError" =>
            {
                Some(event.sequence)
            }
            _ => None,
        });
        if !expected.eq(self
            .exceptions
            .iter()
            .map(|evidence| evidence.event_sequence))
        {
            return Err("exception records differ from the selected diagnostic events".into());
        }
        let selected = snapshot
            .sources
            .iter()
            .map(|source| {
                (
                    (
                        source.owner_identity.as_str(),
                        source.relative_path.as_str(),
                    ),
                    source.content.as_str(),
                )
            })
            .collect::<BTreeMap<_, _>>();
        for captured in &self.exceptions {
            captured.validate(&selected)?;
        }
        Ok(())
    }
}

impl PortableTestException {
    fn validate(&self, sources: &BTreeMap<(&str, &str), &str>) -> Result<(), String> {
        ValuePayload::Inline(Box::new(InlineValue::Exception(self.exception.clone())))
            .validate_for_graph_sources(ValueLimits::default(), None)
            .map_err(|error| error.to_string())?;
        let metadata = self
            .exception
            .runtime
            .as_ref()
            .filter(|_| self.exception.causes.is_empty())
            .ok_or("test exception is missing portable original diagnostic metadata")?;
        if self.sources.len() != metadata.call_frames.len() {
            return Err("test exception frame bindings differ from its stack".into());
        }
        for (frame, binding) in metadata.call_frames.iter().zip(&self.sources) {
            match (&frame.source, binding) {
                (ExceptionFrameSource::Unknown, None) => {}
                (ExceptionFrameSource::Detached(presentation), Some(binding)) => {
                    let content = sources
                        .get(&(
                            binding.owner_identity.as_str(),
                            binding.relative_path.as_str(),
                        ))
                        .ok_or("test exception frame is outside the frozen source set")?;
                    if Digest::sha256(content.as_bytes()) != binding.content_revision
                        || presentation.display_name != binding.relative_path
                        || diagnostic_location(content, frame.span)?
                            != (presentation.line, presentation.column)
                    {
                        return Err("test exception frame differs from its immutable source".into());
                    }
                }
                _ => return Err("test exception frame has unverified source authority".into()),
            }
        }
        Ok(())
    }
}

fn diagnostic_location(
    content: &str,
    span: Option<(u64, u64)>,
) -> Result<(Option<u64>, Option<u64>), String> {
    let Some((offset, _)) = span else {
        return Ok((None, None));
    };
    let offset =
        usize::try_from(offset).map_err(|_| "test exception frame exceeds supported offsets")?;
    let prefix = content
        .as_bytes()
        .get(..offset)
        .ok_or("test exception frame is outside its source")?;
    let line = prefix.iter().filter(|byte| **byte == b'\n').count() as u64 + 1;
    let column = prefix
        .iter()
        .rev()
        .take_while(|byte| **byte != b'\n')
        .count() as u64
        + 1;
    Ok((Some(line), Some(column)))
}
