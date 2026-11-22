use serde::{Deserialize, Serialize};

use crate::coverage::CoverageFragment;
use crate::event::{TestEvent, TestEventPayload};
use crate::identity::{FixtureGroupId, RunId};
use crate::plan::TestPlan;

use super::AttemptResult;

/// An ordered, settled class activation. Teardown completes before this
/// receipt is published; the individual attempts never leave the worker
/// as independent work.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClassGroupExecution {
    pub run_id: RunId,
    pub group_id: FixtureGroupId,
    pub attempt: u32,
    pub results: Vec<AttemptResult>,
    pub events: Vec<TestEvent>,
    pub coverage: Vec<CoverageFragment>,
}

impl ClassGroupExecution {
    /// Cross the host boundary only with exactly the cases admitted for
    /// this ordered group, including terminal cancellation receipts.
    pub fn check_selection(
        &self,
        plan: &TestPlan,
        group_id: &FixtureGroupId,
        attempt: u32,
    ) -> Result<(), &'static str> {
        let group = plan
            .suites
            .iter()
            .flat_map(|suite| &suite.fixture_groups)
            .find(|group| &group.id == group_id)
            .ok_or("class group receipt names an absent group")?;
        if &self.group_id != group_id
            || self.run_id != plan.run_id
            || self.attempt != attempt
            || attempt == 0
            || !group.requires_class_owned_attempt()
            || self.results.len() != group.tests.len()
            || self
                .results
                .iter()
                .zip(&group.tests)
                .any(|(result, test)| result.test_id != test.id || result.attempt != attempt)
        {
            return Err("class group receipt differs from its ordered selected attempts");
        }
        check_events_and_coverage(plan, attempt, &self.results, &self.events, &self.coverage)
    }
}

pub(super) fn check_events_and_coverage(
    plan: &TestPlan,
    attempt_ordinal: u32,
    results: &[AttemptResult],
    events: &[TestEvent],
    coverage: &[CoverageFragment],
) -> Result<(), &'static str> {
    let selected = results
        .iter()
        .map(|result| &result.test_id)
        .collect::<std::collections::BTreeSet<_>>();
    let mut finished = results.iter();
    for (sequence, event) in events.iter().enumerate() {
        if event.run_id != plan.run_id || event.sequence != sequence as u64 {
            return Err("test assignment receipt has foreign or out-of-order events");
        }
        match &event.payload {
            TestEventPayload::TestStarted { test_id, attempt }
            | TestEventPayload::PhaseStarted {
                test_id, attempt, ..
            }
            | TestEventPayload::PhaseFinished {
                test_id, attempt, ..
            }
            | TestEventPayload::Qualification {
                test_id, attempt, ..
            }
            | TestEventPayload::Diagnostic {
                test_id, attempt, ..
            }
            | TestEventPayload::Output {
                test_id, attempt, ..
            }
            | TestEventPayload::Artifact {
                test_id, attempt, ..
            } if *attempt == attempt_ordinal && selected.contains(test_id) => {}
            TestEventPayload::TestFinished { result } if finished.next() == Some(result) => {}
            _ => return Err("test assignment receipt has an event outside its admitted cases"),
        }
    }
    if finished.next().is_some() {
        return Err("test assignment receipt omits a terminal case event");
    }
    let revision = plan.program_revision.canonical_identity();
    if coverage
        .iter()
        .any(|fragment| fragment.program_revision != revision)
    {
        return Err("test assignment coverage differs from the selected program revision");
    }
    Ok(())
}
