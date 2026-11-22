use crate::coverage::CoverageFragment;
use crate::event::TestEvent;
use crate::identity::{FixtureGroupId, TestId};
use crate::plan::TestPlan;
use serde::{Deserialize, Serialize};

use super::{AttemptResult, ClassGroupExecution};

/// Select exactly one physical assignment in an immutable test plan.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Deserialize, Serialize)]
#[serde(
    tag = "kind",
    content = "id",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum ParallelTestAssignment {
    Case(TestId),
    Class(FixtureGroupId),
}

impl ParallelTestAssignment {
    pub fn validate(&self, plan: &TestPlan) -> Result<(), &'static str> {
        let mut groups = plan.suites.iter().flat_map(|suite| &suite.fixture_groups);
        let selected = match self {
            Self::Case(id) => groups.find(|group| {
                !group.requires_class_owned_attempt()
                    && group.tests.iter().any(|case| &case.id == id)
            }),
            Self::Class(id) => {
                groups.find(|group| &group.id == id && group.requires_class_owned_attempt())
            }
        };
        selected
            .ok_or("test assignment has no matching independent case or complete class group")?
            .require_executable_fixtures()
            .map_err(|_| "test assignment requires a nonportable fixture instance")
    }
}

/// Settlement from the selected pool. The class-group and single-case
/// worker artifact formats are distinct and unchanged by suite scheduling.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(
    tag = "kind",
    content = "receipt",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum SettledParallelAssignment {
    Case {
        result: AttemptResult,
        events: Vec<TestEvent>,
        coverage: Vec<CoverageFragment>,
    },
    Class(ClassGroupExecution),
}

impl SettledParallelAssignment {
    pub fn attempts(&self) -> &[AttemptResult] {
        match self {
            Self::Case { result, .. } => std::slice::from_ref(result),
            Self::Class(class) => &class.results,
        }
    }

    pub fn events(&self) -> &[TestEvent] {
        match self {
            Self::Case { events, .. } => events,
            Self::Class(class) => &class.events,
        }
    }

    pub fn check_selection(
        &self,
        plan: &TestPlan,
        assignment: &ParallelTestAssignment,
    ) -> Result<(), &'static str> {
        match (self, assignment) {
            (Self::Class(result), ParallelTestAssignment::Class(group)) => {
                result.check_selection(plan, group, 1)
            }
            (
                Self::Case {
                    result,
                    events,
                    coverage,
                },
                ParallelTestAssignment::Case(id),
            ) if &result.test_id == id && result.attempt == 1 => {
                super::class_group::check_events_and_coverage(
                    plan,
                    1,
                    std::slice::from_ref(result),
                    events,
                    coverage,
                )
            }
            _ => Err("worker returned a different test assignment"),
        }
    }
}
