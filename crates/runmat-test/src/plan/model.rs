use runmat_execution::ProgramRevision;
use serde::{Deserialize, Serialize};

use crate::descriptor::{FixtureDescriptor, FixtureScope, ProcedureKind, TestDescriptor};
use crate::identity::{FixtureGroupId, RunId, SuiteId};
use crate::version::TEST_PLAN_SCHEMA_VERSION;
use crate::TestDomainError;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TestPlan {
    pub schema_version: u16,
    pub run_id: RunId,
    pub program_revision: ProgramRevision,
    pub suites: Vec<SuitePlan>,
}

impl TestPlan {
    pub fn new(run_id: RunId, program_revision: ProgramRevision, suites: Vec<SuitePlan>) -> Self {
        Self {
            schema_version: TEST_PLAN_SCHEMA_VERSION,
            run_id,
            program_revision,
            suites,
        }
    }

    pub fn tests(&self) -> impl Iterator<Item = &TestDescriptor> {
        self.suites
            .iter()
            .flat_map(|suite| suite.fixture_groups.iter())
            .flat_map(|group| group.tests.iter())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SuitePlan {
    pub id: SuiteId,
    pub display_name: String,
    pub fixture_groups: Vec<FixtureGroupPlan>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FixtureGroupPlan {
    pub id: FixtureGroupId,
    pub fixtures: Vec<FixtureDescriptor>,
    pub tests: Vec<TestDescriptor>,
}

impl FixtureGroupPlan {
    /// A physical per-test attempt cannot own this class fixture, even
    /// when a shard contains only one of the group's selected cases.
    pub fn requires_class_owned_attempt(&self) -> bool {
        self.tests.len() > 1
            && self
                .tests
                .iter()
                .any(|test| test.procedure.kind == ProcedureKind::Method)
            && self.fixtures.iter().any(|fixture| {
                fixture.scope == FixtureScope::Class
                    && (fixture.setup.is_some() || fixture.teardown.is_some())
            })
    }

    /// Portable case execution only understands executable test procedures.
    /// Discovery metadata cannot replace a retained local fixture instance.
    pub fn require_executable_fixtures(&self) -> Result<(), TestDomainError> {
        if self
            .fixtures
            .iter()
            .any(|fixture| fixture.shared_declaration.is_some())
        {
            return Err(TestDomainError::InvalidField {
                field: "fixtures.shared_declaration",
                reason: "class-declared shared fixtures require retained runtime instances".into(),
            });
        }
        Ok(())
    }
}
