use crate::error::TestDomainError;
use crate::identity::{FixtureId, RunId};
use runmat_execution::ProgramRevision;
use std::collections::BTreeSet;

use super::{validate::validate_local_plan, SuitePlan, TestPlan};

#[derive(Clone, Debug)]
pub struct TestPlanBuilder {
    revision: ProgramRevision,
    invocation_identity: String,
    suites: Vec<SuitePlan>,
}

impl TestPlanBuilder {
    pub fn new(revision: ProgramRevision, invocation_identity: impl Into<String>) -> Self {
        Self {
            revision,
            invocation_identity: invocation_identity.into(),
            suites: Vec::new(),
        }
    }

    pub fn add_suite(mut self, suite: SuitePlan) -> Self {
        self.suites.push(suite);
        self
    }

    pub fn build(self) -> Result<TestPlan, TestDomainError> {
        self.build_with_local_shared_fixtures(&BTreeSet::new())
    }

    pub(crate) fn build_with_local_shared_fixtures(
        mut self,
        retained_shared: &BTreeSet<FixtureId>,
    ) -> Result<TestPlan, TestDomainError> {
        // Class setup combinations share the suite name. Preserve their
        // discovery order instead of ordering them by a hash of the values.
        self.suites
            .sort_by(|a, b| a.display_name.cmp(&b.display_name));
        for suite in &mut self.suites {
            suite.fixture_groups.sort_by(|a, b| a.id.cmp(&b.id));
            for group in &mut suite.fixture_groups {
                group.fixtures.sort_by(|a, b| a.id.cmp(&b.id));
                if group
                    .tests
                    .iter()
                    .all(|test| test.procedure.kind == crate::descriptor::ProcedureKind::Method)
                {
                    // Stable ordering preserves the declared parameter order at each method.
                    group.tests.sort_by(|a, b| {
                        let a = &a.procedure.source;
                        let b = &b.procedure.source;
                        (&a.relative_path, a.span.start_byte)
                            .cmp(&(&b.relative_path, b.span.start_byte))
                    });
                } else {
                    group.tests.sort_by(|a, b| a.id.cmp(&b.id));
                }
            }
        }
        let run_id = RunId::derive(
            &self.revision.canonical_identity(),
            &self.invocation_identity,
        );
        let plan = TestPlan::new(run_id, self.revision, self.suites);
        validate_local_plan(&plan, retained_shared)?;
        Ok(plan)
    }
}
