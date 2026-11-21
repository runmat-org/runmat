//! Real selected group data for the test runner's worker and client hooks.
use std::cell::Cell;

use runmat_execution::ProgramExecutionAssignment;
use runmat_test::descriptor::TestDescriptor;
use runmat_test::identity::RunId;
use runmat_test::plan::TestPlan;
use runmat_test::result::{merge_attempts, ObservedTestAssignment, ParallelTestAssignment};
use runmat_types::StaticClassIdentity;
use runmat_value::{HandleRef, Value};

use crate::context::{RuntimeContext, RuntimeContextLocalId};
use crate::execution::{RootedValue, RootedValues};
use crate::object::handle_mutation::SelectedHandleMutation;
use crate::{BuiltinResult, RuntimeError};

pub(super) const WORKER_DATA: StaticClassIdentity =
    StaticClassIdentity::new("matlab.unittest.plugins.plugindata.TestSuiteRunPluginData");
pub(super) const FINALIZED_DATA: StaticClassIdentity =
    StaticClassIdentity::new("matlab.unittest.plugins.plugindata.FinalizedSuitePluginData");

/// Rooted, session-owned view of the exact selected test group. A result can
/// only come from the selected group's original validated settlement.
pub struct SelectedSuitePluginData {
    handle: RootedValue,
    session: RuntimeContextLocalId,
    worker: Option<ProgramExecutionAssignment>,
    run: RunId,
    assignment: ParallelTestAssignment,
    settled: Cell<bool>,
}

impl SelectedSuitePluginData {
    pub fn worker(
        runtime: &RuntimeContext,
        plan: &TestPlan,
        assignment: &ParallelTestAssignment,
        group: u32,
        num_groups: u32,
    ) -> BuiltinResult<Self> {
        Self::new(runtime, plan, assignment, group, num_groups, None)
    }

    pub fn finalized(
        runtime: &RuntimeContext,
        plan: &TestPlan,
        assignment: &ParallelTestAssignment,
        group: u32,
        num_groups: u32,
        receipt: &ObservedTestAssignment,
    ) -> BuiltinResult<Self> {
        Self::new(runtime, plan, assignment, group, num_groups, Some(receipt))
    }

    fn new(
        runtime: &RuntimeContext,
        plan: &TestPlan,
        assignment: &ParallelTestAssignment,
        group: u32,
        num_groups: u32,
        receipt: Option<&ObservedTestAssignment>,
    ) -> BuiltinResult<Self> {
        let worker = runtime.execution_assignment();
        if group == 0
            || group > num_groups
            || runtime.is_cancelled()
            || worker.is_some() == receipt.is_some()
            || worker.as_ref().is_some_and(|worker| {
                worker.backend != runmat_execution::PoolBackend::LocalProcesses
            })
        {
            return Err(error(
                "the selected group data belongs to a different invocation",
            ));
        }
        assignment.validate(plan).map_err(error)?;
        let _scope = runtime.enter();
        super::ensure_testing_classes();
        let tests = selected_tests(plan, assignment)?;
        let suite = super::object_array_or_scalar_in_context(
            runtime,
            super::TEST_SUITE_CLASS,
            RootedValues::try_initialize_in_context(tests.len(), runtime, |index| {
                let member = super::test_suite_object_in_context(runtime, tests[index])?;
                Ok::<_, RuntimeError>(member.value().clone())
            })?,
        )?;
        let results = results(runtime, plan, assignment, receipt)?;
        let class = if receipt.is_some() {
            FINALIZED_DATA
        } else {
            WORKER_DATA
        };
        let fields = [
            ("TestSuite", suite.value().clone()),
            ("TestResult", results.value().clone()),
            ("Group", Value::Num(f64::from(group))),
            ("NumGroups", Value::Num(f64::from(num_groups))),
        ];
        let object = super::object_from_fields_in_context(
            runtime,
            class.display_name(),
            fields.iter().map(|(key, value)| (*key, value)),
        )?;
        let root = runmat_gc::gc_allocate_rooted(object.value().clone())
            .map_err(|_| error("the framework could not allocate selected group data"))?;
        let handle = RootedValue::in_context(
            Value::HandleObject(HandleRef {
                class_name: class.into(),
                target: root.handle(),
                valid: true,
            }),
            runtime,
        )?;
        Ok(Self {
            handle,
            session: runtime.local_identity(),
            worker,
            run: plan.run_id.clone(),
            assignment: assignment.clone(),
            settled: Cell::new(receipt.is_some()),
        })
    }

    pub fn receiver(&self) -> &RootedValue {
        &self.handle
    }

    pub(super) fn verify_selection(
        &self,
        runtime: &RuntimeContext,
        run: &RunId,
        assignment: &ParallelTestAssignment,
    ) -> BuiltinResult<()> {
        if runtime.local_identity() != self.session
            || runtime.is_cancelled()
            || runtime.execution_assignment() != self.worker
            || &self.run != run
            || &self.assignment != assignment
        {
            return Err(error("the group data belongs to a different invocation"));
        }
        Ok(())
    }

    pub fn project_worker_settlement(
        &self,
        runtime: &RuntimeContext,
        plan: &TestPlan,
        assignment: &ParallelTestAssignment,
        receipt: &ObservedTestAssignment,
    ) -> BuiltinResult<()> {
        let Value::HandleObject(handle) = self.handle.value() else {
            unreachable!("selected plugin data is a handle");
        };
        self.verify_selection(runtime, &plan.run_id, assignment)?;
        if !handle.class_name.is(WORKER_DATA) || self.settled.get() {
            return Err(error("test results require the original worker data"));
        }
        let result = results(runtime, plan, assignment, Some(receipt))?;
        let mutation = SelectedHandleMutation::capture(Some(runtime), handle)
            .map_err(|_| error("the original test group data is no longer live"))?;
        let mut successor = mutation.original().clone();
        crate::execution::object::replacement::replace_property(
            Some(runtime),
            &mut successor,
            "TestResult",
            result.value().clone(),
            |_, _| error("the framework could not allocate selected results"),
            error,
        )?;
        mutation
            .publish_object(successor, |_| Ok(()))
            .map_err(|_| error("the original test group data changed before settlement"))?;
        self.settled.set(true);
        Ok(())
    }
}

fn selected_tests<'a>(
    plan: &'a TestPlan,
    assignment: &ParallelTestAssignment,
) -> BuiltinResult<Vec<&'a TestDescriptor>> {
    match assignment {
        ParallelTestAssignment::Case(id) => plan
            .tests()
            .find(|test| &test.id == id)
            .map(|test| vec![test]),
        ParallelTestAssignment::Class(id) => plan
            .suites
            .iter()
            .flat_map(|suite| &suite.fixture_groups)
            .find(|group| &group.id == id)
            .map(|group| group.tests.iter().collect()),
    }
    .ok_or_else(|| error("the selected test group is absent"))
}

fn results(
    runtime: &RuntimeContext,
    plan: &TestPlan,
    assignment: &ParallelTestAssignment,
    receipt: Option<&ObservedTestAssignment>,
) -> BuiltinResult<RootedValue> {
    let values = if let Some(receipt) = receipt {
        receipt
            .settlement
            .check_selection(plan, assignment)
            .map_err(error)?;
        let tests = selected_tests(plan, assignment)?;
        let attempts = receipt.settlement.attempts();
        RootedValues::try_initialize_in_context(tests.len(), runtime, |index| {
            let test = tests[index];
            let attempt = attempts
                .iter()
                .find(|attempt| attempt.test_id == test.id)
                .ok_or_else(|| error("the selected test result is absent"))?;
            let result = merge_attempts(test.id.clone(), vec![attempt.clone()])
                .ok_or_else(|| error("the selected test result could not settle"))?;
            let member =
                super::test_result_object_in_context(runtime, &test.display_name, &result)?;
            Ok::<_, RuntimeError>(member.value().clone())
        })?
    } else {
        RootedValues::try_initialize_in_context(0, runtime, |_| -> BuiltinResult<Value> {
            unreachable!("the unsettled result is a typed empty")
        })?
    };
    super::object_array_or_scalar_in_context(runtime, super::TEST_RESULT_CLASS, values)
}

fn error(message: impl Into<String>) -> RuntimeError {
    crate::runtime_error::semantic_error("RunMat:Testing:SelectedSuitePluginData", message)
}
