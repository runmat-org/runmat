//! One authored lifecycle around the existing observed test assignment.
use runmat_execution::value::ValuePayload;
use runmat_execution::CancellationToken;
use runmat_execution_artifact::ProgramExecutionRequest;
use runmat_runtime::execution::RootedValue;
use runmat_runtime::testing::{prepare_selected_worker_suite_hook, SelectedSuitePluginData};
use runmat_test_runner_execution::{PluginTestWorkload, WorkerPluginBuffer};
use std::{cell::RefCell, rc::Rc};

pub(super) async fn execute(
    session: &mut runmat_core::RunMatSession,
    request: &ProgramExecutionRequest,
    workload: PluginTestWorkload,
    cancellation: CancellationToken,
) -> Result<ValuePayload, String> {
    let worker = request
        .assignment
        .as_ref()
        .ok_or("the selected plugin has no physical worker assignment")?;
    let (submission, selection, options, archives) = workload.into_parts();
    let assignment = selection.assignment().clone();
    let (group, num_groups) = selection.group();
    let buffer = Rc::new(RefCell::new(Some(WorkerPluginBuffer::new(
        selection,
        worker,
        &submission,
    )?)));
    let write_port = Rc::clone(&buffer);
    let runtime = session
        .execution_runtime_context(submission.plan.program_revision.clone())
        .with_cancellation_token(cancellation.clone());
    let _physical_assignment = runtime.enter_execution_assignment(Some(worker.clone()));
    let graph =
        runmat_vm::RestoredSelectedGraph::admit_worker_test_plugins(archives, &runtime, worker)
            .map_err(|error| error.to_string())?;
    let plan = &submission.plan;
    let snapshot = &submission.snapshot;
    let selected = &assignment;
    let receipt = graph
        .run(&runtime, |runtime, receivers| async move {
            let [plugin] = &receivers[..] else {
                return Err(runmat_runtime::build_runtime_error(
                    "the selected staged native group requires one authored plugin receiver",
                )
                .with_identifier("RunMat:Testing:SelectedPlugin")
                .build());
            };
            let plugin = RootedValue::in_context(plugin.clone(), &runtime)?;
            let data = SelectedSuitePluginData::worker(
                &runtime,
                plan,
                selected,
                group,
                num_groups,
                move |payload| {
                    let mut buffer = write_port
                        .try_borrow_mut()
                        .map_err(|_| buffer_error("the original worker buffer is busy"))?;
                    buffer
                        .as_mut()
                        .ok_or_else(|| buffer_error("the original worker buffer has retired"))?
                        .store(0, payload)
                        .map_err(|error| buffer_error(&error))
                },
            )?;
            let hook = prepare_selected_worker_suite_hook(
                &runtime,
                worker.clone(),
                plan.run_id.clone(),
                selected.clone(),
                plugin,
                &data,
            )?;
            session
                .execute_observed_test_assignment_with_hook(
                    snapshot,
                    plan,
                    selected,
                    cancellation,
                    options,
                    hook,
                    |receipt| data.project_worker_settlement(&runtime, plan, selected, receipt),
                )
                .await
        })
        .await
        .map_err(|error| error.to_string())?;
    let buffer = buffer
        .borrow_mut()
        .take()
        .ok_or("the original worker buffer was already sealed")?;
    buffer.seal(&submission, options, receipt)?.encode()
}

fn buffer_error(message: &str) -> runmat_runtime::RuntimeError {
    runmat_runtime::build_runtime_error(message)
        .with_identifier("RunMat:Testing:PluginBufferValue")
        .build()
}
