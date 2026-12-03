//! `buildtool -parallel` for an authored BuildFile: each task action runs on
//! a worker of the current parallel pool, through the same admission as
//! `parfeval(pool, action, 0, context, args...)`. The worker compiles the
//! selected BuildFile graph and calls the action there.

use std::rc::{Rc, Weak};

use runmat_runtime::context::{
    prepare_build_task_invocation_arguments, RuntimeBuildPlanRunOptions,
    RuntimeBuildTaskArgumentGroup, RuntimeContext,
};
use runmat_runtime::RuntimeError;
use runmat_value::Value;

use super::{
    build_file_error, capture_error, frame_required, task_filesystem, ForegroundBuildToolFrame,
    PreparedBuildToolChild,
};
use crate::build_tool::{BuildTaskPlacement, SelectedBuildFile, SelectedBuildPlan};
use crate::session::source_evaluation::SelectedGraphSnapshot;
use crate::RunError;

/// The pool-worker entry that rebuilds a TaskContext and runs one action.
const WORKER_ACTION: &str = "__runmat_buildtool_worker_action";

fn pool_error(error: impl std::fmt::Display) -> RuntimeError {
    runmat_runtime::build_runtime_error(format!(
        "buildtool -parallel needs a parallel pool: {error}"
    ))
    .with_identifier("RunMat:BuildTool:ParallelPool")
    .build()
}

impl PreparedBuildToolChild {
    pub(super) async fn drive_parallel(
        &self,
        frame: &Weak<ForegroundBuildToolFrame>,
        runtime: &RuntimeContext,
        file: &SelectedBuildFile,
        plan: &SelectedBuildPlan,
        requested: &[String],
        options: &RuntimeBuildPlanRunOptions,
    ) -> Result<(), RuntimeError> {
        if !plan.matches_captured_file(file) || !plan.is_issued_in(&self.runtime) {
            return Err(build_file_error(
                "authored plan lost its selected BuildFile".into(),
            ));
        }
        let check = || frame.upgrade().ok_or_else(frame_required)?.check(runtime);
        if let Some(arguments) = &options.task_arguments {
            arguments.check_runtime(runtime)?;
        }
        // The current pool, started on first use as gcp does.
        let pool = runtime
            .execution()
            .ensure_pool(runmat_execution::PoolRequest::automatic())
            .map_err(pool_error)?;
        let workers = usize::try_from(pool.workers).unwrap_or(usize::MAX);
        let pool = pool.handle;
        // Workers receive the exact BuildFile graph this child admitted.
        let evaluator = Rc::clone(
            &frame
                .upgrade()
                .ok_or_else(frame_required)?
                .compiler
                .source_evaluator,
        );
        let worker_runtime = self
            .runtime
            .clone()
            .without_selected_graph_program()
            .with_selected_graph_program(SelectedGraphSnapshot::program(
                Rc::clone(&self.retained.selected),
                &evaluator,
            ));
        let selected = requested.iter().map(String::as_str).collect::<Vec<_>>();
        let pool = &pool;
        let worker_runtime = &worker_runtime;
        plan.drive_parallel(
            &selected,
            &options.skip,
            options.task_arguments.as_ref(),
            options.continue_on_failure,
            options.verbosity,
            workers,
            || Ok(check()?),
            |task, group, placement| {
                let task = task.to_owned();
                Box::pin(async move {
                    let filesystem = task_filesystem(file, runtime).await?;
                    check()?;
                    let result = match placement {
                        BuildTaskPlacement::Client => {
                            // A client task's actions may call Plan.load, which
                            // reads the running BuildFile through this service.
                            let service = frame.upgrade().and_then(|frame| frame.service.upgrade());
                            self.task_effect(check, service, &filesystem, file, plan, &task, group)
                                .await?
                        }
                        BuildTaskPlacement::Worker => {
                            self.worker_task_effect(
                                &filesystem,
                                plan,
                                &task,
                                group,
                                worker_runtime,
                                pool,
                            )
                            .await?
                        }
                    };
                    Ok(result.map_err(RunError::from))
                })
            },
        )
        .await
        .map_err(capture_error)
    }

    /// Run every action of `task` on one pool worker, in order, stopping at
    /// the first action that fails.
    async fn worker_task_effect(
        &self,
        filesystem: &runmat_filesystem::CapturedExecutionScope,
        plan: &SelectedBuildPlan,
        task: &str,
        group: Option<RuntimeBuildTaskArgumentGroup<'_>>,
        worker_runtime: &RuntimeContext,
        pool: &runmat_execution::PoolHandle,
    ) -> Result<Result<(), RuntimeError>, RuntimeError> {
        // TaskContext, Plan and Task values have no portable codec. The
        // worker receives a plain descriptor (plan property values, actions
        // as BuildFile function references) and rebuilds the TaskContext
        // from its own compiled BuildFile in `__runmat_buildtool_worker_action`.
        let (actions, descriptor) = {
            let _scope = self.runtime.enter();
            plan.prepare_worker_task(self.runtime.clone(), task)?
        };
        let entry = Value::FunctionHandle(WORKER_ACTION.into());
        for index in 0..actions.len() {
            let arguments =
                prepare_build_task_invocation_arguments(&self.runtime, &descriptor, group)?;
            let mut values = Vec::with_capacity(arguments.len() + 1);
            values.push(descriptor.value().clone());
            values.push(Value::Num((index + 1) as f64));
            values.extend(arguments.iter().skip(1).cloned());
            let effect = self
                .runtime
                .scope(filesystem.run(runmat_vm::run_callable_on_pool_worker(
                    worker_runtime.clone(),
                    &self.retained.registry,
                    pool,
                    entry.clone(),
                    values,
                )))
                .await
                .map_err(|error| build_file_error(error.to_string()))?;
            if effect.is_err() {
                return Ok(effect);
            }
        }
        Ok(Ok(()))
    }
}
