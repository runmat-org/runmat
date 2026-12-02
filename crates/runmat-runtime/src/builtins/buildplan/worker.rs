//! `__runmat_buildtool_worker_action`: the pool-worker entry of
//! `buildtool -parallel`. The client submits it with a portable task
//! descriptor; the worker rebuilds the TaskContext from its own compiled
//! BuildFile and calls the task action (see `context::build_task_context`).

use crate::{call::BuiltinArguments, context::RuntimeContext, BuiltinResult};
use runmat_value::Value;

#[runmat_macros::runtime_builtin(
    name = "__runmat_buildtool_worker_action",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::buildplan::worker"
)]
async fn buildtool_worker_action(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = super::plan_method_context(runtime)?;
    if requested_outputs.is_some_and(|count| count > 0) {
        return Err(super::error(
            "RunMat:BuildTool:TooManyOutputs",
            "a worker task action returns no outputs",
        ));
    }
    let (Some(descriptor), Some(action)) = (arguments.get(0), arguments.get(1)) else {
        return Err(super::error(
            "RunMat:BuildTool:TaskContext",
            "a worker task action needs its task descriptor and action index",
        ));
    };
    let rest = arguments.iter().skip(2).cloned().collect::<Vec<_>>();
    crate::context::run_worker_task_action(&runtime, descriptor, action, &rest).await?;
    Ok(Value::output_list(Vec::new()))
}
