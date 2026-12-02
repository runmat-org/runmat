//! One callable run on a parallel pool worker for a Rust-side owner (the
//! `buildtool -parallel` runner), through the same admission as
//! `parfeval(pool, f, 0, args...)`.

use crate::bytecode::program::ExecutionContext;
use crate::FunctionRegistry;
use runmat_runtime::RuntimeError;
use runmat_value::Value;

use super::{await_sequence, create_future, execution_error, resolved_feval_descriptor};

/// Submit `callable(arguments...)` with no outputs to `pool` and wait for the
/// worker to finish it. The runtime must carry the selected graph program
/// that defines the callable, so the worker compiles the same source. A
/// worker error is returned with its original identifier and message.
pub async fn run_callable_on_pool_worker(
    runtime: runmat_runtime::context::RuntimeContext,
    function_registry: &FunctionRegistry,
    pool: &runmat_execution::PoolHandle,
    callable: Value,
    arguments: Vec<Value>,
) -> Result<(), RuntimeError> {
    let context = ExecutionContext {
        graph_program: runtime.selected_graph_program().cloned(),
        runtime,
        ..ExecutionContext::default()
    };
    let descriptor = resolved_feval_descriptor(
        &context.runtime,
        callable,
        arguments,
        0,
        function_registry,
    )?;
    let future = create_future(&context, descriptor, function_registry)?;
    let task = context
        .runtime
        .execution()
        .spawn_in_context(&future, Some(pool), &context.runtime)
        .map_err(execution_error)?;
    let result = await_sequence(&context, Value::Task(task.clone().into())).await;
    context
        .runtime
        .execution()
        .mark_task_result_read(&task)
        .map_err(execution_error)?;
    result.map(|_| ())
}
