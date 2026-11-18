use runmat_macros::runtime_builtin;
use runmat_value::Value;

fn lowering_error(name: &str) -> crate::RuntimeError {
    crate::build_runtime_error(format!(
        "{name}: this call must be lowered by an execution-capable RunMat executor"
    ))
    .with_builtin(name)
    .with_identifier("RunMat:parallel:LoweringRequired")
    .build()
}

#[runtime_builtin(
    name = "parfeval",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::future"
)]
async fn parfeval_builtin(
    _arguments: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    Err(lowering_error("parfeval"))
}

#[runtime_builtin(
    name = "parfevalOnAll",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::future"
)]
async fn parfeval_on_all_builtin(
    _arguments: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    Err(lowering_error("parfevalOnAll"))
}

#[runtime_builtin(
    name = "fetchOutputs",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::future"
)]
async fn fetch_outputs_builtin(_future: Value) -> crate::BuiltinResult<Value> {
    if matches!(_future, Value::Job(_)) {
        let context =
            crate::context::legacy::active().ok_or_else(|| lowering_error("fetchOutputs"))?;
        return crate::parallel::cluster::fetch(&context, _future).await;
    }
    Err(lowering_error("fetchOutputs"))
}

#[runtime_builtin(
    name = "batch",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::future"
)]
async fn batch_builtin(_arguments: crate::call::BuiltinArguments) -> crate::BuiltinResult<Value> {
    Err(lowering_error("batch"))
}

#[runtime_builtin(
    name = "wait",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::future"
)]
async fn wait_builtin(
    job: Value,
    options: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    if !options.view().is_empty() {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:wait:UnsupportedOptions",
            "wait(job) does not yet support state or timeout options",
        ));
    }
    let context = crate::context::legacy::active().ok_or_else(|| lowering_error("wait"))?;
    crate::parallel::cluster::wait(&context, job).await
}

#[runtime_builtin(
    name = "fetchNext",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::future"
)]
async fn fetch_next_builtin(
    _futures: Value,
    _rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    Err(lowering_error("fetchNext"))
}
