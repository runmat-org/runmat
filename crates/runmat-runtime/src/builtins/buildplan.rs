use crate::{
    build_runtime_error, call::BuiltinArguments, context::RuntimeContext, execution::RootedValue,
    BuiltinResult,
};
use runmat_value::Value;

#[runmat_macros::runtime_builtin(
    name = "buildplan",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::buildplan"
)]
fn buildplan_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    if arguments.is_empty() {
        return Err(error(
            "RunMat:buildplan:EmptyPlanUnavailable",
            "building an empty editable Plan is not supported",
        ));
    }
    if arguments.len() != 1 || !matches!(arguments.first(), Some(Value::Cell(_))) {
        return Err(error(
            "RunMat:buildplan:InvalidInput",
            "buildplan expects a cell vector of local BuildFile function handles",
        ));
    }
    let context = runtime.as_ref().ok_or_else(required)?;
    let program = context
        .service_ports()
        .require_program("buildplan")
        .map_err(|_| required())?;
    program.author_build_plan(context, arguments.first().expect("validated one argument"))
}

fn required() -> crate::RuntimeError {
    error(
        "RunMat:buildplan:BuildFileRequired",
        "buildplan requires an active selected BuildFile",
    )
}

fn error(identifier: &'static str, message: &'static str) -> crate::RuntimeError {
    build_runtime_error(message)
        .with_identifier(identifier)
        .with_builtin("buildplan")
        .build()
}
