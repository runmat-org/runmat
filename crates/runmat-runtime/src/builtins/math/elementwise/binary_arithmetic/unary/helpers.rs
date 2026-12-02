use super::*;

pub(super) fn validate_call_outputs(
    runtime: Option<&crate::context::RuntimeContext>,
    operation: UnaryArithmeticOperation,
) -> BuiltinResult<()> {
    if crate::output_count::current_output_count_in(runtime).is_some_and(|count| count > 1) {
        let name = match operation {
            UnaryArithmeticOperation::Plus => "uplus",
            UnaryArithmeticOperation::Minus => "uminus",
        };
        return Err(
            crate::build_runtime_error(format!("{name}: expected at most one output"))
                .with_builtin(name)
                .with_identifier(format!("RunMat:{name}:TooManyOutputs"))
                .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                .build(),
        );
    }
    Ok(())
}

pub(super) async fn temporal_method(
    runtime: Option<&crate::context::RuntimeContext>,
    operation: UnaryArithmeticOperation,
    value: Value,
    calendar: bool,
) -> BuiltinResult<RootedValue> {
    validate_call_outputs(runtime, operation)?;
    crate::unary_arithmetic::temporal::evaluate(runtime, operation, value, calendar).await
}
