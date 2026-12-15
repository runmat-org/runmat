//! Shared unary arithmetic semantics for bytecode and native execution.

use runmat_value::Value;

use crate::execution::RootedValue;
use crate::BuiltinResult;
pub(crate) mod temporal;
pub(crate) mod tabular;

#[derive(Clone, Copy, Debug)]
pub enum UnaryArithmeticOperation {
    Plus,
    Minus,
}

pub async fn evaluate(
    operation: UnaryArithmeticOperation,
    value: Value,
) -> BuiltinResult<RootedValue> {
    evaluate_in_context(None, operation, value).await
}

pub async fn evaluate_in_context(
    context: Option<&crate::context::RuntimeContext>,
    operation: UnaryArithmeticOperation,
    value: Value,
) -> BuiltinResult<RootedValue> {
    if matches!(&value, Value::ComplexTensor(tensor) if tensor.integer_storage().is_some())
        || matches!(&value, Value::GpuTensor(handle)
            if runmat_accelerate_api::handle_integer_type(handle).is_some()
                && handle.physical().storage() != runmat_accelerate_api::GpuTensorStorage::Real)
    {
        return Err(crate::runtime_error::semantic_error(
            "ComplexIntegerArithmetic",
            "complex integer arithmetic is not supported",
        ));
    }

    let operator = match operation {
        UnaryArithmeticOperation::Plus => runmat_types::OperatorKind::UnaryPlus,
        UnaryArithmeticOperation::Minus => runmat_types::OperatorKind::UnaryMinus,
    };
    let method = operator
        .overload_name()
        .expect("unary arithmetic has an overload method");
    if matches!(&value, Value::Distributed(_)) {
        // Operators need one actual value, not the legacy output-list carrier.
        // Keep the partitioned builtin's result roots when projecting it.
        let result = match context {
            Some(context) => {
                crate::call_builtin_sequence_async_with_outputs_in_context(
                    context,
                    method.display_name(),
                    &[value],
                    1,
                )
                .await
            }
            None => {
                crate::call_builtin_sequence_async_with_outputs(method.display_name(), &[value], 1)
                    .await
            }
        }?;
        return result.try_into_single();
    }
    if let Some((runtime, route)) = context.and_then(|runtime| {
        runtime
            .native_region_host_route()
            .map(|route| (runtime, route))
    }) {
        route.require_intrinsic_host(runtime, operator)?;
        if !crate::builtins::math::host_route::real_floating_host(&value) {
            return Err(crate::runtime_error::semantic_error(
                "RunMat:Placement:InvalidNativeRegion",
                "native host intrinsic received a non-host operand",
            ));
        }
    }
    if let Value::Object(object) = &value {
        if let Some(half) = object.half_array() {
            if context.is_some_and(|runtime| runtime.vm_fusion_host_route().is_some()) {
                return Err(crate::build_runtime_error(
                    "prepared floating-point fusion does not own a binary16 representation",
                )
                .with_identifier("RunMat:Placement:InvalidDecision")
                .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                .build());
            }
            return match operation {
                UnaryArithmeticOperation::Plus => crate::execution::half::identity(context, value),
                UnaryArithmeticOperation::Minus => {
                    crate::execution::half::negate(context, half).await
                }
            };
        }
    }
    // Resolve registered object/handle methods before numeric fallback. A
    // method's own error propagates without replay or substitution by times.
    if let Some(result) = crate::dispatcher::try_call_registered_instance_method(
        method.display_name(),
        std::slice::from_ref(&value),
        Some(1),
        context,
    )
    .await?
    {
        return crate::dispatcher::compatibility_checked_builtin_result(
            method.display_name(),
            std::slice::from_ref(&value),
            result,
        );
    }

    if matches!(&value, Value::Object(object) if crate::builtins::table::is_tabular_object(object))
    {
        return tabular::evaluate(context, operation, value).await;
    }
    if let Value::Object(tall) = &value {
        if tall.is_class(runmat_types::standard::TALL) {
            let unary = match operation {
                UnaryArithmeticOperation::Plus => runmat_value::DeferredTallUnary::Plus,
                UnaryArithmeticOperation::Minus => runmat_value::DeferredTallUnary::Minus,
            };
            return crate::builtins::table::builtins::unary_tall(context, tall, unary);
        }
    }
    if !matches!(
        &value,
        Value::Num(_)
            | Value::Int(_)
            | Value::Complex(_, _)
            | Value::Tensor(_)
            | Value::ComplexTensor(_)
            | Value::SparseTensor(_)
            | Value::GpuTensor(_)
            | Value::Bool(_)
            | Value::LogicalArray(_)
            | Value::CharArray(_)
            | Value::Symbolic(_)
            | Value::SymbolicArray(_)
    ) {
        return Err(crate::build_runtime_error(format!(
            "{}: input has no supported unary arithmetic implementation",
            method.display_name()
        ))
        .with_builtin(method.display_name())
        .with_identifier(format!("RunMat:{}:UnsupportedInput", method.display_name()))
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build());
    }

    match operation {
        UnaryArithmeticOperation::Plus => {
            // MATLAB arithmetic promotes logical values and UTF-16 character
            // code units to double; numeric and symbolic values retain class.
            if matches!(
                &value,
                Value::Bool(_) | Value::LogicalArray(_) | Value::CharArray(_)
            ) || matches!(&value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_is_logical(handle))
            {
                return multiply_by_scalar(context, value, 1.0).await;
            }
            if crate::builtins::math::host_route::real_floating_host(&value) {
                if let Some(context) = context {
                    if let Some(route) =
                        crate::builtins::math::host_route::intrinsic(context, operator)
                    {
                        route.confirm_intrinsic_host(context, operator);
                    }
                }
            }
            RootedValue::in_optional_context(value, context)
        }
        UnaryArithmeticOperation::Minus => {
            if crate::builtins::math::host_route::real_floating_host(&value) {
                if let Some((context, route)) = context.and_then(|runtime| {
                    crate::builtins::math::host_route::intrinsic(runtime, operator)
                        .map(|route| (runtime, route))
                }) {
                    if let Some(output) =
                        route.take_intrinsic_numerical_output(context, operator)?
                    {
                        let result = crate::builtins::math::elementwise::binary_arithmetic::preparation::managed::execute_value(
                            context,
                            output,
                            runmat_types::OperatorKind::ElementwiseMultiply,
                            &Value::Num(-1.0),
                            &value,
                        )?;
                        route.confirm_intrinsic_host(context, operator);
                        let result = match (&value, result) {
                            (Value::Num(x), Value::Num(_)) => Value::Num(-*x),
                            (_, result) => result,
                        };
                        return RootedValue::in_optional_context(result, Some(context));
                    }
                }
            }
            // IEEE negation toggles even a NaN's sign bit. Multiplication
            // by -1 may propagate the original NaN unchanged.
            if let Value::Num(x) = value {
                return RootedValue::in_optional_context(Value::Num(-x), context);
            }
            multiply_by_scalar(context, value, -1.0).await
        }
    }
}

async fn multiply_by_scalar(
    context: Option<&crate::context::RuntimeContext>,
    value: Value,
    scalar: f64,
) -> BuiltinResult<RootedValue> {
    match context {
        Some(context) => {
            crate::call_builtin_async_in_context(context, "times", &[value, Value::Num(scalar)])
                .await
        }
        None => crate::call_builtin_async("times", &[value, Value::Num(scalar)]).await,
    }
}

#[cfg(test)]
mod tests;
