//! Borrowed public integration forms: input ownership stays at invocation ingress.
use super::*;
use crate::call::FunctionArgumentView;
use runmat_builtins::NumericalReductionKind;
pub(in crate::builtins::math::reduction) struct IntegrationArguments<'a> {
    pub y: &'a Value,
    pub spacing: Option<&'a Value>,
    pub dim: Option<usize>,
    pub dim_value: Option<&'a Value>,
}
pub(in crate::builtins::math::reduction) fn parse_integration_arguments<'a>(
    kind: NumericalReductionKind,
    first: &'a Value,
    rest: FunctionArgumentView<'a>,
) -> BuiltinResult<IntegrationArguments<'a>> {
    let form = runmat_builtins::TrapezoidForm::select(
        kind.catalog_entry().descriptor,
        rest.len() + 1,
        Some(is_scalar_like(first)),
        rest.get(0).map(is_dimension_candidate),
    )
    .ok_or_else(|| argument_error(kind, "expected Y, Y/dim, X/Y, or X/Y/dim"))?;
    let arg = |i: usize| {
        if i == 0 {
            first
        } else {
            rest.get(i - 1).expect("selected integration argument")
        }
    };
    let y = arg(form.samples);
    let spacing = form.spacing.map(arg);
    let dimension = form.dimension.map(arg);
    let dim = dimension
        .map(|value| {
            parse_optional_dim(kind.catalog_entry().identity.name, value)
                .map_err(|source| argument_error(kind, source.message()))
        })
        .transpose()?
        .flatten();
    Ok(IntegrationArguments {
        y,
        spacing,
        dim,
        dim_value: dimension,
    })
}
pub(in crate::builtins::math::reduction) fn argument_error(
    kind: NumericalReductionKind,
    detail: &str,
) -> RuntimeError {
    super::super::numerical_execution::terminal(crate::runtime_descriptor_error_with_detail(
        kind.catalog_entry().identity.name,
        kind.argument_error(),
        detail,
    ))
}
pub(in crate::builtins::math::reduction) fn input_error(
    kind: NumericalReductionKind,
    detail: &str,
) -> RuntimeError {
    super::super::numerical_execution::terminal(crate::runtime_descriptor_error_with_detail(
        kind.catalog_entry().identity.name,
        kind.input_error(),
        detail,
    ))
}
pub(in crate::builtins::math::reduction) fn validate_integration_inputs(
    kind: NumericalReductionKind,
    args: &IntegrationArguments<'_>,
) -> BuiltinResult<()> {
    if !matches!(
        args.y,
        Value::Num(_)
            | Value::Int(_)
            | Value::Bool(_)
            | Value::Tensor(_)
            | Value::LogicalArray(_)
            | Value::Complex(..)
            | Value::ComplexTensor(_)
            | Value::GpuTensor(_)
    ) || crate::builtins::common::validation::is_typed_complex_integer(args.y)
    {
        return Err(input_error(kind,"expected dense real or floating complex sampled data; sparse and complex-integer samples are unsupported"));
    }
    if args.spacing.is_some_and(|value| !matches!(value,Value::Num(_)|Value::Int(_)|Value::Bool(_)|Value::Tensor(_)|Value::LogicalArray(_)|Value::GpuTensor(_))
        || matches!(value,Value::GpuTensor(handle) if runmat_accelerate_api::handle_storage(handle)!=GpuTensorStorage::Real)) {
        return Err(argument_error(kind,"point spacing must be real numeric or logical data"));
    }
    Ok(())
}

pub(in crate::builtins::math::reduction) fn tensor_spacing(
    args: &IntegrationArguments<'_>,
) -> bool {
    fn shape(value: &Value) -> Option<&[usize]> {
        match value {
            Value::Tensor(t) => Some(t.shape()),
            Value::ComplexTensor(t) => Some(t.shape()),
            Value::LogicalArray(a) => Some(&a.shape),
            Value::GpuTensor(h) => Some(h.shape()),
            _ => None,
        }
    }
    let Some(x) = args.spacing.and_then(shape) else {
        return false;
    };
    let Some(y) = shape(args.y) else { return false };
    if x.iter().filter(|n| **n > 1).count() <= 1 {
        return false;
    }
    let x_len = x.iter().rposition(|n| *n != 1).map_or(0, |i| i + 1);
    let y_len = y.iter().rposition(|n| *n != 1).map_or(0, |i| i + 1);
    x[..x_len] == y[..y_len]
}
