use super::*;

pub(super) async fn parse_spacings(
    args: crate::call::FunctionArgumentView<'_>,
    form: GradientSpacingForm,
    dim_lengths: &[usize],
    call: &super::super::numerical_execution::NumericalCall<'_>,
) -> BuiltinResult<Vec<GradientSpacing>> {
    match form {
        GradientSpacingForm::Unit => Ok(vec![GradientSpacing::Scalar(1.0); dim_lengths.len()]),
        GradientSpacingForm::SharedScalar => {
            let spacing = parse_spacing_argument(&args[0], form, dim_lengths[0], call).await?;
            Ok(vec![spacing; dim_lengths.len()])
        }
        GradientSpacingForm::PerAxis => {
            let mut spacings = Vec::with_capacity(args.len());
            for (value, &dim_len) in args.iter().zip(dim_lengths.iter()) {
                spacings.push(parse_spacing_argument(value, form, dim_len, call).await?);
            }
            Ok(spacings)
        }
    }
}

pub(super) async fn parse_spacing_argument(
    value: &Value,
    form: GradientSpacingForm,
    dim_len: usize,
    call: &super::super::numerical_execution::NumericalCall<'_>,
) -> BuiltinResult<GradientSpacing> {
    if let Value::GpuTensor(_) = value {
        call.fallback([value])?;
        let Value::GpuTensor(handle) = value else {
            unreachable!()
        };
        let readback =
            runmat_accelerate_api::numeric_readback_for_handle(handle).map_err(|source| {
                crate::runtime_error::with_provider_execution_source(
                    gradient_internal_error("spacing has no exact owning provider"),
                    source.into(),
                )
            })?;
        let gathered = gpu_helpers::download_readback_value_in_context(call.runtime, &readback)
            .await
            .map_err(super::super::numerical_execution::terminal)?;
        call.check()?;
        return parse_host_spacing_argument(&gathered, form, dim_len);
    }
    parse_host_spacing_argument(value, form, dim_len)
}

pub(super) fn parse_host_spacing_argument(
    value: &Value,
    form: GradientSpacingForm,
    dim_len: usize,
) -> BuiltinResult<GradientSpacing> {
    ensure_exact_integer_boundary(value, "spacing")?;
    let count = match value {
        Value::Tensor(t) => t.len(),
        Value::LogicalArray(a) => a.data.len(),
        Value::Num(_) | Value::Int(_) | Value::Bool(_) => 1,
        _ => {
            return Err(gradient_invalid_argument(
                "spacing must be real numeric or logical data",
            ))
        }
    };
    form.validate(
        Some(count),
        value_shape(value).iter().filter(|&&d| d > 1).count(),
        Some(dim_len),
    )
    .map_err(gradient_invalid_argument)?;
    let at = |index| match value {
        Value::Tensor(t) => tensor::tensor_value_f64(t, index),
        Value::LogicalArray(a) => {
            if a.data[index] != 0 {
                1.
            } else {
                0.
            }
        }
        Value::Num(n) => *n,
        Value::Int(n) => n.to_f64(),
        Value::Bool(n) => {
            if *n {
                1.
            } else {
                0.
            }
        }
        _ => unreachable!("admitted spacing"),
    };
    if count == 1 {
        let spacing = at(0);
        runmat_builtins::validate_gradient_spacing([Some(spacing)])
            .map_err(gradient_invalid_argument)?;
        return Ok(GradientSpacing::Scalar(spacing));
    }
    let coordinates = (0..count).map(at).collect::<Vec<_>>();
    runmat_builtins::validate_gradient_spacing(coordinates.iter().copied().map(Some))
        .map_err(gradient_invalid_argument)?;
    Ok(GradientSpacing::Coordinates(coordinates))
}
