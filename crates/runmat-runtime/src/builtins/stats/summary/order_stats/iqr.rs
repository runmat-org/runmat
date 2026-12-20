use super::*;

#[runtime_builtin(
    name = "iqr",
    binding_variant = "default",
    builtin_path = "crate::builtins::stats::summary::order_stats::iqr"
)]
pub(crate) async fn iqr_builtin(
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let count = crate::output_count::current_output_count();
    if rest.len() > 1 || count.is_some_and(|n| n > 2) || is_real_typed_integer_value(&value) {
        return Err(order_error(
            "iqr",
            "iqr: expected floating-point data, an optional dimension and at most two outputs",
        ));
    }
    let args = parse_quantile_args("iqr", value, rest, None).await?;
    let axis = args.quartile_axis();
    let q = quantile_tensor(args, "iqr")?;
    let Value::Tensor(pair) = &q else {
        return Err(order_error("iqr", "iqr: expected paired quartiles"));
    };
    let mut shape = pair.shape().to_vec();
    shape[axis] = 1;
    let values = pair.materialize_f64();
    let mut ranges = Vec::with_capacity(values.len() / 2);
    if !values.is_empty() {
        let stride = shape[..axis].iter().product::<usize>();
        for block in values.chunks_exact(2 * stride) {
            let (low, high) = block.split_at(stride);
            ranges.extend(high.iter().zip(low).map(|(h, l)| h - l));
        }
    }
    let range = tensor::tensor_into_value(
        Tensor::new_with_dtype(ranges, shape, pair.numeric_dtype())
            .map_err(|e| order_error("iqr", format!("iqr: {e}")))?,
    );
    Ok(match count {
        None => range,
        Some(0) => Value::output_list(vec![]),
        Some(1) => Value::output_list(vec![range]),
        _ => Value::output_list(vec![range, q]),
    })
}
