//! Counts compose canonical comparison, missingness, indexing and uniqueness.
use super::*;

/// Logical counts publish the number of true and false elements as the
/// `True` and `False` fields, the labels the logical summary displays.
pub(super) async fn logical(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    axis: &Value,
) -> BuiltinResult<[SummaryField; 2]> {
    if !matches!(value, Value::Bool(_) | Value::LogicalArray(_)) {
        return Err(frontier(
            "logical Counts requires canonical Boolean storage",
        ));
    }
    let selected = call(runtime, "sum", &[value.clone(), axis.clone()]).await?;
    let inverted = call(runtime, "not", std::slice::from_ref(value)).await?;
    let unselected = call(runtime, "sum", &[inverted.value().clone(), axis.clone()]).await?;
    Ok([("True".into(), selected), ("False".into(), unselected)])
}

pub(super) async fn nonzero(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    axis: &Value,
) -> BuiltinResult<RootedValue> {
    let nonzero = call(runtime, "ne", &[value.clone(), Value::Num(0.0)]).await?;
    let missing = call(runtime, "ismissing", std::slice::from_ref(value)).await?;
    let present = call(runtime, "not", &[missing.value().clone()]).await?;
    let selected = call(
        runtime,
        "and",
        &[nonzero.value().clone(), present.value().clone()],
    )
    .await?;
    call(runtime, "sum", &[selected.value().clone(), axis.clone()]).await
}

pub(super) async fn unique(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    axis: &Value,
) -> BuiltinResult<RootedValue> {
    workspace(runtime)?;
    let shape = crate::builtins::common::shape::value_dimensions_borrowed(value)?;
    let controls = [axis.clone()];
    let geometry = crate::builtins::math::reduction::sum::reduction_geometry(
        shape.as_slice(),
        crate::call::FunctionArgumentView::from_slice(&controls),
        runtime,
    )
    .await?;
    let mut counts = Vec::with_capacity(geometry.output_len());
    let mut cooperation = runtime.map(RuntimeContext::cpu_cooperation);
    for output in 0..geometry.output_len() {
        workspace(runtime)?;
        let mut indices = Vec::with_capacity(geometry.factor());
        for ordinal in 0..geometry.factor() {
            let index = geometry
                .source(output, ordinal)
                .ok_or_else(|| invalid("canonical reduction slice exceeds its source"))?;
            indices.push(
                index
                    .checked_add(1)
                    .ok_or_else(|| invalid("source index overflow"))?,
            );
            if let Some(cooperation) = &mut cooperation {
                cooperation
                    .checkpoint(1)
                    .await
                    .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
            }
        }
        workspace(runtime)?;
        let selectors = [crate::indexing::selectors::SliceSelector::Indices(
            indices.into(),
        )];
        let plan = match runtime {
            Some(runtime) => crate::indexing::plan::build_index_plan_in_context(
                runtime,
                &selectors,
                1,
                shape.as_slice(),
            )?,
            None => crate::indexing::plan::build_index_plan(&selectors, 1, shape.as_slice())?,
        };
        let slice =
            crate::indexing::value::read_with_plan_in_context(runtime, value.clone(), &plan)?;
        let slice = RootedValue::in_optional_context(slice, runtime)?;
        // unique keeps exact native numeric storage. Counting its nonmissing
        // result also removes every NaN even when unique distinguishes NaNs.
        let distinct = call(runtime, "unique", &[slice.value().clone()]).await?;
        let missing = call(runtime, "ismissing", &[distinct.value().clone()]).await?;
        let present = call(runtime, "not", &[missing.value().clone()]).await?;
        let count = call(
            runtime,
            "sum",
            &[present.value().clone(), Value::from("all")],
        )
        .await?;
        let number = match count.value() {
            Value::Num(number) => *number,
            Value::Tensor(tensor) if tensor.len() == 1 => {
                crate::builtins::common::tensor::tensor_value_f64(tensor, 0)
            }
            _ => {
                return Err(invalid(
                    "canonical count reduction did not return a double scalar",
                ))
            }
        };
        counts.push(number);
    }
    workspace(runtime)?;
    RootedValue::in_optional_context(
        Value::Tensor(Tensor::new(counts, geometry.output_shape().to_vec()).map_err(invalid)?),
        runtime,
    )
}
