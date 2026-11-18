//! Ordinal values reuse the numeric median, rounding and categorical owners.
use super::*;
use crate::builtins::table;
use crate::execution::RootedValue;

pub(super) fn accepts(value: &Value) -> bool {
    matches!(value, Value::Object(object) if object.is_class(runmat_types::standard::CATEGORICAL))
}
fn workspace(runtime: Option<&RuntimeContext>) -> BuiltinResult<()> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "median",
        "ordinal categorical median workspace requires an unrestricted host context",
    )
}
pub(super) struct Prepared {
    source: RootedValue,
    codes: RootedValue,
}
pub(super) async fn prepare(
    runtime: Option<&RuntimeContext>,
    value: &Value,
) -> BuiltinResult<Prepared> {
    // Refuse finite before roots, dictionary validation or parser scratch.
    workspace(runtime)?;
    let source = RootedValue::in_optional_context(value.clone(), runtime)?;
    let Value::Object(object) = source.value() else {
        unreachable!("categorical admission")
    };
    let view = table::categorical_label_view(object)?;
    if !view.is_ordinal() {
        return Err(median_invalid_input(
            "median requires ordinal categorical input",
        ));
    }
    let codes = view.checked_code_component(runtime).await?;
    if codes.integer_storage().is_none() && view.dictionary_len() as u128 > (1u128 << 52) {
        return Err(crate::build_runtime_error(
            "median: floating categorical midpoint precision exceeds the exact half-integer range",
        )
        .with_builtin("median")
        .with_identifier("RunMat:median:UnsupportedForm")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build());
    }
    let codes = RootedValue::in_optional_context(Value::Tensor(codes.clone()), runtime)?;
    let codes = if matches!(codes.value(), Value::Tensor(codes) if codes.numeric_dtype() == NumericDType::F32)
    {
        // Single code storage can lose a half-category midpoint. Exact F32
        // positions promote through the canonical numeric conversion owner.
        let converted = subcall(runtime, "double", codes.value()).await?;
        let tensor = tensor::value_into_tensor_for("median", converted.value().clone())
            .map_err(median_internal_error)?;
        RootedValue::in_optional_context(Value::Tensor(tensor), runtime)?
    } else {
        codes
    };
    workspace(runtime)?;
    Ok(Prepared { source, codes })
}
async fn subcall(
    runtime: Option<&RuntimeContext>,
    name: &str,
    value: &Value,
) -> BuiltinResult<RootedValue> {
    workspace(runtime)?;
    let values = [value.clone()];
    let arguments = crate::call::BuiltinArguments::from_borrowed(&values, runtime)?;
    let output = crate::dispatcher::call_retained_builtin_single(name, arguments, runtime).await?;
    workspace(runtime)?;
    Ok(output)
}
pub(super) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    source: Prepared,
    args: &ParsedArguments,
) -> BuiltinResult<Value> {
    workspace(runtime)?;
    let Value::Tensor(codes) = source.codes.value() else {
        return Err(median_internal_error(
            "categorical code conversion did not retain a numeric tensor",
        ));
    };
    let reduced = median_tensor(
        codes.clone(),
        args.axes.clone(),
        args.nan_mode,
        args.weights.as_ref(),
        runtime,
    )?;
    let reduced = RootedValue::in_optional_context(Value::Tensor(reduced), runtime)?;
    // The pinned ordinal rule rounds the category-position midpoint to the
    // nearest category, choosing the higher category at a half-position tie.
    // Positive positions use canonical round; NaN remains undefined.
    let rounded = subcall(runtime, "round", reduced.value()).await?;
    let codes = tensor::value_into_tensor_for("median", rounded.value().clone())
        .map_err(median_internal_error)?;
    let Value::Object(object) = source.source.value() else {
        unreachable!("retained categorical source")
    };
    let output = table::categorical_label_view(object)?
        .with_reduced_codes(runtime, codes)
        .await?;
    workspace(runtime)?;
    Ok(output.value().clone())
}
