use super::*;

pub(super) async fn convert(
    runtime: Option<&crate::context::RuntimeContext>,
    value: Value,
    template: OutputTemplate,
    mut borrowed: Vec<runmat_accelerate_api::GpuTensorHandle>,
    host_cast_output: Option<crate::context::preparation::PreparedHostNumericalOutput>,
) -> BuiltinResult<RootedValue> {
    if let Value::Object(object) = &value {
        // Categorical and nominal arrays convert to their level numbers,
        // with NaN for undefined elements (stats/nominal.html lists double
        // among the functions that accept nominal arrays).
        if crate::builtins::table::categorical_label_view(object).is_ok() {
            if let Some(codes) = object.property("Codes") {
                let codes = codes.clone();
                return Box::pin(convert(
                    runtime,
                    codes,
                    template,
                    borrowed,
                    host_cast_output,
                ))
                .await;
            }
        }
        if let Some(half) = object.half_array() {
            if host_cast_output.is_some() || !matches!(template, OutputTemplate::Default) {
                return Err(double_error_with_detail(
                    &runmat_builtins::DOUBLE_ERROR_INVALID_INPUT,
                    "half conversion requires the ordinary host output form",
                ));
            }
            let output =
                super::super::half::widen(runtime, half, super::super::half::Target::Double)
                    .await?;
            return RootedValue::in_optional_context(output, runtime);
        }
    }
    // Services may transform the operand; protect both originals and the
    // actual prepared resident payload, and re-admit through the domain body.
    if let Value::GpuTensor(handle) = &value {
        borrowed.push(handle.clone());
    }
    let protected: Vec<_> = borrowed.iter().collect();
    let _borrowed_metadata: Vec<_> = protected
        .iter()
        .map(|handle| crate::builtins::common::gpu_helpers::ResidencyRestoreGuard::new(handle))
        .collect();
    let converted = match value {
        Value::GpuTensor(handle) => double_from_gpu(handle, &protected).await?,
        host => host::convert(runtime, host, host_cast_output)?,
    };
    let intermediate = match &converted {
        Value::GpuTensor(handle) => Some(handle.clone()),
        _ => None,
    };
    let mut template_protected = protected.clone();
    if let Some(handle) = &intermediate {
        template_protected.push(handle);
    }
    let result = apply_output_template(converted, &template, &template_protected).await?;
    RootedValue::new(result).map_err(|cause| cause.into_runtime_error())
}
