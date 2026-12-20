use super::*;

pub(super) async fn convert(
    runtime: Option<&crate::context::RuntimeContext>,
    value: Value,
    template: OutputTemplate,
    mut borrowed: Vec<runmat_accelerate_api::GpuTensorHandle>,
    host_cast_output: Option<crate::context::preparation::PreparedHostNumericalOutput>,
) -> BuiltinResult<RootedValue> {
    let value = match &value {
        Value::Object(object) if crate::builtins::table::categorical_label_view(object).is_ok() => {
            let view = crate::builtins::table::categorical_label_view(object)?;
            Value::Tensor(view.checked_code_component(runtime).await?.clone())
        }
        _ => value,
    };
    if let Value::Object(object) = &value {
        if let Some(half) = object.half_array() {
            if host_cast_output.is_some() || !matches!(template, OutputTemplate::Default) {
                return Err(single_error_with_detail(
                    &runmat_builtins::SINGLE_ERROR_INVALID_INPUT,
                    "half conversion requires the ordinary host output form",
                ));
            }
            let output =
                super::super::half::widen(runtime, half, super::super::half::Target::Single)
                    .await?;
            return RootedValue::in_optional_context(output, runtime);
        }
    }
    template.validate_input(&value)?;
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
        Value::GpuTensor(handle) => single_from_gpu(handle, &protected).await?,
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
