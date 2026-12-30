use runmat_accelerate_api::{AccelProvider, GpuTensorHandle, GpuTensorStorage};
use runmat_builtins::BuiltinErrorDescriptor;
use runmat_value::Value;

use crate::builtins::common::gpu_helpers;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

/// These rounding operations leave implicit zeros unchanged. Preserve integer
/// storage directly so that large values never pass through floating point.
pub(super) fn round_sparse(
    matrix: runmat_value::SparseTensor,
    builtin: &'static str,
    round: fn(f64) -> f64,
) -> BuiltinResult<Value> {
    if matrix.integer_storage().is_some() {
        return Ok(Value::SparseTensor(matrix));
    }
    let runtime = crate::context::legacy::active();
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        builtin,
        "sparse rounding requires host workspace",
    )?;
    crate::builtins::math::elementwise::sparse::map_sparse_components(
        &matrix,
        builtin,
        true,
        |x, y| (round(x), round(y)),
    )
}

pub(super) fn error_with_detail(
    builtin: &str,
    error: &'static BuiltinErrorDescriptor,
    detail: impl std::fmt::Display,
) -> RuntimeError {
    let mut builder =
        build_runtime_error(format!("{}: {detail}", error.message)).with_builtin(builtin);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

pub(super) fn reject_excess_outputs(
    builtin: &str,
    error: &'static BuiltinErrorDescriptor,
) -> BuiltinResult<()> {
    if matches!(crate::output_count::current_output_count(), Some(count) if count > 1) {
        return Err(error_with_detail(
            builtin,
            error,
            "only one output is supported",
        ));
    }
    Ok(())
}

pub(super) fn validate_provider_output(
    provider: &'static dyn AccelProvider,
    input: &GpuTensorHandle,
    output: GpuTensorHandle,
    builtin: &str,
    internal_error: &'static BuiltinErrorDescriptor,
) -> BuiltinResult<Value> {
    validate_provider_output_with_storage(
        provider,
        input,
        output,
        GpuTensorStorage::Real,
        builtin,
        internal_error,
    )
}

pub(super) fn validate_provider_output_with_storage(
    provider: &'static dyn AccelProvider,
    input: &GpuTensorHandle,
    output: GpuTensorHandle,
    storage: GpuTensorStorage,
    builtin: &str,
    internal_error: &'static BuiltinErrorDescriptor,
) -> BuiltinResult<Value> {
    let valid = gpu_helpers::numeric_descriptor_matches_source(input, &output)
        && gpu_helpers::unary_gpu_output_matches(
            &output,
            input,
            provider,
            gpu_helpers::UnaryGpuOutputContract {
                storage,
                precision: runmat_accelerate_api::handle_precision(input),
                integer: None,
                logical: false,
                alias: gpu_helpers::GpuOutputAliasPolicy::RequireDistinctAllocation,
            },
        );
    if !valid {
        let mut error = error_with_detail(
            builtin,
            internal_error,
            "provider returned malformed unary output",
        );
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        return Err(gpu_helpers::reject_gpu_output(output, error));
    }
    let output = gpu_helpers::propagate_owned_output_provenance(output, [input])?;
    gpu_helpers::resident_gpu_value(output)
}

pub(super) fn input_provider(
    input: &GpuTensorHandle,
    builtin: &str,
    internal_error: &'static BuiltinErrorDescriptor,
) -> BuiltinResult<&'static dyn AccelProvider> {
    let provider = gpu_helpers::require_resident_compute_owner(input, || {
        error_with_detail(
            builtin,
            internal_error,
            "no acceleration provider owns the input handle",
        )
    })?;
    let element = gpu_helpers::expected_handle_numeric_element_type(input)
        .map_err(|error| error_with_detail(builtin, internal_error, error))?;
    if !gpu_helpers::numeric_descriptor_matches(
        input,
        element,
        runmat_accelerate_api::handle_storage(input),
    ) || (!input.shape().contains(&0)
        && input
            .shape()
            .iter()
            .try_fold(1usize, |count, extent| count.checked_mul(*extent))
            .is_none())
    {
        return Err(error_with_detail(
            builtin,
            internal_error,
            "malformed resident input descriptor",
        ));
    }
    Ok(provider)
}

/// Root a rounding result at its numerical or synchronous object publication.
pub(super) fn round_duration(
    runtime: Option<&crate::context::RuntimeContext>,
    name: &str,
    error: &'static BuiltinErrorDescriptor,
    input: &Value,
    args: crate::call::FunctionArgumentView<'_>,
    operation: fn(f64) -> f64,
) -> BuiltinResult<crate::execution::RootedValue> {
    use crate::builtins::duration::{
        duration_format_from_value, duration_object_from_days_tensor,
        duration_tensor_from_duration_value,
    };
    let unit = match args.len() {
        0 => Some(1.0 / 86400.0),
        1 => crate::builtins::common::tensor::value_to_string(&args[0])
            .and_then(|s| runmat_builtins::duration_round_days(&s)),
        _ => None,
    }
    .ok_or_else(|| {
        error_with_detail(
            name,
            error,
            "expected one duration and an optional time unit",
        )
    })?;
    let source = duration_tensor_from_duration_value(input)?;
    let values = source
        .materialize_f64()
        .iter()
        .map(|&days| {
            let x = days / unit;
            // Division can move an exact minute or half-second by one ULP.
            let half = (x * 2.).round() / 2.;
            let normalized = if half.is_finite() && (x.next_up() == half || x.next_down() == half) {
                half
            } else {
                x
            };
            if !normalized.is_finite() || normalized.abs() >= 2.0_f64.powi(52) {
                days
            } else {
                operation(normalized) * unit
            }
        })
        .collect();
    let result = runmat_value::Tensor::new(values, source.shape().to_vec())
        .map_err(|e| error_with_detail(name, error, e))?;
    root_output(duration_object_from_days_tensor(
        runtime,
        result,
        duration_format_from_value(input)?,
    )?)
}

pub(super) fn root_output(
    value: runmat_value::Value,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    crate::execution::RootedValue::new(value).map_err(|error| error.into_runtime_error())
}
