//! `gray2rgb` compatibility helper for replicating grayscale images into RGB.

#[cfg(test)]
use runmat_builtins::GRAY2RGB_INTEGER_CAPABILITIES;
use runmat_builtins::{
    BuiltinBindingIdentity, BuiltinCatalogIdentity, BuiltinErrorDescriptor,
    BuiltinPreparationFormId, GRAY2RGB_DESCRIPTOR, GRAY2RGB_ERROR_INTERNAL,
    GRAY2RGB_ERROR_INVALID_INPUT, GRAY2RGB_ERROR_TOO_MANY_INPUTS, GRAY2RGB_ERROR_TOO_MANY_OUTPUTS,
    GRAY2RGB_EXTENSIONS,
};
use runmat_macros::runtime_builtin;
use runmat_value::{LogicalArray, NumericDType, Value};

use crate::builtins::image::color::common;
use crate::context::host_presentation::{select_exact_host_sink, ExactHostSink, HostSinkReceipt};
use crate::context::preparation::{
    execute_request, AdmittedBuiltinPreparation, BuiltinPreparationAdmission,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const NAME: &str = "gray2rgb";

struct SelectedGrayHostSink {
    receipt: HostSinkReceipt,
    source: runmat_accelerate_api::GpuTensorHandle,
    output_shape: Vec<usize>,
    output_dtype: Option<NumericDType>,
}

fn gray2rgb_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    gray2rgb_error_with_message(error.message, error)
}

fn gray2rgb_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn gray2rgb_map_error(
    err: RuntimeError,
    fallback: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    if err.identifier().is_some() {
        err
    } else {
        build_runtime_error(err.message().to_string())
            .with_builtin(NAME)
            .with_identifier(
                fallback
                    .identifier
                    .expect("closed grayscale conversion error"),
            )
            .with_source(err)
            .build()
    }
}

#[runtime_builtin(
    name = "gray2rgb",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::image::color::gray2rgb"
)]
async fn gray2rgb_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    gray: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    if !rest.is_empty() {
        return Err(gray2rgb_error(&GRAY2RGB_ERROR_TOO_MANY_INPUTS));
    }
    crate::output_count::validate_fixed_outputs(
        &GRAY2RGB_DESCRIPTOR,
        &GRAY2RGB_ERROR_TOO_MANY_OUTPUTS,
        NAME,
    )?;
    crate::compatibility::ensure_builtin_extension_enabled(&GRAY2RGB_EXTENSIONS[0], NAME)?;
    let prepare = admit_gray(&gray)?;
    let selected = match &gray {
        Value::GpuTensor(handle) => {
            let pixels = u64::try_from(handle.shape()[0])
                .ok()
                .and_then(|rows| rows.checked_mul(u64::try_from(handle.shape()[1]).ok()?));
            let logical = runmat_accelerate_api::handle_is_logical(handle);
            let width = if logical {
                1
            } else {
                handle.physical().element_type().element_size() as u64
            };
            let output_bytes = pixels
                .and_then(|pixels| pixels.checked_mul(3))
                .and_then(|elements| elements.checked_mul(width))
                .map(runmat_execution::ResourceByteBound::Known)
                .unwrap_or(runmat_execution::ResourceByteBound::Unavailable(
                    runmat_execution::ResourceBoundUnavailable::NoRetainedValueBound,
                ));
            let host_compute_scratch = pixels
                .and_then(|pixels| pixels.checked_mul(if logical { 1 } else { 24 }))
                .map(runmat_execution::ResourceByteBound::Known)
                .unwrap_or(runmat_execution::ResourceByteBound::Unavailable(
                    runmat_execution::ResourceBoundUnavailable::NoScratchBound,
                ));
            select_exact_host_sink(
                runtime.as_ref(),
                ExactHostSink {
                    operation: NAME,
                    variant: "gray.host_gather_replicate.v1",
                    source: handle,
                    domain_facts: runmat_execution::Digest::sha256(
                        serde_json::to_vec(&(
                            handle.shape(),
                            handle.physical().element_type(),
                            logical,
                            handle.view().layout(),
                        ))
                        .expect("typed grayscale facts serialize"),
                    ),
                    output_bytes,
                    host_compute_scratch,
                },
            )?
            .map(|receipt| SelectedGrayHostSink {
                receipt,
                source: handle.clone(),
                output_shape: vec![handle.shape()[0], handle.shape()[1], 3],
                output_dtype: if logical {
                    None
                } else {
                    Some(gray_numeric_dtype(handle))
                },
            })
        }
        _ => None,
    };
    if !prepare {
        return gray2rgb_execute(gray, selected).await;
    }
    let request = AdmittedBuiltinPreparation::new(
        BuiltinPreparationAdmission {
            binding: BuiltinBindingIdentity {
                builtin: BuiltinCatalogIdentity { name: NAME },
                variant: "default",
            },
            form: BuiltinPreparationFormId(0),
            signature: 0,
            input_count: 1,
            requested_outputs: crate::output_count::current_output_count(),
        },
        vec![gray],
    )?;
    let execute = |mut operands: Vec<Value>| async move {
        gray2rgb_execute(
            operands.pop().expect("one admitted grayscale operand"),
            selected,
        )
        .await
    };
    execute_request(runtime.as_ref(), request, execute).await
}

fn admit_gray(value: &Value) -> BuiltinResult<bool> {
    match value {
        Value::Num(_) | Value::Int(_) | Value::Bool(_) => Ok(true),
        Value::Tensor(tensor) if tensor.shape().len() == 2 => Ok(true),
        Value::LogicalArray(array) if array.shape.len() == 2 => Ok(true),
        Value::GpuTensor(handle) if handle.shape().len() == 2 => {
            if runmat_accelerate_api::handle_is_logical(handle) {
                // Logical resident images keep their existing owner-aware gather path.
                return Ok(false);
            }
            common::resident_numeric_dtype(handle, NAME)
                .map_err(|err| gray2rgb_map_error(err, &GRAY2RGB_ERROR_INVALID_INPUT))?;
            Ok(true)
        }
        Value::Tensor(_) | Value::LogicalArray(_) | Value::GpuTensor(_) => {
            Err(gray2rgb_error_with_message(
                "gray2rgb: expected an MxN grayscale image",
                &GRAY2RGB_ERROR_INVALID_INPUT,
            ))
        }
        _ => Ok(false),
    }
}

async fn gray2rgb_execute(
    gray: Value,
    selected: Option<SelectedGrayHostSink>,
) -> BuiltinResult<crate::execution::RootedValue> {
    let gathered = if matches!(gray, Value::GpuTensor(_)) {
        common::gather_value(NAME, &gray)
            .await
            .map_err(|err| gray2rgb_map_error(err, &GRAY2RGB_ERROR_INVALID_INPUT))?
    } else {
        gray
    };
    let result = match gathered {
        Value::LogicalArray(logical) => replicate_logical(logical),
        Value::Bool(value) => replicate_logical(
            LogicalArray::new(vec![u8::from(value)], vec![1, 1])
                .map_err(|err| gray2rgb_error_with_message(err, &GRAY2RGB_ERROR_INTERNAL))?,
        ),
        gathered => gray2rgb_numeric(gathered),
    };
    if let Some(selected) = selected {
        let published = selected.source.allocation_lease().validate_live().is_ok()
            && match (&result, selected.output_dtype) {
                (Ok(Value::LogicalArray(output)), None) => output.shape == selected.output_shape,
                (Ok(Value::Tensor(output)), Some(dtype)) => {
                    output.shape() == selected.output_shape && output.numeric_dtype() == dtype
                }
                _ => false,
            };
        selected.receipt.finish(published);
    }
    let output = result?;
    crate::execution::RootedValue::new(output)
        .map_err(|err| gray2rgb_map_error(err.into_runtime_error(), &GRAY2RGB_ERROR_INTERNAL))
}

fn gray_numeric_dtype(handle: &runmat_accelerate_api::GpuTensorHandle) -> NumericDType {
    use runmat_accelerate_api::NumericElementType;
    match handle.physical().element_type() {
        NumericElementType::F32 => NumericDType::F32,
        NumericElementType::F64 => NumericDType::F64,
        NumericElementType::I8 => NumericDType::I8,
        NumericElementType::I16 => NumericDType::I16,
        NumericElementType::I32 => NumericDType::I32,
        NumericElementType::I64 => NumericDType::I64,
        NumericElementType::U8 => NumericDType::U8,
        NumericElementType::U16 => NumericDType::U16,
        NumericElementType::U32 => NumericDType::U32,
        NumericElementType::U64 => NumericDType::U64,
    }
}

fn replicate_logical(logical: LogicalArray) -> BuiltinResult<Value> {
    if logical.shape.len() != 2 {
        return Err(gray2rgb_error_with_message(
            "gray2rgb: expected an MxN grayscale image",
            &GRAY2RGB_ERROR_INVALID_INPUT,
        ));
    }
    let rows = logical.shape[0];
    let cols = logical.shape[1];
    let mut data = Vec::with_capacity(logical.data.len().saturating_mul(3));
    for _ in 0..3 {
        data.extend_from_slice(&logical.data);
    }
    let output = LogicalArray::new(data, vec![rows, cols, 3])
        .map_err(|err| gray2rgb_error_with_message(err, &GRAY2RGB_ERROR_INTERNAL))?;
    Ok(Value::LogicalArray(output))
}

fn gray2rgb_numeric(gathered: Value) -> BuiltinResult<Value> {
    let tensor = crate::builtins::common::tensor::value_into_tensor_for(NAME, gathered)
        .map_err(|err| gray2rgb_error_with_message(err, &GRAY2RGB_ERROR_INVALID_INPUT))?;
    let (rows, cols) = common::grayscale_shape(&tensor, NAME)
        .map_err(|err| gray2rgb_map_error(err, &GRAY2RGB_ERROR_INVALID_INPUT))?;
    let pixels = rows * cols;
    let indices: Vec<usize> = (0..3).flat_map(|_| 0..pixels).collect();
    let storage = tensor
        .into_numeric_storage()
        .map_err(|err| gray2rgb_error_with_message(err, &GRAY2RGB_ERROR_INTERNAL))?
        .gather(&indices)
        .map_err(|err| gray2rgb_error_with_message(err, &GRAY2RGB_ERROR_INTERNAL))?;
    let out = runmat_value::Tensor::from_numeric_storage(storage, vec![rows, cols, 3])
        .map_err(|err| gray2rgb_error_with_message(err, &GRAY2RGB_ERROR_INTERNAL))?;
    Ok(common::image_value_from_tensor(out))
}

#[cfg(test)]
mod tests;
