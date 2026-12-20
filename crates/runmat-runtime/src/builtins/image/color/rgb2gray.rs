//! MATLAB-compatible `rgb2gray` conversion.

use runmat_builtins::{
    BuiltinBindingIdentity, BuiltinCatalogIdentity, BuiltinErrorDescriptor,
    BuiltinPreparationFormId, RgbConversion, RGB2GRAY_DESCRIPTOR, RGB2GRAY_ERROR_INTERNAL,
    RGB2GRAY_ERROR_INVALID_INPUT, RGB2GRAY_ERROR_TOO_MANY_INPUTS, RGB2GRAY_ERROR_TOO_MANY_OUTPUTS,
};
#[cfg(test)]
use runmat_builtins::{
    BuiltinIntegerInputAvailability, BuiltinIntegerOverflowRule, RGB2GRAY_INTEGER_CAPABILITIES,
};
use runmat_macros::runtime_builtin;
use runmat_value::{NumericDType, NumericScalar, NumericStorage, Tensor, Value};

use crate::builtins::image::color::common;
use crate::builtins::image::color::rgb_input;
use crate::builtins::image::color::rgb_presentation::{self, SelectedRgbPresentation};
use crate::context::preparation::{
    execute_request, AdmittedBuiltinPreparation, BuiltinPreparationAdmission,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const NAME: &str = "rgb2gray";

fn rgb2gray_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    rgb2gray_error_with_message(error.message, error)
}

fn rgb2gray_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn rgb2gray_map_error(
    err: RuntimeError,
    fallback: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    if err.identifier().is_some() {
        err
    } else {
        build_runtime_error(err.message().to_string())
            .with_builtin(NAME)
            .with_identifier(fallback.identifier.expect("closed RGB conversion error"))
            .with_source(err)
            .build()
    }
}

#[runtime_builtin(
    name = "rgb2gray",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::image::color::rgb2gray"
)]
async fn rgb2gray_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    rgb: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    if !rest.is_empty() {
        return Err(rgb2gray_error(&RGB2GRAY_ERROR_TOO_MANY_INPUTS));
    }
    crate::output_count::validate_fixed_outputs(
        &RGB2GRAY_DESCRIPTOR,
        &RGB2GRAY_ERROR_TOO_MANY_OUTPUTS,
        NAME,
    )?;
    let admitted = rgb_input::admitted(&rgb, NAME, RgbConversion::Gray, |err| {
        rgb2gray_map_error(err, &RGB2GRAY_ERROR_INVALID_INPUT)
    })?;
    let resident_sources = match &rgb {
        Value::GpuTensor(handle) => vec![handle.clone()],
        _ => Vec::new(),
    };
    let selected = match (&rgb, &admitted) {
        (Value::GpuTensor(owner), rgb_input::RgbAdmission::PreparedResident(input)) => {
            rgb_presentation::select(runtime.as_ref(), NAME, owner, *input, RgbConversion::Gray)?
        }
        _ => None,
    };
    if !admitted.prepares() {
        return rgb2gray_execute(rgb, resident_sources, selected).await;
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
        vec![rgb],
    )?;
    let execute = |mut operands: Vec<Value>| async move {
        rgb2gray_execute(
            operands.pop().expect("one admitted RGB operand"),
            resident_sources,
            selected,
        )
        .await
    };
    execute_request(runtime.as_ref(), request, execute).await
}

async fn rgb2gray_execute(
    rgb: Value,
    resident_sources: Vec<runmat_accelerate_api::GpuTensorHandle>,
    mut selected: Option<SelectedRgbPresentation>,
) -> BuiltinResult<crate::execution::RootedValue> {
    let resident_guard = common::protect_resident_inputs(&resident_sources);
    let tensor = match rgb {
        Value::Tensor(tensor) => tensor,
        other => common::gather_tensor(NAME, other)
            .await
            .map_err(|err| rgb2gray_map_error(err, &RGB2GRAY_ERROR_INVALID_INPUT))?,
    };
    resident_guard.restore();
    let out = rgb2gray_tensor(&tensor)
        .map_err(|err| rgb2gray_map_error(err, &RGB2GRAY_ERROR_INTERNAL))?;
    let output = rgb_presentation::publish(&mut selected, || {
        common::restore_resident_numeric_result_for_sources(
            &resident_sources,
            common::image_value_from_tensor(out),
            NAME,
        )
    })?;
    crate::execution::RootedValue::new(output)
        .map_err(|err| rgb2gray_map_error(err.into_runtime_error(), &RGB2GRAY_ERROR_INTERNAL))
}

fn rgb2gray_tensor(rgb: &Tensor) -> BuiltinResult<Tensor> {
    const RED: f64 = 0.298_936_021_293_775;
    const GREEN: f64 = 0.587_043_074_451_121;
    const BLUE: f64 = 0.114_020_904_255_103;

    let dtype = rgb.numeric_dtype();
    let layout = rgb_input::host_layout(rgb, NAME, RgbConversion::Gray)?;

    let pixels = layout.pixels();
    if rgb.len() != pixels * 3 {
        return Err(rgb2gray_error_with_message(
            "rgb2gray: image data length does not match shape",
            &RGB2GRAY_ERROR_INVALID_INPUT,
        ));
    }
    let mut grayscale = Vec::with_capacity(pixels);
    for pixel in 0..pixels {
        let r = rgb2gray_value(rgb, layout.index(pixel, 0))?;
        let g = rgb2gray_value(rgb, layout.index(pixel, 1))?;
        let b = rgb2gray_value(rgb, layout.index(pixel, 2))?;
        grayscale.push(RED * r + GREEN * g + BLUE * b);
    }

    let (storage, shape) = match layout {
        common::ColorLayout::Truecolor { rows, cols } => {
            (grayscale_storage(grayscale, dtype), vec![rows, cols])
        }
        common::ColorLayout::Colormap { rows } => {
            let mut repeated = vec![0.0; rows * 3];
            for channel in 0..3 {
                repeated[channel * rows..(channel + 1) * rows].copy_from_slice(&grayscale);
            }
            (NumericStorage::F64(repeated), vec![rows, 3])
        }
    };
    Tensor::from_numeric_storage(storage, shape)
        .map_err(|err| rgb2gray_error_with_message(err, &RGB2GRAY_ERROR_INTERNAL))
}

fn rgb2gray_value(rgb: &Tensor, index: usize) -> BuiltinResult<f64> {
    match rgb.numeric_value_at(index) {
        Some(NumericScalar::F64(value)) => Ok(value),
        Some(NumericScalar::F32(value)) => Ok(f64::from(value)),
        Some(NumericScalar::U8(value)) => Ok(f64::from(value)),
        Some(NumericScalar::U16(value)) => Ok(f64::from(value)),
        Some(value) => Err(rgb2gray_error_with_message(
            format!(
                "rgb2gray: unsupported numeric sample class {}",
                value.class_name()
            ),
            &RGB2GRAY_ERROR_INVALID_INPUT,
        )),
        None => Err(rgb2gray_error_with_message(
            format!(
                "rgb2gray: {} storage is unavailable at element {index}",
                rgb.numeric_dtype().class_name()
            ),
            &RGB2GRAY_ERROR_INVALID_INPUT,
        )),
    }
}

fn grayscale_storage(values: Vec<f64>, dtype: NumericDType) -> NumericStorage {
    match dtype {
        NumericDType::F64 => NumericStorage::F64(values),
        NumericDType::F32 => {
            NumericStorage::F32(values.into_iter().map(|value| value as f32).collect())
        }
        NumericDType::U8 => NumericStorage::U8(
            values
                .into_iter()
                .map(|value| value.round().clamp(0.0, f64::from(u8::MAX)) as u8)
                .collect(),
        ),
        NumericDType::U16 => NumericStorage::U16(
            values
                .into_iter()
                .map(|value| value.round().clamp(0.0, f64::from(u16::MAX)) as u16)
                .collect(),
        ),
        NumericDType::I8
        | NumericDType::I16
        | NumericDType::I32
        | NumericDType::I64
        | NumericDType::U32
        | NumericDType::U64 => unreachable!("unsupported rgb2gray class rejected before output"),
    }
}

#[cfg(test)]
mod tests;
