//! MATLAB-compatible `rgb2hsv` conversion.

use runmat_builtins::{
    BuiltinBindingIdentity, BuiltinCatalogIdentity, BuiltinErrorDescriptor,
    BuiltinPreparationFormId, RgbConversion, RGB2HSV_DESCRIPTOR, RGB2HSV_ERROR_INTERNAL,
    RGB2HSV_ERROR_INVALID_INPUT, RGB2HSV_ERROR_TOO_MANY_INPUTS, RGB2HSV_ERROR_TOO_MANY_OUTPUTS,
};
#[cfg(test)]
use runmat_builtins::{BuiltinIntegerInputAvailability, RGB2HSV_INTEGER_CAPABILITIES};
use runmat_macros::runtime_builtin;
use runmat_value::{NumericDType, Value};

use crate::builtins::image::color::common;
use crate::builtins::image::color::rgb_input;
use crate::builtins::image::color::rgb_presentation::{self, SelectedRgbPresentation};
use crate::context::preparation::{
    execute_request, AdmittedBuiltinPreparation, BuiltinPreparationAdmission,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const NAME: &str = "rgb2hsv";

fn rgb2hsv_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    rgb2hsv_error_with_message(error.message, error)
}

fn rgb2hsv_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn rgb2hsv_map_error(err: RuntimeError, fallback: &'static BuiltinErrorDescriptor) -> RuntimeError {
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
    name = "rgb2hsv",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::image::color::rgb2hsv"
)]
async fn rgb2hsv_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    rgb: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    if !rest.is_empty() {
        return Err(rgb2hsv_error(&RGB2HSV_ERROR_TOO_MANY_INPUTS));
    }
    crate::output_count::validate_fixed_outputs(
        &RGB2HSV_DESCRIPTOR,
        &RGB2HSV_ERROR_TOO_MANY_OUTPUTS,
        NAME,
    )?;
    let admitted = rgb_input::admitted(&rgb, NAME, RgbConversion::Hsv, |err| {
        rgb2hsv_map_error(err, &RGB2HSV_ERROR_INVALID_INPUT)
    })?;
    let resident_sources = match &rgb {
        Value::GpuTensor(handle) => vec![handle.clone()],
        _ => Vec::new(),
    };
    let selected = match (&rgb, &admitted) {
        (Value::GpuTensor(owner), rgb_input::RgbAdmission::PreparedResident(input)) => {
            rgb_presentation::select(runtime.as_ref(), NAME, owner, *input, RgbConversion::Hsv)?
        }
        _ => None,
    };
    if !admitted.prepares() {
        return rgb2hsv_execute(rgb, resident_sources, selected).await;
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
        rgb2hsv_execute(
            operands.pop().expect("one admitted RGB operand"),
            resident_sources,
            selected,
        )
        .await
    };
    execute_request(runtime.as_ref(), request, execute).await
}

async fn rgb2hsv_execute(
    rgb: Value,
    resident_sources: Vec<runmat_accelerate_api::GpuTensorHandle>,
    mut selected: Option<SelectedRgbPresentation>,
) -> BuiltinResult<crate::execution::RootedValue> {
    let resident_guard = common::protect_resident_inputs(&resident_sources);
    let tensor = match rgb {
        Value::Tensor(tensor) => tensor,
        other => common::gather_tensor(NAME, other)
            .await
            .map_err(|err| rgb2hsv_map_error(err, &RGB2HSV_ERROR_INVALID_INPUT))?,
    };
    resident_guard.restore();
    let layout = rgb_input::host_layout(&tensor, NAME, RgbConversion::Hsv)
        .map_err(|err| rgb2hsv_map_error(err, &RGB2HSV_ERROR_INVALID_INPUT))?;
    let input_dtype = tensor.numeric_dtype();
    let dtype = common::image_output_dtype(input_dtype);
    let values = common::tensor_values_f64(&tensor);
    let mut data = vec![0.0; values.len()];
    for pixel in 0..layout.pixels() {
        let r = common::clamp01(common::unit_value(
            values[layout.index(pixel, 0)],
            input_dtype,
        ));
        let g = common::clamp01(common::unit_value(
            values[layout.index(pixel, 1)],
            input_dtype,
        ));
        let b = common::clamp01(common::unit_value(
            values[layout.index(pixel, 2)],
            input_dtype,
        ));
        let (h, s, v) = rgb_to_hsv_unit(r, g, b);
        data[layout.index(pixel, 0)] = cast_float(h, dtype);
        data[layout.index(pixel, 1)] = cast_float(s, dtype);
        data[layout.index(pixel, 2)] = cast_float(v, dtype);
    }
    let out = common::tensor_with_dtype(data, layout.output_shape(), dtype, NAME)
        .map_err(|err| rgb2hsv_map_error(err, &RGB2HSV_ERROR_INTERNAL))?;
    let output = rgb_presentation::publish(&mut selected, || {
        common::restore_resident_numeric_result_for_sources(
            &resident_sources,
            common::image_value_from_tensor(out),
            NAME,
        )
    })?;
    crate::execution::RootedValue::new(output)
        .map_err(|err| rgb2hsv_map_error(err.into_runtime_error(), &RGB2HSV_ERROR_INTERNAL))
}

pub(crate) fn rgb_to_hsv_unit(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let h = if delta == 0.0 {
        0.0
    } else if max == r {
        ((g - b) / delta).rem_euclid(6.0) / 6.0
    } else if max == g {
        ((b - r) / delta + 2.0) / 6.0
    } else {
        ((r - g) / delta + 4.0) / 6.0
    };
    let s = if max == 0.0 { 0.0 } else { delta / max };
    (h, s, max)
}

fn cast_float(value: f64, dtype: NumericDType) -> f64 {
    if matches!(dtype, NumericDType::F32) {
        (value as f32) as f64
    } else {
        value
    }
}

#[cfg(test)]
mod tests;
