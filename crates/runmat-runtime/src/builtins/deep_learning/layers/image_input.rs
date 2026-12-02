use runmat_builtins::{DeepLearningLayerKind as K, DeepLearningLayerOption as O};
use runmat_value::{ObjectInstance, Value};
use std::collections::BTreeMap;

use super::{admitted_layer_options, declared_constructor_default, layer_object, tensor_value};
use crate::builtins::deep_learning::{
    deep_learning_error, logical_scalar, model::input_spec::ImageInputSize, scalar_text,
};
use crate::{call::BuiltinArguments, BuiltinResult};

pub(super) async fn construct(input_size: &Value, rest: BuiltinArguments) -> BuiltinResult<Value> {
    const FUNCTION: &str = "imageInputLayer";
    super::super::errors::admit_single_output(FUNCTION, &runmat_builtins::LAYER_INVALID_INPUT)?;
    let (size, extents) = ImageInputSize::parse(input_size, FUNCTION)?;
    let options = admitted_layer_options(rest, FUNCTION).await?;
    from_image_size(&size, extents, options, FUNCTION)
}

pub(in crate::builtins::deep_learning) fn from_image_size(
    size: &ImageInputSize,
    extents: Vec<f64>,
    mut options: BTreeMap<O, Value>,
    function: &'static str,
) -> BuiltinResult<Value> {
    for option in [
        O::Normalization,
        O::NormalizationDimension,
        O::SplitComplexInputs,
    ] {
        options
            .entry(option)
            .or_insert_with(|| declared_constructor_default(K::ImageInput, option));
    }
    let normalization = scalar_text(&options[&O::Normalization], function).ok();
    let split = logical_scalar(
        &options[&O::SplitComplexInputs],
        function,
        "SplitComplexInputs",
    )?;
    options.insert(O::SplitComplexInputs, Value::Bool(split));
    for option in [O::Normalization, O::NormalizationDimension] {
        if let Ok(text) = scalar_text(&options[&option], function) {
            options.insert(
                option,
                super::super::layer_helpers::character_row(&text.to_ascii_lowercase()),
            );
        }
    }
    for option in [O::Mean, O::StandardDeviation, O::Min, O::Max] {
        if let Some(value) = options.get(&option) {
            validate_statistic(
                size,
                option,
                value,
                normalization.as_deref(),
                split,
                function,
            )?;
        } else {
            options.insert(option, declared_constructor_default(K::ImageInput, option));
        }
    }
    let rank = extents.len();
    layer_object(
        K::ImageInput.class(),
        "Image Input",
        vec![("InputSize", tensor_value(extents, vec![1, rank], function)?)],
        options,
        function,
    )
}

pub(super) fn normalize_property_write(
    object: &ObjectInstance,
    property: &str,
    value: Value,
    function: &'static str,
) -> BuiltinResult<Value> {
    let option = match property {
        "NormalizationDimension" => {
            super::super::layer_helpers::options::validate(
                K::ImageInput,
                O::NormalizationDimension,
                &value,
                function,
            )?;
            let text = scalar_text(&value, function)?;
            return Ok(super::super::layer_helpers::character_row(
                &text.to_ascii_lowercase(),
            ));
        }
        "Mean" => O::Mean,
        "StandardDeviation" => O::StandardDeviation,
        "Min" => O::Min,
        "Max" => O::Max,
        _ => return Ok(value),
    };
    let size = ImageInputSize::from_layer(object, function)?;
    let mode = object
        .property("Normalization")
        .and_then(|value| scalar_text(value, function).ok());
    let split = object
        .property("SplitComplexInputs")
        .map(|value| logical_scalar(value, function, "SplitComplexInputs"))
        .transpose()?
        .unwrap_or(false);
    validate_statistic(&size, option, &value, mode.as_deref(), split, function)?;
    Ok(value)
}

fn validate_statistic(
    size: &ImageInputSize,
    option: O,
    value: &Value,
    mode: Option<&str>,
    split: bool,
    function: &'static str,
) -> BuiltinResult<()> {
    let name = option.canonical_name();
    let invalid = |detail| deep_learning_error(function, format!("{function}: {name} {detail}"));
    let (shape, complex): (&[usize], bool) = match value {
        Value::Num(_) | Value::Int(_) => (&[1, 1], false),
        Value::Complex(_, _) => (&[1, 1], true),
        Value::Tensor(tensor) => (tensor.shape(), false),
        Value::ComplexTensor(tensor) => (tensor.shape(), true),
        _ => return Err(invalid("must be a host numeric array")),
    };
    let compatible_mode = match option {
        O::Mean => ["zerocenter", "zscore"].as_slice(),
        O::StandardDeviation => ["zscore"].as_slice(),
        O::Min | O::Max => ["rescale-symmetric", "rescale-zero-one"].as_slice(),
        _ => unreachable!("image statistic"),
    };
    if !complex && shape == [0, 0] {
        return Ok(());
    }
    if !mode.is_some_and(|mode| compatible_mode.iter().any(|m| mode.eq_ignore_ascii_case(m))) {
        return Err(invalid("is not valid for the selected Normalization"));
    }
    if complex && (option != O::Mean || split) {
        return Err(invalid(
            "must be real for this image normalization configuration",
        ));
    }
    let channels = if split {
        size.channels
            .checked_mul(2)
            .ok_or_else(|| invalid("channel count overflows"))?
    } else {
        size.channels
    };
    // Trailing singleton dimensions do not change the array's size.
    let end = shape
        .iter()
        .rposition(|&extent| extent != 1)
        .map_or(0, |last| last + 1)
        .max(2.min(shape.len()));
    let valid_shape = match &shape[..end] {
        [h, w] => (*h == 1 && *w == 1) || (channels == 1 && *h == size.height && *w == size.width),
        [h, w, c] => {
            (*h == 1 && *w == 1 && (*c == 1 || *c == channels))
                || (*h == size.height && *w == size.width && *c == channels)
        }
        _ => false,
    };
    if !valid_shape {
        return Err(invalid(
            "must be scalar, 1-by-1-by-channels, or the full image shape",
        ));
    }
    Ok(())
}
