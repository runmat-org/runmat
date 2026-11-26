//! Public constructors for the 2-D image layers and the graph layers the
//! R2026a layer examples combine with them: `convolution2dLayer`,
//! `maxPooling2dLayer`, `batchNormalizationLayer`, `flattenLayer` and
//! `additionLayer`.
//!
//! References (R2026a):
//! https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/nnet.cnn.layer.convolution2dlayer.html,
//! .../nnet.cnn.layer.maxpooling2dlayer.html, .../nnet.cnn.layer.batchnormalizationlayer.html,
//! .../nnet.cnn.layer.flattenlayer.html, .../nnet.cnn.layer.additionlayer.html.

use std::collections::BTreeMap;

use runmat_builtins::{DeepLearningLayerKind as K, DeepLearningLayerOption as O};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::BuiltinResult;

use super::super::{
    deep_learning_error, layer_helpers::character_row, layer_object, numeric_values, scalar_text,
    tensor_value,
};
use super::{admitted_layer_options, metadata_size, metadata_sizes};

fn row(values: &[f64], function: &'static str) -> BuiltinResult<Value> {
    tensor_value(values.to_vec(), vec![1, values.len()], function)
}

fn empty(function: &'static str) -> BuiltinResult<Value> {
    tensor_value(Vec::new(), vec![0, 0], function)
}

/// A 2-D size argument: a positive integer scalar `n` means `[n n]`.
fn pair(value: &Value, function: &'static str, label: &str) -> BuiltinResult<[f64; 2]> {
    let sizes = metadata_sizes(value, function, label)?;
    match sizes.as_slice() {
        [n] => Ok([*n as f64; 2]),
        [h, w] => Ok([*h as f64, *w as f64]),
        _ => Err(deep_learning_error(
            function,
            format!("{function}: {label} must be a positive integer or a vector of two positive integers"),
        )),
    }
}

/// `Padding` name-value argument of the 2-D convolution and pooling layers:
/// `'same'`, a nonnegative integer `p` (`[p p p p]`), `[a b]` (`[a a b b]`)
/// or `[t b l r]`. Returns `PaddingMode` and `PaddingSize`.
fn padding(value: Option<Value>, function: &'static str) -> BuiltinResult<(Value, Value)> {
    let Some(value) = value else {
        return Ok((character_row("manual"), row(&[0.0; 4], function)?));
    };
    if let Ok(text) = scalar_text(&value, function) {
        if text.eq_ignore_ascii_case("same") {
            return Ok((character_row("same"), row(&[0.0; 4], function)?));
        }
        return Err(deep_learning_error(
            function,
            format!("{function}: Padding must be 'same' or nonnegative integers"),
        ));
    }
    let values = numeric_values(&value, function, "Padding")?;
    if values
        .iter()
        .any(|v| !v.is_finite() || *v < 0.0 || v.fract() != 0.0)
    {
        return Err(deep_learning_error(
            function,
            format!("{function}: Padding must contain nonnegative integers"),
        ));
    }
    let size = match values.as_slice() {
        [p] => [*p; 4],
        [a, b] => [*a, *a, *b, *b],
        [t, b, l, r] => [*t, *b, *l, *r],
        _ => {
            return Err(deep_learning_error(
                function,
                format!("{function}: Padding must have 1, 2 or 4 elements"),
            ))
        }
    };
    Ok((character_row("manual"), row(&size, function)?))
}

fn stride_like(
    options: &mut BTreeMap<O, Value>,
    option: O,
    function: &'static str,
) -> BuiltinResult<Value> {
    match options.remove(&option) {
        None => row(&[1.0, 1.0], function),
        Some(value) => row(&pair(&value, function, option.canonical_name())?, function),
    }
}

/// Fill the `Description` property with the generated R2026a text when the
/// caller gave none (for example `'50% dropout'`).
pub(in crate::builtins::deep_learning) fn with_generated_description(
    value: Value,
) -> BuiltinResult<Value> {
    let Value::Object(mut object) = value else {
        return Ok(value);
    };
    let empty = object
        .property("Description")
        .is_none_or(|value| scalar_text(value, "layer").is_ok_and(|text| text.is_empty()));
    if empty {
        if let Some(text) = super::super::display::default_description(&object) {
            super::super::arguments::replace_property(
                &mut object,
                "Description",
                character_row(&text),
            )?;
        }
    }
    Ok(Value::Object(object))
}

#[runtime_builtin(
    name = "convolution2dLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers::image"
)]
pub(in crate::builtins::deep_learning) async fn convolution_2d_layer_builtin(
    filter_size: Value,
    num_filters: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const FUNCTION: &str = "convolution2dLayer";
    super::super::errors::admit_single_output(FUNCTION, &runmat_builtins::LAYER_INVALID_INPUT)?;
    let filter_size = pair(&filter_size, FUNCTION, "filterSize")?;
    let num_filters = metadata_size(&num_filters, FUNCTION, "numFilters")?;
    let mut options = admitted_layer_options(rest, FUNCTION).await?;
    let stride = stride_like(&mut options, O::Stride, FUNCTION)?;
    let dilation = stride_like(&mut options, O::DilationFactor, FUNCTION)?;
    let (mode, size) = padding(options.remove(&O::Padding), FUNCTION)?;
    options.entry(O::PaddingValue).or_insert(Value::Num(0.0));
    options
        .entry(O::NumChannels)
        .or_insert_with(|| character_row("auto"));
    options
        .entry(O::WeightsInitializer)
        .or_insert_with(|| character_row("glorot"));
    options
        .entry(O::BiasInitializer)
        .or_insert_with(|| character_row("zeros"));
    for option in [O::Weights, O::Bias] {
        if let std::collections::btree_map::Entry::Vacant(slot) = options.entry(option) {
            slot.insert(empty(FUNCTION)?);
        }
    }
    for (option, default) in [
        (O::WeightLearnRateFactor, 1.0),
        (O::WeightL2Factor, 1.0),
        (O::BiasLearnRateFactor, 1.0),
        (O::BiasL2Factor, 0.0),
    ] {
        options.entry(option).or_insert(Value::Num(default));
    }
    let layer = layer_object(
        K::Convolution2D.class(),
        "2-D Convolution",
        vec![
            ("FilterSize", row(&filter_size, FUNCTION)?),
            ("NumFilters", Value::Num(num_filters as f64)),
            ("Stride", stride),
            ("DilationFactor", dilation),
            ("PaddingMode", mode),
            ("PaddingSize", size),
        ],
        options,
        FUNCTION,
    )?;
    with_generated_description(layer)
}

#[runtime_builtin(
    name = "maxPooling2dLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers::image"
)]
pub(in crate::builtins::deep_learning) async fn max_pooling_2d_layer_builtin(
    pool_size: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const FUNCTION: &str = "maxPooling2dLayer";
    super::super::errors::admit_single_output(FUNCTION, &runmat_builtins::LAYER_INVALID_INPUT)?;
    let pool_size = pair(&pool_size, FUNCTION, "poolSize")?;
    let mut options = admitted_layer_options(rest, FUNCTION).await?;
    let stride = stride_like(&mut options, O::Stride, FUNCTION)?;
    let (mode, size) = padding(options.remove(&O::Padding), FUNCTION)?;
    options.insert(O::Stride, stride);
    let layer = layer_object(
        K::MaxPooling2D.class(),
        "2-D Max Pooling",
        vec![
            ("PoolSize", row(&pool_size, FUNCTION)?),
            ("PaddingMode", mode),
            ("PaddingSize", size),
            ("HasUnpoolingOutputs", Value::Bool(false)),
        ],
        options,
        FUNCTION,
    )?;
    with_generated_description(layer)
}

#[runtime_builtin(
    name = "batchNormalizationLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers::image"
)]
pub(in crate::builtins::deep_learning) async fn batch_normalization_layer_builtin(
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const FUNCTION: &str = "batchNormalizationLayer";
    super::super::errors::admit_single_output(FUNCTION, &runmat_builtins::LAYER_INVALID_INPUT)?;
    let mut options = admitted_layer_options(rest, FUNCTION).await?;
    if let Some(epsilon) = options.get(&O::Epsilon) {
        if !matches!(epsilon, Value::GpuTensor(_))
            && super::super::numeric_scalar(epsilon, FUNCTION, "Epsilon")? < 1.0e-5
        {
            return Err(deep_learning_error(
                FUNCTION,
                format!("{FUNCTION}: Epsilon must be greater than or equal to 1e-05"),
            ));
        }
    }
    options
        .entry(O::NumChannels)
        .or_insert_with(|| character_row("auto"));
    for option in [O::TrainedMean, O::TrainedVariance, O::Offset, O::Scale] {
        if let std::collections::btree_map::Entry::Vacant(slot) = options.entry(option) {
            slot.insert(empty(FUNCTION)?);
        }
    }
    for (option, default) in [
        (O::MeanDecay, 0.1),
        (O::VarianceDecay, 0.1),
        (O::Epsilon, 1.0e-5),
        (O::ScaleLearnRateFactor, 1.0),
        (O::OffsetLearnRateFactor, 1.0),
        (O::ScaleL2Factor, 1.0),
        (O::OffsetL2Factor, 1.0),
    ] {
        options.entry(option).or_insert(Value::Num(default));
    }
    options
        .entry(O::ScaleInitializer)
        .or_insert_with(|| character_row("ones"));
    options
        .entry(O::OffsetInitializer)
        .or_insert_with(|| character_row("zeros"));
    let layer = layer_object(
        K::BatchNormalization.class(),
        "Batch Normalization",
        vec![],
        options,
        FUNCTION,
    )?;
    with_generated_description(layer)
}

#[runtime_builtin(
    name = "flattenLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers::image"
)]
pub(in crate::builtins::deep_learning) async fn flatten_layer_builtin(
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const FUNCTION: &str = "flattenLayer";
    super::super::errors::admit_single_output(FUNCTION, &runmat_builtins::LAYER_INVALID_INPUT)?;
    let layer = layer_object(
        K::Flatten.class(),
        "Flatten",
        vec![],
        admitted_layer_options(rest, FUNCTION).await?,
        FUNCTION,
    )?;
    with_generated_description(layer)
}

#[runtime_builtin(
    name = "additionLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers::image"
)]
pub(in crate::builtins::deep_learning) async fn addition_layer_builtin(
    num_inputs: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const FUNCTION: &str = "additionLayer";
    super::super::errors::admit_single_output(FUNCTION, &runmat_builtins::LAYER_INVALID_INPUT)?;
    let count = metadata_size(&num_inputs, FUNCTION, "numInputs")?;
    if count < 2 {
        return Err(deep_learning_error(
            FUNCTION,
            format!("{FUNCTION}: numInputs must be an integer greater than or equal to 2"),
        ));
    }
    let mut options = admitted_layer_options(rest, FUNCTION).await?;
    let name = match options.remove(&O::Name) {
        Some(value) => scalar_text(&value, FUNCTION)?,
        None => String::new(),
    };
    let layer = super::super::graph::addition_layer(
        count,
        &name,
        super::super::model::execution::host::network::AdditionAccumulator::FirstInput,
        FUNCTION,
    )?;
    let layer = match (layer, options.remove(&O::Description)) {
        (Value::Object(mut object), Some(description)) => {
            let text = scalar_text(&description, FUNCTION)?;
            super::super::arguments::replace_property(
                &mut object,
                "Description",
                character_row(&text),
            )?;
            Value::Object(object)
        }
        (layer, _) => layer,
    };
    with_generated_description(layer)
}
