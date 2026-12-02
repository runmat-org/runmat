//! Canonical object construction shared by model importers.

use std::collections::BTreeMap;

use runmat_builtins::{
    DeepLearningLayerKind as K, DeepLearningLayerOption as O,
    DeepLearningLayerStructuralProperty as P,
};
use runmat_value::Value;

use crate::BuiltinResult;

use super::super::{
    layer_helpers::character_row,
    layer_object,
    model::execution::host::{
        conv::spatial::{InputChannelOrder, Spec},
        pooling::spatial as pool,
    },
    tensor_value,
};

fn row(values: &[usize], function: &'static str) -> BuiltinResult<Value> {
    tensor_value(
        values.iter().map(|&n| n as f64).collect(),
        vec![1, values.len()],
        function,
    )
}

pub(in crate::builtins::deep_learning) fn convolution_2d(
    spec: Spec,
    channels: usize,
    name: &str,
    weights: Value,
    bias: Option<Value>,
    function: &'static str,
) -> BuiltinResult<Value> {
    convolution_2d_with(
        spec,
        channels,
        name,
        weights,
        bias,
        BTreeMap::new(),
        function,
    )
}

/// `extra` adds construction options such as initializers for layers whose
/// weights are not yet bound.
pub(in crate::builtins::deep_learning) fn convolution_2d_with(
    spec: Spec,
    channels: usize,
    name: &str,
    weights: Value,
    bias: Option<Value>,
    extra: BTreeMap<O, Value>,
    function: &'static str,
) -> BuiltinResult<Value> {
    let mut properties = vec![
        ("FilterSize", row(&spec.kernel, function)?),
        (
            "PaddingMode",
            character_row(if spec.same { "same" } else { "manual" }),
        ),
        ("PaddingSize", row(&spec.pad, function)?),
    ];
    let (kind, label) = if let Some(groups) = spec.groups {
        spec.weight_shape(channels)
            .map_err(|error| super::super::deep_learning_error(function, error.to_string()))?;
        let count = groups.count.get();
        properties.extend([
            (P::NumGroups.canonical_name(), Value::Num(count as f64)),
            (
                P::NumChannelsPerGroup.canonical_name(),
                Value::Num(groups.channels_per_group.get() as f64),
            ),
            (
                P::NumFiltersPerGroup.canonical_name(),
                Value::Num((spec.filters / count) as f64),
            ),
        ]);
        if groups.input_order == InputChannelOrder::RgbToBgr {
            properties.push((
                P::GroupedConvolutionInputOrder.canonical_name(),
                character_row(InputChannelOrder::RGB_TO_BGR),
            ));
        }
        (K::GroupedConvolution2D, "2-D Grouped Convolution")
    } else {
        properties.push((
            P::NumFilters.canonical_name(),
            Value::Num(spec.filters as f64),
        ));
        (K::Convolution2D, "2-D Convolution")
    };
    if bias.is_some() != spec.has_bias {
        return Err(super::super::deep_learning_error(
            function,
            "2-D convolution Bias must agree with its declared parameter slots",
        ));
    }
    if !spec.has_bias {
        properties.push((P::HasBias.canonical_name(), Value::Bool(false)));
    }
    let bias = match bias {
        Some(bias) => bias,
        // Keep the public property available. This empty value is not a
        // learnable and never reaches the numerical plan.
        None => tensor_value(Vec::new(), vec![0, 0], function)?,
    };
    let mut options = BTreeMap::from([
        (O::Name, Value::string(name)),
        (O::Stride, row(&spec.stride, function)?),
        (O::DilationFactor, row(&spec.dilation, function)?),
        (O::PaddingValue, Value::Num(0.0)),
        (O::Weights, weights),
        (O::Bias, bias),
    ]);
    options.extend(extra);
    if spec.groups.is_none() {
        options.insert(O::NumChannels, Value::Num(channels as f64));
    }
    layer_object(kind.class(), label, properties, options, function)
}

pub(in crate::builtins::deep_learning) fn pooling_2d(
    spec: pool::Spec,
    name: &str,
    function: &'static str,
) -> BuiltinResult<Value> {
    if spec.reduction == pool::Reduction::Maximum
        && spec.policy == pool::WindowPolicy::FullExcludePadding
    {
        return Err(super::super::deep_learning_error(
            function,
            "exclude-padding requires average pooling",
        ));
    }
    let mut properties = vec![
        ("PoolSize", row(&spec.kernel, function)?),
        (
            "PaddingMode",
            character_row(if spec.same { "same" } else { "manual" }),
        ),
        ("PaddingSize", row(&spec.pad, function)?),
    ];
    let mut options = BTreeMap::from([
        (O::Name, Value::string(name)),
        (O::Stride, row(&spec.stride, function)?),
    ]);
    if let Some(name) = spec.policy.persisted_name() {
        properties.push((P::WindowPolicy.canonical_name(), character_row(name)));
    }
    let (kind, label) = match spec.reduction {
        pool::Reduction::Maximum => {
            properties.push((P::HasUnpoolingOutputs.canonical_name(), Value::Bool(false)));
            (K::MaxPooling2D, "2-D Max Pooling")
        }
        pool::Reduction::Average => {
            options.insert(
                O::PaddingValue,
                spec.policy.average_padding_value().into_value(),
            );
            (K::AveragePooling2D, "2-D Average Pooling")
        }
    };
    layer_object(kind.class(), label, properties, options, function)
}
