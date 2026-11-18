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
    model::execution::host::{conv::spatial::Spec, pooling::spatial as pool},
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
    bias: Value,
    function: &'static str,
) -> BuiltinResult<Value> {
    layer_object(
        K::Convolution2D.class(),
        "Convolution",
        vec![
            ("FilterSize", row(&spec.kernel, function)?),
            ("NumFilters", Value::Num(spec.filters as f64)),
            ("PaddingMode", character_row("manual")),
            ("PaddingSize", row(&spec.pad, function)?),
        ],
        BTreeMap::from([
            (O::Name, Value::string(name)),
            (O::NumChannels, Value::Num(channels as f64)),
            (O::Stride, row(&spec.stride, function)?),
            (O::DilationFactor, row(&spec.dilation, function)?),
            (O::PaddingValue, Value::Num(0.0)),
            (O::Weights, weights),
            (O::Bias, bias),
        ]),
        function,
    )
}

pub(in crate::builtins::deep_learning) fn pooling_2d(
    spec: pool::Spec,
    name: &str,
    function: &'static str,
) -> BuiltinResult<Value> {
    let mut properties = vec![
        ("PoolSize", row(&spec.kernel, function)?),
        ("PaddingMode", character_row("manual")),
        ("PaddingSize", row(&spec.pad, function)?),
    ];
    let mut options = BTreeMap::from([
        (O::Name, Value::string(name)),
        (O::Stride, row(&spec.stride, function)?),
    ]);
    if spec.policy == pool::WindowPolicy::CeilClipped {
        properties.push((
            P::WindowPolicy.canonical_name(),
            character_row(pool::CAFFE_WINDOW),
        ));
    }
    let (kind, label) = match spec.reduction {
        pool::Reduction::Maximum => {
            properties.push((P::HasUnpoolingOutputs.canonical_name(), Value::Bool(false)));
            (K::MaxPooling2D, "Max Pooling")
        }
        pool::Reduction::Average => {
            options.insert(O::PaddingValue, Value::Num(0.0));
            (K::AveragePooling2D, "Average Pooling")
        }
    };
    layer_object(kind.class(), label, properties, options, function)
}
