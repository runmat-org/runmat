//! Canonical object construction shared by model importers.

use std::collections::BTreeMap;

use runmat_builtins::{DeepLearningLayerKind as K, DeepLearningLayerOption as O};
use runmat_value::Value;

use crate::BuiltinResult;

use super::super::{
    layer_helpers::character_row, layer_object, model::execution::host::conv::spatial::Spec,
    tensor_value,
};

pub(in crate::builtins::deep_learning) fn convolution_2d(
    spec: Spec,
    channels: usize,
    name: &str,
    weights: Value,
    bias: Value,
    function: &'static str,
) -> BuiltinResult<Value> {
    fn row(values: &[usize], function: &'static str) -> BuiltinResult<Value> {
        tensor_value(
            values.iter().map(|&n| n as f64).collect(),
            vec![1, values.len()],
            function,
        )
    }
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
