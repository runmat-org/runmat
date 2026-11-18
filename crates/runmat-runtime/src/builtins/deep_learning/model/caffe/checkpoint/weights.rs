//! Bind the selected deployment's learnables before allocating tensors.
use std::collections::{BTreeMap, BTreeSet};

use runmat_value::Tensor;

use crate::{builtins::deep_learning::deep_learning_error, BuiltinResult};

use super::super::layers::{Dense, Plan};
use super::{Checkpoint, Words};

pub(in crate::builtins::deep_learning::model::caffe) struct Bound<'a> {
    dense: BTreeMap<&'a str, DenseBinding<'a>>,
}

struct DenseBinding<'a> {
    spec: Dense,
    inputs: usize,
    weights: Words<'a>,
    bias: Words<'a>,
}

fn invalid(
    function: &'static str,
    name: &str,
    detail: impl std::fmt::Display,
) -> crate::RuntimeError {
    deep_learning_error(
        function,
        format!("{function}: checkpoint layer '{name}': {detail}"),
    )
}

/// The prototxt is the graph authority. Do not take topology or controls
/// from copies in the checkpoint, and never initialize a missing blob.
pub(in crate::builtins::deep_learning::model::caffe) fn bind<'a>(
    plan: &Plan<'_>,
    source: &Checkpoint<'a>,
    function: &'static str,
) -> BuiltinResult<Bound<'a>> {
    let mut dense = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for (name, kind, spec) in plan.sources() {
        let record = source.layers.get_key_value(name);
        let Some((&key, record)) = record else {
            if spec.is_some() {
                return Err(invalid(function, name, "missing trained parameters"));
            }
            continue; // Parameterless deployment nodes need no records.
        };
        seen.insert(key);
        if record.kind != kind {
            return Err(invalid(
                function,
                name,
                format!("expected type {kind}, got {}", record.kind),
            ));
        }
        let Some(spec) = spec else {
            if !record.blobs.is_empty() {
                return Err(invalid(function, name, "expected no parameter blobs"));
            }
            continue;
        };
        let inputs = spec
            .input
            .width()
            .ok_or_else(|| invalid(function, name, "input width overflows"))?;
        let [weights, bias] = record.blobs.as_slice() else {
            return Err(invalid(
                function,
                name,
                "expected exactly two blobs in Weights/Bias order",
            ));
        };
        if weights.shape != [spec.outputs, inputs] || bias.shape != [spec.outputs] {
            return Err(invalid(
                function,
                name,
                format!(
                    "expected Weights [{}, {}] and Bias [{}], got {:?} and {:?}",
                    spec.outputs, inputs, spec.outputs, weights.shape, bias.shape,
                ),
            ));
        }
        if weights.data.word_size() != bias.data.word_size() {
            return Err(invalid(
                function,
                name,
                "Weights and Bias must have the same precision",
            ));
        }
        dense.insert(
            key,
            DenseBinding {
                spec,
                inputs,
                weights: weights.data,
                bias: bias.data,
            },
        );
    }
    for (&name, record) in &source.layers {
        if !record.blobs.is_empty() && !seen.contains(name) {
            return Err(invalid(
                function,
                name,
                "trained parameters have no matching selected deployment layer",
            ));
        }
    }
    if dense.is_empty() {
        return Err(deep_learning_error(
            function,
            format!("{function}: deployment has no supported trained parameters"),
        ));
    }
    Ok(Bound { dense })
}

impl Bound<'_> {
    pub(in crate::builtins::deep_learning::model::caffe) fn dense(
        &self,
        name: &str,
        function: &'static str,
    ) -> BuiltinResult<(Tensor, Tensor)> {
        let binding = self
            .dense
            .get(name)
            .ok_or_else(|| invalid(function, name, "missing checked binding"))?;
        let outputs = binding.spec.outputs;
        let weight_shape = vec![outputs, binding.inputs];
        let bias_shape = vec![outputs, 1];
        let convert_error = |detail| invalid(function, name, detail);
        match (binding.weights, binding.bias) {
            (Words::Single(weights), Words::Single(bias)) => Ok((
                Tensor::from_f32(
                    binding.convert(weights, f32::from_le_bytes, false, name, function)?,
                    weight_shape,
                )
                .map_err(convert_error)?,
                Tensor::from_f32(
                    binding.convert(bias, f32::from_le_bytes, true, name, function)?,
                    bias_shape,
                )
                .map_err(convert_error)?,
            )),
            (Words::Double(weights), Words::Double(bias)) => Ok((
                Tensor::new(
                    binding.convert(weights, f64::from_le_bytes, false, name, function)?,
                    weight_shape,
                )
                .map_err(convert_error)?,
                Tensor::new(
                    binding.convert(bias, f64::from_le_bytes, true, name, function)?,
                    bias_shape,
                )
                .map_err(convert_error)?,
            )),
            _ => unreachable!("precision equality was checked before publication"),
        }
    }
}

impl DenseBinding<'_> {
    fn convert<T, const N: usize>(
        &self,
        data: &[u8],
        decode: impl Fn([u8; N]) -> T,
        bias: bool,
        name: &str,
        function: &'static str,
    ) -> BuiltinResult<Vec<T>> {
        let count = data.len() / N;
        let mut result = Vec::new();
        result.try_reserve_exact(count).map_err(|error| {
            invalid(
                function,
                name,
                format!("cannot allocate parameter storage: {error}"),
            )
        })?;
        if bias {
            result.extend(
                data.chunks_exact(N)
                    .map(|word| decode(word.try_into().expect("admitted word extent"))),
            );
        } else {
            // Destination row index is the output channel; each canonical
            // input feature is one column. Source rows are contiguous.
            for feature in 0..self.inputs {
                let input = self.spec.input.caffe_index(feature);
                for output in 0..self.spec.outputs {
                    let first = (output * self.inputs + input) * N;
                    result.push(decode(
                        data[first..first + N]
                            .try_into()
                            .expect("admitted word extent"),
                    ));
                }
            }
        }
        Ok(result)
    }
}
