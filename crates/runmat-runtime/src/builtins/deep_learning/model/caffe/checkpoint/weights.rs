//! Bind the selected deployment's learnables before allocating tensors.
use std::collections::{BTreeMap, BTreeSet};

use runmat_value::Tensor;

use crate::builtins::deep_learning::model::execution::host::conv::ConvError;
use crate::{builtins::deep_learning::deep_learning_error, BuiltinResult};

use super::super::layers::{Conv, Dense, Learnables, Plan};
use super::{Checkpoint, Words};

pub(in crate::builtins::deep_learning::model::caffe) struct Bound<'a> {
    parameters: BTreeMap<&'a str, Binding<'a>>,
}

#[derive(Clone, Copy)]
enum Layout {
    Dense { spec: Dense, inputs: usize },
    Convolution(Conv),
}

impl Layout {
    fn has_bias(self) -> bool {
        match self {
            Self::Dense { .. } => true,
            Self::Convolution(conv) => conv.spec.has_bias,
        }
    }

    fn source_shapes(self) -> (Vec<usize>, [usize; 1]) {
        match self {
            Self::Dense { spec, inputs } => (vec![spec.outputs, inputs], [spec.outputs]),
            Self::Convolution(conv) => {
                let [height, width] = conv.spec.kernel;
                (
                    vec![
                        conv.spec.filters,
                        conv.spec.channels_per_group(conv.channels),
                        height,
                        width,
                    ],
                    [conv.spec.filters],
                )
            }
        }
    }

    fn target_shapes(self) -> Result<(Vec<usize>, Vec<usize>), ConvError> {
        Ok(match self {
            Self::Dense { spec, inputs } => (vec![spec.outputs, inputs], vec![spec.outputs, 1]),
            Self::Convolution(conv) => (
                conv.spec.weight_shape(conv.channels)?,
                conv.spec.bias_shape(),
            ),
        })
    }

    fn weight_source_index(self, destination: usize) -> usize {
        match self {
            Self::Dense { spec, inputs } => {
                let output = destination % spec.outputs;
                let feature = destination / spec.outputs;
                output * inputs + spec.caffe_index(feature)
            }
            Self::Convolution(conv) => conv.caffe_index(destination),
        }
    }
}

struct Binding<'a> {
    layout: Layout,
    weights: Words<'a>,
    bias: Option<Words<'a>>,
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
    let mut parameters = BTreeMap::new();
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
        // A trained checkpoint keeps its training-time records for
        // parameterless layers (a Data source where the deployment has
        // Input); with no blobs they carry nothing to check against.
        if spec.is_none() && record.blobs.is_empty() {
            continue;
        }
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
        let layout = match spec {
            Learnables::Dense(spec) => Layout::Dense {
                spec,
                inputs: spec
                    .input
                    .width()
                    .ok_or_else(|| invalid(function, name, "input width overflows"))?,
            },
            Learnables::Conv(spec) => Layout::Convolution(spec),
        };
        let (weights, bias) = match (layout.has_bias(), record.blobs.as_slice()) {
            (true, [weights, bias]) => (weights, Some(bias)),
            (false, [weights]) => (weights, None),
            (true, _) => {
                return Err(invalid(
                    function,
                    name,
                    "expected exactly two blobs in Weights/Bias order",
                ))
            }
            (false, _) => {
                return Err(invalid(
                    function,
                    name,
                    "bias_term:false requires exactly one Weights blob",
                ))
            }
        };
        let (w, b) = layout.source_shapes();
        if weights.shape != w || bias.is_some_and(|blob| blob.shape != b) {
            let detail = match bias {
                Some(bias) => format!(
                    "expected Weights {w:?} and Bias {__vt_b}, got {:?} and {:?}",
                    weights.shape,
                    bias.shape,
                    __vt_b = crate::value_text!(b)
                ),
                None => format!("expected Weights {w:?}, got {:?}", weights.shape),
            };
            return Err(invalid(function, name, detail));
        }
        if bias.is_some_and(|bias| weights.data.word_size() != bias.data.word_size()) {
            return Err(invalid(
                function,
                name,
                "Weights and Bias must have the same precision",
            ));
        }
        parameters.insert(
            key,
            Binding {
                layout,
                weights: weights.data,
                bias: bias.map(|blob| blob.data),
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
    if parameters.is_empty() {
        return Err(deep_learning_error(
            function,
            format!("{function}: deployment has no supported trained parameters"),
        ));
    }
    Ok(Bound { parameters })
}

impl Bound<'_> {
    pub(in crate::builtins::deep_learning::model::caffe) fn parameters(
        &self,
        name: &str,
        function: &'static str,
    ) -> BuiltinResult<(Tensor, Option<Tensor>)> {
        let binding = self
            .parameters
            .get(name)
            .ok_or_else(|| invalid(function, name, "missing checked binding"))?;
        let (weight_shape, bias_shape) = binding
            .layout
            .target_shapes()
            .map_err(|error| invalid(function, name, error))?;
        let convert_error = |detail| invalid(function, name, detail);
        match (binding.weights, binding.bias) {
            (Words::Single(weights), bias) => {
                let weights = Tensor::from_f32(
                    binding.convert(weights, f32::from_le_bytes, false, name, function)?,
                    weight_shape,
                )
                .map_err(convert_error)?;
                let bias = bias
                    .map(|bias| {
                        let Words::Single(bias) = bias else {
                            unreachable!("precision equality was checked before publication");
                        };
                        Tensor::from_f32(
                            binding.convert(bias, f32::from_le_bytes, true, name, function)?,
                            bias_shape,
                        )
                        .map_err(convert_error)
                    })
                    .transpose()?;
                Ok((weights, bias))
            }
            (Words::Double(weights), bias) => {
                let weights = Tensor::new(
                    binding.convert(weights, f64::from_le_bytes, false, name, function)?,
                    weight_shape,
                )
                .map_err(convert_error)?;
                let bias = bias
                    .map(|bias| {
                        let Words::Double(bias) = bias else {
                            unreachable!("precision equality was checked before publication");
                        };
                        Tensor::new(
                            binding.convert(bias, f64::from_le_bytes, true, name, function)?,
                            bias_shape,
                        )
                        .map_err(convert_error)
                    })
                    .transpose()?;
                Ok((weights, bias))
            }
        }
    }
}

impl Binding<'_> {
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
            for destination in 0..count {
                let first = self.layout.weight_source_index(destination) * N;
                result.push(decode(
                    data[first..first + N]
                        .try_into()
                        .expect("admitted word extent"),
                ));
            }
        }
        Ok(result)
    }
}
