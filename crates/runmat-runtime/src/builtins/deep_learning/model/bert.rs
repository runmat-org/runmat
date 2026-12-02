//! BERT encoder networks: the documented dlnetwork layer graph built from
//! installed weights, and inference over its three sequence inputs.
//!
//! The graph has three sequence inputs (`input_ids`, `attention_mask`,
//! `seg_ids`), an embedding block (word, position and segment embeddings,
//! their sum, layer normalization and dropout) and one block per encoder
//! layer: masked multi-head self-attention, dropout, residual addition,
//! layer normalization, a GELU feed-forward pair of fully connected layers,
//! dropout, residual addition and layer normalization. The output is the
//! last encoder block's second layer normalization. With the
//! document-classifier head, the encoder output feeds `cls_index` (the first
//! time step, the [CLS] token), a fully connected layer with `NumClasses`
//! outputs (`cls_fc`) and a softmax layer (`cls_softmax`).
//!
//! The learnables live in the layer objects, so `Layers` is the one source of
//! the weights: `predict` reads them from the network it is given.
//!
//! Reference (R2026b): bert, dlnetwork, selfAttentionLayer,
//! wordEmbeddingLayer, positionEmbeddingLayer.

use std::collections::{BTreeMap, HashMap};

use runmat_builtins::{DeepLearningLayerKind as K, DeepLearningLayerOption};
use runmat_value::{CellArray, ObjectInstance, Value};

use super::parameters::{
    AttentionParameter, ParameterKey, ParameterRole, ParameterShape, ParameterView,
};
use super::{deep_learning_error, object_with_identity, string_array, BuiltinResult};
use crate::builtins::deep_learning::layer_helpers::{character_row, layer_object};

/// `SupportedExecution` of a BERT network; `predict` routes on it.
pub(in crate::builtins) const BERT_EXECUTION: &str = "bert-encoder";
const FUNCTION: &str = "bert";
const LAYER_NORM_EPSILON: f64 = 1.0e-12;
/// R2026a `DropoutProbability` and `AttentionDropoutProbability` default.
pub(in crate::builtins) const DEFAULT_DROPOUT: f64 = 0.1;
pub(in crate::builtins) const INPUT_NAMES: [&str; 3] = ["input_ids", "attention_mask", "seg_ids"];

/// Construction options of `bert`.
#[derive(Clone, Debug)]
pub(in crate::builtins) struct BertOptions {
    /// Probability of the dropout layers.
    pub dropout: f64,
    /// Dropout probability of the self-attention layers.
    pub attention_dropout: f64,
    /// The document-classifier head: its `NumClasses`-by-hidden initial
    /// weights (column-major). `None` returns the headless encoder.
    pub classifier: Option<ClassifierHead>,
}

#[derive(Clone, Debug)]
pub(in crate::builtins) struct ClassifierHead {
    pub classes: usize,
    pub weights: Vec<f64>,
}

impl Default for BertOptions {
    fn default() -> Self {
        Self {
            dropout: DEFAULT_DROPOUT,
            attention_dropout: DEFAULT_DROPOUT,
            classifier: None,
        }
    }
}

/// Sizes of a BERT encoder.
#[derive(Clone, Copy, Debug)]
pub(in crate::builtins) struct BertShape {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub vocabulary: usize,
    pub max_positions: usize,
    pub segment_types: usize,
}

fn tensor(values: Vec<f32>, shape: Vec<usize>) -> BuiltinResult<Value> {
    super::tensor_value(values.into_iter().map(f64::from).collect(), shape, FUNCTION)
}

fn layer(
    kind: K,
    type_name: &str,
    name: &str,
    properties: Vec<(&str, Value)>,
) -> BuiltinResult<Value> {
    layer_object(
        kind.class(),
        type_name,
        properties,
        BTreeMap::from([(
            DeepLearningLayerOption::Name,
            Value::string(name.to_string()),
        )]),
        FUNCTION,
    )
}

fn port_names(names: &[&str]) -> BuiltinResult<Value> {
    let cells = names.iter().map(|name| character_row(name)).collect();
    CellArray::new(cells, 1, names.len())
        .map(Value::Cell)
        .map_err(|error| deep_learning_error(FUNCTION, error))
}

fn addition(name: &str, inputs: usize) -> BuiltinResult<Value> {
    let names: Vec<String> = (1..=inputs).map(|index| format!("in{index}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    layer(
        K::Addition,
        "Addition",
        name,
        vec![
            ("NumInputs", Value::Num(inputs as f64)),
            ("InputNames", port_names(&names)?),
        ],
    )
}

fn layer_norm(name: &str, scale: Vec<f32>, offset: Vec<f32>) -> BuiltinResult<Value> {
    let width = scale.len();
    layer(
        K::LayerNormalization,
        "Layer Normalization",
        name,
        vec![
            ("Epsilon", Value::Num(LAYER_NORM_EPSILON)),
            (
                "OperationDimension",
                Value::string("channel-only".to_string()),
            ),
            ("Scale", tensor(scale, vec![width, 1])?),
            ("Offset", tensor(offset, vec![width, 1])?),
        ],
    )
}

fn dropout(name: &str, probability: f64) -> BuiltinResult<Value> {
    layer(
        K::Dropout,
        "Dropout",
        name,
        vec![("Probability", Value::Num(probability))],
    )
}

fn fully_connected(
    name: &str,
    inputs: usize,
    outputs: usize,
    weights: Vec<f32>,
    bias: Vec<f32>,
) -> BuiltinResult<Value> {
    // The stored kernel is [inputs outputs] row-major, which is the
    // column-major layout of the outputs-by-inputs Weights matrix.
    layer(
        K::FullyConnected,
        "Fully Connected",
        name,
        vec![
            ("InputSize", Value::Num(inputs as f64)),
            ("OutputSize", Value::Num(outputs as f64)),
            ("Weights", tensor(weights, vec![outputs, inputs])?),
            ("Bias", tensor(bias, vec![outputs, 1])?),
        ],
    )
}

/// Build the BERT dlnetwork. `parameter` returns a stored array by its key
/// in the published parameter file (see `expected_parameters`).
pub(in crate::builtins) fn network(
    shape: &BertShape,
    options: &BertOptions,
    parameter: &mut dyn FnMut(&str) -> Vec<f32>,
) -> BuiltinResult<Value> {
    let h = shape.hidden;
    let mut layers = Vec::new();
    let mut edges: Vec<(String, String)> = Vec::new();
    let mut edge = |from: &str, to: &str| edges.push((from.to_string(), to.to_string()));
    for name in INPUT_NAMES {
        layers.push(layer(
            K::SequenceInput,
            "Sequence Input",
            name,
            vec![("InputSize", Value::Num(1.0))],
        )?);
    }
    let word = |name: &str, words: usize, weights: Vec<f32>| {
        layer(
            K::WordEmbedding,
            "Word Embedding Layer",
            name,
            vec![
                ("Dimension", Value::Num(h as f64)),
                ("NumWords", Value::Num(words as f64)),
                ("OOVMode", Value::string("error".to_string())),
                ("Weights", tensor(weights, vec![h, words])?),
            ],
        )
    };
    layers.push(word(
        "word_emb",
        shape.vocabulary,
        parameter("embeddings/word_embeddings/embedding"),
    )?);
    layers.push(layer(
        K::PositionEmbedding,
        "Position Embedding",
        "pos_emb",
        vec![
            ("OutputSize", Value::Num(h as f64)),
            ("MaxPosition", Value::Num(shape.max_positions as f64)),
            ("PositionDimension", Value::string("temporal".to_string())),
            (
                "Weights",
                tensor(
                    parameter("embeddings/position_embeddings/embedding"),
                    vec![h, shape.max_positions],
                )?,
            ),
        ],
    )?);
    layers.push(word(
        "seg_emb",
        shape.segment_types,
        parameter("embeddings/token_type_embeddings/embedding"),
    )?);
    layers.push(addition("emb_add", 3)?);
    layers.push(layer_norm(
        "emb_layernorm",
        parameter("embeddings/LayerNorm/scale"),
        parameter("embeddings/LayerNorm/bias"),
    )?);
    layers.push(dropout("emb_dropout", options.dropout)?);
    edge("input_ids", "word_emb");
    edge("word_emb", "pos_emb");
    edge("word_emb", "emb_add/in1");
    edge("pos_emb", "emb_add/in2");
    edge("seg_ids", "seg_emb");
    edge("seg_emb", "emb_add/in3");
    edge("emb_add", "emb_layernorm");
    edge("emb_layernorm", "emb_dropout");
    let mut previous = "emb_dropout".to_string();
    for index in 0..shape.layers {
        let p = format!("encoder/layer/{index}");
        let mut get = |name: &str| parameter(&format!("{p}/{name}"));
        let e = format!("enc{}", index + 1);
        let n = |suffix: &str| format!("{e}_{suffix}");
        let square = |values: Vec<f32>| tensor(values, vec![h, h]);
        let column = |values: Vec<f32>| tensor(values, vec![h, 1]);
        layers.push(layer(
            K::SelfAttention,
            "Self-Attention",
            &n("attention"),
            vec![
                ("NumHeads", Value::Num(shape.heads as f64)),
                ("NumKeyChannels", Value::Num(h as f64)),
                ("NumValueChannels", Value::Num(h as f64)),
                ("InputSize", Value::Num(h as f64)),
                ("OutputSize", Value::Num(h as f64)),
                ("HasPaddingMaskInput", Value::Bool(true)),
                ("HasScoresOutput", Value::Bool(false)),
                ("AttentionMask", Value::string("none".to_string())),
                ("DropoutProbability", Value::Num(options.attention_dropout)),
                ("InputNames", port_names(&["in", "mask"])?),
                ("QueryWeights", square(get("attention/self/query/kernel"))?),
                ("KeyWeights", square(get("attention/self/key/kernel"))?),
                ("ValueWeights", square(get("attention/self/value/kernel"))?),
                (
                    "OutputWeights",
                    square(get("attention/output/dense/kernel"))?,
                ),
                ("QueryBias", column(get("attention/self/query/bias"))?),
                ("KeyBias", column(get("attention/self/key/bias"))?),
                ("ValueBias", column(get("attention/self/value/bias"))?),
                ("OutputBias", column(get("attention/output/dense/bias"))?),
            ],
        )?);
        layers.push(dropout(&n("dropout1"), options.dropout)?);
        layers.push(addition(&n("add1"), 2)?);
        layers.push(layer_norm(
            &n("layernorm1"),
            get("attention/output/LayerNorm/scale"),
            get("attention/output/LayerNorm/bias"),
        )?);
        layers.push(fully_connected(
            &n("fc1"),
            h,
            shape.intermediate,
            get("intermediate/dense/kernel"),
            get("intermediate/dense/bias"),
        )?);
        layers.push(layer(
            K::Gelu,
            "GELU",
            &n("gelu"),
            vec![("Approximation", Value::string("none".to_string()))],
        )?);
        layers.push(fully_connected(
            &n("fc2"),
            shape.intermediate,
            h,
            get("output/dense/kernel"),
            get("output/dense/bias"),
        )?);
        layers.push(dropout(&n("dropout2"), options.dropout)?);
        layers.push(addition(&n("add2"), 2)?);
        layers.push(layer_norm(
            &n("layernorm2"),
            get("output/LayerNorm/scale"),
            get("output/LayerNorm/bias"),
        )?);
        edge(&previous, &format!("{}/in", n("attention")));
        edge("attention_mask", &format!("{}/mask", n("attention")));
        edge(&n("attention"), &n("dropout1"));
        edge(&n("dropout1"), &format!("{}/in1", n("add1")));
        edge(&previous, &format!("{}/in2", n("add1")));
        edge(&n("add1"), &n("layernorm1"));
        edge(&n("layernorm1"), &n("fc1"));
        edge(&n("fc1"), &n("gelu"));
        edge(&n("gelu"), &n("fc2"));
        edge(&n("fc2"), &n("dropout2"));
        edge(&n("dropout2"), &format!("{}/in1", n("add2")));
        edge(&n("layernorm1"), &format!("{}/in2", n("add2")));
        edge(&n("add2"), &n("layernorm2"));
        previous = n("layernorm2");
    }
    if let Some(head) = &options.classifier {
        layers.push(layer(
            K::Indexing1D,
            "Indexing 1-D",
            "cls_index",
            vec![
                ("Index", Value::string("first".to_string())),
                ("HasPaddingMaskInput", Value::Bool(false)),
            ],
        )?);
        layers.push(layer(
            K::FullyConnected,
            "Fully Connected",
            "cls_fc",
            vec![
                ("InputSize", Value::Num(h as f64)),
                ("OutputSize", Value::Num(head.classes as f64)),
                (
                    "Weights",
                    super::tensor_value(head.weights.clone(), vec![head.classes, h], FUNCTION)?,
                ),
                (
                    "Bias",
                    super::tensor_value(vec![0.0; head.classes], vec![head.classes, 1], FUNCTION)?,
                ),
            ],
        )?);
        layers.push(layer(K::Softmax, "Softmax", "cls_softmax", vec![])?);
        edge(&previous, "cls_index");
        edge("cls_index", "cls_fc");
        edge("cls_fc", "cls_softmax");
        previous = "cls_softmax".to_string();
    }
    let names = super::layer_names(&layers, FUNCTION)?;
    let count = layers.len();
    let (sources, destinations) = edges.into_iter().unzip();
    let connections = super::topology::connection_rows(sources, destinations, FUNCTION)?;
    let context = crate::context::legacy::active();
    let state = super::state::initial_with_defaults(&layers, true, FUNCTION)?;
    let (layers_value, _roots) =
        super::layer_collection::layer_vector(context.as_ref(), &layers, FUNCTION)?
            .into_value_and_lease();
    super::super::class_registration::ensure_network_class_registered(super::DLNETWORK_CLASS);
    object_with_identity(
        super::DLNETWORK_CLASS,
        vec![
            ("Layers".to_string(), layers_value),
            (
                "LayerNames".to_string(),
                string_array(names, vec![count, 1], FUNCTION)?,
            ),
            ("InputNames".to_string(), port_names(&INPUT_NAMES)?),
            ("OutputNames".to_string(), port_names(&[previous.as_str()])?),
            ("Connections".to_string(), connections),
            (super::state::STORAGE_PROPERTY.to_string(), state),
            ("Initialized".to_string(), Value::Bool(true)),
            (
                "SupportedExecution".to_string(),
                Value::string(BERT_EXECUTION.to_string()),
            ),
        ],
    )
}

pub(in crate::builtins) fn is_bert_network(network: &ObjectInstance) -> bool {
    matches!(network.property("SupportedExecution"), Some(Value::String(profile))
        if profile.as_str() == Some(BERT_EXECUTION))
}

/// The learnables of a BERT network in layer order, for `Learnables`.
pub(in crate::builtins::deep_learning) fn parameter_views<'a>(
    network: &'a ObjectInstance,
    function: &'static str,
) -> BuiltinResult<Vec<ParameterView<'a>>> {
    let layers = super::layer_collection::stored_layers(network, function)?;
    let names = super::layer_names(layers, function)?;
    let mut out = Vec::new();
    for (index, value) in layers.iter().enumerate() {
        let Value::Object(layer) = value else {
            continue;
        };
        let roles: Vec<ParameterRole> = match K::from_identity(layer.class_name()) {
            Some(K::WordEmbedding | K::PositionEmbedding) => vec![ParameterRole::Weights],
            Some(K::LayerNormalization) => vec![ParameterRole::Offset, ParameterRole::Scale],
            Some(K::FullyConnected) => vec![ParameterRole::Weights, ParameterRole::Bias],
            Some(K::SelfAttention) => AttentionParameter::ALL
                .into_iter()
                .map(ParameterRole::Attention)
                .collect(),
            _ => Vec::new(),
        };
        for role in roles {
            let value = layer.properties().get(role.name());
            let expected_shape = match value {
                Some(Value::Tensor(tensor)) => {
                    ParameterShape::Dimensions(tensor.shape().iter().map(|&n| Some(n)).collect())
                }
                _ => ParameterShape::Dimensions(Vec::new()),
            };
            out.push(ParameterView {
                key: ParameterKey {
                    layer_index: index,
                    layer_name: names[index].clone(),
                    role,
                },
                value,
                expected_shape,
            });
        }
    }
    Ok(out)
}

/// One property of the named layer, for tests.
#[cfg(test)]
pub(in crate::builtins) fn layer_property(
    network: &ObjectInstance,
    layer: &str,
    property: &str,
) -> Option<Value> {
    let layers = super::layer_collection::stored_layers(network, "test").ok()?;
    let names = super::layer_names(layers, "test").ok()?;
    let index = names.iter().position(|name| name == layer)?;
    match &layers[index] {
        Value::Object(object) => object.property(property).cloned(),
        _ => None,
    }
}

/// Number of rows of `Learnables`.
#[cfg(test)]
pub(in crate::builtins) fn learnable_count(network: &ObjectInstance) -> BuiltinResult<usize> {
    parameter_views(network, "test").map(|views| views.len())
}

// ------------------------------------------------------------- inference

struct Layers<'a> {
    by_name: HashMap<String, &'a ObjectInstance>,
}

impl<'a> Layers<'a> {
    fn get(&self, name: &str) -> BuiltinResult<&'a ObjectInstance> {
        self.by_name
            .get(name)
            .copied()
            .ok_or_else(|| invalid(format!("the network has no layer {name}")))
    }

    fn matrix(&self, layer: &str, property: &str) -> BuiltinResult<(Vec<f64>, Vec<usize>)> {
        match self.get(layer)?.property(property) {
            Some(Value::Tensor(tensor)) => Ok((
                crate::builtins::common::tensor::tensor_values_f64(tensor),
                tensor.shape().to_vec(),
            )),
            _ => Err(invalid(format!("layer {layer} has no numeric {property}"))),
        }
    }

    /// Weights as rows-by-columns, checked against the expected sizes.
    fn sized(
        &self,
        layer: &str,
        property: &str,
        rows: usize,
        columns: usize,
    ) -> BuiltinResult<Vec<f64>> {
        let (values, shape) = self.matrix(layer, property)?;
        let found_columns: usize = shape.iter().skip(1).product();
        if shape.first().copied().unwrap_or(0) != rows || found_columns != columns {
            return Err(invalid(format!(
                "layer {layer} {property} has size {shape:?}; expected [{rows} {columns}]"
            )));
        }
        Ok(values)
    }

    fn number(&self, layer: &str, property: &str) -> BuiltinResult<usize> {
        match self.get(layer)?.property(property) {
            Some(Value::Num(value)) if *value >= 1.0 && value.fract() == 0.0 => Ok(*value as usize),
            _ => Err(invalid(format!(
                "layer {layer} has no positive integer {property}"
            ))),
        }
    }
}

fn invalid(detail: impl std::fmt::Display) -> crate::RuntimeError {
    deep_learning_error("predict", format!("predict: {detail}"))
}

/// One sequence input: its values indexed by (batch, time), and whether it
/// was a formatted dlarray.
struct Sequence {
    values: Vec<f64>,
    batch: usize,
    time: usize,
    formatted: bool,
    dlarray: bool,
}

fn sequence(value: &Value, label: &str) -> BuiltinResult<Sequence> {
    let (data, format, dlarray) = match value {
        Value::Object(object) if object.class_name().is(super::DLARRAY_CLASS) => {
            let data = object
                .properties()
                .get("Data")
                .cloned()
                .ok_or_else(|| invalid("dlarray is missing Data"))?;
            let format = object
                .properties()
                .get("Format")
                .and_then(|format| match format {
                    Value::String(text) => text.as_str().map(str::to_string),
                    _ => None,
                })
                .unwrap_or_default();
            (data, format, true)
        }
        other => (other.clone(), String::new(), false),
    };
    let tensor = crate::builtins::common::tensor::value_to_tensor(&data)
        .map_err(|error| invalid(format!("{label}: {error}")))?;
    let values = crate::builtins::common::tensor::tensor_values_f64(&tensor);
    let shape = tensor.shape().to_vec();
    let dim = |index: usize| shape.get(index).copied().unwrap_or(1);
    let formatted = !format.is_empty();
    // Storage order: formatted data is stored channel, batch, time ("CBT");
    // unformatted data is read as channel-by-time-by-batch.
    let (channels, batch, time, batch_stride, time_stride) = if formatted {
        let letters: Vec<char> = format.chars().collect();
        let axis = |letter: char| letters.iter().position(|&c| c == letter);
        if letters.iter().any(|c| !matches!(c, 'C' | 'B' | 'T')) || axis('T').is_none() {
            return Err(invalid(format!(
                "{label} must have format \"CTB\" or \"CT\"; found \"{format}\""
            )));
        }
        let stride = |index: usize| shape.iter().take(index).product::<usize>();
        let c = axis('C').map(dim).unwrap_or(1);
        let b = axis('B').map(dim).unwrap_or(1);
        let t = dim(axis('T').expect("checked"));
        let bs = axis('B').map(stride).unwrap_or(0);
        (c, b, t, bs, stride(axis('T').expect("checked")))
    } else {
        if shape.len() > 3 {
            return Err(invalid(format!("{label} must be 1-by-T-by-B")));
        }
        (dim(0), dim(2), dim(1), dim(0) * dim(1), dim(0))
    };
    if channels != 1 {
        return Err(invalid(format!("{label} must have one channel")));
    }
    let mut ordered = Vec::with_capacity(batch * time);
    for b in 0..batch {
        for t in 0..time {
            ordered.push(values[b * batch_stride + t * time_stride]);
        }
    }
    Ok(Sequence {
        values: ordered,
        batch,
        time,
        formatted,
        dlarray,
    })
}

fn layer_normalize(x: &mut [f64], scale: &[f64], offset: &[f64]) {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let variance = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let inv = 1.0 / (variance + LAYER_NORM_EPSILON).sqrt();
    for (i, v) in x.iter_mut().enumerate() {
        *v = (*v - mean) * inv * scale[i] + offset[i];
    }
}

/// y = W x + b with W rows-by-columns, column-major.
fn affine(w: &[f64], b: &[f64], x: &[f64], rows: usize) -> Vec<f64> {
    let mut y = b.to_vec();
    for (j, &xj) in x.iter().enumerate() {
        let column = &w[j * rows..(j + 1) * rows];
        for (yi, wij) in y.iter_mut().zip(column) {
            *yi += wij * xj;
        }
    }
    y
}

fn gelu(value: f64) -> f64 {
    0.5 * value * libm::erfc(-value * std::f64::consts::FRAC_1_SQRT_2)
}

/// `predict(net, inputIDs, attentionMask, segmentIDs)` for a BERT network.
pub(in crate::builtins) fn predict(
    network: &ObjectInstance,
    inputs: [&Value; 3],
) -> BuiltinResult<Vec<Value>> {
    let stored = super::layer_collection::stored_layers(network, "predict")?;
    let names = super::layer_names(stored, "predict")?;
    let layers = Layers {
        by_name: names
            .iter()
            .cloned()
            .zip(stored.iter().filter_map(|value| match value {
                Value::Object(object) => Some(object),
                _ => None,
            }))
            .collect(),
    };
    let encoders = stored
        .iter()
        .filter(|value| {
            matches!(value, Value::Object(object)
            if K::from_identity(object.class_name()) == Some(K::SelfAttention))
        })
        .count();
    let h = layers.number("word_emb", "Dimension")?;
    let vocabulary = layers.number("word_emb", "NumWords")?;
    let segments = layers.number("seg_emb", "NumWords")?;
    let max_positions = layers.number("pos_emb", "MaxPosition")?;
    let ids = sequence(inputs[0], "input_ids")?;
    let mask = sequence(inputs[1], "attention_mask")?;
    let seg = sequence(inputs[2], "seg_ids")?;
    let (batch, time) = (ids.batch, ids.time);
    if (mask.batch, mask.time) != (batch, time) || (seg.batch, seg.time) != (batch, time) {
        return Err(invalid(
            "input_ids, attention_mask and seg_ids must have the same batch and time sizes",
        ));
    }
    if time > max_positions {
        return Err(invalid(format!(
            "sequences have {time} tokens; the network admits at most {max_positions}"
        )));
    }
    let code = |value: f64, limit: usize, label: &str| -> BuiltinResult<usize> {
        if value.fract() != 0.0 || value < 1.0 || value > limit as f64 {
            return Err(invalid(format!(
                "{label} must be integers from 1 to {limit}; found {value}"
            )));
        }
        Ok(value as usize - 1)
    };
    let word = layers.sized("word_emb", "Weights", h, vocabulary)?;
    let position = layers.sized("pos_emb", "Weights", h, max_positions)?;
    let segment = layers.sized("seg_emb", "Weights", h, segments)?;
    let (emb_scale, emb_offset) = (
        layers.sized("emb_layernorm", "Scale", h, 1)?,
        layers.sized("emb_layernorm", "Offset", h, 1)?,
    );
    // hidden[b][t] is one h-vector.
    let mut hidden = vec![vec![vec![0.0; h]; time]; batch];
    for b in 0..batch {
        for t in 0..time {
            let id = code(ids.values[b * time + t], vocabulary, "input_ids")?;
            let sg = code(seg.values[b * time + t], segments, "seg_ids")?;
            let x = &mut hidden[b][t];
            for c in 0..h {
                x[c] = word[id * h + c] + position[t * h + c] + segment[sg * h + c];
            }
            layer_normalize(x, &emb_scale, &emb_offset);
        }
    }
    for index in 1..=encoders {
        let n = |suffix: &str| format!("enc{index}_{suffix}");
        let attention = n("attention");
        let heads = layers.number(&attention, "NumHeads")?;
        if h % heads != 0 {
            return Err(invalid(format!("{attention} NumHeads does not divide {h}")));
        }
        let dh = h / heads;
        let w = |p: &str| layers.sized(&attention, p, h, h);
        let bias = |p: &str| layers.sized(&attention, p, h, 1);
        let (wq, wk, wv, wo) = (
            w("QueryWeights")?,
            w("KeyWeights")?,
            w("ValueWeights")?,
            w("OutputWeights")?,
        );
        let (bq, bk, bv, bo) = (
            bias("QueryBias")?,
            bias("KeyBias")?,
            bias("ValueBias")?,
            bias("OutputBias")?,
        );
        let ln1 = (
            layers.sized(&n("layernorm1"), "Scale", h, 1)?,
            layers.sized(&n("layernorm1"), "Offset", h, 1)?,
        );
        let ln2 = (
            layers.sized(&n("layernorm2"), "Scale", h, 1)?,
            layers.sized(&n("layernorm2"), "Offset", h, 1)?,
        );
        let inner = layers.number(&n("fc1"), "OutputSize")?;
        let (w1, b1) = (
            layers.sized(&n("fc1"), "Weights", inner, h)?,
            layers.sized(&n("fc1"), "Bias", inner, 1)?,
        );
        let (w2, b2) = (
            layers.sized(&n("fc2"), "Weights", h, inner)?,
            layers.sized(&n("fc2"), "Bias", h, 1)?,
        );
        let scale = 1.0 / (dh as f64).sqrt();
        for b in 0..batch {
            let x = &hidden[b];
            let q: Vec<Vec<f64>> = x.iter().map(|x| affine(&wq, &bq, x, h)).collect();
            let k: Vec<Vec<f64>> = x.iter().map(|x| affine(&wk, &bk, x, h)).collect();
            let v: Vec<Vec<f64>> = x.iter().map(|x| affine(&wv, &bv, x, h)).collect();
            let keep: Vec<bool> = (0..time)
                .map(|t| mask.values[b * time + t] != 0.0)
                .collect();
            let mut next = Vec::with_capacity(time);
            for i in 0..time {
                let mut context = vec![0.0; h];
                for head in 0..heads {
                    let range = head * dh..(head + 1) * dh;
                    let scores: Vec<Option<f64>> = (0..time)
                        .map(|j| {
                            keep[j].then(|| {
                                q[i][range.clone()]
                                    .iter()
                                    .zip(&k[j][range.clone()])
                                    .map(|(a, c)| a * c)
                                    .sum::<f64>()
                                    * scale
                            })
                        })
                        .collect();
                    let max = scores
                        .iter()
                        .flatten()
                        .fold(f64::NEG_INFINITY, |m, &s| m.max(s));
                    if max == f64::NEG_INFINITY {
                        continue;
                    }
                    let weights: Vec<f64> = scores
                        .iter()
                        .map(|s| s.map_or(0.0, |s| (s - max).exp()))
                        .collect();
                    let total: f64 = weights.iter().sum();
                    for (j, weight) in weights.iter().enumerate() {
                        if *weight == 0.0 {
                            continue;
                        }
                        for c in range.clone() {
                            context[c] += weight / total * v[j][c];
                        }
                    }
                }
                let mut a = affine(&wo, &bo, &context, h);
                for (a, x) in a.iter_mut().zip(&x[i]) {
                    *a += x;
                }
                layer_normalize(&mut a, &ln1.0, &ln1.1);
                let mut f: Vec<f64> = affine(&w1, &b1, &a, inner).into_iter().map(gelu).collect();
                f = affine(&w2, &b2, &f, h);
                for (f, a) in f.iter_mut().zip(&a) {
                    *f += a;
                }
                layer_normalize(&mut f, &ln2.0, &ln2.1);
                next.push(f);
            }
            hidden[b] = next;
        }
    }
    let formatted = ids.formatted || mask.formatted || seg.formatted;
    let dlarray = ids.dlarray || mask.dlarray || seg.dlarray;
    if layers.by_name.contains_key("cls_fc") {
        let probabilities = classify(&layers, &hidden, h)?;
        return wrap(probabilities, formatted, dlarray, "CB");
    }
    let (data, shape) = if formatted {
        // "CBT": channel fastest, then batch, then time.
        let mut data = Vec::with_capacity(h * batch * time);
        for t in 0..time {
            for b in 0..batch {
                data.extend_from_slice(&hidden[b][t]);
            }
        }
        (data, vec![h, batch, time])
    } else {
        let mut data = Vec::with_capacity(h * batch * time);
        for row in &hidden {
            for x in row {
                data.extend_from_slice(x);
            }
        }
        (data, vec![h, time, batch])
    };
    wrap((data, shape), formatted, dlarray, "CBT")
}

/// The document-classifier head: the first (or last) time step of each
/// sequence through `cls_fc` and a softmax over the classes. Returns the
/// NumClasses-by-batch scores.
fn classify(
    layers: &Layers<'_>,
    hidden: &[Vec<Vec<f64>>],
    h: usize,
) -> BuiltinResult<(Vec<f64>, Vec<usize>)> {
    let index = layers.get("cls_index")?;
    let last = matches!(index.property("Index"), Some(Value::String(text))
        if text.as_str().is_some_and(|text| text.eq_ignore_ascii_case("last")));
    let classes = layers.number("cls_fc", "OutputSize")?;
    let weights = layers.sized("cls_fc", "Weights", classes, h)?;
    let bias = layers.sized("cls_fc", "Bias", classes, 1)?;
    let mut data = Vec::with_capacity(classes * hidden.len());
    for sequence in hidden {
        let token = if last {
            sequence.last()
        } else {
            sequence.first()
        }
        .ok_or_else(|| invalid("sequences must have at least one token"))?;
        let scores = affine(&weights, &bias, token, classes);
        let max = scores.iter().fold(f64::NEG_INFINITY, |m, &s| m.max(s));
        let exp: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
        let total: f64 = exp.iter().sum();
        data.extend(exp.iter().map(|e| e / total));
    }
    Ok((data, vec![classes, hidden.len()]))
}

/// The predict output as a numeric array, or a dlarray with `format` when
/// any input was formatted.
fn wrap(
    (data, shape): (Vec<f64>, Vec<usize>),
    formatted: bool,
    dlarray: bool,
    format: &str,
) -> BuiltinResult<Vec<Value>> {
    let data = super::tensor_value(data, shape, "predict")?;
    if !dlarray {
        return Ok(vec![data]);
    }
    crate::builtins::deep_learning::ensure_dlarray_class_registered();
    let format = if formatted { format } else { "" };
    let value = super::object(
        runmat_types::standard::DL_ARRAY.display_name(),
        vec![
            (runmat_builtins::DLARRAY_DATA_PROPERTY, data),
            ("Format", Value::string(format.to_string())),
            ("Labels", Value::string(format.to_string())),
        ],
    )?;
    Ok(vec![
        crate::builtins::deep_learning::autodiff::annotate_dlarray_value(value)?,
    ])
}
