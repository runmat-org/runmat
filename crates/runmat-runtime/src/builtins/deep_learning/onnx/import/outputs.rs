//! Network outputs of an imported ONNX graph: one output layer per ONNX
//! graph output, with the per-output OutputDataFormats and the output layer
//! type of each branch.
//!
//! R2026a `importONNXNetwork` appends an output layer to the end of every
//! output branch and names it after the ONNX graph output
//! (`ClassificationLayer_sm_1`, `RegressionLayer_fc_1_Flatten` in the
//! digitsMIMO example). With several outputs, a branch that ends in Softmax
//! gets a classification layer and any other branch a regression layer;
//! `OutputLayerType` sets the type of the first output's layer.

use std::collections::{BTreeMap, BTreeSet};

use runmat_value::Value;

use super::{
    fail, normalize_name, read, scalar_text, unsupported, Format, Geometry, Layer, NamedLayer,
    Options, OutputLayer, ResultKind, Target,
};
use crate::{builtins::deep_learning::model, BuiltinResult};

/// Parse `InputDataFormats`/`OutputDataFormats`: one format text, or a cell
/// or string array with one format per network input or output. An empty
/// entry means "infer from the ONNX tensor".
pub(super) fn parse_formats(
    value: &Value,
    key: &str,
    function: &'static str,
) -> BuiltinResult<Vec<Option<Format>>> {
    let one = |value: &Value| -> BuiltinResult<Option<Format>> {
        let text = match value {
            Value::Tensor(tensor) if tensor.is_empty() => String::new(),
            Value::CharArray(chars) if chars.shape().contains(&0) => String::new(),
            value => scalar_text(value, function)?,
        };
        match text.as_str() {
            "" => Ok(None),
            "BC" => Ok(Some(Format::Bc)),
            "BCSS" => Ok(Some(Format::Bcss)),
            "TBC" => Ok(Some(Format::Tbc)),
            _ => Err(unsupported(
                function,
                format!("{key} entries must be BC, BCSS, TBC or empty"),
            )),
        }
    };
    match value {
        Value::Cell(cell) => cell.data().iter().map(one).collect(),
        Value::StringArray(strings) if strings.data().len() != 1 => strings
            .data()
            .iter()
            .map(|text| one(&Value::String(text.clone())))
            .collect(),
        value => Ok(vec![one(value)?]),
    }
}

/// The ONNX graph outputs, checked against the data input: nonzero batch,
/// same element class.
pub(super) fn graph_outputs<'g, 'a>(
    graph: &'g read::Graph<'a>,
    input: &read::ValueInfo<'a>,
    input_batch: Option<usize>,
    function: &'static str,
) -> BuiltinResult<Vec<&'g read::ValueInfo<'a>>> {
    if graph.outputs.is_empty() {
        return Err(unsupported(function, "the ONNX model has no graph output"));
    }
    let mut names = BTreeSet::new();
    for output in &graph.outputs {
        let Some(batch) = output.dims.first() else {
            return Err(unsupported(
                function,
                "expected ranked ONNX input and output",
            ));
        };
        if !names.insert(output.name)
            || batch == &Some(0)
            || (input_batch.is_some() && batch.is_some() && &input_batch != batch)
            || input.dtype != output.dtype
        {
            return Err(fail(
                function,
                "incompatible ONNX batch dimensions or element classes",
            ));
        }
    }
    Ok(graph.outputs.iter().collect())
}

/// Append the output layers of every ONNX graph output (or, for a sequence
/// model without a known output format, a placeholder output layer).
#[allow(clippy::too_many_arguments)]
pub(super) fn append(
    layers: &mut Vec<NamedLayer>,
    used: &mut BTreeSet<String>,
    sources: &BTreeMap<&str, (String, Geometry)>,
    outputs: &[&read::ValueInfo<'_>],
    options: &Options<'_>,
    result: ResultKind,
    sequence_input: bool,
    function: &'static str,
) -> BuiltinResult<()> {
    if options.output_format.len() > outputs.len() {
        return Err(fail(
            function,
            format!(
                "OutputDataFormats has {} entries but the ONNX model has {} outputs",
                options.output_format.len(),
                outputs.len()
            ),
        ));
    }
    let mut terminals = Vec::with_capacity(outputs.len());
    for (index, output) in outputs.iter().enumerate() {
        let Some((terminal, geometry)) = sources.get(output.name).cloned() else {
            return Err(fail(
                function,
                "ONNX graph output does not match the terminal tensor and dimensions",
            ));
        };
        let format = options.output_format.get(index).copied().flatten();
        geometry.check_format(format, "OutputDataFormats", function)?;
        if !geometry.matches_output(&output.dims[1..]) {
            return Err(fail(
                function,
                "ONNX graph output does not match the terminal tensor and dimensions",
            ));
        }
        terminals.push((terminal, geometry));
    }
    // Every layer feeds another layer or a graph output: an unused branch
    // has no network output to publish.
    let consumed = layers
        .iter()
        .flat_map(|layer| layer.inputs.iter())
        .chain(terminals.iter().map(|(terminal, _)| terminal))
        .collect::<BTreeSet<_>>();
    if let Some(unused) = layers.iter().find(|layer| !consumed.contains(&layer.name)) {
        return Err(unsupported(
            function,
            format!(
                "layer '{}' feeds neither another layer nor the graph output",
                unused.name
            ),
        ));
    }
    if options.target == Target::Dl {
        return Ok(());
    }
    // A sequence model's output format is unknown unless the caller states
    // it: importONNXLayers then ends in a placeholder output layer.
    if sequence_input && options.output.is_none() && options.output_format.is_empty() {
        let ([output], [(terminal, _)]) = (outputs, terminals.as_slice()) else {
            return Err(unsupported(
                function,
                "a sequence model with several outputs requires OutputDataFormats",
            ));
        };
        if matches!(result, ResultKind::Network) {
            return Err(unsupported(
                function,
                format!(
                    "cannot create an output layer for the ONNX network output '{}' because its data format is unknown; pass OutputDataFormats or OutputLayerType",
                    output.name
                ),
            ));
        }
        layers.push(NamedLayer {
            name: normalize_name(&format!("OutputLayer_{}", output.name), "output", used),
            layer: Layer::Placeholder(output.name.to_owned()),
            inputs: vec![terminal.clone()],
        });
        return Ok(());
    }
    let several = outputs.len() > 1;
    let mut classes = options.classes;
    for (index, (output, (terminal, geometry))) in outputs.iter().zip(terminals).enumerate() {
        let Geometry::Feature(width) = geometry else {
            return Err(unsupported(
                function,
                "BCSS output requires TargetNetwork='dlnetwork'; legacy pixel output layers are unsupported",
            ));
        };
        let ends_in_softmax = layers
            .iter()
            .any(|layer| layer.name == terminal && matches!(layer.layer, Layer::Softmax));
        // An explicit OutputLayerType sets the first output's layer. Without
        // it a single output is a classification output (the documented BC
        // mapping); with several outputs a Softmax branch classifies and any
        // other branch regresses.
        let kind = match options.output.filter(|_| index == 0) {
            Some(kind) => kind,
            None if !several || ends_in_softmax => OutputLayer::Classification,
            None => OutputLayer::Regression,
        };
        let layer = match kind {
            OutputLayer::Classification => match result {
                ResultKind::Layers => Layer::Classification(Value::string("auto")),
                ResultKind::Network => {
                    if width > 4_096 {
                        return Err(unsupported(
                            function,
                            "legacy classification supports at most 4096 output channels",
                        ));
                    }
                    Layer::Classification(model::imported_classes(classes.take(), width, function)?)
                }
            },
            OutputLayer::Regression => {
                if !several && options.classes.is_some() {
                    return Err(unsupported(
                        function,
                        "Classes requires a classification output",
                    ));
                }
                Layer::Regression
            }
            OutputLayer::PixelClassification => {
                return Err(unsupported(
                    function,
                    "pixel-classification networks are not supported",
                ));
            }
        };
        let prefix = match layer {
            Layer::Regression => "RegressionLayer_",
            _ => "ClassificationLayer_",
        };
        layers.push(NamedLayer {
            name: normalize_name(&format!("{prefix}{}", output.name), "output", used),
            layer,
            inputs: vec![terminal],
        });
    }
    if classes.is_some() && several {
        return Err(unsupported(
            function,
            "Classes requires a classification output",
        ));
    }
    Ok(())
}
