//! Command-window display of layer objects and Layer arrays.
//!
//! Follows the R2026a layer reference displays: a scalar layer prints
//! `<Class> with properties:` with the documented property groups, and a
//! Layer array prints one row per layer with its index, name, type and
//! description. References: inputLayer, dropoutLayer and gruLayer
//! (https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/nnet.cnn.layer.inputlayer.html,
//! .../nnet.cnn.layer.dropoutlayer.html, .../nnet.cnn.layer.grulayer.html).

use runmat_builtins::DeepLearningLayerKind as K;
use runmat_value::{ObjectInstance, Value};

const SHOW_ALL: &str = "  Show all properties";

/// One display group: an optional heading and its property names.
type Group = (Option<&'static str>, Vec<String>);

/// Property groups of one scalar layer display. The first group has no
/// heading. `compact` is true when the display omits some public properties
/// and therefore ends with the "Show all properties" line.
struct Layout {
    groups: &'static [(Option<&'static str>, &'static [&'static str])],
    compact: bool,
}

const RECURRENT_HEAD: &[&str] = &[
    "Name",
    "InputNames",
    "OutputNames",
    "NumInputs",
    "NumOutputs",
    "HasStateInputs",
    "HasStateOutputs",
];

fn layout(kind: K) -> Option<Layout> {
    let layout = match kind {
        K::Input => Layout {
            groups: &[(None, &["Name", "InputSize", "InputFormat"])],
            compact: false,
        },
        K::Dropout => Layout {
            groups: &[
                (None, &["Name"]),
                (Some("Hyperparameters"), &["Probability"]),
            ],
            compact: false,
        },
        K::Gru => Layout {
            groups: &[
                (None, RECURRENT_HEAD),
                (
                    Some("Hyperparameters"),
                    &[
                        "InputSize",
                        "NumHiddenUnits",
                        "OutputMode",
                        "StateActivationFunction",
                        "GateActivationFunction",
                        "ResetGateMode",
                    ],
                ),
                (
                    Some("Learnable Parameters"),
                    &["InputWeights", "RecurrentWeights", "Bias"],
                ),
                (Some("State Parameters"), &["HiddenState"]),
            ],
            compact: true,
        },
        K::Lstm | K::Bilstm => Layout {
            groups: &[
                (None, RECURRENT_HEAD),
                (
                    Some("Hyperparameters"),
                    &[
                        "InputSize",
                        "NumHiddenUnits",
                        "OutputMode",
                        "StateActivationFunction",
                        "GateActivationFunction",
                    ],
                ),
                (
                    Some("Learnable Parameters"),
                    &["InputWeights", "RecurrentWeights", "Bias"],
                ),
                (Some("State Parameters"), &["HiddenState", "CellState"]),
            ],
            compact: true,
        },
        K::Convolution2D => Layout {
            groups: &[
                (None, &["Name"]),
                (
                    Some("Hyperparameters"),
                    &[
                        "FilterSize",
                        "NumChannels",
                        "NumFilters",
                        "Stride",
                        "DilationFactor",
                        "PaddingMode",
                        "PaddingSize",
                        "PaddingValue",
                    ],
                ),
                (Some("Learnable Parameters"), &["Weights", "Bias"]),
            ],
            compact: true,
        },
        K::MaxPooling2D => Layout {
            groups: &[
                (None, &["Name"]),
                (
                    Some("Hyperparameters"),
                    &[
                        "PoolSize",
                        "Stride",
                        "PaddingMode",
                        "PaddingSize",
                        "HasUnpoolingOutputs",
                    ],
                ),
            ],
            compact: true,
        },
        K::BatchNormalization => Layout {
            groups: &[
                (
                    None,
                    &["Name", "NumChannels", "TrainedMean", "TrainedVariance"],
                ),
                (
                    Some("Hyperparameters"),
                    &["MeanDecay", "VarianceDecay", "Epsilon"],
                ),
                (Some("Learnable Parameters"), &["Offset", "Scale"]),
            ],
            compact: true,
        },
        K::Flatten => Layout {
            groups: &[(None, &["Name"])],
            compact: true,
        },
        K::Prelu => Layout {
            groups: &[
                (None, &["Name", "RawAlpha"]),
                (Some("Learnable Parameters"), &["Alpha"]),
            ],
            compact: true,
        },
        K::Addition => Layout {
            groups: &[(None, &["Name", "NumInputs", "InputNames"])],
            compact: true,
        },
        K::OnnxPlaceholder => Layout {
            groups: &[
                (None, &["Name", "ONNXNode", "Weights"]),
                (Some("Learnable Parameters"), &[]),
                (Some("State Parameters"), &[]),
            ],
            compact: true,
        },
        _ => return None,
    };
    Some(layout)
}

fn layer_kind(object: &ObjectInstance) -> Option<K> {
    K::from_identity(object.class_name())
}

fn short_class(object: &ObjectInstance) -> String {
    let qualified = object.class_name().to_string();
    qualified
        .rsplit('.')
        .next()
        .unwrap_or(qualified.as_str())
        .to_owned()
}

fn text(value: &Value) -> Option<String> {
    match value {
        Value::CharArray(chars) if chars.data().is_empty() => Some(String::new()),
        Value::CharArray(chars) => chars.row_string(),
        Value::String(runmat_value::StringElement::Text(text)) => Some(text.to_string()),
        _ => None,
    }
}

/// Layer names display as character vectors whichever text class stores them.
fn display_value(name: &str, value: &Value) -> Value {
    if name == "Name" {
        if let Some(text) = text(value) {
            return Value::CharArray(runmat_value::CharArray::new_row(&text));
        }
    }
    value.clone()
}

/// Scalar layer display, or `None` for values this owner does not display.
pub(crate) fn layer_lines(object: &ObjectInstance) -> Option<Vec<String>> {
    let kind = layer_kind(object)?;
    let mut lines = vec![
        format!("  {} with properties:", short_class(object)),
        String::new(),
    ];
    let (groups, compact): (Vec<Group>, bool) = match layout(kind) {
        Some(layout) => (
            layout
                .groups
                .iter()
                .map(|(heading, names)| {
                    (
                        *heading,
                        names.iter().map(|name| (*name).to_owned()).collect(),
                    )
                })
                .collect(),
            layout.compact,
        ),
        None => (vec![(None, generic_names(object))], false),
    };
    let width = groups
        .iter()
        .flat_map(|(_, names)| names.iter())
        .filter(|name| object.property(name).is_some())
        .map(|name| name.chars().count())
        .max()
        .unwrap_or(0);
    let mut first = true;
    for (heading, names) in groups {
        let present = names
            .iter()
            .filter_map(|name| object.property(name).map(|value| (name.as_str(), value)))
            .collect::<Vec<_>>();
        // A heading without properties (a placeholder layer has no
        // learnables or state) prints "No properties.".
        if present.is_empty() && !(names.is_empty() && heading.is_some()) {
            continue;
        }
        if let Some(heading) = heading {
            if !first {
                lines.push(String::new());
            }
            lines.push(format!("   {heading}"));
        }
        first = false;
        if names.is_empty() {
            lines.push("    No properties.".to_owned());
        }
        for (name, value) in present {
            let padded = format!("{name:>width$}");
            if let Some(row) = inline_row(value) {
                lines.push(format!("    {padded}: {row}"));
                continue;
            }
            lines.extend(crate::builtins::io::disp::format_member_lines(
                &padded,
                &display_value(name, value),
            ));
        }
    }
    if compact {
        lines.push(String::new());
        lines.push(SHOW_ALL.to_owned());
    }
    Some(lines)
}

/// Short real row vectors (sizes, strides, paddings) display inline as in
/// the documented layer displays, e.g. `InputSize: [64 3 NaN]`.
fn inline_row(value: &Value) -> Option<String> {
    const MAX_INLINE: usize = 10;
    if let Value::Cell(cell) = value {
        // Port names such as InputNames display as {'in'} or {'in1'  'in2'}.
        if cell.rows != 1 || !(1..=MAX_INLINE).contains(&cell.cols) {
            return None;
        }
        let names = cell
            .data()
            .iter()
            .map(|element| text(element).map(|name| format!("'{name}'")))
            .collect::<Option<Vec<_>>>()?;
        return Some(format!("{{{}}}", names.join("  ")));
    }
    let Value::Tensor(tensor) = value else {
        return None;
    };
    let shape = tensor.shape();
    if shape.len() != 2 || shape[0] != 1 || !(2..=MAX_INLINE).contains(&shape[1]) {
        return None;
    }
    let values = tensor.materialize_f64();
    let integral = values
        .iter()
        .all(|value| !value.is_finite() || value.fract() == 0.0);
    let cells = values
        .iter()
        .map(|value| {
            if value.is_nan() {
                "NaN".to_owned()
            } else if value.is_infinite() {
                if *value > 0.0 { "Inf" } else { "-Inf" }.to_owned()
            } else if integral {
                format!("{}", *value as i64)
            } else {
                format!("{value:.4}")
            }
        })
        .collect::<Vec<_>>();
    Some(format!("[{}]", cells.join(" ")))
}

/// Public properties of a layer without a documented compact layout: Name
/// first, then the remaining public properties in stored order.
fn generic_names(object: &ObjectInstance) -> Vec<String> {
    let mut names = vec!["Name".to_owned()];
    names.extend(
        object
            .properties()
            .keys()
            .filter(|name| {
                !name.starts_with('_') && !matches!(*name, "Name" | "Type" | "Description")
            })
            .map(str::to_owned),
    );
    names
}

fn numbers(value: &Value) -> Option<Vec<f64>> {
    match value {
        Value::Num(number) => Some(vec![*number]),
        Value::Tensor(tensor) => Some(tensor.materialize_f64()),
        _ => None,
    }
}

fn number(value: Option<&Value>) -> Option<f64> {
    value.and_then(numbers).and_then(|values| match values[..] {
        [value] => Some(value),
        _ => None,
    })
}

fn format_count(value: f64) -> String {
    if value.is_finite() && value.fract() == 0.0 {
        format!("{}", value as i64)
    } else {
        format!("{value}")
    }
}

fn times(values: &[f64]) -> String {
    values
        .iter()
        .map(|value| format_count(*value))
        .collect::<Vec<_>>()
        .join("×")
}

fn bracket(values: &[f64]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(|value| format_count(*value))
            .collect::<Vec<_>>()
            .join("  ")
    )
}

fn padding(object: &ObjectInstance) -> Option<String> {
    if object
        .property("PaddingMode")
        .and_then(text)
        .is_some_and(|mode| mode == "same")
    {
        return Some("'same'".to_owned());
    }
    let mut values = numbers(object.property("PaddingSize")?)?;
    if values.len() == 2 {
        values = vec![values[0], values[0], values[1], values[1]];
    }
    Some(bracket(&values))
}

fn class_names(object: &ObjectInstance) -> Option<Vec<String>> {
    let classes = object.property("Classes")?;
    if matches!(classes, Value::String(_) | Value::CharArray(_)) {
        return None;
    }
    let Value::Object(classes) = classes else {
        return None;
    };
    crate::builtins::table::categorical_observation_labels(classes)
        .ok()
        .map(|labels| labels.into_iter().flatten().collect())
}

/// The generated description shown in a Layer array row when the layer's
/// own Description is empty.
fn generated_description(kind: K, object: &ObjectInstance) -> Option<String> {
    let description = match kind {
        K::ImageInput => {
            let size = numbers(object.property("InputSize")?)?;
            let normalization = object
                .property("Normalization")
                .and_then(text)
                .unwrap_or_else(|| "zerocenter".to_owned());
            format!(
                "{} images with '{normalization}' normalization",
                times(&size)
            )
        }
        K::SequenceInput => {
            let size = numbers(object.property("InputSize")?)?;
            if size.len() == 1 {
                format!("Sequence input with {} channels", format_count(size[0]))
            } else {
                format!("Sequence input with {} inputs", times(&size))
            }
        }
        K::FeatureInput => {
            let size = number(object.property("InputSize"))?;
            format!("{} features", format_count(size))
        }
        K::Convolution2D => {
            let filters = number(object.property("NumFilters"))?;
            let size = numbers(object.property("FilterSize")?)?;
            let stride = numbers(object.property("Stride")?)?;
            format!(
                "{} {} convolutions with stride {} and padding {}",
                format_count(filters),
                times(&size),
                bracket(&stride),
                padding(object)?
            )
        }
        K::MaxPooling2D | K::AveragePooling2D => {
            let size = numbers(object.property("PoolSize")?)?;
            let stride = numbers(object.property("Stride")?)?;
            let method = if kind == K::MaxPooling2D {
                "max"
            } else {
                "average"
            };
            format!(
                "{} {method} pooling with stride {} and padding {}",
                times(&size),
                bracket(&stride),
                padding(object)?
            )
        }
        K::FullyConnected => {
            let size = number(object.property("OutputSize"))?;
            format!(
                "Fully connected layer with output size {}",
                format_count(size)
            )
        }
        K::Dropout => {
            let probability = number(object.property("Probability"))?;
            format!("{}% dropout", format_count(probability * 100.0))
        }
        K::Gru | K::Lstm | K::Bilstm => {
            let units = number(object.property("NumHiddenUnits"))?;
            let label = match kind {
                K::Gru => "GRU",
                K::Lstm => "LSTM",
                _ => "BiLSTM",
            };
            format!("{label} with {} hidden units", format_count(units))
        }
        K::ClassificationOutput => match class_names(object) {
            Some(names) if names.len() > 2 => format!(
                "crossentropyex with '{}', '{}', and {} other classes",
                names[0],
                names[1],
                names.len() - 2
            ),
            Some(names) if !names.is_empty() => format!(
                "crossentropyex with {}",
                names
                    .iter()
                    .map(|name| format!("'{name}'"))
                    .collect::<Vec<_>>()
                    .join(" and ")
            ),
            _ => "crossentropyex".to_owned(),
        },
        K::RegressionOutput => "mean-squared-error".to_owned(),
        K::BatchNormalization => "Batch normalization".to_owned(),
        K::Flatten => "Flatten".to_owned(),
        K::Addition => {
            let inputs = number(object.property("NumInputs"))?;
            format!("Element-wise addition of {} inputs", format_count(inputs))
        }
        _ => object.property("Type").and_then(text)?,
    };
    Some(description)
}

/// The generated R2026a `Description` text a constructor stores when the
/// caller gives none.
pub(crate) fn default_description(object: &ObjectInstance) -> Option<String> {
    let kind = layer_kind(object)?;
    matches!(
        kind,
        K::Dropout
            | K::Convolution2D
            | K::MaxPooling2D
            | K::BatchNormalization
            | K::Flatten
            | K::Addition
    )
    .then(|| generated_description(kind, object))
    .flatten()
}

fn row_fields(object: &ObjectInstance) -> Option<(String, String, String)> {
    if super::model::custom_layers::is_custom_layer_object(object) {
        // A custom layer shows its Type, and its Description or, when that
        // is empty, its class name.
        let name = object.property("Name").and_then(text).unwrap_or_default();
        let kind_text = object.property("Type").and_then(text).unwrap_or_default();
        let description = object
            .property("Description")
            .and_then(text)
            .filter(|text| !text.is_empty())
            .unwrap_or_else(|| object.class_name().to_string());
        return Some((format!("'{name}'"), kind_text, description));
    }
    let kind = layer_kind(object)?;
    let name = object.property("Name").and_then(text).unwrap_or_default();
    let kind_text = object.property("Type").and_then(text).unwrap_or_default();
    let description = object
        .property("Description")
        .and_then(text)
        .filter(|text| !text.is_empty())
        .or_else(|| generated_description(kind, object))
        .unwrap_or_else(|| kind_text.clone());
    Some((format!("'{name}'"), kind_text, description))
}

/// Layer array display: `<m>×<n> Layer array with layers:` and one row per
/// layer in linear order.
pub(crate) fn layer_array_lines(shape: &[usize], layers: &[Value]) -> Option<Vec<String>> {
    if layers.is_empty() {
        return None;
    }
    let rows = layers
        .iter()
        .map(|layer| match layer {
            Value::Object(object) => row_fields(object),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    let dims = shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("×");
    let name_width = rows.iter().map(|row| row.0.chars().count()).max()?;
    let type_width = rows.iter().map(|row| row.1.chars().count()).max()?;
    let index_width = layers.len().to_string().len().max(1) + 5;
    let mut lines = vec![format!("  {dims} Layer array with layers:"), String::new()];
    for (index, (name, kind, description)) in rows.into_iter().enumerate() {
        let name_pad = name_width - name.chars().count();
        let type_pad = type_width - kind.chars().count();
        lines.push(format!(
            "{:>index_width$}   {name}{}   {kind}{}   {description}",
            index + 1,
            " ".repeat(name_pad),
            " ".repeat(type_pad),
        ));
    }
    Some(lines)
}

/// SeriesNetwork, DAGNetwork, dlnetwork and LayerGraph display, as in the
/// R2026a importer references (importCaffeNetwork, importONNXNetwork,
/// importONNXLayers): `Layers: [7×1 nnet.cnn.layer.Layer]`,
/// `Connections: [8×2 table]`, `InputNames: {'testdata'}`; dlnetwork adds
/// `Learnables`, `State` and `Initialized`.
fn network_lines(object: &ObjectInstance) -> Option<Vec<String>> {
    let dlnetwork = object.class_name().is(super::model::DLNETWORK_CLASS);
    let dag = dlnetwork
        || object.class_name().is(super::model::DAG_NETWORK_CLASS)
        || object.class_name().is(super::contracts::LAYER_GRAPH_CLASS);
    let mut rows = Vec::new();
    let layers = match object.property("Layers")? {
        Value::ObjectArray(array) => array.shape().to_vec(),
        Value::Object(_) => vec![1, 1],
        Value::Cell(cell) => vec![cell.data().len(), 1],
        _ => return None,
    };
    rows.push((
        "Layers",
        format!(
            "[{}×{} nnet.cnn.layer.Layer]",
            layers.first().copied().unwrap_or(0),
            layers.get(1).copied().unwrap_or(1)
        ),
    ));
    if dag {
        let connections = match object.property("Connections") {
            Some(Value::Object(table)) => crate::builtins::table::table_height(table).ok(),
            _ => None,
        };
        if let Some(count) = connections {
            rows.push(("Connections", format!("[{count}×2 table]")));
        }
    }
    if dlnetwork {
        let learnables = super::model::parameters::view(object, "display")
            .map(|rows| rows.len())
            .unwrap_or(0);
        let state = super::model::state::view(object, "display")
            .map(|rows| rows.len())
            .unwrap_or(0);
        rows.push(("Learnables", format!("[{learnables}×3 table]")));
        rows.push(("State", format!("[{state}×3 table]")));
    }
    for name in ["InputNames", "OutputNames"] {
        if let Some(Value::Cell(cell)) = object
            .property(name)
            .filter(|value| matches!(value, Value::Cell(cell) if cell.data().is_empty()))
        {
            rows.push((name, format!("{{{}×{} cell}}", cell.rows, cell.cols)));
        } else if let Some(row) = object.property(name).and_then(inline_row) {
            rows.push((name, row));
        } else if let Some(Value::StringArray(names)) = object.property(name) {
            let names = names
                .data()
                .iter()
                .map(|name| format!("'{}'", name.as_str().unwrap_or_default()))
                .collect::<Vec<_>>();
            rows.push((name, format!("{{{}}}", names.join("  "))));
        }
    }
    if dlnetwork {
        let initialized = object.property("Initialized") == Some(&Value::Bool(true));
        rows.push(("Initialized", u8::from(initialized).to_string()));
    }
    let width = rows.iter().map(|(name, _)| name.len()).max()?;
    let mut lines = vec![
        format!("  {} with properties:", short_class(object)),
        String::new(),
    ];
    lines.extend(
        rows.into_iter()
            .map(|(name, value)| format!("    {name:>width$}: {value}")),
    );
    Some(lines)
}

/// dlarray display: a size line with the dimension labels, for example
/// `10(C) x 2(B) dlarray`, then the stored data as a numeric array
/// (https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/dlarray.softmax.html).
/// An unformatted dlarray prints `4×3 dlarray`.
fn dlarray_lines(object: &ObjectInstance) -> Option<Vec<String>> {
    let data = object.property("Data")?;
    let mut shape = match data {
        Value::Tensor(tensor) => tensor.shape().to_vec(),
        Value::Num(_) => vec![1, 1],
        Value::ComplexTensor(tensor) => tensor.shape().to_vec(),
        _ => return None,
    };
    let format = object.property("Format").and_then(text).unwrap_or_default();
    let labels = format.chars().collect::<Vec<_>>();
    while shape.len() < labels.len().max(2) {
        shape.push(1);
    }
    let header = if labels.is_empty() {
        format!(
            "  {} dlarray",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("×")
        )
    } else {
        format!(
            "  {} dlarray",
            shape
                .iter()
                .enumerate()
                .map(|(index, extent)| match labels.get(index) {
                    Some(label) => format!("{extent}({label})"),
                    None => extent.to_string(),
                })
                .collect::<Vec<_>>()
                .join(" x ")
        )
    };
    let mut lines = vec![header, String::new()];
    lines.extend(crate::builtins::io::disp::format_for_disp(data));
    Some(lines)
}

/// Display lines for a layer object or a Layer array; `None` for any other
/// value, which keeps its own renderer.
pub(crate) fn display_lines(value: &Value) -> Option<Vec<String>> {
    match value {
        Value::Object(object) if object.class_name().is(super::DLARRAY_CLASS) => {
            dlarray_lines(object)
        }
        Value::Object(object)
            if object.class_name().is(super::model::SERIES_NETWORK_CLASS)
                || object.class_name().is(super::model::DAG_NETWORK_CLASS)
                || object.class_name().is(super::model::DLNETWORK_CLASS)
                || object.class_name().is(super::contracts::LAYER_GRAPH_CLASS) =>
        {
            network_lines(object)
        }
        Value::Object(object) => layer_lines(object),
        Value::ObjectArray(array)
            if array.data().is_empty()
                && runmat_types::standard::is_layer_array_class(array.class_name()) =>
        {
            let dims = array
                .shape()
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("×");
            Some(vec![
                format!("  {dims} Layer array with properties:"),
                String::new(),
            ])
        }
        Value::ObjectArray(array) => layer_array_lines(array.shape(), array.data()),
        Value::HandleObject(_) => {
            crate::builtins::table::builtins::datastores::display::display_lines(value)
                .or_else(|| queue_lines(value))
        }
        _ => None,
    }
}

/// `minibatchqueue with N outputs and properties:` as in the minibatchqueue
/// reference (R2026a), with the mini-batch creation and output groups.
fn queue_lines(value: &Value) -> Option<Vec<String>> {
    const CREATION: &[&str] = &[
        "MiniBatchSize",
        "PartialMiniBatch",
        "MiniBatchFcn",
        "PreprocessingEnvironment",
    ];
    const OUTPUTS: &[&str] = &[
        "OutputCast",
        "OutputAsDlarray",
        "MiniBatchFormat",
        "OutputEnvironment",
    ];
    let Value::HandleObject(handle) = value else {
        return None;
    };
    if !handle.class_name.is(runmat_builtins::MINIBATCHQUEUE_CLASS)
        || !crate::is_handle_valid(handle)
    {
        return None;
    }
    let object = runmat_gc::gc_with_value(&handle.target, |value| match value {
        Value::Object(object) => Some(object.clone()),
        _ => None,
    })
    .ok()??;
    let outputs = match object.property("OutputCast") {
        Some(Value::Cell(cell)) => cell.data().len(),
        _ => 1,
    };
    let noun = if outputs == 1 { "output" } else { "outputs" };
    let width = "PreprocessingEnvironment".len();
    let mut lines = vec![
        format!("  minibatchqueue with {outputs} {noun} and properties:"),
        String::new(),
        "   Mini-batch creation:".to_owned(),
    ];
    use crate::builtins::table::builtins::datastores::display::property_lines;
    property_lines(&object, CREATION, width, &mut lines);
    lines.push(String::new());
    lines.push("   Outputs:".to_owned());
    property_lines(&object, OUTPUTS, width, &mut lines);
    Some(lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dispatcher::call_builtin_async;
    use futures::executor::block_on;

    fn call(name: &str, args: &[Value]) -> Value {
        block_on(call_builtin_async(name, args))
            .unwrap()
            .value()
            .clone()
    }

    fn row(values: &[f64]) -> Value {
        Value::Tensor(runmat_value::Tensor::new(values.to_vec(), vec![1, values.len()]).unwrap())
    }

    // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/nnet.cnn.layer.inputlayer.html
    #[test]
    fn input_layer_displays_documented_properties() {
        let layer = call(
            "inputLayer",
            &[row(&[64., 3., f64::NAN]), Value::string("SCB")],
        );
        assert_eq!(
            display_lines(&layer).unwrap(),
            [
                "  InputLayer with properties:",
                "",
                "           Name: ''",
                "      InputSize: [64 3 NaN]",
                "    InputFormat: 'SCB'",
            ]
        );
    }

    // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/nnet.cnn.layer.dropoutlayer.html
    #[test]
    fn dropout_layer_displays_hyperparameters() {
        let layer = call(
            "dropoutLayer",
            &[Value::string("Name"), Value::string("drop1")],
        );
        assert_eq!(
            display_lines(&layer).unwrap(),
            [
                "  DropoutLayer with properties:",
                "",
                "           Name: 'drop1'",
                "",
                "   Hyperparameters",
                "    Probability: 0.5000",
            ]
        );
    }

    // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/nnet.cnn.layer.grulayer.html
    #[test]
    fn gru_layer_displays_documented_groups_and_array_rows() {
        let layer = call(
            "gruLayer",
            &[
                Value::Num(100.),
                Value::string("Name"),
                Value::string("gru1"),
            ],
        );
        let lines = display_lines(&layer).unwrap();
        assert_eq!(lines[0], "  GRULayer with properties:");
        assert_eq!(lines[2], "                       Name: 'gru1'");
        assert_eq!(lines[3], "                 InputNames: {'in'}");
        assert!(lines.contains(&"   Hyperparameters".to_owned()));
        assert!(lines.contains(&"             NumHiddenUnits: 100".to_owned()));
        assert!(lines.contains(&"              ResetGateMode: 'after-multiplication'".to_owned()));
        assert!(lines.contains(&"   Learnable Parameters".to_owned()));
        assert!(lines.contains(&"   State Parameters".to_owned()));
        assert_eq!(lines.last().unwrap(), SHOW_ALL);

        let layers = [
            call("sequenceInputLayer", &[Value::Num(12.)]),
            call("gruLayer", &[Value::Num(100.)]),
            call("fullyConnectedLayer", &[Value::Num(9.)]),
            call("softmaxLayer", &[]),
        ];
        assert_eq!(
            layer_array_lines(&[4, 1], &layers).unwrap(),
            [
                "  4×1 Layer array with layers:",
                "",
                "     1   ''   Sequence Input    Sequence input with 12 channels",
                "     2   ''   GRU               GRU with 100 hidden units",
                "     3   ''   Fully Connected   Fully connected layer with output size 9",
                "     4   ''   Softmax           Softmax",
            ]
        );
    }
}
