//! Legacy network class-label presentation over the canonical host predictor.

use std::collections::{HashMap, HashSet};

use runmat_builtins::DeepLearningLayerKind as K;
use runmat_value::{NumericDType, ObjectInstance, Tensor, Value};

use crate::{
    builtins::{common::tensor, table},
    call::FunctionArgumentView,
    context::{
        host_allocation::{HostAllocationPolicy, HostAllocationReceipt},
        RuntimeContext,
    },
    BuiltinResult,
};

use super::super::{
    deep_learning_error, positive_usize, scalar_text, string_array, unsupported_error,
};
use super::{
    execution::host_classification_scores, layer_collection::stored_layers, precision,
    DAG_NETWORK_CLASS, SERIES_NETWORK_CLASS,
};

const FUNCTION: &str = "classify";

fn invalid(message: impl std::fmt::Display) -> crate::RuntimeError {
    deep_learning_error(FUNCTION, format!("{FUNCTION}: {message}"))
}

fn unsupported(message: impl std::fmt::Display) -> crate::RuntimeError {
    unsupported_error(FUNCTION, format!("{FUNCTION}: {message}"))
}

pub(in crate::builtins) fn is_legacy_classification_network(network: &ObjectInstance) -> bool {
    network.selected_class().is_none()
        && (network.class_name().is(SERIES_NETWORK_CLASS)
            || network.class_name().is(DAG_NETWORK_CLASS))
}

fn cancelled(runtime: Option<&RuntimeContext>) -> BuiltinResult<()> {
    if let Some(runtime) = runtime.filter(|runtime| runtime.is_cancelled()) {
        return Err(
            crate::build_runtime_error("classify: execution was cancelled")
                .with_builtin(FUNCTION)
                .with_identifier(format!("{}:Cancelled", runtime.error_namespace()))
                .build(),
        );
    }
    Ok(())
}

fn batch_limit(options: FunctionArgumentView<'_>) -> BuiltinResult<usize> {
    if !options.len().is_multiple_of(2) {
        return Err(invalid("network options must be name-value pairs"));
    }
    let mut limit = 128;
    let mut seen = HashSet::new();
    for index in (0..options.len()).step_by(2) {
        let key = scalar_text(&options[index], FUNCTION)?.to_ascii_lowercase();
        if !seen.insert(key.clone()) {
            return Err(invalid(format!("duplicate option '{key}'")));
        }
        let value = &options[index + 1];
        match key.as_str() {
            "minibatchsize" => limit = positive_usize(value, FUNCTION, "MiniBatchSize")?,
            "executionenvironment" | "acceleration" => {
                let mode = scalar_text(value, FUNCTION)?;
                let host = if key == "executionenvironment" {
                    "cpu"
                } else {
                    "none"
                };
                if !mode.eq_ignore_ascii_case("auto") && !mode.eq_ignore_ascii_case(host) {
                    return Err(unsupported(format!("unsupported {key} '{mode}'")));
                }
            }
            _ => return Err(unsupported(format!("unsupported network option '{key}'"))),
        }
    }
    Ok(limit)
}

#[derive(Debug, PartialEq, Eq)]
struct Classes {
    names: Vec<String>,
    categories: Option<Vec<String>>,
    ordinal: bool,
    protected: bool,
}

fn vector(shape: &[usize]) -> bool {
    matches!(shape, [_] | [1, _] | [_, 1])
}

fn distinct_labels(names: &[String]) -> BuiltinResult<()> {
    let mut seen = HashSet::with_capacity(names.len());
    if names.is_empty()
        || names.iter().any(|name| {
            name.is_empty() || name.as_str() != name.trim() || !seen.insert(name.as_str())
        })
    {
        return Err(invalid(
            "Classes must contain distinct, nonempty labels without surrounding whitespace",
        ));
    }
    Ok(())
}

impl Classes {
    fn read(value: Option<&Value>) -> BuiltinResult<Option<Self>> {
        let Some(value) = value else { return Ok(None) };
        if (matches!(value, Value::CharArray(_) | Value::String(_))
            || matches!(value, Value::StringArray(array) if vector(&array.shape) && array.data().len() == 1))
            && scalar_text(value, FUNCTION).is_ok_and(|text| text.eq_ignore_ascii_case("auto"))
        {
            return Ok(None);
        }
        let mut ordinal = false;
        let mut protected = false;
        let mut categories = None;
        let names = match value {
            Value::Object(object)
                if object.class_name().is(runmat_types::standard::CATEGORICAL) =>
            {
                let Some(Value::Tensor(codes)) = object.property("Codes") else {
                    return Err(invalid("categorical Classes lack a code vector"));
                };
                if !vector(codes.shape()) {
                    return Err(invalid("Classes must be a vector"));
                }
                let boolean = |name| match object.property(name) {
                    Some(Value::Bool(value)) => Ok(*value),
                    _ => Err(invalid("categorical Classes have invalid metadata")),
                };
                ordinal = boolean("Ordinal")?;
                protected = boolean("Protected")?;
                let dictionary = table::categorical_categories(object)?;
                distinct_labels(&dictionary)?;
                categories = Some(dictionary);
                let view = table::categorical_label_view(object)?;
                (0..view.len())
                    .map(|index| {
                        view.observation_label_at(index)?
                            .map(str::to_owned)
                            .ok_or_else(|| invalid("Classes may not contain undefined labels"))
                    })
                    .collect::<BuiltinResult<Vec<_>>>()?
            }
            Value::StringArray(array) if vector(&array.shape) => array
                .data()
                .iter()
                .map(|value| {
                    value
                        .as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| invalid("Classes may not contain missing labels"))
                })
                .collect::<BuiltinResult<Vec<_>>>()?,
            Value::Cell(cell) if vector(&cell.shape) => cell
                .data()
                .iter()
                .map(|value| scalar_text(value, FUNCTION))
                .collect::<BuiltinResult<Vec<_>>>()?,
            Value::String(_) => vec![scalar_text(value, FUNCTION)?],
            _ => {
                return Err(invalid(
                    "Classes must be a categorical, string, or cell vector",
                ))
            }
        };
        distinct_labels(&names)?;
        Ok(Some(Self {
            names,
            categories,
            ordinal,
            protected,
        }))
    }

    fn recorded(network: &ObjectInstance, output: &ObjectInstance) -> BuiltinResult<Self> {
        let terminal = Self::read(output.property("Classes"))?;
        let recorded = Self::read(network.property("Classes"))?;
        if matches!((&terminal, &recorded), (Some(left), Some(right)) if left.names != right.names)
        {
            return Err(invalid("network and terminal layer class order disagree"));
        }
        terminal
            .or(recorded)
            .ok_or_else(|| invalid("the network does not record trained Classes"))
    }

    fn project(self, scores: &Tensor, batch: usize) -> BuiltinResult<Value> {
        let data = scores
            .as_f32_slice()
            .ok_or_else(|| invalid("predicted scores must use single precision"))?;
        let width = self.names.len();
        let categories = self.categories.as_deref().unwrap_or(&self.names);
        let dictionary = categories
            .iter()
            .enumerate()
            .map(|(index, name)| (name.as_str(), index + 1))
            .collect::<HashMap<_, _>>();
        let mut codes = Vec::with_capacity(batch);
        for row in 0..batch {
            let mut best = None;
            for column in 0..width {
                let score = data[row + batch * column];
                if !score.is_finite() {
                    return Err(invalid("classification scores must be finite"));
                }
                if best.is_none_or(|(_, maximum)| score > maximum) {
                    best = Some((column, score));
                }
            }
            let (column, _) = best.expect("admitted nonempty Classes");
            let code = dictionary
                .get(self.names[column].as_str())
                .ok_or_else(|| invalid("predicted label is outside the class dictionary"))?;
            codes.push(*code as f64);
        }
        let codes = Tensor::new(codes, vec![batch, 1])
            .map(Value::Tensor)
            .map_err(invalid)?;
        let count = categories.len();
        let levels = Tensor::new(
            (1..=count).map(|index| index as f64).collect(),
            vec![1, count],
        )
        .map(Value::Tensor)
        .map_err(invalid)?;
        let names = string_array(categories.to_vec(), vec![1, count], FUNCTION)?;
        let args = [
            codes,
            levels,
            names,
            Value::string("Ordinal"),
            Value::Bool(self.ordinal),
            Value::string("Protected"),
            Value::Bool(self.protected),
        ];
        table::categorical_from_args(FunctionArgumentView::from_slice(&args))
    }
}

/// `predict(...,ReturnCategorical=true)`: the labels of a classification
/// output layer for B-by-C scores, from the layer's Classes.
pub(in crate::builtins::deep_learning) fn categorical_labels(
    output_layer: &ObjectInstance,
    scores: &Tensor,
) -> BuiltinResult<Value> {
    let classes = Classes::read(output_layer.property("Classes"))?
        .ok_or_else(|| invalid("the classification output layer has no Classes"))?;
    let [batch, width] = scores.shape() else {
        return Err(invalid("classification scores must be a B-by-C matrix"));
    };
    if *width != classes.names.len() {
        return Err(invalid(
            "classification scores do not match the layer Classes",
        ));
    }
    classes.project(scores, *batch)
}

/// Importers bind score channels to either caller-supplied labels or a
/// documented numbered dictionary. Ordinary classify never invents classes.
pub(in crate::builtins::deep_learning) fn imported_classes(
    value: Option<&Value>,
    count: usize,
    function: &'static str,
) -> BuiltinResult<Value> {
    let input_error =
        |message: &str| deep_learning_error(function, format!("{function}: {message}"));
    let read = Classes::read(value).map_err(|source| {
        crate::build_runtime_error(format!("{function}: invalid Classes: {}", source.message()))
            .with_builtin(function)
            .with_identifier("RunMat:deepLearning:InvalidInput")
            .with_source(source)
            .build()
    })?;
    let classified = if let Some(labels) = read {
        if labels.names.len() != count {
            return Err(input_error(
                "Classes length must equal the number of output score channels",
            ));
        }
        let value = value.expect("explicit labels");
        if matches!(value, Value::Object(_)) {
            return Ok(value.clone());
        }
        table::categorical_from_args(FunctionArgumentView::from_slice(&[
            value.clone(),
            value.clone(),
        ]))
    } else {
        let value = super::tensor_value(
            (1..=count).map(|n| n as f64).collect(),
            vec![1, count],
            function,
        )?;
        table::categorical_from_args(FunctionArgumentView::from_slice(&[value]))
    };
    classified.map_err(|source| {
        crate::build_runtime_error(format!(
            "{function}: cannot construct categorical Classes: {}",
            source.message()
        ))
        .with_builtin(function)
        .with_identifier("RunMat:deepLearning:InvalidInput")
        .with_source(source)
        .build()
    })
}

fn observations(input: &Value, kind: K) -> BuiltinResult<usize> {
    let shape = match input {
        Value::Num(_) | Value::Int(_) => &[1, 1][..],
        Value::Tensor(tensor) => tensor.shape(),
        _ => {
            return Err(unsupported(
                "legacy classification requires a host numeric image or feature array",
            ))
        }
    };
    match (kind, shape) {
        (K::FeatureInput, [batch, _]) | (K::ImageInput, [_, _, _, batch]) => Ok(*batch),
        (K::ImageInput, [_, _] | [_, _, _]) => Ok(1),
        _ => Err(invalid(
            "input dimensions do not match image or row-observation feature data",
        )),
    }
}

pub(in crate::builtins) async fn classify_legacy_network(
    runtime: Option<&RuntimeContext>,
    requested_outputs: Option<usize>,
    network: &ObjectInstance,
    input: Value,
    options: FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    if requested_outputs.is_some_and(|count| count > 2) {
        return Err(invalid(
            "network classification returns at most two outputs",
        ));
    }
    let limit = batch_limit(options)?;
    let layers = stored_layers(network, FUNCTION)?;
    let (Some(Value::Object(first)), Some(Value::Object(last))) = (layers.first(), layers.last())
    else {
        return Err(invalid(
            "expected a trained image or feature classification network",
        ));
    };
    let Some(kind @ (K::ImageInput | K::FeatureInput)) = K::from_identity(first.class_name())
    else {
        return Err(unsupported(
            "only image and feature classification networks are supported",
        ));
    };
    if !last.class_name().is(K::ClassificationOutput.class()) {
        return Err(invalid("expected a terminal classification layer"));
    }
    let (topology, _) = super::topology::Topology::inference_from_object(network, FUNCTION)?;
    let ports = super::ports::from_layers(layers, FUNCTION)?.with_topology(&topology);
    if ports.input_names().len() != 1 || ports.output_names().len() != 1 {
        return Err(unsupported(
            "legacy classification requires one input and one output",
        ));
    }
    let batch = observations(&input, kind)?;
    if batch == 0 || batch > limit {
        return Err(unsupported(
            "classification requires a nonempty predictor array that fits one mini-batch",
        ));
    }
    cancelled(runtime)?;
    let policy = HostAllocationReceipt::policy(runtime).map_err(|error| {
        let namespace =
            runtime.map_or_else(|| "RunMat".to_owned(), RuntimeContext::error_namespace);
        crate::build_runtime_error(format!(
            "classify: host allocation admission failed: {error}"
        ))
        .with_builtin(FUNCTION)
        .with_identifier(format!("{namespace}:{}", error.runtime_identifier_suffix()))
        .with_source(error)
        .build()
    })?;
    if policy == HostAllocationPolicy::Managed {
        return Err(unsupported(
            "legacy classification does not support managed host budgets",
        ));
    }
    let classes = Classes::recorded(network, last)?;
    if requested_outputs == Some(0) {
        return Ok(Value::output_list(Vec::new()));
    }
    let tensor = tensor::value_into_tensor_for(FUNCTION, input).map_err(invalid)?;
    let input = Value::Tensor(precision::project_owned(
        tensor,
        NumericDType::F32,
        FUNCTION,
    )?);
    let scores =
        host_classification_scores(network, &input, runtime, [batch, classes.names.len()]).await?;
    cancelled(runtime)?;
    let labels = classes.project(&scores, batch)?;
    cancelled(runtime)?;
    if requested_outputs == Some(2) {
        Ok(Value::output_list(vec![labels, Value::Tensor(scores)]))
    } else {
        Ok(labels)
    }
}
