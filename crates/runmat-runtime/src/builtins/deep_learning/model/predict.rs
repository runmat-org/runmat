//! Prediction-specific input presentation and public option admission.
//!
//! Numerical execution, parameter admission, placement, and state handling
//! belong to the shared network executor. Output wrappers, State publication,
//! and tape recording belong to the common network output presenter.

use crate::builtins::deep_learning::arguments::DeepLearningObjectEdit as _;
use runmat_builtins::{DeepLearningAxisLabel, DeepLearningAxisLayout};
use runmat_value::{ObjectInstance, Value};

use super::execution::{
    execute_network_with_ports, NetworkCaller, NetworkExecutionRequest, NetworkOutputLayout,
};
use super::{
    deep_learning_error, object, output, ports, scalar_text, BuiltinResult, DLARRAY_CLASS,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ObservationsIn {
    Rows,
    Columns,
}

#[cfg(test)]
pub(crate) async fn predict_deep_learning_object(
    network: ObjectInstance,
    xnew: Value,
    rest: Vec<Value>,
) -> BuiltinResult<Vec<Value>> {
    let rest = crate::call::BuiltinArguments::from_borrowed(&rest, None)?;
    predict_deep_learning_object_in_runtime(
        None,
        crate::output_count::current_output_count(),
        network,
        xnew,
        rest,
    )
    .await
}

pub(in crate::builtins) async fn predict_deep_learning_object_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    network: ObjectInstance,
    xnew: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Vec<Value>> {
    if super::bert::is_bert_network(&network) {
        let (Some(mask), Some(segments), 2) = (rest.get(0), rest.get(1), rest.len()) else {
            return Err(deep_learning_error(
                "predict",
                "predict: a BERT network takes three inputs: token codes, attention mask and segment codes",
            ));
        };
        return super::bert::predict(&network, [&xnew, mask, segments]);
    }
    if super::custom_layers::has_custom_layers(&network) {
        return super::custom_layers::predict(
            runtime,
            requested_outputs,
            &network,
            xnew,
            rest.len(),
            super::custom_layers::Pass::Predict,
            "predict",
        )
        .await;
    }
    let sequence_input = matches!(
        super::layer_collection::stored_layers(&network, "predict")?.first(),
        Some(Value::Object(layer))
            if layer.class_name().is(runmat_types::standard::SEQUENCE_INPUT_LAYER_CLASS)
    );
    // A cell array of C-by-S sequences: one prediction per sequence, stacked
    // as rows (R2026a predict with sequence data).
    if sequence_input {
        if let Value::Cell(cell) = &xnew {
            if requested_outputs.is_some_and(|count| count > 1) {
                return Err(deep_learning_error(
                    "predict",
                    "predict: cell array sequence input supports one output",
                ));
            }
            let mut rows = Vec::with_capacity(cell.data().len());
            for sequence in cell.data() {
                if matches!(sequence, Value::Cell(_)) {
                    return Err(deep_learning_error(
                        "predict",
                        "predict: each cell must hold one numeric sequence",
                    ));
                }
                let mut outputs = predict_prepared(
                    runtime,
                    Some(1),
                    &network,
                    sequence.clone(),
                    rest.view(),
                    sequence_input,
                )
                .await?;
                if outputs.is_empty() {
                    return Err(deep_learning_error("predict", "predict: no output"));
                }
                rows.push(outputs.swap_remove(0));
            }
            let stacked = match runtime {
                Some(runtime) => {
                    crate::call_feval_async_with_outputs_in_context(
                        runtime,
                        Value::string("vertcat"),
                        &rows,
                        1,
                    )
                    .await
                }
                None => {
                    crate::call_feval_async_with_outputs(Value::string("vertcat"), &rows, 1).await
                }
            }?;
            return Ok(vec![match stacked.value() {
                Value::OutputList(values) if values.len() == 1 => values[0].clone(),
                other => other.clone(),
            }]);
        }
    }
    predict_prepared(
        runtime,
        requested_outputs,
        &network,
        xnew,
        rest.view(),
        sequence_input,
    )
    .await
}

async fn predict_prepared(
    runtime: Option<&crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    network: &ObjectInstance,
    xnew: Value,
    rest: crate::call::FunctionArgumentView<'_>,
    sequence_input: bool,
) -> BuiltinResult<Vec<Value>> {
    let network = network.clone();
    let (ports, hidden_inputs, options) = ports::for_call(&network, rest, "predict")?;
    let (observations, selector, return_categorical) = parse_options(options)?;
    let call = ports::bind(
        &network,
        ports,
        hidden_inputs,
        selector,
        requested_outputs,
        "predict",
    )?;
    let formatted = matches!(&xnew, Value::Object(value)
        if value.class_name().is(DLARRAY_CLASS)
            && matches!(value.properties().get("Format"), Some(Value::String(runmat_value::StringElement::Text(format))) if !format.is_empty()));
    let unformatted_dlarray = matches!(&xnew, Value::Object(value)
        if value.class_name().is(DLARRAY_CLASS) && !formatted);
    let configured_axes = matches!(
        super::layer_collection::stored_layers(&network, "predict")?.first(),
        Some(Value::Object(layer)) if layer.class_name().is(runmat_builtins::INPUT_LAYER_CLASS)
            || layer.class_name().is(runmat_builtins::IMAGE_INPUT_LAYER_CLASS)
    );
    let legacy_network = network.selected_class().is_none()
        && (network.class_name().is(super::SERIES_NETWORK_CLASS)
            || network.class_name().is(super::DAG_NETWORK_CLASS));
    let (input, single_sequence) = prepare_input(xnew, observations, sequence_input)?;
    let outcome = execute_network_with_ports(
        NetworkExecutionRequest {
            runtime,
            network: &network,
            input: &input,
            caller: NetworkCaller::Predict,
            requested_outputs,
            // SeriesNetwork and DAGNetwork return one row per observation
            // for vector results (N-by-K scores, as classify does) and keep
            // image results H-by-W-by-C-by-N; dlnetwork keeps the configured
            // axes.
            output_layout: if formatted {
                NetworkOutputLayout::Preserve
            } else if configured_axes && legacy_network {
                NetworkOutputLayout::VectorObservationMajor
            } else if configured_axes {
                NetworkOutputLayout::Preserve
            } else if unformatted_dlarray {
                NetworkOutputLayout::MatchInputRank
            } else {
                NetworkOutputLayout::ObservationMajor
            },
        },
        &call.hidden_inputs,
    )
    .await?;
    let outputs = output::present_ports(
        &network,
        &input,
        outcome,
        if formatted {
            output::OutputPresentation::PredictFormatted
        } else if unformatted_dlarray {
            output::OutputPresentation::PredictUnformattedArray
        } else {
            output::OutputPresentation::PredictRaw
        },
        &call,
    )?;
    // Vector results of a SeriesNetwork or DAGNetwork are N-by-K; drop the
    // singleton spatial axes that follow global pooling (N-by-K-by-1-by-1,
    // or 1-by-1-by-K for one observation without a batch axis).
    let outputs = if legacy_network && configured_axes && !formatted {
        outputs
            .into_iter()
            .map(|value| match value {
                Value::Tensor(tensor)
                    if tensor.shape().len() > 2
                        && tensor.shape()[2..].iter().all(|&extent| extent == 1) =>
                {
                    let shape = tensor.shape()[..2].to_vec();
                    tensor.reshape(shape).map(Value::Tensor).map_err(|error| {
                        deep_learning_error("predict", format!("predict: {error}"))
                    })
                }
                // One observation without a batch axis: 1-by-1-by-K is 1-by-K.
                Value::Tensor(tensor)
                    if !single_sequence
                        && tensor.shape().len() > 2
                        && tensor.shape()[..tensor.shape().len() - 1]
                            .iter()
                            .all(|&extent| extent == 1) =>
                {
                    let shape = vec![1, tensor.shape()[tensor.shape().len() - 1]];
                    tensor.reshape(shape).map(Value::Tensor).map_err(|error| {
                        deep_learning_error("predict", format!("predict: {error}"))
                    })
                }
                other => Ok(other),
            })
            .collect::<BuiltinResult<Vec<_>>>()?
    } else {
        outputs
    };
    let outputs = if return_categorical {
        categorical_outputs(&network, &call.outputs, outputs)?
    } else {
        outputs
    };
    if !single_sequence {
        return Ok(outputs);
    }
    // A single sequence runs as a batch of one. Sequence-to-sequence output
    // (1-by-K-by-S after observation-major presentation) is returned K-by-S.
    outputs
        .into_iter()
        .map(|value| match value {
            Value::Tensor(tensor) if tensor.shape().len() == 3 && tensor.shape()[0] == 1 => {
                let shape = vec![tensor.shape()[1], tensor.shape()[2]];
                tensor
                    .reshape(shape)
                    .map(Value::Tensor)
                    .map_err(|error| deep_learning_error("predict", format!("predict: {error}")))
            }
            other => Ok(other),
        })
        .collect()
}

/// One C-by-S sequence becomes a C-by-1-by-S CBT batch of one observation,
/// so recurrent layers in 'last' mode hand C-by-B features downstream.
fn single_sequence_batch(data: Value) -> BuiltinResult<Value> {
    let tensor = match data {
        Value::Tensor(tensor) => tensor,
        Value::Num(value) => runmat_value::Tensor::new(vec![value], vec![1, 1])
            .map_err(|error| deep_learning_error("predict", format!("predict: {error}")))?,
        other => return Ok(other),
    };
    let shape = tensor.shape();
    let channels = shape.first().copied().unwrap_or(1);
    let steps = shape.get(1).copied().unwrap_or(1);
    tensor
        .reshape(vec![channels, 1, steps])
        .map(Value::Tensor)
        .map_err(|error| deep_learning_error("predict", format!("predict: {error}")))
}

fn prepare_input(
    input: Value,
    observations: ObservationsIn,
    sequence_input: bool,
) -> BuiltinResult<(Value, bool)> {
    let column_layout = DeepLearningAxisLayout::from_axes(&[
        DeepLearningAxisLabel::Channel,
        DeepLearningAxisLabel::Batch,
    ])
    .map_err(|error| deep_learning_error("predict", format!("predict: {error}")))?;
    let column_format = column_layout.labels();
    match input {
        Value::Object(mut value) if value.class_name().is(DLARRAY_CLASS) => {
            let data = value.properties().get("Data").ok_or_else(|| {
                deep_learning_error("predict", "predict: dlarray is missing Data")
            })?;
            let format = match value.properties().get("Format") {
                Some(Value::String(runmat_value::StringElement::Text(text))) => text.as_str(),
                None => "",
                Some(_) => {
                    return Err(deep_learning_error(
                        "predict",
                        "predict: dlarray Format must be text",
                    ))
                }
            };
            let labels = match value.properties().get("Labels") {
                Some(Value::String(runmat_value::StringElement::Text(text))) => text.as_str(),
                None => format,
                Some(_) => {
                    return Err(deep_learning_error(
                        "predict",
                        "predict: dlarray Labels must be text",
                    ))
                }
            };
            if labels != format {
                return Err(deep_learning_error(
                    "predict",
                    "predict: dlarray Format and Labels disagree",
                ));
            }
            let shape = match data {
                Value::Tensor(tensor) => Some(tensor.shape()),
                Value::ComplexTensor(tensor) => Some(tensor.shape()),
                Value::GpuTensor(handle) => Some(handle.shape()),
                _ => None,
            };
            if !format.is_empty() {
                if let Some(shape) = shape {
                    let layout =
                        DeepLearningAxisLayout::parse(format, shape.len()).map_err(|error| {
                            deep_learning_error(
                                "predict",
                                format!("predict: invalid dlarray axes: {error}"),
                            )
                        })?;
                    if observations == ObservationsIn::Columns && layout != column_layout {
                        return Err(deep_learning_error(
                            "predict",
                            "predict: ObservationsIn='columns' conflicts with formatted dlarray axes",
                        ));
                    }
                }
            } else if observations == ObservationsIn::Columns {
                value.replace_dl_property("Format", Value::string(column_format.clone()))?;
                value.replace_dl_property("Labels", Value::string(column_format))?;
            }
            Ok((Value::Object(value), false))
        }
        data => {
            // One C-by-S sequence for a network with a sequence input layer
            // (channels down the rows, time steps along the columns).
            let sequence = sequence_input
                && observations != ObservationsIn::Columns
                && match &data {
                    Value::Tensor(tensor) => tensor.shape().len() <= 2,
                    Value::Num(_) => true,
                    _ => false,
                };
            let data = if sequence {
                single_sequence_batch(data)?
            } else {
                data
            };
            let format = if sequence {
                "CBT".to_owned()
            } else if observations == ObservationsIn::Columns {
                column_format
            } else {
                String::new()
            };
            Ok((
                object(
                    "dlarray",
                    vec![
                        ("Data", data),
                        ("Format", Value::string(format.clone())),
                        ("Labels", Value::string(format)),
                    ],
                )?,
                sequence,
            ))
        }
    }
}

/// `ReturnCategorical=true`: each output that ends in a classification
/// output layer returns its labels as a categorical column; other outputs
/// (regression branches) keep their numeric responses.
fn categorical_outputs(
    network: &ObjectInstance,
    ports: &[ports::Port],
    outputs: Vec<Value>,
) -> BuiltinResult<Vec<Value>> {
    let layers = super::layer_collection::stored_layers(network, "predict")?;
    outputs
        .into_iter()
        .enumerate()
        .map(|(position, value)| {
            let layer = match ports.get(position) {
                Some(ports::Port::Data) => layers.last(),
                Some(ports::Port::Sink(index)) => layers.get(*index),
                _ => None,
            };
            match (layer, &value) {
                (Some(Value::Object(layer)), Value::Tensor(scores))
                    if layer
                        .class_name()
                        .is(runmat_builtins::CLASSIFICATION_OUTPUT_LAYER_CLASS) =>
                {
                    super::classification::categorical_labels(layer, scores)
                }
                _ => Ok(value),
            }
        })
        .collect()
}

fn parse_options(
    values: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<(ObservationsIn, Option<&Value>, bool)> {
    if !values.len().is_multiple_of(2) {
        return Err(deep_learning_error(
            "predict",
            "predict: name-value options must be paired",
        ));
    }
    let mut observations = ObservationsIn::Rows;
    let mut outputs = None;
    let mut return_categorical = false;
    let mut remaining = values;
    while let Some((key, tail)) = remaining.split_first() {
        let (arg, tail) = tail.split_first().expect("paired options");
        remaining = tail;
        let name = scalar_text(key, "predict")?.to_ascii_lowercase();
        if name == "outputs" {
            outputs = Some(arg);
            continue;
        }
        if name == "returncategorical" {
            return_categorical = super::logical_scalar(arg, "predict", "ReturnCategorical")?;
            continue;
        }
        if name != "observationsin" {
            return Err(deep_learning_error(
                "predict",
                format!("predict: unknown option '{name}'"),
            ));
        }
        let value = scalar_text(arg, "predict")?;
        observations = match value.to_ascii_lowercase().as_str() {
            "rows" => ObservationsIn::Rows,
            "columns" => ObservationsIn::Columns,
            other => {
                return Err(deep_learning_error(
                    "predict",
                    format!("predict: unsupported ObservationsIn '{other}'"),
                ))
            }
        };
    }
    Ok((observations, outputs, return_categorical))
}

#[cfg(test)]
mod tests;
