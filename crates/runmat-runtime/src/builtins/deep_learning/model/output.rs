//! Public network output presentation after one admitted numerical execution.
//! State updates are admitted before the immutable execution trace is recorded.

use runmat_value::{ObjectInstance, Value};

use super::execution::{
    host::network::{HostExecutionResult, HostValue},
    NetworkCaller, NetworkExecutionOutcome, NetworkTrace,
};
use super::host::dlarray_format;
use super::ports::{CallPorts, Port};
use super::{object, state, DLARRAY_CLASS};
use crate::builtins::deep_learning::{autodiff, deep_learning_error};
use crate::BuiltinResult;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum OutputPresentation {
    Forward,
    PredictFormatted,
    PredictUnformattedArray,
    PredictRaw,
}

impl OutputPresentation {
    const fn caller(self) -> NetworkCaller {
        match self {
            Self::Forward => NetworkCaller::Forward,
            Self::PredictFormatted | Self::PredictUnformattedArray | Self::PredictRaw => {
                NetworkCaller::Predict
            }
        }
    }
}

#[cfg(test)]
pub(super) fn present(
    network: &ObjectInstance,
    input: &Value,
    outcome: NetworkExecutionOutcome,
    presentation: OutputPresentation,
    requested_state: bool,
) -> BuiltinResult<Vec<Value>> {
    present_ports(
        network,
        input,
        outcome,
        presentation,
        &CallPorts {
            hidden_inputs: Vec::new(),
            explicit_hidden_layers: Vec::new(),
            outputs: vec![Port::Data],
            state: requested_state,
        },
    )
}

pub(super) fn present_ports(
    network: &ObjectInstance,
    input: &Value,
    outcome: NetworkExecutionOutcome,
    presentation: OutputPresentation,
    ports: &CallPorts<'_>,
) -> BuiltinResult<Vec<Value>> {
    let function = presentation.caller().function();
    let NetworkExecutionOutcome {
        data,
        output_axes,
        sinks,
        state_updates,
        trace,
        runtime,
        placement,
    } = outcome;
    if let Some(runtime) = runtime.as_ref().filter(|runtime| runtime.is_cancelled()) {
        return Err(crate::runtime_error::build_runtime_error(format!(
            "{function}: execution was cancelled before output publication"
        ))
        .with_identifier(format!("{}:Cancelled", runtime.error_namespace()))
        .build());
    }
    let canonical_updates = if ports.state {
        let updates = state_updates
            .iter()
            .filter(|update| {
                !(update.role == state::StateRole::HiddenState
                    && ports.explicit_hidden_layers.contains(&update.layer_index))
            })
            .cloned()
            .collect::<Vec<_>>();
        state::admit_updates(network, &updates, function)?;
        Some(updates)
    } else {
        None
    };
    let mut hidden = std::collections::HashMap::new();
    for &port in &ports.outputs {
        if let Port::Hidden(index) = port {
            let mut updates = state_updates.iter().filter(|update| {
                update.role == state::StateRole::HiddenState && update.layer_index == index
            });
            let update = updates.next().filter(|_| updates.next().is_none()).ok_or_else(|| {
                deep_learning_error(function, format!("{function}: execution must produce one value for the selected hidden port"))
            })?;
            hidden.insert(
                index,
                object(
                    "dlarray",
                    vec![
                        ("Data", Value::Tensor(update.value.clone())),
                        ("Format", Value::string("CB")),
                        ("Labels", Value::string("CB")),
                    ],
                )?,
            );
        }
    }
    let (data, nodes) = match trace {
        Some(NetworkTrace::Host(trace)) => {
            let value = match data {
                Value::Tensor(tensor) => HostValue::Real(tensor),
                Value::ComplexTensor(tensor) => HostValue::Complex(tensor),
                _ => {
                    return Err(deep_learning_error(
                        function,
                        format!("{function}: host trace requires a host numerical output"),
                    ))
                }
            };
            let mut execution = HostExecutionResult {
                value,
                axes: output_axes.clone(),
                trace: Some(trace),
                next_state: state_updates,
                sinks: Vec::new(),
            };
            let nodes = autodiff::record_network_execution(
                network,
                input,
                &mut execution,
                ports,
                presentation.caller(),
            )?;
            let data = match execution.value {
                HostValue::Real(tensor) => Value::Tensor(tensor),
                HostValue::Complex(tensor) => Value::ComplexTensor(tensor),
            };
            (data, Some(nodes))
        }
        Some(NetworkTrace::Resident { trace, admission }) => {
            let Value::GpuTensor(output) = &data else {
                return Err(deep_learning_error(
                    function,
                    format!("{function}: resident trace requires a resident numerical output"),
                ));
            };
            if !state_updates.is_empty() {
                return Err(deep_learning_error(
                    function,
                    format!("{function}: resident State trace is not available"),
                ));
            }
            let nodes = autodiff::record_resident_network_execution(
                admission,
                output,
                trace,
                output_axes.clone(),
                presentation.caller(),
            )?;
            (data, Some(nodes))
        }
        None => (data, None),
    };
    let is_dlarray =
        matches!(input, Value::Object(object) if object.class_name().is(DLARRAY_CLASS));
    let has_prediction_node = nodes
        .as_ref()
        .is_some_and(|nodes| nodes.prediction.is_some());
    let wrap = match presentation {
        OutputPresentation::Forward => is_dlarray || has_prediction_node,
        OutputPresentation::PredictFormatted => true,
        OutputPresentation::PredictUnformattedArray => true,
        OutputPresentation::PredictRaw => has_prediction_node,
    };
    let format = match presentation {
        OutputPresentation::Forward if dlarray_format(input, function)?.is_empty() => String::new(),
        OutputPresentation::PredictUnformattedArray | OutputPresentation::PredictRaw => {
            String::new()
        }
        OutputPresentation::Forward | OutputPresentation::PredictFormatted => {
            output_axes.layout().labels()
        }
    };
    let present = |data: Value, format: String| {
        if wrap {
            object(
                "dlarray",
                vec![
                    ("Data", data),
                    ("Format", Value::string(format.clone())),
                    ("Labels", Value::string(format)),
                ],
            )
        } else {
            Ok(data)
        }
    };
    let sink_format = |axes: &super::plan::axes::AxisPlan| {
        if format.is_empty() {
            String::new()
        } else {
            axes.layout().labels()
        }
    };
    let mut sink_values = std::collections::HashMap::new();
    for (index, value, axes) in sinks {
        if ports.outputs.contains(&Port::Sink(index)) {
            if has_prediction_node {
                return Err(deep_learning_error(
                    function,
                    format!("{function}: differentiating through several network outputs is not supported"),
                ));
            }
            sink_values.insert(index, present(value, sink_format(&axes))?);
        }
    }
    let prediction = present(data, format.clone())?;
    let state = canonical_updates
        .map(|updates| state::publish_updates(network, updates, function))
        .transpose()?;
    let (prediction, state) = match nodes {
        Some(mut nodes) => {
            for (index, node) in std::mem::take(&mut nodes.hidden) {
                let value = hidden.remove(&index).expect("visible hidden output");
                hidden.insert(
                    index,
                    autodiff::attach_network_output(value, node, presentation.caller())?,
                );
            }
            autodiff::annotate_network_outputs(
                network,
                prediction,
                state,
                nodes,
                presentation.caller(),
            )?
        }
        None => (prediction, state),
    };
    let mut prediction = Some(prediction);
    let mut output = ports
        .outputs
        .iter()
        .map(|port| match *port {
            Port::Data => Ok(prediction.take().expect("unique data output")),
            Port::Hidden(index) => Ok(hidden.remove(&index).expect("unique hidden output")),
            Port::Sink(index) => sink_values.remove(&index).ok_or_else(|| {
                deep_learning_error(
                    function,
                    format!("{function}: execution did not produce the selected network output"),
                )
            }),
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    if let Some(state) = state {
        output.push(state);
    }
    if let Some(placement) = placement {
        placement.complete();
    }
    Ok(output)
}
