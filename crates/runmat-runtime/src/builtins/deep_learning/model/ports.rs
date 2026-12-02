//! Named endpoints of the canonical sequential data path and recurrent side ports.

use runmat_builtins::{DeepLearningLayerKind as K, DeepLearningLayerOption as O};
use runmat_value::{ObjectInstance, Value};

use super::topology::Topology;
use super::{deep_learning_error, layer_names, logical_scalar, scalar_text, DLNETWORK_CLASS};
use crate::{call::FunctionArgumentView, BuiltinResult};

pub(super) mod named_predictors;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::builtins::deep_learning) enum Port {
    Data,
    Hidden(usize),
    /// The result of a layer other than the last that feeds no layer: an
    /// extra output of a multi-output graph.
    Sink(usize),
}

#[derive(Clone, Copy)]
pub(super) enum DataInputs {
    None,
    Unary,
    Numbered(usize),
}

impl DataInputs {
    pub(super) fn len(self) -> usize {
        match self {
            Self::None => 0,
            Self::Unary => 1,
            Self::Numbered(count) => count,
        }
    }

    pub(super) fn index(self, suffix: Option<&str>) -> Option<usize> {
        match (self, suffix) {
            (Self::Unary, None | Some("in")) => Some(0),
            (Self::Numbered(count), Some(name)) => {
                let digits = name.strip_prefix("in")?;
                if !digits
                    .as_bytes()
                    .first()
                    .is_some_and(|&byte| matches!(byte, b'1'..=b'9'))
                    || !digits.bytes().all(|byte| byte.is_ascii_digit())
                {
                    return None;
                }
                let index = digits.parse::<usize>().ok()?;
                (index <= count).then_some(index - 1)
            }
            _ => None,
        }
    }
}

const MAX_DATA_INPUTS: usize = 32;

pub(in crate::builtins::deep_learning) fn numbered_input_names(
    count: usize,
    function: &'static str,
) -> BuiltinResult<Vec<String>> {
    if !(2..=MAX_DATA_INPUTS).contains(&count) {
        return Err(fail(
            function,
            format!("multi-input data layer requires 2 through {MAX_DATA_INPUTS} ports"),
        ));
    }
    Ok((1..=count).map(|index| format!("in{index}")).collect())
}

pub(super) fn data_inputs(layer: &Value, function: &'static str) -> BuiltinResult<DataInputs> {
    let Value::Object(layer) = layer else {
        return Err(fail(function, "network layers must be layer objects"));
    };
    let Some(kind) = K::from_identity(layer.class_name()) else {
        return Ok(DataInputs::Unary);
    };
    if kind.is_input() {
        return Ok(DataInputs::None);
    }
    if !kind.has_numbered_data_inputs() {
        return Ok(DataInputs::Unary);
    }
    Ok(DataInputs::Numbered(numbered_data_input_count(
        layer, function,
    )?))
}

pub(in crate::builtins::deep_learning) fn numbered_data_input_count(
    layer: &ObjectInstance,
    function: &'static str,
) -> BuiltinResult<usize> {
    let count = layer
        .property("NumInputs")
        .ok_or_else(|| fail(function, "multi-input data layer is missing NumInputs"))?;
    let count = super::positive_usize(count, function, "NumInputs")?;
    let expected = numbered_input_names(count, function)?;
    if let Some(value) = layer.property("InputNames") {
        let names = selector_names(value, function)?;
        if names != expected {
            return Err(fail(
                function,
                "multi-input data layer InputNames must be in1 through inN",
            ));
        }
    }
    Ok(count)
}

#[derive(Default)]
pub(super) struct Ports {
    inputs: Vec<(Port, String)>,
    outputs: Vec<(Port, String)>,
    final_name: Option<String>,
    names: Vec<String>,
    connected_hidden: Vec<usize>,
    explicit_hidden_layers: Vec<usize>,
}

pub(in crate::builtins::deep_learning) struct CallPorts<'a> {
    pub hidden_inputs: Vec<(usize, &'a Value)>,
    pub explicit_hidden_layers: Vec<usize>,
    pub outputs: Vec<Port>,
    pub state: bool,
}

fn fail(function: &'static str, detail: impl std::fmt::Display) -> crate::RuntimeError {
    deep_learning_error(function, format!("{function}: {detail}"))
}

fn flag(layer: &ObjectInstance, option: O, function: &'static str) -> BuiltinResult<bool> {
    layer
        .property(option.canonical_name())
        .map(|value| logical_scalar(value, function, option.canonical_name()))
        .transpose()
        .map(|value| value.unwrap_or(false))
}

pub(super) fn from_layers(layers: &[Value], function: &'static str) -> BuiltinResult<Ports> {
    let names = layer_names(layers, function)?;
    let mut ports = Ports {
        final_name: names.last().cloned(),
        names: names.clone(),
        ..Ports::default()
    };
    if let Some(first) = names.first() {
        ports.inputs.push((Port::Data, first.clone()));
    }
    if let Some(last) = names.last() {
        ports.outputs.push((Port::Data, last.clone()));
    }
    for (index, (value, name)) in layers.iter().zip(names).enumerate() {
        let Value::Object(layer) = value else {
            continue;
        };
        if K::from_identity(layer.class_name()) != Some(K::Gru) {
            continue;
        }
        if flag(layer, O::HasStateInputs, function)? {
            ports.explicit_hidden_layers.push(index);
            ports
                .inputs
                .push((Port::Hidden(index), format!("{name}/hidden")));
        }
        if flag(layer, O::HasStateOutputs, function)? {
            if index + 1 == layers.len() {
                ports.outputs[0].1 = format!("{name}/out");
            }
            ports
                .outputs
                .push((Port::Hidden(index), format!("{name}/hidden")));
        }
    }
    Ok(ports)
}

impl Ports {
    pub(super) fn has_recurrent_ports(&self) -> bool {
        self.hidden_inputs().next().is_some()
            || self
                .outputs
                .iter()
                .any(|(port, _)| matches!(port, Port::Hidden(_)))
    }

    pub(super) fn with_topology(mut self, topology: &Topology) -> Self {
        self.connected_hidden = self
            .outputs
            .iter()
            .filter_map(|(port, _)| match port {
                Port::Hidden(index) if topology.consumes_hidden(*index) => Some(*index),
                _ => None,
            })
            .collect();
        self.inputs.retain(|(port, _)| match port {
            Port::Hidden(index) => topology.source_for_hidden(*index).is_none(),
            Port::Data | Port::Sink(_) => true,
        });
        // Extra results precede the last layer's result, in layer order.
        let sinks = topology
            .data_sinks()
            .into_iter()
            .filter_map(|index| Some((Port::Sink(index), self.names.get(index)?.clone())))
            .collect::<Vec<_>>();
        self.outputs.splice(0..0, sinks);
        self
    }

    pub(super) fn exposes_hidden(&self, layer: usize) -> bool {
        self.outputs
            .iter()
            .any(|(port, _)| *port == Port::Hidden(layer))
    }

    pub(super) fn hidden_inputs(&self) -> impl Iterator<Item = usize> + '_ {
        self.inputs.iter().filter_map(|(port, _)| match port {
            Port::Hidden(index) => Some(*index),
            Port::Data | Port::Sink(_) => None,
        })
    }

    pub(super) fn input_names(&self) -> Vec<String> {
        self.inputs.iter().map(|(_, name)| name.clone()).collect()
    }

    pub(super) fn output_names(&self) -> Vec<String> {
        self.default_outputs()
            .map(|(_, name)| name.clone())
            .collect()
    }

    fn default_outputs(&self) -> impl Iterator<Item = &(Port, String)> {
        self.outputs.iter().filter(|(port, _)| match port {
            Port::Hidden(index) => !self.connected_hidden.contains(index),
            Port::Data | Port::Sink(_) => true,
        })
    }

    fn lookup(&self, name: &str) -> Option<Port> {
        self.outputs
            .iter()
            .find_map(|(port, candidate)| {
                (name == candidate
                    || matches!(port, Port::Sink(_))
                        && name.strip_suffix("/out") == Some(candidate.as_str()))
                .then_some(*port)
            })
            .or_else(|| {
                let last = self.final_name.as_deref()?;
                (name == last || name.strip_suffix("/out") == Some(last)).then_some(Port::Data)
            })
    }

    pub(super) fn select(
        &self,
        requested: &Value,
        function: &'static str,
    ) -> BuiltinResult<Vec<(Port, String)>> {
        let names = selector_names(requested, function)?;
        let mut ports = Vec::new();
        for name in names {
            let port = self
                .lookup(&name)
                .ok_or_else(|| fail(function, format!("unsupported output endpoint '{name}'")))?;
            if ports.iter().any(|(existing, _)| *existing == port) {
                return Err(fail(
                    function,
                    format!("duplicate output endpoint '{name}'"),
                ));
            }
            ports.push((port, name));
        }
        Ok(ports)
    }
}

fn selector_names(value: &Value, function: &'static str) -> BuiltinResult<Vec<String>> {
    let names = match value {
        Value::StringArray(array) => array
            .data()
            .iter()
            .map(|name| {
                name.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| fail(function, "output selectors may not contain missing names"))
            })
            .collect::<BuiltinResult<Vec<_>>>()?,
        Value::Cell(cell) => cell
            .data()
            .iter()
            .map(|value| scalar_text(value, function))
            .collect::<BuiltinResult<Vec<_>>>()?,
        value => vec![scalar_text(value, function)?],
    };
    if names.is_empty() {
        return Err(fail(
            function,
            "output selectors must contain at least one name",
        ));
    }
    Ok(names)
}

/// Consume positional arguments in the same order used to publish InputNames.
/// Keep the remaining name-value arguments borrowed for the caller.
#[allow(clippy::type_complexity)]
pub(super) fn for_call<'a>(
    network: &ObjectInstance,
    mut rest: FunctionArgumentView<'a>,
    function: &'static str,
) -> BuiltinResult<(Ports, Vec<(usize, &'a Value)>, FunctionArgumentView<'a>)> {
    let layers = super::layer_collection::stored_layers(network, function)?;
    let (topology, _) = Topology::inference_from_object(network, function)?;
    let ports = from_layers(layers, function)?.with_topology(&topology);
    let mut inputs = Vec::new();
    for (port, name) in &ports.inputs {
        if let Port::Hidden(index) = port {
            let (value, tail) = rest
                .split_first()
                .ok_or_else(|| fail(function, format!("missing required input '{name}'")))?;
            inputs.push((*index, value));
            rest = tail;
        }
    }
    Ok((ports, inputs, rest))
}

pub(super) fn bind<'a>(
    network: &ObjectInstance,
    ports: Ports,
    hidden_inputs: Vec<(usize, &'a Value)>,
    selector: Option<&Value>,
    requested: Option<usize>,
    function: &'static str,
) -> BuiltinResult<CallPorts<'a>> {
    let supports_state = function == "forward" || network.class_name().is(DLNETWORK_CLASS);
    let outputs = match selector {
        Some(value) => ports.select(value, function)?,
        None => match network.property("OutputNames") {
            // Older programmatic network objects can omit public metadata.
            Some(value) if !ports.outputs.is_empty() => ports.select(value, function)?,
            _ => ports.default_outputs().cloned().collect(),
        },
    };
    let requested = requested.unwrap_or(1);
    let count = outputs.len();
    if requested > count + usize::from(supports_state) {
        return Err(fail(function, "too many output arguments"));
    }
    Ok(CallPorts {
        hidden_inputs,
        explicit_hidden_layers: ports.explicit_hidden_layers,
        outputs: outputs
            .into_iter()
            .map(|(port, _)| port)
            .take(requested.max(1))
            .collect(),
        state: requested > count,
    })
}
