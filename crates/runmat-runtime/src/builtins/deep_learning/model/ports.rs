//! Named endpoints of the canonical sequential data path and recurrent side ports.

use runmat_builtins::{DeepLearningLayerKind as K, DeepLearningLayerOption as O};
use runmat_value::{ObjectInstance, Value};

use super::{deep_learning_error, layer_names, logical_scalar, scalar_text, DLNETWORK_CLASS};
use crate::{call::FunctionArgumentView, BuiltinResult};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::builtins::deep_learning) enum Port {
    Data,
    Hidden(usize),
}

#[derive(Default)]
pub(super) struct Ports {
    inputs: Vec<(Port, String)>,
    outputs: Vec<(Port, String)>,
    final_name: Option<String>,
}

pub(in crate::builtins::deep_learning) struct CallPorts<'a> {
    pub hidden_inputs: Vec<(usize, &'a Value)>,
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
    pub(super) fn hidden_inputs(&self) -> impl Iterator<Item = usize> + '_ {
        self.inputs.iter().filter_map(|(port, _)| match port {
            Port::Hidden(index) => Some(*index),
            Port::Data => None,
        })
    }

    pub(super) fn input_names(&self) -> Vec<String> {
        self.inputs.iter().map(|(_, name)| name.clone()).collect()
    }

    pub(super) fn output_names(&self) -> Vec<String> {
        self.outputs.iter().map(|(_, name)| name.clone()).collect()
    }

    fn lookup(&self, name: &str) -> Option<Port> {
        self.outputs
            .iter()
            .find_map(|(port, candidate)| (name == candidate).then_some(*port))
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
pub(super) fn for_call<'a>(
    network: &ObjectInstance,
    mut rest: FunctionArgumentView<'a>,
    function: &'static str,
) -> BuiltinResult<(Ports, Vec<(usize, &'a Value)>, FunctionArgumentView<'a>)> {
    let Some(Value::Cell(layers)) = network.property("Layers") else {
        return Err(fail(function, "network is missing Layers"));
    };
    let ports = from_layers(layers.data(), function)?;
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
            _ => ports.outputs,
        },
    };
    let requested = requested.unwrap_or(1);
    let count = outputs.len();
    if requested > count + usize::from(supports_state) {
        return Err(fail(function, "too many output arguments"));
    }
    Ok(CallPorts {
        hidden_inputs,
        outputs: outputs
            .into_iter()
            .map(|(port, _)| port)
            .take(requested.max(1))
            .collect(),
        state: requested > count,
    })
}
