//! Keras layer metadata (`keras_metadata.pb`) and the custom layers the
//! importer generates.
//!
//! A Keras SavedModel stores its layer classes and configurations next to the
//! serving graph: `keras_metadata.pb` is a `SavedMetadata` message whose
//! repeated field 1 holds `SavedObject` records (field 3 `node_path`, field 5
//! `metadata`, a JSON object). The `root` record's `config.layers` lists the
//! functional model's layers with their `class_name`, `name` and
//! `inbound_nodes`. A layer that only acts while training, such as
//! GaussianNoise, traces to no operator at inference; the metadata places it
//! in the network.
//!
//! References: [Keras 2.15 saved_metadata.proto](https://raw.githubusercontent.com/keras-team/keras/v2.15.0/keras/protobuf/saved_metadata.proto),
//! [MathWorks importTensorFlowNetwork](https://www.mathworks.com/help/deeplearning/ref/importtensorflownetwork.html)
//! (Namespace, R2023a Concatenate version history).
use super::*;
use crate::builtins::deep_learning::model::protobuf::Wire;

pub(in super::super) const METADATA_FILE: &str = "keras_metadata.pb";
pub(in super::super) const METADATA_MAX_FILE: usize = 8 * 1024 * 1024;

/// Keras layers that act only while training: at inference each returns its
/// input unchanged.
const TRAINING_ONLY: [&str; 4] = [
    "GaussianNoise",
    "GaussianDropout",
    "AlphaDropout",
    "ActivityRegularization",
];

/// One layer of the root Keras model.
pub(in super::super) struct KerasLayer {
    name: String,
    class: String,
    inbound: Vec<String>,
    config: serde_json::Value,
}

/// The layers of the root Keras model in `keras_metadata.pb`.
pub(in super::super) fn keras_layers(bytes: &[u8]) -> Result<Vec<KerasLayer>> {
    let mut wire = Wire::new(bytes);
    while let Some((tag, value)) = wire.next()? {
        if tag != 1 {
            continue;
        }
        let mut record = Wire::new(value.bytes()?);
        let (mut path, mut metadata) = (None, None);
        while let Some((tag, value)) = record.next()? {
            match tag {
                3 => path = Some(value.bytes()?),
                5 => metadata = Some(value.bytes()?),
                _ => {}
            }
        }
        if path != Some(b"root".as_slice()) {
            continue;
        }
        let metadata = metadata.ok_or(Invalid("keras_metadata.pb root has no metadata"))?;
        let document: serde_json::Value = serde_json::from_slice(metadata)
            .map_err(|_| Invalid("keras_metadata.pb root metadata is not JSON"))?;
        let Some(layers) = document
            .pointer("/config/layers")
            .and_then(serde_json::Value::as_array)
        else {
            return Ok(Vec::new());
        };
        return layers
            .iter()
            .map(|layer| {
                let name = layer
                    .get("name")
                    .or_else(|| layer.pointer("/config/name"))
                    .and_then(serde_json::Value::as_str)
                    .ok_or(Invalid("keras_metadata.pb layer has no name"))?;
                let class = layer
                    .get("class_name")
                    .and_then(serde_json::Value::as_str)
                    .ok_or(Invalid("keras_metadata.pb layer has no class_name"))?;
                // inbound_nodes: [[["source", node, tensor, {}], ...]]
                let inbound = layer
                    .get("inbound_nodes")
                    .and_then(serde_json::Value::as_array)
                    .map(|nodes| {
                        nodes
                            .iter()
                            .filter_map(serde_json::Value::as_array)
                            .flatten()
                            .filter_map(|edge| edge.get(0)?.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                Ok(KerasLayer {
                    name: name.to_string(),
                    class: class.to_string(),
                    inbound,
                    config: layer.get("config").cloned().unwrap_or_default(),
                })
            })
            .collect();
    }
    Ok(Vec::new())
}

/// A layer the importer generates as a custom layer class.
pub(in super::super) struct CustomLayer {
    /// The layer's position in the network (0 is the input layer).
    pub position: usize,
    pub name: String,
    pub class: String,
    pub source: String,
}

impl<'a> Plan<'a> {
    /// Places each training-only Keras layer of `layers` between the layer
    /// it reads and the layers that read it.
    pub(in super::super) fn insert_training_only_layers(
        &mut self,
        layers: &[KerasLayer],
    ) -> Result<()> {
        for layer in layers
            .iter()
            .filter(|layer| TRAINING_ONLY.contains(&layer.class.as_str()))
        {
            let [source] = layer.inbound.as_slice() else {
                return Err(Unsupported(
                    "a Keras training-only layer must read exactly one layer",
                ));
            };
            let names = self.layer_names();
            if names.contains(&layer.name) {
                continue;
            }
            let source = names
                .iter()
                .position(|name| name == source)
                .ok_or(Unsupported(
                    "a Keras training-only layer reads a layer the serving graph does not trace",
                ))?;
            let readers = layers
                .iter()
                .filter(|reader| reader.inbound.contains(&layer.name))
                .filter_map(|reader| names.iter().position(|name| *name == reader.name))
                .collect::<Vec<_>>();
            if readers.is_empty() {
                return Err(Unsupported(
                    "the serving graph does not trace the readers of a Keras training-only layer",
                ));
            }
            // The new layer takes position source + 1; later positions shift.
            let position = source + 1;
            for inputs in &mut self.inputs {
                for input in inputs.iter_mut() {
                    if *input >= position {
                        *input += 1;
                    }
                }
            }
            let readers = readers
                .into_iter()
                .map(|reader| {
                    if reader >= position {
                        reader + 1
                    } else {
                        reader
                    }
                })
                .collect::<Vec<_>>();
            self.steps.insert(
                source,
                Step::Passthrough {
                    class: layer.class.clone(),
                    config: layer.config.clone(),
                },
            );
            self.inputs.insert(source, vec![source]);
            self.nodes.insert(
                source,
                Cow::Owned(format!("keras/{}/{}", layer.name, layer.class)),
            );
            for reader in readers {
                for input in &mut self.inputs[reader - 1] {
                    if *input == source {
                        *input = position;
                    }
                }
            }
        }
        Ok(())
    }

    /// The layers the importer generates as custom layer classes.
    pub(in super::super) fn custom_layers(&self) -> Vec<CustomLayer> {
        let names = self.layer_names();
        self.steps
            .iter()
            .enumerate()
            .filter_map(|(step, kind)| {
                let name = &names[step + 1];
                let (class, source) = match kind {
                    Step::Concatenate { inputs, axis } => {
                        let class = class_name(name, "Concatenate");
                        let source = concatenate_source(&class, name, *inputs, *axis);
                        (class, source)
                    }
                    Step::Passthrough {
                        class: keras,
                        config,
                    } => {
                        let class = class_name(name, keras);
                        let source = passthrough_source(&class, name, keras, config);
                        (class, source)
                    }
                    _ => return None,
                };
                Some(CustomLayer {
                    position: step + 1,
                    name: name.clone(),
                    class,
                    source,
                })
            })
            .collect()
    }
}

/// `k<Name>Layer<id>`: the layer name in camel case and a four-digit number
/// derived from the name and class.
fn class_name(layer: &str, class: &str) -> String {
    let camel: String = layer
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            let first = chars.next().expect("nonempty part").to_ascii_uppercase();
            std::iter::once(first).chain(chars).collect::<String>()
        })
        .collect();
    let camel = if camel.is_empty() {
        class.to_string()
    } else {
        camel
    };
    let mut hash: u32 = 0x811c_9dc5;
    for byte in class.bytes().chain([b'/']).chain(layer.bytes()) {
        hash = (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193);
    }
    format!("k{camel}Layer{}", 1000 + hash % 9000)
}

fn header(class: &str, layer: &str, keras: &str, summary: &str) -> String {
    format!(
        "classdef {class} < nnet.layer.Layer & nnet.layer.Formattable\n\
         \x20   % {class} imports the Keras {keras} layer '{layer}'.\n\
         \x20   % {summary}\n\
         \x20   %\n\
         \x20   % importTensorFlowNetwork generated this file. Edit predict to\n\
         \x20   % change what the layer computes.\n\n"
    )
}

fn concatenate_source(class: &str, layer: &str, inputs: usize, axis: i64) -> String {
    let names = (1..=inputs)
        .map(|k| format!("'in{k}'"))
        .collect::<Vec<_>>()
        .join(", ");
    header(
        class,
        layer,
        "Concatenate",
        "It joins its inputs along Axis. Keras orders the dimensions as\n    % observation, spatial dimensions, then channels, so Axis -1 is the\n    % channel dimension.",
    ) + &format!(
        "    properties\n\
         \x20       Axis\n\
         \x20   end\n\n\
         \x20   methods\n\
         \x20       function obj = {class}(name)\n\
         \x20           obj.Name = name;\n\
         \x20           obj.Type = 'Concatenate';\n\
         \x20           obj.NumInputs = {inputs};\n\
         \x20           obj.InputNames = {{{names}}};\n\
         \x20           obj.Axis = {axis};\n\
         \x20       end\n\n\
         \x20       function Z = predict(obj, varargin)\n\
         \x20           fmt = dims(varargin{{1}});\n\
         \x20           order = [find(fmt == 'B'), find(fmt == 'S'), find(fmt == 'C')];\n\
         \x20           axis = obj.Axis;\n\
         \x20           if axis < 0\n\
         \x20               axis = axis + numel(order);\n\
         \x20           end\n\
         \x20           dim = order(axis + 1);\n\
         \x20           parts = cell(1, numel(varargin));\n\
         \x20           for k = 1:numel(varargin)\n\
         \x20               parts{{k}} = extractdata(varargin{{k}});\n\
         \x20           end\n\
         \x20           Z = dlarray(cat(dim, parts{{:}}), fmt);\n\
         \x20       end\n\
         \x20   end\n\
         end\n"
    )
}

fn passthrough_source(class: &str, layer: &str, keras: &str, config: &serde_json::Value) -> String {
    // Keep the numeric configuration (for example GaussianNoise stddev) as
    // properties.
    let mut properties = Vec::new();
    if let Some(object) = config.as_object() {
        for (key, value) in object {
            let valid = key.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
                && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
            if let (true, Some(number)) = (valid, value.as_f64()) {
                properties.push((key.clone(), number));
            }
        }
    }
    let declarations = properties
        .iter()
        .map(|(key, _)| format!("        {key}\n"))
        .collect::<String>();
    let assignments = properties
        .iter()
        .map(|(key, value)| format!("            obj.{key} = {value};\n"))
        .collect::<String>();
    let properties_block = if properties.is_empty() {
        String::new()
    } else {
        format!("    properties\n{declarations}    end\n\n")
    };
    header(
        class,
        layer,
        keras,
        "The layer acts only while training, so at inference it returns\n    % its input.",
    ) + &properties_block
        + &format!(
            "    methods\n\
             \x20       function obj = {class}(name)\n\
             \x20           obj.Name = name;\n\
             \x20           obj.Type = '{keras}';\n\
             {assignments}\
             \x20       end\n\n\
             \x20       function Z = predict(obj, X)\n\
             \x20           Z = X;\n\
             \x20       end\n\
             \x20   end\n\
             end\n"
        )
}
