//! Turn one deployment document into a typed TEST-phase producer/port plan.
use super::{
    ops::{self, Op},
    text::{self, error, limit, unsupported, Message, Result},
    MAX_IDENTIFIER_BYTES, MAX_LAYERS,
};
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
};

const MAX_PORTS: usize = 32;
const MAX_RULES: usize = 32;
const MAX_STAGES: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Producer {
    pub node: usize,
    pub port: usize,
}

#[derive(Debug)]
pub(super) struct Node<'a> {
    pub at: usize,
    pub name: Cow<'a, str>,
    pub operation: Op,
    pub inputs: Vec<Producer>,
    pub outputs: Vec<Cow<'a, str>>,
    // Shapes follow producer ports, including earlier generations of an
    // in-place blob. Unknown and non-image outputs have no NCHW shape yet.
    image_shapes: Vec<Option<ops::ImageShape>>,
}

#[derive(Debug)]
pub(super) struct Deployment<'a> {
    pub name: Option<Cow<'a, str>>,
    pub nodes: Vec<Node<'a>>,
    pub outputs: Vec<Producer>,
}

impl Deployment<'_> {
    pub fn is_sequential(&self) -> bool {
        matches!(self.nodes.first(), Some(node) if matches!(node.operation, Op::Input { .. })
            && node.outputs.len() == 1)
            && self.nodes.iter().enumerate().skip(1).all(|(index, node)| {
                matches!(node.inputs.as_slice(), [source] if source.port == 0
                    && crate::builtins::deep_learning::model::topology::is_next_data_layer(source.node, index))
                    && node.outputs.len() == 1
            })
            && matches!(self.outputs.as_slice(), [source] if source.node + 1 == self.nodes.len() && source.port == 0)
    }
}

struct LiveBlob {
    producer: Producer,
    used: bool,
}

#[derive(Default)]
struct Graph<'a> {
    nodes: Vec<Node<'a>>,
    names: BTreeSet<Cow<'a, str>>,
    blobs: BTreeMap<Cow<'a, str>, LiveBlob>,
}

impl<'a> Graph<'a> {
    fn admit(
        &mut self,
        at: usize,
        name: Cow<'a, str>,
        operation: Op,
        bottom: &[Cow<'a, str>],
        top: Vec<Cow<'a, str>>,
    ) -> Result<()> {
        if self.nodes.len() == MAX_LAYERS {
            return Err(limit(at, "active layer count exceeds the deployment limit"));
        }
        if !self.names.insert(name.clone()) {
            return Err(error(at, "duplicate active Caffe layer name"));
        }
        let mut inputs = Vec::with_capacity(bottom.len());
        // Resolve every bottom against the preceding blob generation. An
        // in-place top then publishes a new generation, never a self-edge.
        for name in bottom {
            let source = self
                .blobs
                .get_mut(name.as_ref())
                .ok_or_else(|| error(at, "layer bottom has no earlier TEST-phase producer"))?;
            source.used = true;
            inputs.push(source.producer);
        }
        let image_shapes = match (&operation, inputs.as_slice(), top.len()) {
            (Op::Input { shapes }, _, _) => shapes.clone(),
            (_, [source], 1) => {
                let shape = self.nodes[source.node].image_shapes[source.port];
                vec![match shape {
                    Some(shape) => operation.image_output(shape, at)?,
                    None => None,
                }]
            }
            _ => vec![None; top.len()],
        };
        let mut this_layer = BTreeSet::new();
        for (port, name) in top.iter().enumerate() {
            if !this_layer.insert(name.as_ref()) {
                return Err(error(at, "layer repeats a top blob name"));
            }
            if self.blobs.contains_key(name.as_ref()) && bottom.get(port) != Some(name) {
                return Err(error(
                    at,
                    "top repeats an existing blob outside its in-place slot",
                ));
            }
            self.blobs.insert(
                name.clone(),
                LiveBlob {
                    producer: Producer {
                        node: self.nodes.len(),
                        port,
                    },
                    used: false,
                },
            );
        }
        drop(this_layer);
        self.nodes.push(Node {
            at,
            name,
            operation,
            inputs,
            outputs: top,
            image_shapes,
        });
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Train,
    Test,
}

fn phase(message: &Message<'_>) -> Result<Option<Phase>> {
    message
        .one("phase")?
        .map(|value| match value.atom(message.at)? {
            "TRAIN" | "0" => Ok(Phase::Train),
            "TEST" | "1" => Ok(Phase::Test),
            _ => Err(error(message.at, "unknown Caffe phase")),
        })
        .transpose()
}

#[derive(Default)]
struct State<'a> {
    level: i32,
    stages: Vec<Cow<'a, str>>,
}

fn parse_state<'a>(document: &Message<'a>) -> Result<State<'a>> {
    let Some(state) = document.one("state")? else {
        return Ok(State::default());
    };
    let state = state.message(document.at)?;
    state.only(&["phase", "level", "stage"])?;
    phase(state)?; // The importer always selects TEST, even if this is TRAIN.
    Ok(State {
        level: level(state, "level")?.unwrap_or(0),
        stages: names(state, "stage", MAX_STAGES)?,
    })
}

fn level(message: &Message<'_>, key: &str) -> Result<Option<i32>> {
    message
        .one(key)?
        .map(|value| {
            i32::try_from(value.integer(message.at)?)
                .map_err(|_| error(message.at, "Caffe state level must fit int32"))
        })
        .transpose()
}

fn matches_test(rule: &Message<'_>, state: &State<'_>) -> Result<bool> {
    rule.only(&["phase", "min_level", "max_level", "stage", "not_stage"])?;
    let phase = phase(rule)?;
    let min = level(rule, "min_level")?;
    let max = level(rule, "max_level")?;
    if matches!((min, max), (Some(min), Some(max)) if min > max) {
        return Err(error(rule.at, "Caffe state rule has inverted level bounds"));
    }
    let required = names(rule, "stage", MAX_STAGES)?;
    let forbidden = names(rule, "not_stage", MAX_STAGES)?;
    Ok(phase != Some(Phase::Train)
        && min.is_none_or(|min| state.level >= min)
        && max.is_none_or(|max| state.level <= max)
        && required.iter().all(|stage| {
            state
                .stages
                .iter()
                .any(|found| found.as_ref() == stage.as_ref())
        })
        && forbidden.iter().all(|stage| {
            !state
                .stages
                .iter()
                .any(|found| found.as_ref() == stage.as_ref())
        }))
}

fn selected(layer: &Message<'_>, state: &State<'_>) -> Result<bool> {
    let scan = |field| -> Result<(bool, bool)> {
        let mut any = false;
        let mut matched = false;
        for (index, rule) in layer.repeated(field).enumerate() {
            if index == MAX_RULES {
                return Err(limit(
                    layer.at,
                    "Caffe state rule count exceeds the deployment limit",
                ));
            }
            any = true;
            matched |= matches_test(rule.message(layer.at)?, state)?;
        }
        Ok((any, matched))
    };
    let (include, includes_test) = scan("include")?;
    let (exclude, excludes_test) = scan("exclude")?;
    if include && exclude {
        return Err(error(
            layer.at,
            "layer cannot have both include and exclude rules",
        ));
    }
    Ok(if include {
        includes_test
    } else {
        !excludes_test
    })
}

fn checked_name<'a>(value: &text::FieldValue<'a>, at: usize) -> Result<Cow<'a, str>> {
    let name = value.text(at)?;
    if name.is_empty() || name.len() > MAX_IDENTIFIER_BYTES || name.chars().any(char::is_control) {
        return Err(error(at, "invalid Caffe name"));
    }
    Ok(name)
}

fn names<'a>(message: &Message<'a>, key: &str, maximum: usize) -> Result<Vec<Cow<'a, str>>> {
    let mut result = Vec::new();
    for value in message.repeated(key) {
        if result.len() == maximum {
            return Err(limit(
                message.at,
                "Caffe repeated field exceeds the deployment limit",
            ));
        }
        result.push(checked_name(value, message.at)?);
    }
    Ok(result)
}

fn legacy_input<'a>(document: &Message<'a>, graph: &mut Graph<'a>) -> Result<()> {
    let inputs = names(document, "input", MAX_PORTS)?;
    let mut shapes = document.repeated("input_shape").peekable();
    let mut dimensions = document.repeated("input_dim").peekable();
    if shapes.peek().is_some() && dimensions.peek().is_some() {
        return Err(error(
            document.at,
            "legacy input_shape and input_dim cannot be combined",
        ));
    }
    let source = if shapes.peek().is_some() {
        let mut result = Vec::with_capacity(inputs.len());
        for value in shapes {
            if result.len() == inputs.len() {
                return Err(error(
                    document.at,
                    "legacy input shape has no matching input",
                ));
            }
            result.push(Some(ops::shape(value, document.at)?));
        }
        result
    } else if dimensions.peek().is_some() {
        let mut result = Vec::with_capacity(inputs.len());
        for _ in &inputs {
            let extents = dimensions
                .by_ref()
                .take(4)
                .map(|value| ops::extent(value, document.at, false));
            result.push(Some(ops::nchw(extents, document.at)?));
        }
        if dimensions.next().is_some() {
            return Err(error(document.at, "legacy input_dim has no matching input"));
        }
        result
    } else {
        vec![None; inputs.len()]
    };
    if source.len() != inputs.len() {
        return Err(error(
            document.at,
            "legacy input shapes do not match declared inputs",
        ));
    }
    if !inputs.is_empty() {
        graph.admit(
            document.at,
            Cow::Borrowed("input"),
            Op::Input { shapes: source },
            &[],
            inputs,
        )?;
    }
    Ok(())
}

pub(super) fn deploy(bytes: &[u8]) -> Result<Deployment<'_>> {
    let document = text::parse(bytes)?;
    document.only(&[
        "name",
        "state",
        "input",
        "input_shape",
        "input_dim",
        "layer",
        "layers",
    ])?;
    if document.repeated("layers").next().is_some() {
        return Err(unsupported(
            document.at,
            "legacy Caffe V1 layer syntax is unsupported",
        ));
    }
    let state = parse_state(&document)?;
    let name = document
        .one("name")?
        .map(|value| checked_name(value, document.at))
        .transpose()?;
    let mut graph = Graph::default();
    legacy_input(&document, &mut graph)?;
    for (index, value) in document.repeated("layer").enumerate() {
        if index == MAX_LAYERS {
            return Err(limit(
                document.at,
                "Caffe declared layer count exceeds the deployment limit",
            ));
        }
        let layer = value.message(document.at)?;
        if !selected(layer, &state)? {
            continue;
        }
        if phase(layer)? == Some(Phase::Train) {
            return Err(error(layer.at, "an active layer overrides the TEST phase"));
        }
        let required = |key| {
            layer
                .one(key)?
                .ok_or_else(|| error(layer.at, "active layer requires name and type"))
        };
        let name = checked_name(required("name")?, layer.at)?;
        let kind = checked_name(required("type")?, layer.at)?;
        let bottom = names(layer, "bottom", MAX_PORTS)?;
        let top = names(layer, "top", MAX_PORTS)?;
        let operation = ops::operation(layer, &kind, bottom.len(), top.len())?;
        graph.admit(layer.at, name, operation, &bottom, top)?;
    }
    if !graph
        .nodes
        .iter()
        .any(|node| matches!(node.operation, Op::Input { .. }))
    {
        return Err(error(document.at, "TEST deployment has no image input"));
    }
    let outputs = graph
        .blobs
        .values()
        .filter_map(|source| (!source.used).then_some(source.producer))
        .collect();
    Ok(Deployment {
        name,
        nodes: graph.nodes,
        outputs,
    })
}

#[cfg(test)]
mod tests;
