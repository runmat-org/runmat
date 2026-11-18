//! Prove SaverDef V2 resource bindings by inspecting data and control edges.
//! Nothing here executes a TensorFlow operator or supplies a filesystem path.
use std::{
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
};

use super::super::protobuf::{ReadError, Wire, WireValue};
use super::proto::{
    boolean, control_name, entry, set, shape, text, DType, Float, Function, Model, Node, Reference,
};
use ReadError::{Invalid, Unsupported};

type Result<T> = std::result::Result<T, ReadError>;
pub(super) type Bindings<'a> = BTreeMap<&'a str, Rc<Resource<'a>>>;
const MAX_IDENTITY_DEPTH: usize = 24;
const MAX_RESTORE_NODES: usize = 512;
const MAX_RESTORE_DEPTH: usize = 64;
const MAX_KEYS: usize = 128;
const INIT_KEY: &str = "__saved_model_init_op";
const METADATA_KEY: &str = "_CHECKPOINTABLE_OBJECT_GRAPH";

pub(super) struct Resource<'a> {
    pub key: &'a str,
    pub dtype: Float,
    pub shape: Vec<usize>,
}

struct Handle<'a> {
    node: &'a str,
    shared_name: &'a str,
    dtype: Float,
    shape: Vec<usize>,
}

pub(super) fn bind<'a>(model: &Model<'a>, quote: &mut usize) -> Result<Bindings<'a>> {
    prove_initializer(model)?;
    let (filename, restore) = saver(model.saver.ok_or(Unsupported(
        "TensorFlow variable import requires a V2 SaverDef",
    ))?)?;
    let filename = graph_node(filename)?;
    let prefix = model.graph.nodes.get(filename)?;
    prefix.check_attributes(&["dtype", "shape"])?;
    if prefix.op != "Placeholder"
        || !prefix.inputs.is_empty()
        || prefix.dtype("dtype")? != DType::String
        || !shape(
            prefix
                .attribute("shape", 7)?
                .ok_or(Invalid("saver filename lacks scalar shape"))?
                .bytes()?,
        )?
        .is_empty()
    {
        return Err(Unsupported(
            "TensorFlow saver requires a scalar string filename placeholder",
        ));
    }
    // SaverDef.restore_op_name is an operation name, not a filename or tensor path.
    if restore.contains([':', '^']) {
        return Err(Invalid("invalid SaverDef restore operation name"));
    }
    let call = model.graph.nodes.get(restore)?;
    let (inputs, controls) = call.edges()?;
    if call.op != "StatefulPartitionedCall"
        || !controls.is_empty()
        || inputs.first().map(|input| graph_node(input)).transpose()? != Some(filename)
    {
        return Err(Unsupported(
            "TensorFlow saver is not a directly bound restore function",
        ));
    }
    call.check_call()?;
    let function = model.graph.function(call.callee()?, quote)?;
    let types = call.types("Tin")?;
    let [DType::String, captures @ ..] = types.as_slice() else {
        return Err(Invalid(
            "restore function requires a string prefix argument",
        ));
    };
    if captures.is_empty()
        || captures.iter().any(|&dtype| dtype != DType::Resource)
        || types.len() != inputs.len()
        || types.len() != function.inputs.len()
        || types
            .iter()
            .zip(&function.inputs)
            .any(|(&dtype, arg)| dtype != arg.dtype)
        || call.types("Tout")? != [DType::String]
        || function.output.dtype != DType::String
        || !function.stateful
    {
        return Err(Unsupported(
            "unsupported TensorFlow saver function capture or result types",
        ));
    }
    let mut args = BTreeMap::new();
    let mut shared = BTreeSet::new();
    for (&capture, argument) in inputs[1..].iter().zip(&function.inputs[1..]) {
        let node = model.graph.nodes.get(graph_node(capture)?)?;
        let seen = handle(node)?;
        if !shared.insert(seen.shared_name) {
            return Err(Unsupported(
                "aliased TensorFlow saver resource captures are unsupported",
            ));
        }
        args.insert(argument.name, seen);
    }
    let mut proof = RestoreProof {
        prefix: function.inputs[0].name,
        body: &function,
        args,
        active: BTreeSet::new(),
        visited: BTreeSet::new(),
        outputs: BTreeMap::new(),
        keys: BTreeSet::new(),
        bindings: BTreeMap::new(),
        numeric_restore: None,
    };
    proof.finish()?;
    Ok(proof.bindings)
}

fn saver(bytes: &[u8]) -> Result<(&str, &str)> {
    let (mut file, mut restore, mut version) = (None, None, None);
    let mut wire = Wire::new(bytes);
    while let Some((tag, value)) = wire.next()? {
        match tag {
            1 => set(&mut file, text(value)?)?,
            3 => set(&mut restore, text(value)?)?,
            7 => set(&mut version, value.varint()?)?,
            _ => {}
        }
    }
    if version != Some(2) {
        return Err(Unsupported("expected a V2 SaverDef"));
    }
    file.zip(restore).ok_or(Invalid(
        "SaverDef does not name filename and restore operation",
    ))
}

fn graph_node(reference: &str) -> Result<&str> {
    match Reference::decode(reference, false)? {
        Reference::Graph(name) => Ok(name),
        _ => unreachable!("GraphDef reference"),
    }
}

fn prove_initializer(model: &Model<'_>) -> Result<()> {
    if model.has_assets {
        return Err(Unsupported(
            "checkpoint-backed TensorFlow profile does not admit assets",
        ));
    }
    let init = model.initializer.ok_or(Unsupported(
        "TensorFlow checkpoint requires a declared no-op initializer",
    ))?;
    let mut wire = Wire::new(init);
    let mut target = None;
    while let Some((tag, value)) = wire.next()? {
        match tag {
            2 => {
                let (label, tensor) = entry(value.bytes()?)?;
                if label != INIT_KEY {
                    return Err(Invalid("unexpected TensorFlow initializer output"));
                }
                let mut wire = Wire::new(tensor.bytes()?);
                let mut name = None;
                while let Some((tag, value)) = wire.next()? {
                    match tag {
                        1 => set(&mut name, text(value)?)?,
                        2 => {
                            if value.varint()? != 0 {
                                return Err(Unsupported(
                                    "TensorFlow initializer output must denote an operation",
                                ));
                            }
                        }
                        3 => {
                            value.bytes()?;
                        }
                        _ => {
                            return Err(Unsupported(
                                "unsupported TensorFlow initializer tensor encoding",
                            ))
                        }
                    }
                }
                set(
                    &mut target,
                    name.ok_or(Invalid("missing TensorFlow initializer operation"))?,
                )?;
            }
            3 if value.bytes()?.is_empty() => {}
            _ => {
                return Err(Unsupported(
                    "expected a TensorFlow initializer with only one operation output",
                ))
            }
        }
    }
    let target = target.ok_or(Invalid("TensorFlow initializer has no operation"))?;
    if target.contains([':', '^']) {
        return Err(Invalid("invalid TensorFlow initializer operation name"));
    }
    for collection in model.initializer_collections.iter().flatten() {
        let mut wire = Wire::new(collection);
        let Some((1, node_list)) = wire.next()? else {
            return Err(Invalid(
                "TensorFlow initializer collection is not a node list",
            ));
        };
        if !wire.is_empty() {
            return Err(Invalid("ambiguous TensorFlow initializer collection"));
        }
        let mut wire = Wire::new(node_list.bytes()?);
        let Some((1, node)) = wire.next()? else {
            return Err(Invalid("TensorFlow initializer collection has no node"));
        };
        if text(node)? != target || !wire.is_empty() {
            return Err(Invalid(
                "TensorFlow initializer collection disagrees with signature",
            ));
        }
    }
    let node = model.graph.nodes.get(target)?;
    node.check_attributes(&[])?;
    if node.op != "NoOp" || !node.inputs.is_empty() {
        return Err(Unsupported(
            "TensorFlow initializer must be a dependency-free NoOp",
        ));
    }
    Ok(())
}

fn handle(node: Node<'_>) -> Result<Handle<'_>> {
    node.check_attributes(&[
        "dtype",
        "shape",
        "container",
        "shared_name",
        "debug_name",
        "allowed_devices",
    ])?;
    if node.op != "VarHandleOp"
        || !node.inputs.is_empty()
        || node
            .device
            .is_some_and(|device| !matches!(device, "" | "CPU:0" | "/device:CPU:0"))
        || node
            .attribute("container", 2)?
            .map(WireValue::bytes)
            .transpose()?
            .is_some_and(|value| !value.is_empty())
        || node
            .attribute("allowed_devices", 1)?
            .map(WireValue::bytes)
            .transpose()?
            .is_some_and(|value| !value.is_empty())
    {
        return Err(Unsupported(
            "TensorFlow saver requires simple local VarHandleOp captures",
        ));
    }
    let shared_name = text(node.attribute("shared_name", 2)?.ok_or(Unsupported(
        "TensorFlow resource has no explicit shared name",
    ))?)?;
    let DType::Real(dtype) = node.dtype("dtype")? else {
        return Err(Unsupported(
            "TensorFlow checkpoint variables require real single or double dtype",
        ));
    };
    let shape = shape(
        node.attribute("shape", 7)?
            .ok_or(Invalid("TensorFlow resource has no shape"))?
            .bytes()?,
    )?
    .into_iter()
    .map(|extent| {
        extent.filter(|&n| n > 0).ok_or(Unsupported(
            "TensorFlow resource needs a fixed nonempty shape",
        ))
    })
    .collect::<Result<Vec<_>>>()?;
    Ok(Handle {
        node: node.name,
        shared_name,
        dtype,
        shape,
    })
}

struct RestoreProof<'a, 'body> {
    prefix: &'a str,
    body: &'body Function<'a>,
    args: BTreeMap<&'a str, Handle<'a>>,
    active: BTreeSet<&'a str>,
    visited: BTreeSet<&'a str>,
    outputs: BTreeMap<&'a str, Vec<(&'a str, DType)>>,
    keys: BTreeSet<&'a str>,
    bindings: Bindings<'a>,
    numeric_restore: Option<&'a str>,
}

impl<'a> RestoreProof<'a, '_> {
    fn finish(&mut self) -> Result<()> {
        let body = self.body;
        let mut port = body.tail;
        for _ in 0..MAX_IDENTITY_DEPTH {
            match Reference::decode(port, true)? {
                Reference::Argument(name) if name == self.prefix => {
                    for &control in &body.controls {
                        self.control(control, 0)?;
                    }
                    let assigned = self
                        .outputs
                        .values()
                        .flatten()
                        .filter(|(_, dtype)| matches!(dtype, DType::Real(_)))
                        .count();
                    if self.args.is_empty() && assigned == self.bindings.len() && assigned != 0 {
                        return Ok(());
                    }
                    return Err(Invalid(
                        "TensorFlow saver does not uniquely assign every captured resource",
                    ));
                }
                Reference::Result {
                    producer,
                    output: "output",
                } => {
                    let node = self.body.nodes.get(producer)?;
                    port = self.identity(node, DType::String, 0)?;
                }
                _ => {
                    return Err(Unsupported(
                        "TensorFlow saver result must forward its filename argument",
                    ))
                }
            }
        }
        Err(Unsupported(
            "TensorFlow saver result chain exceeds its bound",
        ))
    }

    fn identity(&mut self, node: Node<'a>, dtype: DType, depth: usize) -> Result<&'a str> {
        let (data, controls) = node.edges()?;
        let [value] = data else {
            return Err(Invalid("TensorFlow saver Identity has no unique input"));
        };
        node.check_attributes(&["T"])?;
        if node.op != "Identity" || node.dtype("T")? != dtype {
            return Err(Unsupported("unsupported TensorFlow saver value transform"));
        }
        for control in controls {
            self.control(control_name(control)?, depth)?;
        }
        Ok(value)
    }

    fn control(&mut self, name: &'a str, depth: usize) -> Result<()> {
        if self.visited.contains(name) {
            return Ok(());
        }
        if depth >= MAX_RESTORE_DEPTH || self.visited.len() + self.active.len() >= MAX_RESTORE_NODES
        {
            return Err(Unsupported(
                "TensorFlow saver control closure exceeds its bound",
            ));
        }
        if !self.active.insert(name) {
            return Err(Invalid("cycle in TensorFlow saver controls"));
        }
        let node = self.body.nodes.get(name)?;
        let (data, controls) = node.edges()?;
        for control in controls {
            self.control(control_name(control)?, depth + 1)?;
        }
        match (node.op, data) {
            ("NoOp", []) => node.check_attributes(&[])?,
            ("RestoreV2", [prefix, names, slices]) => {
                node.check_attributes(&["dtypes"])?;
                if Reference::decode(prefix, true)? != Reference::Argument(self.prefix) {
                    return Err(Unsupported(
                        "RestoreV2 must use the bound filename argument directly",
                    ));
                }
                let names = self.string_list(names)?;
                let slices = self.string_list(slices)?;
                let types = node.types("dtypes")?;
                if names.len() != types.len() || slices.len() != types.len() {
                    return Err(Invalid("RestoreV2 metadata vectors disagree"));
                }
                if slices.iter().any(|value| !value.is_empty()) {
                    return Err(Unsupported("RestoreV2 tensor slices are unsupported"));
                }
                if types.iter().any(|dtype| matches!(dtype, DType::Real(_)))
                    && self.numeric_restore.replace(name).is_some()
                {
                    return Err(Unsupported(
                        "multiple numeric RestoreV2 operations are unsupported",
                    ));
                }
                let mut values = Vec::new();
                for (key, dtype) in names.into_iter().zip(types) {
                    let key = text(WireValue::Bytes(key))?;
                    if !matches!(dtype, DType::Real(_))
                        && (key != METADATA_KEY || dtype != DType::String)
                    {
                        return Err(Unsupported(
                            "nonreal RestoreV2 payload is outside this profile",
                        ));
                    }
                    if !self.keys.insert(key) {
                        return Err(Invalid("duplicate RestoreV2 checkpoint key"));
                    }
                    values.push((key, dtype));
                }
                self.outputs.insert(name, values);
            }
            ("AssignVariableOp", [target, value]) => {
                node.check_attributes(&["dtype", "validate_shape"])?;
                node.attribute("validate_shape", 5)?
                    .map(boolean)
                    .transpose()?;
                let Reference::Argument(target) = Reference::decode(target, true)? else {
                    return Err(Unsupported(
                        "TensorFlow saver must assign directly to a captured resource",
                    ));
                };
                let handle = self.args.remove(target).ok_or(Invalid(
                    "TensorFlow saver target is missing or assigned twice",
                ))?;
                if node.dtype("dtype")? != DType::Real(handle.dtype) {
                    return Err(Invalid(
                        "TensorFlow saver assignment dtype disagrees with its resource",
                    ));
                }
                let key = self.assignment_source(value, handle.dtype, depth + 1)?;
                if self.bindings.values().any(|existing| existing.key == key) {
                    return Err(Unsupported(
                        "one TensorFlow checkpoint tensor cannot bind multiple resources",
                    ));
                }
                self.bindings.insert(
                    handle.node,
                    Rc::new(Resource {
                        key,
                        dtype: handle.dtype,
                        shape: handle.shape,
                    }),
                );
            }
            _ => {
                return Err(Unsupported(
                    "unsupported operation in TensorFlow saver control closure",
                ))
            }
        }
        self.active.remove(name);
        self.visited.insert(name);
        Ok(())
    }

    fn assignment_source(
        &mut self,
        mut port: &'a str,
        dtype: Float,
        depth: usize,
    ) -> Result<&'a str> {
        for _ in 0..MAX_IDENTITY_DEPTH {
            let (name, output, index) = named_result(port)?;
            match (output, index) {
                ("output", 0) => {
                    port = self.identity(self.body.nodes.get(name)?, DType::Real(dtype), depth)?
                }
                ("tensors", index) => {
                    self.control(name, depth)?;
                    let &(key, stored) = self
                        .outputs
                        .get(name)
                        .and_then(|values| values.get(index))
                        .ok_or(Invalid(
                            "TensorFlow assignment has no matching RestoreV2 result",
                        ))?;
                    if stored != DType::Real(dtype) {
                        return Err(Invalid(
                            "RestoreV2 result dtype disagrees with the resource",
                        ));
                    }
                    return Ok(key);
                }
                _ => {
                    return Err(Unsupported(
                        "TensorFlow saver assignment source is not a RestoreV2 result",
                    ))
                }
            }
        }
        Err(Unsupported(
            "TensorFlow saver assignment chain exceeds its bound",
        ))
    }

    fn string_list(&self, port: &str) -> Result<Vec<&'a [u8]>> {
        let (name, "output", 0) = named_result(port)? else {
            return Err(Unsupported("RestoreV2 requires constant string metadata"));
        };
        let node = self.body.nodes.get(name)?;
        node.check_attributes(&["dtype", "value"])?;
        if node.op != "Const" || !node.inputs.is_empty() || node.dtype("dtype")? != DType::String {
            return Err(Unsupported("RestoreV2 requires constant string metadata"));
        }
        let mut wire = Wire::new(
            node.attribute("value", 8)?
                .ok_or(Invalid("RestoreV2 metadata has no TensorProto"))?
                .bytes()?,
        );
        let (mut dtype, mut dims, mut version) = (None, None, None);
        let mut strings = Vec::new();
        while let Some((tag, value)) = wire.next()? {
            match tag {
                1 => set(&mut dtype, DType::decode(value)?)?,
                2 => set(&mut dims, shape(value.bytes()?)?)?,
                3 => set(&mut version, value.varint()?)?,
                8 if strings.len() < MAX_KEYS => strings.push(value.bytes()?),
                _ => {
                    return Err(Unsupported(
                        "unsupported RestoreV2 string TensorProto encoding",
                    ))
                }
            }
        }
        let dims = dims.ok_or(Invalid("RestoreV2 string tensor has no shape"))?;
        let [Some(count)] = dims.as_slice() else {
            return Err(Invalid("RestoreV2 metadata must be a vector"));
        };
        if dtype != Some(DType::String)
            || version.unwrap_or(0) != 0
            || *count > MAX_KEYS
            || strings.len() > *count
        {
            return Err(Invalid("RestoreV2 string tensor extent or class disagrees"));
        }
        // Version-zero TensorProto repeats the last string, or empty.
        let fill = strings.last().copied().unwrap_or_default();
        strings.resize(*count, fill);
        Ok(strings)
    }
}

fn named_result(port: &str) -> Result<(&str, &str, usize)> {
    let mut fields = port.split(':');
    let (Some(name), Some(result), Some(index), None) =
        (fields.next(), fields.next(), fields.next(), fields.next())
    else {
        return Err(Invalid(
            "TensorFlow saver requires a named result and index",
        ));
    };
    let parsed = index
        .parse::<usize>()
        .ok()
        .filter(|&n| n < MAX_KEYS && n.to_string() == index)
        .ok_or(Invalid("invalid TensorFlow saver result index"))?;
    if name.is_empty() || result.is_empty() || name.starts_with('^') {
        return Err(Invalid("invalid TensorFlow saver producer name"));
    }
    Ok((name, result, parsed))
}
