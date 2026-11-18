//! Borrowed index and typed messages for the TensorFlow 2 serving graph.
use std::{collections::BTreeMap, str};

use super::super::protobuf::{ReadError, Wire, WireValue};
use ReadError::{Invalid, Unsupported};

type Result<T> = std::result::Result<T, ReadError>;
type Fields<'a> = BTreeMap<&'a str, &'a [u8]>;

pub(super) const MAX_FILE: usize = 32 * 1024 * 1024;
const MAX_META_GRAPHS: usize = 8;
const MAX_SIGNATURES: usize = 64;
const MAX_NODES: usize = 8192;
const MAX_FUNCTIONS: usize = 512;
const MAX_NODE_INPUTS: usize = 128;
const MAX_ATTRIBUTES: usize = 128;
pub(super) const MAX_AXIS: usize = 1_000_000;
const MAX_RANK: usize = 8;
const MAX_NAME: usize = 512;

pub(super) fn text(value: WireValue<'_>) -> Result<&str> {
    let bytes = value.bytes()?;
    if bytes.is_empty() || bytes.len() > MAX_NAME {
        return Err(Invalid("TensorFlow name is empty or exceeds its bound"));
    }
    let text = str::from_utf8(bytes).map_err(|_| Invalid("non-UTF-8 TensorFlow name"))?;
    if text.chars().any(char::is_control) {
        return Err(Invalid("control character in TensorFlow name"));
    }
    Ok(text)
}

pub(super) fn set<T>(slot: &mut Option<T>, value: T) -> Result<()> {
    if slot.replace(value).is_some() {
        return Err(Invalid("duplicate scalar field in TensorFlow metadata"));
    }
    Ok(())
}

fn push<T>(out: &mut Vec<T>, item: T, limit: usize) -> Result<()> {
    if out.len() == limit {
        return Err(Invalid("TensorFlow repeated field exceeds its bound"));
    }
    out.push(item);
    Ok(())
}

fn index<'a>(entries: &mut Fields<'a>, key: &'a str, body: &'a [u8], limit: usize) -> Result<()> {
    if entries.len() == limit {
        return Err(Invalid("TensorFlow map exceeds its bound"));
    }
    if entries.insert(key, body).is_some() {
        return Err(Invalid("duplicate TensorFlow map, function or node name"));
    }
    Ok(())
}

pub(super) fn entry(bytes: &[u8]) -> Result<(&str, WireValue<'_>)> {
    let (mut key, mut member) = (None, None);
    let mut wire = Wire::new(bytes);
    while let Some((tag, value)) = wire.next()? {
        match tag {
            1 => set(&mut key, text(value)?)?,
            2 => set(&mut member, value)?,
            _ => return Err(Invalid("unexpected field in TensorFlow map entry")),
        }
    }
    key.zip(member)
        .ok_or(Invalid("incomplete TensorFlow map entry"))
}

fn definition_name(bytes: &[u8]) -> Result<&str> {
    let mut name = None;
    let mut wire = Wire::new(bytes);
    while let Some((tag, value)) = wire.next()? {
        if tag == 1 {
            set(&mut name, text(value)?)?;
        }
    }
    name.ok_or(Invalid("TensorFlow definition has no name"))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Float {
    Single,
    Double,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DType {
    Real(Float),
    String,
    Resource,
}

impl DType {
    pub(super) fn decode(value: WireValue<'_>) -> Result<Self> {
        match value.varint()? {
            1 => Ok(Self::Real(Float::Single)),
            2 => Ok(Self::Real(Float::Double)),
            7 => Ok(Self::String),
            20 => Ok(Self::Resource),
            _ => Err(Unsupported(
                "unsupported TensorFlow tensor or resource element type",
            )),
        }
    }
}

impl Float {
    pub(super) fn decode(value: WireValue<'_>) -> Result<Self> {
        match value.varint()? {
            1 => Ok(Self::Single), // DT_FLOAT
            2 => Ok(Self::Double), // DT_DOUBLE
            _ => Err(Unsupported(
                "expected real float or double TensorFlow tensors",
            )),
        }
    }

    pub(super) const fn width(self) -> usize {
        match self {
            Self::Single => 4,
            Self::Double => 8,
        }
    }
}

/// TensorShapeProto writes signed int64 dimension values; -1 is unknown.
pub(super) fn shape(bytes: &[u8]) -> Result<Vec<Option<usize>>> {
    let mut dims = Vec::new();
    let mut unknown_rank = None;
    let mut wire = Wire::new(bytes);
    while let Some((tag, value)) = wire.next()? {
        match tag {
            2 => {
                let mut dim = Wire::new(value.bytes()?);
                let mut size = None;
                while let Some((tag, value)) = dim.next()? {
                    if tag == 1 {
                        set(&mut size, value.varint()? as i64)?;
                    }
                }
                let extent = match size.unwrap_or_default() {
                    -1 => None,
                    size if size >= 0 && size <= MAX_AXIS as i64 => Some(size as usize),
                    _ => return Err(Invalid("TensorFlow dimension exceeds its bound")),
                };
                push(&mut dims, extent, MAX_RANK)?;
            }
            3 => set(&mut unknown_rank, boolean(value)?)?,
            _ => {}
        }
    }
    if unknown_rank == Some(true) {
        return Err(Unsupported("unknown TensorFlow tensor rank"));
    }
    Ok(dims)
}

pub(super) fn boolean(value: WireValue<'_>) -> Result<bool> {
    match value.varint()? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(Invalid("non-boolean TensorFlow field value")),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum EndpointShape {
    Feature(usize),
    Image([Option<usize>; 3]),
}

impl EndpointShape {
    pub(super) fn decode(dims: &[Option<usize>]) -> Result<Self> {
        match dims {
            [None, Some(features)] if *features > 0 => Ok(Self::Feature(*features)),
            [None, h, w, c] if ![*h, *w, *c].contains(&Some(0)) => Ok(Self::Image([*h, *w, *c])),
            _ => Err(Unsupported(
                "expected dynamic-batch TensorFlow feature or NHWC image endpoints with positive known extents",
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Endpoint<'a> {
    pub key: &'a str,
    pub reference: &'a str,
    pub dtype: Float,
    pub shape: EndpointShape,
}

impl<'a> Endpoint<'a> {
    fn decode(key: &'a str, bytes: &'a [u8]) -> Result<Self> {
        let (mut reference, mut dtype, mut dims) = (None, None, None);
        let mut wire = Wire::new(bytes);
        while let Some((tag, value)) = wire.next()? {
            match tag {
                1 => set(&mut reference, text(value)?)?,
                2 => set(&mut dtype, Float::decode(value)?)?,
                3 => set(&mut dims, shape(value.bytes()?)?)?,
                4 | 5 => {
                    return Err(Unsupported(
                        "sparse and composite endpoints are unsupported",
                    ))
                }
                _ => {}
            }
        }
        let dims = dims.ok_or(Invalid("TensorFlow serving endpoint has no shape"))?;
        Ok(Self {
            key,
            reference: reference.ok_or(Invalid("TensorFlow endpoint has no graph reference"))?,
            dtype: dtype.ok_or(Invalid("TensorFlow endpoint has no element type"))?,
            shape: EndpointShape::decode(&dims)?,
        })
    }
}

struct Signature<'a> {
    input: Endpoint<'a>,
    output: Endpoint<'a>,
}

impl<'a> Signature<'a> {
    fn decode(bytes: &'a [u8]) -> Result<Self> {
        let (mut input, mut output, mut method) = (None, None, None);
        let mut wire = Wire::new(bytes);
        while let Some((tag, value)) = wire.next()? {
            match tag {
                1 | 2 => {
                    let target = if tag == 1 { &mut input } else { &mut output };
                    if target.is_some() {
                        return Err(Unsupported("expected one TensorFlow input and result"));
                    }
                    let (key, info) = entry(value.bytes()?)?;
                    *target = Some(Endpoint::decode(key, info.bytes()?)?);
                }
                3 => set(&mut method, text(value)?)?,
                // SignatureDef.defaults provides optional Tensor feeds. This
                // profile accepts only the explicit required input.
                4 => return Err(Unsupported("TensorFlow defaulted input is unsupported")),
                _ => {}
            }
        }
        if method != Some("tensorflow/serving/predict") {
            return Err(Unsupported(
                "saved serving_default is not a prediction signature",
            ));
        }
        Ok(Self {
            input: input.ok_or(Invalid("TensorFlow signature has no input"))?,
            output: output.ok_or(Invalid("TensorFlow signature has no output"))?,
        })
    }
}

pub(super) struct Model<'a> {
    pub input: Endpoint<'a>,
    pub output: Endpoint<'a>,
    pub graph: Graph<'a>,
    pub saver: Option<&'a [u8]>,
    pub initializer: Option<&'a [u8]>,
    pub initializer_collections: [Option<&'a [u8]>; 2],
    pub has_assets: bool,
}

impl<'a> Model<'a> {
    pub(super) fn decode(bytes: &'a [u8]) -> Result<Self> {
        if bytes.is_empty() || bytes.len() > MAX_FILE {
            return Err(Invalid("TensorFlow SavedModel extent is outside its bound"));
        }
        let mut schema = None;
        let mut selected = None;
        let mut meta_count = 0;
        let mut wire = Wire::new(bytes);
        while let Some((tag, value)) = wire.next()? {
            match tag {
                1 => set(&mut schema, value.varint()?)?,
                2 => {
                    meta_count += 1;
                    if meta_count > MAX_META_GRAPHS {
                        return Err(Invalid("too many TensorFlow MetaGraphs"));
                    }
                    let member = value.bytes()?;
                    if is_serving(member)? {
                        set(&mut selected, member)?;
                    }
                }
                _ => {}
            }
        }
        if schema != Some(1) {
            return Err(Unsupported(
                "expected TensorFlow SavedModel schema version 1",
            ));
        }
        Self::serving(selected.ok_or(Unsupported("no unambiguous TF2 'serve' MetaGraph"))?)
    }

    fn serving(bytes: &'a [u8]) -> Result<Self> {
        let mut signatures = BTreeMap::new();
        let mut graph = None;
        let mut saver = None;
        let mut has_assets = false;
        let mut initializer_collections = [None; 2];
        let mut wire = Wire::new(bytes);
        while let Some((tag, value)) = wire.next()? {
            match tag {
                2 => set(&mut graph, value.bytes()?)?,
                3 => set(&mut saver, value.bytes()?)?,
                4 => {
                    let (key, value) = entry(value.bytes()?)?;
                    match key {
                        "saved_model_main_op" => {
                            set(&mut initializer_collections[0], value.bytes()?)?
                        }
                        "legacy_init_op" => set(&mut initializer_collections[1], value.bytes()?)?,
                        _ => {}
                    }
                }
                5 => {
                    let (key, member) = entry(value.bytes()?)?;
                    index(&mut signatures, key, member.bytes()?, MAX_SIGNATURES)?;
                }
                6 => {
                    value.bytes()?;
                    has_assets = true;
                }
                // This importer reads the serving slice only. It does not
                // run initializers, collections, assets or object restores.
                _ => {}
            }
        }
        let signature = Signature::decode(
            signatures
                .get("serving_default")
                .ok_or(Unsupported("no serving_default signature"))?,
        )?;
        Ok(Self {
            input: signature.input,
            output: signature.output,
            graph: Graph::decode(graph.ok_or(Invalid("serving MetaGraph has no GraphDef"))?)?,
            saver,
            initializer: signatures.get("__saved_model_init_op").copied(),
            initializer_collections,
            has_assets,
        })
    }
}

fn is_serving(bytes: &[u8]) -> Result<bool> {
    let mut info = None;
    let mut wire = Wire::new(bytes);
    while let Some((tag, value)) = wire.next()? {
        if tag == 1 {
            set(&mut info, value.bytes()?)?;
        }
    }
    let mut wire = Wire::new(info.ok_or(Invalid("TensorFlow MetaGraph has no metadata"))?);
    let mut tags = Vec::new();
    let mut version = None;
    while let Some((tag, value)) = wire.next()? {
        match tag {
            4 => push(&mut tags, text(value)?, MAX_META_GRAPHS)?,
            5 => set(&mut version, text(value)?)?,
            _ => {}
        }
    }
    if tags != ["serve"] {
        return Ok(false);
    }
    if !version.is_some_and(|value| value.starts_with("2.")) {
        return Err(Unsupported(
            "serving MetaGraph must identify a TensorFlow 2 producer",
        ));
    }
    Ok(true)
}

pub(super) struct Graph<'a> {
    pub nodes: Nodes<'a>,
    functions: Fields<'a>,
}

impl<'a> Graph<'a> {
    pub(super) fn decode(bytes: &'a [u8]) -> Result<Self> {
        let mut result = Self {
            nodes: Nodes::default(),
            functions: BTreeMap::new(),
        };
        let mut library = None;
        let mut wire = Wire::new(bytes);
        while let Some((tag, value)) = wire.next()? {
            match tag {
                1 => result.nodes.insert(value.bytes()?)?,
                2 => set(&mut library, value.bytes()?)?,
                _ => {}
            }
        }
        if let Some(library) = library {
            let mut wire = Wire::new(library);
            while let Some((tag, value)) = wire.next()? {
                if tag == 1 {
                    let body = value.bytes()?;
                    let signature = Function::signature(body)?;
                    index(
                        &mut result.functions,
                        definition_name(signature)?,
                        body,
                        MAX_FUNCTIONS,
                    )?;
                }
            }
        }
        Ok(result)
    }

    pub(super) fn function(&self, key: &str, quote: &mut usize) -> Result<Function<'a>> {
        let bytes = self
            .functions
            .get(key)
            .ok_or(Invalid("TensorFlow call references a missing function"))?;
        *quote = quote.checked_sub(bytes.len()).ok_or(Invalid(
            "TensorFlow function expansion exceeds the admitted byte limit",
        ))?;
        Function::decode(bytes)
    }
}

#[derive(Default)]
pub(super) struct Nodes<'a>(Fields<'a>);

impl<'a> Nodes<'a> {
    fn insert(&mut self, body: &'a [u8]) -> Result<()> {
        index(&mut self.0, definition_name(body)?, body, MAX_NODES)
    }

    pub(super) fn get(&self, name: &str) -> Result<Node<'a>> {
        Node::decode(
            self.0
                .get(name)
                .ok_or(Invalid("TensorFlow edge references a missing producer"))?,
        )
    }
}

pub(super) struct Node<'a> {
    pub name: &'a str,
    pub op: &'a str,
    pub inputs: Vec<&'a str>,
    pub device: Option<&'a str>,
    attrs: Fields<'a>,
}

/// GraphDef uses `node[:0]`. FunctionDef uses either an argument or
/// `node:output_arg_name:0` for an operation's named result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Reference<'a> {
    Graph(&'a str),
    Argument(&'a str),
    Result { producer: &'a str, output: &'a str },
}

impl<'a> Reference<'a> {
    pub(super) fn decode(text: &'a str, in_function: bool) -> Result<Self> {
        if text.starts_with('^') {
            return Err(Unsupported(
                "control dependency in TensorFlow serving computation",
            ));
        }
        let mut parts = text.split(':');
        let name = parts
            .next()
            .filter(|part| !part.is_empty())
            .ok_or(Invalid("empty TensorFlow producer name"))?;
        let result = match (in_function, parts.next(), parts.next()) {
            (false, None | Some("0"), None) => Self::Graph(name),
            (true, None | Some("0"), None) => Self::Argument(name),
            (true, Some(port), Some("0")) if !port.is_empty() => Self::Result {
                producer: name,
                output: port,
            },
            _ => {
                return Err(Unsupported(
                    "TensorFlow tensor reference is not a single result",
                ))
            }
        };
        if parts.next().is_some() {
            return Err(Invalid(
                "unexpected component in TensorFlow tensor reference",
            ));
        }
        Ok(result)
    }
}

impl<'a> Node<'a> {
    fn decode(bytes: &'a [u8]) -> Result<Self> {
        let (mut name, mut op, mut device) = (None, None, None);
        let mut inputs = Vec::new();
        let mut attrs = BTreeMap::new();
        let mut wire = Wire::new(bytes);
        while let Some((tag, value)) = wire.next()? {
            match tag {
                1 => set(&mut name, text(value)?)?,
                2 => set(&mut op, text(value)?)?,
                3 => push(&mut inputs, text(value)?, MAX_NODE_INPUTS)?,
                4 => {
                    let bytes = value.bytes()?;
                    set(
                        &mut device,
                        if bytes.is_empty() { "" } else { text(value)? },
                    )?;
                }
                5 => {
                    let (key, member) = entry(value.bytes()?)?;
                    index(&mut attrs, key, member.bytes()?, MAX_ATTRIBUTES)?;
                }
                _ => {}
            }
        }
        Ok(Self {
            name: name.ok_or(Invalid("TensorFlow node has no name"))?,
            op: op.ok_or(Invalid("TensorFlow node has no operator"))?,
            inputs,
            device,
            attrs,
        })
    }

    pub(super) fn attribute(&self, key: &str, tag: u64) -> Result<Option<WireValue<'a>>> {
        let Some(bytes) = self.attrs.get(key) else {
            return Ok(None);
        };
        let mut wire = Wire::new(bytes);
        let result = match wire.next()? {
            Some((field, value)) if field == tag => value,
            _ => return Err(Invalid("unexpected TensorFlow AttrValue kind")),
        };
        if !wire.is_empty() {
            return Err(Invalid("TensorFlow AttrValue has more than one value"));
        }
        Ok(Some(result))
    }

    pub(super) fn callee(&self) -> Result<&'a str> {
        let bytes = self
            .attribute("f", 10)?
            .ok_or(Invalid("TensorFlow call has no callee"))?
            .bytes()?;
        let mut wire = Wire::new(bytes);
        let mut name = None;
        while let Some((tag, value)) = wire.next()? {
            match tag {
                1 => set(&mut name, text(value)?)?,
                2 => return Err(Unsupported("polymorphic TensorFlow call is unsupported")),
                _ => {}
            }
        }
        name.ok_or(Invalid("TensorFlow call has no callee name"))
    }

    pub(super) fn check_attributes(&self, supported: &[&str]) -> Result<()> {
        if self
            .attrs
            .keys()
            .any(|name| !name.starts_with('_') && !supported.contains(name))
        {
            return Err(Unsupported(
                "unsupported attribute on TensorFlow serving operator",
            ));
        }
        Ok(())
    }

    pub(super) fn dtype(&self, key: &str) -> Result<DType> {
        DType::decode(
            self.attribute(key, 6)?
                .ok_or(Invalid("TensorFlow operator lacks a dtype"))?,
        )
    }

    pub(super) fn types(&self, key: &str) -> Result<Vec<DType>> {
        let bytes = self
            .attribute(key, 1)?
            .ok_or(Invalid("TensorFlow call lacks a type list"))?
            .bytes()?;
        let mut wire = Wire::new(bytes);
        let mut types = Vec::new();
        while let Some((tag, value)) = wire.next()? {
            if tag != 6 {
                return Err(Invalid("unexpected item in TensorFlow dtype list"));
            }
            if let WireValue::Bytes(packed) = value {
                let mut packed = Wire::new(packed);
                while !packed.is_empty() {
                    let dtype = DType::decode(WireValue::Varint(packed.varint()?))?;
                    push(&mut types, dtype, MAX_NODE_INPUTS)?;
                }
            } else {
                push(&mut types, DType::decode(value)?, MAX_NODE_INPUTS)?;
            }
        }
        Ok(types)
    }

    pub(super) fn integers(&self, key: &str) -> Result<Option<Vec<i64>>> {
        let Some(list) = self.attribute(key, 1)? else {
            return Ok(None);
        };
        let mut wire = Wire::new(list.bytes()?);
        let mut items = Vec::new();
        while let Some((tag, value)) = wire.next()? {
            if tag != 3 {
                return Err(Invalid("unexpected item in TensorFlow integer list"));
            }
            if let WireValue::Bytes(packed) = value {
                let mut packed = Wire::new(packed);
                while !packed.is_empty() {
                    push(&mut items, packed.varint()? as i64, 8)?;
                }
            } else {
                push(&mut items, value.varint()? as i64, 8)?;
            }
        }
        Ok(Some(items))
    }

    pub(super) fn edges(&self) -> Result<(&[&'a str], &[&'a str])> {
        let split = self
            .inputs
            .iter()
            .position(|input| input.starts_with('^'))
            .unwrap_or(self.inputs.len());
        let (data, controls) = self.inputs.split_at(split);
        for control in controls {
            control_name(control)?;
        }
        Ok((data, controls))
    }

    pub(super) fn check_call(&self) -> Result<()> {
        self.check_attributes(&[
            "Tin",
            "Tout",
            "f",
            "config",
            "config_proto",
            "executor_type",
        ])?;
        // Runtime hints are neither deserialized nor handed to an executor.
        for key in ["config", "config_proto"] {
            if self
                .attribute(key, 2)?
                .map(WireValue::bytes)
                .transpose()?
                .is_some_and(|value| value.len() > 64 * 1024)
            {
                return Err(Invalid(
                    "TensorFlow execution metadata exceeds its byte limit",
                ));
            }
        }
        if self
            .attribute("executor_type", 2)?
            .map(WireValue::bytes)
            .transpose()?
            .is_some_and(|value| !value.is_empty())
        {
            return Err(Unsupported("custom TensorFlow executor type"));
        }
        Ok(())
    }
}

pub(super) fn control_name(reference: &str) -> Result<&str> {
    reference
        .strip_prefix('^')
        .filter(|name| !name.is_empty() && !name.contains([':', '^']))
        .ok_or(Invalid("invalid TensorFlow control dependency"))
}

pub(super) struct Function<'a> {
    pub inputs: Vec<Argument<'a>>,
    pub output: Argument<'a>,
    pub tail: &'a str,
    pub nodes: Nodes<'a>,
    pub stateful: bool,
    pub controls: Vec<&'a str>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Argument<'a> {
    pub name: &'a str,
    pub dtype: DType,
}

impl<'a> Argument<'a> {
    fn decode(bytes: &'a [u8]) -> Result<Self> {
        let (mut name, mut dtype) = (None, None);
        let mut wire = Wire::new(bytes);
        while let Some((tag, value)) = wire.next()? {
            match tag {
                1 => set(&mut name, text(value)?)?,
                3 => set(&mut dtype, DType::decode(value)?)?,
                4 | 5 | 6 => return Err(Unsupported("polymorphic or list TensorFlow argument")),
                16 if boolean(value)? => return Err(Unsupported("TensorFlow reference argument")),
                _ => {}
            }
        }
        Ok(Self {
            name: name.ok_or(Invalid("TensorFlow argument lacks name"))?,
            dtype: dtype.ok_or(Invalid("TensorFlow argument lacks a concrete dtype"))?,
        })
    }
}

impl<'a> Function<'a> {
    fn signature(bytes: &'a [u8]) -> Result<&'a [u8]> {
        let mut signature = None;
        let mut wire = Wire::new(bytes);
        while let Some((tag, value)) = wire.next()? {
            if tag == 1 {
                set(&mut signature, value.bytes()?)?;
            }
        }
        signature.ok_or(Invalid("TensorFlow function lacks a signature"))
    }

    fn decode(bytes: &'a [u8]) -> Result<Self> {
        let mut args = Vec::new();
        let mut output = None;
        let mut stateful = None;
        let mut control_outputs = std::collections::BTreeSet::new();
        let mut wire = Wire::new(Self::signature(bytes)?);
        while let Some((tag, value)) = wire.next()? {
            match tag {
                2 => {
                    let arg = Argument::decode(value.bytes()?)?;
                    if args
                        .iter()
                        .any(|existing: &Argument<'_>| existing.name == arg.name)
                    {
                        return Err(Invalid("duplicate TensorFlow argument name"));
                    }
                    push(&mut args, arg, MAX_NODE_INPUTS)?;
                }
                3 if output.is_none() => set(&mut output, Argument::decode(value.bytes()?)?)?,
                3 => return Err(Unsupported("expected one TensorFlow function result")),
                4 => return Err(Unsupported("TensorFlow generic function attributes")),
                17 => set(&mut stateful, boolean(value)?)?,
                20 => {
                    if control_outputs.len() == MAX_NODE_INPUTS
                        || !control_outputs.insert(text(value)?)
                    {
                        return Err(Invalid(
                            "TensorFlow control output is duplicate or exceeds its bound",
                        ));
                    }
                }
                _ => {}
            }
        }
        let output = output.ok_or(Invalid("TensorFlow function has no result argument"))?;
        let mut nodes = Nodes::default();
        let mut tail = None;
        let mut controls = Vec::new();
        let mut wire = Wire::new(bytes);
        while let Some((tag, value)) = wire.next()? {
            match tag {
                3 => nodes.insert(value.bytes()?)?,
                4 => {
                    let (key, value) = entry(value.bytes()?)?;
                    if key != output.name {
                        return Err(Invalid("TensorFlow function maps an undeclared result"));
                    }
                    set(&mut tail, text(value)?)?;
                }
                6 => {
                    let (label, target) = entry(value.bytes()?)?;
                    if !control_outputs.remove(label) {
                        return Err(Invalid(
                            "undeclared or duplicate TensorFlow function control return",
                        ));
                    }
                    push(&mut controls, text(target)?, MAX_NODE_INPUTS)?;
                }
                _ => {}
            }
        }
        if args.iter().any(|arg| nodes.0.contains_key(arg.name)) {
            return Err(Invalid("TensorFlow arguments and nodes share a name"));
        }
        if !control_outputs.is_empty() {
            return Err(Invalid(
                "TensorFlow function lacks a declared control return",
            ));
        }
        Ok(Self {
            inputs: args,
            output,
            tail: tail.ok_or(Invalid("TensorFlow function output is not wired"))?,
            nodes,
            stateful: stateful.unwrap_or(false),
            controls,
        })
    }
}
