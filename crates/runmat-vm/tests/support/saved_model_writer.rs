//! A TensorFlow 2 SavedModel writer for doc-example fixtures, and a stored
//! (uncompressed) zip writer for the folder archives the doc pages unzip.
//!
//! The writer emits the field numbers and wire types of TensorFlow's public
//! protos (SavedModel, MetaGraphDef, GraphDef, FunctionDef, SignatureDef,
//! TensorProto) with frozen single-precision constants.

fn varint(mut value: u64, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push((value as u8 & 0x7f) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn integer(out: &mut Vec<u8>, field: u64, value: u64) {
    varint(field << 3, out);
    varint(value, out);
}

fn bytes(out: &mut Vec<u8>, field: u64, value: impl AsRef<[u8]>) {
    let value = value.as_ref();
    varint((field << 3) | 2, out);
    varint(value.len() as u64, out);
    out.extend_from_slice(value);
}

fn map(out: &mut Vec<u8>, field: u64, key: &str, value: impl AsRef<[u8]>) {
    let mut entry = Vec::new();
    bytes(&mut entry, 1, key);
    bytes(&mut entry, 2, value);
    bytes(out, field, entry);
}

fn shape(out: &mut Vec<u8>, field: u64, dims: &[i64]) {
    let mut labels = Vec::new();
    for &dim in dims {
        let mut entry = Vec::new();
        integer(&mut entry, 1, dim as u64);
        bytes(&mut labels, 2, entry);
    }
    bytes(out, field, labels);
}

const DT_FLOAT: u64 = 1;
const DT_INT32: u64 = 3;

fn type_attr(out: &mut Vec<u8>, name: &str, dtype: u64) {
    let mut attr = Vec::new();
    integer(&mut attr, 6, dtype);
    map(out, 5, name, attr);
}

fn text_attr(out: &mut Vec<u8>, name: &str, value: &str) {
    let mut attr = Vec::new();
    bytes(&mut attr, 2, value);
    map(out, 5, name, attr);
}

fn ints_attr(out: &mut Vec<u8>, name: &str, values: &[u8]) {
    let mut list = Vec::new();
    bytes(&mut list, 3, values);
    let mut attr = Vec::new();
    bytes(&mut attr, 1, list);
    map(out, 5, name, attr);
}

/// One NodeDef.
pub fn node(name: &str, op: &str, inputs: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    bytes(&mut out, 1, name);
    bytes(&mut out, 2, op);
    for input in inputs {
        bytes(&mut out, 3, *input);
    }
    out
}

/// A NodeDef with `T = DT_FLOAT`.
pub fn op(name: &str, kind: &str, inputs: &[&str]) -> Vec<u8> {
    let mut out = node(name, kind, inputs);
    type_attr(&mut out, "T", DT_FLOAT);
    out
}

/// A single-precision Const with row-major `tensor_content`.
pub fn constant(name: &str, dims: &[i64], values: &[f32]) -> Vec<u8> {
    let mut out = node(name, "Const", &[]);
    type_attr(&mut out, "dtype", DT_FLOAT);
    let mut tensor = Vec::new();
    integer(&mut tensor, 1, DT_FLOAT);
    shape(&mut tensor, 2, dims);
    let words = values
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    bytes(&mut tensor, 4, words);
    let mut attr = Vec::new();
    bytes(&mut attr, 8, tensor);
    map(&mut out, 5, "value", attr);
    out
}

/// An int32 Const holding `values` (a Reshape target or a ConcatV2 axis).
pub fn int_constant(name: &str, dims: &[i64], values: &[i32]) -> Vec<u8> {
    let mut out = node(name, "Const", &[]);
    type_attr(&mut out, "dtype", DT_INT32);
    let mut tensor = Vec::new();
    integer(&mut tensor, 1, DT_INT32);
    shape(&mut tensor, 2, dims);
    for &value in values {
        integer(&mut tensor, 7, value as i64 as u64);
    }
    let mut attr = Vec::new();
    bytes(&mut attr, 8, tensor);
    map(&mut out, 5, "value", attr);
    out
}

/// Conv2D, NHWC, unit strides.
pub fn conv2d(name: &str, input: &str, filter: &str, padding: &str) -> Vec<u8> {
    let mut out = op(name, "Conv2D", &[input, filter]);
    ints_attr(&mut out, "strides", &[1, 1, 1, 1]);
    text_attr(&mut out, "padding", padding);
    text_attr(&mut out, "data_format", "NHWC");
    out
}

pub fn bias_add(name: &str, input: &str, bias: &str) -> Vec<u8> {
    let mut out = op(name, "BiasAdd", &[input, bias]);
    text_attr(&mut out, "data_format", "NHWC");
    out
}

/// MaxPool with a square `size` window and stride.
pub fn max_pool(name: &str, input: &str, size: u8, padding: &str) -> Vec<u8> {
    let mut out = op(name, "MaxPool", &[input]);
    ints_attr(&mut out, "ksize", &[1, size, size, 1]);
    ints_attr(&mut out, "strides", &[1, size, size, 1]);
    text_attr(&mut out, "padding", padding);
    text_attr(&mut out, "data_format", "NHWC");
    out
}

pub fn reshape(name: &str, input: &str, target: &str) -> Vec<u8> {
    let mut out = op(name, "Reshape", &[input, target]);
    type_attr(&mut out, "Tshape", DT_INT32);
    out
}

pub fn concat(name: &str, inputs: &[&str], axis: &str) -> Vec<u8> {
    let mut operands = inputs.to_vec();
    operands.push(axis);
    let mut out = op(name, "ConcatV2", &operands);
    type_attr(&mut out, "Tidx", DT_INT32);
    let mut count = Vec::new();
    integer(&mut count, 3, inputs.len() as u64);
    map(&mut out, 5, "N", count);
    out
}

fn call(name: &str, input: &str, callee: &str) -> Vec<u8> {
    let mut out = node(name, "PartitionedCall", &[input]);
    let mut function = Vec::new();
    bytes(&mut function, 1, callee);
    let mut attr = Vec::new();
    bytes(&mut attr, 10, function);
    map(&mut out, 5, "f", attr);
    for key in ["Tin", "Tout"] {
        let mut types = Vec::new();
        bytes(&mut types, 6, [DT_FLOAT as u8]);
        let mut attr = Vec::new();
        bytes(&mut attr, 1, types);
        map(&mut out, 5, key, attr);
    }
    out
}

/// A SavedModel whose `serving_default` signature maps the image input
/// `input` ([-1, dims...]) through one traced function to `output`
/// (feature width `classes`). `nodes` is the function body: it reads the
/// argument named `input` and ends at the reference `tail`.
pub fn saved_model(
    input: &str,
    dims: &[i64],
    output: &str,
    classes: i64,
    nodes: &[Vec<u8>],
    tail: &str,
) -> Vec<u8> {
    let placeholder_name = format!("serving_default_{input}");
    let mut graph = Vec::new();
    let mut placeholder = node(&placeholder_name, "Placeholder", &[]);
    type_attr(&mut placeholder, "dtype", DT_FLOAT);
    let mut attr = Vec::new();
    shape(&mut attr, 7, dims);
    map(&mut placeholder, 5, "shape", attr);
    bytes(&mut graph, 1, placeholder);
    let callee = "__inference_signature_wrapper_1";
    bytes(
        &mut graph,
        1,
        call("PartitionedCall", &placeholder_name, callee),
    );
    let mut signature = Vec::new();
    bytes(&mut signature, 1, callee);
    for (field, name) in [(2, input), (3, "identity")] {
        let mut arg = Vec::new();
        bytes(&mut arg, 1, name);
        integer(&mut arg, 3, DT_FLOAT);
        bytes(&mut signature, field, arg);
    }
    let mut function = Vec::new();
    bytes(&mut function, 1, signature);
    for body in nodes {
        bytes(&mut function, 3, body);
    }
    let identity = op("Identity", "Identity", &[tail]);
    bytes(&mut function, 3, identity);
    map(&mut function, 4, "identity", "Identity:output:0");
    let mut library = Vec::new();
    bytes(&mut library, 1, function);
    bytes(&mut graph, 2, library);
    let mut meta = Vec::new();
    let mut info = Vec::new();
    bytes(&mut info, 4, "serve");
    bytes(&mut info, 5, "2.15.0");
    bytes(&mut meta, 1, info);
    bytes(&mut meta, 2, graph);
    let endpoint = |reference: &str, dims: &[i64]| {
        let mut out = Vec::new();
        bytes(&mut out, 1, reference);
        integer(&mut out, 2, DT_FLOAT);
        shape(&mut out, 3, dims);
        out
    };
    let mut signature = Vec::new();
    map(
        &mut signature,
        1,
        input,
        endpoint(&format!("{placeholder_name}:0"), dims),
    );
    map(
        &mut signature,
        2,
        output,
        endpoint("PartitionedCall:0", &[-1, classes]),
    );
    bytes(&mut signature, 3, "tensorflow/serving/predict");
    map(&mut meta, 5, "serving_default", signature);
    let mut model = Vec::new();
    integer(&mut model, 1, 1);
    bytes(&mut model, 2, meta);
    model
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// A zip archive of stored entries. A name ending in `/` is a folder.
pub fn stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let (mut out, mut central) = (Vec::new(), Vec::new());
    for (name, data) in entries {
        let offset = out.len() as u32;
        let crc = crc32(data);
        let size = data.len() as u32;
        let header = |signature: u32, central: bool, out: &mut Vec<u8>| {
            out.extend(signature.to_le_bytes());
            if central {
                out.extend(20u16.to_le_bytes()); // made by
            }
            out.extend(20u16.to_le_bytes()); // version needed
            out.extend(0u16.to_le_bytes()); // flags
            out.extend(0u16.to_le_bytes()); // stored
            out.extend(0u16.to_le_bytes()); // time
            out.extend(0x21u16.to_le_bytes()); // date 1980-01-01
            out.extend(crc.to_le_bytes());
            out.extend(size.to_le_bytes());
            out.extend(size.to_le_bytes());
            out.extend((name.len() as u16).to_le_bytes());
            out.extend(0u16.to_le_bytes()); // extra
            if central {
                out.extend(0u16.to_le_bytes()); // comment
                out.extend(0u16.to_le_bytes()); // disk
                out.extend(0u16.to_le_bytes()); // internal attributes
                let external: u32 = if name.ends_with('/') { 0x10 } else { 0 };
                out.extend(external.to_le_bytes());
                out.extend(offset.to_le_bytes());
            }
            out.extend(name.as_bytes());
        };
        header(0x0403_4b50, false, &mut out);
        out.extend_from_slice(data);
        header(0x0201_4b50, true, &mut central);
    }
    let (start, length) = (out.len() as u32, central.len() as u32);
    out.extend(central);
    out.extend(0x0605_4b50u32.to_le_bytes());
    out.extend([0u8; 4]);
    out.extend((entries.len() as u16).to_le_bytes());
    out.extend((entries.len() as u16).to_le_bytes());
    out.extend(length.to_le_bytes());
    out.extend(start.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    out
}
