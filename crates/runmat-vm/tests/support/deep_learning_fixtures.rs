//! Model files for the R2026a deep-learning doc examples, authored in Rust.
//!
//! The doc pages use example files that ship only with MATLAB. These files
//! follow the documented structure (layer list, names and sizes) with
//! deterministic weights of our own. The native VM suite and the browser
//! suite write them before running the doc-example scripts.

fn varint(mut value: u64, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push((value as u8 & 0x7f) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn bytes(tag: u64, content: &[u8], out: &mut Vec<u8>) {
    varint((tag << 3) | 2, out);
    varint(content.len() as u64, out);
    out.extend_from_slice(content);
}

/// One Caffe BlobProto with a BlobShape and packed single-precision data.
fn caffe_blob(shape: &[u64], numbers: &[f32]) -> Vec<u8> {
    let mut packed_dims = Vec::new();
    for &extent in shape {
        varint(extent, &mut packed_dims);
    }
    let mut blob_shape = Vec::new();
    bytes(1, &packed_dims, &mut blob_shape);
    let words = numbers
        .iter()
        .flat_map(|number| number.to_le_bytes())
        .collect::<Vec<_>>();
    let mut blob = Vec::new();
    bytes(7, &blob_shape, &mut blob);
    bytes(5, &words, &mut blob);
    blob
}

/// One NetParameter `layer` record (field 100) with its learned blobs.
fn caffe_layer(name: &[u8], kind: &[u8], blobs: &[Vec<u8>]) -> Vec<u8> {
    let mut layer = Vec::new();
    bytes(1, name, &mut layer);
    bytes(2, kind, &mut layer);
    for blob in blobs {
        bytes(7, blob, &mut layer);
    }
    let mut net = Vec::new();
    bytes(100, &layer, &mut net);
    net
}

/// Deterministic weights: a short repeating ramp.
pub fn ramp(count: usize, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|index| ((index % 13) as f32 - 6.0) * scale)
        .collect()
}

/// `digitsnet.prototxt` of the importCaffeLayers/importCaffeNetwork pages:
/// testdata (28×28×1 input), conv1 (20 5×5), relu1, pool1 (2×2 max, stride
/// 2), ip1 (10 outputs), loss (softmax).
pub const DIGITSNET_PROTOTXT: &str = r#"name: "digitsnet"
layer { name: "testdata" type: "Input" top: "data"
  input_param { shape { dim: 1 dim: 1 dim: 28 dim: 28 } } }
layer { name: "conv1" type: "Convolution" bottom: "data" top: "conv1"
  convolution_param { num_output: 20 kernel_size: 5 stride: 1 } }
layer { name: "relu1" type: "ReLU" bottom: "conv1" top: "conv1" }
layer { name: "pool1" type: "Pooling" bottom: "conv1" top: "pool1"
  pooling_param { pool: MAX kernel_size: 2 stride: 2 } }
layer { name: "ip1" type: "InnerProduct" bottom: "pool1" top: "ip1"
  inner_product_param { num_output: 10 } }
layer { name: "loss" type: "Softmax" bottom: "ip1" top: "loss" }
"#;

/// `digits_iter_10000.caffemodel`: the learned conv1 and ip1 blobs.
pub fn digitsnet_caffemodel() -> Vec<u8> {
    let conv = caffe_layer(
        b"conv1",
        b"Convolution",
        &[
            caffe_blob(&[20, 1, 5, 5], &ramp(500, 0.01)),
            caffe_blob(&[20], &ramp(20, 0.001)),
        ],
    );
    let dense = caffe_layer(
        b"ip1",
        b"InnerProduct",
        &[
            caffe_blob(&[10, 2880], &ramp(28_800, 0.001)),
            caffe_blob(&[10], &ramp(10, 0.01)),
        ],
    );
    [conv, dense].concat()
}

/// (file name, contents) of every doc-example model file.
pub fn doc_example_files() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        ("digitsnet.prototxt", DIGITSNET_PROTOTXT.as_bytes().to_vec()),
        ("digits_iter_10000.caffemodel", digitsnet_caffemodel()),
        ("simplenet.onnx", simplenet_onnx()),
    ]
}

fn number(tag: u64, value: u64, out: &mut Vec<u8>) {
    varint(tag << 3, out);
    varint(value, out);
}

fn onnx_ints(key: &str, values: &[u64]) -> Vec<u8> {
    let mut packed = Vec::new();
    for &value in values {
        varint(value, &mut packed);
    }
    let mut attr = Vec::new();
    bytes(1, key.as_bytes(), &mut attr);
    number(20, 7, &mut attr);
    bytes(8, &packed, &mut attr);
    attr
}

fn onnx_int(key: &str, value: u64) -> Vec<u8> {
    let mut attr = Vec::new();
    bytes(1, key.as_bytes(), &mut attr);
    number(20, 2, &mut attr);
    number(3, value, &mut attr);
    attr
}

fn onnx_node(op: &str, name: &str, inputs: &[&str], output: &str, attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for input in inputs {
        bytes(1, input.as_bytes(), &mut out);
    }
    bytes(2, output.as_bytes(), &mut out);
    bytes(3, name.as_bytes(), &mut out);
    bytes(4, op.as_bytes(), &mut out);
    for attr in attrs {
        bytes(5, attr, &mut out);
    }
    out
}

/// A FLOAT TensorProto initializer with raw little-endian data.
fn onnx_tensor(name: &str, dims: &[u64], values: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for &dim in dims {
        number(1, dim, &mut out);
    }
    number(2, 1, &mut out);
    bytes(8, name.as_bytes(), &mut out);
    let raw = values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    bytes(9, &raw, &mut out);
    out
}

/// A FLOAT ValueInfoProto with a symbolic batch dimension.
fn onnx_info(name: &str, extents: &[u64]) -> Vec<u8> {
    let mut shape = Vec::new();
    let mut batch = Vec::new();
    bytes(2, b"batch", &mut batch);
    bytes(1, &batch, &mut shape);
    for &extent in extents {
        let mut dim = Vec::new();
        number(1, extent, &mut dim);
        bytes(1, &dim, &mut shape);
    }
    let mut tensor = Vec::new();
    number(1, 1, &mut tensor);
    bytes(2, &shape, &mut tensor);
    let mut kind = Vec::new();
    bytes(1, &tensor, &mut kind);
    let mut out = Vec::new();
    bytes(1, name.as_bytes(), &mut out);
    bytes(2, &kind, &mut out);
    out
}

/// `simplenet.onnx` of the importONNXNetwork/importONNXLayers pages: a
/// 9-layer image classifier, input 'imageinput' (28×28×1), graph output
/// 'softmax1002'. Layers after import: imageinput, conv, batchnorm, relu,
/// maxpool, flatten, fc, softmax and ClassificationLayer_softmax1002.
pub fn simplenet_onnx() -> Vec<u8> {
    let mut graph = Vec::new();
    bytes(2, b"simplenet", &mut graph);
    let nodes = [
        onnx_node(
            "Conv",
            "conv",
            &["imageinput", "conv_W", "conv_B"],
            "conv_out",
            &[
                onnx_ints("kernel_shape", &[3, 3]),
                onnx_ints("pads", &[1, 1, 1, 1]),
            ],
        ),
        onnx_node(
            "BatchNormalization",
            "batchnorm",
            &["conv_out", "bn_scale", "bn_B", "bn_mean", "bn_var"],
            "bn_out",
            &[],
        ),
        onnx_node("Relu", "relu", &["bn_out"], "relu_out", &[]),
        onnx_node(
            "MaxPool",
            "maxpool",
            &["relu_out"],
            "pool_out",
            &[
                onnx_ints("kernel_shape", &[2, 2]),
                onnx_ints("strides", &[2, 2]),
            ],
        ),
        onnx_node("Flatten", "flatten", &["pool_out"], "flat", &[]),
        onnx_node(
            "Gemm",
            "fc",
            &["flat", "fc_W", "fc_B"],
            "fc_out",
            &[onnx_int("transB", 1)],
        ),
        onnx_node("Softmax", "softmax", &["fc_out"], "softmax1002", &[]),
    ];
    for node in &nodes {
        bytes(1, node, &mut graph);
    }
    let features = 8 * 14 * 14;
    for initializer in [
        onnx_tensor("conv_W", &[8, 1, 3, 3], &ramp(72, 0.05)),
        onnx_tensor("conv_B", &[8], &ramp(8, 0.01)),
        onnx_tensor(
            "bn_scale",
            &[8],
            &[1.0, 0.5, 2.0, 1.5, 1.0, 0.75, 1.25, 1.0],
        ),
        onnx_tensor("bn_B", &[8], &ramp(8, 0.02)),
        onnx_tensor("bn_mean", &[8], &ramp(8, 0.03)),
        onnx_tensor("bn_var", &[8], &[1.0, 2.0, 0.5, 1.5, 1.0, 3.0, 0.25, 1.0]),
        onnx_tensor("fc_W", &[10, features as u64], &ramp(10 * features, 0.001)),
        onnx_tensor("fc_B", &[10], &ramp(10, 0.01)),
    ] {
        bytes(5, &initializer, &mut graph);
    }
    bytes(11, &onnx_info("imageinput", &[1, 28, 28]), &mut graph);
    bytes(12, &onnx_info("softmax1002", &[10]), &mut graph);
    let mut model = Vec::new();
    number(1, 8, &mut model); // IR version 8.
    bytes(7, &graph, &mut model);
    let mut opset = Vec::new();
    number(2, 13, &mut opset);
    bytes(8, &opset, &mut model);
    model
}
