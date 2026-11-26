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
    ]
}
