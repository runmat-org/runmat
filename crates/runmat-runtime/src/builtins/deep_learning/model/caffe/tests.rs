use super::*;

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

fn blob_field(shape: &[u64], data_tag: u64, words: &[u8]) -> Vec<u8> {
    let mut packed_dims = Vec::new();
    for &extent in shape {
        varint(extent, &mut packed_dims);
    }
    let mut blob_shape = Vec::new();
    bytes(1, &packed_dims, &mut blob_shape);
    let mut blob = Vec::new();
    bytes(7, &blob_shape, &mut blob);
    bytes(data_tag, words, &mut blob);
    blob
}

fn layer_record(name: &[u8], kind: &[u8], blobs: &[Vec<u8>]) -> Vec<u8> {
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

#[test]
fn caffe_v2_parameter_preflight_preserves_shape_precision_and_source_words() {
    let single = [
        1.25_f32.to_bits().to_le_bytes(),
        (-0.0_f32).to_bits().to_le_bytes(),
    ]
    .concat();
    let double = 1.000_000_000_000_000_2_f64.to_bits().to_le_bytes();
    let encoded = layer_record(
        b"projection",
        b"InnerProduct",
        &[
            blob_field(&[1, 2], 5, &single),
            blob_field(&[1], 8, &double),
        ],
    );
    let plan = checkpoint(&encoded).unwrap();
    let weights = &plan.layers["projection"];
    assert_eq!(weights.kind, "InnerProduct");
    assert_eq!(weights.blobs[0].shape, [1, 2]);
    let Words::Single(weight_bytes) = weights.blobs[0].data else {
        panic!("single precision")
    };
    assert_eq!(weight_bytes, single.as_slice());
    assert!(encoded
        .windows(single.len())
        .any(|span| std::ptr::eq(span.as_ptr(), weight_bytes.as_ptr())));
    assert_eq!(weights.blobs[1].shape, [1]);
    assert_eq!(weights.blobs[1].data, Words::Double(&double));
}

#[test]
fn caffe_v2_parameter_preflight_rejects_ambiguous_or_inconsistent_checkpoints() {
    let zeros = [0; 4];
    for shape in [
        vec![0],
        vec![u64::MAX],
        vec![i64::MAX as u64, i64::MAX as u64],
        vec![1; MAX_BLOB_RANK + 1],
        vec![2],
    ] {
        let encoded = layer_record(
            b"projection",
            b"InnerProduct",
            &[blob_field(&shape, 5, &zeros)],
        );
        assert!(matches!(checkpoint(&encoded), Err(Invalid(_))));
    }
    let mut mixed = blob_field(&[1], 5, &zeros);
    bytes(8, &[0; 8], &mut mixed);
    let encoded = layer_record(b"projection", b"InnerProduct", &[mixed]);
    assert!(matches!(
        checkpoint(&encoded),
        Err(Invalid("duplicate Caffe singular or packed field"))
    ));

    let mut encoded = layer_record(b"projection", b"InnerProduct", &[]);
    let duplicate = encoded.clone();
    encoded.extend_from_slice(&duplicate);
    assert!(matches!(
        checkpoint(&encoded),
        Err(Invalid("duplicate Caffe checkpoint layer name"))
    ));
    encoded.pop();
    assert!(matches!(
        checkpoint(&encoded),
        Err(Invalid("truncated protobuf field"))
    ));

    let mut legacy = Vec::new();
    bytes(2, &[], &mut legacy);
    assert!(matches!(
        checkpoint(&legacy),
        Err(Unsupported("Caffe V1 checkpoint layers are unsupported"))
    ));
}
