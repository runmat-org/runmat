use super::*;

#[test]
fn accepts_packed_single_initializer_and_rejects_inconsistent_inline_length() {
    // dims [2], FLOAT, name "w", packed float_data [1.0, -2.0].
    let encoded = [
        0x0a, 1, 2, 0x10, 1, 0x42, 1, b'w', 0x22, 8, 0, 0, 128, 63, 0, 0, 0, 192,
    ];
    let (key, tensor) = tensor_proto(&encoded).unwrap();
    assert_eq!(key, Some("w"));
    assert_eq!(tensor.dims, [2]);
    assert_eq!(tensor.data, NumericStorage::F32(vec![1.0, -2.0]));
    let mut wrong_shape = encoded;
    wrong_shape[2] = 3;
    assert!(matches!(tensor_proto(&wrong_shape), Err(Invalid(_))));
}

#[test]
fn refuses_external_locations_and_reports_truncated_model_fields() {
    let external = [0x42, 1, b'w', 0x10, 1, 0x70, 1];
    assert!(matches!(tensor_proto(&external), Err(Unsupported(_))));
    let truncated = [8, 9, 58, 4, 1, 2];
    assert!(matches!(model(&truncated), Err(Invalid(_))));
}

#[test]
fn tensor_attribute_accepts_anonymous_inline_values() {
    let encoded = [
        0x0a, 5, b'v', b'a', b'l', b'u', b'e', 0x2a, 8, 0x10, 1, 0x4a, 4, 0, 0, 128, 63, 0xa0, 1, 4,
    ];
    let ("value", Attribute::Tensor(tensor)) = attribute(&encoded).unwrap() else {
        panic!("expected inline tensor attribute");
    };
    let tensor = constant_tensor(tensor).unwrap();
    assert!(tensor.dims.is_empty());
    assert_eq!(tensor.data, NumericStorage::F32(vec![1.0]));
}

#[test]
fn decodes_spatial_attributes_and_rejects_mixed_payloads() {
    let encoded = [
        b"\x0a\x04pads".as_slice(),
        &[0x42, 2, 1, 2, 0x40, 3, 0x40, 4, 0xa0, 1, 7],
    ]
    .concat();
    let ("pads", Attribute::Integers(pads)) = attribute(&encoded).unwrap() else {
        panic!("expected packed and unpacked integer extents")
    };
    assert_eq!(pads, [1, 2, 3, 4]);
    let string = b"\x0a\x08auto_pad\x22\x05VALID\xa0\x01\x03";
    assert!(matches!(
        attribute(string),
        Ok(("auto_pad", Attribute::String("VALID")))
    ));
    let mixed = [encoded.as_slice(), &[0x18, 1]].concat();
    assert!(matches!(attribute(&mixed), Err(Invalid(_))));
    let oversized = [
        b"\x0a\x04pads".as_slice(),
        &[0x42, 17],
        &[0; 17],
        &[0xa0, 1, 7],
    ]
    .concat();
    assert!(matches!(attribute(&oversized), Err(Invalid(_))));
}
