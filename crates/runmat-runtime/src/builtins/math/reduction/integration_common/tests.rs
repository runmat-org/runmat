use super::*;
use runmat_value::{ComplexTensor, IntegerComplexStorage, IntegerStorage, Tensor};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn canonical_tensor_shape_preserves_rank_zero_as_zero_by_zero() {
    let tensor = Tensor::new(vec![7.0], Vec::new()).expect("rank-zero tensor");

    assert!(tensor.shape().is_empty());
    assert_eq!(tensor.rows(), 1, "the general Tensor projection is scalar");
    assert_eq!(canonical_shape_tensor(&tensor), [0, 0]);
}

#[test]
#[cfg(target_pointer_width = "64")]
fn optional_dim_parses_typed_integer_tensor_exactly() {
    let dim = Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1])
        .expect("typed dim");

    assert_eq!(
        parse_optional_dim("trapz", &Value::Tensor(dim)).expect("typed dim"),
        Some(9_007_199_254_740_993)
    );
}

#[test]
#[cfg(target_pointer_width = "32")]
fn optional_dim_rejects_typed_integer_tensor_outside_platform_range() {
    let dim = Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1])
        .expect("typed dim");

    let err = parse_optional_dim("trapz", &Value::Tensor(dim))
        .expect_err("dimension must fit usize")
        .to_string();
    assert!(err.contains("platform integers"), "unexpected error: {err}");
}

#[test]
fn optional_dim_rejects_negative_typed_integer_tensor() {
    let dim = Tensor::new_integer(IntegerStorage::I64(vec![-1]), vec![1, 1]).expect("negative dim");

    assert!(parse_optional_dim("trapz", &Value::Tensor(dim)).is_err());
}

#[test]
fn tensor_spacing_width_reads_typed_integer_storage_exactly() {
    let spacing =
        Tensor::new_integer(IntegerStorage::U16(vec![0, 1, 3]), vec![1, 3]).expect("spacing");
    let spec = SpacingSpec::Tensor(spacing);

    assert_eq!(interval_width(&spec, 1, 2, 1), 2.0);
}

#[test]
fn scalar_spacing_reads_typed_integer_storage_exactly() {
    let spacing = Tensor::new_integer(IntegerStorage::I16(vec![3]), vec![1, 1]).expect("spacing");

    let spec =
        spacing_from_value("trapz", Some(Value::Tensor(spacing)), &[1, 4], 2).expect("spacing");

    match spec {
        SpacingSpec::Scalar(value) => assert_eq!(value, 3.0),
        _ => panic!("expected scalar spacing"),
    }
}

#[test]
fn scalar_like_reads_typed_complex_integer_storage_without_mirror() {
    let storage =
        IntegerComplexStorage::new(IntegerStorage::I16(vec![3]), IntegerStorage::I16(vec![4]))
            .expect("complex storage");
    let scalar = ComplexTensor::new_integer(storage, vec![1, 1]).expect("complex scalar");

    assert!(is_scalar_like(&Value::ComplexTensor(scalar)));
}

#[test]
fn real_tensor_to_complex_reads_typed_integer_storage_exactly() {
    let real =
        Tensor::new_integer(IntegerStorage::I16(vec![-2, 5]), vec![1, 2]).expect("real input");

    let complex = value_into_complex_tensor("trapz", Value::Tensor(real)).expect("complex");

    assert_eq!(complex.shape(), [1, 2]);
    assert_eq!(complex.materialize_f64(), vec![(-2.0, 0.0), (5.0, 0.0)]);
}
