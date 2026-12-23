use super::*;

#[test]
fn same_precision_parent_reshape_preserves_the_native_allocation() {
    let gradient = Tensor::from_f32(vec![1.25, -2.5], vec![2, 1]).unwrap();
    let parent = ParentBinding {
        node: 7,
        shape: vec![1, 2],
        dtype: NumericDType::F32,
    };
    let mut result = Vec::new();
    append(&mut result, Some(&parent), gradient.clone()).unwrap();
    assert_eq!(result[0].0, 7);
    assert_eq!(result[0].1.shape(), &[1, 2]);
    assert_eq!(result[0].1.as_f32_slice().unwrap(), &[1.25, -2.5]);
    assert!(gradient
        .host_buffer()
        .shares_allocation_with(result[0].1.host_buffer()));
}

#[test]
fn prepared_single_adjoint_restores_original_double_parent_class() {
    let parent = ParentBinding {
        node: 0,
        shape: vec![2, 1],
        dtype: NumericDType::F64,
    };
    let mut result = Vec::new();
    append(
        &mut result,
        Some(&parent),
        Tensor::from_f32(vec![1.25, -2.5], vec![1, 2]).unwrap(),
    )
    .unwrap();
    assert_eq!(result[0].1.as_f64_slice().unwrap(), &[1.25, -2.5]);
    assert_eq!(result[0].1.shape(), &[2, 1]);
}

#[test]
fn invalid_parent_size_does_not_publish_an_adjoint() {
    let parent = ParentBinding {
        node: 0,
        shape: vec![3, 1],
        dtype: NumericDType::F64,
    };
    let mut result = Vec::new();
    assert!(append(
        &mut result,
        Some(&parent),
        Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap()
    )
    .is_err());
    assert!(result.is_empty());
}
