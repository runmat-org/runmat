use super::*;

#[test]
fn complex_decode_allocations_become_tensor_storage_without_terminal_repack() {
    let values = vec![ComplexElement(1.0_f64, -2.0), ComplexElement(3.0_f64, -4.0)];
    let original_pointer = values.as_ptr();
    let mut admission = DenseOutput::ComplexF64(values)
        .into_admission(vec![1, 2], "$")
        .expect("complex admission");
    while !admission.is_complete() {
        admission
            .advance(NonZeroUsize::new(1).unwrap(), "$")
            .expect("admission step");
    }
    let Value::ComplexTensor(tensor) = admission.into_value() else {
        panic!("complex tensor result");
    };
    assert_eq!(
        tensor.as_f64_slice().expect("double complex").as_ptr(),
        original_pointer
    );

    let values = vec![ComplexElement(1.0_f32, -2.0), ComplexElement(3.0_f32, -4.0)];
    let original_pointer = values.as_ptr();
    let mut admission = DenseOutput::ComplexF32(values)
        .into_admission(vec![1, 2], "$")
        .expect("single complex admission");
    while !admission.is_complete() {
        admission
            .advance(NonZeroUsize::new(1).unwrap(), "$")
            .expect("admission step");
    }
    let Value::ComplexTensor(tensor) = admission.into_value() else {
        panic!("complex tensor result");
    };
    assert_eq!(
        tensor.as_f32_slice().expect("single complex").as_ptr(),
        original_pointer
    );
}
