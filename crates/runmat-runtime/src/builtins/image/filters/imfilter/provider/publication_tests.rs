use super::*;
use runmat_accelerate::simple_provider::InProcessProvider;
use runmat_accelerate_api::{GpuHandleProvenance, ThreadProviderGuard};
use runmat_value::NumericDType;

#[test]
fn explicit_restore_validator_rejects_alias_class_shape_and_foreign_owner() {
    let owner: &'static InProcessProvider = Box::leak(Box::new(InProcessProvider::new()));
    let foreign: &'static InProcessProvider = Box::leak(Box::new(InProcessProvider::new()));
    let _selected = ThreadProviderGuard::set(Some(owner));
    let byte =
        Tensor::new_with_dtype(vec![7.0], vec![1, 1], NumericDType::U8).expect("uint8 fixture");
    let image = gpu_helpers::upload_tensor(owner, &byte)
        .expect("original A")
        .with_provenance(GpuHandleProvenance::Explicit)
        .expect("explicit original A");
    let valid = gpu_helpers::upload_tensor(owner, &byte)
        .expect("new output")
        .with_provenance(GpuHandleProvenance::Explicit)
        .expect("explicit new output");
    assert!(valid_host_only_restore(
        &Value::GpuTensor(valid.clone()),
        &image,
        None,
        &[1, 1],
        ImageOutputClass::Integer(NumericDType::U8),
        owner,
    ));
    assert!(!valid_host_only_restore(
        &Value::GpuTensor(image.clone()),
        &image,
        None,
        &[1, 1],
        ImageOutputClass::Integer(NumericDType::U8),
        owner,
    ));
    assert!(!valid_host_only_restore(
        &Value::GpuTensor(valid.clone()),
        &image,
        None,
        &[1, 1],
        ImageOutputClass::Integer(NumericDType::U16),
        owner,
    ));
    assert!(!valid_host_only_restore(
        &Value::GpuTensor(valid.clone()),
        &image,
        None,
        &[2, 1],
        ImageOutputClass::Integer(NumericDType::U8),
        owner,
    ));
    let foreign_output = gpu_helpers::upload_tensor(foreign, &byte)
        .expect("foreign output")
        .with_provenance(GpuHandleProvenance::Explicit)
        .expect("explicit foreign output");
    assert!(!valid_host_only_restore(
        &Value::GpuTensor(foreign_output),
        &image,
        None,
        &[1, 1],
        ImageOutputClass::Integer(NumericDType::U8),
        owner,
    ));
    assert!(image.allocation_lease().validate_live().is_ok());
    assert!(valid.allocation_lease().validate_live().is_ok());
}
