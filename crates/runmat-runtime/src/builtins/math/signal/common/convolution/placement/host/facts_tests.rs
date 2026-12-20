use super::*;
use runmat_accelerate_api::{
    test_support::TestAllocationOwner, GpuHandleProvenance, GpuTensorStorage, HostNumericDataOwned,
    HostNumericTensorOwned,
};
use runmat_value::{IntValue, IntegerStorage, Tensor};

fn identity(value: &Value) -> Digest {
    Digest::sha256(serde_json::to_vec(&input_facts(value)).unwrap())
}

#[test]
fn host_input_signature_reuses_class_and_shape_without_serializing_payloads() {
    let first =
        Value::Tensor(Tensor::new_integer(IntegerStorage::I16(vec![1, 2]), vec![1, 2]).unwrap());
    let changed_payload =
        Value::Tensor(Tensor::new_integer(IntegerStorage::I16(vec![31, 32]), vec![1, 2]).unwrap());
    let changed_class =
        Value::Tensor(Tensor::new_integer(IntegerStorage::U16(vec![1, 2]), vec![1, 2]).unwrap());
    let changed_shape =
        Value::Tensor(Tensor::new_integer(IntegerStorage::I16(vec![1, 2]), vec![2, 1]).unwrap());
    assert_eq!(identity(&first), identity(&changed_payload));
    assert_ne!(identity(&first), identity(&changed_class));
    assert_ne!(identity(&first), identity(&changed_shape));
    assert_eq!(
        identity(&Value::Int(IntValue::I64(1))),
        identity(&Value::Int(IntValue::I64(i64::MAX)))
    );
    assert_ne!(
        identity(&Value::Int(IntValue::I64(1))),
        identity(&Value::Int(IntValue::U64(1)))
    );
    let encoded = serde_json::to_string(&input_facts(&first)).unwrap();
    assert!(!encoded.contains("31"));
}

#[test]
fn resident_input_signature_preserves_provenance_and_shape() {
    let owner = TestAllocationOwner::new();
    let allocation = owner
        .allocate_numeric(HostNumericTensorOwned {
            data: HostNumericDataOwned::F64(vec![1.0, 2.0]),
            shape: vec![1, 2],
            storage: GpuTensorStorage::Real,
        })
        .unwrap();
    let automatic = Value::GpuTensor(
        allocation
            .handle
            .clone()
            .with_provenance(GpuHandleProvenance::Automatic)
            .unwrap(),
    );
    let explicit = Value::GpuTensor(
        allocation
            .handle
            .clone()
            .with_provenance(GpuHandleProvenance::Explicit)
            .unwrap(),
    );
    assert_ne!(identity(&automatic), identity(&explicit));
    assert_eq!(input_facts(&automatic).shape, vec![1, 2]);
}
