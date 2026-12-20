use super::*;
use runmat_accelerate_api::test_support::TestAllocationOwner;
use runmat_accelerate_api::{GpuTensorStorage, NumericElementType};
use runmat_value::{
    CellArray, ComplexTensor, ForeignRef, ForeignResourceKey, SparseTensor, Tensor,
};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn numeric_facts_preserve_storage_class_shape_and_domain() {
    for dimensions in [Vec::new(), vec![2]] {
        let len = dimensions.iter().product::<usize>();
        let real = Value::Tensor(Tensor::from_f32(vec![1.0; len], dimensions.clone()).unwrap());
        let complex = Value::ComplexTensor(
            ComplexTensor::new(vec![(1.0, 2.0); len], dimensions.clone()).unwrap(),
        );
        for (value, class, domain) in [
            (real, NumericClass::Single, NumericDomain::Real),
            (complex, NumericClass::Double, NumericDomain::Complex),
        ] {
            let fact = value_fact(&value);
            assert_eq!(fact.shape, shape(&dimensions));
            assert_eq!(
                fact.kind,
                ValueKindFact::Numeric(NumericFact { class, domain })
            );
            assert_eq!(fact.storage, StorageFact::Dense);
        }
    }
    for (rows, columns) in [(0, 2), (2, 3)] {
        for (value, class, domain) in [
            (
                SparseTensor::zeros(rows, columns),
                NumericClass::Double,
                NumericDomain::Real,
            ),
            (
                SparseTensor::zeros_f32(rows, columns),
                NumericClass::Single,
                NumericDomain::Real,
            ),
            (
                SparseTensor::zeros_complex(rows, columns),
                NumericClass::Double,
                NumericDomain::Complex,
            ),
            (
                SparseTensor::zeros_complex_f32(rows, columns),
                NumericClass::Single,
                NumericDomain::Complex,
            ),
        ] {
            let fact = value_fact(&Value::SparseTensor(value));
            assert_eq!(fact.kind, numeric_kind(class, domain));
            assert_eq!(fact.shape, shape(&[rows, columns]));
            assert_eq!(fact.storage, StorageFact::Sparse);
            assert_eq!(fact.residency, ResidencyFact::Host);
        }
    }
}

#[test]
fn preserves_recursive_numeric_class_and_shape() {
    let value = Value::Cell(
        CellArray::new_with_shape(
            vec![
                Value::Tensor(Tensor::from_f32(vec![1.0, 2.0], vec![1, 2]).unwrap()),
                Value::Tensor(Tensor::from_f32(vec![3.0, 4.0], vec![1, 2]).unwrap()),
            ],
            vec![1, 2],
        )
        .unwrap(),
    );
    let fact = value_fact(&value);
    let ValueKindFact::Cell(cell) = fact.kind else {
        panic!("expected cell fact");
    };
    assert!(matches!(
        cell.element.kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Real
        })
    ));
    assert_eq!(fact.shape, shape(&[1, 2]));
    assert_eq!(cell.elements.len(), 2);
    assert!(cell.elements_complete);
}

#[test]
fn preserves_device_integer_class_domain_shape_and_residency() {
    let allocation = TestAllocationOwner::new()
        .allocate_zeroed(
            vec![2, 3],
            NumericElementType::U64,
            GpuTensorStorage::ComplexInterleaved,
        )
        .unwrap();
    let handle = allocation.handle;
    let fact = value_fact(&Value::GpuTensor(handle.clone()));
    assert_eq!(
        fact.kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::UInt64,
            domain: NumericDomain::Complex,
        })
    );
    assert_eq!(fact.shape, shape(&[2, 3]));
    assert_eq!(
        fact.residency,
        ResidencyFact::Device {
            provider: Some(format!("device:{}", handle.device_id()))
        }
    );
    assert_eq!(fact.certainty, CertaintyFact::Proven);
    drop(handle);
    assert_eq!(allocation.probe.retirements(), 1);
}

#[test]
fn device_class_remains_authoritative_when_another_view_is_released() {
    // Owning handles cannot represent missing physical type metadata.
    // Releasing one view must not erase the surviving view's type facts.
    let allocation = TestAllocationOwner::new()
        .allocate_zeroed(vec![1, 4], NumericElementType::F32, GpuTensorStorage::Real)
        .unwrap();
    let alias = allocation.handle.clone();
    allocation.handle.release().unwrap();
    assert_eq!(allocation.probe.retirements(), 0);
    let fact = value_fact(&Value::GpuTensor(alias));
    assert_eq!(
        fact.kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Real,
        })
    );
    assert_eq!(fact.shape, shape(&[1, 4]));
    assert_eq!(fact.certainty, CertaintyFact::Proven);
    assert_eq!(allocation.probe.retirements(), 1);
}

#[test]
fn foreign_reference_preserves_static_type_and_lifecycle_without_live_identity() {
    let value = Value::Foreign(ForeignRef::detached(
        ForeignResourceKey {
            host_identity: "worker-7".into(),
            handle: 91,
            generation: 4,
        },
        runmat_types::ForeignTypeIdentity {
            family: "java".into(),
            name: "java.lang.StringBuilder".into(),
            version: 2,
        },
        ForeignOwnership::Shared,
        ForeignAffinity::OriginProcess,
        ForeignLifetime::Session,
    ));

    let fact = value_fact(&value);
    assert_eq!(
        fact.kind,
        ValueKindFact::Foreign(ForeignFact {
            family: "java".into(),
            type_name: Some("java.lang.StringBuilder".into()),
            type_version: Some(2),
            ownership: ForeignOwnershipFact::Shared,
            affinity: ForeignAffinityFact::OriginProcess,
            lifetime: ForeignLifetimeFact::Session,
        })
    );
    assert_eq!(fact.shape, ShapeFact::Scalar);
    assert_eq!(fact.storage, StorageFact::Opaque);
    assert_eq!(fact.alias, AliasFact::Identity);
    assert_eq!(fact.mutation, MutationFact::HandleSemantics);
}
