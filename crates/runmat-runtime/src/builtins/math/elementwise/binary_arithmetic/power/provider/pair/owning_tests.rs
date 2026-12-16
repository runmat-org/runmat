use super::*;
use runmat_accelerate_api::{test_support::TestAllocationOwner, NumericElementType};

#[test]
fn real_pair_admission_reads_immutable_class_and_storage() {
    let owner = TestAllocationOwner::new();
    let real = owner
        .allocate_zeroed(vec![2, 1], NumericElementType::F64, GpuTensorStorage::Real)
        .unwrap();
    let complex = owner
        .allocate_zeroed(
            vec![2, 1],
            NumericElementType::F64,
            GpuTensorStorage::ComplexInterleaved,
        )
        .unwrap();
    let logical = owner.allocate_logical(vec![0, 1], vec![2, 1]).unwrap();
    assert!(compatible_real_inputs(&real.handle, &real.handle));
    assert!(!compatible_real_inputs(&real.handle, &complex.handle));
    assert!(!compatible_real_inputs(&logical.handle, &real.handle));
    assert_eq!(real.probe.retirements(), 0);
    assert_eq!(complex.probe.retirements(), 0);
    assert_eq!(logical.probe.retirements(), 0);
}

#[test]
fn provider_failure_keeps_its_typed_source() {
    let error = provider_error(
        "domain classification",
        anyhow::Error::new(std::io::Error::new(
            std::io::ErrorKind::BrokenPipe,
            "classifier transport closed",
        )),
    );
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    let mut source: &(dyn std::error::Error + 'static) = &error;
    loop {
        if let Some(error) = source.downcast_ref::<std::io::Error>() {
            assert_eq!(error.kind(), std::io::ErrorKind::BrokenPipe);
            break;
        }
        source = source.source().expect("typed provider cause retained");
    }
}
