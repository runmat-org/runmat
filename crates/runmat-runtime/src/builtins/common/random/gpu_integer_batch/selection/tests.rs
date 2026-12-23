use super::*;
use runmat_accelerate_api::random::{GpuNormalTransform, GpuRandomAlgorithm};

#[test]
fn calibration_reuses_physical_work_without_reusing_stream_authority() {
    let reservation = GpuRandomReservation {
        algorithm: GpuRandomAlgorithm::Threefry4x64_20,
        seed: 0,
        first: 0,
        count: 4,
        normal_transform: GpuNormalTransform::BoxMuller,
    };
    let domain = GpuBoundedIntegerDomain::new(1, 7).expect("valid domain");
    let query = batch_query(
        &[2, 2],
        NumericElementType::I32,
        domain,
        reservation,
        0,
        false,
    )
    .expect("valid batch query");
    let physical = runmat_accelerate_api::random::GpuIntegerBatchPhysicalProposal {
        output_buffer_bytes: 16,
        accepted_buffer_bytes: 16,
        count_buffer_bytes: 4,
        uniform_buffer_bytes: 64,
        staging_buffer_bytes: 4,
        readback_control_host_bytes: 128,
        pending_view_workspace_bytes: 0,
        uniform_allocations: 1,
        queue_submissions: 2,
    };
    let changed_range = GpuRandomReservation {
        seed: 123,
        first: 8192,
        ..reservation
    };
    let changed_query = batch_query(
        &[2, 2],
        NumericElementType::I32,
        domain,
        changed_range,
        128,
        false,
    )
    .expect("valid changed request");
    assert_ne!(query, changed_query, "the live request must remain exact");
    assert_eq!(
        batch_calibration(&query, reservation, domain, None, physical),
        batch_calibration(&changed_query, changed_range, domain, None, physical)
    );
    assert_ne!(
        batch_calibration(&query, reservation, domain, None, physical),
        batch_calibration(&query, reservation, domain, Some(2), physical)
    );
}
