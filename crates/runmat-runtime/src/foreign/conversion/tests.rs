use super::*;

#[test]
fn copies_are_the_default_and_zero_copy_requires_complete_proof() {
    let ordinary = plan_foreign_input(ForeignConversionConstraints {
        compatible_host_layout: true,
        uniquely_owned: false,
        crosses_process_boundary: false,
        provider_resident: false,
        output_can_be_adopted: false,
    });
    assert_eq!(ordinary.transfer, ForeignTransferMode::Copy);

    let unique = plan_foreign_input(ForeignConversionConstraints {
        compatible_host_layout: true,
        uniquely_owned: true,
        crosses_process_boundary: false,
        provider_resident: false,
        output_can_be_adopted: false,
    });
    assert_eq!(unique.transfer, ForeignTransferMode::Borrow);
    assert!(unique
        .required_capabilities
        .contains(&ForeignCapability::ZeroCopy));
}

#[test]
fn isolation_uses_a_snapshot_even_for_compatible_unique_storage() {
    let plan = plan_foreign_input(ForeignConversionConstraints {
        compatible_host_layout: true,
        uniquely_owned: true,
        crosses_process_boundary: true,
        provider_resident: true,
        output_can_be_adopted: false,
    });
    assert_eq!(plan.transfer, ForeignTransferMode::SharedMemorySnapshot);
    assert!(plan.materialize_to_host);
}
