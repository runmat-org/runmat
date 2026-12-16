use super::*;

#[test]
fn exact_tensor_quote_includes_two_independent_retained_claims() {
    let shape = [2, 3];
    let raw = ExactHostTensorAllocation::requested_bytes(NumericDType::F32, &shape).unwrap();
    let controls = 2_u64 * crate::context::host_effect::owned_output_claim_metadata_bytes() as u64;
    assert_eq!(
        HostAllocationPlan::retained_tensor_bytes(NumericDType::F32, &shape).unwrap(),
        raw as u64 + controls
    );
}
