use super::*;

#[test]
fn random_host_quotes_match_selected_workspace_owners() {
    assert_eq!(
        exact_host_workspace(
            "rand",
            ExactHostRandomWorkspace::DirectOutput,
            ExactHostRandomMode::Managed
        )
        .unwrap(),
        ResourceByteBound::Known(0)
    );
    assert_eq!(
        exact_host_workspace(
            "randn",
            ExactHostRandomWorkspace::DirectOutput,
            ExactHostRandomMode::Unbounded
        )
        .unwrap(),
        ResourceByteBound::Known(0)
    );
    let managed_offsets =
        HostAllocationPlan::numeric_workspace_bytes(NumericDType::U64, 7).unwrap();
    assert_eq!(
        exact_host_workspace(
            "randi",
            ExactHostRandomWorkspace::IntegerOffsets { count: 7 },
            ExactHostRandomMode::Managed
        )
        .unwrap(),
        ResourceByteBound::Known(managed_offsets)
    );
    let managed_permutation = HostAllocationPlan::numeric_workspace_bytes(NumericDType::F64, 11)
        .unwrap()
        .checked_add(HostAllocationPlan::numeric_workspace_bytes(NumericDType::U64, 7).unwrap())
        .unwrap();
    assert_eq!(
        exact_host_workspace(
            "randperm",
            ExactHostRandomWorkspace::Permutation {
                population: 11,
                count: 7
            },
            ExactHostRandomMode::Managed
        )
        .unwrap(),
        ResourceByteBound::Known(managed_permutation)
    );
    assert_eq!(
        exact_host_workspace(
            "randi",
            ExactHostRandomWorkspace::IntegerOffsets { count: 7 },
            ExactHostRandomMode::Unbounded
        )
        .unwrap(),
        ResourceByteBound::Known(7 * std::mem::size_of::<u64>() as u64)
    );
    assert_eq!(
        exact_host_workspace(
            "randperm",
            ExactHostRandomWorkspace::Permutation {
                population: 11,
                count: 7
            },
            ExactHostRandomMode::Unbounded
        )
        .unwrap(),
        ResourceByteBound::Known(
            11 * std::mem::size_of::<f64>() as u64 + 7 * std::mem::size_of::<u64>() as u64
        )
    );
}
