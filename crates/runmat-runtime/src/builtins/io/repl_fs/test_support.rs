/// A genuine resident Double input for filesystem metadata-admission tests.
/// There is deliberately no registered provider: these tests must reject the
/// argument or a later invalid option before attempting any device read.
#[cfg(test)]
pub(crate) fn unregistered_numeric_allocation(
    shape: Vec<usize>,
) -> runmat_accelerate_api::test_support::TestAllocation {
    use runmat_accelerate_api::{
        test_support::TestAllocationOwner, GpuTensorStorage, NumericElementType,
    };
    TestAllocationOwner::new()
        .allocate_zeroed(shape, NumericElementType::F64, GpuTensorStorage::Real)
        .expect("valid filesystem admission fixture")
}

#[cfg(test)]
mod tests;
