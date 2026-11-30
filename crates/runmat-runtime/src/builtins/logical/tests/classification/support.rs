//! Shared predicates for the classification boundary.

use super::NumericClassificationPredicate;
use crate::builtins::common::gpu_helpers;
use runmat_accelerate_api::{AccelProvider, GpuTensorHandle, GpuTensorStorage};

pub(super) fn classify_complex_components<T>(
    predicate: NumericClassificationPredicate,
    real: T,
    imaginary: T,
    test: impl Fn(T) -> bool,
) -> bool {
    match predicate {
        NumericClassificationPredicate::Finite => test(real) && test(imaginary),
        NumericClassificationPredicate::Infinite | NumericClassificationPredicate::Nan => {
            test(real) || test(imaginary)
        }
    }
}

pub(in super::super) fn valid_provider_truth_handle(
    output: &GpuTensorHandle,
    provider: &dyn AccelProvider,
    expected_shape: &[usize],
) -> bool {
    let precision = runmat_accelerate_api::handle_precision(output);
    let logical = runmat_accelerate_api::handle_is_logical(output);
    logical
        && output.shape() == expected_shape
        && output.device_id() == provider.device_id()
        && gpu_helpers::exact_provider_for_handle(output)
            .is_some_and(|owner| runmat_accelerate_api::same_provider_instance(owner, provider))
        && runmat_accelerate_api::handle_storage(output) == GpuTensorStorage::Real
        && matches!(
            output.physical().element_type(),
            runmat_accelerate_api::NumericElementType::U8
                | runmat_accelerate_api::NumericElementType::F32
                | runmat_accelerate_api::NumericElementType::F64
        )
        && gpu_helpers::gpu_class_metadata_matches(
            output,
            precision,
            runmat_accelerate_api::handle_integer_type(output),
            logical,
        )
}
