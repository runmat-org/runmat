//! Carrier authority from SQRT's ordinary host reconstruction and resident
//! publication. This helper proves representation, never nonnegative payloads.
use runmat_types::{NumericClass, NumericDomain, StorageFact, ValueFact};

pub(super) fn storage(
    input: &ValueFact,
    output: &ValueFact,
    class: NumericClass,
) -> Option<StorageFact> {
    let numeric = input.numeric()?;
    if numeric.domain != NumericDomain::Real
        || numeric.class != class
        || !matches!(class, NumericClass::Single | NumericClass::Double)
        || !matches!(input.storage, StorageFact::Dense | StorageFact::Scalar)
        || matches!(output.storage, StorageFact::Sparse | StorageFact::Opaque)
        || input.shape != output.shape
        || output
            .numeric()
            .is_some_and(|numeric| numeric.domain != NumericDomain::Real || numeric.class != class)
    {
        return None;
    }
    let elements = input.shape.element_count()?;
    if elements == 0 {
        return None;
    }
    if input.storage == StorageFact::Scalar && (elements != 1 || class != NumericClass::Double) {
        return None;
    }
    // host::evaluate_f32 reconstructs Tensor even for one element. F64 uses
    // common::tensor::tensor_into_value and may scalarize; a rank-preserving
    // output fact does not authorize that one-element public shape boundary.
    if class == NumericClass::Double && elements == 1 {
        return None;
    }
    Some(StorageFact::Dense)
}

#[cfg(test)]
mod tests;
