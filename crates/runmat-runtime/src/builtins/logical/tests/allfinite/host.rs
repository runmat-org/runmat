//! Host-storage finite reduction; provider routing belongs to the boundary.

use runmat_value::{ComplexTensor, SparseTensor, Tensor, Value};

/// The debugger and the public reduction share the numeric representation
/// rules. Other language values are outside this reduction.
pub(super) fn numeric_value_all_finite(value: &Value) -> Option<bool> {
    Some(match value {
        Value::Num(value) => value.is_finite(),
        Value::Int(_) | Value::Bool(_) | Value::LogicalArray(_) => true,
        Value::Complex(real, imaginary) => real.is_finite() && imaginary.is_finite(),
        Value::Tensor(value) => tensor_all_finite(value),
        Value::ComplexTensor(value) => complex_tensor_all_finite(value),
        Value::SparseTensor(value) => sparse_all_finite(value),
        _ => return None,
    })
}

pub(super) fn tensor_all_finite(value: &Tensor) -> bool {
    (0..value.len()).all(|index| {
        value
            .numeric_value_at(index)
            .expect("tensor storage is structurally valid")
            .is_finite()
    })
}

pub(super) fn complex_tensor_all_finite(value: &ComplexTensor) -> bool {
    (0..value.len()).all(|index| {
        let (real, imaginary) = value
            .numeric_value_at(index)
            .expect("complex tensor storage is structurally valid");
        real.is_finite() && imaginary.is_finite()
    })
}

pub(super) fn sparse_all_finite(value: &SparseTensor) -> bool {
    if value.integer_storage().is_some() || value.is_logical() {
        return true;
    }
    if value.is_complex() {
        return (0..value.nnz()).all(|index| {
            let element = value
                .complex_value_at(index)
                .expect("complex sparse storage is structurally valid");
            element.0.is_finite() && element.1.is_finite()
        });
    }
    (0..value.nnz()).all(|index| {
        value
            .numeric_value_at(index)
            .expect("sparse storage is structurally valid")
            .is_finite()
    })
}
