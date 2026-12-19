use runmat_value::{ComplexTensor, Tensor};

use crate::BuiltinResult;

use super::super::{errors, SolveOrientation};

pub(super) fn ensure_matrix(orientation: SolveOrientation, shape: &[usize]) -> BuiltinResult<()> {
    if shape.len() <= 2 || shape.iter().skip(2).all(|&extent| extent == 1) {
        Ok(())
    } else {
        Err(errors::invalid_input(
            orientation,
            format!(
                "{}: inputs must be 2-D matrices or vectors",
                orientation.name()
            ),
        ))
    }
}

pub(super) fn ensure_matching_real_dimension(
    orientation: SolveOrientation,
    lhs: &Tensor,
    rhs: &Tensor,
) -> BuiltinResult<()> {
    let matches = match orientation {
        SolveOrientation::Left => lhs.rows() == rhs.rows(),
        SolveOrientation::Right => lhs.cols() == rhs.cols(),
    };
    matching_dimension_result(orientation, matches)
}

pub(super) fn ensure_matching_complex_dimension(
    orientation: SolveOrientation,
    lhs: &ComplexTensor,
    rhs: &ComplexTensor,
) -> BuiltinResult<()> {
    let matches = match orientation {
        SolveOrientation::Left => lhs.rows() == rhs.rows(),
        SolveOrientation::Right => lhs.cols() == rhs.cols(),
    };
    matching_dimension_result(orientation, matches)
}

fn matching_dimension_result(orientation: SolveOrientation, matches: bool) -> BuiltinResult<()> {
    if matches {
        Ok(())
    } else {
        Err(errors::invalid_input(
            orientation,
            "Matrix dimensions must agree.",
        ))
    }
}

pub(super) fn real_output_dimensions(
    orientation: SolveOrientation,
    lhs: &Tensor,
    rhs: &Tensor,
) -> (usize, usize) {
    match orientation {
        SolveOrientation::Left => (lhs.cols(), rhs.cols()),
        SolveOrientation::Right => (lhs.rows(), rhs.rows()),
    }
}

pub(super) fn complex_output_dimensions(
    orientation: SolveOrientation,
    lhs: &ComplexTensor,
    rhs: &ComplexTensor,
) -> (usize, usize) {
    match orientation {
        SolveOrientation::Left => (lhs.cols(), rhs.cols()),
        SolveOrientation::Right => (lhs.rows(), rhs.rows()),
    }
}

/// With no equations the minimum-norm solution is zero. With no unknowns
/// or no right-hand sides the result has an empty axis.
pub(super) fn zero_solution<T: Default>(
    orientation: SolveOrientation,
    rows: usize,
    cols: usize,
) -> BuiltinResult<Vec<T>> {
    let len = rows.checked_mul(cols).ok_or_else(|| {
        errors::invalid_input(orientation, "Matrix solution dimensions overflow.")
    })?;
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| errors::invalid_input(orientation, "Matrix solution is too large."))?;
    data.resize_with(len, T::default);
    Ok(data)
}
