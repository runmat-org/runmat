//! Shared mathematical shader functions, independent of a concrete backend.
pub(crate) mod power;
pub(crate) mod power_exact;
pub(crate) mod product_exact;
pub(crate) mod floating_remainder;
pub(crate) mod rounding;

/// Callers validate the rank and axis before selecting an extrema kernel.
/// A zero on the reduced axis stays zero. Other axes keep their extents.
pub(crate) fn extrema_shape(shape: &[usize], axis: usize) -> Vec<usize> {
    let mut result = shape.to_vec();
    result[axis] = result[axis].min(1);
    result
}
