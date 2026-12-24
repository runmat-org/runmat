pub(crate) const TENSOR_COMPONENT_COUNT: usize = 6;

pub(super) fn recover_von_mises(stress: &[f64]) -> Vec<f64> {
    stress
        .chunks_exact(TENSOR_COMPONENT_COUNT)
        .map(|tensor| von_mises_product(tensor, tensor).sqrt())
        .collect()
}

/// Bilinear form of von Mises stress for two stress tensors `[xx, yy, zz, yz, xz, xy]`.
///
/// `von_mises_product(s, s)` is the squared von Mises stress of `s`. The product is linear in
/// each argument, so the squared von Mises stress of a sum of tensors is the sum of this product
/// over all pairs of its terms.
pub(crate) fn von_mises_product(left: &[f64], right: &[f64]) -> f64 {
    let difference =
        |first: usize, second: usize| (left[first] - left[second]) * (right[first] - right[second]);
    0.5 * (difference(0, 1) + difference(1, 2) + difference(2, 0))
        + 3.0 * (left[3] * right[3] + left[4] * right[4] + left[5] * right[5])
}
