use super::*;

#[test]
fn resize_keeps_constant_images_and_identity_sizes() {
    let image = vec![7.0; 6 * 4];
    assert!(resize(&image, 6, 4, 1, 3, 2)
        .iter()
        .all(|v| (*v - 7.0).abs() < 1e-12));
    let ramp: Vec<f64> = (0..12).map(f64::from).collect();
    assert_eq!(resize(&ramp, 3, 4, 1, 3, 4), ramp);
}

#[test]
fn halving_averages_neighbor_pairs_with_the_antialiasing_kernel() {
    // The widened triangle kernel weights (1/8, 3/8, 3/8, 1/8) with
    // mirrored ends give 1.625 and 3.375 for [1 2 3 4] -> 2 samples.
    let row = vec![1.0, 2.0, 3.0, 4.0];
    let out = resize(&row, 1, 4, 1, 1, 2);
    assert!(
        (out[0] - 1.625).abs() < 1e-12 && (out[1] - 3.375).abs() < 1e-12,
        "{out:?}"
    );
    // Doubling uses plain bilinear interpolation.
    let up = resize(&[0.0, 4.0], 1, 2, 1, 1, 4);
    assert_eq!(up, vec![0.0, 1.0, 3.0, 4.0]);
}
