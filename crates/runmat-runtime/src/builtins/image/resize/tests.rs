use super::*;

fn run(values: &[f64], input: [usize; 3], output: [usize; 2], method: Method) -> Vec<f64> {
    Resize {
        input,
        output,
        scale: [
            output[0] as f64 / input[0] as f64,
            output[1] as f64 / input[1] as f64,
        ],
        method,
        antialias: method != Method::Nearest,
    }
    .apply(values)
}

#[test]
fn constant_images_stay_constant_for_every_kernel() {
    for method in [Method::Nearest, Method::Bilinear, Method::Bicubic] {
        let out = run(&[7.0; 24], [6, 4, 1], [3, 7], method);
        assert!(out.iter().all(|v| (*v - 7.0).abs() < 1e-12), "{method:?}");
    }
}

#[test]
fn identity_sizes_return_the_input() {
    let ramp: Vec<f64> = (0..24).map(f64::from).collect();
    for method in [Method::Nearest, Method::Bilinear, Method::Bicubic] {
        let out = run(&ramp, [3, 4, 2], [3, 4], method);
        assert!(out.iter().zip(&ramp).all(|(a, b)| (a - b).abs() < 1e-12));
    }
}

#[test]
fn halving_with_the_widened_kernels() {
    // Triangle widened to 4 taps: weights (1/8, 3/8, 3/8, 1/8) with
    // mirrored ends give 1.625 and 3.375 for [1 2 3 4] -> 2 samples.
    let out = run(&[1.0, 2.0, 3.0, 4.0], [1, 4, 1], [1, 2], Method::Bilinear);
    assert!((out[0] - 1.625).abs() < 1e-12 && (out[1] - 3.375).abs() < 1e-12);
    // Nearest takes samples 2 and 4 (u = 1.5 and 3.5, half-open box).
    let out = run(&[1.0, 2.0, 3.0, 4.0], [1, 4, 1], [1, 2], Method::Nearest);
    assert_eq!(out, vec![2.0, 4.0]);
}

#[test]
fn doubling_interpolates() {
    let up = run(&[0.0, 4.0], [1, 2, 1], [1, 4], Method::Bilinear);
    assert_eq!(up, vec![0.0, 1.0, 3.0, 4.0]);
    // Keys cubic at offsets 0.75/0.25 of a two-sample ramp with
    // mirrored borders: weights (-0.0703125, 0.8671875, 0.2265625,
    // -0.0234375) on samples (0, 0, 4, 4) -> 0.8125.
    let up = run(&[0.0, 4.0], [1, 2, 1], [1, 4], Method::Bicubic);
    assert!((up[1] - 0.8125).abs() < 1e-12, "{up:?}");
    assert!((up[0] + up[3] - 4.0).abs() < 1e-12 && (up[1] + up[2] - 4.0).abs() < 1e-12);
}
