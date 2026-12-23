use super::*;

/// The characteristic-function inversion integral itself, by brute
/// force on a long range (valid where it converges quickly).
fn inversion(alpha: f64, beta: f64, z: f64) -> f64 {
    let k = beta * (PI * alpha / 2.0).tan();
    let integrand = |t: f64| (-t.powf(alpha)).exp() * (z * t + k * (t - t.powf(alpha))).cos();
    let mut total = 0.0;
    let step = 0.25;
    let mut a = 0.0;
    while a < 60.0 {
        total += integrate(&integrand, a, a + step);
        a += step;
    }
    total / PI
}

#[test]
fn density_matches_the_characteristic_function_inversion() {
    // Points on both sides of zeta and close to it (0.9, -0.4 has
    // zeta = 2.5255), where the theta integrand is narrow.
    for &(alpha, beta) in &[
        (1.5, 0.0),
        (1.5, 0.5),
        (1.2, -0.8),
        (1.8, 1.0),
        (0.8, 0.3),
        (0.9, -0.4),
    ] {
        for &z in &[-3.0, -1.0, -0.2, 0.0, 0.7, 2.0, 2.5, 2.53, 3.0] {
            let nolan = standard_pdf(alpha, beta, z);
            let direct = inversion(alpha, beta, z);
            assert!(
                (nolan - direct).abs() < 1e-7,
                "alpha {alpha} beta {beta} z {z}: {nolan} vs {direct}"
            );
        }
    }
}

/// Gauss-Kronrod on 0.2-wide panels (each density value is itself a
/// quadrature, so the outer rule is fixed).
fn composite(alpha: f64, beta: f64, a: f64, b: f64) -> f64 {
    let panels = ((b - a) / 0.2).ceil() as usize;
    let width = (b - a) / panels as f64;
    (0..panels)
        .map(|i| {
            let lo = a + width * i as f64;
            kronrod(&|z| standard_pdf(alpha, beta, z), lo, lo + width).0
        })
        .sum()
}

#[test]
fn special_cases_and_normalization() {
    // alpha = 2 is N(0, 2); alpha = 1, beta = 0 is Cauchy.
    assert!((standard_pdf(2.0, 0.3, 1.0) - (-0.25f64).exp() / (2.0 * PI.sqrt())).abs() < 1e-15);
    assert!((standard_pdf(1.0, 0.0, 2.0) - 1.0 / (5.0 * PI)).abs() < 1e-15);
    // Levy with location 0 and scale 1 is S(0.5, 1, 1, 1; 0), density sqrt(1/(2 pi)) x^-1.5 exp(-1/(2x)).
    for &x in &[0.3f64, 1.0, 4.0] {
        let levy = (1.0 / (2.0 * PI)).sqrt() * x.powf(-1.5) * (-1.0 / (2.0 * x)).exp();
        let value = log_pdf(x, &[0.5, 1.0, 1.0, 1.0]).exp();
        assert!(
            (value - levy).abs() < 1e-9 * levy.max(1e-3),
            "{x}: {value} vs {levy}"
        );
    }
    assert_eq!(log_pdf(-0.5, &[0.5, 1.0, 1.0, 1.0]), f64::NEG_INFINITY);
    // The density integrates to one and agrees with the distribution function.
    for &(alpha, beta) in &[(1.3, 0.6), (0.9, -0.4), (1.0, 0.7), (1.97, 0.2)] {
        let mass = composite(alpha, beta, -8.0, 8.0);
        let (lo, _) = standard_tails(alpha, beta, -8.0);
        let (_, hi) = standard_tails(alpha, beta, 8.0);
        assert!(
            (mass + lo + hi - 1.0).abs() < 1e-7,
            "{alpha} {beta}: {}",
            mass + lo + hi
        );
        let (f, s) = standard_tails(alpha, beta, 0.4);
        assert!((f + s - 1.0).abs() < 1e-10);
        let partial = composite(alpha, beta, -8.0, 0.4);
        assert!((lo + partial - f).abs() < 1e-7, "{alpha} {beta}");
    }
}
