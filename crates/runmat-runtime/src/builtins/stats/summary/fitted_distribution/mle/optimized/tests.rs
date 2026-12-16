use super::*;

#[test]
fn log_gamma_matches_known_values() {
    assert!((log_gamma(1.0)).abs() < 1e-13);
    assert!((log_gamma(5.0) - 24f64.ln()).abs() < 1e-12);
    assert!((log_gamma(0.5) - std::f64::consts::PI.sqrt().ln()).abs() < 1e-12);
}

#[test]
fn rician_marcum_tails_match_high_precision_references() {
    // (a, b, F, Q1) with Q1(a, b) = 1 - F, from the same Poisson-gamma
    // mixture evaluated in 80-digit decimal arithmetic. Adaptive
    // quadrature of the density agrees only to about 1e-10 relative,
    // which is why the earlier quadrature tails could not be verified.
    // The series is limited by the regularized gamma tails (~1e-13).
    let cases: [(f64, f64, f64, f64); 11] = [
        (0.0, 1.0, 0.3934693402873666, 0.6065306597126334),
        (0.3, 0.2, 0.018938509840650083, 0.98106149015935),
        (1.0, 1.0, 0.2671201962031798, 0.7328798037968203),
        (2.0, 1.5, 0.2092322206032299, 0.7907677793967701),
        (2.0, 4.0, 0.965865155068556, 0.03413484493144408),
        (5.0, 5.5, 0.6569332459013019, 0.3430667540986982),
        (12.0, 9.0, 0.0011517582630585126, 0.9988482417369415),
        (12.0, 15.0, 0.9984756077165232, 0.0015243922834767456),
        (40.0, 41.0, 0.8383385534093557, 0.16166144659064433),
        (1.0, 30.0, 1.0, 1.8105713778406754e-184),
        (3.0, 0.01, 5.554984292637669e-07, 0.9999994445015707),
    ];
    for (a, b, f_ref, q_ref) in cases {
        let (f, q) = rician_tails(a, b);
        assert!(
            ((f - f_ref) / f_ref).abs() <= 1e-12,
            "F({a},{b}) {f} vs {f_ref}"
        );
        assert!(
            ((q - q_ref) / q_ref).abs() <= 1e-12,
            "Q({a},{b}) {q} vs {q_ref}"
        );
    }
    // The density integrates to the cdf (quadrature tolerance).
    let p = [2.0, 1.0];
    let density = |t: f64| OptimizedFamily::Rician.log_density(t, &p).exp();
    let lower = super::super::stable::integrate(&density, 0.0, 1.5);
    assert!((rician_tails(2.0, 1.5).0 - lower).abs() <= 1e-9);
}

#[test]
fn densities_integrate_to_one() {
    let cases: &[(OptimizedFamily, &[f64], f64, f64)] = &[
        (OptimizedFamily::Beta, &[2.0, 3.0], 0.0, 1.0),
        (OptimizedFamily::BirnbaumSaunders, &[1.5, 0.5], 0.0, 30.0),
        (OptimizedFamily::Burr, &[1.0, 2.0, 1.5], 0.0, 200.0),
        (OptimizedFamily::ExtremeValue, &[1.0, 2.0], -40.0, 15.0),
        (
            OptimizedFamily::GeneralizedExtremeValue,
            &[0.2, 1.0, 0.0],
            -4.9,
            400.0,
        ),
        (OptimizedFamily::GeneralizedPareto, &[-0.25, 1.0], 0.0, 4.0),
        (OptimizedFamily::Logistic, &[0.5, 1.5], -60.0, 60.0),
        (OptimizedFamily::LogLogistic, &[0.0, 0.3], 0.0, 200.0),
        (OptimizedFamily::Nakagami, &[1.5, 2.0], 0.0, 15.0),
        (OptimizedFamily::Rician, &[2.0, 1.0], 0.0, 15.0),
        (
            OptimizedFamily::TLocationScale,
            &[1.0, 2.0, 4.0],
            -2000.0,
            2000.0,
        ),
    ];
    for &(family, parameters, lo, hi) in cases {
        let steps = 400_000;
        let h = (hi - lo) / steps as f64;
        let total: f64 = (0..steps)
            .map(|i| {
                let x = lo + (i as f64 + 0.5) * h;
                let value = family.log_density(x, parameters).exp();
                if value.is_finite() {
                    value * h
                } else {
                    0.0
                }
            })
            .sum();
        assert!((total - 1.0).abs() < 2e-3, "{family:?}: {total}");
    }
    let mass: f64 = (0..2000)
        .map(|k| {
            OptimizedFamily::NegativeBinomial
                .log_density(k as f64, &[3.0, 0.4])
                .exp()
        })
        .sum();
    assert!((mass - 1.0).abs() < 1e-10);
}
