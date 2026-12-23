//! Adaptive fitting on networks with known S-parameters.
use super::*;
use std::f64::consts::PI;

const R0: f64 = 50.0;

fn i() -> c64 {
    c64::new(0.0, 1.0)
}

/// Series resonator with loss, in series with a 1 nH feed: a one-port.
fn resonator(f: f64) -> Vec<Vec<c64>> {
    let w = 2.0 * PI * f;
    let (r, l, c) = (30.0, 20e-9, 0.05e-12);
    let z = r + i() * w * (l + 1e-9) + (i() * w * c).inv();
    vec![vec![(z - R0) / (z + R0)]]
}

/// Lossless two-port ladder: series L, shunt series-LC trap, series L.
fn ladder(f: f64) -> Vec<Vec<c64>> {
    let w = 2.0 * PI * f;
    let one = c64::new(1.0, 0.0);
    let series = i() * w * 2.0e-9;
    let shunt = (i() * w * 1.5e-9 + (i() * w * 0.4e-12).inv()).inv();
    // ABCD of series · shunt · series.
    let a = one + series * shunt;
    let b = series * (one + a);
    let c = shunt;
    let d = a;
    let sum = a + b / R0 + c * R0 + d;
    vec![
        vec![(a + b / R0 - c * R0 - d) / sum, 2.0 * one / sum],
        vec![2.0 * one / sum, (-a + b / R0 - c * R0 + d) / sum],
    ]
}

fn exact(source: fn(f64) -> Vec<Vec<c64>>) -> impl FnMut(&[f64]) -> PerFrequency<Vec<Vec<c64>>> {
    move |frequencies| frequencies.iter().map(|&f| Ok(source(f))).collect()
}

fn worst_error(fit: &AdaptiveFit, source: fn(f64) -> Vec<Vec<c64>>, band: [f64; 2]) -> f64 {
    (0..=2000)
        .map(|k| band[0] + (band[1] - band[0]) * f64::from(k) / 2000.0)
        .map(|f| largest_difference(&fit.network.evaluate(f), &source(f)))
        .fold(0.0, f64::max)
}

#[test]
fn a_resonance_is_found_from_few_samples_and_the_model_is_causal_and_passive() {
    let band = [4e9, 6e9]; // resonance at 4.91 GHz, Q about 8 with the source
    let fit = adaptive_fit(
        band[0],
        band[1],
        &AdaptiveSweepOptions::default(),
        exact(resonator),
    )
    .unwrap();
    let error = worst_error(&fit, resonator, band);
    eprintln!(
        "resonator: {} solves, order {}, worst error {error:.2e}, residual {:.2e}",
        fit.sampled_hz.len(),
        fit.network.order(),
        fit.residual
    );
    assert!(fit.converged && fit.sampled_hz.len() <= 10);
    assert!(error < 1e-3);
    assert!(fit.network.poles_rad_per_s().iter().all(|p| p.re < 0.0));
    assert!(fit.passivity.passive, "{:?}", fit.passivity);
}

#[test]
fn a_lossless_two_port_stays_reciprocal_and_becomes_passive() {
    let band = [2e9, 12e9]; // trap at 6.5 GHz
    let options = AdaptiveSweepOptions {
        tolerance: 1e-3,
        ..Default::default()
    };
    let fit = adaptive_fit(band[0], band[1], &options, exact(ladder)).unwrap();
    let error = worst_error(&fit, ladder, band);
    eprintln!(
        "ladder: {} solves, order {}, worst error {error:.2e}, sigma {:.9} at {:.3e} Hz",
        fit.sampled_hz.len(),
        fit.network.order(),
        fit.passivity.largest_singular_value,
        fit.passivity.at_hz
    );
    assert!(fit.converged, "{:?}", fit.measured_errors);
    assert!(error < 2e-3);
    assert!(fit.passivity.passive);
    for k in 0..=3000 {
        let s = fit.network.evaluate(1e7 * f64::from(k) * 1.5);
        assert!((s[0][1] - s[1][0]).norm() < 1e-9);
        for column in 0..2 {
            let gain: f64 = (0..2).map(|row| s[row][column].norm_sqr()).sum();
            assert!(gain <= 1.0 + 1e-8, "{gain}");
        }
    }
}

#[test]
fn enforcement_removes_a_violation_with_a_small_change() {
    // A nearly lossless reflection with noise of 1e-3 crosses one.
    let noisy = |f: f64| {
        let w = 2.0 * PI * f;
        let z = c64::new(0.02, 0.0) + i() * w * 3e-9 + (i() * w * 0.5e-12).inv();
        let bump = 1.0 + 1e-3 * (f / 1e9 * 5.0).sin();
        vec![vec![(z - R0) / (z + R0) * bump]]
    };
    let frequencies: Vec<f64> = (0..15).map(|k| 3e9 + 0.2e9 * f64::from(k)).collect();
    let data: Vec<_> = frequencies.iter().map(|&f| noisy(f)).collect();
    let raw = fit::best_fit(&frequencies, &data, 1e-2).unwrap();
    let raw = if passivity::assess(&raw).unwrap().passive {
        // Scale the reflection up if this fit happened to average the bumps away.
        let mut scaled = raw;
        for c in scaled.coefficients.iter_mut().flatten() {
            *c *= 1.002;
        }
        scaled
    } else {
        raw
    };
    let before = passivity::assess(&raw).unwrap();
    assert!(!before.passive);
    let band: Vec<f64> = (0..101).map(|k| 3e9 + 0.028e9 * f64::from(k)).collect();
    let (fixed, change) = enforcement::enforce(&raw, &band, 2e-2).unwrap();
    let after = passivity::assess(&fixed).unwrap();
    eprintln!("enforcement: sigma {before:?} -> {after:?}");
    assert!(after.passive);
    assert!(change < 2e-2, "{change}");
}

/// Two inductive irises 18 mm apart in WR-90 with 21 mm of guide outside each: a cavity
/// resonance near 10 GHz. β(f) is not rational, so the fit needs poles outside the band.
fn iris_cavity(f: f64) -> Vec<Vec<c64>> {
    let k = 2.0 * PI * f / 299_792_458.0;
    let beta = (k * k - (PI / 22.86e-3).powi(2)).sqrt();
    let one = c64::new(1.0, 0.0);
    // Normalized shunt reactance proportional to a/λg.
    let y = (i() * 0.05 * beta / 138.0).inv();
    let line = |z: f64| {
        let (s, c) = (beta * z).sin_cos();
        [[c * one, i() * s], [i() * s, c * one]]
    };
    let iris = [[one, 0.0 * one], [y, one]];
    let times = |a: [[c64; 2]; 2], b: [[c64; 2]; 2]| {
        [0, 1].map(|r| [0, 1].map(|q| a[r][0] * b[0][q] + a[r][1] * b[1][q]))
    };
    let m = [iris, line(18e-3), iris, line(21e-3)]
        .into_iter()
        .fold(line(21e-3), times);
    let [[a, b], [c, d]] = m;
    let sum = a + b + c + d;
    vec![
        vec![(a + b - c - d) / sum, 2.0 * one / sum],
        vec![2.0 * one / sum, (-a + b - c + d) / sum],
    ]
}

#[test]
fn a_dispersive_cavity_with_poles_outside_the_band_becomes_passive() {
    let band = [8.5e9, 11.5e9];
    let fit = adaptive_fit(
        band[0],
        band[1],
        &AdaptiveSweepOptions::default(),
        exact(iris_cavity),
    )
    .unwrap();
    let error = worst_error(&fit, iris_cavity, band);
    eprintln!(
        "iris cavity: {} solves, order {}, worst error {error:.2e}, residual {:.2e}, {:?}",
        fit.sampled_hz.len(),
        fit.network.order(),
        fit.residual,
        fit.passivity
    );
    assert!(fit.converged, "{:?}", fit.measured_errors);
    assert!(error < 1e-3);
    assert!(fit.passivity.passive);
}

#[test]
fn narrow_and_invalid_requests_are_rejected() {
    let options = AdaptiveSweepOptions::default();
    assert!(adaptive_fit(2e9, 1e9, &options, exact(resonator)).is_err());
    let few = AdaptiveSweepOptions {
        initial_samples: 2,
        ..options
    };
    assert!(adaptive_fit(1e9, 2e9, &few, exact(resonator)).is_err());
}

#[test]
fn failed_frequencies_are_reported_and_the_rest_still_fit() {
    let band = [4.5e9, 5.5e9];
    let options = AdaptiveSweepOptions::default();
    let failing = |f: f64| (f - 4.75e9).abs() < 1.0 || (f - 5.03e9).abs() < 5e6;
    let source = move |frequencies: &[f64]| -> PerFrequency<Vec<Vec<c64>>> {
        let solve = |&f: &f64| match failing(f) {
            true => Err(FullWaveError::Solve("no solution".into())),
            false => Ok(resonator(f)),
        };
        frequencies.iter().map(solve).collect()
    };
    let fit = adaptive_fit(band[0], band[1], &options, source).unwrap();
    assert!(fit.converged);
    assert!(fit.failed.iter().any(|(f, _)| (f - 4.75e9).abs() < 1.0));
    assert!(fit.failed.iter().all(|(f, _)| failing(*f)));
    assert!(fit.sampled_hz.iter().all(|&f| !failing(f)));
    assert!(worst_error(&fit, resonator, band) < 2e-3);
    let nothing = |frequencies: &[f64]| -> PerFrequency<Vec<Vec<c64>>> {
        let failed = |_: &f64| Err(FullWaveError::Solve("no solution".into()));
        frequencies.iter().map(failed).collect()
    };
    assert!(adaptive_fit(band[0], band[1], &options, nothing).is_err());
}
