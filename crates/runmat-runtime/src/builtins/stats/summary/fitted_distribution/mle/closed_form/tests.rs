use super::*;

fn run(family: ClosedFamily, data: &[f64], trials: Option<&[f64]>) -> ClosedFit {
    fit(
        family,
        Observations {
            data,
            frequency: None,
            trials,
            mu: None,
        },
        0.05,
        true,
        &|| Ok(()),
    )
    .expect("closed-form fit")
}

#[test]
fn closed_form_estimates_and_exact_intervals() {
    let binomial = run(ClosedFamily::Binomial, &[3.0, 5.0], Some(&[10.0]));
    assert_eq!(binomial.parameters, vec![0.4]);
    let [lo, hi] = binomial.interval.unwrap()[..] else {
        panic!()
    };
    // Clopper-Pearson bounds solve the two binomial tail equations.
    assert!((distribution_math::regularized_beta(lo, 8.0, 13.0) - 0.025).abs() < 1e-12);
    assert!((1.0 - distribution_math::regularized_beta(hi, 9.0, 12.0) - 0.025).abs() < 1e-12);

    let all = run(ClosedFamily::Bernoulli, &[1.0, 1.0], None);
    assert_eq!(all.interval.unwrap()[1], 1.0);

    let rayleigh = run(ClosedFamily::Rayleigh, &[1.0, 2.0, 2.0], None);
    assert!((rayleigh.parameters[0] - 1.5f64.sqrt()).abs() < 1e-15);

    let uniform = run(ClosedFamily::Uniform, &[2.0, 4.0], None);
    let spread = 2.0 / 0.05f64.sqrt();
    assert_eq!(
        uniform.interval.unwrap(),
        vec![4.0 - spread, 2.0, 4.0, 2.0 + spread]
    );

    let unid = run(ClosedFamily::DiscreteUniform, &[3.0, 7.0], None);
    assert_eq!(
        unid.interval.unwrap(),
        vec![7.0, (7.0 / 0.05f64.sqrt()).floor()]
    );

    let ig = run(ClosedFamily::InverseGaussian, &[1.0, 2.0, 4.0], None);
    let mu = 7.0 / 3.0;
    let lambda = 3.0 / (1.75 - 3.0 / mu);
    assert!((ig.parameters[0] - mu).abs() < 1e-14 && (ig.parameters[1] - lambda).abs() < 1e-12);
}
