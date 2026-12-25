use super::*;
#[test]
fn actual_bound_steps_and_nonuniform_central_formula() {
    let step = perturbation(
        &DerivativeScaling::default(),
        "fmincon",
        1.0,
        0,
        0.0,
        1.0,
        Difference::Forward,
    )
    .unwrap()
    .unwrap();
    assert!(step.first < 1.0 && step.first >= 0.0 && step.second.is_none());
    assert!(perturbation(
        &DerivativeScaling::default(),
        "fmincon",
        2.0,
        0,
        2.0,
        2.0,
        Difference::Central
    )
    .unwrap()
    .is_none());
    let x = 2.0;
    let h = 0.01;
    let k = -0.003;
    let slope = derivative(
        x * x,
        (x + h) * (x + h),
        Some((x + k) * (x + k)),
        h,
        Some(k),
    )
    .unwrap();
    assert!((slope - 4.0).abs() < 1e-11);
    assert!(derivative(0.0, f64::INFINITY, None, 1.0, None).is_none());
}
