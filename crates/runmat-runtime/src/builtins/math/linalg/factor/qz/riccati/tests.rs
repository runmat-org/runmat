use super::*;

fn scalar(value: f64) -> DMatrix<f64> {
    DMatrix::from_element(1, 1, value)
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn ordered_subspace_selects_stabilizing_care_and_dare_branches() {
    let care = solve_owned(
        scalar(-1.0),
        scalar(1.0),
        scalar(1.0),
        scalar(1.0),
        scalar(0.0),
        RiccatiTimeDomain::Continuous,
    )
    .expect("stable CARE subspace");
    assert!((care.solution[(0, 0)] - (2.0_f64.sqrt() - 1.0)).abs() < 1.0e-8);

    let dare = solve_owned(
        scalar(1.0),
        scalar(1.0),
        scalar(1.0),
        scalar(1.0),
        scalar(0.0),
        RiccatiTimeDomain::Discrete,
    )
    .expect("stable DARE subspace");
    assert!((dare.solution[(0, 0)] - (1.0 + 5.0_f64.sqrt()) * 0.5).abs() < 1.0e-8);

    // Q=0 makes the old fixed-point iteration stop at the unstable zero
    // root. An ordered pencil must either select the stabilizing root or
    // explicitly decline; it must never publish zero as stabilizing.
    let weakly_detectable = solve_owned(
        scalar(2.0),
        scalar(1.0),
        scalar(0.0),
        scalar(1.0),
        scalar(0.0),
        RiccatiTimeDomain::Discrete,
    );
    assert!(
        weakly_detectable
            .as_ref()
            .is_ok_and(|solution| (solution.solution[(0, 0)] - 3.0).abs() < 1.0e-8)
            || weakly_detectable.is_err()
    );

    // U0 = [0 1; 1 1] requires an LU row pivot. With U1 = X U0 for
    // X = [2 .5; .5 1], both right-hand columns must survive that pivot.
    let right = [
        c64::new(0.0, 0.0),
        c64::new(1.0, 0.0),
        c64::new(0.5, 0.0),
        c64::new(1.0, 0.0),
        c64::new(1.0, 0.0),
        c64::new(1.0, 0.0),
        c64::new(2.5, 0.0),
        c64::new(1.5, 0.0),
        c64::new(0.0, 0.0),
        c64::new(0.0, 0.0),
        c64::new(0.0, 0.0),
        c64::new(0.0, 0.0),
        c64::new(0.0, 0.0),
        c64::new(0.0, 0.0),
        c64::new(0.0, 0.0),
        c64::new(0.0, 0.0),
    ];
    let solution = real_symmetric_subspace_solution(
        faer::mat::MatRef::from_column_major_slice(&right, 4, 4),
        2,
    )
    .expect("pivoted two-column subspace solve");
    for (row, col, expected) in [(0, 0, 2.0), (0, 1, 0.5), (1, 0, 0.5), (1, 1, 1.0)] {
        assert!((solution[(row, col)] - expected).abs() < 1.0e-12);
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn balanced_pendulum_care_retains_real_symmetric_stabilizing_solution() {
    // Maintained control-systems/pendulum-lqr example. Its semidefinite
    // Q and full-rank controllable (A,B) are a supported CARE, despite the
    // much larger state cost than the dynamics and input coefficients.
    let p = 0.0132;
    let a = DMatrix::from_column_slice(
        4,
        4,
        &[
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            -0.0024 / p,
            0.0,
            -0.006 / p,
            0.0,
            0.035316 / p,
            0.0,
            0.41202 / p,
            0.0,
            0.0,
            1.0,
            0.0,
        ],
    );
    let b = DMatrix::from_column_slice(4, 1, &[0.0, 0.024 / p, 0.0, 0.06 / p]);
    let q = DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![5000.0, 0.0, 100.0, 0.0]));
    let factor = solve_owned(
        a,
        b,
        q,
        DMatrix::from_element(1, 1, 1.0),
        DMatrix::zeros(4, 1),
        RiccatiTimeDomain::Continuous,
    )
    .expect("balanced stable CARE subspace");
    let x = &factor.solution;
    for col in 0..4 {
        for row in 0..4 {
            assert!(x[(row, col)].is_finite());
            assert!((x[(row, col)] - x[(col, row)]).abs() < 1.0e-9);
        }
    }
}
