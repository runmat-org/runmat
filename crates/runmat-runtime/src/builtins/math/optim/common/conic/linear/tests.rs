use super::*;
use clarabel::algebra::CscMatrix;
use clarabel::solver::{NonnegativeConeT, SupportedConeT, ZeroConeT};
use futures::executor::block_on;
struct Fixture {
    a: CscMatrix<f64>,
    b: Vec<f64>,
    f: Vec<f64>,
    cones: Vec<SupportedConeT<f64>>,
}
impl Fixture {
    fn view(&self) -> Model<'_> {
        Model {
            p: None,
            a: &self.a,
            b: &self.b,
            f: &self.f,
            cones: &self.cones,
            identity: runmat_builtins::LINPROG_CATALOG_ENTRY.identity,
            objective_scale: 1.0,
        }
    }
}
fn cooperation() -> ScalarCooperation {
    ScalarCooperation::for_builtin(runmat_builtins::LINPROG_CATALOG_ENTRY.identity, None)
}
#[test]
fn correction_uses_original_signed_singleton_and_equality_bounds() {
    let fixtures = [
        (
            Fixture {
                a: CscMatrix::new(1, 1, vec![0, 1], vec![0], vec![-2.0]),
                b: vec![-3.0],
                f: vec![1.0],
                cones: vec![NonnegativeConeT(1)],
            },
            BigRational::new(3.into(), 2.into()),
        ),
        (
            Fixture {
                a: CscMatrix::new(1, 1, vec![0, 1], vec![0], vec![-2.0]),
                b: vec![-3.0],
                f: vec![1.0],
                cones: vec![ZeroConeT(1)],
            },
            BigRational::new(3.into(), 2.into()),
        ),
    ];
    for (fixture, expected) in fixtures {
        let view = fixture.view();
        let mut work = cooperation();
        let certificates = block_on(LinearCertificates::borrow(&view, &mut work))
            .unwrap()
            .unwrap();
        assert!(!certificates.is_infeasible());
        let bound = block_on(certificates.lower_bound(&[0.0], &mut work))
            .unwrap()
            .unwrap();
        assert_eq!(bound.value(), &expected);
    }
}

#[test]
fn original_row_enclosure_is_exact_and_uses_both_equality_orientations() {
    block_on(async {
        // -3*x + 6*y = -1 with x >= 0 and y <= 0. Reversing the
        // equality proves x <= 1/3 and y >= -1/6 using exact coefficients.
        let fixture = Fixture {
            a: CscMatrix::new(
                3,
                2,
                vec![0, 2, 4],
                vec![0, 1, 0, 2],
                vec![-3., -1., 6., 1.],
            ),
            b: vec![-1., 0., 0.],
            f: vec![0., 0.],
            cones: vec![ZeroConeT(1), NonnegativeConeT(2)],
        };
        let view = fixture.view();
        let mut work = cooperation();
        let proof = LinearCertificates::borrow(&view, &mut work)
            .await
            .unwrap()
            .unwrap();
        let enclosure = proof.coordinate_enclosure(&mut work).await.unwrap();
        assert_eq!(enclosure[0].lower, Some(BigRational::zero()));
        assert_eq!(
            enclosure[0].upper,
            Some(BigRational::new(1.into(), 3.into()))
        );
        assert_eq!(
            enclosure[1].lower,
            Some(BigRational::new((-1).into(), 6.into()))
        );
        assert_eq!(enclosure[1].upper, Some(BigRational::zero()));

        // Without y <= 0 the same row is no longer a compactness proof.
        let open = Fixture {
            a: CscMatrix::new(2, 2, vec![0, 2, 3], vec![0, 1, 0], vec![-3., -1., 6.]),
            b: vec![-1., 0.],
            cones: vec![ZeroConeT(1), NonnegativeConeT(1)],
            f: fixture.f.clone(),
        };
        let open_view = open.view();
        let proof = LinearCertificates::borrow(&open_view, &mut work)
            .await
            .unwrap()
            .unwrap();
        let enclosure = proof.coordinate_enclosure(&mut work).await.unwrap();
        assert_eq!(enclosure[0].upper, None);
        assert_eq!(enclosure[1].upper, None);
    });
}

#[test]
fn positive_definite_cap_bounds_an_unbounded_shortable_affine_set() {
    use super::super::{
        convexity::{cap_coordinate_square_bound, outward_radius},
        quadratic_cap::QuadraticCap,
    };

    block_on(async {
        // w1 + w2 = 1 and neither weight has a sign/bound restriction.
        // With H = [[1, 2], [2, 5]], variance is (1 + w2)^2 + w2^2.
        // A unit cap needs -1 <= w2 <= 0, so max w1 is exactly [2,-1].
        let fixture = Fixture {
            a: CscMatrix::new(1, 2, vec![0, 1, 2], vec![0, 0], vec![1., 1.]),
            b: vec![1.],
            f: vec![-1., 0.],
            cones: vec![ZeroConeT(1)],
        };
        let original = fixture.view();
        let mut work = cooperation();
        let linear = LinearCertificates::borrow(&original, &mut work)
            .await
            .unwrap()
            .unwrap();
        assert!(linear
            .coordinate_enclosure(&mut work)
            .await
            .unwrap()
            .iter()
            .all(|bound| bound.lower.is_none() && bound.upper.is_none()));

        let covariance = |last_diagonal| {
            CscMatrix::new(
                2,
                2,
                vec![0, 1, 3],
                vec![0, 0, 1],
                vec![1., 2., last_diagonal],
            )
        };
        let upper = covariance(5.);
        let limit = BigRational::from_integer(1.into());
        let bound = cap_coordinate_square_bound(&upper, &limit, original.identity, &mut work)
            .await
            .unwrap()
            .unwrap();
        // The exact Schur pivots are both one and U^-1 has row sum three.
        assert_eq!(bound, BigRational::from_integer(9.into()));
        assert_eq!(
            outward_radius(&limit, 1., &bound, original.identity, &mut work)
                .await
                .unwrap(),
            Some(3.),
        );
        let cap = QuadraticCap::borrow(&original, &upper, 1., &mut work)
            .await
            .unwrap()
            .unwrap();
        let exact = |value: i32| BigRational::from_integer(value.into());
        let optimum = [exact(2), exact(-1)];
        assert!(cap.satisfies_cap(&optimum, &mut work).await.unwrap());
        assert!(optimum.iter().all(|weight| weight * weight <= bound));
        assert!(!cap
            .satisfies_cap(&[exact(3), exact(-2)], &mut work)
            .await
            .unwrap());

        // A zero pivot cannot issue a positive-definite coordinate bound;
        // neither can an indefinite original covariance.
        for last_diagonal in [4., 3.] {
            assert!(cap_coordinate_square_bound(
                &covariance(last_diagonal),
                &limit,
                original.identity,
                &mut work,
            )
            .await
            .unwrap()
            .is_none());
        }
    });
}

#[test]
fn original_quadratic_cap_bounds_rank_deficient_holdings_and_zero_risk_trades() {
    use super::super::quadratic_cap::QuadraticCap;

    block_on(async {
        // x = [holding1, holding2, buy1, sell1]. Holding1 - buy1 + sell1 = 0.
        // The rank-one risk is (holding1 + holding2)^2, independent of trades.
        let fixture = Fixture {
            a: CscMatrix::new(
                5,
                4,
                vec![0, 2, 3, 5, 7],
                vec![0, 1, 2, 0, 3, 0, 4],
                vec![1., -1., -1., -1., -1., 1., -1.],
            ),
            b: vec![0.; 5],
            f: vec![-2., -1., 0.5, 0.5],
            cones: vec![ZeroConeT(1), NonnegativeConeT(4)],
        };
        let view = fixture.view();
        let upper = CscMatrix::new(4, 4, vec![0, 1, 3, 3, 3], vec![0, 0, 1], vec![1., 1., 1.]);
        let mut work = cooperation();
        let cap = QuadraticCap::borrow(&view, &upper, 0.5, &mut work)
            .await
            .unwrap()
            .unwrap();
        let dual = [0.5, 0., 0., 0., 0.];
        let multiplier = BigRational::new(3.into(), 2.into());
        let point = |values: [f64; 4]| values.map(|value| BigRational::from_float(value).unwrap());
        let optimal = point([0.5, 0., 0.5, 0.]);
        let best = BigRational::new((-3).into(), 4.into());
        let receipt = cap
            .verify(&optimal, &dual, &multiplier, &mut work)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(receipt.objective, best);
        assert_eq!(receipt.lower_bound, best);

        let third = BigRational::new(1.into(), 3.into());
        let sixth = BigRational::new(1.into(), 6.into());
        let suboptimal = [third.clone(), sixth, third, BigRational::zero()];
        let receipt = cap
            .verify(&suboptimal, &dual, &multiplier, &mut work)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(receipt.lower_bound, best);
        assert_eq!(receipt.objective, BigRational::new((-2).into(), 3.into()));

        let above = (0.5_f64).next_up();
        let outside = point([above, 0., above, 0.]);
        let invalid_trade = point([0.5, 0., 0., 0.]);
        assert!(!cap.satisfies_cap(&outside, &mut work).await.unwrap());
        assert!(cap.satisfies_cap(&invalid_trade, &mut work).await.unwrap());
        for invalid in [outside, invalid_trade] {
            assert!(cap
                .verify(&invalid, &dual, &multiplier, &mut work)
                .await
                .unwrap()
                .is_none());
        }
        let negative = BigRational::from_integer((-1).into());
        assert!(cap
            .verify(&optimal, &dual, &negative, &mut work)
            .await
            .unwrap()
            .is_none());
        assert!(cap
            .verify(&optimal, &dual, &BigRational::zero(), &mut work)
            .await
            .unwrap()
            .is_none());
        // Squaring this radius in binary64 would give zero, while the
        // exact cap multiplier lies above binary64's finite range.
        let tiny = f64::from_bits(1);
        let cap = QuadraticCap::borrow(&view, &upper, tiny, &mut work)
            .await
            .unwrap()
            .unwrap();
        let radius = BigRational::from_float(tiny).unwrap();
        let multiplier = BigRational::new(3.into(), 4.into()) / &radius;
        let receipt = cap
            .verify(&point([tiny, 0., tiny, 0.]), &dual, &multiplier, &mut work)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            receipt.objective,
            BigRational::new((-3).into(), 2.into()) * radius
        );
        assert_eq!(receipt.objective, receipt.lower_bound);
        let above = tiny.next_up();
        assert!(!cap
            .satisfies_cap(&point([above, 0., above, 0.]), &mut work)
            .await
            .unwrap());

        let indefinite = CscMatrix::new(4, 4, vec![0, 1, 3, 3, 3], vec![0, 0, 1], vec![1., 2., 1.]);
        assert!(QuadraticCap::borrow(&view, &indefinite, 0.5, &mut work)
            .await
            .unwrap()
            .is_none());
    });
}
#[test]
fn absent_or_conflicting_bounds_do_not_manufacture_finite_corrections() {
    let free = Fixture {
        a: CscMatrix::zeros((0, 1)),
        b: vec![],
        f: vec![1.0],
        cones: vec![],
    };
    let view = free.view();
    let mut work = cooperation();
    let certificates = block_on(LinearCertificates::borrow(&view, &mut work))
        .unwrap()
        .unwrap();
    assert!(!certificates.is_infeasible());
    assert!(block_on(certificates.lower_bound(&[], &mut work))
        .unwrap()
        .is_none());
    let conflict = Fixture {
        a: CscMatrix::new(2, 1, vec![0, 2], vec![0, 1], vec![-1.0, 1.0]),
        b: vec![-2.0, 1.0],
        f: vec![1.0],
        cones: vec![NonnegativeConeT(2)],
    };
    let view = conflict.view();
    let certificates = block_on(LinearCertificates::borrow(&view, &mut work))
        .unwrap()
        .unwrap();
    assert!(certificates.is_infeasible());
    let weights = block_on(certificates.infeasibility_certificate(&mut work))
        .unwrap()
        .unwrap();
    assert_eq!(weights, vec![BigRational::from_integer(1.into()); 2]);
    assert!(block_on(certificates.lower_bound(&[0.0, 0.0], &mut work))
        .unwrap()
        .is_none());
}

#[test]
fn retained_contradiction_weights_cancel_original_signed_rows_exactly() {
    for fixture in [
        Fixture {
            a: CscMatrix::zeros((1, 1)),
            b: vec![2.],
            f: vec![0.],
            cones: vec![ZeroConeT(1)],
        },
        Fixture {
            a: CscMatrix::zeros((1, 1)),
            b: vec![-2.],
            f: vec![0.],
            cones: vec![NonnegativeConeT(1)],
        },
        Fixture {
            a: CscMatrix::new(2, 1, vec![0, 2], vec![0, 1], vec![-3., 2.]),
            b: vec![-6., 3.],
            f: vec![0.],
            cones: vec![ZeroConeT(1), NonnegativeConeT(1)],
        },
    ] {
        let view = fixture.view();
        let mut work = cooperation();
        let certificates = block_on(LinearCertificates::borrow(&view, &mut work))
            .unwrap()
            .unwrap();
        let weights = block_on(certificates.infeasibility_certificate(&mut work))
            .unwrap()
            .unwrap();
        let numerical = vec![0.; view.b.len()];
        assert!(block_on(terminal::primal_infeasible(&view, &numerical, &mut work)).unwrap());
        assert!(!block_on(terminal::primal_infeasible_satisfying(
            &view,
            &numerical,
            &mut work,
            async |_: &[BigRational], _: &mut ScalarCooperation| Ok(false),
        ))
        .unwrap());
        for column in 0..view.a.n {
            let sum: BigRational = (view.a.colptr[column]..view.a.colptr[column + 1])
                .map(|entry| {
                    BigRational::from_float(view.a.nzval[entry]).unwrap()
                        * &weights[view.a.rowval[entry]]
                })
                .sum();
            assert!(sum.is_zero());
        }
        let rhs: BigRational = view
            .b
            .iter()
            .zip(&weights)
            .map(|(&rhs, weight)| BigRational::from_float(rhs).unwrap() * weight)
            .sum();
        assert!(rhs.is_negative());
        assert!(weights
            .iter()
            .enumerate()
            .all(|(row, value)| certificates.equalities[row] || !value.is_negative()));
    }
}
#[test]
fn later_recovery_stronger_bound_is_not_hidden_by_first_finite_dyadic() {
    let fixture = Fixture {
        a: CscMatrix::new(2, 1, vec![0, 2], vec![0, 1], vec![-3.0, 1.0]),
        b: vec![-1.0, 100.0],
        f: vec![1.0],
        cones: vec![NonnegativeConeT(2)],
    };
    let view = fixture.view();
    let mut work = cooperation();
    let certificates = block_on(LinearCertificates::borrow(&view, &mut work))
        .unwrap()
        .unwrap();
    let bound = block_on(certificates.lower_bound(&[(1.0_f64 / 3.0).next_up(), 0.0], &mut work))
        .unwrap()
        .unwrap();
    assert_eq!(bound.value(), &BigRational::new(1.into(), 3.into()));
}
#[test]
fn equality_dual_signs_and_all_added_bound_rows_are_in_original_stationarity() {
    let fixture = Fixture {
        a: CscMatrix::new(3, 1, vec![0, 3], vec![0, 1, 2], vec![-2.0, -1.0, 1.0]),
        b: vec![-3.0, -1.0, 2.0],
        f: vec![1.0],
        cones: vec![ZeroConeT(1), NonnegativeConeT(2)],
    };
    let view = fixture.view();
    let mut work = cooperation();
    let certificates = block_on(LinearCertificates::borrow(&view, &mut work))
        .unwrap()
        .unwrap();
    // Negative equality multipliers are free; negative inequality proposals
    // project to zero only with their exact remaining residual retained.
    let bound = block_on(certificates.lower_bound(&[-2.0, -5.0, -3.0], &mut work))
        .unwrap()
        .unwrap();
    assert_eq!(bound.value(), &BigRational::new(3.into(), 2.into()));
}
#[test]
fn exact_primal_check_and_objective_share_original_terminal_owner() {
    let fixture = Fixture {
        a: CscMatrix::new(1, 1, vec![0, 1], vec![0], vec![3.0]),
        b: vec![1.0],
        f: vec![2.0],
        cones: vec![ZeroConeT(1)],
    };
    let view = fixture.view();
    let mut work = cooperation();
    let point = vec![BigRational::new(1.into(), 3.into())];
    assert!(block_on(terminal::feasible_rational_point(&view, &point, &mut work)).unwrap());
    assert_eq!(
        block_on(objective(&view, &point, &mut work)).unwrap(),
        Some(BigRational::new(2.into(), 3.into()))
    );
    assert!(!block_on(terminal::feasible_rational_point(
        &view,
        &[BigRational::zero()],
        &mut work
    ))
    .unwrap());
}
