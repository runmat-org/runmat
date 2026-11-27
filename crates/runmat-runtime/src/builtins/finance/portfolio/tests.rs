//! Unit checks of the Portfolio state and solver model. The documented
//! method behavior is covered end to end in `runmat-vm/tests/finance_portfolio.rs`.

use super::solver::{covariance_factor, min_eigenvalue};
use super::state::{Mat, Port};

fn covar() -> Mat {
    Mat::from_cols(2, &[vec![0.04, 0.006], vec![0.006, 0.09]])
}

#[test]
fn portfolio_defaults_match_the_constructor_page() {
    let port = Port::new();
    assert_eq!(port.solver_type, "quadprog");
    assert_eq!(port.solver_type_minlp, "OuterApproximation");
    assert_eq!(port.default_asset_prefix, "Asset");
    assert!(port.num_assets.is_none());
    assert!(port.asset_covar.is_none());
}

#[test]
fn portfolio_covariance_factor_reproduces_the_covariance() {
    let c = covar();
    let f = covariance_factor(&c);
    for i in 0..2 {
        for j in 0..2 {
            let v: f64 = (0..2).map(|k| f.at(i, k) * f.at(j, k)).sum();
            assert!((v - c.at(i, j)).abs() < 1e-12, "({i},{j}): {v}");
        }
    }
    assert!(min_eigenvalue(&c) > 0.0);
}
