use super::*;

#[test]
fn mle_shape_solver_does_not_publish_the_iteration_cap() {
    let profile = ShapeProfile {
        name: "shape fixture",
        iterations: 1,
        step_tolerance: 1e-12,
        increasing: true,
    };
    let evaluate = |shape: f64| {
        Ok(ShapeScore {
            score: shape * shape - 2.0,
            slope: 2.0 * shape,
            residual_scale: 2.0,
        })
    };
    let poll = || Ok(());
    assert_eq!(
        profile
            .solve(4.0, FitPurpose::Fitdist, evaluate, &poll)
            .unwrap(),
        2.25
    );
    let error = profile
        .solve(4.0, FitPurpose::Mle, evaluate, &poll)
        .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:mle:Numerical"));
}
