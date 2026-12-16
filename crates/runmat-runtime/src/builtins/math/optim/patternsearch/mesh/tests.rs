use super::*;

fn parameters() -> Parameters {
    Parameters {
        initial: 1.0,
        maximum: f64::INFINITY,
        expansion: 2.0,
        contraction: 0.5,
        tolerance: 1e-6,
        rotate: true,
        accelerate: false,
    }
}

#[test]
fn adaptive_mesh_keeps_initial_scale_and_selected_search_transitions() {
    use runmat_builtins::OptimPatternPoll;
    let mut controls = parameters();
    controls.initial = 0.3;
    controls.maximum = 0.1;
    controls.expansion = 2.0;
    controls.tolerance = 0.2;
    let mut maximal = Mesh::for_method(controls, OptimPatternPoll::MadsMaximal, 3).unwrap();
    assert_eq!(maximal.size(), 0.3);
    assert_eq!(
        maximal.unsuccessful(Basis::Maximal, false),
        Update::Continue
    );
    assert_eq!(maximal.size(), 0.075);
    assert_eq!(maximal.poll_measure(), 0.075_f64.sqrt());
    assert_eq!(maximal.successful(), Update::Continue);
    assert_eq!(maximal.size(), 0.3);

    let mut minimal = Mesh::for_method(controls, OptimPatternPoll::MadsMinimal, 3).unwrap();
    assert_eq!(minimal.poll_measure(), 3.0 * 0.3_f64.sqrt());
    assert_eq!(
        minimal.unsuccessful(Basis::Minimal, false),
        Update::Continue
    );
    assert_eq!(minimal.poll_measure(), 3.0 * 0.075_f64.sqrt());
    assert_eq!(
        minimal.successful_search(OptimPatternPoll::GpsMaximal),
        Update::Continue
    );
    assert_eq!(minimal.size(), 0.1);
    assert_eq!(minimal.successful(), Update::Continue);
    assert_eq!(minimal.size(), 0.4);
    minimal
        .reconfigure_for(controls, OptimPatternPoll::MadsMinimal, 3)
        .unwrap();
    assert_eq!(minimal.size(), 0.4);
    assert_eq!(minimal.sign(), 1.0);

    controls.initial = f64::from_bits(1);
    controls.tolerance = 0.0;
    let mut exhausted = Mesh::for_method(controls, OptimPatternPoll::MadsMaximal, 1).unwrap();
    assert_eq!(
        exhausted.unsuccessful(Basis::Maximal, false),
        Update::Numerical
    );
    assert_eq!(exhausted.size(), f64::from_bits(1));
}

#[test]
fn classic_mesh_and_positive_bases() {
    let mut mesh = Mesh::new(parameters()).unwrap();
    assert_eq!(mesh.successful(), Update::Continue);
    assert_eq!(mesh.size(), 2.0);
    assert_eq!(mesh.unsuccessful(Basis::Maximal, false), Update::Continue);
    assert_eq!(mesh.size(), 1.0);
    assert_eq!(direction(Basis::Maximal, 2, 2, 1.0).unwrap(), [-1.0, 0.0]);
    assert_eq!(direction(Basis::Minimal, 2, 2, -1.0).unwrap(), [1.0, 1.0]);
    assert!(direction(Basis::Maximal, usize::MAX, 0, 1.0).is_err());
    let mut invalid = parameters();
    invalid.contraction = 1.0;
    assert!(Mesh::new(invalid).is_none());
    let mut invalid = parameters();
    invalid.maximum = 0.0;
    assert!(Mesh::new(invalid).is_none());

    let mut rotation = parameters();
    rotation.initial = rotation.tolerance * 1e-3;
    let mut mesh = Mesh::new(rotation).unwrap();
    assert_eq!(mesh.unsuccessful(Basis::Minimal, false), Update::Continue);
    assert_eq!(mesh.sign(), -1.0);
    assert_eq!(
        mesh.unsuccessful(Basis::Minimal, false),
        Update::BelowTolerance
    );
    let mut mesh = Mesh::new(rotation).unwrap();
    assert_eq!(
        mesh.unsuccessful(Basis::Minimal, true),
        Update::BelowTolerance
    );
    assert_eq!(mesh.sign(), 1.0);
}
