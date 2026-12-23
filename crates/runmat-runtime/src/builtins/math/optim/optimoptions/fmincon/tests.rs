use super::*;
#[test]
fn numeric_empty_resets_known_defaults_under_actual_selected_algorithm() {
    use OptimOptionField::*;
    let mut state = default_options(None, Solver::Fmincon).unwrap();
    state.set_with_origin(
        Algorithm,
        crate::builtins::math::optim::common::output_callback::empty(None).unwrap(),
        state::OptionOrigin::Explicit,
    );
    normalize(None, &mut state).unwrap();
    assert_eq!(
        algorithm_value(Solver::Fmincon, state.get(Algorithm).unwrap()).unwrap(),
        OptimAlgorithm::InteriorPoint
    );
    state.set_with_origin(Algorithm, Value::from("sqp"), state::OptionOrigin::Explicit);
    state.set_with_origin(
        MaxIter,
        crate::builtins::math::optim::common::output_callback::empty(None).unwrap(),
        state::OptionOrigin::Explicit,
    );
    normalize(None, &mut state).unwrap();
    assert_eq!(state.get(MaxIter), Some(&Value::Num(400.0)));
    assert!(matches!(state.get(MaxFunEvals),Some(Value::Tensor(value))if value.is_empty()));
}

#[test]
fn reflective_defaults_and_legacy_function_criterion_are_independent() {
    use OptimOptionField::*;
    let mut state = default_options(None, Solver::Fmincon).unwrap();
    state.set_with_origin(
        Algorithm,
        Value::from("trust-region-reflective"),
        state::OptionOrigin::Explicit,
    );
    state.set_with_origin(TolFun, Value::Num(2e-5), state::OptionOrigin::Explicit);
    state.set_with_origin(
        OptimalityTolerance,
        Value::Num(3e-7),
        state::OptionOrigin::Explicit,
    );
    normalize(None, &mut state).unwrap();
    assert_eq!(state.get(FunctionTolerance), Some(&Value::Num(2e-5)));
    assert_eq!(state.get(OptimalityTolerance), Some(&Value::Num(3e-7)));
    assert_eq!(state.get(TolPCG), Some(&Value::Num(0.1)));
    assert_eq!(state.get(PrecondBandWidth), Some(&Value::Num(0.0)));
    assert_eq!(state.get(MaxIter), Some(&Value::Num(400.0)));
    assert!(matches!(state.get(MaxPCGIter),Some(Value::Tensor(value))if value.is_empty()));
    assert!(state.get(TolFun).is_none());
}
