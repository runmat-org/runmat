use super::*;
#[test]
fn transient_legacy_precedence_keeps_both_real_stopping_controls() {
    for solver in [Solver::Fminimax, Solver::Fgoalattain, Solver::Lsqnonlin] {
        let mut state = default_options(None, solver).unwrap();
        state.set_with_origin(
            OptimOptionField::TolFun,
            Value::Num(1e-4),
            state::OptionOrigin::Explicit,
        );
        normalize(None, solver, &mut state).unwrap();
        assert!(state.get(OptimOptionField::TolFun).is_none());
        for field in [
            OptimOptionField::FunctionTolerance,
            OptimOptionField::OptimalityTolerance,
        ] {
            assert_eq!(state.get(field), Some(&Value::Num(1e-4)));
        }
        state.set_with_origin(
            OptimOptionField::TolFun,
            Value::Num(1e-3),
            state::OptionOrigin::Imported,
        );
        state.set_with_origin(
            OptimOptionField::FunctionTolerance,
            Value::Num(1e-5),
            state::OptionOrigin::Explicit,
        );
        normalize(None, solver, &mut state).unwrap();
        assert_eq!(
            state.get(OptimOptionField::FunctionTolerance),
            Some(&Value::Num(1e-5))
        );
        state.set_with_origin(
            OptimOptionField::TolFun,
            Value::Num(1e-2),
            state::OptionOrigin::Explicit,
        );
        assert!(normalize(None, solver, &mut state).is_err());
    }
}
