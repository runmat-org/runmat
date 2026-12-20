use super::*;
use futures::executor::block_on;

#[test]
fn switches_reject_missing_without_conflating_literal_text() {
    for (element, expected) in [
        (runmat_value::StringElement::text("on"), Some(true)),
        (runmat_value::StringElement::text("off"), Some(false)),
        (runmat_value::StringElement::text("<missing>"), None),
        (runmat_value::StringElement::Missing, None),
    ] {
        let scalar = Value::String(element.clone());
        let array = Value::StringArray(
            runmat_value::StringArray::from_elements_unbounded(vec![element], vec![1, 1]).unwrap(),
        );
        for value in [scalar, array] {
            assert_eq!(switch_value("fsolve", "FunValCheck", &value).ok(), expected);
        }
    }
}

#[test]
fn preparation_preserves_public_keys_and_ignores_unconsumed_controls() {
    let mut options = runmat_value::UnboundedStructValueBuilder::new();
    options.insert("StepTolerance", Value::Num(0.125));
    options.insert("Algorithm", Value::Num(42.0));
    options.insert(
        "UnknownResidentLikeField",
        Value::String("untouched".into()),
    );
    let mut cooperation = ScalarCooperation::new(OptimSolver::Fsolve, None);
    let options = options.finish();
    let prepared = block_on(prepare_solver_options(
        OptimSolver::Fsolve,
        Some(options),
        None,
        None,
        None,
        &mut cooperation,
    ))
    .unwrap()
    .unwrap();
    assert!(matches!(
        prepared.structure().fields.get("StepTolerance"),
        Some(Value::Num(0.125))
    ));
    assert!(matches!(
        prepared.structure().fields.get("Algorithm"),
        Some(Value::Num(42.0))
    ));
    assert!(
        matches!(prepared.structure().fields.get("UnknownResidentLikeField"), Some(Value::String(value)) if value == "untouched")
    );
    assert!(prepared.structure().fields.get("TolX").is_none());
}
#[test]
fn derivative_scaling_is_selected_only_for_missing_derivatives() {
    let mut fields = runmat_value::UnboundedStructValueBuilder::new();
    fields.insert("SpecifyObjectiveGradient", Value::Bool(true));
    fields.insert("FiniteDifferenceStepSize", Value::from("dormant"));
    fields.insert("TypicalX", Value::Num(-1.0));
    let fields = fields.finish();
    let mut cooperation = ScalarCooperation::new(OptimSolver::Fsolve, None);
    let prepared = block_on(prepare_solver_options(
        OptimSolver::Fsolve,
        Some(fields.clone()),
        None,
        None,
        None,
        &mut cooperation,
    ))
    .unwrap()
    .unwrap();
    assert!(matches!(
        prepared.structure().fields.get("TypicalX"),
        Some(Value::Num(-1.0))
    ));
    let mut active = runmat_value::UnboundedStructValueBuilder::new();
    for (name, value) in &fields.fields {
        active.insert(
            name,
            if name == "SpecifyObjectiveGradient" {
                Value::Bool(false)
            } else {
                value.clone()
            },
        );
    }
    assert!(block_on(prepare_solver_options(
        OptimSolver::Fsolve,
        Some(active.finish()),
        None,
        None,
        None,
        &mut cooperation
    ))
    .is_err());
}
