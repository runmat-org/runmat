use super::*;

#[test]
fn prepares_defaults_varargin_and_nargin() {
    let positive = [FunctionArgValidator::Positive];
    let default = FunctionArgDefaultValue::Number(3.0);
    let specs = [FunctionInputSpec {
        input_index: 1,
        size: None,
        class_name: None,
        validators: &positive,
        default_value: Some(&default),
    }];
    let prepared = prepare_function_inputs("sample", &[Value::Num(1.0)], 2, true, &specs)
        .expect("prepare inputs");
    assert_eq!(
        prepared.fixed,
        vec![Some(Value::Num(1.0)), Some(Value::Num(3.0))]
    );
    assert_eq!(prepared.nargin, 1);
    assert_eq!(prepared.varargin.unwrap().data().len(), 0);

    use FunctionInputTarget::{Bind, Ignore};
    let targets = [Ignore, Bind(7_u32), Ignore];
    let prepare = |values, spec: &[FunctionInputSpec<'_>], minimum| {
        let supplied = crate::execution::RootedValues::new(values).unwrap();
        futures::executor::block_on(prepare_function_inputs_for_targets_rooted(
            "sample",
            supplied.into(),
            &targets,
            minimum,
            true,
            spec,
            None,
        ))
    };
    let prepared = prepare(
        vec![
            Value::Num(-100.0),
            Value::Num(8.0),
            Value::Num(-101.0),
            Value::Num(12.0),
        ],
        &specs,
        2,
    )
    .expect("ignored values retain their caller positions but do not initialize slots");
    assert_eq!(prepared.fixed, vec![None, Some(Value::Num(8.0)), None]);
    assert_eq!(prepared.nargin, 4);
    assert_eq!(prepared.varargin.unwrap().data(), &[Value::Num(12.0)]);

    let prepared = prepare(vec![Value::Num(-100.0)], &specs, 0).unwrap();
    assert_eq!(prepared.fixed, vec![None, Some(Value::Num(3.0)), None]);
    assert_eq!(prepared.nargin, 1);
    assert_eq!(prepared.varargin.unwrap().data().len(), 0);
    assert_eq!(
        prepare(vec![Value::Num(-100.0)], &specs, 2)
            .unwrap_err()
            .identifier(),
        Some("RunMat:NotEnoughInputs"),
    );
    let invalid = [FunctionInputSpec {
        input_index: 0,
        ..specs[0]
    }];
    assert_eq!(
        prepare(vec![Value::Num(4.0), Value::Num(8.0)], &invalid, 2)
            .unwrap_err()
            .identifier(),
        Some("RunMat:InvalidInputSlot"),
    );
    assert_eq!(
        prepare(vec![], &[], 3).unwrap_err().identifier(),
        Some("RunMat:InvalidInputSlot"),
    );
}

#[test]
fn preserves_omitted_unassigned_inputs_and_rejects_validation_failures() {
    let positive = [FunctionArgValidator::Positive];
    let specs = [FunctionInputSpec {
        input_index: 0,
        size: None,
        class_name: None,
        validators: &positive,
        default_value: None,
    }];
    assert_eq!(
        prepare_function_inputs("sample", &[], 1, false, &specs)
            .unwrap()
            .fixed,
        vec![None]
    );
    let error =
        prepare_function_inputs("sample", &[Value::Num(-1.0)], 1, false, &specs).unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:ArgumentValidationFunction")
    );
}

#[test]
fn collects_fixed_and_variadic_outputs_exactly() {
    let cell = CellArray::new(vec![Value::Num(2.0), Value::Num(3.0)], 1, 2).unwrap();
    assert_eq!(
        collect_function_outputs("sample", &[Value::Num(1.0)], Some(&Value::Cell(cell)), 3,)
            .unwrap(),
        vec![Value::Num(1.0), Value::Num(2.0), Value::Num(3.0)]
    );
}
