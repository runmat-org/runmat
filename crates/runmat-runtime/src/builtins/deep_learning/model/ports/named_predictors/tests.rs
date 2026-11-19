use super::*;
use crate::builtins::deep_learning::object_with_identity;
use std::rc::Rc;

fn layers() -> [Value; 2] {
    ["é", "mask"].map(|name| {
        object_with_identity(K::Input.class(), [("Name", Value::string(name))]).unwrap()
    })
}

fn declaration(names: &[&str]) -> StringArray {
    StringArray::new(
        names.iter().copied().map(str::to_owned).collect(),
        vec![names.len(), 1],
    )
    .unwrap()
}

#[test]
fn named_predictors_require_a_bijection_of_exact_root_names_and_values() {
    let roots = layers();
    let names = declaration(&["é", "mask"]);
    let mut invalid_layout = names.clone();
    invalid_layout.rows = 1;
    for invalid in [
        invalid_layout,
        declaration(&["é", "é"]),
        declaration(&["é", "mask", "hidden"]),
        declaration(&["é", "mask/hidden"]),
        declaration(&["é", "mask/out"]),
        declaration(&["e\u{301}", "mask"]),
        declaration(&["É", "mask"]),
        declaration(&[]),
        declaration(&["é", ""]),
        declaration(&["é", "m\0ask"]),
        declaration(&["é", &"a".repeat(MAX_NAME_UNITS + 1)]),
        declaration(&["x"; MAX_DATA_INPUTS + 1]),
        StringArray::new(
            vec!["é".into(), "mask".into(), "x".into(), "y".into()],
            vec![2, 2],
        )
        .unwrap(),
        StringArray::from_elements_unbounded(
            vec!["é".into(), runmat_value::StringElement::Missing],
            vec![1, 2],
        )
        .unwrap(),
    ] {
        assert!(NamedPredictors::admit(&roots, &invalid, None, "test").is_err());
    }
    let duplicate_layers = [roots[0].clone(), roots[0].clone(), roots[1].clone()];
    assert!(NamedPredictors::admit(&duplicate_layers, &names, None, "test").is_err());
    let recurrent = object_with_identity(
        K::Gru.class(),
        [
            ("Name", Value::string("stateful")),
            ("HasStateInputs", Value::Bool(true)),
        ],
    )
    .unwrap();
    let with_recurrent = [roots[0].clone(), roots[1].clone(), recurrent];
    assert!(NamedPredictors::admit(&with_recurrent, &names, None, "test").is_ok());
    let including_hidden = declaration(&["é", "mask", "stateful/hidden"]);
    assert!(NamedPredictors::admit(&with_recurrent, &including_hidden, None, "test").is_err());
    let binding = NamedPredictors::admit(&roots, &names, None, "test").unwrap();
    let one = Value::Num(1.);
    let two = Value::Num(2.);
    for invalid in [
        vec![("é", &one)],
        vec![("é", &one), ("é", &two)],
        vec![("é", &one), ("Mask", &two)],
        vec![("é", &one), ("mask/out", &two)],
    ] {
        assert!(binding.bind_named(&invalid).is_err());
    }
    assert!(binding
        .bind_positional(FunctionArgumentView::from_slice(&[Value::Num(1.)]))
        .is_err());
    let valid = binding.bind_named(&[("mask", &two), ("é", &one)]).unwrap();
    assert_eq!(
        valid
            .ordered()
            .map(|entry| entry.layer_index)
            .collect::<Vec<_>>(),
        [0, 1]
    );
}

#[test]
fn named_predictors_preserve_original_cancellation_generation() {
    let roots = layers();
    let names = declaration(&["mask", "é"]);
    let source = runmat_execution::cancellation::CancellationSource::new();
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_cancellation_token(source.token());
    runtime.set_error_namespace("NamedInputFixture");
    let binding = NamedPredictors::admit(&roots, &names, Some(&runtime), "test").unwrap();
    let replacement = runmat_execution::cancellation::CancellationSource::new();
    let values = [Value::Num(2.), Value::Num(1.)];
    let supplied = FunctionArgumentView::from_slice(&values);
    {
        let _rebound = runtime.scoped_cancellation_token(replacement.token());
        assert!(binding.bind_positional(supplied).is_err());
    }
    source.cancel(runmat_execution::CancellationReason::User);
    let error = binding
        .bind_positional(supplied)
        .err()
        .expect("selected invocation cancelled");
    assert_eq!(error.identifier(), Some("NamedInputFixture:Cancelled"));
    assert!(NamedPredictors::admit(&roots, &names, Some(&runtime), "test").is_err());
}
