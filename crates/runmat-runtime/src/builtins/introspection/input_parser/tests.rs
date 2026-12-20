use super::*;
use futures::executor::block_on;
use runmat_value::CharArray;

fn parser_with_root() -> (Value, runmat_gc::ExplicitRoot) {
    let parser = block_on(input_parser_builtin(None)).expect("inputParser");
    let parser_value = parser.value().clone();
    let Value::HandleObject(handle) = &parser_value else {
        panic!("expected inputParser handle, got {parser:?}");
    };
    let root = runmat_gc::gc_root(handle.target).expect("root inputParser handle");
    (parser_value, root)
}

fn property(value: &Value, name: &str) -> Value {
    let Value::HandleObject(handle) = value else {
        panic!("expected inputParser handle, got {value:?}");
    };
    runmat_gc::gc_with_value(&handle.target, |target| match target {
        Value::Object(obj) => obj.property(name).cloned().unwrap(),
        other => panic!("expected object target, got {other:?}"),
    })
    .expect("read target")
}

fn result_number(parser: &Value, name: &str) -> f64 {
    let Value::Struct(results) = property(parser, RESULTS_PROPERTY) else {
        panic!("expected Results struct");
    };
    let Some(Value::Num(value)) = results.fields.get(name) else {
        panic!("expected numeric result {name}, got {results:?}");
    };
    *value
}

fn run_add_parameter(parser: Value, name: Value, default: Value) -> BuiltinResult<Value> {
    block_on(add_parameter_builtin(None, parser, name, default))
}

fn run_parse(parser: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
    block_on(parse_builtin(
        None,
        parser,
        crate::execution::RootedValues::new(rest)
            .map_err(|error| error.into_runtime_error())?
            .into(),
    ))
}

#[test]
fn input_parser_returns_valid_handle_with_empty_results() {
    let (parser, _root) = parser_with_root();
    let Value::HandleObject(handle) = &parser else {
        panic!("expected handle");
    };
    assert!(handle.class_name.is(CLASS_IDENTITY));
    assert!(crate::is_handle_valid(handle));
    let Value::Struct(results) = property(&parser, RESULTS_PROPERTY) else {
        panic!("expected Results struct");
    };
    assert!(results.fields.is_empty());
}

#[test]
fn add_parameter_stores_defaults_and_rejects_duplicates() {
    let (parser, _root) = parser_with_root();
    run_add_parameter(parser.clone(), Value::from("scale"), Value::Num(2.0)).expect("addParameter");
    assert_eq!(result_number(&parser, "scale"), 2.0);

    let err = run_add_parameter(parser, Value::from("scale"), Value::Num(3.0)).unwrap_err();
    assert_eq!(
        err.identifier(),
        Some("RunMat:inputParser:DuplicateParameter")
    );
}

#[test]
fn parse_applies_overrides_preserves_defaults_and_resets_between_parses() {
    let (parser, _root) = parser_with_root();
    run_add_parameter(parser.clone(), Value::from("scale"), Value::Num(2.0)).expect("add scale");
    run_add_parameter(parser.clone(), Value::from("offset"), Value::Num(10.0)).expect("add offset");

    run_parse(parser.clone(), vec![Value::from("scale"), Value::Num(4.0)]).expect("parse override");
    assert_eq!(result_number(&parser, "scale"), 4.0);
    assert_eq!(result_number(&parser, "offset"), 10.0);

    run_parse(parser.clone(), Vec::new()).expect("parse defaults");
    assert_eq!(result_number(&parser, "scale"), 2.0);
    assert_eq!(result_number(&parser, "offset"), 10.0);
}

#[test]
fn parse_accepts_char_name_values() {
    let (parser, _root) = parser_with_root();
    run_add_parameter(
        parser.clone(),
        Value::CharArray(CharArray::new_row("scale")),
        Value::Num(2.0),
    )
    .expect("add char parameter");
    run_parse(
        parser.clone(),
        vec![
            Value::CharArray(CharArray::new_row("scale")),
            Value::Num(4.0),
        ],
    )
    .expect("parse char name");
    assert_eq!(result_number(&parser, "scale"), 4.0);
}

#[test]
fn invalid_parser_name_arity_and_unknown_parameter_have_stable_identifiers() {
    let err = run_add_parameter(Value::Num(1.0), Value::from("x"), Value::Num(0.0)).unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:inputParser:InvalidParser"));

    let (parser, _root) = parser_with_root();
    let err = run_add_parameter(parser.clone(), Value::Num(1.0), Value::Num(0.0)).unwrap_err();
    assert_eq!(
        err.identifier(),
        Some("RunMat:inputParser:InvalidParameterName")
    );

    let err = run_parse(parser.clone(), vec![Value::from("x")]).unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:inputParser:NameValuePairs"));

    let err = run_parse(parser, vec![Value::from("x"), Value::Num(1.0)]).unwrap_err();
    assert_eq!(
        err.identifier(),
        Some("RunMat:inputParser:UnknownParameter")
    );
}
