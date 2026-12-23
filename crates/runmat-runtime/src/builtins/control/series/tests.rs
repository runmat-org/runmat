use super::*;
use futures::executor::block_on;

fn runtime() -> crate::context::RuntimeContext {
    crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ))
}

async fn series_builtin(first: Value, second: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
    let runtime = runtime();
    let rest = crate::call::BuiltinArguments::from_borrowed(&rest, Some(&runtime))?;
    super::series_builtin(Some(runtime), first, second, rest).await
}

#[test]
fn array_cascade_preserves_column_major_model_shape() {
    let result = block_on(compose_array(
        &runtime(),
        vec![1, 2],
        [
            (Value::Num(2.0), Value::Num(3.0)),
            (Value::Num(4.0), Value::Num(5.0)),
        ],
        false,
        None,
    ))
    .unwrap();
    let Value::ObjectArray(models) = result else {
        panic!("series should retain an object array")
    };
    assert_eq!(models.shape(), &[1, 2]);
    assert_eq!(models.len(), 2);
    assert!(models
        .data()
        .iter()
        .all(|model| matches!(model, Value::Object(_))));
}

#[test]
fn empty_model_arrays_preserve_typed_shape_without_guessing_channels() {
    let first = Value::ObjectArray(ObjectArray::empty(TF_CLASS.to_owned(), vec![0, 2]).unwrap());
    let second = Value::ObjectArray(ObjectArray::empty(SS_CLASS.to_owned(), vec![0, 2]).unwrap());
    let Value::ObjectArray(result) = block_on(series_builtin(first, second, Vec::new())).unwrap()
    else {
        panic!("series must preserve the empty model array")
    };
    assert_eq!(result.shape(), &[0, 2]);
    assert!(result.class_name().is(SS_CLASS));
    assert!(result.has_unselected_provenance());
}

#[test]
fn empty_array_scalar_composition_preserves_class_in_either_order() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let tf = crate::builtins::control::tf_model::TfModel::scalar(
        num_complex::Complex64::new(2.0, 0.0),
        crate::builtins::control::tf_model::TfOptions::default(),
    )
    .unwrap()
    .to_value(NAME)
    .unwrap();
    let ss_runtime = runtime();
    let empty_arguments: [Value; 0] = [];
    let ss_arguments =
        crate::call::BuiltinArguments::from_borrowed(&empty_arguments, Some(&ss_runtime))
            .expect("empty arguments");
    let ss = block_on(crate::builtins::control::ss::ss_builtin(
        Some(ss_runtime),
        Value::Num(-1.0),
        Value::Num(1.0),
        Value::Num(1.0),
        Value::Num(0.0),
        ss_arguments,
    ))
    .unwrap();
    for (array_class, scalar, result_class) in [
        (TF_CLASS, Value::Num(3.0), TF_CLASS),
        (SS_CLASS, Value::Num(3.0), SS_CLASS),
        (
            TF_CLASS,
            Value::Int(runmat_value::IntValue::U64(9_007_199_254_740_993)),
            TF_CLASS,
        ),
        (TF_CLASS, ss, SS_CLASS),
        (SS_CLASS, tf, SS_CLASS),
    ] {
        for reverse in [false, true] {
            let empty =
                Value::ObjectArray(ObjectArray::empty(array_class.to_owned(), vec![0, 2]).unwrap());
            let (first, second) = if reverse {
                (scalar.clone(), empty)
            } else {
                (empty, scalar.clone())
            };
            let Value::ObjectArray(result) =
                block_on(series_builtin(first, second, Vec::new())).unwrap()
            else {
                panic!("series should return a typed empty array")
            };
            assert_eq!(result.shape(), &[0, 2]);
            assert!(result.class_name().is(result_class));
            assert!(result.has_unselected_provenance());
        }
    }
}

#[test]
fn empty_array_does_not_ignore_invalid_scalar_or_channel_selector() {
    let empty = || Value::ObjectArray(ObjectArray::empty(TF_CLASS.to_owned(), vec![0, 2]).unwrap());
    assert!(block_on(series_builtin(empty(), Value::Num(f64::NAN), Vec::new())).is_err());
    assert!(block_on(series_builtin(Value::Bool(true), empty(), Vec::new())).is_err());
    assert!(block_on(series_builtin(
        empty(),
        Value::Num(2.0),
        vec![Value::Num(1.0), Value::Num(1.0)],
    ))
    .is_err());
}
