use super::*;
use crate::context::RuntimeContext;
use crate::execution::RuntimeExecutionService;
use runmat_value::Closure;
use std::rc::Rc;

#[test]
fn repeated_reads_share_one_immutable_capture_generation() {
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let closure = Value::Closure(Closure::new(
        "captured".into(),
        None,
        runmat_types::FunctionSourceRole::Anonymous,
        None,
        vec![Value::Num(17.0)],
        None,
    ));
    let callable = RetainedValueReadLease::prepare_owned(closure, &runtime).unwrap();
    let first = RootedFunctionArguments::captured(
        callable.clone(),
        RootedValues::new(vec![Value::Num(3.0)]).unwrap(),
    )
    .unwrap();
    let second = RootedFunctionArguments::captured(
        callable,
        RootedValues::new(vec![Value::Num(5.0)]).unwrap(),
    )
    .unwrap();
    assert!(std::ptr::eq(first.get(0).unwrap(), second.get(0).unwrap()));
    let capture = first.capture_lease(0).unwrap();
    assert!(std::ptr::eq(capture.value(), first.get(0).unwrap()));
    assert_eq!(first.len(), 2);
    assert_eq!(first.get(0), Some(&Value::Num(17.0)));
    assert_eq!(first.get(1), Some(&Value::Num(3.0)));
    assert_eq!(second.get(1), Some(&Value::Num(5.0)));
}

#[test]
fn nested_capture_projection_keeps_the_original_generation() {
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let inner = Value::Closure(Closure::new(
        "inner".into(),
        None,
        runmat_types::FunctionSourceRole::Anonymous,
        None,
        vec![Value::Num(29.0)],
        None,
    ));
    let outer = Value::Closure(Closure::new(
        "outer".into(),
        None,
        runmat_types::FunctionSourceRole::Anonymous,
        None,
        vec![inner],
        None,
    ));
    let outer = RetainedValueReadLease::prepare_owned(outer, &runtime).unwrap();
    let outer_arguments =
        RootedFunctionArguments::captured(outer, RootedValues::new(Vec::new()).unwrap()).unwrap();
    let inner = outer_arguments.capture_lease(0).unwrap();
    let inner_arguments = RootedFunctionArguments::captured(
        RetainedCallableTarget::Captured(inner),
        RootedValues::new(Vec::new()).unwrap(),
    )
    .unwrap();
    let nested = inner_arguments.capture_lease(0).unwrap();
    assert_eq!(nested.value(), &Value::Num(29.0));
    let mut values = inner_arguments.try_into_values().unwrap();
    assert_eq!(values.next().unwrap().value(), &Value::Num(29.0));
    assert!(values.next().is_none());
}
