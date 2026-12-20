use super::*;
use runmat_value::{IntValue, Tensor};
#[test]
fn input_forms_validate_without_changing_policy() {
    for value in [
        Value::Num(3.),
        Value::Int(IntValue::U64(3)),
        Value::Tensor(Tensor::from_f32(vec![3.], vec![1, 1]).unwrap()),
    ] {
        assert_eq!(request(&value).unwrap().unwrap().maximum(), 3);
    }
    assert_eq!(request(&Value::from("automatic")).unwrap(), None);
    for value in [
        Value::Num(0.),
        Value::Num(-1.),
        Value::Num(2.5),
        Value::Num(f64::INFINITY),
        Value::Num(f64::NAN),
        Value::Bool(true),
        Value::Int(IntValue::U64(u64::MAX)),
        Value::Tensor(Tensor::new(vec![1., 2.], vec![1, 2]).unwrap()),
    ] {
        assert!(request(&value).is_err());
    }
}

#[test]
fn setters_return_previous_and_refuse_before_mutation() {
    use std::rc::Rc;
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    runtime.initialize_computational_thread_policy();
    let call = |context: &RuntimeContext, args: &[Value], outputs| {
        futures::executor::block_on(max_num_comp_threads_builtin(
            Some(context.clone()),
            outputs,
            crate::call::BuiltinArguments::from_borrowed(args, None).unwrap(),
        ))
    };
    let initial = runtime.computational_thread_maximum();
    if initial.is_none() {
        assert_eq!(
            call(&runtime, &[], Some(1)).unwrap_err().identifier(),
            Some("RunMat:maxNumCompThreads:UnsupportedBackend")
        );
        assert!(call(&runtime, &[Value::Num(2.)], Some(1)).is_err());
        assert!(runtime.computational_thread_maximum().is_none());
        assert!(runtime.dense_evd_thread_limit().is_none());
        let limited = runtime
            .clone()
            .with_dense_evd_thread_limit(NumericalThreadLimit::new(1).unwrap());
        assert_eq!(call(&limited, &[], Some(1)).unwrap(), Value::Num(1.));
        assert_eq!(
            call(&limited, &[Value::Num(1.)], Some(1)).unwrap(),
            Value::Num(1.)
        );
        assert!(call(&limited, &[Value::Num(2.)], Some(1)).is_err());
        assert_eq!(
            call(&limited, &[Value::from("automatic")], Some(1)).unwrap(),
            Value::Num(1.)
        );
        assert_eq!(limited.computational_thread_maximum(), Some(1));
        assert!(runtime.computational_thread_maximum().is_none());
        return;
    }
    let initial = initial.unwrap();
    assert_eq!(
        call(&runtime, &[], Some(1)).unwrap(),
        Value::Num(f64::from(initial))
    );
    assert_eq!(
        call(&runtime, &[Value::Num(2.)], Some(0)).unwrap(),
        Value::Num(f64::from(initial))
    );
    assert_eq!(call(&runtime, &[], Some(1)).unwrap(), Value::Num(2.));
    let independent =
        RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    independent.initialize_computational_thread_policy();
    assert_eq!(
        independent.computational_thread_maximum(),
        Some(initial),
        "a session ceiling must not change the linked backend's automatic maximum"
    );
    for (args, outputs) in [
        (vec![Value::Num(0.)], 1),
        (vec![Value::Num(9.)], 2),
        (vec![Value::Num(2.), Value::Num(3.)], 1),
    ] {
        assert!(call(&runtime, &args, Some(outputs)).is_err());
        assert_eq!(runtime.computational_thread_maximum(), Some(2));
    }
    let host_limited = runtime
        .clone()
        .with_dense_evd_thread_limit(NumericalThreadLimit::new(2).unwrap());
    assert!(call(&host_limited, &[Value::Num(3.)], Some(1)).is_err());
    assert_eq!(runtime.computational_thread_maximum(), Some(2));
    let host_single = runtime
        .clone()
        .with_dense_evd_thread_limit(NumericalThreadLimit::new(1).unwrap());
    assert_eq!(host_single.computational_thread_maximum(), Some(1));
    assert_eq!(
        call(&host_single, &[Value::Num(1.)], Some(1)).unwrap(),
        Value::Num(1.),
        "previous readback describes the effective route, not its stored preference"
    );
    assert_eq!(
        call(&host_single, &[Value::from("automatic")], Some(1)).unwrap(),
        Value::Num(1.)
    );
    assert_eq!(host_single.computational_thread_maximum(), Some(1));
    assert_eq!(runtime.computational_thread_maximum(), Some(initial));
    assert_eq!(
        call(&runtime, &[Value::Num(2.)], Some(1)).unwrap(),
        Value::Num(f64::from(initial))
    );
    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let cancelled = runtime
        .clone()
        .with_cancellation_token(cancellation.token());
    assert!(cancellation.cancel(runmat_execution::CancellationReason::User));
    assert!(call(&cancelled, &[Value::Num(3.)], Some(1)).is_err());
    assert_eq!(runtime.computational_thread_maximum(), Some(2));
    assert_eq!(
        call(&runtime, &[Value::from("automatic")], Some(1)).unwrap(),
        Value::Num(2.)
    );
    assert_eq!(runtime.computational_thread_maximum(), Some(initial));
    assert!(
        runtime.dense_evd_thread_limit().is_none(),
        "automatic must restore the unconfigured default backend"
    );
}
