use super::*;
use crate::execution::RuntimeExecutionService;
use futures::executor::block_on;
use runmat_value::MException;
use std::rc::Rc;

async fn rethrow_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    values: Vec<Value>,
) -> crate::BuiltinResult<Value> {
    let values = match runtime.as_ref() {
        Some(runtime) => crate::execution::RootedValues::in_context(values, runtime)?,
        None => crate::execution::RootedValues::new(values)
            .map_err(|error| error.into_runtime_error())?,
    };
    super::rethrow_builtin_registered(runtime, values.into()).await
}

fn runtime() -> crate::context::RuntimeContext {
    crate::context::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
}

#[test]
fn shorthand_uses_active_catch_and_rejects_stale_context() {
    let runtime = runtime();
    runtime.set_runmat_extensions_enabled(true);
    block_on(runtime.scope(async {
        let original = MException::new("RunMat:original".into(), "original".into());
        let first = MException::new("RunMat:childOne".into(), "first".into());
        let second = MException::new("RunMat:childTwo".into(), "second".into());
        let append = |base: &MException, cause: &MException| {
            crate::runtime_error::add_exception_cause_in_context(Some(&runtime), base, cause)
                .expect("stage the selected value append")
        };
        let selected =
            crate::object::dispatch::call_method_or_member_index_with_outputs_in_context(
                &runtime,
                Value::MException(first.clone()),
                runmat_types::CallableIdentity::Method(runmat_types::MethodId("addCause".into())),
                vec![Value::MException(second.clone())],
                1,
                None,
                runmat_types::CallableFallbackPolicy::None,
            )
            .await
            .expect("select an actual exception method through direct dispatch");
        let [Value::MException(nested)] = selected.as_slice() else {
            panic!("expected one typed exception result");
        };
        let nested = nested.clone();
        let with_causes = append(&append(&original, &nested), &second);
        let guard = runtime.enter_active_catch(Some(with_causes));
        let error = rethrow_builtin_registered(Some(runtime.clone()), vec![])
            .await
            .unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:original"));
        let recaught = crate::runtime_error::exception_from_error(error);
        let cause = crate::object::resolve::exception_property_value(
            Some(&runtime),
            &recaught,
            runmat_types::ExceptionProperty::Cause,
        )
        .expect("read the caught language causes");
        let Value::Cell(cell) = cause.value() else {
            panic!("expected a column cell of exception values");
        };
        assert_eq!((cell.rows, cell.cols), (2, 1));
        assert_eq!(
            cell.data(),
            &[Value::MException(nested), Value::MException(second)]
        );
        assert!(original.causes.as_slice().is_empty() && first.causes.as_slice().is_empty());
        drop(guard);
        let stale = rethrow_builtin_registered(Some(runtime.clone()), vec![])
            .await
            .unwrap_err();
        assert_eq!(stale.identifier(), Some("RunMat:rethrow:NoActiveCatch"));
    }));
}

#[test]
fn extension_forms_are_gated_and_arity_is_stable() {
    let runtime = runtime();
    block_on(runtime.scope(async {
        let shorthand = rethrow_builtin_registered(Some(runtime.clone()), vec![])
            .await
            .unwrap_err();
        assert_eq!(
            shorthand.identifier(),
            Some("RunMat:compatibility:RethrowActiveCatchExtension")
        );
        let text =
            rethrow_builtin_registered(Some(runtime.clone()), vec![Value::String("new".into())])
                .await
                .unwrap_err();
        assert_eq!(
            text.identifier(),
            Some("RunMat:compatibility:RethrowTextExtension")
        );
        let arity = rethrow_builtin_registered(
            Some(runtime.clone()),
            vec![Value::Num(1.0), Value::Num(2.0)],
        )
        .await
        .unwrap_err();
        assert_eq!(arity.identifier(), Some("RunMat:rethrow:InvalidArity"));
    }));
}
