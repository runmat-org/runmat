use super::*;
use crate::context::{RuntimeCallRequest, RuntimeCallService, RuntimeServicePorts};
use crate::execution::{RetainedValueReadLease, RuntimeExecutionService};
use runmat_types::SymbolName;
use runmat_value::ValueSequence;
use std::cell::RefCell;
use std::rc::Rc;

#[derive(Default)]
struct RecordingCallService {
    requests: RefCell<Vec<RuntimeCallRequest>>,
}

impl RuntimeCallService for RecordingCallService {
    fn resolve(&self, _name: &str) -> Option<usize> {
        None
    }

    fn invoke(
        &self,
        _runtime: RuntimeContext,
        request: RuntimeCallRequest,
    ) -> Pin<
        Box<
            dyn Future<Output = Result<crate::execution::RootedValueSequence, RuntimeError>>
                + 'static,
        >,
    > {
        self.requests.borrow_mut().push(request);
        Box::pin(async {
            let value = ValueSequence::single(Value::Num(42.0)).map_err(|error| {
                crate::runtime_error::semantic_error("ForeignCallbackOutput", error.to_string())
            })?;
            crate::execution::RootedValueSequence::new(value)
                .map_err(|error| error.into_runtime_error())
        })
    }
}

#[test]
fn callback_reenters_through_the_originating_runtime_context() {
    let service = Rc::new(RecordingCallService::default());
    let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_call(service.clone()));
    let args = vec![Value::Num(7.0)];
    let roots = crate::execution::RootedValueLease::for_values_in_context(&args, &context).unwrap();
    let result = futures::executor::block_on(invoke_foreign_callback(
        context,
        RuntimeCallRequest::new(
            CallableDescriptor::resolved(
                CallableIdentity::DynamicName(SymbolName("callback".into())),
                args,
                1,
                CallableFallbackPolicy::RuntimeNameResolution,
                CallableCallKind::Direct,
            ),
            None,
            roots,
        )
        .unwrap(),
    ))
    .unwrap();

    result.with_owned_sequence(|values| {
        assert_eq!(values.as_slice(), &[Value::Num(42.0)]);
    });
    let requests = service.requests.borrow();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].descriptor().requested_outputs, 1);
    assert_eq!(requests[0].descriptor().args, vec![Value::Num(7.0)]);
}

#[test]
fn callback_observes_originating_session_cancellation() {
    let service = Rc::new(RecordingCallService::default());
    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
        .with_cancellation_token(cancellation.token())
        .with_service_ports(RuntimeServicePorts::default().with_call(service.clone()));
    let roots = crate::execution::RootedValueLease::for_values_in_context(&[], &context).unwrap();
    let request = RuntimeCallRequest::new(
        CallableDescriptor::resolved(
            CallableIdentity::DynamicName(SymbolName("callback".into())),
            Vec::new(),
            0,
            CallableFallbackPolicy::RuntimeNameResolution,
            CallableCallKind::Direct,
        ),
        None,
        roots,
    )
    .unwrap();
    cancellation.cancel(runmat_execution::CancellationReason::User);
    let error = futures::executor::block_on(invoke_foreign_callback(context, request)).unwrap_err();

    assert_eq!(error.identifier(), Some("RunMat:Foreign:CallbackFailed"));
    assert!(service.requests.borrow().is_empty());
}

#[test]
fn bound_callback_retains_exact_authority_without_flattening_captures() {
    let binding = runmat_value::BoundFunctionBinding::unavailable(77);
    let callback = Value::Closure(runmat_value::Closure::from_data(
        runmat_value::ClosureData {
            lexical_environment: None,
            function_name: "display_is_not_authority".into(),
            binding: Some(binding.clone()),
            source_role: runmat_types::FunctionSourceRole::Anonymous,
            source_file: None,
            captures: vec![Value::Num(3.0)].into(),
        },
    ));
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let callback = RetainedValueReadLease::prepare_owned(callback, &runtime).unwrap();
    let owner = crate::call::RetainedCallableTarget::Direct(callback.clone());
    let request = foreign_callback_request(&runtime, &owner, vec![Value::Num(4.0)], 1)
        .expect("callback normalization");
    assert_eq!(request.descriptor().args, vec![Value::Num(4.0)]);
    let CallableTarget::BoundLexical {
        binding: selected,
        closure,
    } = &request.descriptor().target
    else {
        panic!("bound callback must retain its closure");
    };
    assert_eq!(selected, &binding);
    assert_eq!(closure.as_closure().captures, vec![Value::Num(3.0)]);
    assert!(closure
        .generation()
        .expect("direct callback generation")
        .ptr_eq(&callback.shared_generation()));
}

#[test]
fn queued_callback_request_roots_supplied_gc_values_without_copying_them() {
    runmat_gc::gc_test_context(|| {
        let initial = runmat_gc::gc_allocate_rooted(Value::String("supplied".into()))
            .expect("allocate supplied value");
        let handle = initial.handle();
        let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        let callback = RetainedValueReadLease::prepare_owned(
            Value::FunctionHandle("callback".into()),
            &runtime,
        )
        .expect("retain callable");
        let owner = crate::call::RetainedCallableTarget::Direct(callback);
        let request = foreign_callback_request(
            &runtime,
            &owner,
            vec![Value::HandleObject(runmat_value::HandleRef {
                class_name: "CallbackInput".into(),
                target: handle,
                valid: true,
            })],
            1,
        )
        .expect("prepare request");
        let queued = invoke_foreign_callback(runtime, request);
        drop(owner);
        initial.unroot().expect("transfer supplied root to request");
        runmat_gc::gc_collect_major().expect("collect with unpolled callback");
        assert!(runmat_gc::gc_clone_value(&handle).is_ok());
        drop(queued);
        runmat_gc::gc_collect_major().expect("collect after callback retirement");
        assert!(runmat_gc::gc_clone_value(&handle).is_err());
    });
}
