use super::*;
use crate::context::{RuntimeExecutionStack, RuntimeServicePorts};
use crate::execution::RuntimeExecutionService;
use runmat_types::{CapabilityRequirement, ExecutionStackRequirement, ForeignCapability};
use runmat_value::{CellArray, Value};
use std::cell::Cell;
use std::collections::BTreeSet;

struct ProcessStackAdapter;

impl ForeignAdapter for ProcessStackAdapter {
    fn descriptor(&self) -> ForeignAdapterDescriptor {
        ForeignAdapterDescriptor {
            adapter: runmat_types::ForeignAdapterId::new("process-stack-test").unwrap(),
            version: 1,
            capabilities: BTreeSet::from([CapabilityRequirement::ForeignRuntime]),
            foreign_capabilities: BTreeSet::from([ForeignCapability::Invoke]),
            artifact_identities: BTreeSet::new(),
            supports_wasm: false,
            supports_host_bridge: false,
            execution_stack: ExecutionStackRequirement::Process,
        }
    }

    fn invoke(&self, _context: RuntimeContext, _call: ForeignCall) -> ForeignAdapterFuture {
        Box::pin(async {
            ForeignCallCompletion::invoked(root_adapter_result(
                ValueSequence::single(runmat_value::Value::Num(1.0))
                    .map_err(|error| RuntimeError::new(error.to_string())),
            ))
        })
    }
}

#[test]
fn process_stack_adapters_reject_segmented_stack_entry() {
    let foreign = Rc::new(ForeignRuntime::new(ForeignPlatform::Native));
    foreign
        .register_adapter(Rc::new(ProcessStackAdapter))
        .expect("register adapter");
    let services = RuntimeServicePorts::default().with_foreign(foreign.clone());
    let runtime =
        RuntimeContext::new(Rc::new(RuntimeExecutionService::new())).with_service_ports(services);
    let _stack = runtime.enter_execution_stack(RuntimeExecutionStack::Segmented);
    let error = futures::executor::block_on(foreign.invoke(
        runtime.clone(),
        ForeignCall {
            adapter: "process-stack-test".into(),
            symbol: "invoke".into(),
            arguments: crate::call::RootedFunctionArguments::ordinary(
                crate::execution::RootedValues::new(Vec::new()).unwrap(),
            ),
            requested_outputs: 1,
        },
    ))
    .into_invoked_result()
    .expect_err("segmented stack must be rejected");

    assert_eq!(
        error.identifier(),
        Some("RunMat:Foreign:ExecutionStackViolation")
    );
}

struct RecordingAdapter {
    invoked: Rc<Cell<bool>>,
}

impl ForeignAdapter for RecordingAdapter {
    fn descriptor(&self) -> ForeignAdapterDescriptor {
        ForeignAdapterDescriptor {
            adapter: runmat_types::ForeignAdapterId::new("recording-test").unwrap(),
            version: 1,
            capabilities: BTreeSet::from([CapabilityRequirement::ForeignRuntime]),
            foreign_capabilities: BTreeSet::from([ForeignCapability::Invoke]),
            artifact_identities: BTreeSet::new(),
            supports_wasm: false,
            supports_host_bridge: false,
            execution_stack: ExecutionStackRequirement::Any,
        }
    }

    fn invoke(&self, _context: RuntimeContext, _call: ForeignCall) -> ForeignAdapterFuture {
        self.invoked.set(true);
        Box::pin(async {
            ForeignCallCompletion::invoked(root_adapter_result(Ok(ValueSequence::empty())))
        })
    }
}

#[test]
fn nested_transient_sequences_are_rejected_before_adapter_invocation() {
    let invoked = Rc::new(Cell::new(false));
    let foreign = Rc::new(ForeignRuntime::new(ForeignPlatform::Native));
    foreign
        .register_adapter(Rc::new(RecordingAdapter {
            invoked: Rc::clone(&invoked),
        }))
        .expect("register adapter");
    let services = RuntimeServicePorts::default().with_foreign(foreign.clone());
    let runtime =
        RuntimeContext::new(Rc::new(RuntimeExecutionService::new())).with_service_ports(services);
    let nested = Value::Cell(
        CellArray::new(vec![Value::output_list(vec![Value::Num(1.0)])], 1, 1)
            .expect("valid cell fixture"),
    );

    let error = futures::executor::block_on(foreign.invoke(
        runtime,
        ForeignCall {
            adapter: "recording-test".into(),
            symbol: "invoke".into(),
            arguments: crate::call::RootedFunctionArguments::ordinary(
                crate::execution::RootedValues::new(vec![nested]).unwrap(),
            ),
            requested_outputs: 0,
        },
    ))
    .into_invoked_result()
    .expect_err("nested transient sequence must be rejected");

    assert_eq!(
        error.identifier(),
        Some("RunMat:TransientSequenceNotPortable")
    );
    assert!(
        !invoked.get(),
        "adapter must not observe rejected arguments"
    );
}
