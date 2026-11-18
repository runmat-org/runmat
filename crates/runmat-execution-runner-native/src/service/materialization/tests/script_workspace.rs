//! Synthetic caller receipt coverage, separate from the real staged worker
//! fixture. This decoder does not stand in for Core's selected source issuer.
use super::*;
use crate::service::job_receipt::JobResultAuthority;
use crate::supervisor::JobSubmissionDisposition;
use runmat_execution::value::{GraphNode, GraphNodeRef, PayloadGraph};
use runmat_execution_artifact::ProgramExecutionResponse;
use runmat_runtime::context::{RuntimeContext, RuntimeContextLocalId};
use runmat_runtime::execution::{
    GraphResultReceipt, RootedNamedWorkspace, RootedValueSequence, RootedValues,
    RuntimeExecutionServices,
};
use std::cell::Cell;

struct SyntheticNamedReceipt {
    context: RuntimeContextLocalId,
    live: Cell<bool>,
    fail_decode: Cell<bool>,
    decodes: Cell<usize>,
}

impl GraphResultReceipt for SyntheticNamedReceipt {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn same_selected_admission(&self, other: &dyn GraphResultReceipt) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| std::ptr::eq(self, other))
    }
    fn check_issuing_context(&self, runtime: &RuntimeContext) -> Result<(), ExecutionServiceError> {
        if self.live.get() && self.context == runtime.local_identity() {
            Ok(())
        } else {
            Err(ExecutionServiceError::ForeignScope)
        }
    }
    fn decode_in_context(
        &self,
        runtime: &RuntimeContext,
        _graph: &PayloadGraph,
    ) -> Result<RootedValueSequence, ExecutionServiceError> {
        self.check_issuing_context(runtime)?;
        panic!("Script job entered positional decoder");
    }
    fn decode_workspace_in_context(
        &self,
        runtime: &RuntimeContext,
        graph: &PayloadGraph,
    ) -> Result<RootedNamedWorkspace, ExecutionServiceError> {
        self.check_issuing_context(runtime)?;
        self.decodes.set(self.decodes.get() + 1);
        if self.fail_decode.replace(false) {
            return Err(ExecutionServiceError::Cancelled);
        }
        if graph.roots != [GraphNodeRef(0)]
            || !matches!(graph.nodes.as_slice(), [GraphNode::Struct { fields }] if fields.is_empty())
        {
            return Err(ExecutionServiceError::InvalidOutputContract);
        }
        let value = Value::Struct(runmat_value::StructValue::from_fields_unbounded([(
            "answer".into(),
            Value::Num(73.0),
        )]));
        RootedNamedWorkspace::from_rooted_struct_in_context(
            RootedValues::new(vec![value])?,
            runtime,
        )
    }
    fn decode_failure_in_context(
        &self,
        runtime: &RuntimeContext,
        failure: &runmat_execution::ProgramRuntimeFailure,
    ) -> Result<runmat_runtime::RuntimeError, ExecutionServiceError> {
        self.check_issuing_context(runtime)?;
        Ok(
            ExecutionServiceError::RuntimeFailure(Box::new(failure.clone()))
                .into_runtime_error_in_context(Some(runtime)),
        )
    }
}

fn runtime() -> RuntimeContext {
    RuntimeContext::new(Rc::new(
        runmat_runtime::execution::RuntimeExecutionService::new(),
    ))
}
fn response() -> ProgramExecutionResponse {
    ProgramExecutionResponse::GraphSuccess {
        graph: PayloadGraph {
            roots: vec![GraphNodeRef(0)],
            nodes: vec![GraphNode::Struct { fields: vec![] }],
        },
    }
}

pub(super) fn named_receipt_scope_cache_and_positional_refusal(
    service: &super::super::super::NativeExecutionService,
) {
    use crate::durable::SubmittedJob;
    use runmat_execution::{JobHandle, JobId, RunId};
    let runtime = runtime();
    let wrong = self::runtime();
    let receipt = Rc::new(SyntheticNamedReceipt {
        context: runtime.local_identity(),
        live: Cell::new(true),
        fail_decode: Cell::new(false),
        decodes: Cell::new(0),
    });
    let handle = JobHandle {
        id: JobId::derive(&[b"synthetic-script-cache"]),
        run_id: RunId::derive(&[b"synthetic-script-run"]),
        generation: 1,
        outputs: OutputContract {
            requested_outputs: 0,
            owned_work: None,
        },
    };
    let submitted = |disposition| SubmittedJob {
        handle: handle.clone(),
        retain_until_unix_millis: u64::MAX,
        disposition,
    };
    assert!(matches!(
        service.retain_script_result_receipt(
            &wrong,
            submitted(JobSubmissionDisposition::Created),
            receipt.clone()
        ),
        Err(ExecutionServiceError::ForeignScope)
    ));
    service
        .retain_script_result_receipt(
            &runtime,
            submitted(JobSubmissionDisposition::Created),
            receipt.clone(),
        )
        .unwrap();
    let shared = runmat_value::SharedJobHandle::new(handle.clone());
    let mut unissued = submitted(JobSubmissionDisposition::Duplicate);
    unissued.handle.id = JobId::derive(&[b"unissued-script-cache"]);
    assert!(
        matches!(
            service.retain_script_result_receipt(&runtime, unissued, receipt.clone()),
            Err(ExecutionServiceError::UnknownHandle)
        ),
        "persistent metadata cannot recreate an issuing receipt"
    );
    let record = service.durable_receipt(&shared).unwrap();
    assert!(matches!(
        record.accept_workspace_response(&wrong, response()),
        Err(ExecutionServiceError::ForeignScope)
    ));
    assert_eq!(receipt.decodes.get(), 0);
    assert!(record.workspace_terminal.borrow().is_none());
    assert!(matches!(
        service.begin_await_in_context(Value::Job(shared.clone()), &runtime),
        Err(ExecutionServiceError::InvalidOutputContract)
    ));
    assert!(matches!(
        service.begin_await(Value::Job(shared.clone())),
        Err(ExecutionServiceError::InvalidOutputContract)
    ));
    assert!(record.terminal.borrow().is_none());
    // Caller-local decoder refusal leaves the durable result available for a
    // later admitted read; it cannot become the job's terminal failure.
    receipt.fail_decode.set(true);
    assert!(matches!(
        record.accept_workspace_response(&runtime, response()),
        Err(ExecutionServiceError::Cancelled)
    ));
    assert!(record.workspace_terminal.borrow().is_none());
    let named = record
        .accept_workspace_response(&runtime, response())
        .unwrap();
    assert_eq!(named.get("answer"), Some(&Value::Num(73.0)));
    let cached = service
        .poll_script_workspace_in_context(&shared, &runtime)
        .unwrap()
        .unwrap();
    assert!(Rc::ptr_eq(&named, &cached));
    assert_eq!(receipt.decodes.get(), 2);
    assert!(Rc::ptr_eq(
        &record,
        &service
            .retain_durable_receipt(
                submitted(JobSubmissionDisposition::Duplicate),
                JobResultAuthority::SelectedScript(receipt.clone())
            )
            .unwrap()
    ));
    assert!(matches!(
        service.retain_durable_receipt(
            submitted(JobSubmissionDisposition::Duplicate),
            JobResultAuthority::SelectedGraph(receipt.clone())
        ),
        Err(ExecutionServiceError::ForeignScope)
    ));
    let mut saw_named = false;
    assert_eq!(
        service.visit_retained_values(&mut |value| {
            if let Value::Struct(fields) = value {
                saw_named |= fields.fields.get("answer") == Some(&Value::Num(73.0));
            }
            Some(())
        }),
        Some(())
    );
    assert!(saw_named);
    let publishing = record.workspace_terminal.borrow_mut();
    assert_eq!(service.visit_retained_values(&mut |_| Some(())), None);
    drop(publishing);
    assert!(matches!(
        service.poll_script_workspace_in_context(&shared, &wrong),
        Err(ExecutionServiceError::ForeignScope)
    ));
    let mut changed = handle.clone();
    changed.generation += 1;
    assert!(matches!(
        service.poll_script_workspace_in_context(
            &runmat_value::SharedJobHandle::new(changed),
            &runtime
        ),
        Err(ExecutionServiceError::UnknownHandle)
    ));
    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    cancellation.cancel(runmat_execution::CancellationReason::User);
    let stopped = runtime
        .clone()
        .with_cancellation_token(cancellation.token());
    assert!(service
        .poll_script_workspace_in_context(&shared, &stopped)
        .is_err());
    let mut accepted_cancel = submitted(JobSubmissionDisposition::Created);
    accepted_cancel.handle.id = JobId::derive(&[b"accepted-script-before-cancel"]);
    let cancelled_id = accepted_cancel.handle.id;
    assert!(service
        .retain_accepted_script_result(&stopped, accepted_cancel, receipt.clone())
        .is_err());
    assert!(
        service
            .state
            .lock()
            .unwrap()
            .durable_jobs
            .contains_key(&cancelled_id),
        "accepted receipt must survive a late caller cancellation"
    );
    assert_eq!(receipt.decodes.get(), 2);
    receipt.live.set(false);
    let mut accepted_fence = submitted(JobSubmissionDisposition::Created);
    accepted_fence.handle.id = JobId::derive(&[b"accepted-script-before-fence"]);
    let fenced_id = accepted_fence.handle.id;
    assert!(matches!(
        service.retain_accepted_script_result(&runtime, accepted_fence, receipt.clone()),
        Err(ExecutionServiceError::ForeignScope)
    ));
    assert!(
        service
            .state
            .lock()
            .unwrap()
            .durable_jobs
            .contains_key(&fenced_id),
        "accepted receipt must survive a late caller fence refusal"
    );
    assert!(matches!(
        service.poll_script_workspace_in_context(&shared, &runtime),
        Err(ExecutionServiceError::ForeignScope)
    ));
    assert_eq!(
        receipt.decodes.get(),
        2,
        "cache reads still validate the original issuer"
    );
    // Revocation blocks new reads; independently returned data keeps its root.
    assert_eq!(named.get("answer"), Some(&Value::Num(73.0)));
}
