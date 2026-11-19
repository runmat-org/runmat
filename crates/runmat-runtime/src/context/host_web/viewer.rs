//! Selected application presentation and retirement of HTML Viewer tabs.
use super::{SelectedWebDocument, WebViewerOptions};
use crate::context::{
    RuntimeContext, RuntimeContextState, RuntimeHostService, RuntimeServiceFuture,
};
use crate::RuntimeError;
use runmat_execution::CancellationToken;
use std::{
    cell::{Cell, RefCell},
    rc::{Rc, Weak},
};

mod presentation;
pub use presentation::{
    PreparedWebViewerPresentation, RuntimePreparedWebViewer, WebViewerCommitOutcome,
};
mod receivers;
pub(in crate::context) use receivers::WebViewerReceivers;

pub enum WebViewerContent {
    /// Return the most recent tab, opening a blank one only if none exists.
    CurrentOrBlank,
    InlineHtml(String),
    Document(SelectedWebDocument),
}

pub struct WebViewerRequest {
    pub content: WebViewerContent,
    pub options: WebViewerOptions,
}

/// One actual tab lifetime. Presenters fence this capability against reused
/// slots and manual dismissal. A retry on a retired tab must acknowledge its
/// retirement without closing a different tab.
pub trait RuntimeWebViewerTab {
    /// Close this exact tab generation. Check cancellation before the host
    /// effect and report the acknowledged outcome of the selected close.
    fn close(
        &self,
        cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<WebViewerCommitOutcome>;
}

/// Nonserializable tab authority bound to the original session and host.
struct WebViewerHandle {
    tab: WebViewerTab,
}

/// The host retains one of these for each live tab and returns clones when it
/// reuses that tab. A new lifetime gets a new capability, even if its UI slot
/// number was previously in use.
#[derive(Clone)]
pub struct WebViewerTab(Rc<ViewerTabInner>);

struct ViewerTabInner {
    operation: Rc<dyn RuntimeWebViewerTab>,
    state: Cell<TabState>,
    presenting: Cell<bool>,
    owner: RefCell<Option<TabOwner>>,
    receiver: Cell<Option<runmat_gc::GcHandle>>,
}

struct TabOwner {
    session: Weak<RuntimeContextState>,
    presenter: Weak<dyn RuntimeHostService>,
}

impl TabOwner {
    fn matches(&self, runtime: &RuntimeContext) -> bool {
        self.session.ptr_eq(&Rc::downgrade(runtime.state()))
            && runtime
                .service_ports()
                .host()
                .is_some_and(|host| self.presenter.ptr_eq(&Rc::downgrade(host)))
    }
}

impl ViewerTabInner {
    fn owned_by(&self, runtime: &RuntimeContext) -> bool {
        self.owner
            .borrow()
            .as_ref()
            .is_some_and(|owner| owner.matches(runtime))
    }

    fn retire(&self) {
        self.state.set(TabState::Closed);
        let Some(target) = self.receiver.take() else {
            return;
        };
        let session = self
            .owner
            .borrow()
            .as_ref()
            .and_then(|owner| owner.session.upgrade());
        if let Some(session) = session {
            session.web_viewers.retire_target(target);
        }
    }
}

impl Drop for ViewerTabInner {
    fn drop(&mut self) {
        self.retire();
    }
}

impl WebViewerTab {
    pub fn new(operation: Rc<dyn RuntimeWebViewerTab>) -> Self {
        Self(Rc::new(ViewerTabInner {
            operation,
            state: Cell::new(TabState::Open),
            presenting: Cell::new(false),
            owner: RefCell::new(None),
            receiver: Cell::new(None),
        }))
    }

    /// Retire this exact tab after an observed manual dismissal.
    pub fn retire(&self) {
        self.0.retire();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TabState {
    Open,
    Closing,
    CloseUnconfirmed,
    Closed,
}

struct ClosingTab<'a> {
    state: &'a Cell<TabState>,
    submitted: bool,
}

impl Drop for ClosingTab<'_> {
    fn drop(&mut self) {
        if self.state.get() == TabState::Closing {
            // A cancelled or abandoned future cannot make an outstanding
            // close safe to retry. The presenter can still retire the tab.
            self.state.set(if self.submitted {
                TabState::CloseUnconfirmed
            } else {
                TabState::Open
            });
        }
    }
}

impl RuntimeContext {
    async fn close_web_viewer(&self, handle: &WebViewerHandle) -> Result<(), RuntimeError> {
        let tab = &handle.tab.0;
        if !tab.owned_by(self) {
            return Err(viewer_owner_mismatch());
        }
        crate::context::host_allocation::require_unbounded_workspace(
            Some(self),
            "close",
            "HTML Viewer close requires an unbounded workspace",
        )?;
        if tab.presenting.get() {
            return Err(viewer_error(
                "HTML Viewer tab already has a pending presentation",
                "RunMat:web:ViewerPresentationPending",
            ));
        }
        match tab.state.get() {
            TabState::Open => tab.state.set(TabState::Closing),
            TabState::Closing => {
                return Err(viewer_error(
                    "HTML Viewer tab is already closing",
                    "RunMat:web:ViewerClosePending",
                ))
            }
            TabState::CloseUnconfirmed => return Err(close_unconfirmed(None)),
            TabState::Closed => {
                return Err(viewer_error(
                    "HTML Viewer tab is closed",
                    "RunMat:web:ViewerClosed",
                ))
            }
        }
        let mut attempt = ClosingTab {
            state: &tab.state,
            submitted: false,
        };
        let budget = self.cpu_cooperation();
        use presentation::ViewerEffectObservation;
        match presentation::observe_viewer_effect(self, &budget, |cancellation| {
            attempt.submitted = true;
            tab.operation.close(cancellation)
        })
        .await
        {
            ViewerEffectObservation::Committed => {
                tab.retire();
                Ok(())
            }
            ViewerEffectObservation::NotSubmitted(error)
            | ViewerEffectObservation::Unchanged(error) => {
                attempt.submitted = false;
                Err(error)
            }
            ViewerEffectObservation::Unknown(error) => Err(close_unconfirmed(Some(error))),
        }
    }
}

fn close_unconfirmed(source: Option<RuntimeError>) -> RuntimeError {
    let mut error =
        crate::build_runtime_error("Could not confirm whether the HTML Viewer tab closed")
            .with_builtin("close")
            .with_identifier("RunMat:web:ViewerCloseUnknown")
            .with_gpu_gather_retry(crate::GpuGatherRetry::Never);
    if let Some(source) = source {
        error = error.with_source(source);
    }
    error.build()
}

fn viewer_owner_mismatch() -> RuntimeError {
    viewer_error(
        "HTML Viewer handle belongs to a different session or host",
        "RunMat:web:ViewerOwnerMismatch",
    )
}

pub(in crate::context) fn viewer_unavailable() -> RuntimeError {
    viewer_error(
        "The active host does not provide an HTML Viewer",
        "RunMat:host:WebViewerUnavailable",
    )
}

fn viewer_error(message: &'static str, identifier: &'static str) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_identifier(identifier)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::{close::close_builtin, common::test_support::builtin_arguments};
    use crate::context::{HostInteraction, RuntimeServicePorts};
    use futures::{executor::block_on, task::noop_waker_ref};
    use runmat_execution::{
        cancellation::CancellationSource, CancellationReason, CancellationToken,
    };
    use runmat_types::standard::HTML_VIEWER;
    use runmat_value::{HandleRef, ObjectInstance, ObjectPersistencePayloadKind, Value};
    use std::{future::Future, task::Context};

    #[derive(Default)]
    struct Tab {
        defer_close: Cell<bool>,
        reject_close: Cell<bool>,
        cancel_at_close_ack: RefCell<Option<CancellationSource>>,
        close_calls: Cell<usize>,
    }

    impl RuntimeWebViewerTab for Tab {
        fn close(
            &self,
            cancellation: CancellationToken,
        ) -> RuntimeServiceFuture<WebViewerCommitOutcome> {
            self.close_calls.set(self.close_calls.get() + 1);
            if self.defer_close.get() {
                Box::pin(std::future::pending())
            } else if self.reject_close.replace(false) {
                Box::pin(async {
                    WebViewerCommitOutcome::Unchanged(viewer_error(
                        "test presenter rejected the close",
                        "RunMat:test:UnchangedViewer",
                    ))
                })
            } else {
                let source = self.cancel_at_close_ack.borrow_mut().take();
                Box::pin(async move {
                    assert!(!cancellation.is_cancelled());
                    if let Some(source) = source {
                        source.cancel(CancellationReason::User);
                        assert!(cancellation.is_cancelled());
                    }
                    WebViewerCommitOutcome::Committed
                })
            }
        }
    }

    struct Host {
        tab: RefCell<WebViewerTab>,
        presenter: Rc<Presenter>,
    }

    #[derive(Default)]
    struct Presenter {
        revoked: Cell<bool>,
        calls: Cell<usize>,
        abandoned: Cell<usize>,
        changes: Cell<usize>,
        plan: RefCell<CommitPlan>,
    }

    #[derive(Default)]
    enum CommitPlan {
        #[default]
        Commit,
        Reject,
        CancelAtAcknowledgement(CancellationSource),
        CancelWhilePending(CancellationSource),
    }

    struct Proposal {
        presenter: Rc<Presenter>,
        submitted: bool,
    }

    impl Drop for Proposal {
        fn drop(&mut self) {
            if !self.submitted {
                self.presenter
                    .abandoned
                    .set(self.presenter.abandoned.get() + 1);
            }
        }
    }

    impl RuntimePreparedWebViewer for Proposal {
        fn commit(
            mut self: Box<Self>,
            cancellation: CancellationToken,
        ) -> RuntimeServiceFuture<WebViewerCommitOutcome> {
            Box::pin(async move {
                assert!(!cancellation.is_cancelled());
                self.submitted = true;
                self.presenter.calls.set(self.presenter.calls.get() + 1);
                let plan = self.presenter.plan.take();
                if matches!(plan, CommitPlan::Reject) {
                    return WebViewerCommitOutcome::Unchanged(viewer_error(
                        "test presenter rejected the publication",
                        "RunMat:test:UnchangedViewer",
                    ));
                }
                self.presenter.changes.set(self.presenter.changes.get() + 1);
                match plan {
                    CommitPlan::Commit => {}
                    CommitPlan::CancelAtAcknowledgement(source) => {
                        source.cancel(CancellationReason::User);
                        assert!(cancellation.is_cancelled());
                    }
                    CommitPlan::CancelWhilePending(source) => {
                        source.cancel(CancellationReason::User);
                        std::future::pending::<()>().await;
                    }
                    CommitPlan::Reject => unreachable!(),
                }
                WebViewerCommitOutcome::Committed
            })
        }
    }

    impl Host {
        fn new(tab: WebViewerTab) -> Self {
            Self {
                tab: RefCell::new(tab),
                presenter: Rc::new(Presenter::default()),
            }
        }
    }

    impl RuntimeHostService for Host {
        fn console(&self, _: crate::console::ConsoleStream, _: crate::console::ConsoleText) {}
        fn warning(&self, _: crate::warning_store::RuntimeWarning) {}
        fn interact(
            &self,
            _: HostInteraction,
        ) -> RuntimeServiceFuture<Result<crate::interaction::InteractionResponse, RuntimeError>>
        {
            panic!("viewer must not fall back to console interaction")
        }
        fn supports_web_viewer(&self) -> bool {
            !self.presenter.revoked.get()
        }
        fn prepare_web_viewer(
            &self,
            request: WebViewerRequest,
        ) -> RuntimeServiceFuture<Result<PreparedWebViewerPresentation, RuntimeError>> {
            assert!(matches!(request.content, WebViewerContent::CurrentOrBlank));
            let tab = self.tab.borrow().clone();
            let presenter = self.presenter.clone();
            Box::pin(async move {
                Ok(PreparedWebViewerPresentation {
                    tab,
                    current_address: "about:blank".into(),
                    publication: Box::new(Proposal {
                        presenter,
                        submitted: false,
                    }),
                })
            })
        }
    }

    #[test]
    fn web_viewer_publication_preserves_precommit_state_and_explicit_acknowledgement() {
        use crate::execution::RootedValueSequence;

        let tab = Rc::new(Tab::default());
        let issued = WebViewerTab::new(tab.clone());
        let host = Rc::new(Host::new(issued.clone()));
        let selected =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(RuntimeServicePorts::default().with_host(host.clone()));
        let presenter = &host.presenter;
        let request = || WebViewerRequest {
            content: WebViewerContent::CurrentOrBlank,
            options: WebViewerOptions::default(),
        };

        let rejected =
            block_on(
                selected.present_web_viewer_with_outputs(request(), true, |receiver, _| {
                    let Some(Value::HandleObject(handle)) = receiver else {
                        panic!("expected a rooted pending Viewer receiver");
                    };
                    assert!(!selected.web_viewer_receiver_is_live(&handle));
                    Err(viewer_error(
                        "test output admission failed",
                        "RunMat:test:NoOutput",
                    ))
                }),
            );
        assert_eq!(
            rejected.err().unwrap().identifier(),
            Some("RunMat:test:NoOutput")
        );
        assert!(issued.0.receiver.get().is_none());
        assert!(issued.0.owner.borrow().is_none());

        let source = CancellationSource::new();
        let cancelled = selected.clone().with_cancellation_token(source.token());
        let rejected =
            block_on(
                cancelled.present_web_viewer_with_outputs(request(), true, |_, _| {
                    source.cancel(CancellationReason::User);
                    Ok(RootedValueSequence::empty())
                }),
            );
        assert!(rejected.is_err());
        assert_eq!(presenter.abandoned.get(), 2);
        assert_eq!(presenter.calls.get(), 0);

        let old = block_on(selected.execute_web_call(&[], 2, 16)).unwrap();
        let Value::HandleObject(old_handle) = &old.as_slice()[1] else {
            panic!("expected a Viewer handle");
        };
        let revoked =
            block_on(
                selected.present_web_viewer_with_outputs(request(), false, |_, _| {
                    presenter.revoked.set(true);
                    Ok(RootedValueSequence::empty())
                }),
            );
        assert_eq!(
            revoked.err().unwrap().identifier(),
            Some("RunMat:web:ViewerRetired")
        );
        presenter.revoked.set(false);
        assert!(selected.web_viewer_receiver_is_live(old_handle));
        assert_eq!(presenter.calls.get(), 1);
        assert_eq!(presenter.abandoned.get(), 3);

        presenter.plan.replace(CommitPlan::Reject);
        let rejected = block_on(selected.execute_web_call(&[], 2, 16));
        assert_eq!(
            rejected.err().unwrap().identifier(),
            Some("RunMat:test:UnchangedViewer")
        );
        assert_eq!(presenter.changes.get(), 1);
        assert!(selected.web_viewer_receiver_is_live(old_handle));

        let source = CancellationSource::new();
        let race = selected.clone().with_cancellation_token(source.token());
        presenter
            .plan
            .replace(CommitPlan::CancelAtAcknowledgement(source));
        let acknowledged = block_on(race.execute_web_call(&[], 2, 16)).unwrap();
        assert_eq!(acknowledged.as_slice(), old.as_slice());

        let source = CancellationSource::new();
        let race = selected.clone().with_cancellation_token(source.token());
        presenter
            .plan
            .replace(CommitPlan::CancelWhilePending(source));
        let unknown = block_on(race.execute_web_call(&[], 2, 16));
        assert_eq!(
            unknown.err().unwrap().identifier(),
            Some("RunMat:web:ViewerCommitUnknown")
        );
        assert_eq!(presenter.calls.get(), 4, "no publication is retried");
        assert_eq!(presenter.changes.get(), 3);
        assert_eq!(
            tab.close_calls.get(),
            0,
            "never roll back by closing a reused tab"
        );
        assert!(selected.web_viewer_receiver_is_live(old_handle));
    }

    #[test]
    fn web_viewer_closes_only_the_selected_tab_and_retires_pending_close() {
        let tab = Rc::new(Tab::default());
        let issued = WebViewerTab::new(tab.clone());
        let host = Rc::new(Host::new(issued.clone()));
        let context = || {
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(RuntimeServicePorts::default().with_host(host.clone()))
        };
        let selected = context();
        let opened = WebViewerHandle {
            tab: issued.clone(),
        };
        let open = |runtime: &RuntimeContext| block_on(runtime.execute_web_call(&[], 2, 16));
        let close = |runtime: &RuntimeContext, value: &Value| {
            block_on(close_builtin(
                Some(runtime.clone()),
                builtin_arguments(vec![value.clone()]),
            ))
        };
        let isvalid = |runtime: &RuntimeContext, value: &Value| {
            block_on(crate::call_builtin_async_in_context(
                runtime,
                "isvalid",
                std::slice::from_ref(value),
            ))
            .unwrap()
            .value()
            .clone()
        };
        let receiver_outputs = open(&selected).unwrap();
        let alias_outputs = open(&selected).unwrap();
        let receiver = &receiver_outputs.as_slice()[1];
        let alias = &alias_outputs.as_slice()[1];
        let Value::HandleObject(handle) = receiver else {
            panic!("viewer must be a scalar MATLAB handle");
        };
        assert_eq!(handle.class_name, HTML_VIEWER);
        assert_eq!(receiver, alias);
        assert_eq!(
            runmat_gc::gc_with_value(&handle.target, |value| match value {
                Value::Object(object) => object.persistence_payload_kind(),
                _ => panic!("not an object backing the handle"),
            })
            .unwrap(),
            ObjectPersistencePayloadKind::WebViewerReceiver
        );
        assert!(crate::execution::value_codec::encode_inline_value(receiver).is_err());
        assert_eq!(isvalid(&selected, receiver), Value::Bool(true));
        let foreign = context();
        {
            let _scope = selected.enter();
            assert!(
                !crate::is_handle_valid(handle),
                "ambient scope grants no authority"
            );
            assert_eq!(
                block_on(crate::builtins::introspection::isvalid::isvalid_builtin(
                    None,
                    receiver.clone(),
                ))
                .unwrap(),
                Value::Bool(false)
            );
            assert_eq!(isvalid(&foreign, receiver), Value::Bool(false));
        }
        {
            let _scope = foreign.enter();
            assert_eq!(isvalid(&selected, receiver), Value::Bool(true));
        }
        let mut invalid = handle.clone();
        invalid.valid = false;
        let invalid = Value::HandleObject(invalid);
        assert_eq!(isvalid(&selected, &invalid), Value::Bool(false));
        assert_eq!(
            close(&selected, &invalid).unwrap_err().identifier(),
            Some("RunMat:close:InvalidHandle")
        );
        assert!(!crate::object::handle_validity::set(Some(&foreign), handle, false).unwrap());
        assert_eq!(isvalid(&selected, receiver), Value::Bool(true));
        assert_eq!(
            block_on(foreign.close_web_viewer(&opened))
                .unwrap_err()
                .identifier(),
            Some("RunMat:web:ViewerOwnerMismatch")
        );
        let replacement = selected.clone().with_service_ports(
            RuntimeServicePorts::default().with_host(Rc::new(Host::new(issued))),
        );
        for runtime in [&foreign, &replacement] {
            assert_eq!(isvalid(runtime, receiver), Value::Bool(false));
            assert_eq!(
                close(runtime, receiver).unwrap_err().identifier(),
                Some("RunMat:close:InvalidHandle")
            );
            let Err(error) = open(runtime) else {
                panic!("a tab cannot be presented by a different owner");
            };
            assert_eq!(error.identifier(), Some("RunMat:web:ViewerOwnerMismatch"));
        }

        let forged = runmat_gc::gc_allocate_rooted(Value::Object(
            ObjectInstance::new(HTML_VIEWER).with_web_viewer_receiver(),
        ))
        .unwrap();
        let forged_receiver = Value::HandleObject(HandleRef {
            class_name: HTML_VIEWER.into(),
            target: forged.handle(),
            valid: true,
        });
        assert_eq!(
            close(&selected, &forged_receiver).unwrap_err().identifier(),
            Some("RunMat:close:InvalidHandle")
        );
        {
            let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
            let mixed = block_on(close_builtin(
                Some(selected.clone()),
                builtin_arguments(vec![receiver.clone(), Value::Num(1.0)]),
            ))
            .unwrap_err();
            assert_eq!(mixed.identifier(), Some("RunMat:close:InvalidArgument"));
        }
        assert_eq!(tab.close_calls.get(), 0);

        tab.reject_close.set(true);
        assert_eq!(
            close(&selected, alias).unwrap_err().identifier(),
            Some("RunMat:test:UnchangedViewer")
        );
        assert_eq!(isvalid(&selected, receiver), Value::Bool(true));

        tab.defer_close.set(true);
        let mut pending = Box::pin(close_builtin(
            Some(selected.clone()),
            builtin_arguments(vec![receiver.clone()]),
        ));
        assert!(pending
            .as_mut()
            .poll(&mut Context::from_waker(noop_waker_ref()))
            .is_pending());
        assert_eq!(
            close(&selected, alias).unwrap_err().identifier(),
            Some("RunMat:web:ViewerClosePending")
        );
        drop(pending);
        assert_eq!(
            close(&selected, alias).unwrap_err().identifier(),
            Some("RunMat:web:ViewerCloseUnknown"),
            "an unacknowledged submission cannot be retried"
        );
        assert_eq!(isvalid(&selected, receiver), Value::Bool(false));
        opened.tab.retire();
        assert_eq!(
            block_on(selected.close_web_viewer(&opened))
                .unwrap_err()
                .identifier(),
            Some("RunMat:web:ViewerClosed")
        );
        assert_eq!(tab.close_calls.get(), 2);
        let Err(error) = open(&selected) else {
            panic!("a retired tab must not be published again");
        };
        assert_eq!(error.identifier(), Some("RunMat:web:ViewerRetired"));
        assert_eq!(isvalid(&selected, receiver), Value::Bool(false));

        let successor = Rc::new(Tab::default());
        let successor_tab = WebViewerTab::new(successor.clone());
        host.tab.replace(successor_tab.clone());
        let successor_outputs = open(&selected).unwrap();
        let successor_receiver = &successor_outputs.as_slice()[1];
        assert_ne!(successor_receiver, receiver);
        assert_eq!(
            close(&selected, receiver).unwrap_err().identifier(),
            Some("RunMat:close:InvalidHandle")
        );
        let source = CancellationSource::new();
        let race = selected.clone().with_cancellation_token(source.token());
        successor.cancel_at_close_ack.replace(Some(source));
        assert_eq!(close(&race, successor_receiver).unwrap(), 1.0);
        assert_eq!(isvalid(&selected, successor_receiver), Value::Bool(false));
        assert_eq!(
            close(&selected, successor_receiver)
                .unwrap_err()
                .identifier(),
            Some("RunMat:close:InvalidHandle")
        );
        assert_eq!(successor.close_calls.get(), 1);
    }
}
