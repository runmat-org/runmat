//! Selected application presentation and retirement of HTML Viewer tabs.
use super::{SelectedWebDocument, WebViewerOptions};
use crate::context::{
    host_allocation::require_unbounded_workspace, RuntimeContext, RuntimeContextState,
    RuntimeHostService, RuntimeServiceFuture,
};
use crate::RuntimeError;
use std::{
    cell::{Cell, RefCell},
    rc::{Rc, Weak},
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
    fn close(&self) -> RuntimeServiceFuture<Result<(), RuntimeError>>;
}

pub struct WebViewerHostPresentation {
    pub tab: WebViewerTab,
    pub current_address: String,
}

pub struct WebViewerOpened {
    pub handle: WebViewerHandle,
    pub current_address: String,
}

/// Nonserializable tab authority bound to the original session and host.
/// Clones share the pending close attempt and accepted terminal state.
#[derive(Clone)]
pub struct WebViewerHandle {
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
    Closed,
}

struct ClosingTab<'a>(&'a Cell<TabState>);

impl Drop for ClosingTab<'_> {
    fn drop(&mut self) {
        if self.0.get() == TabState::Closing {
            self.0.set(TabState::Open);
        }
    }
}

impl RuntimeContext {
    pub async fn show_web_viewer(
        &self,
        request: WebViewerRequest,
    ) -> Result<WebViewerOpened, RuntimeError> {
        let require_workspace = || {
            require_unbounded_workspace(
                Some(self),
                "web",
                "the viewer transport requires an unbounded workspace",
            )
        };
        require_workspace()?;
        let host = self
            .service_ports()
            .host()
            .filter(|host| host.supports_web_viewer())
            .ok_or_else(viewer_unavailable)?;
        let WebViewerHostPresentation {
            tab,
            current_address,
        } = self
            .cpu_cooperation()
            .await_cancellable(async { host.present_web_viewer(request).await })
            .await
            .map_err(|error| error.into_runtime_error_in_context(Some(self)))??;
        require_workspace()?;
        if tab.0.state.get() != TabState::Open
            || !self
                .service_ports()
                .host()
                .is_some_and(|current| Rc::ptr_eq(current, host))
        {
            return Err(viewer_error(
                "The HTML Viewer returned a retired tab or host",
                "RunMat:web:ViewerRetired",
            ));
        }
        {
            let mut owner = tab.0.owner.borrow_mut();
            match owner.as_ref() {
                Some(owner) if !owner.matches(self) => return Err(viewer_owner_mismatch()),
                Some(_) => {}
                None => {
                    *owner = Some(TabOwner {
                        session: Rc::downgrade(self.state()),
                        presenter: Rc::downgrade(host),
                    });
                }
            }
        }
        Ok(WebViewerOpened {
            handle: WebViewerHandle { tab },
            current_address,
        })
    }

    pub async fn close_web_viewer(&self, handle: &WebViewerHandle) -> Result<(), RuntimeError> {
        let tab = &handle.tab.0;
        if !tab.owned_by(self) {
            return Err(viewer_owner_mismatch());
        }
        require_unbounded_workspace(
            Some(self),
            "close",
            "HTML Viewer close requires an unbounded workspace",
        )?;
        match tab.state.get() {
            TabState::Open => tab.state.set(TabState::Closing),
            TabState::Closing => {
                return Err(viewer_error(
                    "HTML Viewer tab is already closing",
                    "RunMat:web:ViewerClosePending",
                ))
            }
            TabState::Closed => {
                return Err(viewer_error(
                    "HTML Viewer tab is closed",
                    "RunMat:web:ViewerClosed",
                ))
            }
        }
        let _attempt = ClosingTab(&tab.state);
        self.cpu_cooperation()
            .await_cancellable(async { tab.operation.close().await })
            .await
            .map_err(|error| error.into_runtime_error_in_context(Some(self)))??;
        tab.retire();
        Ok(())
    }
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
    use runmat_types::standard::HTML_VIEWER;
    use runmat_value::{HandleRef, ObjectInstance, ObjectPersistencePayloadKind, Value};
    use std::{future::Future, task::Context};

    #[derive(Default)]
    struct Tab {
        defer_close: Cell<bool>,
        close_calls: Cell<usize>,
    }

    impl RuntimeWebViewerTab for Tab {
        fn close(&self) -> RuntimeServiceFuture<Result<(), RuntimeError>> {
            self.close_calls.set(self.close_calls.get() + 1);
            if self.defer_close.get() {
                Box::pin(std::future::pending())
            } else {
                Box::pin(async { Ok(()) })
            }
        }
    }

    struct Host(RefCell<WebViewerTab>);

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
            true
        }
        fn present_web_viewer(
            &self,
            request: WebViewerRequest,
        ) -> RuntimeServiceFuture<Result<WebViewerHostPresentation, RuntimeError>> {
            assert!(matches!(request.content, WebViewerContent::CurrentOrBlank));
            let tab = self.0.borrow().clone();
            Box::pin(async move {
                Ok(WebViewerHostPresentation {
                    tab,
                    current_address: "about:blank".into(),
                })
            })
        }
    }

    #[test]
    fn web_viewer_closes_only_the_selected_tab_and_retires_pending_close() {
        let tab = Rc::new(Tab::default());
        let issued = WebViewerTab::new(tab.clone());
        let host = Rc::new(Host(RefCell::new(issued.clone())));
        let context = || {
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(RuntimeServicePorts::default().with_host(host.clone()))
        };
        let selected = context();
        let open = |runtime: &RuntimeContext| {
            block_on(runtime.show_web_viewer(WebViewerRequest {
                content: WebViewerContent::CurrentOrBlank,
                options: WebViewerOptions::default(),
            }))
        };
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
        let opened = open(&selected).unwrap();
        assert_eq!(opened.current_address, "about:blank");
        let language_viewer = || {
            block_on(selected.execute_web_call(&[], 2, 16))
                .unwrap()
                .viewer
                .unwrap()
        };
        let receiver = language_viewer();
        let alias = language_viewer();
        let Value::HandleObject(handle) = receiver.value() else {
            panic!("viewer must be a scalar MATLAB handle");
        };
        assert_eq!(handle.class_name, HTML_VIEWER);
        assert_eq!(receiver.value(), alias.value());
        assert_eq!(
            runmat_gc::gc_with_value(&handle.target, |value| match value {
                Value::Object(object) => object.persistence_payload_kind(),
                _ => panic!("not an object backing the handle"),
            })
            .unwrap(),
            ObjectPersistencePayloadKind::WebViewerReceiver
        );
        assert!(crate::execution::value_codec::encode_inline_value(receiver.value()).is_err());
        assert_eq!(isvalid(&selected, receiver.value()), Value::Bool(true));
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
                    receiver.value().clone(),
                ))
                .unwrap(),
                Value::Bool(false)
            );
            assert_eq!(isvalid(&foreign, receiver.value()), Value::Bool(false));
        }
        {
            let _scope = foreign.enter();
            assert_eq!(isvalid(&selected, receiver.value()), Value::Bool(true));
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
        assert_eq!(isvalid(&selected, receiver.value()), Value::Bool(true));
        assert_eq!(
            block_on(foreign.close_web_viewer(&opened.handle))
                .unwrap_err()
                .identifier(),
            Some("RunMat:web:ViewerOwnerMismatch")
        );
        let replacement = selected.clone().with_service_ports(
            RuntimeServicePorts::default().with_host(Rc::new(Host(RefCell::new(issued)))),
        );
        for runtime in [&foreign, &replacement] {
            assert_eq!(isvalid(runtime, receiver.value()), Value::Bool(false));
            assert_eq!(
                close(runtime, receiver.value()).unwrap_err().identifier(),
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
                builtin_arguments(vec![receiver.value().clone(), Value::Num(1.0)]),
            ))
            .unwrap_err();
            assert_eq!(mixed.identifier(), Some("RunMat:close:InvalidArgument"));
        }
        assert_eq!(tab.close_calls.get(), 0);

        tab.defer_close.set(true);
        let mut pending = Box::pin(close_builtin(
            Some(selected.clone()),
            builtin_arguments(vec![receiver.value().clone()]),
        ));
        assert!(pending
            .as_mut()
            .poll(&mut Context::from_waker(noop_waker_ref()))
            .is_pending());
        assert_eq!(
            close(&selected, alias.value()).unwrap_err().identifier(),
            Some("RunMat:web:ViewerClosePending")
        );
        drop(pending);
        tab.defer_close.set(false);
        assert_eq!(close(&selected, alias.value()).unwrap(), 1.0);
        assert_eq!(
            block_on(selected.close_web_viewer(&opened.handle))
                .unwrap_err()
                .identifier(),
            Some("RunMat:web:ViewerClosed")
        );
        assert_eq!(tab.close_calls.get(), 2);
        let Err(error) = open(&selected) else {
            panic!("a retired tab must not be published again");
        };
        assert_eq!(error.identifier(), Some("RunMat:web:ViewerRetired"));
        assert_eq!(isvalid(&selected, receiver.value()), Value::Bool(false));

        let successor = Rc::new(Tab::default());
        let successor_tab = WebViewerTab::new(successor.clone());
        host.0.replace(successor_tab.clone());
        let successor_receiver = language_viewer();
        assert_ne!(successor_receiver.value(), receiver.value());
        assert_eq!(
            close(&selected, receiver.value()).unwrap_err().identifier(),
            Some("RunMat:close:InvalidHandle")
        );
        successor_tab.retire();
        assert_eq!(
            close(&selected, successor_receiver.value())
                .unwrap_err()
                .identifier(),
            Some("RunMat:close:InvalidHandle")
        );
        assert_eq!(successor.close_calls.get(), 0);
    }
}
