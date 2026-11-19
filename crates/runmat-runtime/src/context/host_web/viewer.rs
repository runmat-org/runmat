//! Selected application presentation and retirement of HTML Viewer tabs.
use super::{SelectedWebDocument, WebViewerOptions};
use crate::context::{
    host_allocation::require_unbounded_workspace, RuntimeContext, RuntimeHostService,
    RuntimeServiceFuture,
};
use crate::RuntimeError;
use std::{
    cell::Cell,
    rc::{Rc, Weak},
    sync,
};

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
    session: sync::Weak<()>,
    issuer: Weak<dyn RuntimeHostService>,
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
}

impl WebViewerTab {
    pub fn new(operation: Rc<dyn RuntimeWebViewerTab>) -> Self {
        Self(Rc::new(ViewerTabInner {
            operation,
            state: Cell::new(TabState::Open),
        }))
    }

    /// Retire this exact tab after an observed manual dismissal.
    pub fn retire(&self) {
        self.0.state.set(TabState::Closed);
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
        Ok(WebViewerOpened {
            handle: WebViewerHandle {
                session: self.session_lease(),
                issuer: Rc::downgrade(host),
                tab,
            },
            current_address,
        })
    }

    pub async fn close_web_viewer(&self, handle: &WebViewerHandle) -> Result<(), RuntimeError> {
        let issued_here = sync::Weak::ptr_eq(&self.session_lease(), &handle.session)
            && self
                .service_ports()
                .host()
                .is_some_and(|host| handle.issuer.ptr_eq(&Rc::downgrade(host)));
        if !issued_here {
            return Err(viewer_error(
                "HTML Viewer handle belongs to a different session or host",
                "RunMat:web:ViewerOwnerMismatch",
            ));
        }
        let tab = &handle.tab.0;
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
        let attempt = ClosingTab(&tab.state);
        self.cpu_cooperation()
            .await_cancellable(async { tab.operation.close().await })
            .await
            .map_err(|error| error.into_runtime_error_in_context(Some(self)))??;
        attempt.0.set(TabState::Closed);
        Ok(())
    }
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
    use crate::context::{HostInteraction, RuntimeServicePorts};
    use futures::{executor::block_on, task::noop_waker_ref};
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

    struct Host(WebViewerTab);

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
            let tab = self.0.clone();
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
        let host = Rc::new(Host(WebViewerTab::new(tab.clone())));
        let context = || {
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(RuntimeServicePorts::default().with_host(host.clone()))
        };
        let selected = context();
        let open = || {
            block_on(selected.show_web_viewer(WebViewerRequest {
                content: WebViewerContent::CurrentOrBlank,
                options: WebViewerOptions::default(),
            }))
        };
        let opened = open().unwrap();
        assert_eq!(opened.current_address, "about:blank");
        let alias = open().unwrap().handle;
        assert_eq!(
            block_on(context().close_web_viewer(&alias))
                .unwrap_err()
                .identifier(),
            Some("RunMat:web:ViewerOwnerMismatch")
        );
        assert_eq!(tab.close_calls.get(), 0);
        tab.defer_close.set(true);
        let mut pending = Box::pin(selected.close_web_viewer(&opened.handle));
        assert!(pending
            .as_mut()
            .poll(&mut Context::from_waker(noop_waker_ref()))
            .is_pending());
        assert_eq!(
            block_on(selected.close_web_viewer(&alias))
                .unwrap_err()
                .identifier(),
            Some("RunMat:web:ViewerClosePending")
        );
        drop(pending);
        tab.defer_close.set(false);
        block_on(selected.close_web_viewer(&alias)).unwrap();
        assert_eq!(
            block_on(selected.close_web_viewer(&opened.handle))
                .unwrap_err()
                .identifier(),
            Some("RunMat:web:ViewerClosed")
        );
        assert_eq!(tab.close_calls.get(), 2);
        let Err(error) = open() else {
            panic!("a retired tab must not be published again");
        };
        assert_eq!(error.identifier(), Some("RunMat:web:ViewerRetired"));
    }
}
