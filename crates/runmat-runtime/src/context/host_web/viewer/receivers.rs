//! Language receivers for admitted, non-durable HTML Viewer tabs.
use super::super::invalid_viewer_close_handle;
use super::{
    viewer_error, viewer_owner_mismatch, TabState, ViewerTabInner, WebViewerHandle, WebViewerTab,
};
use crate::context::{host_allocation::require_unbounded_workspace, RuntimeContext};
use crate::execution::RootedValue;
use crate::RuntimeError;
use runmat_gc::{gc_allocate_rooted, gc_with_value, ExplicitRoot, GcHandle};
use runmat_types::standard::HTML_VIEWER;
use runmat_value::{HandleRef, ObjectInstance, Value};
use std::{
    cell::RefCell,
    collections::HashMap,
    rc::{Rc, Weak},
};

#[derive(Debug, Default)]
pub(in crate::context) struct WebViewerReceivers(RefCell<HashMap<GcHandle, ReceiverRecord>>);

#[derive(Debug)]
struct ReceiverRecord {
    tab: Weak<ViewerTabInner>,
    // The issuing session keeps one target alive until this tab retires.
    // The selected presenter owns the tab, so this record never owns it back.
    _root: ExplicitRoot,
}

impl WebViewerReceivers {
    pub(super) fn retire_target(&self, target: GcHandle) {
        let retired = self.0.borrow_mut().remove(&target);
        // Root retirement may notify the host. The registry borrow is over.
        drop(retired);
    }

    fn resolve(&self, target: GcHandle) -> Option<Rc<ViewerTabInner>> {
        self.0.borrow().get(&target)?.tab.upgrade()
    }
}

impl RuntimeContext {
    pub(in crate::context) fn publish_web_viewer_receiver(
        &self,
        handle: &WebViewerHandle,
    ) -> Result<RootedValue, RuntimeError> {
        let tab = &handle.tab.0;
        let check = || {
            require_unbounded_workspace(
                Some(self),
                "web",
                "publishing an HTML Viewer receiver requires an unbounded workspace",
            )?;
            if !tab.owned_by(self) {
                return Err(viewer_owner_mismatch());
            }
            if tab.state.get() != TabState::Open {
                return Err(viewer_error(
                    "The HTML Viewer tab is not open",
                    "RunMat:web:ViewerRetired",
                ));
            }
            Ok(())
        };
        check()?;
        let target = if let Some(target) = tab.receiver.get() {
            target
        } else {
            let object = ObjectInstance::new(HTML_VIEWER).with_web_viewer_receiver();
            let root = gc_allocate_rooted(Value::Object(object)).map_err(|source| {
                crate::build_runtime_error("web: could not allocate the HTML Viewer receiver")
                    .with_identifier("RunMat:web:ViewerReceiverAllocation")
                    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                    .with_source(source)
                    .build()
            })?;
            // Allocation may reenter. Prefer a receiver already published by a
            // reentrant open of this tab, and never publish after retirement.
            check()?;
            if let Some(target) = tab.receiver.get() {
                target
            } else {
                let target = root.handle();
                self.state().web_viewers.0.borrow_mut().insert(
                    target,
                    ReceiverRecord {
                        tab: Rc::downgrade(tab),
                        _root: root,
                    },
                );
                tab.receiver.set(Some(target));
                target
            }
        };
        let receiver = HandleRef {
            class_name: HTML_VIEWER.into(),
            target,
            valid: true,
        };
        let output = RootedValue::in_context(Value::HandleObject(receiver.clone()), self)?;
        check()?;
        if !check_target(&receiver) {
            return Err(viewer_error(
                "The HTML Viewer receiver is no longer valid",
                "RunMat:web:ViewerRetired",
            ));
        }
        Ok(output)
    }

    /// Resolve by the session registry's exact GC epoch, not the public class
    /// header alone. The original presenter still has to own the tab.
    fn resolve_web_viewer_receiver(&self, receiver: &HandleRef) -> Option<WebViewerHandle> {
        if receiver.class_name != HTML_VIEWER {
            return None;
        }
        let tab = self.state().web_viewers.resolve(receiver.target)?;
        if !tab.owned_by(self)
            || tab.receiver.get() != Some(receiver.target)
            || !check_target(receiver)
        {
            return None;
        }
        Some(WebViewerHandle {
            tab: WebViewerTab(tab),
        })
    }

    pub(crate) fn web_viewer_receiver_is_live(&self, receiver: &HandleRef) -> bool {
        self.resolve_web_viewer_receiver(receiver)
            .is_some_and(|handle| handle.tab.0.state.get() != TabState::Closed)
    }

    pub(crate) async fn close_web_viewer_receiver(
        &self,
        receiver: &HandleRef,
    ) -> Result<(), RuntimeError> {
        if !receiver.valid {
            return Err(invalid_viewer_close_handle());
        }
        let handle = self
            .resolve_web_viewer_receiver(receiver)
            .ok_or_else(invalid_viewer_close_handle)?;
        self.close_web_viewer(&handle).await
    }
}

fn check_target(receiver: &HandleRef) -> bool {
    gc_with_value(&receiver.target, |value| {
        matches!(value, Value::Object(object)
            if object.is_class(HTML_VIEWER)
                && object.is_web_viewer_receiver()
                && crate::object_handle_flag_valid(object))
    })
    .unwrap_or(false)
}
