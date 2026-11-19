//! Language receivers for admitted, non-durable HTML Viewer tabs.
use super::super::invalid_viewer_close_handle;
use super::{viewer_error, TabState, ViewerTabInner, WebViewerHandle, WebViewerTab};
use crate::context::RuntimeContext;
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

/// A root reserved while the selected tab has an exclusive presentation in
/// flight. The target cannot resolve through the registry before acknowledgement.
pub(super) struct PreparedViewerReceiver<'a> {
    registry: &'a WebViewerReceivers,
    tab: &'a ViewerTabInner,
    target: GcHandle,
    provisional: bool,
}

impl<'a> PreparedViewerReceiver<'a> {
    pub(super) fn new(
        runtime: &'a RuntimeContext,
        tab: &'a WebViewerTab,
    ) -> Result<Self, RuntimeError> {
        let tab = &tab.0;
        let registry = &runtime.state().web_viewers;
        let (target, provisional) = if let Some(target) = tab.receiver.get() {
            (target, false)
        } else {
            let object = ObjectInstance::new(HTML_VIEWER).with_web_viewer_receiver();
            let root = gc_allocate_rooted(Value::Object(object)).map_err(|source| {
                crate::build_runtime_error("web: could not allocate the HTML Viewer receiver")
                    .with_identifier("RunMat:web:ViewerReceiverAllocation")
                    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                    .with_source(source)
                    .build()
            })?;
            let target = root.handle();
            registry.0.borrow_mut().insert(
                target,
                ReceiverRecord {
                    tab: Rc::downgrade(tab),
                    _root: root,
                },
            );
            (target, true)
        };
        let prepared = Self {
            registry,
            tab,
            target,
            provisional,
        };
        if !check_target(target) {
            return Err(viewer_error(
                "The HTML Viewer receiver is no longer valid",
                "RunMat:web:ViewerRetired",
            ));
        }
        Ok(prepared)
    }

    pub(super) fn value(&self) -> Value {
        Value::HandleObject(HandleRef {
            class_name: HTML_VIEWER.into(),
            target: self.target,
            valid: true,
        })
    }

    pub(super) fn acknowledge(mut self) {
        // A presenter can acknowledge a completed change even if its user
        // subsequently dismissed the tab before Runtime received the reply.
        if self.provisional && self.tab.state.get() == TabState::Open {
            self.tab.receiver.set(Some(self.target));
            self.provisional = false;
        }
    }
}

impl Drop for PreparedViewerReceiver<'_> {
    fn drop(&mut self) {
        if self.provisional {
            self.registry.retire_target(self.target);
        }
    }
}

impl RuntimeContext {
    /// Resolve by the session registry's exact GC epoch, not the public class
    /// header alone. The original presenter still has to own the tab.
    fn resolve_web_viewer_receiver(&self, receiver: &HandleRef) -> Option<WebViewerHandle> {
        if !receiver.valid || receiver.class_name != HTML_VIEWER {
            return None;
        }
        let tab = self.state().web_viewers.resolve(receiver.target)?;
        if !tab.owned_by(self)
            || tab.receiver.get() != Some(receiver.target)
            || !check_target(receiver.target)
        {
            return None;
        }
        Some(WebViewerHandle {
            tab: WebViewerTab(tab),
        })
    }

    pub(crate) fn web_viewer_receiver_is_live(&self, receiver: &HandleRef) -> bool {
        self.resolve_web_viewer_receiver(receiver)
            .is_some_and(|handle| {
                matches!(handle.tab.0.state.get(), TabState::Open | TabState::Closing)
            })
    }

    pub(crate) async fn close_web_viewer_receiver(
        &self,
        receiver: &HandleRef,
    ) -> Result<(), RuntimeError> {
        let handle = self
            .resolve_web_viewer_receiver(receiver)
            .ok_or_else(invalid_viewer_close_handle)?;
        self.close_web_viewer(&handle).await
    }
}

fn check_target(target: GcHandle) -> bool {
    gc_with_value(&target, |value| {
        matches!(value, Value::Object(object)
            if object.is_class(HTML_VIEWER) && object.is_web_viewer_receiver())
    })
    .unwrap_or(false)
}
