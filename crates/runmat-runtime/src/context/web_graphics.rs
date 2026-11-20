//! Explicit same-worker service for a selected Figure/surface issuance.
use super::*;
use crate::builtins::plotting::{state, web::WebSurfacePresentationPort};
use crate::{build_runtime_error, RuntimeError};
use std::{
    cell::{Cell, RefCell},
    future::Future,
    num::NonZeroUsize,
    pin::Pin,
    rc::{Rc, Weak},
    sync::atomic::{AtomicU32, Ordering},
    task::{Context, Poll},
};

fn error(message: &'static str) -> RuntimeError {
    build_runtime_error(message)
        .with_identifier("RunMat:graphics:WebPresentation")
        .build()
}

/// A newly mounted canvas issued by the selected embedding host. Its release
/// closes only that mount, including if the first Figure never publishes.
pub struct WebMountedAppSurface {
    surface: u32,
    publish: Option<Box<dyn FnOnce(u32)>>,
    release: Option<Box<dyn FnOnce()>>,
}

impl WebMountedAppSurface {
    pub fn new(
        surface: u32,
        publish: impl FnOnce(u32) + 'static,
        release: impl FnOnce() + 'static,
    ) -> Self {
        Self {
            surface,
            publish: Some(Box::new(publish)),
            release: Some(Box::new(release)),
        }
    }
}

impl Drop for WebMountedAppSurface {
    fn drop(&mut self) {
        if let Some(release) = self.release.take() {
            release();
        }
    }
}

pub type WebAppSurfaceOpener =
    Rc<dyn Fn() -> RuntimeServiceFuture<Result<WebMountedAppSurface, RuntimeError>>>;

struct Selection {
    port: Rc<WebSurfacePresentationPort>,
    input_epoch: u32,
    mount: RefCell<Option<WebMountedAppSurface>>,
}

impl Selection {
    fn new(
        port: WebSurfacePresentationPort,
        mount: Option<WebMountedAppSurface>,
    ) -> Result<Rc<Self>, RuntimeError> {
        // An event captured before a reattach must not address its successor,
        // even if the reported surface ID and Figure look unchanged.
        static NEXT_EPOCH: AtomicU32 = AtomicU32::new(1);
        let input_epoch = NEXT_EPOCH
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                next.checked_add(1)
            })
            .map_err(|_| error("web graphics attachment generations exhausted"))?;
        Ok(Rc::new(Self {
            port: Rc::new(port),
            input_epoch,
            mount: RefCell::new(mount),
        }))
    }

    fn retire(&self) {
        self.port.retire();
        let mount = self.mount.borrow_mut().take();
        drop(mount);
    }
}

struct Inner {
    identity: RuntimeContextLocalId,
    selection: RefCell<Option<Rc<Selection>>>,
    opener: Option<WebAppSurfaceOpener>,
    opening: RefCell<Weak<()>>,
    callbacks: WeakRuntimeGraphicsCallbackQueue,
    maximum_snapshot_bytes: NonZeroUsize,
    pending: Cell<bool>,
    busy: Cell<bool>,
    retired: Cell<bool>,
}
impl Inner {
    fn check(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        if self.retired.get() || self.identity != runtime.local_identity() {
            return Err(error("web graphics attachment has retired"));
        }
        if let Some(selection) = self.selection.borrow().as_ref() {
            return selection.port.check_context(runtime);
        }
        if runtime.is_cancelled() {
            return Err(error("web graphics invocation was cancelled"));
        }
        super::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "selected web presentation",
            "the existing Web renderer requires unrestricted workspace",
        )
    }
    fn selection(&self) -> Result<Rc<Selection>, RuntimeError> {
        self.selection
            .borrow()
            .clone()
            .ok_or_else(|| error("no selected web surface"))
    }
    fn remove_if(&self, expected: &Rc<Selection>) {
        // Release host-owned cleanup after dropping the RefCell borrow: a
        // mounted host can synchronously observe its abort signal.
        let removed = {
            let mut selected = self.selection.borrow_mut();
            if selected
                .as_ref()
                .is_some_and(|actual| Rc::ptr_eq(actual, expected))
            {
                selected.take()
            } else {
                None
            }
        };
        if let Some(removed) = removed {
            self.pending.set(false);
            removed.retire();
        }
    }
    fn scoped_runtime(&self) -> Result<RuntimeContext, RuntimeError> {
        let runtime = self.origin_runtime()?;
        self.selection()?.port.check_live(&runtime)?;
        Ok(runtime)
    }
    fn origin_runtime(&self) -> Result<RuntimeContext, RuntimeError> {
        let runtime = legacy::active()
            .ok_or_else(|| error("web graphics requires its selected invocation scope"))?;
        self.check(&runtime)?;
        Ok(runtime)
    }
}
pub struct WebGraphicsAttachment(Rc<Inner>);
impl WebGraphicsAttachment {
    pub fn new(
        runtime: &RuntimeContext,
        port: WebSurfacePresentationPort,
        callbacks: WeakRuntimeGraphicsCallbackQueue,
        maximum_snapshot_bytes: NonZeroUsize,
    ) -> Result<Self, RuntimeError> {
        let bound = port.receiver().is_some();
        if bound {
            port.check_live(runtime)?;
        } else {
            port.check_fresh(runtime)?;
        }
        Self::install(
            runtime,
            Some(Selection::new(port, None)?),
            None,
            callbacks,
            maximum_snapshot_bytes,
        )
    }

    pub fn new_lazy(
        runtime: &RuntimeContext,
        opener: WebAppSurfaceOpener,
        callbacks: WeakRuntimeGraphicsCallbackQueue,
        maximum_snapshot_bytes: NonZeroUsize,
    ) -> Result<Self, RuntimeError> {
        Self::install(
            runtime,
            None,
            Some(opener),
            callbacks,
            maximum_snapshot_bytes,
        )
    }

    fn install(
        runtime: &RuntimeContext,
        selection: Option<Rc<Selection>>,
        opener: Option<WebAppSurfaceOpener>,
        callbacks: WeakRuntimeGraphicsCallbackQueue,
        maximum_snapshot_bytes: NonZeroUsize,
    ) -> Result<Self, RuntimeError> {
        if !callbacks
            .upgrade()
            .is_some_and(|queue| queue.belongs_to(runtime.local_identity()))
        {
            return Err(error(
                "web graphics requires its original live callback queue",
            ));
        }
        let bound = selection
            .as_ref()
            .is_some_and(|selected| selected.port.receiver().is_some());
        Ok(Self(Rc::new(Inner {
            identity: runtime.local_identity(),
            selection: RefCell::new(selection),
            opener,
            opening: RefCell::new(Weak::new()),
            callbacks,
            maximum_snapshot_bytes,
            pending: Cell::new(bound),
            busy: Cell::new(false),
            retired: Cell::new(false),
        })))
    }
}
impl RuntimeGraphicsPresentationService for WebGraphicsAttachment {
    fn is_selected_for_presentation(&self) -> bool {
        self.0.opener.is_none() || self.0.selection.borrow().is_some()
    }

    fn flush(&self, _: GraphicsFlushRequest) -> Pin<Box<dyn RuntimeGraphicsFlushOperation>> {
        // Zero-sized Box has no allocation. Bare legacy entry cannot admit a
        // current invocation; canonical Runtime consumers use preparation below.
        Box::pin(ContextRequired)
    }
    fn prepare_flush_in_context(
        &self,
        runtime: &RuntimeContext,
        request: GraphicsFlushRequest,
    ) -> Result<Pin<Box<dyn RuntimeGraphicsFlushOperation>>, RuntimeError> {
        self.0.check(runtime)?; // includes finite refusal before any Box/Vec
        if request.rate != GraphicsFlushRate::Immediate {
            return Err(error(
                "selected web service has no admitted rate/busy timer policy",
            ));
        }
        if request.callbacks == GraphicsCallbackPolicy::Process
            && !self
                .0
                .callbacks
                .upgrade()
                .is_some_and(|queue| queue.belongs_to(runtime.local_identity()))
        {
            return Err(error("web graphics callback owner has retired"));
        }
        let selected = self.0.selection()?;
        let receiver = selected.port.receiver();
        if receiver
            .as_ref()
            .is_none_or(|receiver| !state::graphics_receiver_valid(receiver))
        {
            self.0.pending.set(false);
        }
        let scene = if self.0.pending.get() {
            selected.port.check_live(runtime)?;
            let receiver = receiver.ok_or_else(|| error("selected Figure is absent"))?;
            let runmat_value::GraphicsReceiverKind::Figure { figure } = receiver.kind() else {
                return Err(error("selected web port is not a Figure"));
            };
            let snapshot = state::capture_figure_persistence_snapshot(
                &[state::FigureHandle::from(figure)],
                1,
                self.0.maximum_snapshot_bytes.get(),
            )
            .map_err(|cause| {
                build_runtime_error("web scene snapshot admission failed")
                    .with_source(cause)
                    .build()
            })?;
            let snapshot = snapshot
                .entries
                .into_iter()
                .next()
                .ok_or_else(|| error("selected Figure has retired"))?;
            Some(RuntimeGraphicsScene { receiver, snapshot })
        } else {
            None
        };
        Ok(Box::pin(Flush {
            owner: self.0.clone(),
            selected,
            scene,
            frame: None,
            callbacks: None,
            runtime: runtime.clone(),
            request,
            phase: 0,
            disposition: GraphicsFlushDisposition::NotPublished,
            presentation: GraphicsPresentation::NoFigure,
            owns_busy: false,
        }))
    }
    fn admit_scene_update(
        &self,
        proposal: &RuntimeGraphicsSceneProposal,
    ) -> Result<(), RuntimeError> {
        let runtime = self.0.scoped_runtime()?;
        if proposal.retained_byte_upper_bound() > self.0.maximum_snapshot_bytes.get() {
            return Err(error(
                "web property scene exceeds its selected retention bound",
            ));
        }
        self.0
            .selection()?
            .port
            .admit_scene_update(&runtime, proposal)
    }
    fn admit_fresh_app_figure(
        &self,
        runtime: &RuntimeContext,
        retained_bytes: usize,
    ) -> Result<(), RuntimeError> {
        self.0.check(runtime)?;
        if self.0.busy.get() || retained_bytes > self.0.maximum_snapshot_bytes.get() {
            return Err(error(
                "fresh app Figure exceeds its selected surface or retention capacity",
            ));
        }
        self.0.selection()?.port.check_fresh(runtime)
    }

    fn prepare_fresh_app_figure(
        &self,
        runtime: &RuntimeContext,
        retained_bytes: usize,
    ) -> Result<Option<RuntimeFreshAppFigurePreparation>, RuntimeError> {
        let Some(opener) = self.0.opener.clone() else {
            self.admit_fresh_app_figure(runtime, retained_bytes)?;
            return Ok(None);
        };
        self.0.check(runtime)?;
        if self.0.busy.get() || retained_bytes > self.0.maximum_snapshot_bytes.get() {
            return Err(error(
                "fresh app Figure exceeds selected retention capacity",
            ));
        }
        if self.0.selection.borrow().is_some() || self.0.opening.borrow().upgrade().is_some() {
            return Err(error(
                "app Figure host already owns a selected or mounting surface",
            ));
        }
        let opening = Rc::new(());
        *self.0.opening.borrow_mut() = Rc::downgrade(&opening);
        let runtime = runtime.clone();
        let owner = self.0.clone();
        let operation: RuntimeFreshAppFigurePreparation = Box::pin(async move {
            owner.check(&runtime)?;
            let mount = opener().await?;
            owner.check(&runtime)?;
            if owner.selection.borrow().is_some()
                || !Weak::ptr_eq(&owner.opening.borrow(), &Rc::downgrade(&opening))
            {
                return Err(error(
                    "fresh app canvas request was replaced while mounting",
                ));
            }
            let port = crate::builtins::plotting::web::reserve_fresh_surface_presentation_port(
                &runtime,
                mount.surface,
            )?;
            let selected = Selection::new(port, Some(mount))?;
            *owner.selection.borrow_mut() = Some(selected.clone());
            let reservation: Box<dyn RuntimeFreshAppFigureReservation> = Box::new(WebReservation {
                owner,
                selected,
                committed: false,
            });
            Ok(reservation)
        });
        Ok(Some(operation))
    }

    fn mounts_first_explicit_app_figure(&self) -> bool {
        self.0.opener.is_some() && !self.0.retired.get() && self.0.selection.borrow().is_none()
    }

    fn present_fresh_app_figure(
        &self,
        scene: RuntimeGraphicsScene,
    ) -> Result<Pin<Box<dyn RuntimeGraphicsFlushOperation>>, RuntimeError> {
        let runtime = self.0.origin_runtime()?;
        let retained = scene
            .retained_byte_upper_bound()
            .ok_or_else(|| error("fresh app Figure retention overflowed"))?;
        self.admit_fresh_app_figure(&runtime, retained)?;
        self.0
            .selection()?
            .port
            .clone()
            .present_first_scene(&runtime, scene)
    }
    fn present_scene_update(
        &self,
        scene: RuntimeGraphicsScene,
    ) -> Result<Pin<Box<dyn RuntimeGraphicsFlushOperation>>, RuntimeError> {
        let runtime = self.0.scoped_runtime()?;
        if scene
            .retained_byte_upper_bound()
            .is_none_or(|bytes| bytes > self.0.maximum_snapshot_bytes.get())
        {
            return Err(error("web scene exceeds its selected retention bound"));
        }
        self.0
            .selection()?
            .port
            .clone()
            .present_scene_update(&runtime, scene)
    }
    fn presented_app_geometry(
        &self,
        runtime: &RuntimeContext,
        figure: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        slot: u32,
    ) -> Result<Option<runmat_plot::plots::app_geometry::AppControlGeometry>, RuntimeError> {
        self.0.check(runtime)?;
        self.0
            .selection()?
            .port
            .presented_app_geometry(runtime, figure, scene, slot)
    }
    fn web_app_input_epoch(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
    ) -> Result<u32, RuntimeError> {
        self.0.check(runtime)?;
        let selected = self.0.selection()?;
        selected.port.check_input_surface(runtime, surface)?;
        Ok(selected.input_epoch)
    }

    fn request_web_app_input(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        epoch: u32,
        event: WebGraphicsPointerEvent,
    ) -> Result<Option<GraphicsCallbackHostTicket>, RuntimeError> {
        self.0.check(runtime)?;
        let selected = self.0.selection()?;
        if epoch != selected.input_epoch {
            return Err(error("pointer input belongs to a retired web attachment"));
        }
        let queue = self
            .0
            .callbacks
            .upgrade()
            .filter(|queue| queue.belongs_to(runtime.local_identity()))
            .ok_or_else(|| error("selected app input callback queue retired"))?;
        let Some(gesture) = selected.port.render_app_input(runtime, surface, event)? else {
            return Ok(None);
        };
        state::app_control::request_presented_activation(gesture, &queue.host_admission_token())
    }
    fn stage_scene(
        &self,
        receiver: runmat_value::GraphicsReceiverRef,
    ) -> Result<GraphicsSceneStaging, RuntimeError> {
        self.0.scoped_runtime()?;
        if !self
            .0
            .selection()?
            .port
            .receiver()
            .is_some_and(|current| receiver.shares_lease(&current))
        {
            return Ok(GraphicsSceneStaging::Unowned);
        }
        self.0.pending.set(true);
        Ok(GraphicsSceneStaging::DeferredToFlush)
    }
    fn retire(&self) {
        self.0.retired.set(true);
        self.0.pending.set(false);
        let selection = self.0.selection.borrow_mut().take();
        if let Some(selection) = selection {
            selection.retire();
        }
    }
    fn retire_scene(&self, receiver: &runmat_value::GraphicsReceiverRef) {
        if let Ok(selected) = self.0.selection() {
            if selected
                .port
                .receiver()
                .is_some_and(|current| receiver.shares_lease(&current))
            {
                if self.0.opener.is_none() {
                    self.0.retired.set(true);
                }
                selected.port.retire_selected_figure(receiver);
                self.0.remove_if(&selected);
            }
        }
    }
}

struct WebReservation {
    owner: Rc<Inner>,
    selected: Rc<Selection>,
    committed: bool,
}

impl RuntimeFreshAppFigureReservation for WebReservation {
    fn check_presented(
        &self,
        runtime: &RuntimeContext,
        receiver: &runmat_value::GraphicsReceiverRef,
    ) -> Result<(), RuntimeError> {
        self.owner.check(runtime)?;
        if !Rc::ptr_eq(&self.owner.selection()?, &self.selected)
            || !self
                .selected
                .port
                .receiver()
                .is_some_and(|current| current.shares_lease(receiver))
        {
            return Err(error(
                "fresh app frame does not belong to the mounted surface",
            ));
        }
        self.selected.port.check_live(runtime)
    }

    fn commit(mut self: Box<Self>) {
        self.committed = true;
        let Some(runmat_value::GraphicsReceiverKind::Figure { figure }) = self
            .selected
            .port
            .receiver()
            .map(|receiver| receiver.kind())
        else {
            return;
        };
        // The callback may enter embedding code. Do not keep a borrow while
        // reporting the already committed handle for this one mount.
        let publish = self
            .selected
            .mount
            .borrow_mut()
            .as_mut()
            .and_then(|mount| mount.publish.take());
        if let Some(publish) = publish {
            publish(figure);
        }
    }
}

impl Drop for WebReservation {
    fn drop(&mut self) {
        if !self.committed {
            self.owner.remove_if(&self.selected);
        }
    }
}
impl Drop for WebGraphicsAttachment {
    fn drop(&mut self) {
        self.retire();
    }
}

struct ContextRequired;
impl Future for ContextRequired {
    type Output = Result<GraphicsFlushReceipt, RuntimeError>;
    fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
        Poll::Ready(Err(error(
            "selected web flush requires context-aware preparation",
        )))
    }
}
impl RuntimeGraphicsFlushOperation for ContextRequired {
    fn disposition(&self) -> GraphicsFlushDisposition {
        GraphicsFlushDisposition::NotPublished
    }
    fn abandon(self: Pin<&mut Self>) -> GraphicsFlushDisposition {
        GraphicsFlushDisposition::NotPublished
    }
}
struct Flush {
    owner: Rc<Inner>,
    selected: Rc<Selection>,
    scene: Option<RuntimeGraphicsScene>,
    frame: Option<Pin<Box<dyn RuntimeGraphicsFlushOperation>>>,
    callbacks: Option<Pin<Box<dyn Future<Output = Result<(), RuntimeError>>>>>,
    runtime: RuntimeContext,
    request: GraphicsFlushRequest,
    phase: u8,
    disposition: GraphicsFlushDisposition,
    presentation: GraphicsPresentation,
    owns_busy: bool,
}
impl Flush {
    fn fail(&mut self, error: RuntimeError) -> Poll<Result<GraphicsFlushReceipt, RuntimeError>> {
        self.scene.take();
        self.frame.take();
        self.callbacks.take();
        self.phase = 3;
        self.release_busy();
        Poll::Ready(Err(error))
    }
    fn release_busy(&mut self) {
        if self.owns_busy {
            self.owner.busy.set(false);
            self.owns_busy = false;
        }
    }
    fn observe(&mut self, next: GraphicsFlushDisposition) {
        self.disposition = match (self.disposition, next) {
            (GraphicsFlushDisposition::Published, _) | (_, GraphicsFlushDisposition::Published) => {
                GraphicsFlushDisposition::Published
            }
            (GraphicsFlushDisposition::Indeterminate, _)
            | (_, GraphicsFlushDisposition::Indeterminate) => {
                GraphicsFlushDisposition::Indeterminate
            }
            _ => GraphicsFlushDisposition::NotPublished,
        };
    }
}
impl Future for Flush {
    type Output = Result<GraphicsFlushReceipt, RuntimeError>;
    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if let Err(error) = this.owner.check(&this.runtime) {
            return this.fail(error);
        }
        if !this
            .owner
            .selection
            .borrow()
            .as_ref()
            .is_some_and(|selected| Rc::ptr_eq(selected, &this.selected))
        {
            return this.fail(error("selected surface changed during a web flush"));
        }
        if this.phase == 0 {
            if this.owner.busy.replace(true) {
                return this.fail(error("web graphics renderer is busy"));
            }
            this.owns_busy = true;
            if let Some(scene) = this.scene.take() {
                match this
                    .selected
                    .port
                    .clone()
                    .present_scene_update(&this.runtime, scene)
                {
                    Ok(frame) => this.frame = Some(frame),
                    Err(error) => {
                        return this.fail(error);
                    }
                }
            }
            this.phase = 1;
        }
        if this.phase == 1 {
            if let Some(frame) = &mut this.frame {
                let result = frame.as_mut().poll(context);
                let disposition = frame.disposition();
                this.observe(disposition);
                match result {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(Err(error)) => {
                        return this.fail(error);
                    }
                    Poll::Ready(Ok(receipt)) => {
                        this.presentation = receipt.presentation;
                        this.owner.pending.set(false);
                    }
                }
                this.frame.take();
            }
            this.release_busy();
            if this.request.callbacks == GraphicsCallbackPolicy::Process {
                let Some(queue) = this.owner.callbacks.upgrade() else {
                    return this.fail(error("web callback queue retired"));
                };
                this.callbacks = Some(Box::pin(async move { queue.process().await }));
            }
            this.phase = 2;
        }
        if this.phase == 2 {
            if let Some(callbacks) = &mut this.callbacks {
                this.disposition = match this.disposition {
                    GraphicsFlushDisposition::Published => GraphicsFlushDisposition::Published,
                    _ => GraphicsFlushDisposition::Indeterminate,
                };
                match callbacks.as_mut().poll(context) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(Err(error)) => return this.fail(error),
                    Poll::Ready(Ok(())) => this.disposition = GraphicsFlushDisposition::Published,
                }
                this.callbacks.take();
            }
            this.phase = 3;
            return Poll::Ready(Ok(GraphicsFlushReceipt {
                presentation: this.presentation,
                callbacks: if this.request.callbacks == GraphicsCallbackPolicy::Process {
                    GraphicsCallbackReceipt::Processed
                } else {
                    GraphicsCallbackReceipt::Deferred
                },
            }));
        }
        Poll::Ready(Err(error("web flush has already completed")))
    }
}
impl RuntimeGraphicsFlushOperation for Flush {
    fn disposition(&self) -> GraphicsFlushDisposition {
        self.disposition
    }
    fn abandon(self: Pin<&mut Self>) -> GraphicsFlushDisposition {
        let this = self.get_mut();
        if let Some(frame) = &mut this.frame {
            let disposition = frame.as_mut().abandon();
            this.observe(disposition);
        }
        this.scene.take();
        this.frame.take();
        this.callbacks.take();
        this.phase = 3;
        this.release_busy();
        this.disposition
    }
}
impl Drop for Flush {
    fn drop(&mut self) {
        self.release_busy();
    }
}
