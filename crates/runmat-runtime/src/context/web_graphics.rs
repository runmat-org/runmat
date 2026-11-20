//! Explicit same-worker service for one already bound Figure/surface issuance.
use super::*;
use crate::builtins::plotting::{state, web::WebSurfacePresentationPort};
use crate::{build_runtime_error, RuntimeError};
use std::{
    cell::Cell,
    future::Future,
    num::NonZeroUsize,
    pin::Pin,
    rc::Rc,
    sync::atomic::{AtomicU32, Ordering},
    task::{Context, Poll},
};

fn error(message: &'static str) -> RuntimeError {
    build_runtime_error(message)
        .with_identifier("RunMat:graphics:WebPresentation")
        .build()
}
struct Inner {
    port: Rc<WebSurfacePresentationPort>,
    callbacks: WeakRuntimeGraphicsCallbackQueue,
    maximum_snapshot_bytes: NonZeroUsize,
    pending: Cell<bool>,
    busy: Cell<bool>,
    retired: Cell<bool>,
    input_epoch: u32,
}
impl Inner {
    fn check(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        if self.retired.get() {
            return Err(error("web graphics attachment has retired"));
        }
        self.port.check_context(runtime)
    }
    fn scoped_runtime(&self) -> Result<RuntimeContext, RuntimeError> {
        let runtime = self.origin_runtime()?;
        self.port.check_live(&runtime)?;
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
        if !callbacks
            .upgrade()
            .is_some_and(|queue| queue.belongs_to(runtime.local_identity()))
        {
            return Err(error(
                "web graphics requires its original live callback queue",
            ));
        }
        // An event closure captured before a reattach cannot address the
        // successor, even when the surface ID and Figure remain unchanged.
        static NEXT_EPOCH: AtomicU32 = AtomicU32::new(1);
        let input_epoch = NEXT_EPOCH
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                next.checked_add(1)
            })
            .map_err(|_| error("web graphics attachment generations exhausted"))?;
        Ok(Self(Rc::new(Inner {
            port: Rc::new(port),
            callbacks,
            maximum_snapshot_bytes,
            pending: Cell::new(bound),
            busy: Cell::new(false),
            retired: Cell::new(false),
            input_epoch,
        })))
    }
}
impl RuntimeGraphicsPresentationService for WebGraphicsAttachment {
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
        let receiver = self.0.port.receiver();
        if receiver
            .as_ref()
            .is_none_or(|receiver| !state::graphics_receiver_valid(receiver))
        {
            self.0.pending.set(false);
        }
        let scene = if self.0.pending.get() {
            self.0.port.check_live(runtime)?;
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
        self.0.port.admit_scene_update(&runtime, proposal)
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
        self.0.port.check_fresh(runtime)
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
        self.0.port.clone().present_first_scene(&runtime, scene)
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
        self.0.port.clone().present_scene_update(&runtime, scene)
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
            .port
            .presented_app_geometry(runtime, figure, scene, slot)
    }
    fn web_app_input_epoch(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
    ) -> Result<u32, RuntimeError> {
        self.0.check(runtime)?;
        self.0.port.check_input_surface(runtime, surface)?;
        Ok(self.0.input_epoch)
    }

    fn request_web_app_input(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        epoch: u32,
        event: WebGraphicsPointerEvent,
    ) -> Result<Option<GraphicsCallbackHostTicket>, RuntimeError> {
        self.0.check(runtime)?;
        if epoch != self.0.input_epoch {
            return Err(error("pointer input belongs to a retired web attachment"));
        }
        let queue = self
            .0
            .callbacks
            .upgrade()
            .filter(|queue| queue.belongs_to(runtime.local_identity()))
            .ok_or_else(|| error("selected app input callback queue retired"))?;
        let Some(gesture) = self.0.port.render_app_input(runtime, surface, event)? else {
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
        self.0.port.retire();
    }
    fn retire_scene(&self, receiver: &runmat_value::GraphicsReceiverRef) {
        if self
            .0
            .port
            .receiver()
            .is_some_and(|current| receiver.shares_lease(&current))
        {
            self.0.retired.set(true);
            self.0.pending.set(false);
            self.0.port.retire_selected_figure(receiver);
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
        if this.phase == 0 {
            if this.owner.busy.replace(true) {
                return this.fail(error("web graphics renderer is busy"));
            }
            this.owns_busy = true;
            if let Some(scene) = this.scene.take() {
                match this
                    .owner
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
