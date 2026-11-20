//! Host-owned graphics presentation and callback-pump authority.
//!
//! A runtime context selects the service, not a figure registry. The service
//! owns the plot domain and decides which pending scene updates and callbacks
//! belong to a flush. Numeric figure handles are not session credentials.

use crate::RuntimeError;
use std::future::Future;
use std::pin::Pin;
#[cfg(feature = "plot-core")]
#[path = "graphics_presentation/completion.rs"]
mod completion;
#[cfg(all(test, feature = "plot-core"))]
pub(crate) use completion::GraphicsFlushEffectSource;
#[cfg(feature = "plot-core")]
pub(crate) use completion::{attach_disposition, await_completion};
#[cfg(feature = "plot-core")]
#[path = "graphics_presentation/selected.rs"]
mod selected;
#[cfg(feature = "plot-core")]
pub(crate) use selected::complete_fresh_selected;
#[cfg(feature = "plot-core")]
pub(crate) use selected::complete_selected;
#[cfg(feature = "plot-core")]
pub use selected::{RuntimeGraphicsScene, RuntimeGraphicsSceneProposal};

/// Borrow the original invocation and the exact host selected for the wait.
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub type NativeFigureWaitCompletion<'a> =
    Pin<Box<dyn Future<Output = Result<super::FigureWaitOutcome, RuntimeError>> + 'a>>;

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub type NativeOrdinaryHandleWaitCompletion<'a> =
    Pin<Box<dyn Future<Output = Result<(), RuntimeError>> + 'a>>;

/// A host-owned reservation for the first frame of one fresh app Figure.
/// Dropping it before commit must retire only the reserved presentation.
#[cfg(feature = "plot-core")]
pub trait RuntimeFreshAppFigureReservation {
    /// Verify that the first frame belongs to this same reservation and receiver.
    fn check_presented(
        &self,
        runtime: &super::RuntimeContext,
        receiver: &runmat_value::GraphicsReceiverRef,
    ) -> Result<(), RuntimeError>;

    /// Retain the already presented surface after the Figure is committed.
    fn commit(self: Box<Self>);
}

#[cfg(feature = "plot-core")]
pub type RuntimeFreshAppFigurePreparation =
    super::RuntimeServiceFuture<Result<Box<dyn RuntimeFreshAppFigureReservation>, RuntimeError>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphicsFlushRate {
    Immediate,
    LimitRate,
    /// Legacy `drawnow update`: skip while a renderer is busy, without the
    /// 50 ms limit-rate clock.
    WhenIdle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphicsCallbackPolicy {
    Process,
    Defer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphicsFlushRequest {
    pub rate: GraphicsFlushRate,
    pub callbacks: GraphicsCallbackPolicy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphicsPresentation {
    Presented,
    DeferredByRate,
    DeferredByBusy,
    NoFigure,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphicsCallbackReceipt {
    Processed,
    Deferred,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphicsFlushReceipt {
    pub presentation: GraphicsPresentation,
    pub callbacks: GraphicsCallbackReceipt,
}

/// Observable effect state of one presentation request. A host must switch
/// from `NotPublished` before it submits work that can reach a window or
/// canvas. It may report `Published` only after presentation commits. A lost
/// acknowledgement remains `Indeterminate`, never an invented no-effect. State
/// is monotonic: `NotPublished` → `Indeterminate` → `Published`, with no
/// regression after a host effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphicsFlushDisposition {
    NotPublished,
    Indeterminate,
    Published,
}

/// The invocation owner can inspect this disposition while a completion is
/// pending, including when cancellation or revocation drops the operation.
/// `abandon` atomically retires queued, unpublished work or reports that a
/// host dispatch already won the race. Returning `NotPublished` guarantees
/// the host cannot subsequently start the effect. This distinction cannot be
/// obtained by a separate disposition read followed by Drop.
pub trait RuntimeGraphicsFlushOperation:
    Future<Output = Result<GraphicsFlushReceipt, RuntimeError>>
{
    fn disposition(&self) -> GraphicsFlushDisposition;

    fn abandon(self: Pin<&mut Self>) -> GraphicsFlushDisposition;
}

/// Completes after the requested presentation and callback policy reaches a
/// terminal host disposition. A `NoFigure` presentation does not imply that
/// callbacks were processed. The service owns rate limiting, busy state, and
/// the callback queue; callers do not synthesize successful receipts.
///
/// The returned operation must begin no host effect before its first poll.
/// Drop retires pending work where possible; callers first use `abandon` to
/// atomically determine whether cancellation or host dispatch won.
pub trait RuntimeGraphicsPresentationService {
    /// A lazy host can be installed without claiming the ordinary graphics
    /// capability until it owns a selected surface.
    fn is_selected_for_presentation(&self) -> bool {
        true
    }

    fn flush(&self, request: GraphicsFlushRequest) -> Pin<Box<dyn RuntimeGraphicsFlushOperation>>;

    /// Admit invocation-local control storage before constructing a lazy host
    /// operation. Existing providers retain their original flush behavior.
    fn prepare_flush_in_context(
        &self,
        _runtime: &super::RuntimeContext,
        request: GraphicsFlushRequest,
    ) -> Result<Pin<Box<dyn RuntimeGraphicsFlushOperation>>, RuntimeError> {
        Ok(self.flush(request))
    }

    /// Same-host liveness/capability admission before property mutation. This
    /// is not a pixel receipt or a price for a not-yet-produced scene.
    #[cfg(feature = "plot-core")]
    fn admit_scene_update(
        &self,
        _proposal: &RuntimeGraphicsSceneProposal,
    ) -> Result<(), RuntimeError> {
        Err(selected::unavailable())
    }

    /// Admit a fresh app Figure before it enters the registry. A host selected
    /// for one existing surface must not grant a new Figure implicitly.
    #[cfg(feature = "plot-core")]
    fn admit_fresh_app_figure(
        &self,
        _runtime: &super::RuntimeContext,
        _retained_bytes: usize,
    ) -> Result<(), RuntimeError> {
        Err(selected::unavailable())
    }

    /// Admit a first surface without publishing a Figure. A host that needs
    /// an asynchronously mounted surface can return a lazy reservation. It
    /// must not request any host effect until polled and must revoke an
    /// outstanding request when dropped. Already selected hosts keep the
    /// synchronous admission path without allocating a future.
    #[cfg(feature = "plot-core")]
    fn prepare_fresh_app_figure(
        &self,
        runtime: &super::RuntimeContext,
        retained_bytes: usize,
    ) -> Result<Option<RuntimeFreshAppFigurePreparation>, RuntimeError> {
        self.admit_fresh_app_figure(runtime, retained_bytes)?;
        Ok(None)
    }

    /// A dormant browser attachment may request its first selected surface
    /// for an explicitly created, visible app Figure.
    #[cfg(feature = "plot-core")]
    fn mounts_first_explicit_app_figure(&self) -> bool {
        false
    }

    /// Validate the actual retained output/resource bound before host effects;
    /// the returned lazy operation owns real publication and cancellation.
    #[cfg(feature = "plot-core")]
    fn present_scene_update(
        &self,
        _scene: RuntimeGraphicsScene,
    ) -> Result<Pin<Box<dyn RuntimeGraphicsFlushOperation>>, RuntimeError> {
        Err(selected::unavailable())
    }

    /// Present the first scene of a provisional Figure admitted by
    /// admit_fresh_app_figure. Existing native hosts use the usual exact
    /// scene operation; a web host may consume one explicitly reserved canvas.
    #[cfg(feature = "plot-core")]
    fn present_fresh_app_figure(
        &self,
        scene: RuntimeGraphicsScene,
    ) -> Result<Pin<Box<dyn RuntimeGraphicsFlushOperation>>, RuntimeError> {
        self.present_scene_update(scene)
    }

    /// Read a completed layout from the current selected viewport. Providers
    /// without a presentation receipt do not infer geometry from a scene.
    #[cfg(feature = "plot-core")]
    fn presented_app_geometry(
        &self,
        _runtime: &super::RuntimeContext,
        _figure: &runmat_value::GraphicsReceiverRef,
        _scene: &runmat_value::GraphicsSceneLease,
        _slot: u32,
    ) -> Result<Option<runmat_plot::plots::app_geometry::AppControlGeometry>, RuntimeError> {
        Ok(None)
    }

    /// Admit placement of one already-owned native Figure. Providers without
    /// a desktop window with acknowledged placement refuse before effects.
    /// Check the request's original authority before each effect poll and
    /// before returning an observed result. Preparing or dropping an
    /// unpolled operation must never move a window.
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    fn prepare_native_figure_placement<'a>(
        &'a self,
        _runtime: &'a super::RuntimeContext,
        _request: super::NativeFigurePlacementRequest,
    ) -> Result<super::NativeFigurePlacementCompletion<'a>, RuntimeError> {
        Err(native_placement_unavailable())
    }

    /// Admit the first native window of an implicit placement before Runtime
    /// inserts or presents a candidate Figure.
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    fn admit_fresh_native_figure_placement(
        &self,
        _runtime: &super::RuntimeContext,
        _retained_bytes: usize,
    ) -> Result<(), RuntimeError> {
        Err(native_placement_unavailable())
    }

    /// Select an existing native Figure without opening a window or using a
    /// registry identity as presentation authority.
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    #[doc(hidden)]
    fn prepare_native_figure_wait<'a>(
        &'a self,
        _runtime: &'a super::RuntimeContext,
        _receiver: runmat_value::GraphicsReceiverRef,
        _scene: runmat_value::GraphicsSceneLease,
        _condition: super::FigureWaitCondition,
    ) -> Result<NativeFigureWaitCompletion<'a>, RuntimeError> {
        Err(
            crate::build_runtime_error("the selected graphics host cannot wait on a native Figure")
                .with_builtin("waitfor")
                .with_identifier("RunMat:waitfor:NativeFigureWaitUnavailable")
                .build(),
        )
    }

    /// Select this control's existing parent window and the owning callback
    /// lane before observing a committed control update.
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    #[doc(hidden)]
    fn prepare_native_app_control_wait<'a>(
        &'a self,
        _runtime: &'a super::RuntimeContext,
        _request: super::NativeAppControlWaitRequest,
    ) -> Result<NativeFigureWaitCompletion<'a>, RuntimeError> {
        Err(crate::build_runtime_error(
            "the selected graphics host cannot wait on a native app control",
        )
        .with_builtin("waitfor")
        .with_identifier("RunMat:waitfor:NativeAppControlWaitUnavailable")
        .build())
    }

    /// Observe an ordinary object only through the current physical callback
    /// owner. The opaque request does not choose a Figure or callback.
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    #[doc(hidden)]
    fn prepare_native_nested_handle_wait<'a>(
        &'a self,
        _runtime: &'a super::RuntimeContext,
        _request: super::OrdinaryHandleWaitRequest,
    ) -> Result<NativeOrdinaryHandleWaitCompletion<'a>, RuntimeError> {
        Err(crate::build_runtime_error(
            "the selected host cannot drive this nested ordinary handle wait",
        )
        .with_builtin("waitfor")
        .with_identifier("RunMat:waitfor:NativeNestedHandleWaitUnavailable")
        .build())
    }

    /// Shared browser SDK call routes a pointer event through the installed
    /// selected surface. A replay-only or external host exports no callback.
    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    fn web_app_input_epoch(
        &self,
        _runtime: &super::RuntimeContext,
        _surface: u32,
    ) -> Result<u32, RuntimeError> {
        Err(selected::unavailable())
    }

    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    fn request_web_app_input(
        &self,
        _runtime: &super::RuntimeContext,
        _surface: u32,
        _epoch: u32,
        _event: super::WebGraphicsPointerEvent,
    ) -> Result<Option<super::GraphicsCallbackHostTicket>, RuntimeError> {
        Err(selected::unavailable())
    }

    /// Transfer a selected scene's presentation to this host without presenting
    /// pixels. The exact receiver is runtime-only authority, not a handle grant.
    fn stage_scene(
        &self,
        _receiver: runmat_value::GraphicsReceiverRef,
    ) -> Result<GraphicsSceneStaging, RuntimeError> {
        Ok(GraphicsSceneStaging::Unowned)
    }

    /// Retire only this attachment's windows and callback authority.
    fn retire(&self) {}

    fn retire_scene(&self, _receiver: &runmat_value::GraphicsReceiverRef) {}
}

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(super) fn native_placement_unavailable() -> RuntimeError {
    crate::build_runtime_error(
        "the selected graphics host does not support native Figure placement",
    )
    .with_builtin("movegui")
    .with_identifier("RunMat:graphics:NativeWindowPlacementUnavailable")
    .build()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphicsSceneStaging {
    Unowned,
    DeferredToFlush,
}

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(crate) fn stage_selected_scene(
    receiver: runmat_value::GraphicsReceiverRef,
) -> Result<GraphicsSceneStaging, RuntimeError> {
    match super::scope::active_runtime_context()
        .and_then(|runtime| runtime.service_ports().graphics_presentation().cloned())
    {
        Some(service) => service.stage_scene(receiver),
        None => Ok(GraphicsSceneStaging::Unowned),
    }
}

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(crate) fn retire_selected_scene(receiver: &runmat_value::GraphicsReceiverRef) {
    if let Some(service) = super::scope::active_runtime_context()
        .and_then(|runtime| runtime.service_ports().graphics_presentation().cloned())
    {
        service.retire_scene(receiver);
    }
}
