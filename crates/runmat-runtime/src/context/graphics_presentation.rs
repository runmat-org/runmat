//! Host-owned graphics presentation and callback-pump authority.
//!
//! A runtime context selects the service, not a figure registry. The service
//! owns the plot domain and decides which pending scene updates and callbacks
//! belong to a flush. Numeric figure handles are not session credentials.

use crate::RuntimeError;
use std::future::Future;
use std::pin::Pin;
#[path = "graphics_presentation/headless.rs"]
mod headless;
pub(crate) use headless::headless_graphics_presentation;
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

#[cfg(feature = "plot-core")]
#[doc(hidden)]
pub type RuntimeContextPopupCompletion<'a> = Pin<
    Box<
        dyn Future<
                Output = Result<
                    runmat_plot::plots::app_geometry::ProgrammaticPopupReceipt,
                    RuntimeError,
                >,
            > + 'a,
    >,
>;

#[cfg(all(
    feature = "app-ui",
    any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    )
))]
#[doc(hidden)]
pub type RuntimeGridScrollCompletion<'a> =
    Pin<Box<dyn Future<Output = Result<bool, RuntimeError>> + 'a>>;

/// Work admitted by one exact browser input. A deferred popup remains owned
/// by the selected renderer while the session drains its existing queue.
#[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
pub enum WebGraphicsInputRequest {
    NoCallback,
    ContextPresented(WebContextPopupPresentation),
    Callback(super::GraphicsCallbackHostTicket),
    ContextOpening(runmat_plot::plots::app_geometry::ContextPopupOpeningHandle),
    ContextPicking(runmat_plot::plots::app_geometry::ContextLinePickingHandle),
}

#[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
pub use runmat_plot::plots::app_geometry::{
    ContextLinePickingResult as WebContextLinePickingResult,
    ContextPopupPresentation as WebContextPopupPresentation,
};

/// Borrow the original invocation and the exact host selected for the wait.
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub type NativeFigureWaitCompletion<'a> =
    Pin<Box<dyn Future<Output = Result<super::FigureWaitOutcome, RuntimeError>> + 'a>>;

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub type NativeOrdinaryHandleWaitCompletion<'a> =
    Pin<Box<dyn Future<Output = Result<(), RuntimeError>> + 'a>>;

#[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
#[doc(hidden)]
pub type WebGraphicsWait<'a> =
    Pin<Box<dyn Future<Output = Result<super::FigureWaitOutcome, RuntimeError>> + 'a>>;

/// A host-owned reservation for the first frame of one fresh app Figure.
/// Dropping it before commit must retire only the reserved presentation.
#[cfg(feature = "plot-core")]
pub trait RuntimeFreshAppFigureReservation {
    /// Bind the owning pending reservation to the exact first scene before
    /// the provisional Figure enters the registry. Hosts with synchronous
    /// admission have no retained reservation to bind.
    fn select_first_scene(
        &self,
        _runtime: &super::RuntimeContext,
        _scene: &RuntimeGraphicsScene,
    ) -> Result<(), RuntimeError> {
        Ok(())
    }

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

#[cfg(feature = "plot-core")]
#[doc(hidden)]
pub type AppControlFocusCompletion<'a> =
    Pin<Box<dyn Future<Output = Result<super::AppControlFocusReceipt, RuntimeError>> + 'a>>;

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
    #[cfg(feature = "app-ui")]
    fn admits_app_controls(&self, _runtime: &super::RuntimeContext) -> bool {
        false
    }

    /// The host has selected the staged edit-field constructor for this session.
    /// Unqualified presenters do not add a language entry.
    fn admits_staged_edit_fields(&self) -> bool {
        false
    }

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

    /// Inspect a Figure already attached to the selected presenter.
    #[cfg(feature = "plot-core")]
    fn admit_property_inspection(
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

    /// A selected host owns presentation for an explicitly created,
    /// visible app Figure. Surface admission may still refuse it.
    #[cfg(feature = "plot-core")]
    fn mounts_explicit_app_figures(&self) -> bool {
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

    /// Preserve the exact still-open editor into one callback-owned scene
    /// only if the same view can present and acknowledge it in place.
    #[cfg(feature = "plot-core")]
    fn prepare_app_editor_successor(
        &self,
        _runtime: &super::RuntimeContext,
        _original: &runmat_plot::plots::app_geometry::AppEditorReceipt,
        _successor: &runmat_value::GraphicsSceneLease,
    ) -> Option<runmat_plot::plots::app_geometry::AppEditorSceneContinuation> {
        None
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

    /// Prepare one explicit popup on the original selected Figure. A
    /// provider may refuse without polling or creating a window or canvas.
    #[cfg(feature = "plot-core")]
    #[doc(hidden)]
    fn prepare_explicit_context_popup<'a>(
        &'a self,
        _runtime: &'a super::RuntimeContext,
        _request: runmat_plot::plots::app_geometry::ProgrammaticContextPopup,
    ) -> Result<RuntimeContextPopupCompletion<'a>, RuntimeError> {
        Err(selected::unavailable())
    }

    /// Read the published pixels of an exact ContextMenu on this viewport.
    /// `None` means there is no acknowledged frame, not that the menu is off.
    #[cfg(all(feature = "plot-core", any(test, feature = "app-ui")))]
    fn context_popup_readback(
        &self,
        _runtime: &super::RuntimeContext,
        _figure: &runmat_value::GraphicsReceiverRef,
        _scene: &runmat_value::GraphicsSceneLease,
        _menu: &runmat_value::GraphicsReceiverRef,
    ) -> Result<Option<runmat_plot::plots::app_geometry::ContextPopupReadback>, RuntimeError> {
        Ok(None)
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

    /// The presented Figure viewport size after the host's window resizes.
    /// Providers without a completed frame or window return none.
    #[cfg(feature = "plot-core")]
    fn presented_figure_size(
        &self,
        _runtime: &super::RuntimeContext,
        _figure: &runmat_value::GraphicsReceiverRef,
        _scene: &runmat_value::GraphicsSceneLease,
    ) -> Result<Option<[f64; 2]>, RuntimeError> {
        Ok(None)
    }

    /// A grid table has its own presentation identity, distinct from an
    /// app-control slot. Providers without a completed frame return none.
    #[cfg(feature = "plot-core")]
    fn presented_table_position(
        &self,
        _runtime: &super::RuntimeContext,
        _figure: &runmat_value::GraphicsReceiverRef,
        _scene: &runmat_value::GraphicsSceneLease,
        _id: u32,
    ) -> Result<Option<[f64; 4]>, RuntimeError> {
        Ok(None)
    }

    #[cfg(feature = "plot-core")]
    fn presented_grid_axes_geometry(
        &self,
        _runtime: &super::RuntimeContext,
        _figure: &runmat_value::GraphicsReceiverRef,
        _scene: &runmat_value::GraphicsSceneLease,
        _index: usize,
    ) -> Result<Option<runmat_plot::plots::app_geometry::GridAxesGeometry>, RuntimeError> {
        Ok(None)
    }

    #[cfg(all(
        feature = "app-ui",
        any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        )
    ))]
    #[doc(hidden)]
    fn presented_grid_components_in_view(
        &self,
        _runtime: &super::RuntimeContext,
        _request: runmat_plot::plots::app_geometry::GridViewportRead<'_>,
    ) -> Result<Option<Vec<u8>>, RuntimeError> {
        Ok(None)
    }

    /// Multiline input needs a real selected widget. A single-line DOM
    /// bridge must not advertise it merely because Runtime can store it.
    #[cfg(feature = "plot-core")]
    #[doc(hidden)]
    fn supports_app_editor_input(
        &self,
        mode: runmat_plot::plots::app_control::AppEditorInputMode,
    ) -> bool {
        mode == runmat_plot::plots::app_control::AppEditorInputMode::SingleLine
    }

    /// Whether the selected host can give a painted Grid first refusal
    /// of actual wheel input before it reaches chart navigation.
    #[cfg(feature = "app-ui")]
    #[doc(hidden)]
    fn supports_app_grid_scroll(&self, _runtime: &super::RuntimeContext) -> bool {
        false
    }

    #[cfg(all(
        feature = "app-ui",
        any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        )
    ))]
    #[doc(hidden)]
    fn prepare_grid_scroll<'a>(
        &'a self,
        _runtime: &'a super::RuntimeContext,
        _request: runmat_plot::plots::app_geometry::GridScrollRequest,
    ) -> Result<RuntimeGridScrollCompletion<'a>, RuntimeError> {
        Err(selected::unavailable())
    }

    /// Prepare keyboard focus on the exact already presented control. A
    /// host must use its selected input owner, and may acknowledge only
    /// after that owner observes focus on the original widget. A draw,
    /// pointer click or Figure-window activation is not a focus receipt.
    /// Without polling, no host work may start. Dropping pending work must
    /// retire the request so a later frame cannot grant focus.
    #[cfg(feature = "plot-core")]
    #[doc(hidden)]
    fn prepare_app_control_focus<'a>(
        &'a self,
        _runtime: &'a super::RuntimeContext,
        _request: &'a super::AppControlFocusRequest,
    ) -> Result<AppControlFocusCompletion<'a>, RuntimeError> {
        Err(crate::build_runtime_error(
            "the selected graphics host cannot acknowledge control keyboard focus",
        )
        .with_builtin("uicontrol")
        .with_identifier("RunMat:uicontrol:SelectedFocusUnavailable")
        .build())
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

    /// Observe an exact Axes through its already-owned native parent window.
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    #[doc(hidden)]
    fn prepare_native_axes_wait<'a>(
        &'a self,
        _runtime: &'a super::RuntimeContext,
        _request: super::NativeAxesWaitRequest,
    ) -> Result<NativeFigureWaitCompletion<'a>, RuntimeError> {
        Err(
            crate::build_runtime_error("the selected graphics host cannot wait on a native Axes")
                .with_builtin("waitfor")
                .with_identifier("RunMat:waitfor:NativeAxesWaitUnavailable")
                .build(),
        )
    }

    /// Observe a plot child or uitable through its already-owned native
    /// parent window, like `prepare_native_axes_wait`.
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    #[doc(hidden)]
    fn prepare_native_child_wait<'a>(
        &'a self,
        _runtime: &'a super::RuntimeContext,
        _request: super::ChildWaitRequest,
    ) -> Result<NativeFigureWaitCompletion<'a>, RuntimeError> {
        Err(crate::build_runtime_error(
            "the selected graphics host cannot wait on a native graphics object",
        )
        .with_builtin("waitfor")
        .with_identifier("RunMat:waitfor:NativeObjectWaitUnavailable")
        .build())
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

    /// The browser SDK routes input through the installed
    /// selected surface. A replay-only or external host exports no callback.
    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    fn web_app_input_epoch(
        &self,
        _runtime: &super::RuntimeContext,
        _surface: u32,
    ) -> Result<u32, RuntimeError> {
        Err(selected::unavailable())
    }

    /// Retire one attachment by its original ID and epoch, without closing
    /// the Runtime Figure or any sibling surface.
    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    fn retire_web_app_surface(
        &self,
        _runtime: &super::RuntimeContext,
        _surface: u32,
        _attachment_epoch: u32,
    ) -> Result<(), RuntimeError> {
        Err(selected::unavailable())
    }

    /// Read inspector fields using the existing Web attachment; no edit grant.
    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    fn read_web_figure_inspector(
        &self,
        _runtime: &super::RuntimeContext,
        _surface: u32,
        _attachment_epoch: u32,
    ) -> Result<super::FigureInspectorSnapshot, RuntimeError> {
        Err(selected::unavailable())
    }

    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    fn request_web_app_input(
        &self,
        _runtime: &super::RuntimeContext,
        _surface: u32,
        _epoch: u32,
        _event: super::WebGraphicsInputEvent,
    ) -> Result<WebGraphicsInputRequest, RuntimeError> {
        Err(selected::unavailable())
    }

    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    fn poll_web_context_opening(
        &self,
        _runtime: &super::RuntimeContext,
        _surface: u32,
        _epoch: u32,
        _handle: &runmat_plot::plots::app_geometry::ContextPopupOpeningHandle,
        _execution: Option<&super::GraphicsCallbackExecutionIngress>,
        _accepted: bool,
        _cx: &mut std::task::Context<'_>,
    ) -> Result<std::task::Poll<Option<WebContextPopupPresentation>>, RuntimeError> {
        Err(selected::unavailable())
    }

    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    fn poll_web_context_line(
        &self,
        _runtime: &super::RuntimeContext,
        _surface: u32,
        _epoch: u32,
        _handle: &runmat_plot::plots::app_geometry::ContextLinePickingHandle,
        _execution: Option<&super::GraphicsCallbackExecutionIngress>,
        _cx: &mut std::task::Context<'_>,
    ) -> Result<std::task::Poll<WebContextLinePickingResult>, RuntimeError> {
        Err(selected::unavailable())
    }

    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    fn supports_web_app_execution_input(&self) -> bool {
        false
    }

    /// Capture the already-selected surface routes for this admitted flight.
    /// A renderer bound to a different session grants no foreground access.
    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    fn select_web_app_execution_input(
        &self,
        _runtime: &super::RuntimeContext,
        _execution: &super::GraphicsCallbackExecutionIngress,
    ) -> Result<(), RuntimeError> {
        Err(selected::unavailable())
    }

    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    fn web_app_execution_input_epoch(
        &self,
        _runtime: &super::RuntimeContext,
        _surface: u32,
        _execution: &super::GraphicsCallbackExecutionIngress,
    ) -> Result<u32, RuntimeError> {
        Err(selected::unavailable())
    }

    /// Admit the exact selected Browser Figure in the opted-in foreground run.
    /// A live Figure supports its observed properties. Canvas loss before a
    /// result is an error and cannot be mistaken for Figure retirement.
    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    #[doc(hidden)]
    fn prepare_web_figure_wait<'a>(
        &'a self,
        _runtime: &'a super::RuntimeContext,
        _receiver: runmat_value::GraphicsReceiverRef,
        _scene: &runmat_value::GraphicsSceneLease,
        _condition: super::FigureWaitCondition,
    ) -> Result<WebGraphicsWait<'a>, RuntimeError> {
        Err(crate::build_runtime_error(
            "waitfor: the selected Browser host cannot observe Figure retirement",
        )
        .with_builtin("waitfor")
        .with_identifier("RunMat:waitfor:BrowserFigureWaitUnavailable")
        .build())
    }

    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    #[doc(hidden)]
    fn prepare_web_child_wait<'a>(
        &'a self,
        _runtime: &'a super::RuntimeContext,
        _request: super::ChildWaitRequest,
    ) -> Result<WebGraphicsWait<'a>, RuntimeError> {
        Err(crate::build_runtime_error(
            "waitfor: the selected Browser host cannot observe this graphics object",
        )
        .with_builtin("waitfor")
        .with_identifier("RunMat:waitfor:BrowserObjectWaitUnavailable")
        .build())
    }

    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    #[doc(hidden)]
    fn prepare_web_axes_wait<'a>(
        &'a self,
        _runtime: &'a super::RuntimeContext,
        _request: super::AxesWaitRequest,
    ) -> Result<WebGraphicsWait<'a>, RuntimeError> {
        Err(crate::build_runtime_error(
            "waitfor: the selected Browser host cannot observe Axes retirement",
        )
        .with_builtin("waitfor")
        .with_identifier("RunMat:waitfor:BrowserAxesWaitUnavailable")
        .build())
    }

    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    #[doc(hidden)]
    fn prepare_web_app_control_wait<'a>(
        &'a self,
        _runtime: &'a super::RuntimeContext,
        _request: super::AppControlWaitRequest,
    ) -> Result<WebGraphicsWait<'a>, RuntimeError> {
        Err(crate::build_runtime_error(
            "waitfor: the selected Browser host cannot observe this app control",
        )
        .with_builtin("waitfor")
        .with_identifier("RunMat:waitfor:BrowserControlWaitUnavailable")
        .build())
    }

    /// Admit input without starting a second drain. The existing foreground
    /// driver owns the execution lease and the eventual callback receipt.
    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    fn request_web_app_execution_input(
        &self,
        _runtime: &super::RuntimeContext,
        _surface: u32,
        _epoch: u32,
        _event: super::WebGraphicsInputEvent,
        _execution: &super::GraphicsCallbackExecutionIngress,
    ) -> Result<WebGraphicsInputRequest, RuntimeError> {
        Err(selected::unavailable())
    }

    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    fn begin_web_app_editor(
        &self,
        _runtime: &super::RuntimeContext,
        _surface: u32,
        _epoch: u32,
        _point: [f32; 2],
    ) -> Result<Option<super::WebAppEditorFocus>, RuntimeError> {
        Err(selected::unavailable())
    }

    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    fn request_web_app_editor(
        &self,
        _runtime: &super::RuntimeContext,
        _surface: u32,
        _epoch: u32,
        _generation: u32,
        _event: super::WebAppEditorInput,
    ) -> Result<Option<super::GraphicsCallbackHostTicket>, RuntimeError> {
        Err(selected::unavailable())
    }

    /// Focus and subsequent DOM events are owned by one exact running
    /// Browser invocation. These routes must never start an idle drain.
    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    fn begin_web_app_execution_editor(
        &self,
        _runtime: &super::RuntimeContext,
        _surface: u32,
        _epoch: u32,
        _point: [f32; 2],
        _execution: &super::GraphicsCallbackExecutionIngress,
    ) -> Result<Option<super::WebAppEditorFocus>, RuntimeError> {
        Err(selected::unavailable())
    }

    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    fn request_web_app_execution_editor(
        &self,
        _runtime: &super::RuntimeContext,
        _surface: u32,
        _epoch: u32,
        _generation: u32,
        _event: super::WebAppEditorInput,
        _execution: &super::GraphicsCallbackExecutionIngress,
    ) -> Result<Option<super::GraphicsCallbackHostTicket>, RuntimeError> {
        Err(selected::unavailable())
    }

    /// Release this invocation’s route grants and focus; leave surfaces attached.
    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    fn retire_web_app_execution_input(&self, _execution: &super::GraphicsCallbackExecutionIngress) {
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

#[cfg(feature = "plot-core")]
impl super::RuntimeContext {
    /// Supply a zero-argument syntax hint only when this host admits GridLayout.
    /// Execution still resolves the ordinary selected binding.
    #[doc(hidden)]
    pub fn selected_grid_layout_bare_call(
        &self,
    ) -> Option<runmat_builtins::BuiltinCatalogIdentity> {
        self.selected_graphics_language_binding("uigridlayout")
            .map(|binding| binding.identity.builtin)
    }

    pub(crate) fn selected_graphics_language_binding(
        &self,
        name: &str,
    ) -> Option<crate::builtin::RuntimeBuiltinBinding> {
        #[cfg(feature = "menu-qualification")]
        {
            crate::builtins::plotting::state::app_menu::selected_qualification_binding(self, name)
        }
        #[cfg(not(feature = "menu-qualification"))]
        {
            let _ = name;
            None
        }
    }

    /// Whether this session's selected presenter hosts app controls: the
    /// presenter belongs to this runtime, owns its callback queue, and the
    /// invocation is neither cancelled nor running on an assigned worker.
    #[cfg(feature = "app-ui")]
    pub(crate) fn admits_app_controls(&self, name: &'static str) -> bool {
        self.execution_assignment().is_none()
            && !self.is_cancelled()
            && self
                .service_ports()
                .require_fresh_app_figure_presentation(name)
                .is_ok_and(|presenter| presenter.admits_app_controls(self))
    }
}

#[cfg(feature = "plot-core")]
pub(crate) fn native_placement_unavailable() -> RuntimeError {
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

#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
pub(crate) fn retire_selected_scene(receiver: &runmat_value::GraphicsReceiverRef) {
    if let Some(service) = super::scope::active_runtime_context()
        .and_then(|runtime| runtime.service_ports().graphics_presentation().cloned())
    {
        service.retire_scene(receiver);
    }
}
