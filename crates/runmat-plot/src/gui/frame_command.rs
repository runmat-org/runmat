//! One native window's cancellable frame command and post-present receipt.
//!
//! The window event loop owns the actual renderer. This ticket never runs a
//! blocking window loop or treats command delivery as a presented frame.

use crate::plots::{
    app_geometry::{AppControlGeometry, AppEditorEvent, AppGeometrySurface, AppSurfaceGesture},
    Figure,
};
use futures::channel::oneshot;
use runmat_value::{
    GraphicsAppEditorOutcome, GraphicsCallbackHostFailure, GraphicsCallbackIngressFailure,
    GraphicsReceiverRef, GraphicsSceneLease,
};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use winit::event_loop::EventLoopProxy;
use winit::window::WindowId;

#[path = "frame_command/geometry.rs"]
mod geometry;
use geometry::WindowGeometryCommand;
#[path = "frame_command/explicit_context.rs"]
mod explicit_context;
#[path = "frame_command/user_close.rs"]
mod user_close;
use explicit_context::{ExplicitContextCommand, GridScrollCommand};
pub use explicit_context::{ExplicitContextTicket, GridScrollTicket};
pub use geometry::{
    AppKitMonitorWorkArea, AppKitScreenRect, AppKitWindowMode, NativeMonitorWorkArea,
    NativeWindowGeometry, WindowGeometryError, WindowGeometryTicket,
};
pub(super) use user_close::WindowCloseInput;
pub use user_close::{NativeFigureCloseRequest, NativeFigureCloseSink, NativeFigureCloseTicket};

const QUEUED: u8 = 0;
const RETIRED: u8 = 1;
const DISPATCHED: u8 = 2;
const PRESENTED: u8 = 3;
const NOT_PRESENTED: u8 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameDisposition {
    NotPublished,
    Indeterminate,
    Published,
}

#[derive(Debug, thiserror::Error)]
pub enum FrameError {
    #[error("the plot window is no longer accepting frames")]
    WindowClosed,
    #[error("plot frame preparation failed: {0}")]
    Prepare(String),
    #[error("plot frame rendering failed: {0}")]
    Render(String),
}

#[derive(Default)]
pub(super) struct FrameState(AtomicU8);

impl FrameState {
    fn begin(&self) -> bool {
        self.0
            .compare_exchange(QUEUED, DISPATCHED, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    fn presented(&self) {
        let prior = self.0.swap(PRESENTED, Ordering::AcqRel);
        debug_assert_eq!(prior, DISPATCHED);
    }

    fn not_presented(&self) {
        let prior = self.0.swap(NOT_PRESENTED, Ordering::AcqRel);
        debug_assert_eq!(prior, DISPATCHED);
    }

    fn abandon(&self) -> FrameDisposition {
        let state =
            match self
                .0
                .compare_exchange(QUEUED, RETIRED, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => RETIRED,
                Err(state) => state,
            };
        match state {
            QUEUED | RETIRED | NOT_PRESENTED => FrameDisposition::NotPublished,
            DISPATCHED => FrameDisposition::Indeterminate,
            PRESENTED => FrameDisposition::Published,
            _ => unreachable!("closed frame state"),
        }
    }

    fn disposition(&self) -> FrameDisposition {
        match self.0.load(Ordering::Acquire) {
            QUEUED | RETIRED | NOT_PRESENTED => FrameDisposition::NotPublished,
            DISPATCHED => FrameDisposition::Indeterminate,
            PRESENTED => FrameDisposition::Published,
            _ => unreachable!("closed frame state"),
        }
    }
}

pub(super) struct FrameCommand {
    target: FrameTarget,
    figure: Option<Box<Figure>>,
    scene: Option<SelectedFrameScene>,
    on_app_gesture: Option<NativeAppGestureSink>,
    context_popup: Option<crate::plots::app_geometry::ContextPopupResolver>,
    selected_close: Option<NativeFigureCloseSink>,
    editors: Arc<[NativeAppEditorBinding]>,
    result: Option<oneshot::Sender<Result<(), FrameError>>>,
    state: Arc<FrameState>,
}

pub(super) enum NativeWindowRequest {
    Frame(FrameCommand),
    Geometry(WindowGeometryCommand),
    ExplicitContext(ExplicitContextCommand),
    GridScroll(GridScrollCommand),
}

/// The runtime's exact selected scene. Both leases are descriptive until
/// the owning runtime and live native window verify them independently.
#[derive(Clone)]
pub(super) struct SelectedFrameScene {
    pub(super) figure: GraphicsReceiverRef,
    pub(super) scene: GraphicsSceneLease,
    pub(super) grid_viewports: Option<crate::plots::app_geometry::GridViewportScene>,
}

/// Live bindings only. FigureScene replay contains no edit authority.
pub struct NativeAppEditorBinding {
    pub receiver: GraphicsReceiverRef,
    /// The editing text of the committed value (a numeric field's number).
    pub committed: String,
    /// What the field shows while it doesn't have focus (a numeric field's
    /// ValueDisplayFormat face). Equal to `committed` for text fields.
    pub face: String,
    pub placeholder: String,
    pub submit: NativeAppEditorSink,
}

pub type NativeAppEditorTicket = Pin<
    Box<dyn Future<Output = Result<GraphicsAppEditorOutcome, GraphicsCallbackHostFailure>> + Send>,
>;
pub type NativeAppEditorSink = Arc<
    dyn Fn(AppEditorEvent) -> Result<NativeAppEditorTicket, GraphicsCallbackIngressFailure>
        + Send
        + Sync,
>;

/// Admitted native windows can submit only a renderer-issued exact gesture.
pub type NativeAppGestureSink = Arc<dyn Fn(AppSurfaceGesture) + Send + Sync>;

impl SelectedFrameScene {
    pub(super) fn new(figure: GraphicsReceiverRef, scene: GraphicsSceneLease) -> Self {
        Self {
            figure,
            scene,
            grid_viewports: None,
        }
    }
    pub(super) fn shares_selection(&self, other: &Self) -> bool {
        self.figure.shares_lease(&other.figure) && self.scene.shares_lease(&other.scene)
    }
}

enum FrameTarget {
    Window {
        id: WindowId,
        lifetime: Arc<std::sync::atomic::AtomicBool>,
    },
    #[cfg(test)]
    Synthetic,
}

impl FrameCommand {
    pub(super) fn window_id(&self) -> Option<WindowId> {
        self.target.window_id()
    }

    pub(super) fn matches_window_lifetime(
        &self,
        current: &Arc<std::sync::atomic::AtomicBool>,
    ) -> bool {
        self.target.matches_window_lifetime(current)
    }

    pub(super) fn begin(mut self) -> Option<InFlightFrame> {
        if !self.state.begin() {
            return None;
        }
        Some(InFlightFrame {
            figure: self.figure.take(),
            scene: self.scene.take(),
            on_app_gesture: self.on_app_gesture.take(),
            context_popup: self.context_popup.take(),
            selected_close: self.selected_close.take(),
            editors: std::mem::take(&mut self.editors),
            result: self.result.take().expect("queued command owns receipt"),
            state: Arc::clone(&self.state),
        })
    }
}

impl FrameTarget {
    fn window_id(&self) -> Option<WindowId> {
        match self {
            FrameTarget::Window { id, .. } => Some(*id),
            #[cfg(test)]
            FrameTarget::Synthetic => None,
        }
    }

    fn matches_window_lifetime(&self, current: &Arc<std::sync::atomic::AtomicBool>) -> bool {
        match self {
            FrameTarget::Window { lifetime, .. } => live_window_lifetime(lifetime, current),
            #[cfg(test)]
            FrameTarget::Synthetic => false,
        }
    }
}

pub(super) fn live_window_lifetime(
    issued: &Arc<std::sync::atomic::AtomicBool>,
    current: &Arc<std::sync::atomic::AtomicBool>,
) -> bool {
    Arc::ptr_eq(issued, current) && !issued.load(Ordering::Acquire)
}

impl Drop for FrameCommand {
    fn drop(&mut self) {
        self.state.abandon();
    }
}

pub(super) struct InFlightFrame {
    figure: Option<Box<Figure>>,
    scene: Option<SelectedFrameScene>,
    on_app_gesture: Option<NativeAppGestureSink>,
    context_popup: Option<crate::plots::app_geometry::ContextPopupResolver>,
    selected_close: Option<NativeFigureCloseSink>,
    editors: Arc<[NativeAppEditorBinding]>,
    result: oneshot::Sender<Result<(), FrameError>>,
    state: Arc<FrameState>,
}

impl InFlightFrame {
    pub(super) fn take_selected_close(&mut self) -> Option<NativeFigureCloseSink> {
        self.selected_close.take()
    }
    pub(super) fn take_context_popup(
        &mut self,
    ) -> Option<crate::plots::app_geometry::ContextPopupResolver> {
        self.context_popup.take()
    }

    pub(super) fn take_app_gesture_sink(&mut self) -> Option<NativeAppGestureSink> {
        self.on_app_gesture.take()
    }

    pub(super) fn take_editors(&mut self) -> Arc<[NativeAppEditorBinding]> {
        std::mem::take(&mut self.editors)
    }

    pub(super) fn take_figure(&mut self) -> (Figure, Option<SelectedFrameScene>) {
        (
            *self.figure.take().expect("dispatched frame owns figure"),
            self.scene.take(),
        )
    }

    pub(super) fn complete(self, result: Result<(), FrameError>) {
        if result.is_ok() {
            self.state.presented();
        }
        let _ = self.result.send(result);
    }
}

/// A producer may submit only to this already-created window event loop.
#[derive(Clone)]
pub struct FramePort {
    sender: Arc<dyn FrameCommandSender>,
    window_id: WindowId,
    close_signal: Arc<std::sync::atomic::AtomicBool>,
    app_geometry: AppGeometrySurface,
}

// Keep the native event-loop transport behind its typed sending boundary.
// Ports and receipts expose frame authority, not the renderer's type graph.
trait FrameCommandSender: Send + Sync {
    fn send(&self, command: NativeWindowRequest) -> Result<(), FrameError>;
}

struct NativeFrameCommandSender(EventLoopProxy<NativeWindowRequest>);

impl FrameCommandSender for NativeFrameCommandSender {
    fn send(&self, command: NativeWindowRequest) -> Result<(), FrameError> {
        self.0
            .send_event(command)
            .map_err(|_| FrameError::WindowClosed)
    }
}

impl FramePort {
    pub(super) fn new(
        proxy: EventLoopProxy<NativeWindowRequest>,
        window_id: WindowId,
        close_signal: Arc<std::sync::atomic::AtomicBool>,
        app_geometry: AppGeometrySurface,
    ) -> Self {
        Self {
            sender: Arc::new(NativeFrameCommandSender(proxy)),
            window_id,
            close_signal,
            app_geometry,
        }
    }

    /// Retire this exact window, never another attachment's handle route.
    pub fn close(&self) {
        self.close_signal.store(true, Ordering::Release);
        self.app_geometry.invalidate();
    }

    pub(super) fn window_target(&self) -> (WindowId, Arc<std::sync::atomic::AtomicBool>) {
        (self.window_id, Arc::clone(&self.close_signal))
    }

    /// A local routing hint. The event-loop owner checks liveness again
    /// before it accepts a command.
    pub fn is_live(&self) -> bool {
        !self.close_signal.load(Ordering::Acquire)
    }

    pub fn present(&self, figure: Figure) -> FrameTicket {
        self.prepare(figure, None, None, Arc::from([]))
    }

    pub fn present_selected(
        &self,
        figure: Figure,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
    ) -> FrameTicket {
        let selection = Some(SelectedFrameScene::new(receiver.clone(), scene.clone()));
        self.prepare(figure, selection, None, Arc::from([]))
    }

    pub fn present_interactive(
        &self,
        figure: Figure,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        on_app_gesture: NativeAppGestureSink,
    ) -> FrameTicket {
        self.present_interactive_with_editors(figure, receiver, scene, on_app_gesture, Vec::new())
    }

    pub fn present_interactive_with_editors(
        &self,
        figure: Figure,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        on_app_gesture: NativeAppGestureSink,
        editors: Vec<NativeAppEditorBinding>,
    ) -> FrameTicket {
        self.prepare(
            figure,
            Some(SelectedFrameScene::new(receiver.clone(), scene.clone())),
            Some(on_app_gesture),
            editors.into(),
        )
    }

    pub fn presented_app_geometry(
        &self,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        slot: u32,
    ) -> Option<AppControlGeometry> {
        if self.close_signal.load(Ordering::Acquire) {
            return None;
        }
        let geometry = self.app_geometry.read(receiver, scene, slot)?;
        (!self.close_signal.load(Ordering::Acquire)).then_some(geometry)
    }

    pub fn presented_grid_axes_geometry(
        &self,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        index: usize,
    ) -> Option<crate::plots::app_geometry::GridAxesGeometry> {
        if self.close_signal.load(Ordering::Acquire) {
            return None;
        }
        let geometry = self
            .app_geometry
            .read_axes_geometry(receiver, scene, index)?;
        (!self.close_signal.load(Ordering::Acquire)).then_some(geometry)
    }

    #[doc(hidden)]
    pub fn presented_grid_components_in_view(
        &self,
        request: crate::plots::app_geometry::GridViewportRead<'_>,
    ) -> Option<Vec<u8>> {
        if self.close_signal.load(Ordering::Acquire) {
            return None;
        }
        let visibility = self.app_geometry.read_grid_components_in_view(request)?;
        (!self.close_signal.load(Ordering::Acquire)).then_some(visibility)
    }

    /// The presented Figure viewport size (logical pixels), which follows
    /// user resizes of the window.
    pub fn presented_figure_size(
        &self,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
    ) -> Option<[f64; 2]> {
        if self.close_signal.load(Ordering::Acquire) {
            return None;
        }
        let size = self.app_geometry.read_figure_size(receiver, scene)?;
        (!self.close_signal.load(Ordering::Acquire)).then_some(size)
    }

    pub fn presented_table_position(
        &self,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        id: u32,
    ) -> Option<[f64; 4]> {
        if self.close_signal.load(Ordering::Acquire) {
            return None;
        }
        let position = self.app_geometry.read_table_position(receiver, scene, id)?;
        (!self.close_signal.load(Ordering::Acquire)).then_some(position)
    }

    pub fn context_popup_readback(
        &self,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        menu: &GraphicsReceiverRef,
    ) -> Option<crate::plots::app_geometry::ContextPopupReadback> {
        if self.close_signal.load(Ordering::Acquire) {
            return None;
        }
        let popup = self
            .app_geometry
            .context_popup_readback(receiver, scene, menu)?;
        (!self.close_signal.load(Ordering::Acquire)).then_some(popup)
    }

    pub fn menu_bar_presentation(
        &self,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        revision: &GraphicsSceneLease,
    ) -> Option<crate::plots::app_geometry::MenuBarPresentation> {
        if self.close_signal.load(Ordering::Acquire) {
            return None;
        }
        let receipt = self
            .app_geometry
            .menu_bar_presentation(receiver, scene, revision)?;
        (!self.close_signal.load(Ordering::Acquire)).then_some(receipt)
    }

    pub fn take_secondary_click(
        &self,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
    ) -> Option<crate::plots::app_geometry::PresentedContextTrigger> {
        if self.close_signal.load(Ordering::Acquire) {
            return None;
        }
        let click = self.app_geometry.take_secondary_click(receiver, scene)?;
        (!self.close_signal.load(Ordering::Acquire)).then_some(click)
    }

    pub fn prepare_editor_successor(
        &self,
        original: &crate::plots::app_geometry::AppEditorReceipt,
        successor: &GraphicsSceneLease,
    ) -> Option<crate::plots::app_geometry::AppEditorSceneContinuation> {
        if self.close_signal.load(Ordering::Acquire) {
            return None;
        }
        let continuation = self
            .app_geometry
            .prepare_editor_successor(original, successor)?;
        (!self.close_signal.load(Ordering::Acquire)).then_some(continuation)
    }

    fn prepare(
        &self,
        figure: Figure,
        scene: Option<SelectedFrameScene>,
        on_app_gesture: Option<NativeAppGestureSink>,
        editors: Arc<[NativeAppEditorBinding]>,
    ) -> FrameTicket {
        let (result, receiver) = oneshot::channel();
        let state = Arc::new(FrameState::default());
        FrameTicket {
            sender: Arc::clone(&self.sender),
            command: Some(FrameCommand {
                target: FrameTarget::Window {
                    id: self.window_id,
                    lifetime: Arc::clone(&self.close_signal),
                },
                figure: Some(Box::new(figure)),
                scene,
                on_app_gesture,
                context_popup: None,
                selected_close: None,
                editors,
                result: Some(result),
                state: Arc::clone(&state),
            }),
            receiver,
            state,
        }
    }
}

/// Lazy frame request; dropping before host dispatch prevents a frame effect.
pub struct FrameTicket {
    sender: Arc<dyn FrameCommandSender>,
    command: Option<FrameCommand>,
    receiver: oneshot::Receiver<Result<(), FrameError>>,
    state: Arc<FrameState>,
}

impl FrameTicket {
    #[doc(hidden)]
    pub fn with_grid_viewports(
        mut self,
        viewports: Option<crate::plots::app_geometry::GridViewportScene>,
    ) -> Self {
        if let Some(scene) = self
            .command
            .as_mut()
            .and_then(|command| command.scene.as_mut())
        {
            scene.grid_viewports =
                viewports.filter(|viewports| viewports.admits(&scene.figure, &scene.scene));
        }
        self
    }

    pub fn with_selected_close(mut self, sink: Option<NativeFigureCloseSink>) -> Self {
        if let Some(command) = self
            .command
            .as_mut()
            .filter(|command| command.scene.is_some())
        {
            command.selected_close = sink;
        }
        self
    }
    pub fn with_context_popup_resolver(
        mut self,
        resolver: Option<crate::plots::app_geometry::ContextPopupResolver>,
    ) -> Self {
        if let Some(command) = self
            .command
            .as_mut()
            .filter(|command| command.scene.is_some() && command.on_app_gesture.is_some())
        {
            command.context_popup = resolver;
        }
        self
    }

    pub fn disposition(&self) -> FrameDisposition {
        self.state.disposition()
    }

    pub fn abandon(&self) -> FrameDisposition {
        self.state.abandon()
    }
}

impl Future for FrameTicket {
    type Output = Result<(), FrameError>;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        if let Some(command) = self.command.take() {
            if let Err(error) = self.sender.send(NativeWindowRequest::Frame(command)) {
                self.state.abandon();
                return Poll::Ready(Err(error));
            }
        }
        match Pin::new(&mut self.receiver).poll(context) {
            Poll::Ready(Ok(result)) => Poll::Ready(result),
            Poll::Ready(Err(_)) => Poll::Ready(Err(FrameError::WindowClosed)),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for FrameTicket {
    fn drop(&mut self) {
        self.state.abandon();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn abandonment_and_dispatch_have_one_atomic_winner() {
        for _ in 0..100 {
            let state = Arc::new(FrameState::default());
            let barrier = Arc::new(Barrier::new(2));
            let other_state = Arc::clone(&state);
            let other_barrier = Arc::clone(&barrier);
            let host = std::thread::spawn(move || {
                other_barrier.wait();
                other_state.begin()
            });
            barrier.wait();
            let abandoned = state.abandon();
            let dispatched = host.join().expect("host race joined");
            assert_eq!(abandoned == FrameDisposition::NotPublished, !dispatched);
            assert_eq!(state.disposition(), abandoned);
        }
    }

    #[test]
    fn presented_receipt_survives_late_abandonment() {
        let state = FrameState::default();
        assert!(state.begin());
        state.presented();
        assert_eq!(state.abandon(), FrameDisposition::Published);
        assert_eq!(state.abandon(), FrameDisposition::Published);
    }

    #[test]
    fn queued_drop_never_dispatches_and_post_present_receipt_is_terminal() {
        let lifetime = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let same_window = Arc::clone(&lifetime);
        assert!(live_window_lifetime(&lifetime, &same_window));
        let next_window = Arc::new(std::sync::atomic::AtomicBool::new(false));
        assert!(!live_window_lifetime(&lifetime, &next_window));
        lifetime.store(true, Ordering::Release);
        assert!(!live_window_lifetime(&lifetime, &same_window));
        let (sender, receiver) = oneshot::channel();
        let state = Arc::new(FrameState::default());
        let command = FrameCommand {
            target: FrameTarget::Synthetic,
            figure: Some(Box::new(Figure::new())),
            scene: None,
            on_app_gesture: None,
            context_popup: None,
            selected_close: None,
            editors: Arc::from([]),
            result: Some(sender),
            state: Arc::clone(&state),
        };
        drop(command);
        assert!(!state.begin());
        assert_eq!(state.disposition(), FrameDisposition::NotPublished);
        assert!(futures::executor::block_on(receiver).is_err());

        let (sender, receiver) = oneshot::channel();
        let state = Arc::new(FrameState::default());
        let figure_receiver = GraphicsReceiverRef::issued(
            runmat_value::GraphicsReceiverKind::Figure { figure: 17 },
            4,
        );
        let scene = GraphicsSceneLease::candidate(17);
        let command = FrameCommand {
            target: FrameTarget::Synthetic,
            figure: Some(Box::new(Figure::new())),
            scene: Some(SelectedFrameScene::new(
                figure_receiver.clone(),
                scene.clone(),
            )),
            on_app_gesture: None,
            context_popup: None,
            selected_close: None,
            editors: Arc::from([]),
            result: Some(sender),
            state: Arc::clone(&state),
        };
        let mut frame = command.begin().expect("host won dispatch admission");
        let (_, selection) = frame.take_figure();
        let selection = selection.expect("the dispatched frame retains original selection");
        assert!(selection.figure.shares_lease(&figure_receiver));
        assert!(selection.scene.shares_lease(&scene));
        assert!(!selection
            .scene
            .shares_lease(&GraphicsSceneLease::candidate(17)));
        assert_eq!(state.abandon(), FrameDisposition::Indeterminate);
        frame.complete(Ok(()));
        assert!(futures::executor::block_on(receiver).unwrap().is_ok());
        assert_eq!(state.abandon(), FrameDisposition::Published);

        struct UnusedSender;
        impl FrameCommandSender for UnusedSender {
            fn send(&self, _: NativeWindowRequest) -> Result<(), FrameError> {
                panic!("receipt lookup must never dispatch a frame")
            }
        }
        let port = FramePort {
            sender: Arc::new(UnusedSender),
            window_id: WindowId::dummy(),
            close_signal: next_window,
            app_geometry: AppGeometrySurface::default(),
        };
        let attempt = port
            .app_geometry
            .begin(&selection.figure, &selection.scene)
            .unwrap();
        let read = || port.presented_app_geometry(&figure_receiver, &scene, 0);
        assert!(read().is_none(), "dispatch alone does not commit layout");
        let geometry = AppControlGeometry {
            position: [4.0, 1.0, 50.0, 20.0],
            inner_position: None,
        };
        let mut projected = crate::plots::app_geometry::AppFrameGeometry::default();
        projected.record(0, geometry);
        assert!(port.app_geometry.presented(attempt, projected));
        assert_eq!(read(), Some(geometry));

        let mut close = WindowCloseInput::default();
        assert!(
            !close.close_requested(),
            "ordinary windows keep ordinary handling"
        );
        close.begin_frame(true);
        assert!(
            close.close_requested(),
            "unpainted selected frame refuses raw close"
        );
        let (requests, observed) = std::sync::mpsc::channel();
        let (settle, receipt) = oneshot::channel();
        let first_receipt = std::sync::Mutex::new(Some(receipt));
        let sink: NativeFigureCloseSink = Arc::new(move |request| {
            assert!(requests.send(request).is_ok());
            if let Some(receipt) = first_receipt.lock().unwrap().take() {
                Ok(Box::pin(async move { receipt.await.unwrap() }))
            } else {
                Ok(Box::pin(std::future::pending()))
            }
        });
        let (window, lifetime) = port.window_target();
        close.presented(window, lifetime.clone(), selection.clone(), sink.clone());
        assert!(close.close_requested());
        assert!(close.close_requested());
        let old = observed.try_recv().unwrap();
        assert!(old.belongs_to_window(&port));
        assert!(old.figure().shares_lease(&figure_receiver) && old.scene().shares_lease(&scene));
        assert!(
            observed.try_recv().is_err(),
            "the physical window has one pending ticket"
        );
        close.begin_frame(true);
        let new_scene =
            SelectedFrameScene::new(figure_receiver.clone(), GraphicsSceneLease::candidate(17));
        close.presented(window, lifetime, new_scene.clone(), sink);
        assert!(
            !old.begin_dispatch(),
            "a replacement painted frame fences queued close"
        );
        assert!(close.close_requested());
        assert!(
            observed.try_recv().is_err(),
            "redraw cannot replay a pending close"
        );
        settle
            .send(Err(GraphicsCallbackHostFailure::Retired))
            .unwrap();
        close.poll(&mut Context::from_waker(std::task::Waker::noop()));
        assert!(
            port.is_live(),
            "rejection does not close the physical window"
        );
        assert!(close.close_requested());
        let current = observed.try_recv().unwrap();
        assert!(current.scene().shares_lease(&new_scene.scene));
        let other_port = FramePort {
            close_signal: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            ..port.clone()
        };
        assert!(!current.belongs_to_window(&other_port));
        assert!(current.begin_dispatch());
        assert!(
            !current.begin_dispatch(),
            "one host request authorizes at most one dispatch"
        );
        port.close();
        assert!(!current.is_live());
        assert!(
            read().is_none(),
            "closed window ports cannot keep geometry live"
        );
    }
}
