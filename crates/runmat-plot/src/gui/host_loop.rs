//! Main-thread owner of native windows and their post-present frame ports.
//!
//! Only metadata, figures, and Send frame tickets cross into this loop. A
//! RunMat session, RuntimeContext, callable, or GC root never does.

use super::frame_command::{
    FrameError, FramePort, NativeWindowGeometry, NativeWindowRequest, SelectedFrameScene,
    WindowCloseInput,
};
use super::lifecycle::{self, frame_ports};
use super::{PlotWindow, WindowConfig};
use crate::plots::app_geometry::AppGeometrySurface;
use futures::channel::oneshot;
use runmat_time::Instant;
use std::collections::HashMap;
use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Weak};
use std::task::{Context, Poll};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, Event, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowId};

mod placement;
pub use placement::{
    NativePlacementDisposition, NativePlacementError, NativePlacementReceipt, NativePlacementTicket,
};

const QUEUED: u8 = 0;
const RETIRED: u8 = 1;
const DISPATCHED: u8 = 2;
const OPENED: u8 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowOpenDisposition {
    NotOpened,
    Indeterminate,
    Opened,
}

#[derive(Debug, thiserror::Error)]
pub enum WindowOpenError {
    #[error("native window-open queue is full")]
    Full,
    #[error("native window host is closed")]
    Closed,
    #[error("a zero figure handle cannot own a native window")]
    InvalidHandle,
    #[error("native window capacity is exhausted")]
    Capacity,
    #[error("native figure-window route admission failed: {0}")]
    Routing(String),
    #[error("native window creation failed: {0}")]
    Create(String),
}

struct OpenRequest {
    figure_handle: u32,
    config: WindowConfig,
    response: oneshot::Sender<Result<WindowOpenReceipt, WindowOpenError>>,
    state: Arc<AtomicU8>,
}

enum HostRequest {
    Open(OpenRequest),
    Place(placement::PlacementRequest),
}

/// Send-only opener; polling the returned ticket admits a window request.
#[derive(Clone)]
pub struct WindowOpenPort {
    sender: SyncSender<HostRequest>,
    shutdown: Arc<AtomicBool>,
    host_lifetime: Weak<()>,
}

impl WindowOpenPort {
    /// Descriptive liveness for admission, not a reservation against later close.
    pub fn is_closed(&self) -> bool {
        self.shutdown.load(Ordering::Acquire) || self.host_lifetime.upgrade().is_none()
    }
    pub fn open(&self, figure_handle: u32, config: WindowConfig) -> WindowOpenTicket {
        let (response, receiver) = oneshot::channel();
        let state = Arc::new(AtomicU8::new(QUEUED));
        WindowOpenTicket {
            sender: self.sender.clone(),
            request: Some(OpenRequest {
                figure_handle,
                config,
                response,
                state: Arc::clone(&state),
            }),
            receiver,
            state,
        }
    }

    /// Signals the OS-main-thread loop to retire its windows. This is not a
    /// callback or session cancellation mechanism.
    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
    }
}

/// Dropping a queued open ticket atomically excludes later window creation.
pub struct WindowOpenTicket {
    sender: SyncSender<HostRequest>,
    request: Option<OpenRequest>,
    receiver: oneshot::Receiver<Result<WindowOpenReceipt, WindowOpenError>>,
    state: Arc<AtomicU8>,
}

impl WindowOpenTicket {
    pub fn disposition(&self) -> WindowOpenDisposition {
        match self.state.load(Ordering::Acquire) {
            QUEUED | RETIRED => WindowOpenDisposition::NotOpened,
            DISPATCHED => WindowOpenDisposition::Indeterminate,
            OPENED => WindowOpenDisposition::Opened,
            _ => unreachable!("native window-open state"),
        }
    }

    pub fn abandon(&self) -> WindowOpenDisposition {
        let state =
            match self
                .state
                .compare_exchange(QUEUED, RETIRED, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => RETIRED,
                Err(state) => state,
            };
        match state {
            QUEUED | RETIRED => WindowOpenDisposition::NotOpened,
            DISPATCHED => WindowOpenDisposition::Indeterminate,
            OPENED => WindowOpenDisposition::Opened,
            _ => unreachable!("native window-open state"),
        }
    }
}

impl Future for WindowOpenTicket {
    type Output = Result<WindowOpenReceipt, WindowOpenError>;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        if let Some(request) = self.request.take() {
            if self.state.load(Ordering::Acquire) == RETIRED {
                return Poll::Ready(Err(WindowOpenError::Closed));
            }
            if request.figure_handle == 0 {
                self.abandon();
                return Poll::Ready(Err(WindowOpenError::InvalidHandle));
            }
            match self.sender.try_send(HostRequest::Open(request)) {
                Ok(()) => {}
                Err(TrySendError::Full(_)) => {
                    self.abandon();
                    return Poll::Ready(Err(WindowOpenError::Full));
                }
                Err(TrySendError::Disconnected(_)) => {
                    self.abandon();
                    return Poll::Ready(Err(WindowOpenError::Closed));
                }
            }
        }
        match Pin::new(&mut self.receiver).poll(context) {
            Poll::Ready(Ok(result)) => Poll::Ready(result),
            Poll::Ready(Err(_)) => Poll::Ready(Err(WindowOpenError::Closed)),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for WindowOpenTicket {
    fn drop(&mut self) {
        self.abandon();
    }
}

/// Linear window lifetime authority. Routing-table clones do not retain it.
/// Even an acknowledged open dropped before its receiver polls closes only
/// this window, including the dispatched-open/cancellation race.
pub struct WindowOpenReceipt {
    port: FramePort,
}

impl WindowOpenReceipt {
    pub fn frame_port(&self) -> &FramePort {
        &self.port
    }
}

impl Drop for WindowOpenReceipt {
    fn drop(&mut self) {
        self.port.close();
    }
}

struct HostedWindow {
    window: PlotWindow<'static>,
    presented_scene: Option<SelectedFrameScene>,
    close_input: WindowCloseInput,
    #[cfg(any(windows, target_os = "linux"))]
    pending_placement: Option<placement::PendingObservedPlacement>,
    last_render_time: Instant,
    modifiers: ModifiersState,
    _frame_registration: frame_ports::FramePortRegistration,
    _lifecycle_registration: lifecycle::WindowRegistration,
}

/// Create and run this owner on the OS main thread. The execution session is
/// constructed separately on its own current-thread lane after `open_port`
/// has been transferred; no session-local Rc may be moved into this owner.
pub struct NativeGraphicsHost {
    event_loop: EventLoop<NativeWindowRequest>,
    opens: Receiver<HostRequest>,
    sender: SyncSender<HostRequest>,
    shutdown: Arc<AtomicBool>,
    maximum_windows: NonZeroUsize,
    host_lifetime: Arc<()>,
}

impl NativeGraphicsHost {
    pub fn new(
        maximum_pending_opens: NonZeroUsize,
        maximum_windows: NonZeroUsize,
    ) -> Result<Self, WindowOpenError> {
        let event_loop = EventLoop::<NativeWindowRequest>::with_user_event()
            .build()
            .map_err(|error| WindowOpenError::Create(error.to_string()))?;
        let (sender, opens) = mpsc::sync_channel(maximum_pending_opens.get());
        Ok(Self {
            event_loop,
            opens,
            sender,
            shutdown: Arc::new(AtomicBool::new(false)),
            maximum_windows,
            host_lifetime: Arc::new(()),
        })
    }

    pub fn open_port(&self) -> WindowOpenPort {
        WindowOpenPort {
            sender: self.sender.clone(),
            shutdown: Arc::clone(&self.shutdown),
            host_lifetime: Arc::downgrade(&self.host_lifetime),
        }
    }

    pub fn run(self) -> Result<(), WindowOpenError> {
        let Self {
            event_loop,
            opens,
            sender,
            shutdown,
            maximum_windows,
            host_lifetime,
        } = self;
        // The host is a receiver, not its own producer. Releasing this clone
        // lets worker-lane retirement terminate the loop if no opener remains.
        drop(sender);
        let mut owner = HostApplication {
            opens,
            proxy: event_loop.create_proxy(),
            shutdown,
            maximum_windows: maximum_windows.get(),
            windows: HashMap::new(),
            opens_disconnected: false,
            _host_lifetime: host_lifetime,
        };
        event_loop
            .run_app(&mut owner)
            .map_err(|error| WindowOpenError::Create(error.to_string()))
    }
}

struct HostApplication {
    opens: Receiver<HostRequest>,
    proxy: EventLoopProxy<NativeWindowRequest>,
    shutdown: Arc<AtomicBool>,
    maximum_windows: usize,
    windows: HashMap<WindowId, HostedWindow>,
    opens_disconnected: bool,
    _host_lifetime: Arc<()>,
}

/// Logical size of the primary display, published by the native host loop.
static SCREEN_SIZE: std::sync::Mutex<Option<[f64; 2]>> = std::sync::Mutex::new(None);

/// The primary display's size in logical pixels, once the native host loop
/// has started; `None` before that or without a display.
pub fn native_screen_size() -> Option<[f64; 2]> {
    SCREEN_SIZE.lock().ok().and_then(|size| *size)
}

fn publish_screen_size(target: &ActiveEventLoop) {
    let Some(monitor) = target
        .primary_monitor()
        .or_else(|| target.available_monitors().next())
    else {
        return;
    };
    let size = monitor.size().to_logical::<f64>(monitor.scale_factor());
    if size.width >= 1.0 && size.height >= 1.0 {
        if let Ok(mut slot) = SCREEN_SIZE.lock() {
            *slot = Some([size.width.round(), size.height.round()]);
        }
    }
}

impl ApplicationHandler<NativeWindowRequest> for HostApplication {
    fn resumed(&mut self, target: &ActiveEventLoop) {
        publish_screen_size(target);
    }

    fn user_event(&mut self, _target: &ActiveEventLoop, request: NativeWindowRequest) {
        let command = match request {
            NativeWindowRequest::Frame(command) => command,
            NativeWindowRequest::Geometry(command) => {
                if let Some(window) = command.window_id().and_then(|id| self.windows.get(&id)) {
                    if let Some(lifetime) = window._lifecycle_registration.signal() {
                        command.read(&lifetime, window.presented_scene.as_ref(), || {
                            NativeWindowGeometry::observe(&window.window.window)
                        });
                    }
                }
                return;
            }
            NativeWindowRequest::ExplicitContext(command) => {
                if let Some(hosted) = command.window_id().and_then(|id| self.windows.get_mut(&id)) {
                    if let Some(lifetime) = hosted._lifecycle_registration.signal() {
                        command.dispatch(&lifetime, hosted.presented_scene.as_ref(), |popup| {
                            hosted.window.present_explicit_context_popup(popup)
                        });
                    }
                }
                return;
            }
            NativeWindowRequest::GridScroll(command) => {
                if let Some(hosted) = command.window_id().and_then(|id| self.windows.get_mut(&id)) {
                    if let Some(lifetime) = hosted._lifecycle_registration.signal() {
                        command.dispatch(&lifetime, hosted.presented_scene.as_ref(), |request| {
                            hosted.window.present_grid_scroll(request)
                        });
                    }
                }
                return;
            }
        };
        let Some(window_id) = command.window_id() else {
            return;
        };
        if self
            .windows
            .get(&window_id)
            .is_some_and(HostedWindow::close_requested)
        {
            self.windows.remove(&window_id);
            return;
        }
        let Some(hosted) = self.windows.get_mut(&window_id) else {
            return;
        };
        let Some(lifetime) = hosted._lifecycle_registration.signal() else {
            return;
        };
        if !command.matches_window_lifetime(&lifetime) {
            return;
        }
        let Some(mut frame) = command.begin() else {
            return;
        };
        let (figure, selected_scene) = frame.take_figure();
        let on_app_gesture = frame.take_app_gesture_sink();
        let context_popup = frame.take_context_popup();
        let editors = frame.take_editors();
        let selected_close = frame.take_selected_close();
        hosted.close_input.begin_frame(selected_close.is_some());
        hosted.presented_scene = None;
        let app_scene = if figure.kind() != crate::plots::figure::FigureKind::Ui
            && figure.app_control_frames().is_empty()
            && figure.app_menu_bar().is_none()
            && context_popup.is_none()
        {
            None
        } else {
            selected_scene.clone()
        };
        let result = hosted
            .window
            .set_frame_figure(figure, app_scene, on_app_gesture, editors, context_popup)
            .map_err(|error| FrameError::Prepare(error.to_string()))
            .and_then(|()| {
                hosted
                    .window
                    .render(std::time::Duration::ZERO)
                    .map_err(|error| FrameError::Render(error.to_string()))
            });
        if result.is_ok() {
            if let Some((selection, submit)) = selected_scene.as_ref().zip(selected_close) {
                hosted
                    .close_input
                    .presented(window_id, lifetime, selection.clone(), submit);
            }
            hosted.presented_scene = selected_scene;
        }
        // render() returns only after output.present(); mere delivery is not a receipt.
        frame.complete(result);
    }

    fn window_event(&mut self, target: &ActiveEventLoop, window_id: WindowId, event: WindowEvent) {
        if self.shutdown.load(Ordering::Acquire)
            || self
                .windows
                .get(&window_id)
                .is_some_and(HostedWindow::close_requested)
        {
            self.windows.remove(&window_id);
            return;
        }
        let Some(hosted) = self.windows.get_mut(&window_id) else {
            return;
        };
        if matches!(&event, WindowEvent::CloseRequested) && hosted.close_input.close_requested() {
            return;
        }
        if matches!(&event, WindowEvent::KeyboardInput { event, .. }
            if event.state == ElementState::Pressed && !event.repeat && event.physical_key == PhysicalKey::Code(KeyCode::Escape))
            && (hosted.window.plot_overlay.has_context_popup()
                || hosted.window.context_opening.is_some()
                || hosted.window.context_line.is_some())
        {
            hosted.window.dismiss_context_popup_and_redraw();
            return;
        }
        if matches!(&event, WindowEvent::KeyboardInput { event, .. }
            if event.state == ElementState::Pressed && !event.repeat && event.physical_key == PhysicalKey::Code(KeyCode::Escape))
            && hosted
                .window
                .plot_overlay
                .dismiss_menu_bar(&hosted.window.egui_ctx)
        {
            hosted.window.window.request_redraw();
            return;
        }
        let close = match &event {
            WindowEvent::CloseRequested | WindowEvent::Destroyed => true,
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && !event.repeat =>
            {
                (matches!(event.physical_key, PhysicalKey::Code(KeyCode::Escape))
                    && !hosted.window.app_editors.captures_escape())
                    || (matches!(event.physical_key, PhysicalKey::Code(KeyCode::KeyQ))
                        && (hosted.modifiers.super_key() || hosted.modifiers.control_key()))
            }
            _ => false,
        };
        if close {
            self.windows.remove(&window_id);
            return;
        }
        hosted.window.handle_event(
            Event::WindowEvent { window_id, event },
            target,
            &mut hosted.last_render_time,
            &None,
            &mut hosted.modifiers,
        );
    }

    fn about_to_wait(&mut self, target: &ActiveEventLoop) {
        if self.shutdown.load(Ordering::Acquire) {
            target.exit();
            return;
        }
        if native_screen_size().is_none() {
            publish_screen_size(target);
        }
        // Retire exact old window routes before admitting an explicitly
        // requested replacement at a reused figure coordinate.
        self.windows.retain(|_, hosted| !hosted.close_requested());
        loop {
            match self.opens.try_recv() {
                Ok(HostRequest::Open(request)) => open_window(
                    request,
                    target,
                    &self.proxy,
                    &mut self.windows,
                    self.maximum_windows,
                ),
                Ok(HostRequest::Place(request)) => placement::place(request, &mut self.windows),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.opens_disconnected = true;
                    break;
                }
            }
        }
        for hosted in self.windows.values_mut() {
            hosted
                .close_input
                .poll(&mut Context::from_waker(std::task::Waker::noop()));
            #[cfg(any(windows, target_os = "linux"))]
            placement::observe_placement(hosted);
            hosted.window.handle_event(
                Event::AboutToWait,
                target,
                &mut hosted.last_render_time,
                &None,
                &mut hosted.modifiers,
            );
        }
        if self.windows.is_empty() && self.opens_disconnected {
            target.exit();
        } else {
            // Open ingress is a bounded channel, not a winit event source.
            target.set_control_flow(ControlFlow::WaitUntil(
                std::time::Instant::now() + std::time::Duration::from_millis(16),
            ));
        }
    }
}

impl HostedWindow {
    fn close_requested(&self) -> bool {
        self._lifecycle_registration
            .signal()
            .is_some_and(|signal| signal.load(Ordering::Acquire))
    }
}

impl Drop for HostedWindow {
    fn drop(&mut self) {
        if let Some(signal) = self._lifecycle_registration.signal() {
            signal.store(true, Ordering::Release);
        }
        self.window.invalidate_app_geometry();
    }
}

fn open_window(
    request: OpenRequest,
    target: &ActiveEventLoop,
    proxy: &EventLoopProxy<NativeWindowRequest>,
    windows: &mut HashMap<WindowId, HostedWindow>,
    maximum_windows: usize,
) {
    if windows.len() >= maximum_windows {
        reject_unpublished_open(request, WindowOpenError::Capacity);
        return;
    }
    let mut frame_registration = match frame_ports::reserve(request.figure_handle) {
        Ok(registration) => registration,
        Err(error) => {
            reject_unpublished_open(request, WindowOpenError::Routing(error));
            return;
        }
    };
    let lifecycle_registration = match lifecycle::register_handle(request.figure_handle) {
        Ok(registration) => registration,
        Err(error) => {
            reject_unpublished_open(request, WindowOpenError::Routing(error));
            return;
        }
    };
    if request
        .state
        .compare_exchange(QUEUED, DISPATCHED, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let result = (|| {
        let attributes = Window::default_attributes()
            .with_title(&request.config.title)
            // Logical pixels: apps keep their size on high-DPI displays.
            .with_inner_size(winit::dpi::LogicalSize::new(
                request.config.width,
                request.config.height,
            ))
            .with_resizable(request.config.resizable)
            .with_maximized(request.config.maximized);
        let native_window = Arc::new(
            target
                .create_window(attributes)
                .map_err(|error| WindowOpenError::Create(error.to_string()))?,
        );
        let mut window =
            pollster::block_on(PlotWindow::new_with_window(request.config, native_window))
                .map_err(|error| WindowOpenError::Create(error.to_string()))?;
        let close_signal = lifecycle_registration
            .signal()
            .expect("nonzero registered window");
        let app_geometry = AppGeometrySurface::default();
        window.app_geometry = Some(app_geometry.clone());
        let port = FramePort::new(
            proxy.clone(),
            window.window.id(),
            close_signal,
            app_geometry,
        );
        frame_registration
            .activate(port.clone())
            .map_err(WindowOpenError::Routing)?;
        if let Some(signal) = lifecycle_registration.signal() {
            window.install_close_signal(signal);
        }
        Ok((
            port,
            HostedWindow {
                window,
                presented_scene: None,
                close_input: WindowCloseInput::default(),
                #[cfg(any(windows, target_os = "linux"))]
                pending_placement: None,
                last_render_time: Instant::now(),
                modifiers: ModifiersState::default(),
                _frame_registration: frame_registration,
                _lifecycle_registration: lifecycle_registration,
            },
        ))
    })();
    match result {
        Ok((port, hosted)) => {
            request.state.store(OPENED, Ordering::Release);
            if request
                .response
                .send(Ok(WindowOpenReceipt { port }))
                .is_ok()
            {
                windows.insert(hosted.window.window.id(), hosted);
            }
        }
        Err(error) => {
            let _ = request.response.send(Err(error));
        }
    }
}

fn reject_unpublished_open(request: OpenRequest, error: WindowOpenError) {
    if request
        .state
        .compare_exchange(QUEUED, RETIRED, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        let _ = request.response.send(Err(error));
    }
}

#[cfg(test)]
#[path = "host_loop/tests.rs"]
mod tests;
