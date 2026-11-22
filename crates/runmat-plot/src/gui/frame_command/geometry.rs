//! Read actual geometry on the already selected native window's owner lane.

use super::*;
use winit::window::Window;

#[cfg(target_os = "macos")]
#[path = "geometry/macos.rs"]
pub(super) mod macos;

/// Winit window measurements use physical desktop coordinates and a
/// top-left origin. A monitor work area, when available, separately states
/// its platform coordinate space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NativeWindowGeometry {
    pub outer_position: [i32; 2],
    pub outer_size: [u32; 2],
    pub inner_position: [i32; 2],
    pub inner_size: [u32; 2],
    pub scale_factor: f64,
    pub maximized: bool,
    pub fullscreen: bool,
    /// Absent when the host has no work-area provider or the OS reports
    /// that the selected window isn't on a screen.
    pub monitor_work_area: Option<NativeMonitorWorkArea>,
}

#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NativeMonitorWorkArea {
    AppKit(AppKitMonitorWorkArea),
}

/// AppKit global screen points, with x rightwards and y upwards relative
/// to the primary screen's bottom-left. Coordinates may be negative. Do
/// not scale this global origin by a monitor's local backing scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AppKitScreenRect {
    pub origin: [f64; 2],
    pub size: [f64; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppKitWindowMode {
    Normal,
    Zoomed,
    Fullscreen,
}

/// One screen selected by NSWindow and observed on the same main-thread
/// query as its window bounds. Scales are backing pixels per AppKit point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AppKitMonitorWorkArea {
    pub display_id: u32,
    pub screen: AppKitScreenRect,
    pub usable: AppKitScreenRect,
    pub window_frame: AppKitScreenRect,
    pub window_content: AppKitScreenRect,
    pub screen_backing_scale: f64,
    pub window_backing_scale: f64,
    pub window_mode: AppKitWindowMode,
}

#[derive(Debug, thiserror::Error)]
pub enum WindowGeometryError {
    #[error("the selected native window has closed")]
    WindowClosed,
    #[error("the native window has not presented the exact selected scene")]
    SceneMismatch,
    #[error("the native host cannot report window geometry: {0}")]
    Unsupported(String),
    #[error("native window geometry changed or was unavailable during observation")]
    Unstable,
}

impl NativeWindowGeometry {
    pub(in crate::gui) fn observe(window: &Window) -> Result<Self, WindowGeometryError> {
        let sample = || -> Result<Self, WindowGeometryError> {
            let outer = window
                .outer_position()
                .map_err(|error| WindowGeometryError::Unsupported(error.to_string()))?;
            let inner = window
                .inner_position()
                .map_err(|error| WindowGeometryError::Unsupported(error.to_string()))?;
            let outer_size = window.outer_size();
            let inner_size = window.inner_size();
            #[cfg(target_os = "macos")]
            let (maximized, fullscreen, monitor_work_area) = {
                let (mode, area) = macos::observe(window)?;
                (
                    mode == AppKitWindowMode::Zoomed,
                    mode == AppKitWindowMode::Fullscreen,
                    area,
                )
            };
            #[cfg(not(target_os = "macos"))]
            let (maximized, fullscreen, monitor_work_area) = {
                let fullscreen = window.fullscreen().is_some();
                (!fullscreen && window.is_maximized(), fullscreen, None)
            };
            Ok(Self {
                outer_position: [outer.x, outer.y],
                outer_size: [outer_size.width, outer_size.height],
                inner_position: [inner.x, inner.y],
                inner_size: [inner_size.width, inner_size.height],
                scale_factor: window.scale_factor(),
                maximized,
                fullscreen,
                monitor_work_area,
            })
        };
        let geometry = sample()?;
        if geometry.outer_size.contains(&0)
            || geometry.inner_size.contains(&0)
            || !geometry.scale_factor.is_finite()
            || geometry.scale_factor <= 0.0
            || geometry != sample()?
        {
            return Err(WindowGeometryError::Unstable);
        }
        Ok(geometry)
    }
}

pub(in crate::gui) struct WindowGeometryCommand {
    target: FrameTarget,
    selection: SelectedFrameScene,
    result: Option<oneshot::Sender<Result<NativeWindowGeometry, WindowGeometryError>>>,
    state: Arc<FrameState>,
}

impl WindowGeometryCommand {
    pub(in crate::gui) fn window_id(&self) -> Option<WindowId> {
        self.target.window_id()
    }

    pub(in crate::gui) fn read(
        mut self,
        host_lifetime: &Arc<std::sync::atomic::AtomicBool>,
        presented: Option<&SelectedFrameScene>,
        observe: impl FnOnce() -> Result<NativeWindowGeometry, WindowGeometryError>,
    ) {
        if !self.state.begin() {
            return;
        }
        let result = if !self.target.matches_window_lifetime(host_lifetime) {
            Err(WindowGeometryError::WindowClosed)
        } else if !presented.is_some_and(|presented| presented.shares_selection(&self.selection)) {
            Err(WindowGeometryError::SceneMismatch)
        } else {
            observe().and_then(|geometry| {
                self.target
                    .matches_window_lifetime(host_lifetime)
                    .then_some(geometry)
                    .ok_or(WindowGeometryError::WindowClosed)
            })
        };
        let _ = self
            .result
            .take()
            .expect("geometry query owns receipt")
            .send(result);
    }
}

impl Drop for WindowGeometryCommand {
    fn drop(&mut self) {
        self.state.abandon();
    }
}

impl FramePort {
    /// Begin no work until the ticket is polled. The native window must
    /// have acknowledged presentation of these exact Figure and scene leases.
    pub fn query_window_geometry(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
    ) -> WindowGeometryTicket {
        let (result, receiver) = oneshot::channel();
        let state = Arc::new(FrameState::default());
        WindowGeometryTicket {
            sender: Arc::clone(&self.sender),
            command: Some(WindowGeometryCommand {
                target: FrameTarget::Window {
                    id: self.window_id,
                    lifetime: Arc::clone(&self.close_signal),
                },
                selection: SelectedFrameScene {
                    figure: figure.clone(),
                    scene: scene.clone(),
                },
                result: Some(result),
                state: Arc::clone(&state),
            }),
            receiver,
            state,
        }
    }

    /// A later attachment may reuse WindowId; its lifetime never matches.
    pub fn shares_live_window(&self, other: &Self) -> bool {
        self.window_id == other.window_id
            && live_window_lifetime(&self.close_signal, &other.close_signal)
    }
}

/// A dropped request cannot start a native geometry observation if it has
/// not already won dispatch. Observations do not mutate the window.
pub struct WindowGeometryTicket {
    sender: Arc<dyn FrameCommandSender>,
    command: Option<WindowGeometryCommand>,
    receiver: oneshot::Receiver<Result<NativeWindowGeometry, WindowGeometryError>>,
    state: Arc<FrameState>,
}

impl Future for WindowGeometryTicket {
    type Output = Result<NativeWindowGeometry, WindowGeometryError>;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        if let Some(command) = self.command.take() {
            if self
                .sender
                .send(NativeWindowRequest::Geometry(command))
                .is_err()
            {
                self.state.abandon();
                return Poll::Ready(Err(WindowGeometryError::WindowClosed));
            }
        }
        match Pin::new(&mut self.receiver).poll(context) {
            Poll::Ready(Ok(result)) => Poll::Ready(result),
            Poll::Ready(Err(_)) => Poll::Ready(Err(WindowGeometryError::WindowClosed)),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for WindowGeometryTicket {
    fn drop(&mut self) {
        self.state.abandon();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::GraphicsReceiverKind;
    use std::sync::{atomic::AtomicBool, Mutex};

    #[derive(Default)]
    struct Queue(Mutex<Option<NativeWindowRequest>>);

    impl FrameCommandSender for Queue {
        fn send(&self, request: NativeWindowRequest) -> Result<(), FrameError> {
            let previous = self.0.lock().unwrap().replace(request);
            assert!(previous.is_none());
            Ok(())
        }
    }

    impl Queue {
        fn take(&self) -> WindowGeometryCommand {
            match self.0.lock().unwrap().take().unwrap() {
                NativeWindowRequest::Geometry(query) => query,
                _ => panic!("expected window geometry query"),
            }
        }

        fn take_popup(&self) -> explicit_context::ExplicitContextCommand {
            match self.0.lock().unwrap().take().unwrap() {
                NativeWindowRequest::ExplicitContext(command) => command,
                _ => panic!("expected explicit context request"),
            }
        }
    }

    #[test]
    fn selected_window_geometry_reads_only_the_exact_live_presented_window() {
        let queue = Arc::new(Queue::default());
        let port = FramePort {
            sender: queue.clone(),
            window_id: WindowId::dummy(),
            close_signal: Arc::new(AtomicBool::new(false)),
            app_geometry: AppGeometrySurface::default(),
        };
        let figure = GraphicsReceiverRef::issued(GraphicsReceiverKind::Figure { figure: 7 }, 2);
        let scene = GraphicsSceneLease::candidate(7);
        let current = SelectedFrameScene {
            figure: figure.clone(),
            scene: scene.clone(),
        };
        let begin = || {
            let mut ticket = Box::pin(port.query_window_geometry(&figure, &scene));
            assert!(
                queue.0.lock().unwrap().is_none(),
                "construction must be inert"
            );
            let mut cx = Context::from_waker(futures::task::noop_waker_ref());
            assert!(ticket.as_mut().poll(&mut cx).is_pending());
            ticket
        };

        let ticket = begin();
        drop(ticket);
        queue.take().read(&port.close_signal, Some(&current), || {
            panic!("abandoned query must not observe the native window")
        });

        let ticket = begin();
        let successor = SelectedFrameScene {
            figure: figure.clone(),
            scene: GraphicsSceneLease::candidate(7),
        };
        queue.take().read(&port.close_signal, Some(&successor), || {
            panic!("matching numeric coordinates cannot replace the selected scene")
        });
        assert!(matches!(
            futures::executor::block_on(ticket),
            Err(WindowGeometryError::SceneMismatch)
        ));

        let ticket = begin();
        let replacement_window = Arc::new(AtomicBool::new(false));
        queue.take().read(&replacement_window, Some(&current), || {
            panic!("a replacement window must not inherit the request")
        });
        assert!(matches!(
            futures::executor::block_on(ticket),
            Err(WindowGeometryError::WindowClosed)
        ));

        let ticket = begin();
        let actual = NativeWindowGeometry {
            outer_position: [-800, 40],
            outer_size: [700, 500],
            inner_position: [-792, 72],
            inner_size: [684, 460],
            scale_factor: 1.25,
            maximized: false,
            fullscreen: false,
            monitor_work_area: None,
        };
        queue
            .take()
            .read(&port.close_signal, Some(&current), || Ok(actual));
        assert_eq!(futures::executor::block_on(ticket).unwrap(), actual);

        use crate::plots::app_geometry::{
            AppFrameGeometry, ContextMenuPosition, ProgrammaticContextPopup,
            ProgrammaticPopupReceipt, ProgrammaticPopupResolution,
        };
        let menu =
            GraphicsReceiverRef::issued(GraphicsReceiverKind::Menu, 1);
        let mut frame = AppFrameGeometry::default();
        frame.record_figure_viewport([
            0.,
            0.,
            actual.inner_size[0] as f32 / 1.25,
            actual.inner_size[1] as f32 / 1.25,
        ]);
        assert!(port
            .app_geometry
            .presented(port.app_geometry.begin(&figure, &scene).unwrap(), frame));
        let begin_popup = || {
            let request = ProgrammaticContextPopup::new(
                figure.clone(),
                scene.clone(),
                menu.clone(),
                ContextMenuPosition::new([800., 23.]).unwrap(),
                Vec::new(),
                Arc::new(AtomicBool::new(true)),
                || true,
            )
            .unwrap();
            let mut ticket = Box::pin(port.present_explicit_context_popup(request));
            assert!(queue.0.lock().unwrap().is_none());
            let mut cx = Context::from_waker(futures::task::noop_waker_ref());
            assert!(ticket.as_mut().poll(&mut cx).is_pending());
            ticket
        };
        drop(begin_popup());
        queue
            .take_popup()
            .dispatch(&port.close_signal, Some(&current), |_| {
                panic!("abandoned explicit menu cannot reach the window")
            });
        let rejected = begin_popup();
        queue
            .take_popup()
            .dispatch(&port.close_signal, Some(&successor), |_| {
                panic!("a successor Figure scene cannot inherit an explicit menu")
            });
        assert!(futures::executor::block_on(rejected).is_err());
        let mut outside = begin_popup();
        queue
            .take_popup()
            .dispatch(&port.close_signal, Some(&current), |request| {
                assert!(matches!(
                    request.resolve(&port.app_geometry),
                    ProgrammaticPopupResolution::OutsideFigure
                ));
                Ok(ProgrammaticPopupReceipt::OutsideFigure)
            });
        assert_eq!(
            futures::executor::block_on(outside.as_mut()).unwrap(),
            ProgrammaticPopupReceipt::OutsideFigure
        );
        assert_eq!(outside.disposition(), FrameDisposition::NotPublished);
    }
}
