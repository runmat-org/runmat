//! Main window management for interactive GUI plotting
//!
//! Provides the main application window with integrated plot viewport
//! and control panels using winit and egui.

/// Configuration for the plot window
#[derive(Debug, Clone)]
pub struct WindowConfig {
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub resizable: bool,
    pub maximized: bool,
    pub vsync: bool,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            title: "RunMat Plot".to_string(),
            width: 1200,
            height: 800,
            resizable: true,
            maximized: false,
            vsync: true,
        }
    }
}

/// Interactive plot window with full WGPU rendering
#[cfg(feature = "gui")]
pub struct PlotWindow<'window> {
    pub window: std::sync::Arc<winit::window::Window>,
    pub event_loop: Option<winit::event_loop::EventLoop<()>>,
    pub plot_renderer: crate::core::PlotRenderer,
    pub plot_overlay: crate::gui::PlotOverlay,
    pub surface: wgpu::Surface<'window>,
    pub depth_texture: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
    pub egui_ctx: egui::Context,
    pub egui_state: egui_winit::State,
    pub egui_renderer: egui_wgpu::Renderer,
    pub config: WindowConfig,
    pub mouse_position: glam::Vec2,
    pub is_mouse_over_plot: bool,
    /// Ensure we render at least one frame even if no input events request a repaint
    pub needs_initial_redraw: bool,
    /// Egui pixels-per-point from the last frame; used to map UI points to physical pixels
    pub pixels_per_point: f32,
    /// Whether left mouse button is currently down
    pub mouse_left_down: bool,
    /// Which subplot axes is currently captured for drag interactions, if any.
    pub active_drag_axes: Option<usize>,
    /// Optional signal that lets external callers request window shutdown.
    pub close_signal: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    pub(super) presentation_count: PresentationCount,
    pub(super) app_geometry: Option<crate::plots::app_geometry::AppGeometrySurface>,
    pub(super) app_geometry_scene: Option<super::frame_command::SelectedFrameScene>,
    pub(super) app_wheel_pointer: Option<[f32; 2]>,
    pub(super) on_app_gesture: Option<super::frame_command::NativeAppGestureSink>,
    pub(super) context_popup: Option<crate::plots::app_geometry::ContextPopupResolver>,
    pub(super) context_opening: Option<crate::plots::app_geometry::ContextPopupOpening>,
    pub(super) context_line: Option<crate::plots::app_geometry::PendingLineContext>,
    pub(super) adapter_flags: wgpu::DownlevelFlags,
    pub(super) native_context_release: Option<super::window_impl::NativeContextRelease>,
    pub(super) native_menu_key: Option<super::window_impl::NativeMenuKey>,
    pub(super) app_editor_bindings: std::sync::Arc<[super::frame_command::NativeAppEditorBinding]>,
    pub(super) app_editors: crate::overlay::app_editor::AppEditors,
    pub(super) app_editor_waker: std::task::Waker,
}

/// Read-only count of frames submitted to the surface for presentation.
/// This is not a GPU completion or display-timing receipt.
#[cfg(feature = "gui")]
#[derive(Clone, Debug, Default)]
pub struct PresentationCount(std::sync::Arc<std::sync::atomic::AtomicU64>);

#[cfg(feature = "gui")]
impl PresentationCount {
    pub fn get(&self) -> u64 {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(super) fn record(&self) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

// The implementation is in window_impl.rs in the same directory

// Stub implementation for non-GUI builds
#[cfg(not(feature = "gui"))]
pub struct PlotWindow;

#[cfg(not(feature = "gui"))]
impl PlotWindow {
    pub async fn new(_config: WindowConfig) -> Result<Self, Box<dyn std::error::Error>> {
        Err("GUI feature not enabled".into())
    }

    pub fn add_test_plot(&mut self) {
        // No-op for non-GUI builds
    }

    pub fn run(self) -> Result<(), Box<dyn std::error::Error>> {
        Err("GUI feature not enabled".into())
    }

    pub fn install_close_signal(&mut self, _signal: std::sync::Arc<std::sync::atomic::AtomicBool>) {
        // No-op for non-GUI builds
    }
}
