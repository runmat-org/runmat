//! Selected-surface renderer for browser and native embedding hosts.
//!
//! This module owns the WGPU surface that backs a `<canvas>` element, or a
//! native layer supplied by an embedding host (Desktop's Figure pane), and
//! exposes a light-weight wrapper around [`PlotRenderer`] so hosts can drive
//! the full RunMat plotting stack, including app controls and their input.

use crate::context::SharedWgpuContext;
use crate::core::plot_renderer::{PlotRenderConfig, PlotRenderer, RenderTarget};
use crate::core::{camera::MouseButton as CameraMouseButton, CameraController, PlotEvent};
use crate::device_loss::{DeviceLoss, LossGate};
use crate::geometry_scene::{
    GeometryScenePickIndex, GeometryScenePickRequest, GeometryScenePickResult,
    GeometryScenePresentation,
};
use crate::plots::menu_bar::MenuKey;
use crate::plots::Figure;
#[cfg(feature = "egui-overlay")]
use crate::styling::PlotThemeConfig;
use log::{debug, warn};
use serde::{Deserialize, Serialize};
use std::rc::{Rc, Weak};
use std::sync::Arc;
use thiserror::Error;
#[cfg(target_arch = "wasm32")]
use web_sys::{HtmlCanvasElement, OffscreenCanvas};

#[cfg(feature = "egui-overlay")]
use crate::overlay::plot_overlay::{OverlayConfig, OverlayMetrics, PlotOverlay};
#[cfg(feature = "egui-overlay")]
use egui_wgpu::ScreenDescriptor;

#[path = "web_input.rs"]
mod input;
pub use input::PlotSurfaceInput;
#[cfg(feature = "egui-overlay")]
#[path = "web_text_input.rs"]
mod text_input;
#[cfg(feature = "egui-overlay")]
pub use text_input::{SelectedAppEditor, SelectedAppEditorReply, SelectedAppEditorRequest};

/// Canvas handle accepted by the web renderer.
#[derive(Clone)]
pub enum WebCanvas {
    #[cfg(target_arch = "wasm32")]
    Html(HtmlCanvasElement),
    #[cfg(target_arch = "wasm32")]
    Offscreen(OffscreenCanvas),
    /// A native layer owned by the embedding host, sized in device pixels.
    Native(Rc<NativeCanvas>),
}

/// A native drawing target supplied by an embedding host. The host keeps
/// the underlying layer or window alive until the surface is detached.
pub struct NativeSurfaceTarget(wgpu::SurfaceTargetUnsafe);

impl NativeSurfaceTarget {
    /// A CAMetalLayer (macOS).
    ///
    /// # Safety
    /// `layer` must be a live `CAMetalLayer` that outlives the surface.
    #[cfg(target_os = "macos")]
    pub unsafe fn core_animation_layer(layer: *mut std::ffi::c_void) -> Self {
        Self(wgpu::SurfaceTargetUnsafe::CoreAnimationLayer(layer))
    }

    /// A child HWND (Windows), such as the Figure pane's native layer window.
    ///
    /// # Safety
    /// `hwnd` must be a live window that outlives the surface.
    #[cfg(target_os = "windows")]
    pub unsafe fn win32_hwnd(hwnd: std::num::NonZeroIsize) -> Self {
        Self::raw(
            wgpu::rwh::RawWindowHandle::Win32(wgpu::rwh::Win32WindowHandle::new(hwnd)),
            wgpu::rwh::RawDisplayHandle::Windows(wgpu::rwh::WindowsDisplayHandle::new()),
        )
    }

    /// A raw window and display (any native platform).
    ///
    /// # Safety
    /// Both handles must stay valid until the surface is detached.
    pub unsafe fn raw(
        window: wgpu::rwh::RawWindowHandle,
        display: wgpu::rwh::RawDisplayHandle,
    ) -> Self {
        Self(wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: display,
            raw_window_handle: window,
        })
    }
}

/// The native canvas: its target and the device-pixel size the host set.
pub struct NativeCanvas {
    target: std::cell::RefCell<Option<NativeSurfaceTarget>>,
    width: std::cell::Cell<u32>,
    height: std::cell::Cell<u32>,
}

impl NativeCanvas {
    pub fn new(target: NativeSurfaceTarget, width: u32, height: u32) -> Rc<Self> {
        Rc::new(Self {
            target: std::cell::RefCell::new(Some(target)),
            width: std::cell::Cell::new(width),
            height: std::cell::Cell::new(height),
        })
    }
}

/// Completion of one actual surface attempt, not browser compositor scanout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WebRenderReceipt {
    Presented,
    DeferredBySurfaceTimeout,
}

/// Same-worker input for the owning app surface. Replay/camera input does not
/// admit menu shortcuts and can never manufacture a MenuKey.
pub enum SelectedAppInput {
    Pointer(PlotEvent),
    Menu(MenuKey),
    /// The Runtime resolves the original focus before forwarding the two
    /// trusted DOM contacts to the selected frame.
    EditorContext {
        focus_generation: u32,
        press: [f32; 2],
        release: [f32; 2],
    },
    /// A trusted Context Menu key on the exact already-focused DOM editor.
    /// Its coordinates must come from acknowledged renderer geometry.
    EditorContextKey {
        focus_generation: u32,
    },
    /// A key press or release from the host's keyboard focus. The focused
    /// edit field receives it; with no focused field, Alt keys become menu
    /// keys ([`MenuKey::Hints`] and [`MenuKey::Mnemonic`]).
    Key {
        /// `KeyboardEvent.key`: "a", "Enter", "ArrowLeft", "Alt", ...
        key: String,
        /// `KeyboardEvent.code`: the physical key, such as "KeyA".
        code: String,
        pressed: bool,
        repeat: bool,
        modifiers: crate::core::interaction::Modifiers,
    },
    /// Typed or pasted characters for the focused edit field.
    Text(String),
    /// An input-method composition step for the focused edit field.
    Ime(AppImeInput),
    /// The host's keyboard focus left the surface. The focused edit field
    /// commits as a blur; an open composition ends first.
    FocusLost,
}

/// One composition step, in the order the host's input method reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppImeInput {
    Start,
    /// The composed text so far and its length in characters.
    Update {
        text: String,
        cursor: usize,
    },
    Commit(String),
    End,
}

#[derive(Default)]
pub struct SelectedAppInputReceipt {
    pub gesture: Option<crate::plots::app_geometry::AppSurfaceGesture>,
    pub context_popup: Option<crate::plots::app_geometry::ContextPopupPresentation>,
}

impl WebCanvas {
    /// The canvas's drawing surface. A native layer gives its target up once.
    pub(crate) fn surface(
        &self,
        instance: &wgpu::Instance,
    ) -> Result<wgpu::Surface<'static>, WebRendererError> {
        match self {
            #[cfg(target_arch = "wasm32")]
            WebCanvas::Html(element) => {
                Ok(instance.create_surface(wgpu::SurfaceTarget::Canvas(element.clone()))?)
            }
            #[cfg(target_arch = "wasm32")]
            WebCanvas::Offscreen(element) => {
                Ok(instance
                    .create_surface(wgpu::SurfaceTarget::OffscreenCanvas(element.clone()))?)
            }
            WebCanvas::Native(native) => {
                let target = native
                    .target
                    .borrow_mut()
                    .take()
                    .ok_or(WebRendererError::CanvasZeroArea)?;
                // SAFETY: `NativeSurfaceTarget`'s constructors require the
                // host to keep the layer or window alive until detach.
                Ok(unsafe { instance.create_surface_unsafe(target.0)? })
            }
        }
    }

    fn width(&self) -> u32 {
        match self {
            #[cfg(target_arch = "wasm32")]
            WebCanvas::Html(canvas) => canvas.width(),
            #[cfg(target_arch = "wasm32")]
            WebCanvas::Offscreen(canvas) => canvas.width(),
            WebCanvas::Native(canvas) => canvas.width.get(),
        }
    }

    fn height(&self) -> u32 {
        match self {
            #[cfg(target_arch = "wasm32")]
            WebCanvas::Html(canvas) => canvas.height(),
            #[cfg(target_arch = "wasm32")]
            WebCanvas::Offscreen(canvas) => canvas.height(),
            WebCanvas::Native(canvas) => canvas.height.get(),
        }
    }

    pub(crate) fn set_width(&self, width: u32) {
        match self {
            #[cfg(target_arch = "wasm32")]
            WebCanvas::Html(canvas) => canvas.set_width(width),
            #[cfg(target_arch = "wasm32")]
            WebCanvas::Offscreen(canvas) => canvas.set_width(width),
            WebCanvas::Native(canvas) => canvas.width.set(width),
        }
    }

    pub(crate) fn set_height(&self, height: u32) {
        match self {
            #[cfg(target_arch = "wasm32")]
            WebCanvas::Html(canvas) => canvas.set_height(height),
            #[cfg(target_arch = "wasm32")]
            WebCanvas::Offscreen(canvas) => canvas.set_height(height),
            WebCanvas::Native(canvas) => canvas.height.set(height),
        }
    }
}

/// The app layers a selected-surface render draws over the Figure scene.
#[derive(Default)]
pub struct SelectedAppScene {
    /// The scene takes context-menu input, so it is an app scene even
    /// without controls.
    pub context_input: bool,
    /// Edit fields whose editors the overlay draws.
    pub editors: Vec<runmat_value::GraphicsReceiverRef>,
    /// Scroll viewports of the Figure's grid layouts.
    pub grid_viewports: Option<crate::plots::app_geometry::GridViewportScene>,
}

/// Configuration for the WebGPU renderer.
#[derive(Debug, Clone)]
pub struct WebRendererOptions {
    /// Preferred surface width; falls back to the canvas dimensions.
    pub width: Option<u32>,
    /// Preferred surface height; falls back to the canvas dimensions.
    pub height: Option<u32>,
    /// Target power preference when selecting an adapter.
    pub power_preference: wgpu::PowerPreference,
    /// Requested present mode if the surface supports it.
    pub present_mode: wgpu::PresentMode,
    /// Requested MSAA sample count.
    pub msaa_samples: u32,
    /// Whether to enable egui overlay composition when the feature is compiled.
    pub enable_overlay: bool,
}

impl Default for WebRendererOptions {
    fn default() -> Self {
        Self {
            width: None,
            height: None,
            power_preference: wgpu::PowerPreference::HighPerformance,
            present_mode: wgpu::PresentMode::AutoNoVsync,
            msaa_samples: 4,
            enable_overlay: false,
        }
    }
}

/// Errors produced while initializing or rendering with the web renderer.
#[derive(Debug, Error)]
pub enum WebRendererError {
    #[error("GPU device access failed: {0}")]
    Access(#[from] runmat_accelerate_api::WgpuAccessError),
    #[error("canvas has zero area; ensure width/height attributes are set")]
    CanvasZeroArea,
    #[error("surface creation failed: {0}")]
    Surface(#[from] wgpu::CreateSurfaceError),
    #[error("no compatible WebGPU adapter was found")]
    AdapterUnavailable,
    #[error("device creation failed: {0}")]
    RequestDevice(#[from] wgpu::RequestDeviceError),
    #[error("plot renderer initialization failed: {0}")]
    PlotInit(String),
    #[error("surface error: {0}")]
    SurfaceFrame(#[from] wgpu::SurfaceError),
    #[error("rendering failed: {0}")]
    Render(String),
    #[error("the WebGPU device was lost: {0}")]
    DeviceLost(String),
}

/// Owns the WGPU instance/surface backing a `<canvas>` so wasm callers can
/// render figures directly from Rust.
pub struct WebRenderer {
    canvas: WebCanvas,
    surface: wgpu::Surface<'static>,
    access: runmat_accelerate_api::WgpuDeviceAccess,
    instance: Arc<wgpu::Instance>,
    device_loss: Rc<std::cell::RefCell<DeviceLoss<LossReplacement>>>,
    #[cfg(target_arch = "wasm32")]
    loss_watch: Option<wasm_bindgen::closure::Closure<dyn FnMut(wasm_bindgen::JsValue)>>,
    #[cfg(feature = "egui-overlay")]
    adapter_flags: wgpu::DownlevelFlags,
    surface_config: wgpu::SurfaceConfiguration,
    plot_renderer: PlotRenderer,
    camera_controller: CameraController,
    render_config: PlotRenderConfig,
    options: WebRendererOptions,
    supported_antialiasing: Vec<crate::core::Antialiasing>,
    msaa_texture: Option<wgpu::Texture>,
    msaa_extent: (u32, u32),
    /// The effective scale: the host's device pixel ratio times
    /// `content_fit`.
    pixels_per_point: f32,
    /// The device pixel ratio the host set.
    host_pixels_per_point: f32,
    /// The declared logical size of the presented app Figure, when it has one.
    app_content_size: Option<(f32, f32)>,
    last_axes_viewports_px: Vec<(u32, u32, u32, u32)>,
    last_pointer_position: glam::Vec2,
    grid_drag_axes: Option<usize>,
    background_policy: BackgroundPolicy,
    has_active_figure: bool,
    selected_figure_frame: Option<SelectedFigureFrame>,
    app_geometry: crate::plots::app_geometry::AppGeometrySurface,
    app_geometry_scene: Option<(
        runmat_value::GraphicsReceiverRef,
        runmat_value::GraphicsSceneLease,
    )>,
    app_geometry_attachment: Weak<()>,
    #[cfg(feature = "egui-overlay")]
    app_grid_viewports: Option<crate::plots::app_geometry::GridViewportScene>,
    #[cfg(feature = "egui-overlay")]
    app_input: bool,
    #[cfg(feature = "egui-overlay")]
    app_menu_key: Option<MenuKey>,
    #[cfg(feature = "egui-overlay")]
    app_interaction_presented: bool,
    #[cfg(feature = "egui-overlay")]
    app_gesture: Option<crate::plots::app_geometry::AppSurfaceGesture>,
    #[cfg(feature = "egui-overlay")]
    context_opening: Option<crate::plots::app_geometry::ContextPopupOpening>,
    #[cfg(feature = "egui-overlay")]
    context_line: Option<crate::plots::app_geometry::PendingLineContext>,
    #[cfg(feature = "egui-overlay")]
    context_line_issued: Option<std::sync::Weak<()>>,
    #[cfg(feature = "egui-overlay")]
    app_editor_receivers: Vec<runmat_value::GraphicsReceiverRef>,
    /// Native text editing in the shared egui editor (native surfaces).
    /// Without it, a focused edit field belongs to the host's DOM editor.
    #[cfg(feature = "egui-overlay")]
    native_editing: Option<text_input::NativeEditing>,
    #[cfg(feature = "egui-overlay")]
    pending_overlay_events: Vec<PlotEvent>,
    #[cfg(feature = "egui-overlay")]
    overlay: Option<WebOverlayState>,
    /// Where each present leaves a GPU copy of its finished frame, once a host
    /// asks for one with [`WebRenderer::keep_presented_frames`].
    presented_frames: Option<PresentedFrameSlot>,
}

/// The latest finished frame of a surface, shared with the host thread that
/// shows a still image while an overlay covers the native surface.
pub type PresentedFrameSlot =
    Arc<std::sync::Mutex<Option<Arc<crate::export::native_surface::PresentedFrame>>>>;

/// A device created after the renderer's device was lost.
type LossReplacement = (runmat_accelerate_api::WgpuDeviceAccess, Arc<wgpu::Adapter>);

struct SelectedFigureFrame {
    owner: Weak<()>,
    receiver: runmat_value::GraphicsReceiverRef,
    scene: runmat_value::GraphicsSceneLease,
    /// A control-free UI Figure accepts passive hover without geometry.
    passive_hover: bool,
}

impl SelectedFigureFrame {
    fn belongs_to(&self, attachment: &Rc<()>) -> bool {
        self.owner.ptr_eq(&Rc::downgrade(attachment))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlotCameraState {
    pub position: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub zoom: f32,
    pub aspect_ratio: f32,
    pub projection: PlotCameraProjection,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum PlotCameraProjection {
    Perspective {
        fov: f32,
        near: f32,
        far: f32,
    },
    Orthographic {
        left: f32,
        right: f32,
        bottom: f32,
        top: f32,
        near: f32,
        far: f32,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlotSurfaceCameraState {
    pub active_axes: usize,
    pub axes: Vec<PlotCameraState>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum WebSurfaceHostAction {
    CreateFeaStudy,
}

#[derive(Debug, Clone, Copy)]
enum BackgroundPolicy {
    ThemeDriven,
    Explicit(glam::Vec4),
}

#[cfg(feature = "egui-overlay")]
struct WebOverlayState {
    egui_ctx: egui::Context,
    egui_renderer: egui_wgpu::Renderer,
    plot_overlay: PlotOverlay,
    wants_pointer_input: bool,
    capture_regions_px: Vec<[f32; 4]>,
    host_actions: Vec<WebSurfaceHostAction>,
    pointer_active: bool,
}

impl WebRenderer {
    /// Initialize the renderer for the provided canvas element.
    pub async fn new(
        canvas: WebCanvas,
        options: WebRendererOptions,
    ) -> Result<Self, WebRendererError> {
        Self::init(canvas, options, None).await
    }

    /// Initialize the renderer using a shared GPU context supplied by the host runtime.
    pub async fn with_shared_context(
        canvas: WebCanvas,
        options: WebRendererOptions,
        context: SharedWgpuContext,
    ) -> Result<Self, WebRendererError> {
        Self::init(canvas, options, Some(context)).await
    }

    async fn init(
        canvas: WebCanvas,
        options: WebRendererOptions,
        shared: Option<SharedWgpuContext>,
    ) -> Result<Self, WebRendererError> {
        let (width, height) = desired_canvas_size(&canvas, options.width, options.height)?;
        let (instance, shared_ctx) = if let Some(ctx) = shared {
            (ctx.instance.clone(), Some(ctx))
        } else {
            (
                Arc::new(crate::wgpu_compat::instance_new(wgpu::InstanceDescriptor {
                    backends: wgpu::Backends::all(),
                    ..Default::default()
                })),
                None,
            )
        };
        let surface = canvas.surface(&instance)?;

        let (access, adapter) = if let Some(ctx) = shared_ctx {
            (ctx.access, ctx.adapter)
        } else {
            let adapter_raw = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: options.power_preference,
                    compatible_surface: Some(&surface),
                    force_fallback_adapter: false,
                })
                .await
                .ok_or(WebRendererError::AdapterUnavailable)?;
            let adapter = Arc::new(adapter_raw);
            let limits = adapter.limits();
            let (device_raw, queue_raw) = adapter
                .request_device(
                    &crate::wgpu_compat::device_descriptor(
                        Some("runmat-plot-web"),
                        wgpu::Features::empty(),
                        limits.clone(),
                    ),
                    None,
                )
                .await?;
            (
                runmat_accelerate_api::WgpuDeviceAccess::new(device_raw, queue_raw),
                adapter,
            )
        };

        let capabilities = surface.get_capabilities(&adapter);
        let format = pick_surface_format(&capabilities.formats);
        // Match the renderer's actual depth attachment format. Adapter-specific
        // format capabilities require the corresponding enabled device feature.
        let device_features = access.with_shared(|emission| emission.device().features())?;
        let format_features = |format: wgpu::TextureFormat| {
            if device_features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES) {
                adapter.get_texture_format_features(format)
            } else {
                format.guaranteed_format_features(device_features)
            }
        };
        let supported_antialiasing: Vec<_> = [
            crate::core::Antialiasing::Off,
            crate::core::Antialiasing::X2,
            crate::core::Antialiasing::X4,
            crate::core::Antialiasing::X8,
        ]
        .into_iter()
        .filter(|mode| {
            mode.supported_by_formats(
                format_features(format),
                format_features(crate::core::renderer::WgpuRenderer::depth_format()),
            )
        })
        .collect();
        let requested = crate::core::Antialiasing::from_samples(options.msaa_samples)
            .map_err(|error| WebRendererError::Render(error.into()))?;
        if !supported_antialiasing.contains(&requested) {
            return Err(WebRendererError::Render(format!(
                "{}x anti-aliasing is unsupported by the active color/depth formats",
                requested.samples()
            )));
        }
        let present_mode = pick_present_mode(&capabilities, options.present_mode);
        let alpha_mode = pick_alpha_mode(&capabilities);

        // Native layers can be read back for the still image a host shows
        // while an overlay covers them (`keep_presented_frames`).
        let usage = if matches!(canvas, WebCanvas::Native(_)) {
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | (capabilities.usages & wgpu::TextureUsages::COPY_SRC)
        } else {
            wgpu::TextureUsages::RENDER_ATTACHMENT
        };
        let surface_config = wgpu::SurfaceConfiguration {
            usage,
            format,
            width,
            height,
            present_mode,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 1,
        };

        access.with_shared(|emission| surface.configure(emission.device(), &surface_config))?;
        let plot_renderer = PlotRenderer::new(access.clone(), surface_config.clone())
            .await
            .map_err(|err| WebRendererError::PlotInit(err.to_string()))?;

        #[cfg(feature = "egui-overlay")]
        let overlay = if options.enable_overlay {
            let egui_ctx = crate::overlay::ui_font::overlay_context();
            let egui_renderer = access.with_shared(|emission| {
                crate::wgpu_compat::egui_renderer_new(
                    emission.device(),
                    surface_config.format,
                    None,
                    1,
                )
            })?;
            Some(WebOverlayState {
                egui_ctx,
                egui_renderer,
                plot_overlay: PlotOverlay::new(),
                wants_pointer_input: false,
                capture_regions_px: Vec::new(),
                host_actions: Vec::new(),
                pointer_active: false,
            })
        } else {
            None
        };

        #[cfg(feature = "egui-overlay")]
        let native_editing =
            matches!(canvas, WebCanvas::Native(_)).then(text_input::NativeEditing::default);
        let mut renderer = Self {
            canvas,
            surface,
            access: access.clone(),
            instance,
            device_loss: Default::default(),
            #[cfg(target_arch = "wasm32")]
            loss_watch: None,
            surface_config,
            plot_renderer,
            camera_controller: CameraController::new(),
            render_config: PlotRenderConfig {
                width,
                height,
                msaa_samples: options.msaa_samples,
                ..Default::default()
            },
            options,
            supported_antialiasing,
            msaa_texture: None,
            msaa_extent: (0, 0),
            pixels_per_point: 1.0,
            host_pixels_per_point: 1.0,
            app_content_size: None,
            last_axes_viewports_px: vec![(0, 0, width.max(1), height.max(1))],
            last_pointer_position: glam::Vec2::ZERO,
            grid_drag_axes: None,
            background_policy: BackgroundPolicy::ThemeDriven,
            has_active_figure: false,
            app_geometry: Default::default(),
            selected_figure_frame: None,
            app_geometry_scene: None,
            app_geometry_attachment: Weak::new(),
            #[cfg(feature = "egui-overlay")]
            app_grid_viewports: None,
            #[cfg(feature = "egui-overlay")]
            app_input: false,
            #[cfg(feature = "egui-overlay")]
            app_menu_key: None,
            #[cfg(feature = "egui-overlay")]
            app_interaction_presented: false,
            #[cfg(feature = "egui-overlay")]
            app_gesture: None,
            #[cfg(feature = "egui-overlay")]
            context_opening: None,
            #[cfg(feature = "egui-overlay")]
            context_line: None,
            #[cfg(feature = "egui-overlay")]
            context_line_issued: None,
            #[cfg(feature = "egui-overlay")]
            adapter_flags: adapter.get_downlevel_capabilities().flags,
            #[cfg(feature = "egui-overlay")]
            app_editor_receivers: Vec::new(),
            #[cfg(feature = "egui-overlay")]
            native_editing,
            #[cfg(feature = "egui-overlay")]
            pending_overlay_events: Vec::new(),
            #[cfg(feature = "egui-overlay")]
            overlay,
            presented_frames: None,
        };
        access.with_shared(|emission| renderer.sync_renderer_config(emission))?;
        renderer.watch_device_loss();
        Ok(renderer)
    }

    /// Follow the `lost` promise of the device configured on this canvas, so
    /// a later present can report the loss and move to a new device instead
    /// of issuing GPU calls on a lost device (which aborts the module).
    #[cfg(not(target_arch = "wasm32"))]
    fn watch_device_loss(&mut self) {
        // A native device reports loss through wgpu's device-lost callback,
        // which the shared context owner already follows.
    }

    #[cfg(target_arch = "wasm32")]
    fn watch_device_loss(&mut self) {
        use wasm_bindgen::{closure::Closure, JsCast, JsValue};
        let context = match &self.canvas {
            WebCanvas::Html(canvas) => canvas.get_context("webgpu"),
            WebCanvas::Offscreen(canvas) => canvas.get_context("webgpu"),
            WebCanvas::Native(_) => return,
        };
        let field = |object: &JsValue, name: &str| {
            js_sys::Reflect::get(object, &JsValue::from_str(name)).ok()
        };
        let lost = context.ok().flatten().and_then(|context| {
            let context = JsValue::from(context);
            let get = field(&context, "getConfiguration")?
                .dyn_into::<js_sys::Function>()
                .ok()?;
            let configuration = get.call0(&context).ok()?;
            let device = field(&configuration, "device")?;
            field(&device, "lost")?.dyn_into::<js_sys::Promise>().ok()
        });
        let Some(lost) = lost else {
            debug!("runmat_plot/web: the canvas exposes no configured device; device loss is not watched");
            self.loss_watch = None;
            return;
        };
        let generation = self.device_loss.borrow().generation();
        let state = Rc::downgrade(&self.device_loss);
        let closure = Closure::<dyn FnMut(JsValue)>::new(move |info: JsValue| {
            let text = |name| {
                js_sys::Reflect::get(&info, &JsValue::from_str(name))
                    .ok()
                    .and_then(|value| value.as_string())
                    .unwrap_or_default()
            };
            let message = format!("reason '{}': {}", text("reason"), text("message"));
            warn!("runmat_plot/web: WebGPU device lost ({message})");
            if let Some(state) = state.upgrade() {
                if let Ok(mut state) = state.try_borrow_mut() {
                    state.mark_lost(generation, message);
                }
            }
        });
        let _ = lost.then(&closure);
        self.loss_watch = Some(closure);
    }

    /// The device access for GPU work, after the device-loss gate. A lost
    /// device yields an error until a new device is ready; the first call
    /// after that moves the renderer onto it.
    fn live_access(&mut self) -> Result<runmat_accelerate_api::WgpuDeviceAccess, WebRendererError> {
        let gate = self.device_loss.borrow_mut().gate();
        match gate {
            LossGate::Live => {}
            LossGate::StartRecreation(message) => {
                self.start_device_recreation();
                return Err(WebRendererError::DeviceLost(format!(
                    "{message}; a new device is being created for the next present"
                )));
            }
            LossGate::Recreating(message) => {
                return Err(WebRendererError::DeviceLost(format!(
                    "{message}; the new device is not ready yet"
                )));
            }
            LossGate::Failed(error) => {
                return Err(WebRendererError::DeviceLost(format!(
                    "creating a new device failed ({error}); the next present tries again"
                )));
            }
            LossGate::Rebuild((access, adapter)) => self.rebuild_on_device(access, adapter)?,
        }
        Ok(self.access.clone())
    }

    fn start_device_recreation(&self) {
        let instance = self.instance.clone();
        let power_preference = self.options.power_preference;
        let state = Rc::downgrade(&self.device_loss);
        let recreate = async move {
            let outcome = async {
                let adapter = instance
                    .request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference,
                        compatible_surface: None,
                        force_fallback_adapter: false,
                    })
                    .await
                    .ok_or_else(|| WebRendererError::AdapterUnavailable.to_string())?;
                let limits = adapter.limits();
                let (device, queue) = adapter
                    .request_device(
                        &crate::wgpu_compat::device_descriptor(
                            Some("runmat-plot-web"),
                            wgpu::Features::empty(),
                            limits,
                        ),
                        None,
                    )
                    .await
                    .map_err(|error| error.to_string())?;
                Ok((
                    runmat_accelerate_api::WgpuDeviceAccess::new(device, queue),
                    Arc::new(adapter),
                ))
            }
            .await;
            if let Err(error) = &outcome {
                warn!("runmat_plot/web: creating a WebGPU device after loss failed: {error}");
            }
            if let Some(state) = state.upgrade() {
                if let Ok(mut state) = state.try_borrow_mut() {
                    state.finish_recreation(outcome);
                }
            }
        };
        #[cfg(target_arch = "wasm32")]
        wasm_bindgen_futures::spawn_local(recreate);
        // A native host owns no browser task queue; the request finishes on
        // the owning thread before the next present.
        #[cfg(not(target_arch = "wasm32"))]
        pollster::block_on(recreate);
    }

    /// Move every GPU object onto a new device: the canvas configuration,
    /// the plot renderer (which reloads its last figure) and the overlay.
    fn rebuild_on_device(
        &mut self,
        access: runmat_accelerate_api::WgpuDeviceAccess,
        adapter: Arc<wgpu::Adapter>,
    ) -> Result<(), WebRendererError> {
        let capabilities = self.surface.get_capabilities(&adapter);
        self.surface_config.format = pick_surface_format(&capabilities.formats);
        // The new device may lack copy support; a frame kept on the old device
        // can neither be read nor reused.
        if !capabilities.usages.contains(wgpu::TextureUsages::COPY_SRC) {
            self.surface_config.usage -= wgpu::TextureUsages::COPY_SRC;
        }
        if let Some(Ok(mut latest)) = self.presented_frames.as_ref().map(|slot| slot.lock()) {
            *latest = None;
        }
        let config = self.surface_config.clone();
        access.with_shared(|emission| {
            self.surface.configure(emission.device(), &config);
            self.plot_renderer.rebind_device(emission, config.clone());
            #[cfg(feature = "egui-overlay")]
            if let Some(overlay) = self.overlay.as_mut() {
                // egui uploads textures incrementally, so a new renderer
                // needs a new context that sends every texture again.
                let egui_ctx = crate::overlay::ui_font::overlay_context();
                overlay.egui_ctx = egui_ctx;
                overlay.plot_overlay = PlotOverlay::new();
                overlay.egui_renderer = crate::wgpu_compat::egui_renderer_new(
                    emission.device(),
                    config.format,
                    None,
                    1,
                );
            }
        })?;
        #[cfg(feature = "egui-overlay")]
        {
            self.adapter_flags = adapter.get_downlevel_capabilities().flags;
        }
        self.access = access.clone();
        access.with_shared(|emission| self.sync_renderer_config(emission))?;
        self.watch_device_loss();
        debug!("runmat_plot/web: renderer moved onto a new WebGPU device");
        Ok(())
    }

    fn pick_axes_index(&self, position: glam::Vec2) -> Option<usize> {
        if self.plot_renderer.figure_has_app_grid_axes() {
            #[cfg(feature = "egui-overlay")]
            if self.has_current_app_viewport() {
                let ppp = self.pixels_per_point.max(0.5);
                return self
                    .app_geometry
                    .grid_axes_at([position.x / ppp, position.y / ppp]);
            }
            return None;
        }
        for (i, (x, y, w, h)) in self.last_axes_viewports_px.iter().enumerate() {
            if !self.plot_renderer.figure_axes_is_live(i) || *w == 0 || *h == 0 {
                continue;
            }
            let x0 = *x as f32;
            let y0 = *y as f32;
            let x1 = (*x + *w) as f32;
            let y1 = (*y + *h) as f32;
            if position.x >= x0 && position.x <= x1 && position.y >= y0 && position.y <= y1 {
                return Some(i);
            }
        }
        Some(
            (0..self.plot_renderer.figure_axes_count())
                .find(|index| self.plot_renderer.figure_axes_is_live(*index))
                .unwrap_or(0),
        )
    }

    fn axes_camera_viewport(&self, index: usize) -> (f32, f32, u32, u32) {
        #[cfg(feature = "egui-overlay")]
        if self.plot_renderer.figure_has_app_grid_axes() {
            if let Some(rect) = self
                .overlay
                .as_ref()
                .and_then(|overlay| overlay.plot_overlay.axes_plot_rects().get(index))
                .filter(|rect| rect.is_positive())
            {
                let ppp = self.pixels_per_point.max(0.5);
                return (
                    (rect.left() * ppp).round(),
                    (rect.top() * ppp).round(),
                    (rect.width() * ppp).round().max(1.0) as u32,
                    (rect.height() * ppp).round().max(1.0) as u32,
                );
            }
        }
        let (x, y, width, height) = self.last_axes_viewports_px.get(index).copied().unwrap_or((
            0,
            0,
            self.render_config.width.max(1),
            self.render_config.height.max(1),
        ));
        (x as f32, y as f32, width, height)
    }

    /// Apply a user interaction event (mouse/keyboard) to the renderer state.
    /// Returns `true` when a re-render is recommended.
    pub fn navigation_options(&self) -> crate::core::NavigationOptions {
        self.camera_controller.navigation_options()
    }

    pub fn set_navigation_options(
        &mut self,
        options: crate::core::NavigationOptions,
    ) -> Result<(), WebRendererError> {
        self.camera_controller
            .set_navigation_options(options)
            .map_err(|error| WebRendererError::Render(error.into()))
    }

    pub fn supported_antialiasing(&self) -> &[crate::core::Antialiasing] {
        &self.supported_antialiasing
    }

    pub fn set_antialiasing(
        &mut self,
        mode: crate::core::Antialiasing,
    ) -> Result<(), WebRendererError> {
        if !self.supported_antialiasing.contains(&mode) {
            return Err(WebRendererError::Render(format!(
                "{}x anti-aliasing is unsupported by the active color/depth formats",
                mode.samples()
            )));
        }
        self.options.msaa_samples = mode.samples();
        self.render_config.msaa_samples = mode.samples();
        self.msaa_texture = None;
        self.msaa_extent = (0, 0);
        Ok(())
    }

    /// Host-classified two-finger scroll. Pinch (Ctrl/Cmd) remains zoom.
    pub fn handle_trackpad_scroll(
        &mut self,
        position: glam::Vec2,
        delta: glam::Vec2,
        mut modifiers: crate::core::interaction::Modifiers,
    ) -> bool {
        if self.camera_controller.navigation_options().trackpad_pan
            && !modifiers.ctrl
            && !modifiers.meta
        {
            modifiers.shift = true;
        }
        self.handle_event(PlotEvent::MouseWheel {
            position,
            delta,
            modifiers,
        })
    }

    pub fn handle_event(&mut self, event: PlotEvent) -> bool {
        #[cfg(feature = "egui-overlay")]
        if let PlotEvent::MouseWheel {
            position,
            delta,
            modifiers,
        } = &event
        {
            if !modifiers.ctrl
                && !modifiers.meta
                && self.camera_controller.active_button.is_none()
                && self.context_opening.is_none()
                && self.overlay.as_ref().is_some_and(|overlay| {
                    !overlay.plot_overlay.app_grid_wheel_is_priority_blocked()
                })
                && self.has_current_app_viewport()
                && self
                    .app_geometry_scene
                    .as_ref()
                    .is_some_and(|(figure, scene)| {
                        let ppp = self.pixels_per_point.max(0.5);
                        let unit =
                            f64::from(crate::core::interaction::OVERLAY_WHEEL_POINTS_PER_LINE);
                        self.app_geometry.queue_grid_wheel(
                            figure,
                            scene,
                            [position.x / ppp, position.y / ppp],
                            [-f64::from(delta.x) * unit, -f64::from(delta.y) * unit],
                        )
                    })
            {
                self.context_line = None;
                self.context_line_issued = None;
                self.last_pointer_position = *position;
                return true;
            }
        }
        #[cfg(feature = "egui-overlay")]
        let overlay_pointer_captured = self
            .overlay
            .as_mut()
            .map(|overlay| update_overlay_pointer_capture(overlay, &event))
            .unwrap_or(false);

        #[cfg(feature = "egui-overlay")]
        if self.overlay.is_some()
            && should_forward_event_to_overlay(
                &event,
                overlay_pointer_captured,
                self.camera_controller.active_button.is_some(),
            )
        {
            self.pending_overlay_events.push(event.clone());
        }
        #[cfg(feature = "egui-overlay")]
        if overlay_pointer_captured && self.camera_controller.active_button.is_none() {
            if let Some(position) = event_position(&event) {
                self.last_pointer_position = position;
            }
            return true;
        }
        match event {
            PlotEvent::MousePress {
                position,
                button,
                modifiers,
            } => {
                #[cfg(target_arch = "wasm32")]
                log::debug!(
                    target: "runmat_plot",
                    "web.handle_event MousePress pos=({:.1},{:.1}) button={:?}",
                    position.x,
                    position.y,
                    button
                );
                if self.plot_renderer.figure_has_app_grid_axes() {
                    self.grid_drag_axes = self.pick_axes_index(position);
                    if self.grid_drag_axes.is_none() {
                        self.last_pointer_position = position;
                        return false;
                    }
                }
                self.camera_controller
                    .mouse_press(position, map_mouse_button(button), modifiers);
                self.last_pointer_position = position;
                true
            }
            PlotEvent::MouseRelease {
                position,
                button,
                modifiers,
            } => {
                #[cfg(target_arch = "wasm32")]
                log::debug!(target: "runmat_plot", "web.handle_event MouseRelease button={:?}", button);
                self.camera_controller
                    .mouse_release(position, map_mouse_button(button), modifiers);
                if self.camera_controller.active_button.is_none() {
                    self.grid_drag_axes = None;
                }
                true
            }
            PlotEvent::MouseMove {
                position,
                delta,
                buttons,
                modifiers,
            } => {
                #[cfg(target_arch = "wasm32")]
                log::debug!(
                    target: "runmat_plot",
                    "web.handle_event MouseMove pos=({:.1},{:.1}) delta=({:.2},{:.2})",
                    position.x,
                    position.y,
                    delta.x,
                    delta.y
                );
                if buttons != 0 && delta.length_squared() > f32::EPSILON {
                    let axes = if self.plot_renderer.figure_has_app_grid_axes() {
                        self.grid_drag_axes
                            .filter(|index| self.plot_renderer.figure_axes_is_live(*index))
                    } else {
                        self.pick_axes_index(position)
                    };
                    let Some(axes_index) = axes else {
                        self.last_pointer_position = position;
                        return false;
                    };
                    let (vx, vy, vw, vh) = self.axes_camera_viewport(axes_index);
                    let viewport = (vw.max(1), vh.max(1));
                    if let Some(cam) = self.plot_renderer.axes_camera_mut(axes_index) {
                        self.camera_controller.mouse_move(
                            glam::Vec2::new(position.x - vx, position.y - vy),
                            delta,
                            viewport,
                            modifiers,
                            cam,
                        );
                    }
                    self.plot_renderer.note_axes_camera_interaction(axes_index);
                }
                self.last_pointer_position = position;
                true
            }
            PlotEvent::MouseWheel {
                position,
                delta,
                modifiers,
            } => {
                #[cfg(target_arch = "wasm32")]
                {
                    let (proj, pos, target) = match self.plot_renderer.camera().projection {
                        crate::core::camera::ProjectionType::Perspective { .. } => (
                            "Perspective",
                            self.plot_renderer.camera().position,
                            self.plot_renderer.camera().target,
                        ),
                        crate::core::camera::ProjectionType::Orthographic { .. } => (
                            "Orthographic",
                            self.plot_renderer.camera().position,
                            self.plot_renderer.camera().target,
                        ),
                    };
                    log::debug!(
                        target: "runmat_plot",
                        "web.handle_event MouseWheel delta={:.3} proj={} cam.pos=({:.2},{:.2},{:.2}) cam.target=({:.2},{:.2},{:.2})",
                        delta,
                        proj,
                        pos.x,
                        pos.y,
                        pos.z,
                        target.x,
                        target.y,
                        target.z
                    );
                }
                let Some(axes_index) = self.pick_axes_index(position) else {
                    self.last_pointer_position = position;
                    return false;
                };
                let (vx, vy, vw, vh) = self.axes_camera_viewport(axes_index);
                if let Some(cam) = self.plot_renderer.axes_camera_mut(axes_index) {
                    let local = glam::Vec2::new(position.x - vx, position.y - vy);
                    self.camera_controller.mouse_wheel(
                        delta,
                        local,
                        (vw.max(1), vh.max(1)),
                        modifiers,
                        cam,
                    );
                }
                self.last_pointer_position = position;
                self.plot_renderer.note_axes_camera_interaction(axes_index);
                true
            }
            PlotEvent::Resize { .. } => true,
            PlotEvent::MouseLeave | PlotEvent::KeyPress { .. } | PlotEvent::KeyRelease { .. } => {
                false
            }
        }
    }

    /// Explicitly resize the underlying surface to the provided dimensions (in
    /// physical pixels). Returns early if the surface already matches the
    /// requested size.
    pub fn resize_surface(&mut self, width: u32, height: u32) -> Result<(), WebRendererError> {
        if width == 0 || height == 0 {
            self.invalidate_app_viewport();
            self.grid_drag_axes = None;
            return Err(WebRendererError::CanvasZeroArea);
        }
        if self.surface_config.width == width && self.surface_config.height == height {
            return Ok(());
        }
        self.invalidate_app_viewport();
        self.grid_drag_axes = None;
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.render_config.width = width;
        self.render_config.height = height;
        self.canvas.set_width(width);
        self.canvas.set_height(height);
        self.msaa_texture = None;
        self.msaa_extent = (0, 0);
        self.apply_pixels_per_point();
        let access = self.live_access()?;
        access.with_shared(|emission| self.reconfigure_surface(emission))??;
        self.render_current_scene()
    }

    /// Update egui scaling (devicePixelRatio) used by the overlay. An app
    /// Figure larger than the surface is scaled down to fit; input maps
    /// through the same scale.
    pub fn set_pixels_per_point(&mut self, pixels_per_point: f32) -> bool {
        if !pixels_per_point.is_finite() || pixels_per_point <= 0.0 {
            return false;
        }
        self.host_pixels_per_point = pixels_per_point;
        self.apply_pixels_per_point()
    }

    /// The share of an app Figure's declared size that fits the surface:
    /// 1 when it fits, less than 1 when the surface is smaller.
    fn content_fit(&self) -> f32 {
        let Some((width, height)) = self.app_content_size else {
            return 1.0;
        };
        let host = self.host_pixels_per_point;
        let fit_width = self.surface_config.width.max(1) as f32 / host / width;
        let fit_height = self.surface_config.height.max(1) as f32 / host / height;
        fit_width.min(fit_height).clamp(0.05, 1.0)
    }

    fn apply_pixels_per_point(&mut self) -> bool {
        let pixels_per_point = self.host_pixels_per_point * self.content_fit();
        if pixels_per_point != self.pixels_per_point {
            self.invalidate_app_viewport();
            self.grid_drag_axes = None;
            self.pixels_per_point = pixels_per_point;
            self.plot_renderer.wgpu_renderer.pixels_per_point = pixels_per_point;
            return true;
        }
        false
    }

    /// Whether focused edit fields edit in this renderer's shared egui
    /// editor. Native surfaces start with it; the browser keeps its DOM
    /// editor unless it opts in.
    #[cfg(feature = "egui-overlay")]
    pub fn edits_text_natively(&self) -> bool {
        self.native_editing.is_some()
    }

    #[cfg(feature = "egui-overlay")]
    pub fn set_native_text_editing(&mut self, enabled: bool) {
        if enabled != self.native_editing.is_some() {
            self.native_editing = enabled.then(text_input::NativeEditing::default);
        }
    }

    /// The live edit fields of the scene the next selected render presents.
    #[cfg(feature = "egui-overlay")]
    pub fn stage_selected_app_editors(&mut self, editors: Vec<SelectedAppEditor>) {
        if let Some(editing) = &mut self.native_editing {
            editing.staged = Some(editors);
        }
    }

    /// Drafts and commits the native editor produced since the last call.
    #[cfg(feature = "egui-overlay")]
    pub fn take_app_editor_requests(&mut self) -> Vec<SelectedAppEditorRequest> {
        self.native_editing
            .as_ref()
            .map(text_input::NativeEditing::take_requests)
            .unwrap_or_default()
    }

    /// Text the focused edit field copied or cut, for the host clipboard.
    #[cfg(feature = "egui-overlay")]
    pub fn take_copied_text(&mut self) -> Option<String> {
        self.native_editing.as_mut()?.copied_text.take()
    }

    /// Drop ownership when the host changes its exact surface attachment.
    pub fn clear_selected_app_geometry(&mut self) {
        self.reset_selected_app_geometry(false, false, false);
    }

    fn reset_selected_app_geometry(
        &mut self,
        continue_figure: bool,
        retain_viewport: bool,
        continue_editor: bool,
    ) {
        self.grid_drag_axes = None;
        self.selected_figure_frame = None;
        if continue_editor {
            // Leave the prepared editor successor in the shared surface.
        } else {
            self.retire_app_viewport(continue_figure, !retain_viewport);
        }
        self.app_geometry_scene = None;
        self.app_geometry_attachment = Weak::new();
        #[cfg(feature = "egui-overlay")]
        {
            self.app_grid_viewports = None;
            if !retain_viewport {
                self.context_opening = None;
            }
            self.context_line = None;
            self.context_line_issued = None;
            self.app_gesture = None;
            self.app_editor_receivers.clear();
            if let Some(editing) = &mut self.native_editing {
                editing.bindings.clear();
                editing.events.clear();
                editing.focus_lost = false;
            }
            self.app_interaction_presented = false;
            self.pending_overlay_events.clear();
            if let Some(overlay) = &mut self.overlay {
                overlay
                    .plot_overlay
                    .dismiss_context_popup(&overlay.egui_ctx);
            }
        }
    }

    fn invalidate_app_viewport(&self) {
        self.retire_app_viewport(true, true);
    }

    fn retire_app_viewport(&self, continue_figure: bool, retire_viewport: bool) {
        #[cfg(feature = "egui-overlay")]
        if let Some((figure, scene)) = self.app_geometry_scene.as_ref().filter(|_| continue_figure)
        {
            self.app_geometry
                .invalidate_grid_reflow(figure, scene, retire_viewport);
            return;
        }
        #[cfg(not(feature = "egui-overlay"))]
        let _ = (continue_figure, retire_viewport);
        self.app_geometry.invalidate();
    }

    pub fn prepare_selected_editor_successor(
        &self,
        original: &crate::plots::app_geometry::AppEditorReceipt,
        successor: &runmat_value::GraphicsSceneLease,
    ) -> Option<crate::plots::app_geometry::AppEditorSceneContinuation> {
        if desired_canvas_size(&self.canvas, self.options.width, self.options.height).ok()
            != Some((self.surface_config.width, self.surface_config.height))
        {
            return None;
        }
        self.app_geometry
            .prepare_editor_successor(original, successor)
    }

    pub fn presented_app_geometry(
        &self,
        receiver: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        slot: u32,
    ) -> Option<crate::plots::app_geometry::AppControlGeometry> {
        if !self.has_current_app_viewport() {
            return None;
        }
        self.app_geometry.read(receiver, scene, slot)
    }

    pub fn presented_grid_axes_geometry(
        &self,
        receiver: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        index: usize,
    ) -> Option<crate::plots::app_geometry::GridAxesGeometry> {
        if !self.has_current_app_viewport() {
            return None;
        }
        self.app_geometry.read_axes_geometry(receiver, scene, index)
    }

    #[cfg(feature = "egui-overlay")]
    #[doc(hidden)]
    pub fn presented_grid_components_in_view(
        &self,
        request: crate::plots::app_geometry::GridViewportRead<'_>,
    ) -> Option<Vec<u8>> {
        if !self.has_current_app_viewport() {
            return None;
        }
        self.app_geometry.read_grid_components_in_view(request)
    }

    pub fn presented_table_position(
        &self,
        receiver: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        id: u32,
    ) -> Option<[f64; 4]> {
        if !self.has_current_app_viewport() {
            return None;
        }
        self.app_geometry.read_table_position(receiver, scene, id)
    }

    pub fn context_popup_readback(
        &self,
        receiver: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        menu: &runmat_value::GraphicsReceiverRef,
    ) -> Option<crate::plots::app_geometry::ContextPopupReadback> {
        if !self.has_current_app_viewport() {
            return None;
        }
        self.app_geometry
            .context_popup_readback(receiver, scene, menu)
    }

    pub fn menu_bar_presentation(
        &self,
        receiver: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        revision: &runmat_value::GraphicsSceneLease,
    ) -> Option<crate::plots::app_geometry::MenuBarPresentation> {
        if !self.has_current_app_viewport() {
            return None;
        }
        self.app_geometry
            .menu_bar_presentation(receiver, scene, revision)
    }

    #[cfg(feature = "egui-overlay")]
    pub fn take_secondary_click(
        &self,
        receiver: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
    ) -> Option<crate::plots::app_geometry::PresentedContextTrigger> {
        if !self.has_current_app_viewport() {
            return None;
        }
        self.app_geometry.take_context_trigger(receiver, scene)
    }

    fn has_current_app_viewport(&self) -> bool {
        let current = desired_canvas_size(&self.canvas, self.options.width, self.options.height)
            .ok()
            == Some((self.surface_config.width, self.surface_config.height));
        if !current {
            // Size changed outside the renderer. Invalidating here also
            // prevents an observed A→B→A resize from reusing A's receipt.
            self.invalidate_app_viewport();
        }
        current
    }

    pub fn matches_surface_size(&self, width: u32, height: u32) -> bool {
        (width, height) == (self.surface_config.width, self.surface_config.height)
    }

    pub fn presented_selected_figure(
        &self,
        attachment: &Rc<()>,
        receiver: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
    ) -> bool {
        self.selected_figure_frame.as_ref().is_some_and(|frame| {
            frame.belongs_to(attachment)
                && frame.receiver.shares_lease(receiver)
                && frame.scene.shares_lease(scene)
        })
    }

    /// Hit-test the exact acknowledged app canvas in backing-store pixels.
    /// The browser owns the focused DOM text input and forwards its edits.
    #[cfg(feature = "egui-overlay")]
    pub fn focus_selected_app_editor(
        &self,
        point: [f32; 2],
    ) -> Option<(crate::plots::app_geometry::AppEditorFocus, [f32; 4])> {
        if desired_canvas_size(&self.canvas, self.options.width, self.options.height).ok()
            != Some((self.surface_config.width, self.surface_config.height))
        {
            self.invalidate_app_viewport();
            return None;
        }
        let (figure, scene) = self.app_geometry_scene.as_ref()?;
        let scale = self.pixels_per_point;
        let (focus, rect) =
            self.app_geometry
                .focus_editor_at(figure, scene, point.map(|v| v / scale))?;
        Some((focus, rect.map(|v| v * scale)))
    }

    #[cfg(feature = "egui-overlay")]
    pub fn owns_selected_editor_focus(
        &self,
        focus: &crate::plots::app_geometry::AppEditorFocus,
    ) -> bool {
        if desired_canvas_size(&self.canvas, self.options.width, self.options.height).ok()
            != Some((self.surface_config.width, self.surface_config.height))
        {
            self.invalidate_app_viewport();
            return false;
        }
        self.app_geometry.owns_editor_focus(focus)
    }

    #[cfg(not(feature = "egui-overlay"))]
    pub fn focus_selected_app_editor(
        &self,
        _: [f32; 2],
    ) -> Option<(crate::plots::app_geometry::AppEditorFocus, [f32; 4])> {
        None
    }

    #[cfg(not(feature = "egui-overlay"))]
    pub fn owns_selected_editor_focus(
        &self,
        _: &crate::plots::app_geometry::AppEditorFocus,
    ) -> bool {
        false
    }

    pub fn owns_selected_app_geometry(
        &self,
        admitted: impl FnOnce(
            &runmat_value::GraphicsReceiverRef,
            &runmat_value::GraphicsSceneLease,
        ) -> bool,
    ) -> bool {
        self.app_geometry_scene
            .as_ref()
            .is_some_and(|(receiver, scene)| admitted(receiver, scene))
    }

    /// Only control geometry grants gestures. Passive hover uses the
    /// acknowledged Figure frame from the original attachment.
    pub fn owns_selected_app_input(
        &self,
        attachment: &Rc<()>,
        event: &SelectedAppInput,
        admitted: impl FnOnce(
            &runmat_value::GraphicsReceiverRef,
            &runmat_value::GraphicsSceneLease,
        ) -> bool,
    ) -> bool {
        let hover = matches!(
            event,
            SelectedAppInput::Pointer(PlotEvent::MouseMove { buttons: 0, .. })
        );
        if self.app_geometry_scene.is_some() {
            // App geometry admits input only from the attachment that
            // presented the current selected frame. A replacement
            // attachment (a new epoch on the same canvas) gets no input,
            // passive hover included, until it has presented its own frame.
            let Some(frame) = self
                .selected_figure_frame
                .as_ref()
                .filter(|frame| frame.belongs_to(attachment))
            else {
                return false;
            };
            // A ui Figure with no controls, tables, menus or context menus
            // has no control geometry: it admits passive hover and the pointer
            // leaving, never a press, drag or key.
            let control_free = frame.passive_hover;
            if control_free
                && !hover
                && !matches!(event, SelectedAppInput::Pointer(PlotEvent::MouseLeave))
            {
                return false;
            }
            return self.owns_selected_app_geometry(admitted);
        }
        hover
            && self.selected_figure_frame.as_ref().is_some_and(|frame| {
                frame.passive_hover
                    && frame.belongs_to(attachment)
                    && admitted(&frame.receiver, &frame.scene)
            })
    }

    /// Redraw the selected scene instead of replaying its numeric Figure.
    /// Geometry can still be pending; a theme redraw does not grant input.
    pub fn keeps_selected_figure_on_redraw(
        &self,
        admitted: impl Fn(&runmat_value::GraphicsReceiverRef, &runmat_value::GraphicsSceneLease) -> bool,
    ) -> bool {
        self.owns_selected_app_geometry(&admitted)
            || self.selected_figure_frame.as_ref().is_some_and(|frame| {
                frame.owner.upgrade().is_some() && admitted(&frame.receiver, &frame.scene)
            })
    }

    /// Only an attachment's explicit same-worker input call uses this route.
    /// Camera and replay input never return an app control gesture.
    #[cfg(feature = "egui-overlay")]
    pub fn render_selected_app_input(
        &mut self,
        event: SelectedAppInput,
    ) -> Result<Option<crate::plots::app_geometry::AppSurfaceGesture>, WebRendererError> {
        self.render_selected_app_input_with_popup(event, None, None)
            .map(|receipt| receipt.gesture)
    }

    #[cfg(feature = "egui-overlay")]
    pub fn render_selected_app_input_with_popup(
        &mut self,
        event: SelectedAppInput,
        resolve_popup: Option<&crate::plots::app_geometry::ScopedContextPopupResolver<'_>>,
        editor: Option<&crate::plots::app_geometry::AppEditorReceipt>,
    ) -> Result<SelectedAppInputReceipt, WebRendererError> {
        let event = match &self.native_editing {
            Some(editing) => editing.route_key(event),
            None => event,
        };
        let keyboard = matches!(
            &event,
            SelectedAppInput::Key { .. }
                | SelectedAppInput::Text(_)
                | SelectedAppInput::Ime(_)
                | SelectedAppInput::FocusLost
        );
        if keyboard && self.native_editing.is_none() {
            // The DOM editor owns keyboard input on this surface.
            return Ok(SelectedAppInputReceipt::default());
        }
        let overlay = self.overlay.as_ref().ok_or_else(|| {
            WebRendererError::Render("the selected surface has no interactive app overlay".into())
        })?;
        let focused_context = matches!(&event, SelectedAppInput::Menu(MenuKey::OpenContext));
        let editor_key = matches!(&event, SelectedAppInput::EditorContextKey { .. });
        let editor_context = editor_key || matches!(&event, SelectedAppInput::EditorContext { .. });
        if editor_context
            && (resolve_popup.is_none()
                || editor.is_none()
                || overlay.plot_overlay.has_context_popup()
                || self.context_opening.is_some())
        {
            return Ok(SelectedAppInputReceipt::default());
        }
        if focused_context
            && (resolve_popup.is_none()
                || overlay.plot_overlay.has_context_popup()
                || self.context_opening.is_some()
                || !self
                    .app_geometry_scene
                    .as_ref()
                    .is_some_and(|(figure, scene)| {
                        self.app_geometry
                            .focused_context_presentation(figure, scene)
                            .is_some_and(|presented| presented.admits(figure, scene))
                    }))
        {
            return Ok(SelectedAppInputReceipt::default());
        }
        if matches!(&event, SelectedAppInput::Menu(key) if !matches!(key, MenuKey::Dismiss | MenuKey::OpenContext))
            && (overlay.plot_overlay.has_context_popup()
                || overlay
                    .plot_overlay
                    .has_non_menu_keyboard_focus(&overlay.egui_ctx))
        {
            return Ok(SelectedAppInputReceipt::default());
        }
        self.context_opening = None;
        self.context_line = None;
        self.context_line_issued = None;
        if matches!(&event, SelectedAppInput::Pointer(PlotEvent::MouseLeave)) {
            // Cancel the original gesture, rather than treating DOM pointer
            // cancellation as a synthetic button release on the app scene.
            if let Some((figure, scene)) = &self.app_geometry_scene {
                self.app_geometry
                    .invalidate_grid_pointer_frame(figure, scene);
            } else {
                self.app_geometry.invalidate();
            }
            self.app_interaction_presented = false;
            if let Some(overlay) = &mut self.overlay {
                overlay.pointer_active = false;
            }
        }
        self.app_input = true;
        self.app_gesture = None;
        // A raw/replay event may not prime the selected host gesture.
        self.pending_overlay_events.clear();
        let access = self.live_access()?;
        let mut context_presentation = None;
        let render = |emission: &runmat_accelerate_api::WgpuEmission<'_>| {
            if self.app_geometry_scene.is_some() && !self.app_interaction_presented {
                let frame = self.render_current_scene_with_emission(emission)?;
                if frame != WebRenderReceipt::Presented {
                    return Ok(frame);
                }
            }
            let was_open = self
                .overlay
                .as_ref()
                .is_some_and(|overlay| overlay.plot_overlay.has_context_popup());
            match event {
                SelectedAppInput::Pointer(event) => {
                    let _ = self.handle_event(event);
                }
                SelectedAppInput::EditorContext { press, release, .. } => {
                    use crate::core::interaction::{Modifiers, MouseButton};
                    // The focus owner already authenticated a completed
                    // contact pair. Deliver only overlay input, never pan.
                    self.pending_overlay_events.push(PlotEvent::MousePress {
                        position: glam::Vec2::from_array(press),
                        button: MouseButton::Right,
                        modifiers: Modifiers::default(),
                    });
                    self.pending_overlay_events.push(PlotEvent::MouseRelease {
                        position: glam::Vec2::from_array(release),
                        button: MouseButton::Right,
                        modifiers: Modifiers::default(),
                    });
                }
                SelectedAppInput::EditorContextKey { .. } => {}
                event @ (SelectedAppInput::Key { .. }
                | SelectedAppInput::Text(_)
                | SelectedAppInput::Ime(_)
                | SelectedAppInput::FocusLost) => {
                    if let Some(editing) = &mut self.native_editing {
                        editing.push_input(event);
                    }
                }
                SelectedAppInput::Menu(key) => {
                    self.app_menu_key = Some(key);
                    if key == MenuKey::Dismiss {
                        if let Some(overlay) = self.overlay.as_mut() {
                            overlay
                                .plot_overlay
                                .dismiss_context_popup(&overlay.egui_ctx);
                        }
                    }
                }
            }
            let receipt =
                self.render_current_scene_with_input_sample(emission, resolve_popup.is_some())?;
            if receipt != WebRenderReceipt::Presented {
                return Ok(receipt);
            }
            if self
                .native_editing
                .as_mut()
                .is_some_and(|editing| std::mem::take(&mut editing.redraw))
            {
                // The editor changed focus or its shown text after the frame
                // (focus arriving on a numeric field shows its value). Paint
                // that once; the repaint carries no input.
                let gesture = self.app_gesture.take();
                let repaint = self.render_current_scene_with_emission(emission)?;
                if gesture.is_some() {
                    self.app_gesture = gesture;
                }
                if repaint != WebRenderReceipt::Presented {
                    return Ok(repaint);
                }
            }
            if self.context_line.is_some() {
                // A second paint would retire the exact frame that owns the
                // pending GPU observation. Settlement will request repaint.
                return Ok(receipt);
            }
            let popup = resolve_popup
                .zip(self.app_geometry_scene.as_ref())
                .and_then(|(resolve, (figure, scene))| {
                    let trigger = if focused_context {
                        self.app_geometry.take_context_trigger(figure, scene)
                    } else if editor_key {
                        self.app_geometry.editor_context_from_focus(editor?)
                    } else {
                        self.take_secondary_click(figure, scene)
                    }?;
                    resolve(trigger)
                });
            let overlay = self
                .overlay
                .as_mut()
                .expect("selected app renderer has an overlay");
            let opened = match popup {
                Some(crate::plots::app_geometry::ContextPopupRequest::Ready(popup)) => {
                    let proof = popup.presentation();
                    let opened = overlay.plot_overlay.mount_context_popup(
                        &overlay.egui_ctx,
                        &self.app_geometry,
                        popup,
                    );
                    context_presentation = opened.then_some(proof);
                    opened
                }
                Some(crate::plots::app_geometry::ContextPopupRequest::Opening(opening)) => {
                    overlay
                        .plot_overlay
                        .dismiss_context_popup(&overlay.egui_ctx);
                    self.context_opening = Some(opening);
                    false
                }
                None => false,
            };
            if opened || (was_open && !overlay.plot_overlay.has_context_popup()) {
                // The first present consumed the raw event. The following
                // frame paints/dismisses the popup without replaying it.
                let gesture = self.app_gesture.take();
                let mut repaint = self.render_current_scene_with_emission(emission);
                if editor_context
                    && matches!(&repaint, Ok(WebRenderReceipt::Presented))
                    && context_presentation
                        .as_ref()
                        .is_some_and(|receipt| !self.app_geometry.did_present_popup(receipt))
                {
                    // The first egui frame can size the popup without
                    // painting it. Never give up the DOM layer on a size pass.
                    repaint = self.render_current_scene_with_emission(emission);
                }
                if editor_context
                    && context_presentation
                        .as_ref()
                        .is_some_and(|receipt| !self.app_geometry.did_present_popup(receipt))
                {
                    if let Some(overlay) = self.overlay.as_mut() {
                        overlay
                            .plot_overlay
                            .dismiss_context_popup(&overlay.egui_ctx);
                    }
                }
                if let Some(gesture) = gesture {
                    // This is only a repaint. It cannot replace the already
                    // presented leaf or require its input to be repeated.
                    self.app_gesture = Some(gesture);
                    Ok(receipt)
                } else {
                    repaint
                }
            } else {
                Ok(receipt)
            }
        };
        let result = if access.session_allows_device_access() {
            access.with_shared(render)
        } else {
            access.with_selected_web_surface_render(render)
        };
        self.app_input = false;
        self.app_menu_key = None;
        match result
            .map_err(WebRendererError::from)
            .and_then(|receipt| receipt)
        {
            Ok(WebRenderReceipt::Presented) => Ok(SelectedAppInputReceipt {
                gesture: self.app_gesture.take(),
                context_popup: context_presentation
                    .filter(|proof| self.app_geometry.did_present_popup(proof)),
            }),
            Ok(_) => {
                self.app_gesture = None;
                self.context_opening = None;
                self.context_line = None;
                Err(WebRendererError::Render(
                    "selected app input had no frame presentation receipt".into(),
                ))
            }
            Err(error) => {
                self.app_gesture = None;
                self.context_opening = None;
                self.context_line = None;
                Err(error)
            }
        }
    }

    /// The selected Runtime drives its existing callback queue before
    /// settling the opening. Drawing never replays the right-click.
    pub fn has_pending_context_opening(&self) -> bool {
        #[cfg(feature = "egui-overlay")]
        return self.context_opening.is_some();
        #[cfg(not(feature = "egui-overlay"))]
        false
    }

    pub fn take_context_opening_handle(
        &mut self,
    ) -> Option<crate::plots::app_geometry::ContextPopupOpeningHandle> {
        #[cfg(feature = "egui-overlay")]
        return self.context_opening.as_mut()?.take_browser_handle();
        #[cfg(not(feature = "egui-overlay"))]
        None
    }

    pub fn take_context_line_handle(
        &mut self,
    ) -> Option<crate::plots::app_geometry::ContextLinePickingHandle> {
        #[cfg(feature = "egui-overlay")]
        {
            let (identity, handle) = self.context_line.take()?.into_browser_handle();
            self.context_line_issued = Some(identity);
            Some(handle)
        }
        #[cfg(not(feature = "egui-overlay"))]
        {
            None
        }
    }

    pub fn poll_context_line(
        &mut self,
        handle: &crate::plots::app_geometry::ContextLinePickingHandle,
        accepted: bool,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<crate::plots::app_geometry::PresentedContextTrigger>> {
        use std::task::Poll;
        #[cfg(feature = "egui-overlay")]
        {
            if !self
                .context_line_issued
                .as_ref()
                .is_some_and(|identity| handle.belongs_to(identity))
            {
                return Poll::Ready(None);
            }
            if !accepted || !self.has_current_app_viewport() {
                self.context_line_issued = None;
                handle.retire();
                return Poll::Ready(None);
            }
            let Poll::Ready(request) = handle.poll(cx) else {
                return Poll::Pending;
            };
            self.context_line_issued = None;
            Poll::Ready(request)
        }
        #[cfg(not(feature = "egui-overlay"))]
        {
            let _ = (handle, accepted, cx);
            Poll::Ready(None)
        }
    }

    /// Settle against a fresh selected render admission; a GPU map/decode
    /// and subsequent presentation never share a one-shot device permit.
    pub fn settle_context_line(
        &mut self,
        request: crate::plots::app_geometry::ContextPopupRequest,
    ) -> Result<crate::plots::app_geometry::ContextLinePickingResult, WebRendererError> {
        use crate::plots::app_geometry::ContextLinePickingResult as ResultKind;
        #[cfg(feature = "egui-overlay")]
        {
            match request {
                crate::plots::app_geometry::ContextPopupRequest::Ready(popup) => self
                    .paint_selected_context_popup(popup)
                    .map(|popup| ResultKind::Settled(popup.is_some())),
                crate::plots::app_geometry::ContextPopupRequest::Opening(opening) => {
                    self.context_opening = Some(opening);
                    Ok(self
                        .take_context_opening_handle()
                        .map_or(ResultKind::Settled(false), ResultKind::Opening))
                }
            }
        }
        #[cfg(not(feature = "egui-overlay"))]
        {
            let _ = request;
            Ok(ResultKind::Settled(false))
        }
    }

    pub fn poll_context_opening(
        &mut self,
        handle: &crate::plots::app_geometry::ContextPopupOpeningHandle,
        accepted: bool,
        cx: &mut std::task::Context<'_>,
    ) -> Result<
        std::task::Poll<Option<crate::plots::app_geometry::ContextPopupPresentation>>,
        WebRendererError,
    > {
        #[cfg(feature = "egui-overlay")]
        {
            use std::task::Poll;
            if !self
                .context_opening
                .as_ref()
                .is_some_and(|opening| opening.owns_browser_handle(handle))
            {
                return Ok(Poll::Ready(None));
            }
            if !accepted || !self.has_current_app_viewport() {
                self.context_opening = None;
                return Ok(Poll::Ready(None));
            }
            let opening = self
                .context_opening
                .as_mut()
                .expect("validated original opening");
            let Poll::Ready(popup) = opening.poll(&self.app_geometry, cx) else {
                return Ok(Poll::Pending);
            };
            self.context_opening = None;
            match popup {
                Some(popup) => self.paint_selected_context_popup(popup).map(Poll::Ready),
                None => Ok(Poll::Ready(None)),
            }
        }
        #[cfg(not(feature = "egui-overlay"))]
        {
            let _ = (handle, accepted, cx);
            Ok(std::task::Poll::Ready(None))
        }
    }

    #[cfg(feature = "egui-overlay")]
    fn paint_selected_context_popup(
        &mut self,
        popup: crate::plots::app_geometry::ContextPopup,
    ) -> Result<Option<crate::plots::app_geometry::ContextPopupPresentation>, WebRendererError>
    {
        let proof = popup.presentation();
        let Some(overlay) = self.overlay.as_mut() else {
            return Ok(None);
        };
        if !overlay
            .plot_overlay
            .mount_context_popup(&overlay.egui_ctx, &self.app_geometry, popup)
        {
            return Ok(None);
        }
        let access = self.live_access()?;
        let render = |emission: &runmat_accelerate_api::WgpuEmission<'_>| {
            for _ in 0..2 {
                if self.render_current_scene_with_emission(emission)? != WebRenderReceipt::Presented
                {
                    return Ok(false);
                }
                if self.app_geometry.did_present_popup(&proof)
                    && self
                        .overlay
                        .as_ref()
                        .is_some_and(|overlay| overlay.plot_overlay.context_popup_is_current())
                {
                    return Ok(true);
                }
            }
            // egui may size a new popup before it draws it. A surface
            // presentation alone cannot acknowledge the popup's pixels.
            Ok(false)
        };
        let receipt = if access.session_allows_device_access() {
            access.with_shared(render)
        } else {
            access.with_selected_web_surface_render(render)
        }
        .map_err(WebRendererError::from)
        .and_then(|receipt| receipt);
        if !matches!(receipt, Ok(true)) {
            if let Some(overlay) = &mut self.overlay {
                overlay
                    .plot_overlay
                    .dismiss_context_popup(&overlay.egui_ctx);
            }
        }
        receipt.map(|visible| visible.then_some(proof))
    }

    /// The selected Runtime issues this request explicitly. It never enters
    /// the opening callback resolver or borrows an unrelated click/focus.
    #[cfg(feature = "egui-overlay")]
    pub fn present_explicit_context_popup(
        &mut self,
        request: crate::plots::app_geometry::ProgrammaticContextPopup,
    ) -> Result<crate::plots::app_geometry::ProgrammaticPopupReceipt, WebRendererError> {
        use crate::plots::app_geometry::{
            ProgrammaticPopupReceipt as Receipt, ProgrammaticPopupResolution as Resolved,
        };
        if !self.has_current_app_viewport() {
            return Ok(Receipt::Unavailable);
        }
        match request.resolve(&self.app_geometry) {
            Resolved::Prepared(popup) => {
                self.context_opening = None;
                self.paint_selected_context_popup(popup).map(|painted| {
                    if painted.is_some() {
                        Receipt::Presented
                    } else {
                        Receipt::Unavailable
                    }
                })
            }
            Resolved::Withdraw(posted) => {
                let Some(overlay) = &mut self.overlay else {
                    return Ok(Receipt::Unavailable);
                };
                if !overlay
                    .plot_overlay
                    .withdraw_context_popup(&overlay.egui_ctx, &posted)
                {
                    return Ok(Receipt::Unavailable);
                }
                let access = self.live_access()?;
                let redraw = |emission: &runmat_accelerate_api::WgpuEmission<'_>| {
                    if self.render_current_scene_with_emission(emission)?
                        == WebRenderReceipt::Presented
                        && self.has_current_app_viewport()
                        && self.app_geometry.did_withdraw_popup(&posted)
                    {
                        Ok(Receipt::Withdrawn)
                    } else {
                        Ok(Receipt::Unavailable)
                    }
                };
                if access.session_allows_device_access() {
                    access.with_shared(redraw)
                } else {
                    access.with_selected_web_surface_render(redraw)
                }
                .map_err(WebRendererError::from)
                .and_then(|receipt| receipt)
            }
            Resolved::OutsideFigure => Ok(Receipt::OutsideFigure),
            Resolved::NoVisibleItems => Ok(Receipt::NoVisibleItems),
            Resolved::Retired => Ok(Receipt::Unavailable),
        }
    }

    #[cfg(not(feature = "egui-overlay"))]
    pub fn present_explicit_context_popup(
        &mut self,
        _request: crate::plots::app_geometry::ProgrammaticContextPopup,
    ) -> Result<crate::plots::app_geometry::ProgrammaticPopupReceipt, WebRendererError> {
        Ok(crate::plots::app_geometry::ProgrammaticPopupReceipt::Unavailable)
    }

    #[cfg(feature = "egui-overlay")]
    #[doc(hidden)]
    pub fn present_grid_scroll(
        &mut self,
        request: crate::plots::app_geometry::GridScrollRequest,
    ) -> Result<bool, WebRendererError> {
        if self.overlay.is_none()
            || !self.has_current_app_viewport()
            || !self
                .app_geometry_scene
                .as_ref()
                .is_some_and(|(figure, scene)| {
                    figure.shares_lease(request.figure()) && scene.shares_lease(request.scene())
                })
            || !self.app_geometry.queue_programmatic_grid_scroll(&request)
        {
            return Ok(false);
        }
        let access = self.live_access()?;
        let redraw = |emission: &runmat_accelerate_api::WgpuEmission<'_>| {
            Ok(
                self.render_current_scene_with_emission(emission)? == WebRenderReceipt::Presented
                    && self.has_current_app_viewport()
                    && self
                        .app_geometry
                        .did_present_programmatic_grid_scroll(&request),
            )
        };
        if access.session_allows_device_access() {
            access.with_shared(redraw)
        } else {
            access.with_selected_web_surface_render(redraw)
        }
        .map_err(WebRendererError::from)?
    }

    #[cfg(not(feature = "egui-overlay"))]
    pub fn render_selected_app_input(
        &mut self,
        _: SelectedAppInput,
    ) -> Result<Option<crate::plots::app_geometry::AppSurfaceGesture>, WebRendererError> {
        Err(WebRendererError::Render(
            "this web renderer has no interactive app overlay".into(),
        ))
    }

    #[cfg(not(feature = "egui-overlay"))]
    pub fn render_selected_app_input_with_popup(
        &mut self,
        event: SelectedAppInput,
        _: Option<&crate::plots::app_geometry::ScopedContextPopupResolver<'_>>,
        _: Option<&crate::plots::app_geometry::AppEditorReceipt>,
    ) -> Result<SelectedAppInputReceipt, WebRendererError> {
        self.render_selected_app_input(event)
            .map(|gesture| SelectedAppInputReceipt {
                gesture,
                context_popup: None,
            })
    }

    /// The host palette this surface paints with (before a Figure's own
    /// ThemeMode applies).
    pub fn theme_config(&self) -> &PlotThemeConfig {
        self.plot_renderer.host_theme()
    }

    /// From now on every present leaves a GPU copy of its finished frame in the
    /// returned slot, for a host that must show the surface as a still image
    /// (an HTML overlay above a native layer). Reading it does not rerender, so
    /// app controls, text and plots match the screen exactly. Returns `None`
    /// when this surface cannot be read back (a browser canvas, or a native
    /// surface without copy support).
    pub fn keep_presented_frames(&mut self) -> Option<PresentedFrameSlot> {
        if !self
            .surface_config
            .usage
            .contains(wgpu::TextureUsages::COPY_SRC)
        {
            return None;
        }
        Some(Arc::clone(self.presented_frames.get_or_insert_with(|| {
            Arc::new(std::sync::Mutex::new(None))
        })))
    }

    fn retain_presented_frame(
        &mut self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
        source: &wgpu::Texture,
    ) {
        let Some(slot) = self.presented_frames.as_ref() else {
            return;
        };
        if !self
            .surface_config
            .usage
            .contains(wgpu::TextureUsages::COPY_SRC)
        {
            return;
        }
        let Ok(mut latest) = slot.lock() else {
            return;
        };
        *latest = Some(crate::export::native_surface::PresentedFrame::copy_from(
            &self.access,
            emission,
            source,
            latest.take(),
        ));
    }

    pub fn set_theme_config(&mut self, theme: PlotThemeConfig) {
        self.plot_renderer.set_theme(theme);
        self.apply_background_policy();
    }

    /// Render a [`Figure`] directly into the canvas.
    pub fn render_figure(&mut self, figure: Figure) -> Result<(), WebRendererError> {
        self.render_figure_with_receipt(figure).map(|_| ())
    }

    pub fn render_figure_with_receipt(
        &mut self,
        figure: Figure,
    ) -> Result<WebRenderReceipt, WebRendererError> {
        let access = self.live_access()?;
        access.with_shared(|emission| {
            self.prepare_figure(emission, figure, false, false, false);
            self.render_current_scene_with_emission(emission)
        })?
    }

    fn prepare_figure(
        &mut self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
        figure: Figure,
        continue_figure: bool,
        retain_viewport: bool,
        continue_editor: bool,
    ) {
        self.reset_selected_app_geometry(continue_figure, retain_viewport, continue_editor);
        self.app_content_size = (figure.kind() == crate::plots::figure::FigureKind::Ui
            && figure.position_explicit
            && figure.position[2] > 0.0
            && figure.position[3] > 0.0)
            .then(|| (figure.position[2] as f32, figure.position[3] as f32));
        self.apply_pixels_per_point();
        let bg = figure.background_color;
        self.background_policy = if is_default_figure_bg(bg) {
            BackgroundPolicy::ThemeDriven
        } else {
            BackgroundPolicy::Explicit(bg)
        };
        self.has_active_figure = true;
        self.plot_renderer.set_figure(emission, figure);
        self.apply_background_policy();
    }

    pub fn web_surface_device_identity(
        &self,
    ) -> runmat_accelerate_api::WgpuWebSurfaceDeviceIdentity {
        self.access.web_surface_device_identity()
    }

    /// The owning Runtime supplies the exact retained figure (or a clear)
    /// under its validated attachment. The render-only route accepts no
    /// resident source, even if the renderer shares a compute device.
    pub fn render_selected_scene_with_receipt(
        &mut self,
        figure: Option<&Figure>,
        attachment: &Rc<()>,
        receiver: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        context_input: bool,
        started: impl FnOnce(),
    ) -> Result<WebRenderReceipt, WebRendererError> {
        self.render_selected_scene_with_app_controls(
            figure,
            attachment,
            receiver,
            scene,
            SelectedAppScene {
                context_input,
                ..SelectedAppScene::default()
            },
            started,
        )
    }

    #[doc(hidden)]
    pub fn render_selected_scene_with_app_controls(
        &mut self,
        figure: Option<&Figure>,
        attachment: &Rc<()>,
        receiver: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        app: SelectedAppScene,
        started: impl FnOnce(),
    ) -> Result<WebRenderReceipt, WebRendererError> {
        let SelectedAppScene {
            context_input,
            editors,
            grid_viewports,
        } = app;
        #[cfg(not(feature = "egui-overlay"))]
        if !editors.is_empty() || grid_viewports.is_some() {
            return Err(WebRendererError::Render(
                "app editors and scrollable grids require the selected canvas overlay".into(),
            ));
        }
        use crate::plots::figure::PlotElement;
        let access = self.live_access()?;
        let normally_selected = access.session_allows_device_access();
        if !normally_selected
            && figure.is_some_and(|figure| {
                figure.geometry_source().is_some()
                    || !figure.plots().all(|plot| {
                        matches!(plot, PlotElement::Line(line) if line.is_host_render_source())
                    })
            })
        {
            return Err(WebRendererError::Render(
                "render-only selected presentation requires an empty or host line Figure".into(),
            ));
        }
        let figure = figure.cloned();
        let visible = figure.is_some();
        let render = |emission: &runmat_accelerate_api::WgpuEmission<'_>| {
            started();
            let passive = if let Some(figure) = figure {
                let has_app_controls = !figure.app_control_frames().is_empty();
                let has_app_scene = figure.kind() == crate::plots::figure::FigureKind::Ui
                    || !figure.app_control_frames().is_empty()
                    || figure.app_menu_bar().is_some()
                    || context_input;
                let continues_figure = has_app_scene
                    && self
                        .app_geometry_attachment
                        .ptr_eq(&Rc::downgrade(attachment))
                    && self
                        .app_geometry_scene
                        .as_ref()
                        .is_some_and(|(old, _)| old.shares_lease(receiver));
                let retain_viewport = continues_figure && self.has_pending_context_opening();
                let continue_editor = continues_figure
                    && has_app_controls
                    && self.app_geometry.preserves_editor_on(receiver, scene);
                // A ui Figure without controls, tables, menus or context
                // input admits only passive hover.
                // A UIAxes with a ButtonDownFcn takes presses, so it is input
                // too; a UIAxes without one is display only.
                let has_pressable_axes = (0..figure.axes_count()).any(|index| {
                    figure.axes_metadata(index).is_some_and(|meta| {
                        meta.presentation == crate::plots::figure::AxesPresentation::Ui
                            && meta.takes_presses
                    })
                });
                let passive = !has_app_controls
                    && !has_pressable_axes
                    && figure.ui_tables().is_empty()
                    && figure.app_menu_bar().is_none()
                    && !context_input
                    && figure.kind() == crate::plots::figure::FigureKind::Ui;
                self.prepare_figure(
                    emission,
                    figure,
                    continues_figure,
                    retain_viewport,
                    continue_editor,
                );
                if has_app_scene {
                    self.app_geometry_scene = Some((receiver.clone(), scene.clone()));
                    self.app_geometry_attachment = Rc::downgrade(attachment);
                    #[cfg(feature = "egui-overlay")]
                    {
                        self.app_grid_viewports =
                            grid_viewports.filter(|viewports| viewports.admits(receiver, scene));
                        self.app_editor_receivers = editors;
                        if let Some(editing) = &mut self.native_editing {
                            if let Some(staged) = editing.staged.take() {
                                editing.set_editors(staged);
                            }
                        }
                    }
                }
                passive
            } else {
                self.prepare_clear(emission);
                false
            };
            let receipt = self.render_current_scene_with_emission(emission)?;
            if visible && receipt == WebRenderReceipt::Presented {
                self.selected_figure_frame = Some(SelectedFigureFrame {
                    owner: Rc::downgrade(attachment),
                    receiver: receiver.clone(),
                    scene: scene.clone(),
                    passive_hover: passive,
                });
            }
            Ok(receipt)
        };
        if normally_selected {
            access.with_shared(render)?
        } else {
            access.with_selected_web_surface_render(render)?
        }
    }

    /// Render a chunked geometry scene directly into the canvas.
    pub fn render_geometry_scene(
        &mut self,
        scene: impl Into<std::sync::Arc<crate::GeometryScene>>,
    ) -> Result<(), WebRendererError> {
        self.render_geometry_scene_with_presentation(scene, None)
    }

    pub fn render_geometry_scene_with_presentation(
        &mut self,
        scene: impl Into<std::sync::Arc<crate::GeometryScene>>,
        presentation: Option<GeometryScenePresentation>,
    ) -> Result<(), WebRendererError> {
        self.clear_selected_app_geometry();
        self.background_policy = BackgroundPolicy::ThemeDriven;
        self.has_active_figure = true;
        if let Some(presentation) = presentation {
            self.plot_renderer
                .set_geometry_scene_with_presentation(scene, presentation);
        } else {
            self.plot_renderer.set_geometry_scene(scene);
        }
        self.apply_background_policy();
        self.render_current_scene()
    }

    pub fn set_presence(
        &mut self,
        frame: crate::collaboration::PresenceFrame,
    ) -> Result<(), WebRendererError> {
        self.plot_renderer
            .set_presence(frame)
            .map_err(WebRendererError::Render)
    }

    pub fn capture_presence_pointer(
        &self,
        logical_pixel: [f32; 2],
    ) -> Option<crate::collaboration::PointerPosition> {
        #[cfg(feature = "egui-overlay")]
        if let Some(overlay) = &self.overlay {
            return overlay
                .plot_overlay
                .presence_projections(&self.plot_renderer)
                .iter()
                .rev()
                .find_map(|projection| projection.capture(logical_pixel));
        }
        let _ = logical_pixel;
        None
    }

    pub fn set_geometry_scene_presentation(
        &mut self,
        presentation: GeometryScenePresentation,
    ) -> Result<(), WebRendererError> {
        self.plot_renderer
            .set_geometry_scene_presentation(presentation);
        self.render_current_scene()
    }

    /// Replaces one view-overlay layer and draws a frame when it changed (see `geometry_scene::view_overlay`).
    pub fn set_view_overlay_layer(
        &mut self,
        layer: crate::geometry_scene::ViewOverlayLayer,
    ) -> Result<(), WebRendererError> {
        if self.plot_renderer.set_view_overlay_layer(layer) {
            self.render_current_scene()?;
        }
        Ok(())
    }

    /// The topmost view-overlay item with an id within `tolerance_px` of `position` (CSS px).
    pub fn pick_view_overlay(
        &self,
        position: [f32; 2],
        tolerance_px: f32,
    ) -> Option<crate::geometry_scene::ViewOverlayPick> {
        let ppp = self.pixels_per_point.max(0.5);
        self.plot_renderer.pick_view_overlay(
            [
                self.surface_config.width.max(1) as f32 / ppp,
                self.surface_config.height.max(1) as f32 / ppp,
            ],
            position,
            tolerance_px,
        )
    }

    pub fn pick_geometry_scene_region(
        &self,
        index: &GeometryScenePickIndex,
        position: [f32; 2],
        mode: crate::geometry_scene::GeometryScenePickMode,
    ) -> Option<GeometryScenePickResult> {
        index.pick(GeometryScenePickRequest {
            camera: self.plot_renderer.camera().clone(),
            surface_size: [
                self.surface_config.width.max(1) as f32,
                self.surface_config.height.max(1) as f32,
            ],
            position,
            mode,
        })
    }

    /// Clear the canvas to the themed background and remove any bound plot scene.
    pub fn clear_surface(&mut self) -> Result<(), WebRendererError> {
        self.clear_surface_with_receipt().map(|_| ())
    }

    pub fn clear_surface_with_receipt(&mut self) -> Result<WebRenderReceipt, WebRendererError> {
        let access = self.live_access()?;
        access.with_shared(|emission| {
            self.prepare_clear(emission);
            self.render_current_scene_with_emission(emission)
        })?
    }

    fn prepare_clear(&mut self, emission: &runmat_accelerate_api::WgpuEmission<'_>) {
        self.clear_selected_app_geometry();
        self.background_policy = BackgroundPolicy::ThemeDriven;
        self.has_active_figure = false;
        self.last_axes_viewports_px = vec![(
            0,
            0,
            self.surface_config.width.max(1),
            self.surface_config.height.max(1),
        )];
        self.plot_renderer
            .set_figure(emission, Figure::new().with_grid(false).with_legend(false));
        self.apply_background_policy();
    }

    /// Fit the camera to the current figure extents (explicit user action).
    pub fn fit_extents(&mut self) {
        self.plot_renderer.fit_extents();
    }

    /// Reset camera orientation/position (explicit user action).
    pub fn reset_camera_position(&mut self) {
        self.plot_renderer.reset_camera_position();
    }

    pub fn camera_state(&self) -> PlotSurfaceCameraState {
        let mut axes: Vec<PlotCameraState> = Vec::new();
        let mut idx = 0;
        while let Some(camera) = self.plot_renderer.axes_camera(idx) {
            axes.push(camera_to_state(camera));
            idx += 1;
        }
        if axes.is_empty() {
            axes.push(camera_to_state(self.plot_renderer.camera()));
        }
        let active_axes = self
            .pick_axes_index(self.last_pointer_position)
            .unwrap_or(0)
            .min(axes.len().saturating_sub(1));
        PlotSurfaceCameraState { active_axes, axes }
    }

    pub fn set_camera_state(&mut self, state: &PlotSurfaceCameraState) {
        if state.axes.is_empty() {
            return;
        }
        for (idx, camera_state) in state.axes.iter().enumerate() {
            if let Some(camera) = self.plot_renderer.axes_camera_mut(idx) {
                apply_camera_state(camera, camera_state);
            }
        }
        for idx in 0..state.axes.len() {
            self.plot_renderer.note_axes_camera_interaction(idx);
        }
    }

    pub fn take_host_actions(&mut self) -> Vec<WebSurfaceHostAction> {
        #[cfg(feature = "egui-overlay")]
        {
            self.overlay
                .as_mut()
                .map(|overlay| std::mem::take(&mut overlay.host_actions))
                .unwrap_or_default()
        }

        #[cfg(not(feature = "egui-overlay"))]
        {
            Vec::new()
        }
    }

    /// Redraw the last figure that was provided.
    pub fn render_current_scene(&mut self) -> Result<(), WebRendererError> {
        self.render_current_scene_with_receipt().map(|_| ())
    }

    pub fn render_current_scene_with_receipt(
        &mut self,
    ) -> Result<WebRenderReceipt, WebRendererError> {
        let access = self.live_access()?;
        access.with_shared(|emission| self.render_current_scene_with_emission(emission))?
    }

    #[tracing::instrument(name = "plot.present", level = "debug", skip_all)]
    fn render_current_scene_with_emission(
        &mut self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
    ) -> Result<WebRenderReceipt, WebRendererError> {
        self.render_current_scene_with_input_sample(emission, false)
    }

    fn render_current_scene_with_input_sample(
        &mut self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
        _allow_line_sample: bool,
    ) -> Result<WebRenderReceipt, WebRendererError> {
        self.sync_canvas_extent(emission)?;
        self.plot_renderer
            .wgpu_renderer
            .ensure_msaa(self.options.msaa_samples);

        let frame = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost) | Err(wgpu::SurfaceError::Outdated) => {
                debug!("runmat_plot/web: surface lost or outdated; reconfiguring");
                self.invalidate_app_viewport();
                self.reconfigure_surface(emission)?;
                self.surface.get_current_texture()?
            }
            Err(wgpu::SurfaceError::Timeout) => {
                warn!("runmat_plot/web: surface acquisition timed out");
                self.invalidate_app_viewport();
                return Ok(WebRenderReceipt::DeferredBySurfaceTimeout);
            }
            Err(err) => return Err(WebRendererError::SurfaceFrame(err)),
        };
        let app_attempt = self
            .app_geometry_scene
            .as_ref()
            .and_then(|(receiver, scene)| {
                #[cfg(feature = "egui-overlay")]
                return self.app_geometry.begin_with_grid_viewports(
                    receiver,
                    scene,
                    self.app_grid_viewports.as_ref(),
                );
                #[cfg(not(feature = "egui-overlay"))]
                self.app_geometry.begin(receiver, scene)
            });

        let frame_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        #[cfg(feature = "egui-overlay")]
        let use_overlay = self.overlay.is_some();
        #[cfg(not(feature = "egui-overlay"))]
        let use_overlay = false;

        let requested_samples = self.render_config.msaa_samples.max(1);
        let mut encoder =
            emission
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("runmat-plot-web-encoder"),
                });

        self.render_config.width = self.surface_config.width.max(1);
        self.render_config.height = self.surface_config.height.max(1);
        self.render_config.msaa_samples = self.options.msaa_samples.max(1);

        if !self.has_active_figure {
            let _ = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("runmat-plot-web-clear-empty"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &frame_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: self.render_config.background_color.x as f64,
                            g: self.render_config.background_color.y as f64,
                            b: self.render_config.background_color.z as f64,
                            a: self.render_config.background_color.w as f64,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            emission.queue().submit(Some(encoder.finish()));
            self.retain_presented_frame(emission, &frame.texture);
            frame.present();
            return Ok(WebRenderReceipt::Presented);
        }

        let preparation: Vec<wgpu::CommandBuffer>;
        #[cfg(feature = "egui-overlay")]
        let mut app_geometry = crate::plots::app_geometry::AppFrameGeometry::default();
        #[cfg(feature = "egui-overlay")]
        let mut sampled_line = None;
        #[cfg(feature = "egui-overlay")]
        let mut app_activation = None;
        #[cfg(feature = "egui-overlay")]
        let mut menu_activation = None;
        #[cfg(feature = "egui-overlay")]
        let mut focus_lost = false;
        #[cfg(not(feature = "egui-overlay"))]
        let app_geometry = crate::plots::app_geometry::AppFrameGeometry::default();
        if !use_overlay {
            if self.plot_renderer.figure_has_app_grid_axes() {
                return Err(WebRendererError::Render(
                    "grid axes needs the browser overlay compositor".into(),
                ));
            }
            // Existing fast path: full-surface render (clears).
            self.plot_renderer.fit_pending_figure_cameras_for_surface(
                self.render_config.width.max(1),
                self.render_config.height.max(1),
            );
            let use_msaa = requested_samples > 1;
            if use_msaa {
                self.ensure_msaa_texture(emission)?;
            }
            let msaa_view_holder = if use_msaa {
                Some(
                    self.msaa_texture
                        .as_ref()
                        .expect("MSAA texture missing")
                        .create_view(&wgpu::TextureViewDescriptor::default()),
                )
            } else {
                None
            };
            let render_target = if let Some(msaa_view) = msaa_view_holder.as_ref() {
                RenderTarget {
                    view: msaa_view,
                    resolve_target: Some(&frame_view),
                }
            } else {
                RenderTarget {
                    view: &frame_view,
                    resolve_target: None,
                }
            };

            if msaa_view_holder.is_some() {
                // Keep explicit MSAA resolve target wiring in the non-overlay web fast path.
                self.plot_renderer
                    .render(emission, &mut encoder, render_target, &self.render_config)
                    .map_err(|err| WebRendererError::Render(err.to_string()))?;
            } else {
                self.plot_renderer
                    .render_scene_to_target(
                        emission,
                        &mut encoder,
                        &frame_view,
                        &self.render_config,
                    )
                    .map_err(|err| WebRendererError::Render(err.to_string()))?;
            }
            preparation = Vec::new();
        } else {
            #[cfg(feature = "egui-overlay")]
            {
                // Clear background once per frame.
                {
                    debug!(
                        target: "runmat_plot.theme",
                        "plot-web clear pass bg=({:.3},{:.3},{:.3},{:.3}) policy={}",
                        self.render_config.background_color.x,
                        self.render_config.background_color.y,
                        self.render_config.background_color.z,
                        self.render_config.background_color.w,
                        match self.background_policy {
                            BackgroundPolicy::ThemeDriven => "theme",
                            BackgroundPolicy::Explicit(_) => "explicit",
                        }
                    );
                    let clear_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("runmat-plot-web-clear"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &frame_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: self.render_config.background_color.x as f64,
                                    g: self.render_config.background_color.y as f64,
                                    b: self.render_config.background_color.z as f64,
                                    a: self.render_config.background_color.w as f64,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    drop(clear_pass);
                }

                let Some(overlay) = self.overlay.as_mut() else {
                    unreachable!("use_overlay implies overlay is Some");
                };

                // Ensure bounds are current before drawing overlay (keeps axes in sync with render).
                let _ = self.plot_renderer.calculate_data_bounds();

                let screen_rect = egui::Rect::from_min_size(
                    egui::Pos2::new(0.0, 0.0),
                    egui::Vec2::new(
                        (self.surface_config.width.max(1) as f32) / self.pixels_per_point,
                        (self.surface_config.height.max(1) as f32) / self.pixels_per_point,
                    ),
                );
                let mut raw_input = crate::core::interaction::egui_raw_input_from_plot_events(
                    screen_rect,
                    self.pixels_per_point,
                    std::mem::take(&mut self.pending_overlay_events),
                );
                if let Some(editing) = &mut self.native_editing {
                    editing.editors.begin_frame(
                        app_attempt
                            .as_ref()
                            .and_then(|attempt| attempt.editor_epoch()),
                        std::task::Waker::noop(),
                        &overlay.egui_ctx,
                    );
                    if self.app_input {
                        raw_input.events.append(&mut editing.events);
                        focus_lost = std::mem::take(&mut editing.focus_lost);
                        // A blur is one frame without host focus.
                        raw_input.focused = !focus_lost;
                    }
                }
                let menu_key = self.app_menu_key.take();
                if let Some(key) = menu_key {
                    raw_input.modifiers.alt = match key {
                        MenuKey::Hints(pressed) => pressed,
                        MenuKey::Mnemonic(_) => true,
                        MenuKey::Accelerator(_) | MenuKey::Dismiss | MenuKey::OpenContext => false,
                    };
                }

                // Build overlay UI and capture plot area.
                let scene_stats = self.plot_renderer.scene.statistics();
                let mut plot_area_points: Option<egui::Rect> = None;
                let mut ordered_axes = Vec::new();
                let full_output = overlay.egui_ctx.run(raw_input, |ctx| {
                    overlay
                        .plot_overlay
                        .set_theme_config(self.plot_renderer.theme.clone());
                    overlay.plot_overlay.apply_theme(ctx);
                    let overlay_config = OverlayConfig {
                        // Let the plot pipeline draw grid under data (more efficient).
                        show_grid: false,
                        // Toolbar is handled by the host UI in the wasm IDE.
                        show_toolbar: false,
                        // CAD controls are also handled by host UI so no egui
                        // controls overlap the hosted surface.
                        show_cad_overlay: false,
                        // Make overlay text more readable in the IDE.
                        font_scale: 1.25,
                        show_axes: true,
                        show_title: self.plot_renderer.shows_geometry_title(),
                        title: self.plot_renderer.overlay_title().cloned(),
                        x_label: self.plot_renderer.overlay_x_label().cloned(),
                        y_label: self.plot_renderer.overlay_y_label().cloned(),
                        ..Default::default()
                    };
                    let overlay_metrics = OverlayMetrics {
                        vertex_count: scene_stats.total_vertices,
                        triangle_count: scene_stats.total_triangles,
                        render_time_ms: 0.0,
                        fps: 60.0,
                    };
                    let frame_info = overlay.plot_overlay.render_app_frame_with_editors(
                        ctx,
                        &mut self.plot_renderer,
                        &overlay_config,
                        overlay_metrics,
                        app_attempt
                            .as_ref()
                            .map(|attempt| (attempt, self.app_input)),
                        menu_key,
                        |ui, field, bounds, clip, layer, geometry| {
                            if let Some(editing) = &mut self.native_editing {
                                return editing.editors.paint(
                                    ui,
                                    field,
                                    bounds,
                                    clip,
                                    layer,
                                    geometry,
                                    &editing.bindings,
                                );
                            }
                            // The selected DOM input occupies this region
                            // only while focused. The shared painter draws
                            // the field and its committed text; the canvas
                            // never synthesizes keyboard/IME events.
                            if field.editor_input
                                != crate::plots::app_control::AppEditorInputMode::SingleLine
                            {
                                return false;
                            }
                            let Some(receiver) = self.app_editor_receivers.iter().find(|receiver| {
                                matches!(receiver.kind(), runmat_value::GraphicsReceiverKind::AppControl { slot, .. } if slot == field.slot)
                            }) else { return false; };
                            let region = [clip.min.x, clip.min.y, clip.max.x, clip.max.y];
                            if field.takes_input() && geometry.record_editor(receiver.clone(), region) {
                                geometry.record_input(field.slot, region);
                            }
                            false
                        },
                    );
                    plot_area_points = frame_info.plot_area;
                    app_geometry = frame_info.app_geometry;
                    ordered_axes = frame_info.ordered_axes;
                    app_activation = frame_info.app_activation;
                    menu_activation = frame_info.menu_activation;
                });

                if let Some(editing) = &mut self.native_editing {
                    editing.observe_output(&full_output.platform_output);
                }
                let cad_actions = overlay.plot_overlay.take_cad_actions();
                overlay.host_actions.extend(apply_cad_overlay_actions(
                    &mut self.plot_renderer,
                    cad_actions,
                ));
                overlay.wants_pointer_input = overlay.plot_overlay.overlay_pointer_captured();
                overlay.capture_regions_px = overlay
                    .plot_overlay
                    .overlay_capture_regions()
                    .into_iter()
                    .map(|[x0, y0, x1, y1]| {
                        [
                            x0 * self.pixels_per_point,
                            y0 * self.pixels_per_point,
                            x1 * self.pixels_per_point,
                            y1 * self.pixels_per_point,
                        ]
                    })
                    .collect();

                let composed_axes = self.plot_renderer.figure_has_app_grid_axes();
                let draws_plot_area = self
                    .plot_renderer
                    .last_figure
                    .as_ref()
                    .is_none_or(|figure| figure.draws_default_plot_area());
                let mut grid_config = self.render_config.clone();
                grid_config.msaa_samples = requested_samples;
                let shapes = crate::overlay::ordered_axes::prepare(
                    emission,
                    &mut encoder,
                    &mut self.plot_renderer,
                    &mut overlay.egui_renderer,
                    &grid_config,
                    full_output.pixels_per_point,
                    [self.surface_config.width, self.surface_config.height],
                    full_output.shapes,
                    ordered_axes,
                )
                .map_err(|error| WebRendererError::Render(error.to_string()))?;
                let paint_jobs = overlay
                    .egui_ctx
                    .tessellate(shapes, full_output.pixels_per_point);

                for (id, image_delta) in &full_output.textures_delta.set {
                    overlay.egui_renderer.update_texture(
                        emission.device(),
                        emission.queue(),
                        *id,
                        image_delta,
                    );
                }

                let screen_descriptor = ScreenDescriptor {
                    size_in_pixels: [
                        self.surface_config.width.max(1),
                        self.surface_config.height.max(1),
                    ],
                    pixels_per_point: full_output.pixels_per_point,
                };

                preparation = overlay.egui_renderer.update_buffers(
                    emission.device(),
                    emission.queue(),
                    &mut encoder,
                    &paint_jobs,
                    &screen_descriptor,
                );

                // Determine plot viewport from overlay, defaulting to full canvas.
                let ppp = self.pixels_per_point.max(0.5);
                let (_vx, _vy, vw, vh) = if let Some(rect) = plot_area_points {
                    let vx = (rect.min.x * ppp).round().max(0.0) as u32;
                    let vy = (rect.min.y * ppp).round().max(0.0) as u32;
                    let vw = (rect.width() * ppp).round().max(1.0) as u32;
                    let vh = (rect.height() * ppp).round().max(1.0) as u32;
                    (vx, vy, vw, vh)
                } else {
                    (
                        0,
                        0,
                        self.surface_config.width.max(1),
                        self.surface_config.height.max(1),
                    )
                };

                // Align plot camera to the plot area aspect ratio (matching native behavior).
                if !composed_axes && vw > 0 && vh > 0 {
                    self.plot_renderer
                        .camera_mut()
                        .update_aspect_ratio((vw as f32) / (vh as f32));
                }

                // Render plot content into the plot area viewport(s) using the camera-to-viewport path.
                let expected_axes = self.plot_renderer.figure_axes_count().max(1);
                let rect_points = plot_area_points.unwrap_or_else(|| {
                    egui::Rect::from_min_size(
                        egui::Pos2::new(0.0, 0.0),
                        egui::Vec2::new(
                            (self.surface_config.width.max(1) as f32) / ppp,
                            (self.surface_config.height.max(1) as f32) / ppp,
                        ),
                    )
                });
                let axes_plot_rects = if self.plot_renderer.figure_requires_axes_layout() {
                    if overlay.plot_overlay.axes_plot_rects().len() == expected_axes {
                        overlay.plot_overlay.axes_plot_rects().to_vec()
                    } else {
                        overlay.plot_overlay.compute_subplot_plot_rects_snapped(
                            rect_points,
                            &self.plot_renderer,
                            1.0,
                            ppp,
                        )
                    }
                } else {
                    vec![PlotOverlay::snap_rect_to_pixels(rect_points, ppp)]
                };
                let axes_plot_sizes_px: Vec<(u32, u32)> = axes_plot_rects
                    .iter()
                    .map(|r| {
                        (
                            (r.width() * ppp).round().max(1.0) as u32,
                            (r.height() * ppp).round().max(1.0) as u32,
                        )
                    })
                    .collect();
                if !composed_axes {
                    self.plot_renderer
                        .ensure_scene_viewport_dependent_geometry_for_axes(
                            emission,
                            &axes_plot_sizes_px,
                        );
                }
                if composed_axes {
                    self.last_axes_viewports_px = overlay
                        .plot_overlay
                        .axes_visible_plot_rects()
                        .iter()
                        .map(|rect| {
                            crate::overlay::ordered_axes::visible_viewport(
                                *rect,
                                ppp,
                                [self.surface_config.width, self.surface_config.height],
                            )
                        })
                        .collect();
                } else if axes_plot_rects.len() > 1 {
                    let sw = self.surface_config.width as f32;
                    let sh = self.surface_config.height as f32;
                    let mut viewports: Vec<(u32, u32, u32, u32)> =
                        Vec::with_capacity(axes_plot_rects.len());
                    for (axes_index, r) in axes_plot_rects.into_iter().enumerate() {
                        if !r.is_positive() {
                            viewports.push((0, 0, 0, 0));
                            continue;
                        }
                        let rx = (r.min.x * ppp).round().max(0.0);
                        let ry = (r.min.y * ppp).round().max(0.0);
                        let mut rw = (r.width() * ppp).round().max(1.0);
                        let mut rh = (r.height() * ppp).round().max(1.0);
                        if rx + rw > sw {
                            rw = (sw - rx).max(1.0);
                        }
                        if ry + rh > sh {
                            rh = (sh - ry).max(1.0);
                        }
                        log::debug!(
                            target: "runmat_plot.axes_viewport_web",
                            "prepared web subplot viewport axes_index={} viewport=({}, {}, {}, {}) content=({}, {})..({}, {}) ppp={}",
                            axes_index,
                            rx as u32,
                            ry as u32,
                            rw as u32,
                            rh as u32,
                            r.min.x,
                            r.min.y,
                            r.max.x,
                            r.max.y,
                            ppp
                        );
                        viewports.push((rx as u32, ry as u32, rw as u32, rh as u32));
                    }
                    self.last_axes_viewports_px = viewports.clone();
                    self.plot_renderer
                        .render_axes_to_viewports(
                            emission,
                            &mut encoder,
                            &frame_view,
                            &viewports,
                            requested_samples,
                            &self.render_config,
                        )
                        .map_err(|err| WebRendererError::Render(err.to_string()))?;
                } else if !draws_plot_area {
                    // A Figure that shows no axes yet (app controls only)
                    // renders no plot camera: the cleared Figure color and
                    // the app overlay are the whole frame.
                    self.last_axes_viewports_px.clear();
                } else {
                    let r = axes_plot_rects.first().copied().unwrap_or(rect_points);
                    let rvx = (r.min.x * ppp).round().max(0.0) as u32;
                    let rvy = (r.min.y * ppp).round().max(0.0) as u32;
                    let rvw = (r.width() * ppp).round().max(1.0) as u32;
                    let rvh = (r.height() * ppp).round().max(1.0) as u32;
                    log::debug!(
                        target: "runmat_plot.axes_viewport_web",
                        "prepared web single-axes viewport axes_index=0 viewport=({}, {}, {}, {}) content=({}, {})..({}, {}) ppp={}",
                        rvx,
                        rvy,
                        rvw,
                        rvh,
                        r.min.x,
                        r.min.y,
                        r.max.x,
                        r.max.y,
                        ppp
                    );
                    self.last_axes_viewports_px = vec![(rvx, rvy, rvw, rvh)];
                    let mut cfg = self.render_config.clone();
                    cfg.width = rvw.max(1);
                    cfg.height = rvh.max(1);
                    cfg.msaa_samples = requested_samples;
                    let cam = self.plot_renderer.camera().clone();
                    let scissor = (rvx, rvy, rvw, rvh);
                    if ppp == full_output.pixels_per_point {
                        app_geometry.secondary.line_camera =
                            crate::plots::app_geometry::LineContactCamera::new(
                                scissor,
                                ppp,
                                &cam,
                                cfg.depth_mode,
                            );
                    }
                    let pixel = _allow_line_sample
                        .then(|| app_attempt.as_ref()?.line_pixel(&app_geometry))
                        .flatten();
                    if let Some(pixel) = pixel {
                        let (_, capture) = self
                            .plot_renderer
                            .render_camera_to_viewport_with_line_sample(
                                emission,
                                self.adapter_flags,
                                &mut encoder,
                                &frame_view,
                                scissor,
                                &cfg,
                                &cam,
                                0,
                                true,
                                pixel,
                            )
                            .map_err(|err| WebRendererError::Render(err.to_string()))?;
                        sampled_line = capture;
                    } else {
                        self.plot_renderer
                            .render_camera_to_viewport(
                                emission,
                                &mut encoder,
                                &frame_view,
                                scissor,
                                &cfg,
                                &cam,
                                0,
                                true,
                            )
                            .map_err(|err| WebRendererError::Render(err.to_string()))?;
                    }
                }

                // Render egui on top.
                {
                    let mut render_pass = encoder
                        .begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("runmat-plot-web-egui"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &frame_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        })
                        .forget_lifetime();
                    overlay
                        .egui_renderer
                        .render(&mut render_pass, &paint_jobs, &screen_descriptor);
                }

                for id in &full_output.textures_delta.free {
                    overlay.egui_renderer.free_texture(id);
                }
            }
            #[cfg(not(feature = "egui-overlay"))]
            {
                preparation = Vec::new();
            }
        }

        #[cfg(feature = "egui-overlay")]
        if app_attempt.as_ref().is_some_and(|attempt| {
            !attempt.grid_request_admits_paint(|| self.has_current_app_viewport())
        }) {
            return Err(WebRendererError::Render(
                "the selected Grid scroll was cancelled or its scene was replaced".into(),
            ));
        }
        emission.queue().submit(
            preparation
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        self.retain_presented_frame(emission, &frame.texture);
        frame.present();
        if let Some(attempt) = app_attempt {
            #[cfg(feature = "egui-overlay")]
            {
                self.app_interaction_presented = self.app_input && attempt.input_epoch().is_some();
                self.app_gesture = self.app_geometry.presented_with_gesture(
                    attempt,
                    app_geometry,
                    app_activation,
                    menu_activation,
                );
                if let Some((sample, (figure, scene))) =
                    sampled_line.zip(self.app_geometry_scene.as_ref())
                {
                    if let Some(trigger) =
                        self.app_geometry
                            .take_line_context_trigger(figure, scene, sample.pixel())
                    {
                        self.context_line =
                            crate::plots::app_geometry::PendingLineContext::new(trigger, sample);
                    }
                }
                if let Some((overlay, gesture)) =
                    self.overlay.as_mut().zip(self.app_gesture.as_ref())
                {
                    overlay
                        .plot_overlay
                        .settle_menu_selection(&overlay.egui_ctx, gesture);
                }
                if let Some(((editing, overlay), (figure, scene))) = self
                    .native_editing
                    .as_mut()
                    .zip(self.overlay.as_ref())
                    .zip(self.app_geometry_scene.as_ref())
                {
                    // Focus, drafts and commits follow the frame that the
                    // host saw, as in the CLI windows.
                    editing.redraw |= editing.editors.after_present(
                        &overlay.egui_ctx,
                        &self.app_geometry,
                        figure,
                        scene,
                        &editing.bindings,
                    );
                    if focus_lost {
                        // The host's focus left: the blurred field stays
                        // unfocused until a press focuses it again.
                        overlay
                            .egui_ctx
                            .memory_mut(|memory| memory.stop_text_input());
                    }
                }
            }
            #[cfg(not(feature = "egui-overlay"))]
            self.app_geometry.presented(attempt, app_geometry);
        }
        Ok(WebRenderReceipt::Presented)
    }

    fn sync_canvas_extent(
        &mut self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
    ) -> Result<(), WebRendererError> {
        let (width, height) =
            desired_canvas_size(&self.canvas, self.options.width, self.options.height)?;
        if width == self.surface_config.width && height == self.surface_config.height {
            return Ok(());
        }

        self.invalidate_app_viewport();
        #[cfg(feature = "egui-overlay")]
        {
            self.app_interaction_presented = false;
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.render_config.width = width;
        self.render_config.height = height;
        self.msaa_texture = None;
        self.msaa_extent = (0, 0);
        self.reconfigure_surface(emission)
    }

    fn reconfigure_surface(
        &mut self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
    ) -> Result<(), WebRendererError> {
        if self.surface_config.width == 0 || self.surface_config.height == 0 {
            return Err(WebRendererError::CanvasZeroArea);
        }
        self.surface
            .configure(emission.device(), &self.surface_config);
        self.sync_renderer_config(emission);
        Ok(())
    }

    fn sync_renderer_config(&mut self, emission: &runmat_accelerate_api::WgpuEmission<'_>) {
        self.plot_renderer.wgpu_renderer.surface_config = self.surface_config.clone();
        self.plot_renderer.on_surface_config_updated(emission);
        self.msaa_texture = None;
        let _ = self.ensure_msaa_texture(emission);
    }

    fn apply_background_policy(&mut self) {
        self.render_config.theme = self.plot_renderer.theme.clone();
        self.render_config.background_color = match self.background_policy {
            BackgroundPolicy::ThemeDriven => self
                .plot_renderer
                .theme
                .build_theme()
                .get_background_color(),
            BackgroundPolicy::Explicit(color) => color,
        };
        debug!(
            target: "runmat_plot.theme",
            "plot-web apply_background policy={} bg=({:.3},{:.3},{:.3},{:.3}) variant={:?}",
            match self.background_policy {
                BackgroundPolicy::ThemeDriven => "theme",
                BackgroundPolicy::Explicit(_) => "explicit",
            },
            self.render_config.background_color.x,
            self.render_config.background_color.y,
            self.render_config.background_color.z,
            self.render_config.background_color.w,
            self.plot_renderer.theme.variant
        );
    }

    fn ensure_msaa_texture(
        &mut self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
    ) -> Result<(), WebRendererError> {
        if self.render_config.msaa_samples <= 1 {
            self.msaa_texture = None;
            self.msaa_extent = (0, 0);
            return Ok(());
        }

        let width = self.surface_config.width.max(1);
        let height = self.surface_config.height.max(1);
        if self.msaa_texture.is_some() && self.msaa_extent == (width, height) {
            return Ok(());
        }

        let texture = emission.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("runmat-plot-msaa-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: self.render_config.msaa_samples,
            dimension: wgpu::TextureDimension::D2,
            format: self.surface_config.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        self.msaa_texture = Some(texture);
        self.msaa_extent = (width, height);
        Ok(())
    }
}

fn camera_to_state(camera: &crate::core::Camera) -> PlotCameraState {
    let projection = match camera.projection {
        crate::core::camera::ProjectionType::Perspective { fov, near, far } => {
            PlotCameraProjection::Perspective { fov, near, far }
        }
        crate::core::camera::ProjectionType::Orthographic {
            left,
            right,
            bottom,
            top,
            near,
            far,
        } => PlotCameraProjection::Orthographic {
            left,
            right,
            bottom,
            top,
            near,
            far,
        },
    };
    PlotCameraState {
        position: [camera.position.x, camera.position.y, camera.position.z],
        target: [camera.target.x, camera.target.y, camera.target.z],
        up: [camera.up.x, camera.up.y, camera.up.z],
        zoom: camera.zoom,
        aspect_ratio: camera.aspect_ratio,
        projection,
    }
}

fn apply_camera_state(camera: &mut crate::core::Camera, state: &PlotCameraState) {
    camera.position = glam::Vec3::new(state.position[0], state.position[1], state.position[2]);
    camera.target = glam::Vec3::new(state.target[0], state.target[1], state.target[2]);
    camera.up = glam::Vec3::new(state.up[0], state.up[1], state.up[2]);
    camera.zoom = state.zoom;
    camera.aspect_ratio = state.aspect_ratio.max(0.000_1);
    camera.projection = match state.projection {
        PlotCameraProjection::Perspective { fov, near, far } => {
            crate::core::camera::ProjectionType::Perspective {
                fov,
                near: near.max(1.0e-6),
                far: far.max(near + 1.0e-6),
            }
        }
        PlotCameraProjection::Orthographic {
            left,
            right,
            bottom,
            top,
            near,
            far,
        } => crate::core::camera::ProjectionType::Orthographic {
            left,
            right,
            bottom,
            top,
            near,
            far,
        },
    };
    camera.mark_dirty();
}

fn is_default_figure_bg(bg: glam::Vec4) -> bool {
    const EPS: f32 = 1e-3;
    (bg.x - 1.0).abs() <= EPS
        && (bg.y - 1.0).abs() <= EPS
        && (bg.z - 1.0).abs() <= EPS
        && (bg.w - 1.0).abs() <= EPS
}

fn map_mouse_button(button: crate::core::interaction::MouseButton) -> CameraMouseButton {
    match button {
        crate::core::interaction::MouseButton::Left => CameraMouseButton::Left,
        crate::core::interaction::MouseButton::Right => CameraMouseButton::Right,
        crate::core::interaction::MouseButton::Middle => CameraMouseButton::Middle,
    }
}

#[cfg(feature = "egui-overlay")]
fn event_position(event: &PlotEvent) -> Option<glam::Vec2> {
    match event {
        PlotEvent::MousePress { position, .. }
        | PlotEvent::MouseRelease { position, .. }
        | PlotEvent::MouseMove { position, .. }
        | PlotEvent::MouseWheel { position, .. } => Some(*position),
        PlotEvent::MouseLeave
        | PlotEvent::Resize { .. }
        | PlotEvent::KeyPress { .. }
        | PlotEvent::KeyRelease { .. } => None,
    }
}

#[cfg(feature = "egui-overlay")]
fn update_overlay_pointer_capture(overlay: &mut WebOverlayState, event: &PlotEvent) -> bool {
    let hit = event_position(event)
        .map(|position| point_in_capture_regions(position, &overlay.capture_regions_px))
        .unwrap_or(false);
    let captured = hit || overlay.pointer_active;
    match event {
        PlotEvent::MousePress { .. } if hit => {
            overlay.pointer_active = true;
        }
        PlotEvent::MouseRelease { .. } => {
            overlay.pointer_active = false;
        }
        _ => {}
    }
    captured
}

#[cfg(feature = "egui-overlay")]
fn point_in_capture_regions(position: glam::Vec2, regions: &[[f32; 4]]) -> bool {
    regions.iter().any(|[x0, y0, x1, y1]| {
        position.x >= *x0 && position.x <= *x1 && position.y >= *y0 && position.y <= *y1
    })
}

#[cfg(feature = "egui-overlay")]
fn should_forward_event_to_overlay(
    event: &PlotEvent,
    overlay_pointer_captured: bool,
    camera_drag_active: bool,
) -> bool {
    if overlay_pointer_captured {
        return true;
    }
    match event {
        PlotEvent::MouseMove { buttons, .. } => *buttons == 0 && !camera_drag_active,
        PlotEvent::MousePress { .. } | PlotEvent::MouseRelease { .. } | PlotEvent::MouseLeave => {
            true
        }
        PlotEvent::MouseWheel { .. } => false,
        PlotEvent::Resize { .. } | PlotEvent::KeyPress { .. } | PlotEvent::KeyRelease { .. } => {
            false
        }
    }
}

#[cfg(feature = "egui-overlay")]
fn apply_cad_overlay_actions(
    renderer: &mut PlotRenderer,
    actions: crate::overlay::cad_overlay::CadOverlayActions,
) -> Vec<WebSurfaceHostAction> {
    let mut host_actions = Vec::new();
    if actions.reset_view {
        renderer.reset_geometry_view();
    }
    if actions.create_fea_study {
        host_actions.push(WebSurfaceHostAction::CreateFeaStudy);
    }
    if let Some(preset) = actions.view_preset {
        renderer.set_camera_view_preset(preset);
    }
    if let Some(enabled) = actions.grid_enabled {
        renderer.set_overlay_grid_enabled(enabled);
    }
    if let Some(enabled) = actions.xray_enabled {
        renderer.set_geometry_xray_enabled(enabled);
    }
    for (owner_id, visible) in actions.owner_visibility {
        renderer.set_geometry_owner_visible(owner_id, visible);
    }
    host_actions
}

fn desired_canvas_size(
    canvas: &WebCanvas,
    override_width: Option<u32>,
    override_height: Option<u32>,
) -> Result<(u32, u32), WebRendererError> {
    let width = override_width.unwrap_or_else(|| canvas.width());
    let height = override_height.unwrap_or_else(|| canvas.height());
    if width > 0 && height > 0 {
        return Ok((width, height));
    }
    match canvas {
        #[cfg(target_arch = "wasm32")]
        WebCanvas::Html(element) => {
            let rect = element.get_bounding_client_rect();
            let w = rect.width().round() as u32;
            let h = rect.height().round() as u32;
            if w > 0 && h > 0 {
                Ok((w, h))
            } else {
                Err(WebRendererError::CanvasZeroArea)
            }
        }
        #[cfg(target_arch = "wasm32")]
        WebCanvas::Offscreen(_) => Err(WebRendererError::CanvasZeroArea),
        WebCanvas::Native(_) => Err(WebRendererError::CanvasZeroArea),
    }
}

/// The renderer and the egui overlay write display-space (sRGB-encoded) colors,
/// as the browser's canvas expects. An sRGB swapchain would encode them a second
/// time and wash out every fill (a dark axes background presents as mid grey), so
/// a native surface takes a non-sRGB format when it offers one. Browser canvases
/// offer only non-sRGB formats.
pub(crate) fn pick_surface_format(formats: &[wgpu::TextureFormat]) -> wgpu::TextureFormat {
    let eight_bit = |format: &wgpu::TextureFormat| {
        matches!(
            format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm
        )
    };
    formats
        .iter()
        .copied()
        .find(eight_bit)
        .or_else(|| formats.iter().copied().find(|format| !format.is_srgb()))
        .or_else(|| formats.first().copied())
        .unwrap_or(wgpu::TextureFormat::Bgra8Unorm)
}

fn pick_present_mode(
    capabilities: &wgpu::SurfaceCapabilities,
    preferred: wgpu::PresentMode,
) -> wgpu::PresentMode {
    if capabilities.present_modes.contains(&preferred) {
        preferred
    } else if capabilities
        .present_modes
        .contains(&wgpu::PresentMode::AutoNoVsync)
    {
        wgpu::PresentMode::AutoNoVsync
    } else {
        wgpu::PresentMode::Fifo
    }
}

pub(crate) fn pick_alpha_mode(
    capabilities: &wgpu::SurfaceCapabilities,
) -> wgpu::CompositeAlphaMode {
    capabilities
        .alpha_modes
        .iter()
        .copied()
        .find(|mode| {
            matches!(
                mode,
                wgpu::CompositeAlphaMode::Opaque | wgpu::CompositeAlphaMode::Auto
            )
        })
        .unwrap_or(wgpu::CompositeAlphaMode::Auto)
}

#[cfg(test)]
mod surface_format_tests {
    use super::pick_surface_format;
    use wgpu::TextureFormat::{Bgra8Unorm, Bgra8UnormSrgb, Rgba16Float, Rgba8Unorm};

    /// Colors are written display-encoded; an sRGB swapchain would encode them again and
    /// present a dark axes background as mid grey.
    #[test]
    fn a_native_surface_takes_a_non_srgb_format() {
        assert_eq!(
            pick_surface_format(&[Bgra8UnormSrgb, Bgra8Unorm]),
            Bgra8Unorm
        );
        assert_eq!(
            pick_surface_format(&[Bgra8UnormSrgb, Rgba16Float, Rgba8Unorm]),
            Rgba8Unorm
        );
        assert_eq!(
            pick_surface_format(&[Bgra8UnormSrgb, Rgba16Float]),
            Rgba16Float
        );
        // A surface that offers only sRGB still gets a format.
        assert_eq!(pick_surface_format(&[Bgra8UnormSrgb]), Bgra8UnormSrgb);
        assert_eq!(pick_surface_format(&[]), Bgra8Unorm);
    }
}
