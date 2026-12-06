//! Implementation methods for the GUI plot window

#[cfg(feature = "gui")]
use super::frame_command::SelectedFrameScene;
#[cfg(feature = "gui")]
use super::plot_overlay::{OverlayConfig, OverlayMetrics, PlotOverlay};
#[cfg(feature = "gui")]
use super::{PlotWindow, WindowConfig};
#[cfg(feature = "gui")]
use crate::core::PipelineType;
#[cfg(feature = "gui")]
use crate::plots::app_geometry::{
    AppFrameGeometry, ContextPopupRequest, LineContactCamera, PendingLineContext,
};
#[cfg(feature = "gui")]
use egui_winit::State as EguiState;
#[cfg(feature = "gui")]
use glam::{Mat4, Vec2, Vec3, Vec4};
#[cfg(feature = "gui")]
use runmat_time::Instant;
#[cfg(feature = "gui")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "gui")]
use std::sync::Arc;
#[cfg(feature = "gui")]
use tracing::{debug, warn};
#[cfg(feature = "gui")]
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::{Event, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    platform::pump_events::{EventLoopExtPumpEvents, PumpStatus},
    window::{Window, WindowAttributes, WindowId},
};
#[cfg(feature = "gui")]
struct WindowBootstrap {
    attributes: Option<WindowAttributes>,
    window: Option<Arc<Window>>,
    error: Option<winit::error::OsError>,
}

#[cfg(feature = "gui")]
struct ContextOpeningRedraw(Arc<Window>);

#[cfg(feature = "gui")]
impl std::task::Wake for ContextOpeningRedraw {
    fn wake(self: Arc<Self>) {
        self.0.request_redraw();
    }
}

#[cfg(feature = "gui")]
#[derive(Clone, PartialEq)]
struct NativeContextSpace {
    window_origin: [i32; 2],
    window_size: [u32; 2],
    primary_origin: [i32; 2],
    primary_size: [u32; 2],
    primary: winit::monitor::MonitorHandle,
}

#[cfg(feature = "gui")]
pub(super) struct NativeContextRelease {
    point: [f32; 2],
    space: NativeContextSpace,
}

#[cfg(feature = "gui")]
pub(super) enum NativeMenuKey {
    MenuBar(MenuKey, crate::plots::app_geometry::MenuBarPresentation),
    FocusedContext(crate::plots::app_geometry::FocusedContextPresentation),
}

#[cfg(feature = "gui")]
use crate::plots::menu_bar::MenuKey;

#[cfg(feature = "gui")]
fn menu_key(
    event: &winit::event::KeyEvent,
    modifiers: winit::keyboard::ModifiersState,
) -> Option<MenuKey> {
    use winit::platform::modifier_supplement::KeyEventExtModifierSupplement;
    if event.logical_key == winit::keyboard::Key::Named(winit::keyboard::NamedKey::F10)
        && modifiers.shift_key()
        && !modifiers.control_key()
        && !modifiers.alt_key()
        && !modifiers.super_key()
    {
        return Some(MenuKey::OpenContext);
    }
    let command = if cfg!(target_os = "macos") {
        modifiers.super_key() && !modifiers.control_key()
    } else {
        modifiers.control_key() && !modifiers.super_key()
    };
    let is_mnemonic = modifiers.alt_key() && !modifiers.control_key() && !modifiers.super_key();
    let key = if is_mnemonic {
        // On platforms where Alt modifies the printable character, compare
        // the actual current-layout base key as the menu mnemonic.
        event.key_without_modifiers()
    } else if command && !modifiers.alt_key() {
        event.logical_key.clone()
    } else {
        return None;
    };
    let character = match key {
        winit::keyboard::Key::Character(text) => {
            let mut characters = text.chars();
            let key = characters.next()?;
            (!key.is_control() && characters.next().is_none()).then_some(key)
        }
        winit::keyboard::Key::Named(winit::keyboard::NamedKey::Space) => Some(' '),
        _ => None,
    }?;
    Some(if is_mnemonic {
        MenuKey::Mnemonic(character)
    } else {
        MenuKey::Accelerator(character)
    })
}

#[cfg(feature = "gui")]
impl NativeContextSpace {
    fn capture(window: &Window, egui: &egui::Context) -> Option<Self> {
        let primary = window.primary_monitor()?;
        // In this supported subset Winit desktop pixels, egui points, and
        // the selected primary display have the same units. Wayland and
        // mixed-DPI layouts must not infer an origin or conversion.
        if window.scale_factor() != 1.0
            || egui.zoom_factor() != 1.0
            || primary.scale_factor() != 1.0
            || window.current_monitor()? != primary
            || window.available_monitors().count() != 1
        {
            return None;
        }
        let window_origin = window.inner_position().ok()?;
        let window_size = window.inner_size();
        let primary_origin = primary.position();
        let primary_size = primary.size();
        Some(Self {
            window_origin: [window_origin.x, window_origin.y],
            window_size: [window_size.width, window_size.height],
            primary_origin: [primary_origin.x, primary_origin.y],
            primary_size: [primary_size.width, primary_size.height],
            primary,
        })
    }

    fn screen_location(&self, point: [f32; 2]) -> Option<[f64; 2]> {
        let [x, y] = point.map(f64::from);
        if !(x >= 0.
            && x < f64::from(self.window_size[0])
            && y >= 0.
            && y < f64::from(self.window_size[1]))
        {
            return None;
        }
        let x = f64::from(self.window_origin[0]) - f64::from(self.primary_origin[0]) + x;
        let top_y = f64::from(self.window_origin[1]) - f64::from(self.primary_origin[1]) + y;
        let [width, height] = self.primary_size.map(f64::from);
        (x >= 0. && x < width && top_y >= 0. && top_y < height).then_some([x, height - top_y])
    }
}
#[cfg(feature = "gui")]
impl ApplicationHandler for WindowBootstrap {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(attributes) = self.attributes.take() {
            match event_loop.create_window(attributes) {
                Ok(window) => self.window = Some(Arc::new(window)),
                Err(error) => self.error = Some(error),
            }
        }
    }

    fn window_event(&mut self, _event_loop: &ActiveEventLoop, _id: WindowId, _event: WindowEvent) {}
}
#[cfg(feature = "gui")]
struct WindowRunner<'a, 'window> {
    plot: &'a mut PlotWindow<'window>,
    last_render_time: Instant,
    close_signal: Option<Arc<AtomicBool>>,
    modifiers: winit::keyboard::ModifiersState,
}
#[cfg(feature = "gui")]
impl ApplicationHandler for WindowRunner<'_, '_> {
    fn resumed(&mut self, _event_loop: &ActiveEventLoop) {}

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        self.plot.handle_event(
            Event::WindowEvent {
                window_id: id,
                event,
            },
            event_loop,
            &mut self.last_render_time,
            &self.close_signal,
            &mut self.modifiers,
        );
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        self.plot.handle_event(
            Event::AboutToWait,
            event_loop,
            &mut self.last_render_time,
            &self.close_signal,
            &mut self.modifiers,
        );
    }
}
#[cfg(feature = "gui")]
#[derive(Debug, thiserror::Error)]
pub(in crate::gui) enum WindowRenderError {
    #[error("GPU access failed: {0}")]
    Access(#[from] runmat_accelerate_api::WgpuAccessError),
    #[error("surface rendering failed: {0}")]
    Surface(#[from] wgpu::SurfaceError),
    #[error("ordered axes composition failed: {0}")]
    AxisComposition(String),
    #[error("the selected Grid scroll was cancelled or its scene was replaced")]
    GridScrollRetired,
}
#[cfg(feature = "gui")]
impl<'window> PlotWindow<'window> {
    fn axes_interaction_rects(&self, plot_rect: egui::Rect) -> Vec<egui::Rect> {
        if self.plot_renderer.figure_has_app_grid_axes() {
            return self.plot_overlay.axes_plot_rects().to_vec();
        }
        self.plot_overlay
            .compute_subplot_plot_rects(plot_rect, &self.plot_renderer, 1.0)
    }

    fn grid_axes_at_mouse(&self) -> Option<usize> {
        let ppp = self.pixels_per_point.max(0.5);
        self.app_geometry
            .as_ref()?
            .grid_axes_at([self.mouse_position.x / ppp, self.mouse_position.y / ppp])
    }

    fn update_subplot_camera_aspects_for_rect(&mut self, plot_rect: egui::Rect) {
        let expected_axes = self.plot_renderer.figure_axes_count().max(1);
        if !self.plot_renderer.figure_requires_axes_layout() {
            let plot_width = plot_rect.width();
            let plot_height = plot_rect.height();
            if plot_width > 0.0 && plot_height > 0.0 {
                self.plot_renderer
                    .camera_mut()
                    .update_aspect_ratio(plot_width / plot_height);
            }
            return;
        }
        let rects: Vec<egui::Rect> = if self.plot_overlay.axes_plot_rects().len() == expected_axes {
            self.plot_overlay.axes_plot_rects().to_vec()
        } else {
            self.plot_overlay
                .compute_subplot_plot_rects(plot_rect, &self.plot_renderer, 1.0)
        };
        for (i, r) in rects.iter().enumerate() {
            let w = r.width();
            let h = r.height();
            if w > 0.0 && h > 0.0 {
                if let Some(cam) = self.plot_renderer.axes_camera_mut(i) {
                    cam.update_aspect_ratio(w / h);
                }
            }
        }
    }

    /// Create a new interactive plot window
    pub async fn new(config: WindowConfig) -> Result<Self, Box<dyn std::error::Error>> {
        // Create a new EventLoop (assumes this is the only EventLoop creation)
        let mut event_loop =
            EventLoop::new().map_err(|e| format!("Failed to create EventLoop: {e}"))?;
        let attributes = Window::default_attributes()
            .with_title(&config.title)
            // Figure sizes are in logical pixels (MATLAB pixels): at a 2x
            // display scale the window is twice as many device pixels, so
            // apps keep their size instead of painting clipped or halved.
            .with_inner_size(winit::dpi::LogicalSize::new(config.width, config.height))
            .with_resizable(config.resizable)
            .with_maximized(config.maximized);
        let mut bootstrap = WindowBootstrap {
            attributes: Some(attributes),
            window: None,
            error: None,
        };
        event_loop.pump_app_events(Some(std::time::Duration::ZERO), &mut bootstrap);
        if let Some(error) = bootstrap.error {
            return Err(error.into());
        }
        let window = bootstrap
            .window
            .ok_or("Winit did not resume the plot window during initialization")?;

        let mut plot = Self::new_with_window(config, window).await?;
        plot.event_loop = Some(event_loop);
        Ok(plot)
    }

    /// Initialize rendering after the application-owned event loop creates a window.
    pub(in crate::gui) async fn new_with_window(
        config: WindowConfig,
        window: Arc<Window>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        // Reuse shared context when available; fall back to creating a dedicated device otherwise.
        let shared_ctx = crate::context::shared_plot_render_context();
        let (instance, surface, shared_ctx) = if let Some(ctx) = shared_ctx {
            let surface = ctx.instance.create_surface(window.clone())?;
            (ctx.instance.clone(), surface, Some(ctx))
        } else {
            let instance = Arc::new(crate::wgpu_compat::instance_new(wgpu::InstanceDescriptor {
                backends: crate::context::plot_render_backends(),
                ..Default::default()
            }));
            let surface = instance.create_surface(window.clone())?;
            (instance, surface, None)
        };

        let (adapter, access) = if let Some(ctx) = shared_ctx {
            (ctx.adapter, ctx.access)
        } else {
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: Some(&surface),
                    force_fallback_adapter: false,
                })
                .await
                .ok_or("Failed to request adapter")?;

            let (device, queue) = adapter
                .request_device(
                    &crate::wgpu_compat::device_descriptor(
                        Some("RunMat Plot Device"),
                        wgpu::Features::empty(),
                        wgpu::Limits::default(),
                    ),
                    None,
                )
                .await?;

            (
                Arc::new(adapter),
                runmat_accelerate_api::WgpuDeviceAccess::new(device, queue),
            )
        };

        // Configure surface
        let surface_caps = surface.get_capabilities(adapter.as_ref());
        // Theme colors, plot colors and egui are sRGB-encoded values that
        // the browser canvas and image export write unchanged to a non-sRGB
        // target. Use the same kind of target here so a window shows the same
        // colors; an sRGB target would brighten every fill (a dark Figure
        // turned mid-grey).
        let surface_format = surface_caps
            .formats
            .iter()
            .find(|f| !f.is_srgb())
            .copied()
            .unwrap_or(surface_caps.formats[0]);

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: config.width,
            height: config.height,
            present_mode: if config.vsync {
                wgpu::PresentMode::AutoVsync
            } else {
                wgpu::PresentMode::AutoNoVsync
            },
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        let (depth_texture, depth_view) = access.with_shared(|emission| {
            let device = emission.device();
            surface.configure(device, &surface_config);

            // Create depth texture
            let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Depth Texture"),
                size: wgpu::Extent3d {
                    width: config.width,
                    height: config.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });

            let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
            (depth_texture, depth_view)
        })?;

        // Create unified plot renderer
        let mut plot_renderer =
            crate::core::PlotRenderer::new(access.clone(), surface_config).await?;
        plot_renderer.set_theme(crate::styling::current_native_plot_theme_config());
        let plot_overlay = crate::gui::PlotOverlay::new();

        // The overlay context carries the UI font faces and the dark theme.
        let egui_ctx = crate::overlay::ui_font::overlay_context();

        let egui_state = EguiState::new(
            egui_ctx.clone(),
            egui::viewport::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );

        let egui_renderer = access.with_shared(|emission| {
            crate::wgpu_compat::egui_renderer_new(
                emission.device(),
                surface_format,
                None, // egui doesn't need depth buffer
                1,
            )
        })?;

        let app_editor_waker =
            crate::overlay::app_editor::AppEditors::redraw_waker(Arc::clone(&window));
        Ok(Self {
            window,
            event_loop: None,
            plot_renderer,
            plot_overlay,
            surface,
            depth_texture,
            depth_view,
            egui_ctx,
            egui_state,
            egui_renderer,
            config,
            mouse_position: Vec2::ZERO,
            is_mouse_over_plot: true,
            needs_initial_redraw: true,
            pixels_per_point: 1.0,
            mouse_left_down: false,
            active_drag_axes: None,
            close_signal: None,
            presentation_count: Default::default(),
            app_geometry: None,
            app_geometry_scene: None,
            app_wheel_pointer: None,
            on_app_gesture: None,
            context_popup: None,
            context_opening: None,
            context_line: None,
            adapter_flags: adapter.get_downlevel_capabilities().flags,
            native_context_release: None,
            native_menu_key: None,
            app_editor_bindings: Arc::from([]),
            app_editors: crate::overlay::app_editor::AppEditors::default(),
            app_editor_waker,
        })
    }

    /// Add a simple line plot to the scene for testing
    pub fn add_test_plot(&mut self) {
        use crate::core::vertex_utils;

        // Create some test data
        let x_data: Vec<f64> = (0..100).map(|i| i as f64 * 0.1).collect();
        let y_data: Vec<f64> = x_data.iter().map(|x| x.sin()).collect();

        // Create vertices for the line plot
        let vertices =
            vertex_utils::create_line_plot(&x_data, &y_data, Vec4::new(0.0, 0.5, 1.0, 1.0));

        // Create a scene node
        let mut render_data = crate::core::RenderData {
            pipeline_type: PipelineType::Lines,
            vertices,
            indices: None,
            gpu_vertices: None,
            bounds: None,
            material: crate::core::Material::default(),
            draw_calls: vec![crate::core::DrawCall {
                vertex_offset: 0,
                vertex_count: (x_data.len() - 1) * 2, // Each line segment has 2 vertices
                index_offset: None,
                index_count: None,
                instance_count: 1,
            }],
            image: None,
        };

        // Set material color
        render_data.material.albedo = Vec4::new(0.0, 0.5, 1.0, 1.0);

        let node = crate::core::SceneNode {
            id: 0, // Will be set by scene
            name: "Test Line Plot".into(),
            transform: Mat4::IDENTITY,
            visible: true,
            cast_shadows: false,
            receive_shadows: false,
            axes_index: 0,
            figure_series: None,
            parent: None,
            children: Vec::new(),
            render_data: Some(render_data),
            bounds: crate::core::BoundingBox::from_points(
                &x_data
                    .iter()
                    .zip(y_data.iter())
                    .map(|(&x, &y)| Vec3::new(x as f32, y as f32, 0.0))
                    .collect::<Vec<_>>(),
            ),
            lod_levels: Vec::new(),
            current_lod: 0,
            instances: None,
        };

        self.plot_renderer.scene.add_node(node);

        // Fit camera to show the plot
        let bounds_min = Vec3::new(-1.0, -1.5, -1.0);
        let bounds_max = Vec3::new(10.0, 1.5, 1.0);
        self.plot_renderer
            .camera_mut()
            .fit_bounds(bounds_min, bounds_max);
    }

    /// Set the figure to display in this window (clears existing content)
    pub fn set_figure(
        &mut self,
        figure: crate::plots::Figure,
    ) -> Result<(), runmat_accelerate_api::WgpuAccessError> {
        self.set_frame_figure(figure, None, None, Arc::from([]), None)
    }

    pub(super) fn set_frame_figure(
        &mut self,
        figure: crate::plots::Figure,
        scene: Option<SelectedFrameScene>,
        on_app_gesture: Option<super::frame_command::NativeAppGestureSink>,
        editors: Arc<[super::frame_command::NativeAppEditorBinding]>,
        context_popup: Option<crate::plots::app_geometry::ContextPopupResolver>,
    ) -> Result<(), runmat_accelerate_api::WgpuAccessError> {
        self.context_line = None;
        let continues_figure = self
            .app_geometry_scene
            .as_ref()
            .zip(scene.as_ref())
            .is_some_and(|(old, new)| old.figure.shares_lease(&new.figure));
        // drawnow re-sends an unchanged scene: the presented frame, its
        // input identity and an open popup stay as they are.
        let same_scene = self
            .app_geometry_scene
            .as_ref()
            .zip(scene.as_ref())
            .is_some_and(|(old, new)| {
                old.figure.shares_lease(&new.figure) && old.scene.shares_lease(&new.scene)
            });
        let keeps_surface =
            self.context_opening.is_some() && context_popup.is_some() && continues_figure;
        let keep_editor =
            self.app_geometry
                .as_ref()
                .zip(scene.as_ref())
                .is_some_and(|(surface, scene)| {
                    surface.preserves_editor_on(&scene.figure, &scene.scene)
                });
        if keep_editor || same_scene {
            // The editor's prepared successor preserves its exact scene lease.
        } else if keeps_surface {
            if let Some((surface, old)) = self
                .app_geometry
                .as_ref()
                .zip(self.app_geometry_scene.as_ref())
            {
                surface.invalidate_grid_reflow(&old.figure, &old.scene, false);
            }
        } else {
            self.reset_app_geometry(continues_figure);
        }
        self.app_geometry_scene = None;
        self.native_context_release = None;
        self.native_menu_key = None;
        self.on_app_gesture = None;
        self.context_popup = None;
        if !same_scene {
            self.plot_overlay.dismiss_context_popup(&self.egui_ctx);
        }
        self.app_editor_bindings = Arc::from([]);
        // Use the unified plot renderer
        let access = self.plot_renderer.wgpu_renderer.access.clone();
        if let Err(error) =
            access.with_shared(|emission| self.plot_renderer.set_figure(emission, figure))
        {
            self.context_opening = None;
            return Err(error);
        }
        self.plot_overlay
            .set_theme_config(self.plot_renderer.theme.clone());
        self.plot_overlay.apply_theme(&self.egui_ctx);
        self.app_geometry_scene = scene;
        self.on_app_gesture = on_app_gesture;
        self.context_popup = context_popup;
        self.app_editor_bindings = editors;
        Ok(())
    }

    pub(super) fn invalidate_app_geometry(&mut self) {
        self.reset_app_geometry(false);
    }

    fn reset_app_geometry(&mut self, carry_grid_offsets: bool) {
        self.app_wheel_pointer = None;
        self.context_opening = None;
        self.context_line = None;
        self.native_context_release = None;
        self.native_menu_key = None;
        if self.plot_renderer.figure_has_app_grid_axes() {
            self.active_drag_axes = None;
            self.is_mouse_over_plot = false;
        }
        if let Some(surface) = &self.app_geometry {
            match self
                .app_geometry_scene
                .as_ref()
                .filter(|_| carry_grid_offsets)
            {
                Some(scene) => surface.invalidate_grid_reflow(&scene.figure, &scene.scene, true),
                None => surface.invalidate(),
            }
        }
    }

    fn capture_menu_key(&mut self, shortcut: MenuKey) {
        if self.native_menu_key.is_some()
            || self.on_app_gesture.is_none()
            || !self.window.has_focus()
            || (shortcut != MenuKey::OpenContext
                && self
                    .plot_overlay
                    .has_non_menu_keyboard_focus(&self.egui_ctx))
            || self.plot_overlay.has_context_popup()
            || self.context_opening.is_some()
        {
            return;
        }
        self.native_menu_key = (|| {
            let scene = self.app_geometry_scene.as_ref()?;
            let surface = self.app_geometry.as_ref()?;
            if shortcut == MenuKey::OpenContext {
                return surface
                    .focused_context_presentation(&scene.figure, &scene.scene)
                    .map(NativeMenuKey::FocusedContext);
            }
            let bar = self.plot_renderer.last_figure.as_ref()?.app_menu_bar()?;
            match shortcut {
                MenuKey::Accelerator(key) => {
                    bar.active_accelerator(key)?;
                }
                MenuKey::Mnemonic(key) => {
                    if !bar
                        .items()
                        .iter()
                        .any(|item| bar.admits_mnemonic(item.slot, key))
                    {
                        return None;
                    }
                }
                MenuKey::Hints(_) | MenuKey::Dismiss | MenuKey::OpenContext => return None,
            }
            let presented =
                surface.menu_bar_presentation(&scene.figure, &scene.scene, bar.revision())?;
            Some(NativeMenuKey::MenuBar(shortcut, presented))
        })();
    }

    pub(super) fn dismiss_context_popup_and_redraw(&mut self) {
        self.context_opening = None;
        self.context_line = None;
        self.plot_overlay.dismiss_context_popup(&self.egui_ctx);
        self.window.request_redraw();
    }

    fn active_app_viewport(&self) -> Option<(PhysicalSize<u32>, f64)> {
        if self
            .close_signal
            .as_ref()
            .is_some_and(|signal| signal.load(Ordering::Acquire))
        {
            return None;
        }
        let size = self.window.inner_size();
        let scale = self.window.scale_factor();
        (size.width > 0
            && size.height > 0
            && size.width == self.config.width
            && size.height == self.config.height
            && scale.is_finite()
            && scale > 0.0)
            .then_some((size, scale))
    }

    fn queue_app_grid_wheel(&self, delta: &winit::event::MouseScrollDelta) -> bool {
        let queue = || {
            if self.plot_overlay.app_grid_wheel_is_priority_blocked()
                || self.context_opening.is_some()
                || self.active_drag_axes.is_some()
            {
                return None;
            }
            self.active_app_viewport()?;
            let scene = self.app_geometry_scene.as_ref()?;
            let surface = self.app_geometry.as_ref()?;
            let ppp = self.pixels_per_point.max(0.5);
            let point = self.app_wheel_pointer?.map(|coordinate| coordinate / ppp);
            let delta = match delta {
                winit::event::MouseScrollDelta::LineDelta(x, y) => {
                    let unit = f64::from(crate::core::interaction::OVERLAY_WHEEL_POINTS_PER_LINE);
                    [-f64::from(*x) * unit, -f64::from(*y) * unit]
                }
                winit::event::MouseScrollDelta::PixelDelta(delta) => {
                    [-delta.x / f64::from(ppp), -delta.y / f64::from(ppp)]
                }
            };
            Some(surface.queue_grid_wheel(&scene.figure, &scene.scene, point, delta))
        };
        queue().unwrap_or(false)
    }

    pub(super) fn present_explicit_context_popup(
        &mut self,
        request: crate::plots::app_geometry::ProgrammaticContextPopup,
    ) -> Result<
        crate::plots::app_geometry::ProgrammaticPopupReceipt,
        super::frame_command::FrameError,
    > {
        use super::frame_command::FrameError;
        use crate::plots::app_geometry::{
            ProgrammaticPopupReceipt as Receipt, ProgrammaticPopupResolution as Resolved,
        };
        let Some(viewport) = self.active_app_viewport() else {
            return Ok(Receipt::Unavailable);
        };
        let Some(surface) = self.app_geometry.clone() else {
            return Ok(Receipt::Unavailable);
        };
        if !self.app_geometry_scene.as_ref().is_some_and(|scene| {
            scene.figure.shares_lease(request.figure()) && scene.scene.shares_lease(request.scene())
        }) {
            return Ok(Receipt::Unavailable);
        }
        let popup = match request.resolve(&surface) {
            Resolved::Prepared(popup) => popup,
            Resolved::Withdraw(posted) => {
                if !self
                    .plot_overlay
                    .withdraw_context_popup(&self.egui_ctx, &posted)
                {
                    return Ok(Receipt::Unavailable);
                }
                // Withdraw only the matched painted opening. Another
                // pending opening (even for this menu) is not ours to cancel.
                self.render(std::time::Duration::ZERO)
                    .map_err(|error| FrameError::Render(error.to_string()))?;
                return Ok(
                    if self.active_app_viewport() == Some(viewport)
                        && surface.did_withdraw_popup(&posted)
                    {
                        Receipt::Withdrawn
                    } else {
                        Receipt::Unavailable
                    },
                );
            }
            Resolved::OutsideFigure => return Ok(Receipt::OutsideFigure),
            Resolved::NoVisibleItems => return Ok(Receipt::NoVisibleItems),
            Resolved::Retired => return Ok(Receipt::Unavailable),
        };
        let proof = popup.presentation();
        if !self
            .plot_overlay
            .mount_context_popup(&self.egui_ctx, &surface, popup)
        {
            return Ok(Receipt::Unavailable);
        }
        // A committed explicit popup takes over the same renderer slot.
        self.context_opening = None;
        let paint = (|| {
            for _ in 0..2 {
                if self.active_app_viewport() != Some(viewport) {
                    return Ok(Receipt::Unavailable);
                }
                self.render(std::time::Duration::ZERO)
                    .map_err(|error| FrameError::Render(error.to_string()))?;
                if self.active_app_viewport() == Some(viewport)
                    && surface.did_present_popup(&proof)
                    && self.plot_overlay.context_popup_is_current()
                {
                    return Ok(Receipt::Presented);
                }
            }
            Ok(Receipt::Unavailable)
        })();
        if !matches!(&paint, Ok(Receipt::Presented)) {
            self.dismiss_context_popup_and_redraw();
        }
        paint
    }

    pub(super) fn present_grid_scroll(
        &mut self,
        request: crate::plots::app_geometry::GridScrollRequest,
    ) -> Result<bool, super::frame_command::FrameError> {
        use super::frame_command::FrameError;
        let Some(viewport) = self.active_app_viewport() else {
            return Ok(false);
        };
        let Some(surface) = self.app_geometry.clone() else {
            return Ok(false);
        };
        if !self.app_geometry_scene.as_ref().is_some_and(|scene| {
            scene.figure.shares_lease(request.figure()) && scene.scene.shares_lease(request.scene())
        }) || !surface.queue_programmatic_grid_scroll(&request)
        {
            return Ok(false);
        }
        let access = self.plot_renderer.wgpu_renderer.access.clone();
        match access
            .with_shared(|emission| self.render_with_emission(emission))
            .map_err(|error| FrameError::Render(error.to_string()))?
        {
            Err(WindowRenderError::GridScrollRetired) => return Ok(false),
            Err(error) => return Err(FrameError::Render(error.to_string())),
            Ok(()) => {}
        }
        if self.active_app_viewport() == Some(viewport)
            && surface.did_present_programmatic_grid_scroll(&request)
        {
            Ok(true)
        } else {
            Err(FrameError::Render(
                "the exact Grid scroll frame was not acknowledged".into(),
            ))
        }
    }

    /// Attach a signal that lets external callers request the window to close.
    pub fn install_close_signal(&mut self, signal: Arc<AtomicBool>) {
        self.close_signal = Some(signal);
    }

    /// A read-only witness that can be observed while `run` owns this window.
    pub fn presentation_count(&self) -> super::window::PresentationCount {
        self.presentation_count.clone()
    }

    /// Run the interactive plot window event loop
    pub async fn run(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let mut event_loop = self
            .event_loop
            .take()
            .ok_or("Event loop already consumed")?;
        let mut runner = WindowRunner {
            close_signal: self.close_signal.clone(),
            last_render_time: Instant::now(),
            modifiers: winit::keyboard::ModifiersState::empty(),
            plot: self,
        };
        // Initialization already entered this event loop to create the window.
        // Continue that same application with the pumping API: switching to
        // run_app would start it again while macOS still considers it running.
        // Handle redraws synchronously in the callbacks and bound idle waits
        // so an external close signal does not depend on another window event.
        loop {
            match event_loop
                .pump_app_events(Some(std::time::Duration::from_millis(16)), &mut runner)
            {
                PumpStatus::Continue => {}
                PumpStatus::Exit(0) => break,
                PumpStatus::Exit(code) => {
                    return Err(std::io::Error::other(format!(
                        "Plot event loop exited with status {code}"
                    ))
                    .into());
                }
            }
        }
        Ok(())
    }

    pub(in crate::gui) fn handle_event(
        &mut self,
        event: Event<()>,
        target: &ActiveEventLoop,
        last_render_time: &mut Instant,
        close_signal: &Option<Arc<AtomicBool>>,
        modifiers: &mut winit::keyboard::ModifiersState,
    ) {
        let window = self.window.clone();
        {
            if let Some(signal) = close_signal.as_ref() {
                if signal.load(Ordering::Relaxed) {
                    target.exit();
                    return;
                }
            }
            target.set_control_flow(winit::event_loop::ControlFlow::Wait);

            // Handle egui events and record consumption
            let mut repaint = false;
            let mut egui_consumed = false;
            if let Event::WindowEvent {
                window_id,
                ref event,
            } = event
            {
                if window_id == window.id()
                    && matches!(
                        event,
                        WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. }
                    )
                {
                    self.reset_app_geometry(true);
                }
                if window_id == window.id()
                    && matches!(
                        event,
                        WindowEvent::MouseInput {
                            state: winit::event::ElementState::Pressed,
                            ..
                        } | WindowEvent::Focused(false)
                            | WindowEvent::CursorLeft { .. }
                            | WindowEvent::Moved(_)
                    )
                {
                    self.context_opening = None;
                    self.context_line = None;
                }
                if window_id == window.id() && matches!(event, WindowEvent::MouseWheel { .. }) {
                    self.context_line = None;
                }
                if window_id == window.id()
                    && matches!(
                        event,
                        WindowEvent::Focused(false)
                            | WindowEvent::CursorLeft { .. }
                            | WindowEvent::Moved(_)
                    )
                {
                    self.native_context_release = None;
                }
                if window_id == window.id() {
                    match event {
                        WindowEvent::CursorMoved { position, .. } => {
                            self.app_wheel_pointer = Some([position.x as f32, position.y as f32]);
                        }
                        WindowEvent::CursorLeft { .. } | WindowEvent::Moved(_) => {
                            self.app_wheel_pointer = None;
                        }
                        WindowEvent::Focused(false) => {
                            self.app_wheel_pointer = None;
                            self.native_menu_key = None;
                        }
                        WindowEvent::MouseWheel { delta, .. }
                            if !modifiers.control_key()
                                && !modifiers.super_key()
                                && self.queue_app_grid_wheel(delta) =>
                        {
                            window.request_redraw();
                            return;
                        }
                        WindowEvent::KeyboardInput {
                            event: key,
                            is_synthetic: false,
                            ..
                        } if key.state == winit::event::ElementState::Pressed && !key.repeat => {
                            if let Some(key) = menu_key(key, *modifiers) {
                                self.capture_menu_key(key);
                                repaint |= self.native_menu_key.is_some();
                            }
                        }
                        _ => {}
                    }
                }
                let capture_release = window_id == window.id()
                    && self.app_geometry_scene.is_some()
                    && matches!(
                        event,
                        WindowEvent::MouseInput {
                            button: winit::event::MouseButton::Right,
                            state: winit::event::ElementState::Released,
                            ..
                        }
                    );
                let first_event = self.egui_state.egui_input().events.len();
                let response = self.egui_state.on_window_event(&window, event);
                if capture_release {
                    let release = match self.egui_state.egui_input().events.get(first_event..) {
                        Some(
                            [egui::Event::PointerButton {
                                pos,
                                button: egui::PointerButton::Secondary,
                                pressed: false,
                                ..
                            }],
                        ) => NativeContextSpace::capture(&window, &self.egui_ctx).map(|space| {
                            NativeContextRelease {
                                point: [pos.x, pos.y],
                                space,
                            }
                        }),
                        _ => None,
                    };
                    self.native_context_release = release;
                }
                repaint |= response.repaint;
                egui_consumed = response.consumed;
            }
            if repaint {
                window.request_redraw();
            }

            match event {
                winit::event::Event::WindowEvent {
                    window_id,
                    event: winit::event::WindowEvent::ModifiersChanged(mods),
                } if window_id == window.id() => *modifiers = mods.state(),
                winit::event::Event::WindowEvent {
                    window_id,
                    event: winit::event::WindowEvent::CloseRequested,
                } if window_id == window.id() => {
                    target.exit();
                }

                winit::event::Event::WindowEvent {
                    window_id,
                    event: winit::event::WindowEvent::Resized(new_size),
                } if window_id == window.id() => {
                    // Resize surface and depth texture
                    if new_size.width > 0 && new_size.height > 0 {
                        self.resize(new_size.width, new_size.height);
                        window.request_redraw();
                    }
                }

                winit::event::Event::WindowEvent {
                    window_id,
                    event: winit::event::WindowEvent::ScaleFactorChanged { .. },
                } if window_id == window.id() => window.request_redraw(),

                winit::event::Event::WindowEvent {
                    window_id,
                    event: winit::event::WindowEvent::RedrawRequested,
                } if window_id == window.id() => {
                    let now = Instant::now();
                    let dt = now - *last_render_time;
                    *last_render_time = now;

                    match self.render(dt) {
                        Ok(_) => {}
                        Err(WindowRenderError::Surface(wgpu::SurfaceError::Lost)) => {
                            self.resize(self.config.width, self.config.height)
                        }
                        Err(WindowRenderError::Surface(wgpu::SurfaceError::OutOfMemory)) => {
                            target.exit()
                        }
                        Err(e) => eprintln!("Render error: {e:?}"),
                    }
                }

                // Exit on Escape key for quick UX
                winit::event::Event::WindowEvent {
                    window_id,
                    event:
                        winit::event::WindowEvent::KeyboardInput {
                            event: key_event, ..
                        },
                } if window_id == window.id() => {
                    if key_event.state == winit::event::ElementState::Pressed && !key_event.repeat {
                        if let winit::keyboard::PhysicalKey::Code(
                            winit::keyboard::KeyCode::Escape,
                        ) = key_event.physical_key
                        {
                            if self.plot_overlay.dismiss_menu_bar(&self.egui_ctx) {
                                window.request_redraw();
                            } else if !self.app_editors.captures_escape() {
                                target.exit();
                            }
                        }
                        // macOS-like Command+Q (and Ctrl+Q on other platforms) to quit
                        if let Some(text) = key_event.text {
                            if text == "\u{11}" { /* ignore control chars */ }
                        }
                        // Handle Q with Command or Control modifier
                        if let winit::keyboard::PhysicalKey::Code(winit::keyboard::KeyCode::KeyQ) =
                            key_event.physical_key
                        {
                            if modifiers.super_key() || modifiers.control_key() {
                                target.exit();
                            }
                        }
                    }
                }

                winit::event::Event::WindowEvent {
                    window_id,
                    event: winit::event::WindowEvent::MouseInput { button, state, .. },
                } if window_id == window.id() => {
                    // Allow interactions inside plot even if egui reports consumed elsewhere
                    let mut route = !egui_consumed;
                    if let Some(plot_rect) = self.plot_overlay.plot_area() {
                        let ppp = self.pixels_per_point.max(0.5);
                        let mx = self.mouse_position.x;
                        let my = self.mouse_position.y;
                        let px_min_x = plot_rect.min.x * ppp;
                        let px_min_y = plot_rect.min.y * ppp;
                        let px_w = plot_rect.width() * ppp;
                        let px_h = plot_rect.height() * ppp;
                        if mx >= px_min_x
                            && mx <= px_min_x + px_w
                            && my >= px_min_y
                            && my <= px_min_y + px_h
                        {
                            route = true;
                            if let Some(tb) = self.plot_overlay.toolbar_rect() {
                                if my >= tb.min.y * ppp && my <= tb.max.y * ppp {
                                    route = false;
                                }
                            }
                        }
                    }
                    let ppp = self.pixels_per_point.max(0.5);
                    let pointer =
                        egui::pos2(self.mouse_position.x / ppp, self.mouse_position.y / ppp);
                    if state == winit::event::ElementState::Pressed
                        && self.on_app_gesture.is_some()
                        && self.plot_overlay.app_control_contains(pointer)
                    {
                        route = false;
                    }
                    if route {
                        // Track left button state to avoid stray pan starts
                        use winit::event::{ElementState, MouseButton};
                        if button == MouseButton::Left {
                            self.mouse_left_down = state == ElementState::Pressed;
                        }
                        self.handle_mouse_input(button, state);
                        window.request_redraw();
                    }
                }

                winit::event::Event::WindowEvent {
                    window_id,
                    event: winit::event::WindowEvent::CursorMoved { position, .. },
                } if window_id == window.id() => {
                    let mut route = !egui_consumed;
                    if let Some(plot_rect) = self.plot_overlay.plot_area() {
                        let ppp = self.pixels_per_point.max(0.5);
                        let mx = position.x as f32;
                        let my = position.y as f32;
                        let px_min_x = plot_rect.min.x * ppp;
                        let px_min_y = plot_rect.min.y * ppp;
                        let px_w = plot_rect.width() * ppp;
                        let px_h = plot_rect.height() * ppp;
                        if mx >= px_min_x
                            && mx <= px_min_x + px_w
                            && my >= px_min_y
                            && my <= px_min_y + px_h
                        {
                            route = true;
                        }
                    }
                    if route {
                        self.handle_mouse_move(position);
                        window.request_redraw();
                    }
                }

                winit::event::Event::WindowEvent {
                    window_id,
                    event: winit::event::WindowEvent::MouseWheel { delta, .. },
                } if window_id == window.id() => {
                    let mut route = !egui_consumed;
                    if let Some(plot_rect) = self.plot_overlay.plot_area() {
                        let ppp = self.pixels_per_point.max(0.5);
                        let mx = self.mouse_position.x;
                        let my = self.mouse_position.y;
                        let px_min_x = plot_rect.min.x * ppp;
                        let px_min_y = plot_rect.min.y * ppp;
                        let px_w = plot_rect.width() * ppp;
                        let px_h = plot_rect.height() * ppp;
                        if mx >= px_min_x
                            && mx <= px_min_x + px_w
                            && my >= px_min_y
                            && my <= px_min_y + px_h
                        {
                            route = true;
                        }
                    }
                    if route {
                        self.handle_mouse_scroll(delta);
                        window.request_redraw();
                    }
                }

                winit::event::Event::AboutToWait => {
                    // Always request the first redraw; afterwards, only redraw when needed
                    if self.needs_initial_redraw || repaint {
                        self.needs_initial_redraw = false;
                        window.request_redraw();
                    }
                }

                _ => {}
            }
        }
    }

    /// Handle window resize
    fn resize(&mut self, width: u32, height: u32) {
        self.reset_app_geometry(true);
        let access = self.plot_renderer.wgpu_renderer.access.clone();
        if let Err(error) =
            access.with_shared(|emission| self.resize_with_emission(emission, width, height))
        {
            log::error!("plot window resize could not access its GPU device: {error}");
        }
    }

    fn resize_with_emission(
        &mut self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
        width: u32,
        height: u32,
    ) {
        if width == 0 || height == 0 {
            return; // Skip invalid sizes that could cause crashes
        }

        self.config.width = width;
        self.config.height = height;

        // Recreate surface configuration with error handling
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: self.plot_renderer.wgpu_renderer.surface_config.format,
            width,
            height,
            present_mode: if self.config.vsync {
                wgpu::PresentMode::AutoVsync
            } else {
                wgpu::PresentMode::AutoNoVsync
            },
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };

        // Update renderer's surface config
        self.plot_renderer.wgpu_renderer.surface_config = surface_config.clone();
        self.surface.configure(emission.device(), &surface_config);

        // Recreate depth texture
        self.depth_texture = emission.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("Depth Texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        self.depth_view = self
            .depth_texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        if self.plot_renderer.figure_requires_axes_layout() {
            if let Some(plot_rect) = self.plot_overlay.plot_area() {
                self.update_subplot_camera_aspects_for_rect(plot_rect);
            }
        } else {
            self.plot_renderer
                .camera_mut()
                .update_aspect_ratio(width as f32 / height as f32);
        }
    }

    /// Render a frame
    pub(in crate::gui) fn render(
        &mut self,
        _dt: std::time::Duration,
    ) -> Result<(), WindowRenderError> {
        // Do not start another frame while this exact presentation is being
        // inspected. Poll outside WGPU's lexical emission; the window's
        // existing redraw path supplies native progress and the map waker.
        if self.active_app_viewport().is_none() {
            self.context_line = None;
        }
        if let Some(mut line) = self.context_line.take() {
            let wake = std::task::Waker::from(Arc::new(ContextOpeningRedraw(self.window.clone())));
            match line.poll(&mut std::task::Context::from_waker(&wake)) {
                std::task::Poll::Pending => {
                    self.context_line = Some(line);
                    self.window.request_redraw();
                    return Ok(());
                }
                std::task::Poll::Ready(Some(trigger)) => {
                    if let Some((surface, request)) = self.app_geometry.clone().zip(
                        self.context_popup
                            .as_ref()
                            .and_then(|resolve| resolve(trigger)),
                    ) {
                        self.activate_context_request(&surface, request);
                    }
                }
                std::task::Poll::Ready(None) => {}
            }
        }
        let access = self.plot_renderer.wgpu_renderer.access.clone();
        access.with_shared(|emission| self.render_with_emission(emission))?
    }

    fn activate_context_request(
        &mut self,
        surface: &crate::plots::app_geometry::AppGeometrySurface,
        request: ContextPopupRequest,
    ) {
        self.dismiss_context_popup_and_redraw();
        match request {
            ContextPopupRequest::Ready(popup) => {
                self.plot_overlay
                    .mount_context_popup(&self.egui_ctx, surface, popup);
            }
            ContextPopupRequest::Opening(opening) => self.context_opening = Some(opening),
        }
    }

    fn render_with_emission(
        &mut self,
        emission: &runmat_accelerate_api::WgpuEmission<'_>,
    ) -> Result<(), WindowRenderError> {
        if self.app_geometry_scene.is_some() {
            // An open ticket or queued frame can win before winit delivers
            // Resized (e.g. when the compositor maximizes a new window).
            // Use the live physical viewport for this selected frame.
            let size = self.window.inner_size();
            if size.width > 0
                && size.height > 0
                && (size.width, size.height) != (self.config.width, self.config.height)
            {
                self.reset_app_geometry(true);
                self.resize_with_emission(emission, size.width, size.height);
            }
        }
        let menu_key = self.native_menu_key.take().and_then(|request| {
            if !self.window.has_focus()
                || self.plot_overlay.has_context_popup()
                || self.context_opening.is_some()
            {
                return None;
            }
            let scene = self.app_geometry_scene.as_ref()?;
            match request {
                NativeMenuKey::MenuBar(key, presented) => {
                    if self
                        .plot_overlay
                        .has_non_menu_keyboard_focus(&self.egui_ctx)
                    {
                        return None;
                    }
                    let bar = self.plot_renderer.last_figure.as_ref()?.app_menu_bar()?;
                    presented
                        .admits(&scene.figure, &scene.scene, bar.revision())
                        .then_some(key)
                }
                NativeMenuKey::FocusedContext(presented) => presented
                    .admits(&scene.figure, &scene.scene)
                    .then_some(MenuKey::OpenContext),
            }
        });
        let app_frame = self
            .app_geometry
            .as_ref()
            .zip(self.app_geometry_scene.as_ref())
            .and_then(|(surface, scene)| {
                let Some(viewport) = self.active_app_viewport() else {
                    surface.invalidate_grid_reflow(&scene.figure, &scene.scene, true);
                    return None;
                };
                let attempt = surface.begin_with_grid_viewports(
                    &scene.figure,
                    &scene.scene,
                    scene.grid_viewports.as_ref(),
                )?;
                Some((
                    surface.clone(),
                    attempt,
                    viewport,
                    self.on_app_gesture.clone(),
                ))
            });
        // Get the next frame
        let output = self.surface.get_current_texture()?;
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        // Camera updates will be handled by simple interaction code

        // Create command encoder
        let mut encoder =
            emission
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Render Encoder"),
                });

        // Render egui
        let raw_input = self.egui_state.take_egui_input(&self.window);
        let native_context_release = self.native_context_release.take().and_then(|release| {
            let space = NativeContextSpace::capture(&self.window, &self.egui_ctx)?;
            if space != release.space {
                return None;
            }
            Some((release.point, space.screen_location(release.point)?))
        });

        // Get UI data before borrowing
        let scene_stats = self.plot_renderer.scene.statistics();
        let _camera_pos = self
            .plot_renderer
            .axes_camera(0)
            .unwrap_or_else(|| self.plot_renderer.camera())
            .position;

        // Track the plot area for WGPU rendering
        let mut plot_area: Option<egui::Rect> = None;
        let mut app_geometry = AppFrameGeometry::default();
        let mut ordered_axes = Vec::new();
        let mut app_activation = None;
        let mut menu_activation = None;
        let mut sampled_line = None;
        let popup_was_open = self.plot_overlay.has_context_popup();
        let editor_epoch = app_frame
            .as_ref()
            .and_then(|(_, attempt, _, _)| attempt.editor_epoch());
        self.app_editors
            .begin_frame(editor_epoch, &self.app_editor_waker, &self.egui_ctx);

        // Ensure data bounds are current before drawing overlay (keeps axes in sync with render)
        let _ = self.plot_renderer.calculate_data_bounds();

        let full_output = self.egui_ctx.run(raw_input, |ctx| {
            // Use PlotOverlay for plot controls and annotations.
            let has_per_axes_grid = self.plot_renderer.last_figure.as_ref().is_some_and(|fig| {
                let axes_count = fig.axes_count();
                (0..axes_count).any(|idx| {
                    self.plot_renderer.overlay_show_grid_for_axes(idx)
                        || self.plot_renderer.overlay_show_minor_grid_for_axes(idx)
                })
            });
            let overlay_config = OverlayConfig {
                // Grid drawn under data in WGPU; overlay handles axes/labels/titles only
                show_grid: self.plot_renderer.overlay_show_grid()
                    || self.plot_renderer.overlay_show_minor_grid()
                    || has_per_axes_grid,
                // An app Figure (uifigure) has no plot toolbar; an ordinary
                // Figure shows it once it shows its axes.
                show_toolbar: self.plot_renderer.last_figure.as_ref().is_none_or(|fig| {
                    fig.kind() != crate::plots::figure::FigureKind::Ui
                        && fig.draws_default_plot_area()
                }),
                show_axes: true,
                show_title: true,
                title: self.plot_renderer.overlay_title().cloned(),
                x_label: self.plot_renderer.overlay_x_label().cloned(),
                y_label: self.plot_renderer.overlay_y_label().cloned(),
                ..Default::default()
            };
            let overlay_metrics = OverlayMetrics {
                vertex_count: scene_stats.total_vertices,
                triangle_count: scene_stats.total_triangles,
                render_time_ms: 0.0, // TODO: Add timing
                fps: 60.0,           // TODO: Calculate actual FPS
            };

            let app_input = app_frame
                .as_ref()
                .and_then(|(_, attempt, _, sink)| sink.as_ref().map(|_| (attempt, true)));
            let frame_info = self.plot_overlay.render_app_frame_with_editors(
                ctx,
                &mut self.plot_renderer,
                &overlay_config,
                overlay_metrics,
                app_input,
                menu_key,
                |ui, frame, bounds, clip, layer, geometry| {
                    self.app_editors.paint(
                        ui,
                        frame,
                        bounds,
                        clip,
                        layer,
                        geometry,
                        &self.app_editor_bindings,
                    )
                },
            );
            plot_area = frame_info.plot_area;
            app_geometry = frame_info.app_geometry;
            ordered_axes = frame_info.ordered_axes;
            app_activation = frame_info.app_activation;
            menu_activation = frame_info.menu_activation;
        });
        if let Some((point, screen)) =
            native_context_release.filter(|_| full_output.pixels_per_point == 1.0)
        {
            app_geometry
                .secondary_contacts
                .record_native_release(point, screen);
        }
        // Update pixels-per-point for input mapping and calculate data bounds
        let ppp_now = full_output.pixels_per_point;
        if ppp_now > 0.0 {
            // store for later mapping
            // SAFETY: field exists in window struct
            self.pixels_per_point = ppp_now;
        }
        // Calculate data bounds (kept for potential overlay/tick use)
        let _data_bounds = self.plot_renderer.data_bounds();

        // Handle toolbar actions requested by overlay
        let (save_png, save_svg, reset_view, toggle_grid_opt, toggle_legend_opt) =
            self.plot_overlay.take_toolbar_actions();
        if let Some(show) = toggle_grid_opt {
            // mutate last_figure and overlay flag
            if let Some(mut fig) = self.plot_renderer.last_figure.clone() {
                let axes_count = fig.axes_count();
                for idx in 0..axes_count {
                    fig.set_axes_grid_enabled(idx, show);
                }
                self.plot_renderer.set_figure(emission, fig);
            }
        }
        if let Some(show) = toggle_legend_opt {
            if let Some(mut fig) = self.plot_renderer.last_figure.clone() {
                fig.legend_enabled = show;
                self.plot_renderer.set_figure(emission, fig);
            }
        }
        if reset_view {
            // Refit camera to data (explicit Fit Extents)
            self.plot_renderer.fit_extents();
        }
        if save_png || save_svg {
            if save_svg {
                warn!("SVG export is no longer supported");
            }
            // OS Save Dialog to select path
            #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
            {
                if save_png {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("PNG Image", &["png"])
                        .set_file_name("plot.png")
                        .save_file()
                    {
                        let mut fig_for_save = self.plot_renderer.export_figure_clone();
                        let _ = std::thread::spawn(move || {
                            let rt = tokio::runtime::Builder::new_current_thread()
                                .enable_all()
                                .build();
                            if let Ok(rt) = rt {
                                rt.block_on(async move {
                                    if let Ok(exporter) =
                                        crate::export::image::ImageExporter::new().await
                                    {
                                        let _ = exporter.export_png(&mut fig_for_save, &path).await;
                                    }
                                });
                            }
                        });
                    }
                }
            }
            #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
            {
                // Fallback to temp directory
                if save_png {
                    let mut fig = self.plot_renderer.export_figure_clone();
                    let tmp = std::env::temp_dir().join("runmat_export.png");
                    let _ = std::thread::spawn(move || {
                        let rt = tokio::runtime::Builder::new_current_thread()
                            .enable_all()
                            .build();
                        if let Ok(rt) = rt {
                            rt.block_on(async move {
                                if let Ok(exporter) =
                                    crate::export::image::ImageExporter::new().await
                                {
                                    let _ = exporter.export_png(&mut fig, &tmp).await;
                                }
                            });
                        }
                    });
                }
            }
        }

        // Now we have the plot area, update camera and WGPU rendering accordingly
        if let Some(plot_rect) = plot_area {
            // Update subplot-aware camera aspect ratios to match the visible plot rectangles.
            self.update_subplot_camera_aspects_for_rect(plot_rect);
        }

        self.egui_state
            .handle_platform_output(&self.window, full_output.platform_output);

        let composed_axes = self.plot_renderer.figure_has_app_grid_axes();
        let grid_config = crate::core::plot_renderer::PlotRenderConfig {
            theme: self.plot_renderer.theme.clone(),
            background_color: self
                .plot_renderer
                .theme
                .build_theme()
                .get_background_color(),
            msaa_samples: 4,
            ..Default::default()
        };
        let shapes = crate::overlay::ordered_axes::prepare(
            emission,
            &mut encoder,
            &mut self.plot_renderer,
            &mut self.egui_renderer,
            &grid_config,
            full_output.pixels_per_point,
            [self.config.width, self.config.height],
            full_output.shapes,
            ordered_axes,
        )
        .map_err(|error| WindowRenderError::AxisComposition(error.to_string()))?;
        let tris = self
            .egui_ctx
            .tessellate(shapes, full_output.pixels_per_point);
        for (id, image_delta) in &full_output.textures_delta.set {
            self.egui_renderer.update_texture(
                emission.device(),
                emission.queue(),
                *id,
                image_delta,
            );
        }

        let egui_prepare_commands = self.egui_renderer.update_buffers(
            emission.device(),
            emission.queue(),
            &mut encoder,
            &tris,
            &egui_wgpu::ScreenDescriptor {
                size_in_pixels: [self.config.width, self.config.height],
                pixels_per_point: full_output.pixels_per_point,
            },
        );

        // A Figure with no plot area (app controls only) still fills the
        // window with its theme background before the overlay draws.
        if plot_area.is_none() {
            let bg = self
                .plot_renderer
                .theme
                .build_theme()
                .get_background_color();
            let clear_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("runmat-window-figure-clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: bg.x as f64,
                            g: bg.y as f64,
                            b: bg.z as f64,
                            a: bg.w as f64,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            drop(clear_pass);
        }

        // First render the plot data into the scissored viewport (MSAA-friendly)
        if let Some(plot_rect) = plot_area {
            // Use egui's pixels-per-point for exact device pixel mapping
            let ppp = self.pixels_per_point.max(0.5);
            let expected_axes = self.plot_renderer.figure_axes_count().max(1);
            let axes_plot_rects = if self.plot_renderer.figure_requires_axes_layout() {
                if self.plot_overlay.axes_plot_rects().len() == expected_axes {
                    self.plot_overlay.axes_plot_rects().to_vec()
                } else {
                    self.plot_overlay.compute_subplot_plot_rects_snapped(
                        plot_rect,
                        &self.plot_renderer,
                        1.0,
                        ppp,
                    )
                }
            } else {
                vec![PlotOverlay::snap_rect_to_pixels(plot_rect, ppp)]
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
            let primary_rect = axes_plot_rects.first().copied().unwrap_or(plot_rect);
            let vx = (primary_rect.min.x * ppp).round();
            let vy = (primary_rect.min.y * ppp).round();
            let vw = (primary_rect.width() * ppp).round().max(1.0);
            let vh = (primary_rect.height() * ppp).round().max(1.0);

            // Clamp to surface dimensions
            let sw = self.config.width as f32;
            let sh = self.config.height as f32;
            let cvx = vx.max(0.0);
            let cvy = vy.max(0.0);
            let mut cvw = vw;
            let mut cvh = vh;
            if cvx + cvw > sw {
                cvw = (sw - cvx).max(1.0);
            }
            if cvy + cvh > sh {
                cvh = (sh - cvy).max(1.0);
            }

            // Scissor rectangle is specified in physical pixels as u32
            let scissor = (cvx as u32, cvy as u32, cvw as u32, cvh as u32);

            {
                let bg = self
                    .plot_renderer
                    .theme
                    .build_theme()
                    .get_background_color();
                let clear_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("runmat-window-overlay-clear"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: bg.x as f64,
                                g: bg.y as f64,
                                b: bg.z as f64,
                                a: bg.w as f64,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    occlusion_query_set: None,
                    timestamp_writes: None,
                });
                drop(clear_pass);
            }

            // If this figure has multiple displayed axes, render each through its viewport.
            if composed_axes {
                // Mounted axes are already encoded as ordered egui tiles.
            } else if axes_plot_rects.len() > 1 {
                let mut viewports: Vec<(u32, u32, u32, u32)> = Vec::new();
                let mut hovered_axes: Option<usize> = None;
                // Detect hovered subplot for camera interaction
                let mouse_pos = self.mouse_position;
                for (i, r) in axes_plot_rects.iter().enumerate() {
                    if !r.is_positive() {
                        viewports.push((0, 0, 0, 0));
                        continue;
                    }
                    let rx = (r.min.x * ppp).round();
                    let ry = (r.min.y * ppp).round();
                    let rw = (r.width() * ppp).round().max(1.0);
                    let rh = (r.height() * ppp).round().max(1.0);
                    // clamp each to surface
                    let svx = rx.max(0.0);
                    let svy = ry.max(0.0);
                    let mut svw = rw;
                    let mut svh = rh;
                    if svx + svw > sw {
                        svw = (sw - svx).max(1.0);
                    }
                    if svy + svh > sh {
                        svh = (sh - svy).max(1.0);
                    }
                    debug!(
                        target: "runmat_plot.axes_viewport_native",
                        axes_index = i,
                        viewport_x = svx as u32,
                        viewport_y = svy as u32,
                        viewport_w = svw as u32,
                        viewport_h = svh as u32,
                        content_min_x = r.min.x,
                        content_min_y = r.min.y,
                        content_max_x = r.max.x,
                        content_max_y = r.max.y,
                        pixels_per_point = ppp,
                        "prepared native subplot viewport"
                    );
                    viewports.push((svx as u32, svy as u32, svw as u32, svh as u32));

                    if hovered_axes.is_none() && self.plot_renderer.figure_axes_is_live(i) {
                        let px_min_x = rx;
                        let px_min_y = ry;
                        if mouse_pos.x >= px_min_x
                            && mouse_pos.x <= px_min_x + rw
                            && mouse_pos.y >= px_min_y
                            && mouse_pos.y <= px_min_y + rh
                        {
                            hovered_axes = Some(i);
                        }
                    }
                }
                // Do not overwrite per-axes cameras; keep their independent state for interaction
                let subplot_cfg = crate::core::plot_renderer::PlotRenderConfig {
                    width: self.plot_renderer.wgpu_renderer.surface_config.width.max(1),
                    height: self
                        .plot_renderer
                        .wgpu_renderer
                        .surface_config
                        .height
                        .max(1),
                    msaa_samples: 4,
                    theme: self.plot_renderer.theme.clone(),
                    background_color: self
                        .plot_renderer
                        .theme
                        .build_theme()
                        .get_background_color(),
                    ..Default::default()
                };
                let _ = self.plot_renderer.render_axes_to_viewports(
                    emission,
                    &mut encoder,
                    &view,
                    &viewports,
                    4,
                    &subplot_cfg,
                );
            } else {
                debug!(
                    target: "runmat_plot.axes_viewport_native",
                    axes_index = 0,
                    viewport_x = scissor.0,
                    viewport_y = scissor.1,
                    viewport_w = scissor.2,
                    viewport_h = scissor.3,
                    content_min_x = primary_rect.min.x,
                    content_min_y = primary_rect.min.y,
                    content_max_x = primary_rect.max.x,
                    content_max_y = primary_rect.max.y,
                    pixels_per_point = ppp,
                    "prepared native single-axes viewport"
                );
                // Single axes fallback: Render into the scissored viewport using camera path
                let cfg = crate::core::plot_renderer::PlotRenderConfig {
                    width: scissor.2,
                    height: scissor.3,
                    msaa_samples: 4,
                    theme: self.plot_renderer.theme.clone(),
                    background_color: self
                        .plot_renderer
                        .theme
                        .build_theme()
                        .get_background_color(),
                    ..Default::default()
                };
                let cam = self.plot_renderer.camera().clone();
                if ppp == full_output.pixels_per_point {
                    app_geometry.secondary.line_camera =
                        LineContactCamera::new(scissor, ppp, &cam, cfg.depth_mode);
                }
                let pixel = self
                    .context_popup
                    .as_ref()
                    .and_then(|_| app_frame.as_ref()?.1.line_pixel(&app_geometry));
                if let Some(pixel) = pixel {
                    sampled_line = self
                        .plot_renderer
                        .render_camera_to_viewport_with_line_sample(
                            emission,
                            self.adapter_flags,
                            &mut encoder,
                            &view,
                            scissor,
                            &cfg,
                            &cam,
                            0,
                            true,
                            pixel,
                        )
                        .ok()
                        .and_then(|(_, capture)| capture);
                } else {
                    let _ = self.plot_renderer.render_camera_to_viewport(
                        emission,
                        &mut encoder,
                        &view,
                        scissor,
                        &cfg,
                        &cam,
                        0,
                        true,
                    );
                }
            }
        }

        // Then render the UI overlay on top (legend, labels, etc.)
        {
            let mut render_pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Egui Render Pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    occlusion_query_set: None,
                    timestamp_writes: None,
                })
                .forget_lifetime();
            self.egui_renderer.render(
                &mut render_pass,
                &tris,
                &egui_wgpu::ScreenDescriptor {
                    size_in_pixels: [self.config.width, self.config.height],
                    pixels_per_point: full_output.pixels_per_point,
                },
            );
        }

        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        if app_frame.as_ref().is_some_and(|(_, attempt, viewport, _)| {
            !attempt.grid_request_admits_paint(|| self.active_app_viewport() == Some(*viewport))
        }) {
            return Err(WindowRenderError::GridScrollRetired);
        }
        // Submit commands
        emission.queue().submit(
            egui_prepare_commands
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        output.present();
        if let Some((surface, attempt, viewport, input)) = app_frame {
            if self.active_app_viewport() == Some(viewport) {
                let prime = attempt.input_epoch().is_none() && input.is_some();
                if let Some(gesture) = surface.acknowledge_frame(
                    attempt,
                    app_geometry,
                    app_activation,
                    menu_activation,
                ) {
                    if let Some((input, gesture)) = input.zip(gesture) {
                        self.plot_overlay
                            .settle_menu_selection(&self.egui_ctx, &gesture);
                        input(gesture);
                    }
                    if let Some(scene) = &self.app_geometry_scene {
                        if self.app_editors.after_present(
                            &self.egui_ctx,
                            &surface,
                            &scene.figure,
                            &scene.scene,
                            &self.app_editor_bindings,
                        ) {
                            self.window.request_redraw();
                        }
                    }
                }
                if let Some(sample) = sampled_line {
                    if let Some(selected) = self.app_geometry_scene.as_ref() {
                        if let Some(trigger) = surface.take_line_context_trigger(
                            &selected.figure,
                            &selected.scene,
                            sample.pixel(),
                        ) {
                            self.context_line = PendingLineContext::new(trigger, sample);
                            self.window.request_redraw();
                        }
                    }
                }
                if let Some(request) = self
                    .app_geometry_scene
                    .as_ref()
                    .zip(self.context_popup.as_ref())
                    .and_then(|(selected, resolve)| {
                        resolve(surface.take_context_trigger(&selected.figure, &selected.scene)?)
                    })
                {
                    self.activate_context_request(&surface, request);
                }
                if let Some(opening) = self.context_opening.as_mut() {
                    let wake =
                        std::task::Waker::from(Arc::new(ContextOpeningRedraw(self.window.clone())));
                    let mut cx = std::task::Context::from_waker(&wake);
                    if let std::task::Poll::Ready(popup) = opening.poll(&surface, &mut cx) {
                        self.context_opening = None;
                        if let Some(popup) = popup {
                            if self.plot_overlay.mount_context_popup(
                                &self.egui_ctx,
                                &surface,
                                popup,
                            ) {
                                self.window.request_redraw();
                            }
                        }
                    }
                }
                if prime {
                    self.window.request_redraw();
                }
            } else {
                surface.invalidate();
            }
        }
        if popup_was_open && !self.plot_overlay.has_context_popup() {
            self.window.request_redraw();
        }
        self.presentation_count.record();

        Ok(())
    }

    /// Handle mouse input
    fn handle_mouse_input(
        &mut self,
        button: winit::event::MouseButton,
        state: winit::event::ElementState,
    ) {
        use winit::event::{ElementState, MouseButton};

        match (button, state) {
            (MouseButton::Left, ElementState::Pressed) => {
                // Only start panning if press occurs inside the plot area (or a subplot rect)
                self.is_mouse_over_plot = false;
                self.active_drag_axes = None;
                if let Some(plot_rect) = self.plot_overlay.plot_area() {
                    let mx = self.mouse_position.x;
                    let my = self.mouse_position.y;
                    if self.plot_renderer.figure_requires_axes_layout() {
                        let rects = self.axes_interaction_rects(plot_rect);
                        let ordered = self.plot_renderer.figure_has_app_grid_axes();
                        let exact_hit = self.grid_axes_at_mouse();
                        for (i, r) in rects.into_iter().enumerate() {
                            if !self.plot_renderer.figure_axes_is_live(i)
                                || !r.is_positive()
                                || (ordered && exact_hit != Some(i))
                            {
                                continue;
                            }
                            let rx = r.min.x * self.pixels_per_point;
                            let ry = r.min.y * self.pixels_per_point;
                            let rw = r.width() * self.pixels_per_point;
                            let rh = r.height() * self.pixels_per_point;
                            if mx >= rx && mx <= rx + rw && my >= ry && my <= ry + rh {
                                self.is_mouse_over_plot = true;
                                self.active_drag_axes = Some(i);
                                break;
                            }
                        }
                    } else {
                        let ppp = self.pixels_per_point.max(0.5);
                        let px_min_x = plot_rect.min.x * ppp;
                        let px_min_y = plot_rect.min.y * ppp;
                        let px_w = plot_rect.width() * ppp;
                        let px_h = plot_rect.height() * ppp;
                        self.is_mouse_over_plot = mx >= px_min_x
                            && mx <= px_min_x + px_w
                            && my >= px_min_y
                            && my <= px_min_y + px_h;
                        if self.is_mouse_over_plot {
                            self.active_drag_axes = Some(0);
                        }
                    }
                }
            }
            (MouseButton::Left, ElementState::Released) => {
                self.is_mouse_over_plot = false;
                self.active_drag_axes = None;
            }
            _ => {}
        }
    }

    /// Handle mouse movement
    fn handle_mouse_move(&mut self, position: winit::dpi::PhysicalPosition<f64>) {
        let new_position = glam::Vec2::new(position.x as f32, position.y as f32);
        let delta = if self.mouse_left_down {
            new_position - self.mouse_position
        } else {
            glam::Vec2::ZERO
        };
        self.mouse_position = new_position;

        // Pan when left mouse button is held down: shift orthographic bounds in world units
        if self.is_mouse_over_plot && delta.length() > 0.0 {
            if let Some(plot_rect) = self.plot_overlay.plot_area() {
                if self.plot_renderer.figure_requires_axes_layout() {
                    // Pan only the subplot captured on mouse-down.
                    if let Some(i) = self.active_drag_axes {
                        let rects = self.axes_interaction_rects(plot_rect);
                        if let Some(r) = rects.get(i).filter(|rect| rect.is_positive()) {
                            let rw = r.width() * self.pixels_per_point;
                            let rh = r.height() * self.pixels_per_point;
                            if let Some(cam) = self.plot_renderer.axes_camera_mut(i) {
                                if let crate::core::camera::ProjectionType::Orthographic {
                                    left,
                                    right,
                                    bottom,
                                    top,
                                    ..
                                } = cam.projection
                                {
                                    let pw = rw.max(1.0);
                                    let ph = rh.max(1.0);
                                    let world_w = right - left;
                                    let world_h = top - bottom;
                                    let dx_world = (delta.x / pw) * world_w;
                                    let dy_world = (delta.y / ph) * world_h;
                                    cam.projection =
                                        crate::core::camera::ProjectionType::Orthographic {
                                            left: left - dx_world,
                                            right: right - dx_world,
                                            bottom: bottom + dy_world,
                                            top: top + dy_world,
                                            near: -1.0,
                                            far: 1.0,
                                        };
                                    cam.mark_dirty();
                                    self.plot_renderer.note_axes_camera_interaction(i);
                                }
                            }
                        }
                    }
                } else {
                    let cam = self.plot_renderer.camera_mut();
                    if let crate::core::camera::ProjectionType::Orthographic {
                        left,
                        right,
                        bottom,
                        top,
                        ..
                    } = &mut cam.projection
                    {
                        let pw = (plot_rect.width() * self.pixels_per_point).max(1.0);
                        let ph = (plot_rect.height() * self.pixels_per_point).max(1.0);
                        let world_w = *right - *left;
                        let world_h = *top - *bottom;
                        let dx_world = (delta.x / pw) * world_w;
                        let dy_world = (delta.y / ph) * world_h;
                        *left -= dx_world;
                        *right -= dx_world;
                        *bottom += dy_world;
                        *top += dy_world;
                        cam.mark_dirty();
                        self.plot_renderer.note_axes_camera_interaction(0);
                    }
                }
            }
        }
    }

    /// Handle mouse scroll
    fn handle_mouse_scroll(&mut self, delta: winit::event::MouseScrollDelta) {
        let scroll_delta = match delta {
            winit::event::MouseScrollDelta::LineDelta(_, y) => y,
            winit::event::MouseScrollDelta::PixelDelta(pos) => pos.y as f32 / 100.0,
        };

        // Zoom in/out by scaling the orthographic projection. Anchor zoom at cursor when inside plot area.
        if let Some(plot_rect) = self.plot_overlay.plot_area() {
            if self.plot_renderer.figure_requires_axes_layout() {
                let rects = self.axes_interaction_rects(plot_rect);
                let ordered = self.plot_renderer.figure_has_app_grid_axes();
                let exact_hit = self.grid_axes_at_mouse();
                for (i, r) in rects.iter().enumerate() {
                    if !self.plot_renderer.figure_axes_is_live(i)
                        || !r.is_positive()
                        || (ordered && exact_hit != Some(i))
                    {
                        continue;
                    }
                    let rx = r.min.x * self.pixels_per_point;
                    let ry = r.min.y * self.pixels_per_point;
                    let rw = r.width() * self.pixels_per_point;
                    let rh = r.height() * self.pixels_per_point;
                    let mx = self.mouse_position.x;
                    let my = self.mouse_position.y;
                    if mx >= rx && mx <= rx + rw && my >= ry && my <= ry + rh {
                        if let Some(cam) = self.plot_renderer.axes_camera_mut(i) {
                            if let crate::core::camera::ProjectionType::Orthographic {
                                left,
                                right,
                                bottom,
                                top,
                                ..
                            } = cam.projection
                            {
                                let factor = (1.0 - scroll_delta * 0.1).clamp(0.2, 5.0);
                                let tx = (mx - rx) / rw;
                                let ty = (my - ry) / rh;
                                let w = right - left;
                                let h = top - bottom;
                                let pivot_x = left + tx * w;
                                let pivot_y = top - ty * h;
                                let new_left = pivot_x - (pivot_x - left) * factor;
                                let new_right = pivot_x + (right - pivot_x) * factor;
                                let new_bottom = pivot_y - (pivot_y - bottom) * factor;
                                let new_top = pivot_y + (top - pivot_y) * factor;
                                cam.projection =
                                    crate::core::camera::ProjectionType::Orthographic {
                                        left: new_left,
                                        right: new_right,
                                        bottom: new_bottom,
                                        top: new_top,
                                        near: -1.0,
                                        far: 1.0,
                                    };
                                cam.mark_dirty();
                                self.plot_renderer.note_axes_camera_interaction(i);
                            }
                        }
                        break;
                    }
                }
            } else {
                let cam = self.plot_renderer.camera_mut();
                if let crate::core::camera::ProjectionType::Orthographic {
                    left,
                    right,
                    bottom,
                    top,
                    ..
                } = &mut cam.projection
                {
                    let factor = (1.0 - scroll_delta * 0.1).clamp(0.2, 5.0);
                    let px_min_x = plot_rect.min.x * self.pixels_per_point;
                    let px_min_y = plot_rect.min.y * self.pixels_per_point;
                    let px_w = plot_rect.width() * self.pixels_per_point;
                    let px_h = plot_rect.height() * self.pixels_per_point;
                    let mx = self.mouse_position.x;
                    let my = self.mouse_position.y;
                    let mut pivot_x = (*left + *right) * 0.5;
                    let mut pivot_y = (*bottom + *top) * 0.5;
                    if mx >= px_min_x
                        && mx <= px_min_x + px_w
                        && my >= px_min_y
                        && my <= px_min_y + px_h
                    {
                        let tx = (mx - px_min_x) / px_w;
                        let ty = (my - px_min_y) / px_h;
                        let w = *right - *left;
                        let h = *top - *bottom;
                        pivot_x = *left + tx * w;
                        pivot_y = *top - ty * h;
                    }
                    let new_left = pivot_x - (pivot_x - *left) * factor;
                    let new_right = pivot_x + (*right - pivot_x) * factor;
                    let new_bottom = pivot_y - (pivot_y - *bottom) * factor;
                    let new_top = pivot_y + (*top - pivot_y) * factor;
                    *left = new_left;
                    *right = new_right;
                    *bottom = new_bottom;
                    *top = new_top;
                    cam.mark_dirty();
                    self.plot_renderer.note_axes_camera_interaction(0);
                }
            }
        }
    }
}
