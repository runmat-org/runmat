use std::sync::Arc;

use glam::Vec2;
use js_sys::{Reflect, Uint8Array};
use serde::Deserialize;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

use runmat_accelerate_api::{AccelContextHandle, AccelContextKind};
use runmat_plot::{
    event::{
        FigureEvent as PlotFigureEvent, FigureEventKind as PlotFigureEventKind, FigureSnapshot,
    },
    styling::{
        config::{
            CustomColorConfig, GridConfig, InteractionConfig, LayoutConfig, TypographyConfig,
        },
        PlotThemeConfig, ThemeVariant,
    },
    web::{WebCanvas, WebRenderer, WebRendererOptions},
    SharedWgpuContext,
};
use runmat_runtime::builtins::plotting::{
    bind_surface_to_figure as runtime_bind_surface_to_figure,
    clear_closed_figure_surfaces as runtime_clear_closed_figure_surfaces,
    clear_figure as runtime_clear_figure, close_figure as runtime_close_figure,
    configure_subplot as runtime_configure_subplot,
    current_axes_state as runtime_current_axes_state,
    current_figure_handle as runtime_current_figure_handle,
    detach_surface as runtime_detach_surface, fit_surface_extents as runtime_fit_surface_extents,
    get_surface_camera_state as runtime_get_surface_camera_state,
    handle_plot_surface_event as runtime_handle_plot_surface_event,
    install_figure_observer as runtime_install_figure_observer,
    install_surface as runtime_install_surface,
    invalidate_surface_revisions as runtime_invalidate_surface_revisions,
    new_figure_handle as runtime_new_figure_handle,
    pick_geometry_scene_region as runtime_pick_geometry_scene_region,
    pick_geometry_scene_view_overlay as runtime_pick_geometry_scene_view_overlay,
    present_figure_on_surface as runtime_present_figure_on_surface,
    present_geometry_scene_on_surface as runtime_present_geometry_scene_on_surface,
    present_surface as runtime_present_surface,
    render_current_scene as runtime_render_current_scene,
    render_figure_snapshot as runtime_render_figure_snapshot,
    render_figure_snapshot_with_camera_state as runtime_render_figure_snapshot_with_camera_state,
    render_geometry_scene_observation_snapshot as runtime_render_geometry_scene_observation_snapshot,
    reset_plot_state as runtime_reset_plot_state,
    reset_surface_camera as runtime_reset_surface_camera, resize_surface as runtime_resize_surface,
    select_figure as runtime_select_figure,
    set_geometry_scene_presentation as runtime_set_geometry_scene_presentation,
    set_geometry_scene_view_overlay_layer as runtime_set_geometry_scene_view_overlay_layer,
    set_hold as runtime_set_hold, set_plot_theme_config as runtime_set_plot_theme_config,
    set_surface_camera_state as runtime_set_surface_camera_state,
    take_surface_host_actions as runtime_take_surface_host_actions,
    web_renderer_ready as runtime_plot_renderer_ready, FigureAxesState, FigureError,
    FigureEventKind, FigureEventView, FigureHandle, HoldMode, PlotSurfaceCameraState,
};
use runmat_runtime::RuntimeError;

use crate::runtime::logging::init_logging_once;
use crate::runtime::state::{
    figure_event_callback, replace_figure_event_callback, FIGURE_EVENT_OBSERVER,
    PLOT_SURFACE_NEXT_ID,
};
use crate::wire::errors::{js_error, runtime_error_payload, runtime_error_to_js};

#[cfg(all(target_arch = "wasm32", not(feature = "graphics-replay")))]
pub(crate) fn app_surface_opener(
    handler: js_sys::Function,
) -> runmat_runtime::context::WebAppSurfaceOpener {
    use runmat_runtime::context::{RuntimeServiceFuture, WebMountedAppSurface};
    use std::rc::Rc;

    Rc::new(
        move || -> RuntimeServiceFuture<Result<WebMountedAppSurface, RuntimeError>> {
            let handler = handler.clone();
            Box::pin(async move {
                let retirement =
                    AppSurfaceMount(web_sys::AbortController::new().map_err(|_| {
                        app_surface_error("the host cannot retire a pending app mount")
                    })?);
                let pending = handler
                    .call1(&JsValue::UNDEFINED, retirement.0.signal().as_ref())
                    .map_err(|_| {
                        app_surface_error("the selected host refused the app surface request")
                    })?;
                let response =
                    wasm_bindgen_futures::JsFuture::from(js_sys::Promise::resolve(&pending))
                        .await
                        .map_err(|_| {
                            app_surface_error("the selected host did not mount an app surface")
                        })?;
                let surface = Reflect::get(&response, &JsValue::from_str("surfaceId"))
                    .map_err(|_| app_surface_error("the selected host returned no surface id"))?
                    .as_f64()
                    .filter(|id| *id >= 0.0 && *id <= f64::from(u32::MAX) && id.fract() == 0.0)
                    .ok_or_else(|| {
                        app_surface_error("the selected host returned an invalid surface id")
                    })? as u32;
                let published = Reflect::get(&response, &JsValue::from_str("published"))
                    .ok()
                    .and_then(|callback| callback.dyn_into::<js_sys::Function>().ok())
                    .ok_or_else(|| {
                        app_surface_error("the selected host has no app publication receiver")
                    })?;
                // Keep the exact host abort signal across the first-frame
                // transaction and for the lifetime of the selected surface.
                Ok(WebMountedAppSurface::new_with_epoch(
                    surface,
                    move |figure, epoch| {
                        if published
                            .call2(
                                &JsValue::UNDEFINED,
                                &JsValue::from(figure),
                                &JsValue::from(epoch),
                            )
                            .is_err()
                        {
                            log::warn!(
                                "selected app host could not receive its Figure publication"
                            );
                        }
                    },
                    move || drop(retirement),
                ))
            })
        },
    )
}

#[cfg(all(target_arch = "wasm32", not(feature = "graphics-replay")))]
fn app_surface_error(message: &'static str) -> RuntimeError {
    runmat_runtime::build_runtime_error(message)
        .with_identifier("RunMat:graphics:AppSurfaceMount")
        .build()
}

#[cfg(all(target_arch = "wasm32", not(feature = "graphics-replay")))]
struct AppSurfaceMount(web_sys::AbortController);

#[cfg(all(target_arch = "wasm32", not(feature = "graphics-replay")))]
impl Drop for AppSurfaceMount {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn ensure_figure_event_bridge() {
    FIGURE_EVENT_OBSERVER.get_or_init(|| {
        let observer: Arc<dyn for<'a> Fn(FigureEventView<'a>) + Send + Sync> =
            Arc::new(emit_js_figure_event);
        let _ = runtime_install_figure_observer(observer);
    });
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = renderCurrentFigureScene)]
pub fn render_current_figure_scene(handle: u32) -> Result<(), JsValue> {
    runtime_render_current_scene(handle).map_err(|err| runtime_error_to_js(&err))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = createPlotSurface)]
pub async fn create_plot_surface(canvas: JsValue) -> Result<u32, JsValue> {
    let canvas = parse_web_canvas(canvas)?;
    let surface_id = PLOT_SURFACE_NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    install_surface_renderer(surface_id, canvas).await?;
    Ok(surface_id)
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = destroyPlotSurface)]
pub fn destroy_plot_surface(surface_id: u32) {
    runtime_detach_surface(surface_id);
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = resizePlotSurface)]
pub fn resize_plot_surface(
    surface_id: u32,
    width: u32,
    height: u32,
    pixels_per_point: f32,
) -> Result<(), JsValue> {
    runtime_resize_surface(surface_id, width.max(1), height.max(1), pixels_per_point)
        .map_err(|err| runtime_error_to_js(&err))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = bindSurfaceToFigure)]
pub fn bind_surface_to_figure(surface_id: u32, handle: u32) -> Result<(), JsValue> {
    runtime_bind_surface_to_figure(surface_id, handle).map_err(|err| runtime_error_to_js(&err))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = presentSurface)]
pub fn present_surface(surface_id: u32) -> Result<(), JsValue> {
    runtime_present_surface(surface_id).map_err(|err| runtime_error_to_js(&err))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = presentFigureOnSurface)]
pub fn present_figure_on_surface(surface_id: u32, handle: u32) -> Result<(), JsValue> {
    runtime_present_figure_on_surface(surface_id, handle).map_err(|err| runtime_error_to_js(&err))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = presentGeometrySceneOnSurface)]
pub fn present_geometry_scene_on_surface(surface_id: u32, handle: u32) -> Result<(), JsValue> {
    runtime_present_geometry_scene_on_surface(surface_id, handle)
        .map_err(|err| runtime_error_to_js(&err))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = setGeometryScenePresentation)]
pub fn set_geometry_scene_presentation(
    surface_id: u32,
    presentation: JsValue,
) -> Result<(), JsValue> {
    let presentation: runmat_plot::GeometryScenePresentation =
        serde_wasm_bindgen::from_value(presentation).map_err(|err| js_error(&err.to_string()))?;
    log::info!(
        "geometry_scene.presentation_api surface_id={} selected_region_id={} selected_region_count={} display_mode={:?}",
        surface_id,
        presentation.selected_region_id.as_deref().unwrap_or("none"),
        presentation.selected_region_ids.len(),
        presentation.display_mode,
    );
    runtime_set_geometry_scene_presentation(surface_id, presentation)
        .map_err(|err| runtime_error_to_js(&err))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = setGeometrySceneViewOverlayLayer)]
pub fn set_geometry_scene_view_overlay_layer(
    surface_id: u32,
    layer: JsValue,
) -> Result<(), JsValue> {
    let layer: runmat_plot::ViewOverlayLayer =
        serde_wasm_bindgen::from_value(layer).map_err(|err| js_error(&err.to_string()))?;
    runtime_set_geometry_scene_view_overlay_layer(surface_id, layer)
        .map_err(|err| runtime_error_to_js(&err))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = pickGeometrySceneViewOverlay)]
pub fn pick_geometry_scene_view_overlay(
    surface_id: u32,
    x: f32,
    y: f32,
    tolerance_px: f32,
) -> Result<JsValue, JsValue> {
    let result = runtime_pick_geometry_scene_view_overlay(surface_id, x, y, tolerance_px)
        .map_err(|err| runtime_error_to_js(&err))?;
    serde::Serialize::serialize(&result, &serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(|err| js_error(&err.to_string()))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = pickGeometrySceneRegion)]
pub fn pick_geometry_scene_region(
    surface_id: u32,
    x: f32,
    y: f32,
    mode: &str,
) -> Result<JsValue, JsValue> {
    let mode = match mode {
        "edge" => runmat_plot::GeometryScenePickMode::Edge,
        "point" => runmat_plot::GeometryScenePickMode::Point,
        _ => runmat_plot::GeometryScenePickMode::Face,
    };
    let result = runtime_pick_geometry_scene_region(surface_id, x, y, mode)
        .map_err(|err| runtime_error_to_js(&err))?;
    serde::Serialize::serialize(&result, &serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(|err| js_error(&err.to_string()))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PlotSurfaceEventPayload {
    kind: String,
    x: f32,
    y: f32,
    #[serde(default)]
    dx: f32,
    #[serde(default)]
    dy: f32,
    #[serde(default)]
    button: i32,
    #[serde(default)]
    buttons: u32,
    #[serde(default)]
    wheel_delta_x: f32,
    #[serde(default)]
    wheel_delta_y: f32,
    #[serde(default)]
    wheel_delta_mode: u32,
    #[serde(default)]
    trackpad: Option<bool>,
    #[serde(default)]
    shift_key: bool,
    #[serde(default)]
    ctrl_key: bool,
    #[serde(default)]
    alt_key: bool,
    #[serde(default)]
    meta_key: bool,
}

#[cfg(target_arch = "wasm32")]
impl PlotSurfaceEventPayload {
    fn modifiers(&self) -> runmat_plot::core::interaction::Modifiers {
        runmat_plot::core::interaction::Modifiers {
            shift: self.shift_key,
            ctrl: self.ctrl_key,
            alt: self.alt_key,
            meta: self.meta_key,
        }
    }

    fn pointer_event(&self) -> Option<runmat_plot::core::PlotEvent> {
        use runmat_plot::core::{interaction::MouseButton, PlotEvent};
        let position = Vec2::new(self.x, self.y);
        let button = match self.button {
            2 => MouseButton::Right,
            1 => MouseButton::Middle,
            _ => MouseButton::Left,
        };
        let modifiers = self.modifiers();
        Some(match self.kind.as_str() {
            "mouseDown" => PlotEvent::MousePress {
                position,
                button,
                modifiers,
            },
            "mouseUp" => PlotEvent::MouseRelease {
                position,
                button,
                modifiers,
            },
            "mouseMove" => PlotEvent::MouseMove {
                position,
                delta: Vec2::new(self.dx, self.dy),
                buttons: self.buttons,
                modifiers,
            },
            "mouseLeave" => PlotEvent::MouseLeave,
            _ => return None,
        })
    }
}

#[cfg(all(target_arch = "wasm32", not(feature = "graphics-replay")))]
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", deny_unknown_fields)]
enum MenuInputPayload {
    MenuHints { pressed: bool },
    MenuMnemonic { key: char },
    MenuAccelerator { key: char },
    MenuDismiss,
    MenuContext,
}

#[cfg(all(target_arch = "wasm32", not(feature = "graphics-replay")))]
pub(crate) fn selected_app_input_event(
    value: JsValue,
) -> Result<runmat_plot::web::SelectedAppInput, JsValue> {
    use runmat_plot::{plots::menu_bar::MenuKey, web::SelectedAppInput};
    let kind = js_sys::Reflect::get(&value, &JsValue::from_str("kind"))?;
    if matches!(
        kind.as_string().as_deref(),
        Some("menuHints" | "menuMnemonic" | "menuAccelerator" | "menuDismiss" | "menuContext")
    ) {
        let key = match serde_wasm_bindgen::from_value(value)
            .map_err(|error| js_error(&error.to_string()))?
        {
            MenuInputPayload::MenuHints { pressed } => MenuKey::Hints(pressed),
            MenuInputPayload::MenuMnemonic { key } if !key.is_control() => MenuKey::Mnemonic(key),
            MenuInputPayload::MenuAccelerator { key } if !key.is_control() => {
                MenuKey::Accelerator(key)
            }
            MenuInputPayload::MenuDismiss => MenuKey::Dismiss,
            MenuInputPayload::MenuContext => MenuKey::OpenContext,
            _ => return Err(js_error("invalid selected menu key")),
        };
        return Ok(SelectedAppInput::Menu(key));
    }
    let payload: PlotSurfaceEventPayload =
        serde_wasm_bindgen::from_value(value).map_err(|error| js_error(&error.to_string()))?;
    if [payload.x, payload.y, payload.dx, payload.dy]
        .iter()
        .any(|value| !value.is_finite())
        || (matches!(payload.kind.as_str(), "mouseDown" | "mouseUp")
            && !(0..=2).contains(&payload.button))
    {
        return Err(js_error("invalid selected app pointer input"));
    }
    payload
        .pointer_event()
        .map(SelectedAppInput::Pointer)
        .ok_or_else(|| js_error("invalid selected app input kind"))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = handlePlotSurfaceEvent)]
pub fn handle_plot_surface_event(surface_id: u32, event: JsValue) -> Result<(), JsValue> {
    use runmat_plot::core::PlotEvent;

    let payload: PlotSurfaceEventPayload =
        serde_wasm_bindgen::from_value(event).map_err(|err| js_error(&err.to_string()))?;
    if let Some(event) = payload.pointer_event() {
        return runtime_handle_plot_surface_event(surface_id, event)
            .map_err(|error| runtime_error_to_js(&error));
    }
    let position = Vec2::new(payload.x, payload.y);
    let modifiers = payload.modifiers();

    let event = match payload.kind.as_str() {
        "wheel" | "trackpadScroll" => {
            let mut wheel_delta_x = payload.wheel_delta_x;
            let mut wheel_delta_y = payload.wheel_delta_y;
            match payload.wheel_delta_mode {
                0 => {
                    wheel_delta_x /= 100.0;
                    wheel_delta_y /= 100.0;
                }
                1 => {}
                2 => {
                    wheel_delta_x *= 10.0;
                    wheel_delta_y *= 10.0;
                }
                _ => {}
            }
            wheel_delta_x = -wheel_delta_x;
            wheel_delta_y = -wheel_delta_y;
            if payload.kind == "trackpadScroll"
                || payload.trackpad.unwrap_or(payload.wheel_delta_mode == 0)
            {
                return runmat_runtime::builtins::plotting::handle_surface_trackpad_scroll(
                    surface_id,
                    position,
                    Vec2::new(wheel_delta_x, wheel_delta_y),
                    modifiers,
                )
                .map_err(|error| runtime_error_to_js(&error));
            }
            PlotEvent::MouseWheel {
                position,
                delta: Vec2::new(wheel_delta_x, wheel_delta_y),
                modifiers,
            }
        }
        other => {
            let message = format!("Unknown plot event kind '{other}'");
            return Err(js_error(&message));
        }
    };

    runtime_handle_plot_surface_event(surface_id, event).map_err(|err| runtime_error_to_js(&err))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = configurePlotSurfaceViewer)]
pub fn configure_plot_surface_viewer(
    surface_id: u32,
    navigation: JsValue,
    antialiasing: JsValue,
) -> Result<(), JsValue> {
    let navigation: runmat_plot::core::NavigationOptions =
        serde_wasm_bindgen::from_value(navigation).map_err(|error| js_error(&error.to_string()))?;
    let antialiasing: runmat_plot::core::Antialiasing =
        serde_wasm_bindgen::from_value(antialiasing)
            .map_err(|error| js_error(&error.to_string()))?;
    runmat_runtime::builtins::plotting::configure_surface_viewer(
        surface_id,
        navigation,
        antialiasing,
    )
    .map_err(|error| runtime_error_to_js(&error))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = plotSurfaceAntialiasingModes)]
pub fn plot_surface_antialiasing_modes(surface_id: u32) -> Result<JsValue, JsValue> {
    let modes = runmat_runtime::builtins::plotting::surface_antialiasing_modes(surface_id)
        .map_err(|error| runtime_error_to_js(&error))?;
    serde_wasm_bindgen::to_value(&modes).map_err(|error| js_error(&error.to_string()))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = "fitPlotSurfaceExtents")]
pub fn fit_plot_surface_extents(surface_id: u32) -> Result<(), JsValue> {
    runtime_fit_surface_extents(surface_id).map_err(|err| runtime_error_to_js(&err))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = "resetPlotSurfaceCamera")]
pub fn reset_plot_surface_camera(surface_id: u32) -> Result<(), JsValue> {
    runtime_reset_surface_camera(surface_id).map_err(|err| runtime_error_to_js(&err))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = "getPlotSurfaceCameraState")]
pub fn get_plot_surface_camera_state(surface_id: u32) -> Result<JsValue, JsValue> {
    let state =
        runtime_get_surface_camera_state(surface_id).map_err(|err| runtime_error_to_js(&err))?;
    serde_wasm_bindgen::to_value(&state).map_err(|err| js_error(&err.to_string()))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = "setPlotSurfaceCameraState")]
pub fn set_plot_surface_camera_state(
    surface_id: u32,
    state: JsValue,
    expected_target: JsValue,
) -> Result<(), JsValue> {
    let parsed: PlotSurfaceCameraState =
        serde_wasm_bindgen::from_value(state).map_err(|err| js_error(&err.to_string()))?;
    let target: Option<runmat_plot::collaboration::PresenceTarget> =
        serde_wasm_bindgen::from_value(expected_target)
            .map_err(|err| js_error(&err.to_string()))?;
    runtime_set_surface_camera_state(surface_id, parsed, target)
        .map_err(|err| runtime_error_to_js(&err))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = "takePlotSurfaceHostActions")]
pub fn take_plot_surface_host_actions(surface_id: u32) -> Result<JsValue, JsValue> {
    let actions =
        runtime_take_surface_host_actions(surface_id).map_err(|err| runtime_error_to_js(&err))?;
    serde_wasm_bindgen::to_value(&actions).map_err(|err| js_error(&err.to_string()))
}

#[cfg(target_arch = "wasm32")]
#[derive(Debug, Deserialize)]
struct PlotThemeConfigPatch {
    variant: Option<ThemeVariant>,
    custom_colors: Option<CustomColorConfig>,
    typography: Option<TypographyConfig>,
    layout: Option<LayoutConfig>,
    grid: Option<GridConfig>,
    interaction: Option<InteractionConfig>,
}

#[cfg(target_arch = "wasm32")]
fn normalize_plot_theme_config(value: JsValue) -> Result<PlotThemeConfig, JsValue> {
    if let Ok(full) = serde_wasm_bindgen::from_value::<PlotThemeConfig>(value.clone()) {
        return Ok(full);
    }
    let patch: PlotThemeConfigPatch = serde_wasm_bindgen::from_value(value)
        .map_err(|err| js_error(&format!("Invalid plot theme config payload: {err}")))?;
    let mut normalized = PlotThemeConfig::default();
    if let Some(variant) = patch.variant {
        normalized.variant = variant;
    }
    if let Some(custom_colors) = patch.custom_colors {
        normalized.custom_colors = Some(custom_colors);
    }
    if let Some(typography) = patch.typography {
        normalized.typography = typography;
    }
    if let Some(layout) = patch.layout {
        normalized.layout = layout;
    }
    if let Some(grid) = patch.grid {
        normalized.grid = grid;
    }
    if let Some(interaction) = patch.interaction {
        normalized.interaction = interaction;
    }
    Ok(normalized)
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = "setPlotThemeConfig")]
pub fn set_plot_theme_config(theme: JsValue) -> Result<(), JsValue> {
    let normalized = normalize_plot_theme_config(theme)?;
    log::info!(
        "plot-web: setPlotThemeConfig variant={:?} custom_colors={}",
        normalized.variant,
        normalized.custom_colors.is_some()
    );
    normalized
        .validate()
        .map_err(|err| js_error(&format!("Invalid plot theme config: {err}")))?;
    runtime_set_plot_theme_config(normalized).map_err(|err| runtime_error_to_js(&err))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = newFigureHandle)]
pub fn wasm_new_figure_handle() -> u32 {
    runtime_new_figure_handle().as_u32()
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = selectFigure)]
pub fn wasm_select_figure(handle: u32) {
    runtime_select_figure(FigureHandle::from(handle));
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = currentFigureHandle)]
pub fn wasm_current_figure_handle() -> u32 {
    runtime_current_figure_handle().as_u32()
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = configureSubplot)]
pub fn wasm_configure_subplot(rows: u32, cols: u32, index: u32) -> Result<(), JsValue> {
    runtime_configure_subplot(rows as usize, cols as usize, index as usize)
        .map_err(figure_error_to_js)
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = setHoldMode)]
pub fn wasm_set_hold_mode(mode: JsValue) -> Result<bool, JsValue> {
    let parsed = parse_hold_mode(mode)?;
    Ok(runtime_set_hold(parsed))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = clearFigure)]
pub fn wasm_clear_figure(handle: JsValue) -> Result<u32, JsValue> {
    let target = parse_optional_handle(handle)?;
    let cleared = runtime_clear_figure(target).map_err(figure_error_to_js)?;
    Ok(cleared.as_u32())
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = resetPlotState)]
pub fn wasm_reset_plot_state() {
    runtime_reset_plot_state();
    runtime_invalidate_surface_revisions();
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = closeFigure)]
pub fn wasm_close_figure(handle: JsValue) -> Result<u32, JsValue> {
    let target = parse_optional_handle(handle)?;
    let closed = runtime_close_figure(target).map_err(figure_error_to_js)?;
    Ok(closed.as_u32())
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = currentAxesInfo)]
pub fn wasm_current_axes_info() -> JsValue {
    axes_state_to_js(runtime_current_axes_state())
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = renderFigureImage)]
pub async fn wasm_render_figure_image(
    handle: JsValue,
    width: Option<u32>,
    height: Option<u32>,
    textmark: Option<String>,
) -> Result<Uint8Array, JsValue> {
    const DEFAULT_PREVIEW_WIDTH: u32 = 1280;
    const DEFAULT_PREVIEW_HEIGHT: u32 = 720;
    let _ = shared_webgpu_context();
    let target = parse_optional_handle(handle)?.unwrap_or_else(runtime_current_figure_handle);
    let normalized_width = width.unwrap_or(0).max(1);
    let normalized_height = height.unwrap_or(0).max(1);
    let (render_width, render_height) = if normalized_width == 1 && normalized_height == 1 {
        (DEFAULT_PREVIEW_WIDTH, DEFAULT_PREVIEW_HEIGHT)
    } else {
        (normalized_width, normalized_height)
    };
    log::debug!(
        "RunMat wasm: renderFigureImage start handle={} width={} height={} textmark={}",
        target.as_u32(),
        render_width,
        render_height,
        textmark.as_deref().unwrap_or("")
    );
    let bytes = runtime_render_figure_snapshot(target, render_width, render_height, textmark)
        .await
        .map_err(runtime_flow_to_js)?;
    log::debug!(
        "RunMat wasm: renderFigureImage ok handle={} bytes={}",
        target.as_u32(),
        bytes.len()
    );
    Ok(Uint8Array::from(bytes.as_slice()))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = renderFigureImageWithTextmark)]
pub async fn wasm_render_figure_image_with_textmark(
    handle: JsValue,
    width: Option<u32>,
    height: Option<u32>,
    textmark: Option<String>,
) -> Result<Uint8Array, JsValue> {
    wasm_render_figure_image(handle, width, height, textmark).await
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = renderGeometrySceneImage)]
pub async fn wasm_render_geometry_scene_image(
    handle: u32,
    width: Option<u32>,
    height: Option<u32>,
    view: Option<String>,
) -> Result<Uint8Array, JsValue> {
    wasm_render_geometry_scene_observation_image(handle, width, height, view, JsValue::NULL).await
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = renderGeometrySceneObservationImage)]
pub async fn wasm_render_geometry_scene_observation_image(
    handle: u32,
    width: Option<u32>,
    height: Option<u32>,
    view: Option<String>,
    observation: JsValue,
) -> Result<Uint8Array, JsValue> {
    const DEFAULT_PREVIEW_WIDTH: u32 = 1024;
    const DEFAULT_PREVIEW_HEIGHT: u32 = 768;
    let _ = shared_webgpu_context();
    let normalized_width = width.unwrap_or(0).max(1);
    let normalized_height = height.unwrap_or(0).max(1);
    let (render_width, render_height) = if normalized_width == 1 && normalized_height == 1 {
        (DEFAULT_PREVIEW_WIDTH, DEFAULT_PREVIEW_HEIGHT)
    } else {
        (normalized_width, normalized_height)
    };
    #[derive(Default, serde::Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    struct Observation {
        #[serde(default)]
        visibility: Option<serde_json::Value>,
        #[serde(default)]
        section: Option<serde_json::Value>,
        #[serde(default)]
        selected_region_ids: Vec<String>,
    }
    let observation: Observation = if observation.is_null() || observation.is_undefined() {
        Observation::default()
    } else {
        serde_wasm_bindgen::from_value(observation).map_err(|err| js_error(&err.to_string()))?
    };
    let bytes = runtime_render_geometry_scene_observation_snapshot(
        handle,
        render_width,
        render_height,
        view,
        observation.visibility,
        observation.section,
        observation.selected_region_ids,
    )
    .await
    .map_err(runtime_flow_to_js)?;
    Ok(Uint8Array::from(bytes.as_slice()))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = measureGeometryScene)]
pub fn wasm_measure_geometry_scene(
    handle: u32,
    kind: String,
    region_ids: JsValue,
) -> Result<JsValue, JsValue> {
    let ids: Vec<String> =
        serde_wasm_bindgen::from_value(region_ids).map_err(|err| js_error(&err.to_string()))?;
    let result =
        runmat_runtime::builtins::plotting::measure_geometry_scene_observation(handle, &kind, &ids)
            .map_err(runtime_flow_to_js)?;
    serde::Serialize::serialize(&result, &serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(|err| js_error(&err.to_string()))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = renderFigureImageWithCameraState)]
pub async fn wasm_render_figure_image_with_camera_state(
    handle: JsValue,
    width: Option<u32>,
    height: Option<u32>,
    camera_state: JsValue,
    textmark: Option<String>,
) -> Result<Uint8Array, JsValue> {
    const DEFAULT_PREVIEW_WIDTH: u32 = 1280;
    const DEFAULT_PREVIEW_HEIGHT: u32 = 720;
    let _ = shared_webgpu_context();
    let target = parse_optional_handle(handle)?.unwrap_or_else(runtime_current_figure_handle);
    let normalized_width = width.unwrap_or(0).max(1);
    let normalized_height = height.unwrap_or(0).max(1);
    let (render_width, render_height) = if normalized_width == 1 && normalized_height == 1 {
        (DEFAULT_PREVIEW_WIDTH, DEFAULT_PREVIEW_HEIGHT)
    } else {
        (normalized_width, normalized_height)
    };
    let parsed: PlotSurfaceCameraState =
        serde_wasm_bindgen::from_value(camera_state).map_err(|err| js_error(&err.to_string()))?;
    let bytes = runtime_render_figure_snapshot_with_camera_state(
        target,
        render_width,
        render_height,
        parsed,
        textmark,
    )
    .await
    .map_err(runtime_flow_to_js)?;
    Ok(Uint8Array::from(bytes.as_slice()))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = plotRendererReady)]
pub fn plot_renderer_ready() -> bool {
    runtime_plot_renderer_ready()
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = onFigureEvent)]
pub fn on_figure_event(callback: JsValue) -> Result<(), JsValue> {
    ensure_figure_event_bridge();
    if callback.is_null() || callback.is_undefined() {
        replace_figure_event_callback(None);
        return Ok(());
    }
    let func = callback
        .dyn_ref::<js_sys::Function>()
        .ok_or_else(|| js_error("onFigureEvent expects a Function or null"))?
        .clone();
    replace_figure_event_callback(Some(func));
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn parse_hold_mode(value: JsValue) -> Result<HoldMode, JsValue> {
    if value.is_null() || value.is_undefined() {
        return Ok(HoldMode::Toggle);
    }
    if let Some(flag) = value.as_bool() {
        return Ok(if flag { HoldMode::On } else { HoldMode::Off });
    }
    if let Some(text) = value.as_string() {
        let normalized = text.trim().to_ascii_lowercase();
        return match normalized.as_str() {
            "on" | "holdon" => Ok(HoldMode::On),
            "off" | "holdoff" => Ok(HoldMode::Off),
            "toggle" | "switch" => Ok(HoldMode::Toggle),
            other => Err(js_error(&format!(
                "Unsupported hold mode '{other}'. Expected 'on', 'off', or 'toggle'."
            ))),
        };
    }
    Err(js_error(
        "setHoldMode expects a string ('on'|'off'|'toggle') or a boolean",
    ))
}

#[cfg(target_arch = "wasm32")]
fn parse_optional_handle(value: JsValue) -> Result<Option<FigureHandle>, JsValue> {
    if value.is_null() || value.is_undefined() {
        return Ok(None);
    }
    if let Some(num) = value.as_f64() {
        if !num.is_finite() || num <= 0.0 {
            return Err(js_error("Figure handles must be positive numbers"));
        }
        return Ok(Some(FigureHandle::from(num.round() as u32)));
    }
    Err(js_error(
        "Figure handles must be numeric or left undefined for the active figure",
    ))
}

#[cfg(target_arch = "wasm32")]
fn figure_error_to_js(err: FigureError) -> JsValue {
    let payload = js_sys::Object::new();
    let message = err.to_string();
    let code = match err {
        FigureError::ReceiverIdentity(source) => {
            let _ = Reflect::set(
                &payload,
                &JsValue::from_str("details"),
                &JsValue::from_str(&source.to_string()),
            );
            "ReceiverIdentity"
        }
        FigureError::InvalidHandle(handle) => {
            let _ = Reflect::set(
                &payload,
                &JsValue::from_str("handle"),
                &JsValue::from(handle),
            );
            "InvalidHandle"
        }
        FigureError::InvalidSubplotGrid { rows, cols } => {
            let _ = Reflect::set(
                &payload,
                &JsValue::from_str("rows"),
                &JsValue::from(rows as u32),
            );
            let _ = Reflect::set(
                &payload,
                &JsValue::from_str("cols"),
                &JsValue::from(cols as u32),
            );
            "InvalidSubplotGrid"
        }
        FigureError::InvalidSubplotIndex { rows, cols, index } => {
            let _ = Reflect::set(
                &payload,
                &JsValue::from_str("rows"),
                &JsValue::from(rows as u32),
            );
            let _ = Reflect::set(
                &payload,
                &JsValue::from_str("cols"),
                &JsValue::from(cols as u32),
            );
            let _ = Reflect::set(
                &payload,
                &JsValue::from_str("index"),
                &JsValue::from(index as u32),
            );
            "InvalidSubplotIndex"
        }
        FigureError::InvalidAxesHandle => "InvalidAxesHandle",
        FigureError::AxesCharacterUnitsUnavailable => "AxesCharacterUnitsUnavailable",
        FigureError::UnconvertibleAxesPosition => "UnconvertibleAxesPosition",
        FigureError::InvalidPlotObjectHandle => "InvalidPlotObjectHandle",
        FigureError::StalePlotSnapshot => "StalePlotSnapshot",
        FigureError::RenderFailure { source } => {
            let details = source.to_string();
            let _ = Reflect::set(
                &payload,
                &JsValue::from_str("details"),
                &JsValue::from_str(details.as_str()),
            );
            "RenderFailure"
        }
    };
    let _ = Reflect::set(
        &payload,
        &JsValue::from_str("code"),
        &JsValue::from_str(code),
    );
    let _ = Reflect::set(
        &payload,
        &JsValue::from_str("message"),
        &JsValue::from_str(&message),
    );
    JsValue::from(payload)
}

#[cfg(all(test, target_arch = "wasm32"))]
mod error_tests {
    use super::*;

    #[cfg(not(feature = "graphics-replay"))]
    #[wasm_bindgen_test::wasm_bindgen_test]
    async fn app_surface_opening_keeps_the_mount_signal_until_retirement() {
        use std::{cell::RefCell, rc::Rc};

        let received = Rc::new(RefCell::new(None::<web_sys::AbortSignal>));
        let handler = {
            let received = received.clone();
            Closure::wrap(Box::new(move |signal: web_sys::AbortSignal| -> JsValue {
                *received.borrow_mut() = Some(signal);
                let mounted = js_sys::Object::new();
                Reflect::set(
                    &mounted,
                    &JsValue::from_str("surfaceId"),
                    &JsValue::from(19_u32),
                )
                .unwrap();
                Reflect::set(
                    &mounted,
                    &JsValue::from_str("published"),
                    &js_sys::Function::new_no_args("").into(),
                )
                .unwrap();
                js_sys::Promise::resolve(&mounted).into()
            })
                as Box<dyn FnMut(web_sys::AbortSignal) -> JsValue>)
        };
        let opener =
            app_surface_opener(handler.as_ref().unchecked_ref::<js_sys::Function>().clone());
        let pending = opener();
        assert!(
            received.borrow().is_none(),
            "mount must wait until the first poll"
        );
        let mount = pending.await.unwrap();
        let signal = received.borrow().as_ref().unwrap().clone();
        assert!(!signal.aborted());
        drop(mount);
        assert!(signal.aborted());
    }

    #[wasm_bindgen_test::wasm_bindgen_test]
    fn scene_and_axes_position_errors_keep_their_public_codes() {
        for (error, code, message) in [
            (
                FigureError::StalePlotSnapshot,
                "StalePlotSnapshot",
                "plot changed while reading its GPU data",
            ),
            (
                FigureError::AxesCharacterUnitsUnavailable,
                "AxesCharacterUnitsUnavailable",
                "UIAxes character units require host control-font metrics",
            ),
            (
                FigureError::UnconvertibleAxesPosition,
                "UnconvertibleAxesPosition",
                "axes position cannot be represented in the requested units",
            ),
        ] {
            let error = figure_error_to_js(error);
            assert_eq!(
                Reflect::get(&error, &JsValue::from_str("code"))
                    .unwrap()
                    .as_string()
                    .as_deref(),
                Some(code)
            );
            assert_eq!(
                Reflect::get(&error, &JsValue::from_str("message"))
                    .unwrap()
                    .as_string()
                    .as_deref(),
                Some(message)
            );
        }
    }

    #[wasm_bindgen_test::wasm_bindgen_test]
    fn receiver_identity_preserves_typed_source() {
        let error = figure_error_to_js(FigureError::ReceiverIdentity(
            runmat_runtime::builtins::plotting::GraphicsReceiverIssueError,
        ));
        assert_eq!(
            Reflect::get(&error, &JsValue::from_str("code"))
                .unwrap()
                .as_string()
                .as_deref(),
            Some("ReceiverIdentity")
        );
        assert_eq!(
            Reflect::get(&error, &JsValue::from_str("details"))
                .unwrap()
                .as_string()
                .as_deref(),
            Some("graphics receiver identity space exhausted")
        );
    }
}

#[cfg(target_arch = "wasm32")]
fn runtime_flow_to_js(err: RuntimeError) -> JsValue {
    serde_wasm_bindgen::to_value(&runtime_error_payload(&err, None, None))
        .unwrap_or_else(|_| js_error(err.message()))
}

#[cfg(target_arch = "wasm32")]
fn axes_state_to_js(state: FigureAxesState) -> JsValue {
    let payload = js_sys::Object::new();
    let _ = Reflect::set(
        &payload,
        &JsValue::from_str("handle"),
        &JsValue::from(state.handle.as_u32()),
    );
    let _ = Reflect::set(
        &payload,
        &JsValue::from_str("axesRows"),
        &JsValue::from(state.rows as u32),
    );
    let _ = Reflect::set(
        &payload,
        &JsValue::from_str("axesCols"),
        &JsValue::from(state.cols as u32),
    );
    let _ = Reflect::set(
        &payload,
        &JsValue::from_str("activeIndex"),
        &JsValue::from(state.active_index as u32),
    );
    payload.into()
}

#[cfg(target_arch = "wasm32")]
fn emit_js_figure_event(event: FigureEventView<'_>) {
    if let FigureEventKind::Closed = event.kind {
        let handle = event.handle.as_u32();
        let _ = runtime_clear_closed_figure_surfaces(handle);
    }
    if let Some(cb) = figure_event_callback() {
        let payload = convert_event_view(event);
        let js_value = serde_wasm_bindgen::to_value(&payload).unwrap_or(JsValue::UNDEFINED);
        let _ = cb.call1(&JsValue::NULL, &js_value);
    }
}

#[cfg(target_arch = "wasm32")]
fn convert_event_view(view: FigureEventView<'_>) -> PlotFigureEvent {
    let figure = view.figure.map(FigureSnapshot::capture);
    let fingerprint = figure_event_fingerprint(view, figure.as_ref());
    PlotFigureEvent {
        handle: view.handle.as_u32(),
        kind: match view.kind {
            FigureEventKind::Created => PlotFigureEventKind::Created,
            FigureEventKind::Updated => PlotFigureEventKind::Updated,
            FigureEventKind::Cleared => PlotFigureEventKind::Cleared,
            FigureEventKind::Closed => PlotFigureEventKind::Closed,
        },
        fingerprint,
        figure,
    }
}

#[cfg(target_arch = "wasm32")]
fn figure_event_fingerprint(
    view: FigureEventView<'_>,
    figure: Option<&FigureSnapshot>,
) -> Option<String> {
    if let Some(revision) = view.revision {
        return Some(format!("fig:{}:rev:{revision}", view.handle.as_u32()));
    }
    figure.map(FigureSnapshot::fingerprint)
}

#[cfg(target_arch = "wasm32")]
async fn install_surface_renderer(surface_id: u32, canvas: WebCanvas) -> Result<(), JsValue> {
    init_logging_once();
    let options = WebRendererOptions {
        enable_overlay: true,
        ..WebRendererOptions::default()
    };
    let canvas_kind = match &canvas {
        WebCanvas::Html(_) => "html",
        WebCanvas::Offscreen(_) => "offscreen",
    };
    log::debug!(
        "plot-web: install_surface_renderer(surface_id={surface_id}, canvas_kind={})",
        canvas_kind
    );
    let renderer = match shared_webgpu_context() {
        Some(shared) => {
            log::debug!(
                "plot-web: install_surface_renderer using shared context surface_id={} canvas_kind={}",
                surface_id,
                canvas_kind
            );
            WebRenderer::with_shared_context(canvas.clone(), options.clone(), shared).await
        }
        None => {
            log::debug!(
                "plot-web: install_surface_renderer using dedicated context surface_id={} canvas_kind={}",
                surface_id,
                canvas_kind
            );
            WebRenderer::new(canvas, options).await
        }
    }
    .map_err(|err| js_error(&format!("Failed to initialize plot renderer: {err}")))?;
    log::debug!("plot-web: install_surface_renderer renderer_ready surface_id={surface_id}");
    runtime_install_surface(surface_id, renderer)
        .map_err(|err| js_error(&format!("Failed to register plot surface: {err}")))?;
    log::debug!("plot-web: install_surface_renderer registered surface_id={surface_id}");
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn parse_web_canvas(canvas: JsValue) -> Result<WebCanvas, JsValue> {
    if canvas.is_null() || canvas.is_undefined() {
        return Err(js_error("Canvas is required"));
    }
    if let Ok(html) = canvas.clone().dyn_into::<web_sys::HtmlCanvasElement>() {
        return Ok(WebCanvas::Html(html));
    }
    if let Ok(offscreen) = canvas.clone().dyn_into::<web_sys::OffscreenCanvas>() {
        return Ok(WebCanvas::Offscreen(offscreen));
    }
    Err(js_error("Expected an HTMLCanvasElement or OffscreenCanvas"))
}

#[cfg(target_arch = "wasm32")]
fn shared_webgpu_context() -> Option<SharedWgpuContext> {
    if let Some(ctx) = runmat_plot::shared_wgpu_context() {
        log::debug!("plot-web: shared_webgpu_context: using existing runmat_plot shared context");
        return Some(ctx);
    }

    let api_provider_present = runmat_accelerate_api::provider().is_some();
    log::debug!(
        "plot-web: shared_webgpu_context: no plot context installed yet (api_provider_present={})",
        api_provider_present
    );

    let handle = match runmat_accelerate_api::export_context(AccelContextKind::Plotting) {
        Some(handle) => handle,
        None => {
            log::debug!(
                "plot-web: shared_webgpu_context: export_context(Plotting) returned None (api_provider_present={})",
                api_provider_present
            );
            return None;
        }
    };
    match handle {
        AccelContextHandle::Wgpu(ctx) => {
            let shared = SharedWgpuContext {
                instance: ctx.instance.clone(),
                access: ctx.access,
                adapter: ctx.adapter,
                adapter_info: ctx.adapter_info.clone(),
                limits: ctx.limits,
                features: ctx.features,
            };
            log::debug!("plot-web: shared_webgpu_context: installed shared context from accelerate provider (adapter={:?})", shared.adapter_info);
            runmat_plot::install_shared_wgpu_context(shared.clone());
            Some(shared)
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = setSurfacePresence)]
pub fn set_surface_presence(surface_id: u32, frame: JsValue) -> Result<(), JsValue> {
    let frame = serde_wasm_bindgen::from_value(frame).map_err(|err| js_error(&err.to_string()))?;
    runmat_runtime::builtins::plotting::set_surface_presence(surface_id, frame)
        .map_err(|err| runtime_error_to_js(&err))
}
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = captureSurfacePointer)]
pub fn capture_surface_pointer(surface_id: u32, x: f32, y: f32) -> Result<JsValue, JsValue> {
    let point = runmat_runtime::builtins::plotting::capture_surface_pointer(surface_id, x, y)
        .map_err(|err| runtime_error_to_js(&err))?;
    serde_wasm_bindgen::to_value(&point).map_err(|err| js_error(&err.to_string()))
}
