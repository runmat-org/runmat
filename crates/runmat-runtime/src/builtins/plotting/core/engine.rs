use runmat_plot::plots::Figure;

#[path = "engine/capability.rs"]
mod capability;
pub(crate) use capability::ensure_png_export_available;
#[cfg(all(test, not(feature = "plot-core")))]
pub(crate) use capability::PngExportUnavailable;

#[cfg(not(any(runmat_native_gui, runmat_surface_host)))]
use super::common::ERR_PLOTTING_UNAVAILABLE;
use super::state::{clone_figure, FigureHandle};
use thiserror::Error;

#[cfg(feature = "plot-core")]
use crate::builtins::common::map_control_flow_with_builtin;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

#[derive(Debug, Error)]
#[allow(dead_code)]
enum PlottingBackendError {
    #[error("static backend error: {0}")]
    Static(String),
    #[error("export initialization error: {0}")]
    ImageExportInit(String),
    #[error("export render error: {0}")]
    ImageExport(String),
}

fn engine_error(message: impl Into<String>) -> RuntimeError {
    build_runtime_error(message)
        .with_identifier("RunMat:plot:EngineError")
        .build()
}

fn engine_error_with_source(
    message: impl Into<String>,
    source: impl crate::runtime_error::RuntimeErrorSourceBound,
) -> RuntimeError {
    build_runtime_error(message)
        .with_identifier("RunMat:plot:EngineError")
        .with_source(source)
        .build()
}

#[cfg(not(runmat_surface_host))]
pub fn render_figure(handle: FigureHandle, figure: Figure) -> BuiltinResult<String> {
    #[cfg(runmat_native_gui)]
    {
        native::render(handle, figure)
    }

    #[cfg(not(runmat_native_gui))]
    {
        let _ = handle;
        let _ = figure;
        Err(engine_error_with_source(
            ERR_PLOTTING_UNAVAILABLE,
            runmat_plot::PlotPresentationError::Unavailable(ERR_PLOTTING_UNAVAILABLE),
        ))
    }
}

#[cfg(feature = "plot-core")]
pub async fn render_figure_png_bytes(
    mut figure: Figure,
    width: u32,
    height: u32,
) -> BuiltinResult<Vec<u8>> {
    use runmat_plot::export::image::{ImageExportSettings, ImageExporter};

    let mut settings = ImageExportSettings::default();
    if width > 0 {
        settings.width = width;
    }
    if height > 0 {
        settings.height = height;
    }

    let mut exporter = ImageExporter::with_settings(settings)
        .await
        .map_err(|err| {
            engine_error_with_source(
                "Plot export initialization failed.",
                PlottingBackendError::ImageExportInit(err),
            )
        })?;
    exporter.set_theme_config(super::web::current_plot_theme_config());
    exporter.render_png_bytes(&mut figure).await.map_err(|err| {
        engine_error_with_source(
            "Plot export failed.",
            PlottingBackendError::ImageExport(err),
        )
    })
}

#[cfg(feature = "plot-core")]
pub async fn render_figure_rgba_bytes(
    mut figure: Figure,
    width: u32,
    height: u32,
) -> BuiltinResult<Vec<u8>> {
    use runmat_plot::export::image::{ImageExportSettings, ImageExporter};

    let mut settings = ImageExportSettings::default();
    if width > 0 {
        settings.width = width;
    }
    if height > 0 {
        settings.height = height;
    }

    let mut exporter = ImageExporter::with_settings(settings)
        .await
        .map_err(|err| {
            engine_error_with_source(
                "Plot export initialization failed.",
                PlottingBackendError::ImageExportInit(err),
            )
        })?;
    exporter.set_theme_config(super::web::current_plot_theme_config());
    exporter
        .render_rgba_bytes(&mut figure)
        .await
        .map_err(|err| {
            engine_error_with_source(
                "Plot export failed.",
                PlottingBackendError::ImageExport(err),
            )
        })
}

#[cfg(feature = "plot-core")]
pub async fn render_figure_png_bytes_with_camera(
    mut figure: Figure,
    width: u32,
    height: u32,
    camera: &runmat_plot::core::Camera,
) -> BuiltinResult<Vec<u8>> {
    use runmat_plot::export::image::{ImageExportSettings, ImageExporter};

    let mut settings = ImageExportSettings::default();
    if width > 0 {
        settings.width = width;
    }
    if height > 0 {
        settings.height = height;
    }

    let mut exporter = ImageExporter::with_settings(settings)
        .await
        .map_err(|err| {
            engine_error_with_source(
                "Plot export initialization failed.",
                PlottingBackendError::ImageExportInit(err),
            )
        })?;
    exporter.set_theme_config(super::web::current_plot_theme_config());
    exporter
        .render_png_bytes_with_camera(&mut figure, camera)
        .await
        .map_err(|err| {
            engine_error_with_source(
                "Plot export failed.",
                PlottingBackendError::ImageExport(err),
            )
        })
}

#[cfg(feature = "plot-core")]
pub async fn render_figure_rgba_bytes_with_camera(
    mut figure: Figure,
    width: u32,
    height: u32,
    camera: &runmat_plot::core::Camera,
) -> BuiltinResult<Vec<u8>> {
    use runmat_plot::export::image::{ImageExportSettings, ImageExporter};

    let mut settings = ImageExportSettings::default();
    if width > 0 {
        settings.width = width;
    }
    if height > 0 {
        settings.height = height;
    }

    let mut exporter = ImageExporter::with_settings(settings)
        .await
        .map_err(|err| {
            engine_error_with_source(
                "Plot export initialization failed.",
                PlottingBackendError::ImageExportInit(err),
            )
        })?;
    exporter.set_theme_config(super::web::current_plot_theme_config());
    exporter
        .render_rgba_bytes_with_camera(&mut figure, camera)
        .await
        .map_err(|err| {
            engine_error_with_source(
                "Plot export failed.",
                PlottingBackendError::ImageExport(err),
            )
        })
}

#[cfg(feature = "plot-core")]
pub async fn render_figure_png_bytes_with_axes_cameras(
    mut figure: Figure,
    width: u32,
    height: u32,
    axes_cameras: &[runmat_plot::core::Camera],
) -> BuiltinResult<Vec<u8>> {
    use runmat_plot::export::image::{ImageExportSettings, ImageExporter};

    let mut settings = ImageExportSettings::default();
    if width > 0 {
        settings.width = width;
    }
    if height > 0 {
        settings.height = height;
    }

    let mut exporter = ImageExporter::with_settings(settings)
        .await
        .map_err(|err| {
            engine_error_with_source(
                "Plot export initialization failed.",
                PlottingBackendError::ImageExportInit(err),
            )
        })?;
    exporter.set_theme_config(super::web::current_plot_theme_config());
    exporter
        .render_png_bytes_with_axes_cameras(&mut figure, axes_cameras)
        .await
        .map_err(|err| {
            engine_error_with_source(
                "Plot export failed.",
                PlottingBackendError::ImageExport(err),
            )
        })
}

#[cfg(feature = "plot-core")]
pub async fn render_figure_rgba_bytes_with_axes_cameras(
    mut figure: Figure,
    width: u32,
    height: u32,
    axes_cameras: &[runmat_plot::core::Camera],
) -> BuiltinResult<Vec<u8>> {
    use runmat_plot::export::image::{ImageExportSettings, ImageExporter};

    let mut settings = ImageExportSettings::default();
    if width > 0 {
        settings.width = width;
    }
    if height > 0 {
        settings.height = height;
    }

    let mut exporter = ImageExporter::with_settings(settings)
        .await
        .map_err(|err| {
            engine_error_with_source(
                "Plot export initialization failed.",
                PlottingBackendError::ImageExportInit(err),
            )
        })?;
    exporter.set_theme_config(super::web::current_plot_theme_config());
    exporter
        .render_rgba_bytes_with_axes_cameras(&mut figure, axes_cameras)
        .await
        .map_err(|err| {
            engine_error_with_source(
                "Plot export failed.",
                PlottingBackendError::ImageExport(err),
            )
        })
}

#[cfg(feature = "plot-core")]
fn snapshot_theme() -> runmat_plot::styling::PlotThemeConfig {
    #[cfg(target_arch = "wasm32")]
    {
        super::web::current_plot_theme_config()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        runmat_plot::styling::export_theme_config()
    }
}

#[cfg(feature = "plot-core")]
/// Save a figure with the active host palette or a light background in a headless session.
pub async fn render_figure_snapshot(
    handle: FigureHandle,
    width: u32,
    height: u32,
    textmark: Option<String>,
) -> BuiltinResult<Vec<u8>> {
    render_figure_snapshot_with_theme(handle, width, height, textmark, snapshot_theme()).await
}

#[cfg(feature = "plot-core")]
/// Set the palette for this snapshot without changing the host or other figures.
pub async fn render_figure_snapshot_with_theme(
    handle: FigureHandle,
    width: u32,
    height: u32,
    textmark: Option<String>,
    theme: runmat_plot::styling::PlotThemeConfig,
) -> BuiltinResult<Vec<u8>> {
    const SNAPSHOT_CONTEXT: &str = "renderFigureImage";
    use runmat_plot::export::image::{ImageExportSettings, ImageExporter};
    log::debug!(
        "runmat-runtime: render_figure_snapshot.start handle={} width={} height={} textmark={}",
        handle.as_u32(),
        width,
        height,
        textmark.as_deref().unwrap_or("")
    );
    let figure = clone_figure(handle).ok_or_else(|| {
        map_control_flow_with_builtin(
            engine_error(format!("figure handle {} does not exist", handle.as_u32())),
            SNAPSHOT_CONTEXT,
        )
    })?;
    log::debug!(
        "runmat-runtime: render_figure_snapshot.figure_cloned handle={} axes={} elements={}",
        handle.as_u32(),
        figure.axes_metadata.len(),
        figure.statistics().total_plots
    );
    let mut settings = ImageExportSettings::default();
    if width > 0 {
        settings.width = width;
    }
    if height > 0 {
        settings.height = height;
    }
    let mut exporter = ImageExporter::with_settings(settings)
        .await
        .map_err(|err| {
            map_control_flow_with_builtin(
                engine_error_with_source(
                    "Plot export initialization failed.",
                    PlottingBackendError::ImageExportInit(err),
                ),
                SNAPSHOT_CONTEXT,
            )
        })?;
    exporter.set_theme_config(theme);
    exporter.set_textmark(textmark.as_deref());

    let mut figure = figure;
    let bytes = exporter
        .render_png_bytes(&mut figure)
        .await
        .map_err(|err| {
            log::warn!(
            "runmat-runtime: render_figure_snapshot.failed handle={} width={} height={} error={}",
            handle.as_u32(),
            width,
            height,
            err
        );
            map_control_flow_with_builtin(
                engine_error_with_source(
                    format!("Plot export failed: {err}"),
                    PlottingBackendError::ImageExport(err),
                ),
                SNAPSHOT_CONTEXT,
            )
        })?;
    log::debug!(
        "runmat-runtime: render_figure_snapshot.ok handle={} bytes={}",
        handle.as_u32(),
        bytes.len()
    );
    Ok(bytes)
}

#[cfg(feature = "plot-core")]
pub async fn render_figure_snapshot_with_camera_state(
    handle: FigureHandle,
    width: u32,
    height: u32,
    camera_state: super::web::PlotSurfaceCameraState,
    textmark: Option<String>,
) -> BuiltinResult<Vec<u8>> {
    const SNAPSHOT_CONTEXT: &str = "renderFigureImage";
    use runmat_plot::export::image::{ImageExportSettings, ImageExporter};
    log::debug!(
        "runmat-runtime: render_figure_snapshot_with_camera_state.start handle={} width={} height={} axes={}",
        handle.as_u32(),
        width,
        height,
        camera_state.axes.len()
    );
    let figure = clone_figure(handle).ok_or_else(|| {
        map_control_flow_with_builtin(
            engine_error(format!("figure handle {} does not exist", handle.as_u32())),
            SNAPSHOT_CONTEXT,
        )
    })?;

    let axes_cameras: Vec<runmat_plot::core::Camera> = camera_state
        .axes
        .iter()
        .map(surface_plot_camera_to_core_camera)
        .collect();

    let mut settings = ImageExportSettings::default();
    if width > 0 {
        settings.width = width;
    }
    if height > 0 {
        settings.height = height;
    }
    let mut exporter = ImageExporter::with_settings(settings)
        .await
        .map_err(|err| {
            map_control_flow_with_builtin(
                engine_error_with_source(
                    "Plot export initialization failed.",
                    PlottingBackendError::ImageExportInit(err),
                ),
                SNAPSHOT_CONTEXT,
            )
        })?;
    exporter.set_theme_config(snapshot_theme());
    exporter.set_textmark(textmark.as_deref());

    let mut figure = figure;
    let bytes = if axes_cameras.is_empty() {
        exporter.render_png_bytes(&mut figure).await
    } else {
        exporter
            .render_png_bytes_with_axes_cameras(&mut figure, &axes_cameras)
            .await
    }
    .map_err(|err| {
        log::warn!(
            "runmat-runtime: render_figure_snapshot_with_camera_state.failed handle={} axes={} error={}",
            handle.as_u32(),
            axes_cameras.len(),
            err
        );
        map_control_flow_with_builtin(
            engine_error_with_source(
                format!("Plot export failed: {err}"),
                PlottingBackendError::ImageExport(err),
            ),
            SNAPSHOT_CONTEXT,
        )
    })?;
    log::debug!(
        "runmat-runtime: render_figure_snapshot_with_camera_state.ok handle={} bytes={} axes={}",
        handle.as_u32(),
        bytes.len(),
        axes_cameras.len()
    );
    Ok(bytes)
}

#[cfg(feature = "plot-core")]
#[path = "engine/geometry_export.rs"]
mod geometry_export;
#[cfg(feature = "plot-core")]
pub use geometry_export::{
    measure_geometry_scene_observation, render_geometry_observation_snapshot,
    render_geometry_scene_observation_snapshot, render_geometry_scene_snapshot,
    render_geometry_scene_snapshot_with_camera_state,
    render_geometry_scene_snapshot_with_camera_state_scaled,
};

#[cfg(feature = "plot-core")]
fn surface_plot_camera_to_core_camera(
    state: &super::web::PlotCameraState,
) -> runmat_plot::core::Camera {
    let mut camera = runmat_plot::core::Camera::new();
    camera.position = glam::Vec3::new(state.position[0], state.position[1], state.position[2]);
    camera.target = glam::Vec3::new(state.target[0], state.target[1], state.target[2]);
    camera.up = glam::Vec3::new(state.up[0], state.up[1], state.up[2]);
    camera.zoom = state.zoom;
    camera.aspect_ratio = state.aspect_ratio.max(0.000_1);
    camera.projection = match state.projection {
        super::web::PlotCameraProjection::Perspective { fov, near, far } => {
            runmat_plot::core::camera::ProjectionType::Perspective {
                fov,
                near: near.max(1.0e-6),
                far: far.max(near + 1.0e-6),
            }
        }
        super::web::PlotCameraProjection::Orthographic {
            left,
            right,
            bottom,
            top,
            near,
            far,
        } => runmat_plot::core::camera::ProjectionType::Orthographic {
            left,
            right,
            bottom,
            top,
            near,
            far,
        },
    };
    camera.mark_dirty();
    camera
}

#[cfg(runmat_native_gui)]
pub(crate) mod native {
    use super::super::state::{install_figure_observer, FigureEventKind, FigureEventView};
    use super::*;
    use once_cell::sync::OnceCell;
    use runmat_plot::plots::Figure;
    use std::sync::Arc;
    use std::sync::RwLock;

    static FIGURE_EVENT_BRIDGE: OnceCell<()> = OnceCell::new();
    static PLOTTING_MODE_OVERRIDE: OnceCell<RwLock<Option<PlottingMode>>> = OnceCell::new();

    #[derive(Debug, Clone, Copy)]
    pub(super) enum PlottingMode {
        Auto,
        Interactive,
        Static,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum RuntimePlottingMode {
        Auto,
        Interactive,
        Static,
    }

    pub fn set_runtime_plotting_mode(mode: RuntimePlottingMode) {
        let lock = PLOTTING_MODE_OVERRIDE.get_or_init(|| RwLock::new(None));
        let mut guard = lock.write().expect("plotting mode lock poisoned");
        *guard = Some(match mode {
            RuntimePlottingMode::Auto => PlottingMode::Auto,
            RuntimePlottingMode::Interactive => PlottingMode::Interactive,
            RuntimePlottingMode::Static => PlottingMode::Static,
        });
    }

    pub fn render(handle: FigureHandle, figure: Figure) -> BuiltinResult<String> {
        ensure_figure_event_bridge();
        render_in_mode(handle, figure, detect_mode())
    }

    /// Automatic presentation is separate from explicit print/snapshot export.
    /// Hidden figures still close an existing window; metadata-only construction
    /// in static mode waits for content instead of trying to export a blank scene.
    pub(super) fn render_in_mode(
        handle: FigureHandle,
        mut figure: Figure,
        mode: PlottingMode,
    ) -> BuiltinResult<String> {
        if !figure.visible {
            runmat_plot::gui::lifecycle::request_close(handle.as_u32());
            return Ok(format!("Figure {} is hidden", handle.as_u32()));
        }
        if matches!(mode, PlottingMode::Static) && figure.is_empty() {
            return Ok(format!("Figure {} updated", handle.as_u32()));
        }
        match mode {
            PlottingMode::Interactive => interactive_export(handle, &mut figure),
            PlottingMode::Static => static_export(&mut figure, "plot.png"),
            // With no presentation host and no possible native window (no
            // display, or not the main thread), the figure stays in graphics
            // state, as MATLAB does under -nodisplay.
            PlottingMode::Auto if !runmat_plot::native_presentation_available() => {
                Ok(format!("Figure {} updated", handle.as_u32()))
            }
            PlottingMode::Auto => interactive_export(handle, &mut figure),
        }
    }

    fn detect_mode() -> PlottingMode {
        if let Some(lock) = PLOTTING_MODE_OVERRIDE.get() {
            let guard = lock.read().expect("plotting mode lock poisoned");
            if let Some(mode) = *guard {
                return mode;
            }
        }
        PlottingMode::Auto
    }

    fn interactive_export(handle: FigureHandle, figure: &mut Figure) -> BuiltinResult<String> {
        let figure_clone = figure.clone();
        runmat_plot::present_interactive_with_handle(handle.as_u32(), figure_clone).map_err(|err| {
            engine_error_with_source(
                "Interactive plotting failed. Please check GPU/GUI system setup.",
                err,
            )
        })
    }

    fn static_export(figure: &mut Figure, filename: &str) -> BuiltinResult<String> {
        if figure.is_empty() {
            return Err(engine_error("No plots found in figure to export"));
        }
        runmat_plot::show_plot_unified(figure.clone(), Some(filename))
            .map(|_| format!("Plot saved to {filename}"))
            .map_err(|err| {
                engine_error_with_source("Plot export failed.", PlottingBackendError::Static(err))
            })
    }

    fn ensure_figure_event_bridge() {
        FIGURE_EVENT_BRIDGE.get_or_init(|| {
            let observer: Arc<dyn for<'a> Fn(FigureEventView<'a>) + Send + Sync> =
                Arc::new(|event: FigureEventView<'_>| match event.kind {
                    FigureEventKind::Closed => {
                        runmat_plot::gui::lifecycle::request_close(event.handle.as_u32());
                    }
                    FigureEventKind::Updated
                        if event.figure.is_some_and(|figure| !figure.visible) =>
                    {
                        runmat_plot::gui::lifecycle::request_close(event.handle.as_u32());
                    }
                    FigureEventKind::Created
                    | FigureEventKind::Updated
                    | FigureEventKind::Cleared => {}
                });
            let _ = install_figure_observer(observer);
        });
    }
}

#[cfg(all(test, runmat_native_gui))]
#[path = "engine/native_presentation_tests.rs"]
mod native_presentation_tests;

#[cfg(all(test, feature = "plot-core"))]
mod tests {
    use super::render_figure_snapshot;
    use crate::builtins::plotting::plot::plot_builtin;
    use crate::builtins::plotting::state::{
        clear_figure, current_figure_handle, reset_hold_state_for_run, PlotTestLockGuard,
    };
    use crate::builtins::plotting::subplot::subplot_builtin;
    use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
    use crate::builtins::plotting::title::title_builtin;
    use crate::builtins::plotting::xlabel::xlabel_builtin;
    use crate::builtins::plotting::ylabel::ylabel_builtin;
    use futures::executor::block_on;
    use runmat_value::{Tensor, Value};

    fn setup_plot_tests() -> PlotTestLockGuard {
        let guard = lock_plot_registry();
        ensure_plot_test_env();
        reset_hold_state_for_run();
        let _ = clear_figure(None);
        guard
    }

    fn tensor_from(data: &[f64]) -> Tensor {
        Tensor::new(data.to_vec(), vec![data.len()]).expect("plot test vector")
    }

    #[test]
    fn render_figure_snapshot_supports_margin_style_two_axes_lines() {
        let _guard = setup_plot_tests();
        let x_mm: Vec<f64> = (-30..=30).map(|i| i as f64).collect();
        let y_mm: Vec<f64> = (-25..=25).map(|i| i as f64).collect();
        let centerline: Vec<f64> = x_mm
            .iter()
            .map(|x| 25.0 + 18.0 * (-(x / 11.0).powi(2)).exp())
            .collect();
        let vertical: Vec<f64> = y_mm
            .iter()
            .map(|y| 25.0 + 20.0 * (-(y / 9.0).powi(2)).exp())
            .collect();

        subplot_builtin(Value::Num(1.0), Value::Num(2.0), Value::Num(1.0)).expect("subplot 1");
        block_on(plot_builtin(vec![
            Value::Tensor(tensor_from(&x_mm)),
            Value::Tensor(tensor_from(&centerline)),
        ]))
        .expect("left plot");
        title_builtin(crate::builtins::common::test_support::builtin_arguments(
            vec![Value::String("Centerline slice".into())],
        ))
        .expect("left title");
        xlabel_builtin(crate::builtins::common::test_support::builtin_arguments(
            vec![Value::String("x (mm)".into())],
        ))
        .expect("left xlabel");
        ylabel_builtin(crate::builtins::common::test_support::builtin_arguments(
            vec![Value::String("temperature (C)".into())],
        ))
        .expect("left ylabel");

        subplot_builtin(Value::Num(1.0), Value::Num(2.0), Value::Num(2.0)).expect("subplot 2");
        block_on(plot_builtin(vec![
            Value::Tensor(tensor_from(&y_mm)),
            Value::Tensor(tensor_from(&vertical)),
        ]))
        .expect("right plot");
        title_builtin(crate::builtins::common::test_support::builtin_arguments(
            vec![Value::String("Vertical slice through source".into())],
        ))
        .expect("right title");
        xlabel_builtin(crate::builtins::common::test_support::builtin_arguments(
            vec![Value::String("y (mm)".into())],
        ))
        .expect("right xlabel");
        ylabel_builtin(crate::builtins::common::test_support::builtin_arguments(
            vec![Value::String("temperature (C)".into())],
        ))
        .expect("right ylabel");

        let handle = current_figure_handle();
        let bytes =
            block_on(render_figure_snapshot(handle, 1280, 720, None)).expect("snapshot render");
        assert!(bytes.len() > 1000, "expected nontrivial PNG payload");
    }
}
