//! Figure management for multiple overlaid plots
//!
//! This module provides the `Figure` struct that manages multiple plots in a single
//! coordinate system, handling overlays, legends, and proper rendering order.

use crate::core::{BoundingBox, GpuPackContext, RenderData};
use crate::plots::surface::ColorMap;
use crate::plots::{
    AreaPlot, BarChart, ContourFillPlot, ContourPlot, ErrorBar, Line3Plot, LinePlot, MeshPlot,
    PatchPlot, PieChart, QuiverPlot, ReferenceLine, ReferenceLineOrientation, Scatter3Plot,
    ScatterPlot, StairsPlot, StemPlot, SurfacePlot,
};
use glam::Vec4;
use log::trace;
use std::collections::HashMap;
#[path = "figure/axes_reset.rs"]
mod axes_reset;
#[path = "figure/dual_y.rs"]
mod dual_y;
pub use dual_y::AlternateYAxis;
#[path = "figure/colormap.rs"]
mod colormap;
#[path = "figure/color_range.rs"]
mod color_range;
#[path = "figure/y_direction.rs"]
mod y_direction;
#[path = "figure/geometry_source.rs"]
mod geometry_source;
pub use y_direction::YDirection;
#[path = "figure/ruler_style.rs"]
mod ruler_style;
pub use ruler_style::{
    AxesRulerStyle, TickDirection, DEFAULT_AXES_LINE_WIDTH, DEFAULT_RULER_COLOR,
};
#[path = "figure/dimensionality.rs"]
mod dimensionality;
#[path = "figure/axes_geometry.rs"]
mod axes_geometry;
use axes_geometry::PreparedAxesGeometry;
pub use axes_geometry::{
    numeric_ticks_for_readback, AxesGeometrySummary, AxisTickDimension, AxisTickValues,
};
#[path = "figure/axis_tick_labels.rs"]
mod axis_tick_labels;
pub use axis_tick_labels::AxisTickLabels;
#[path = "figure/limits.rs"]
mod limits;
#[path = "figure/preparation.rs"]
mod preparation;
#[path = "figure/persistence_projection/mod.rs"]
mod persistence_projection;
#[path = "figure/axes_grid_cell.rs"]
mod axes_grid_cell;
#[path = "figure/axes_position.rs"]
mod axes_position;
pub use axes_grid_cell::AxesGridCell;
pub use axes_position::{AxesPositionUnits, UI_AXES_DEFAULT_POSITION};
pub use limits::{
    display_bounds_2d, display_bounds_3d, positive_log_bounds, resolve_axis_bounds, AxisLimitAxis,
    AxisLimitMethod,
};
pub use persistence_projection::project_figure_for_persistence;
pub use persistence_projection::{
    FigureAnnotationRemap, FigureAxesContainerSelection, FigureAxesPersistenceSelection,
    FigureAxesRemap, FigureAxesSelectionKind, FigureDecoration, FigureDecorationRemap,
    FigurePersistenceProjection, FigurePersistenceProjectionError, FigurePersistenceSelection,
    FigurePlotRemap, FigureProjectionRemap,
};

type ViewBounds2D = (f64, f64, f64, f64);
type PerAxesViewBoundsRef<'a> = &'a [Option<ViewBounds2D>];

/// How the host presents this figure. Both kinds share the same graphics
/// model. A captured kind describes presentation, not live host authority.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum FigureKind {
    #[default]
    Plot,
    Ui,
}

impl FigureKind {
    pub(crate) fn is_plot(&self) -> bool {
        *self == Self::Plot
    }
}

/// A figure that can contain multiple overlaid plots
#[derive(Debug, Clone)]
pub struct Figure {
    kind: FigureKind,
    /// All plots in this figure
    plots: Vec<PlotElement>,
    ui_tables: Vec<UiTablePresentation>,
    app_control_frames: Vec<super::app_control::AppControlFrame>,
    app_menu_bar: Option<super::menu_bar::MenuBarFrame>,

    /// Figure-level settings
    pub name: Option<String>,
    pub number_title: bool,
    pub handle_visibility: &'static str,
    pub visible: bool,
    pub position: [f64; 4],
    /// Position was set by the program (not the constructor default). A
    /// native window for a plot figure then opens at that size.
    pub position_explicit: bool,
    pub title: Option<String>,
    pub annotations: Vec<FigureAnnotation>,
    pub sg_title: Option<String>,
    pub x_label: Option<String>,
    pub y_label: Option<String>,
    pub z_label: Option<String>,
    pub legend_enabled: bool,
    pub grid_enabled: bool,
    pub minor_grid_enabled: bool,
    pub box_enabled: bool,
    pub background_color: Vec4,
    pub theme_mode: crate::styling::FigureThemeMode,

    /// Axis limits (None = auto-scale)
    pub x_limits: Option<(f64, f64)>,
    pub y_limits: Option<(f64, f64)>,
    pub z_limits: Option<(f64, f64)>,

    /// Axis scales
    pub x_log: bool,
    pub y_log: bool,

    /// Axis aspect handling
    pub axis_equal: bool,

    /// Global colormap and colorbar
    pub colormap: ColorMap,
    /// Figure-owned defaults for new/reset axes, distinct from the active-axes mirror.
    pub default_colormap: ColorMap,
    pub default_colormap_length: usize,
    pub colorbar_enabled: bool,

    /// Color mapping limits for all color-mapped plots in this figure (caxis)
    pub color_limits: Option<(f64, f64)>,

    /// Cached data
    bounds: Option<BoundingBox>,
    dirty: bool,
    prepared_axes_geometry: Vec<Option<PreparedAxesGeometry>>,

    /// Subplot grid configuration (rows x cols). Defaults to 1x1.
    pub axes_rows: usize,
    pub axes_cols: usize,
    /// For each plot element, the axes index (row-major, 0..rows*cols-1)
    plot_axes_indices: Vec<usize>,

    /// Exact source grid cells retained when a hierarchy is compacted.
    axes_grid_cells: Vec<Option<AxesGridCell>>,

    /// The axes index whose annotation metadata is currently active.
    pub active_axes_index: usize,

    /// Per-axes metadata used for subplot-correct annotations and legend state.
    pub axes_metadata: Vec<AxesMetadata>,
    pub sg_title_style: TextStyle,

    /// The geometry scene (a field result or model) this figure was imported from; see
    /// `figure/geometry_source.rs`.
    geometry_source: Option<std::sync::Arc<crate::geometry_scene::GeometryScene>>,
}

/// A normalized canvas overlay. Segment extents are signed, so the
/// original direction is preserved when the figure is resized.
#[derive(Debug, Clone)]
pub struct FigureAnnotation {
    pub horizontal_alignment: &'static str,
    pub vertical_alignment: &'static str,
    pub font_name: String,
    pub fit_box_to_text: bool,
    pub line_style: &'static str,
    pub id: u64,
    pub kind: &'static str,
    pub position: [f64; 4],
    pub text: String,
    pub color: Option<Vec4>,
    pub edge: Option<Vec4>,
    pub fill: Option<Vec4>,
    pub font_size: f32,
    pub width: f32,
    pub visible: bool,
}

#[derive(Debug, Clone)]
pub struct TextStyle {
    pub color: Option<Vec4>,
    pub font_size: Option<f32>,
    pub font_name: Option<String>,
    pub font_weight: Option<String>,
    pub font_angle: Option<String>,
    pub interpreter: Option<String>,
    pub visible: bool,
    /// MATLAB `HorizontalAlignment` ("left", "center", "right") for text placed in the axes.
    pub horizontal_alignment: Option<String>,
    /// MATLAB `VerticalAlignment` ("top", "middle", "bottom", ...) for text placed in the axes.
    pub vertical_alignment: Option<String>,
    /// Counterclockwise rotation about the text anchor, in degrees.
    pub rotation: Option<f64>,
}

impl Default for TextStyle {
    fn default() -> Self {
        Self {
            color: None,
            font_size: None,
            font_name: None,
            font_weight: None,
            font_angle: None,
            interpreter: None,
            visible: true,
            horizontal_alignment: None,
            vertical_alignment: None,
            rotation: None,
        }
    }
}

impl TextStyle {
    fn retained_snapshot_bytes(&self) -> Option<usize> {
        let mut total = 0usize;
        for value in [
            self.font_name.as_ref(),
            self.font_weight.as_ref(),
            self.font_angle.as_ref(),
            self.interpreter.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            crate::plots::clone_budget::add(&mut total, value.capacity())?;
        }
        Some(total)
    }
}

#[derive(Debug, Clone)]
pub struct LegendStyle {
    pub location: Option<String>,
    pub visible: bool,
    pub font_size: Option<f32>,
    pub font_weight: Option<String>,
    pub font_angle: Option<String>,
    pub interpreter: Option<String>,
    pub box_visible: Option<bool>,
    pub orientation: Option<String>,
    pub text_color: Option<Vec4>,
}

impl Default for LegendStyle {
    fn default() -> Self {
        Self {
            location: None,
            visible: true,
            font_size: None,
            font_weight: None,
            font_angle: None,
            interpreter: None,
            box_visible: None,
            orientation: None,
            text_color: None,
        }
    }
}

impl LegendStyle {
    fn retained_snapshot_bytes(&self) -> Option<usize> {
        let mut total = 0usize;
        for value in [
            self.location.as_ref(),
            self.font_weight.as_ref(),
            self.font_angle.as_ref(),
            self.interpreter.as_ref(),
            self.orientation.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            crate::plots::clone_budget::add(&mut total, value.capacity())?;
        }
        Some(total)
    }
}

#[derive(Debug, Clone, Default)]
pub struct AxesMetadata {
    /// A retired slot keeps other axes indices stable and can be reused by a
    /// later construction. Runtime retires the slot's external receivers too.
    pub retired: bool,
    pub colormap_length: usize,
    pub y_direction: YDirection,
    /// Background, ruler colors and width, tick direction, XDir, PositionConstraint.
    pub ruler: AxesRulerStyle,
    pub presentation: AxesPresentation,
    /// The runtime holds a press consumer for this Axes (a ButtonDownFcn), so
    /// a host routes primary presses on its plot box to the runtime.
    pub takes_presses: bool,
    /// Absent on unconfigured ordinary axes; UI axes set their own default.
    pub next_plot: Option<AxesNextPlot>,
    pub axes_kind: AxesKind,
    pub overlay_parent: Option<usize>,
    /// UIAxes placement in an app Grid, independent of subplot and plotyy.
    pub app_grid_placement: Option<super::app_grid::AppGridPlacement>,
    pub alternate_y: Option<Box<AlternateYAxis>>,
    pub y_axis_location: String,
    pub position: [f64; 4],
    pub position_explicit: bool,
    pub units: String,
    pub title: Option<String>,
    pub subtitle: Option<String>,
    pub x_label: Option<String>,
    pub y_label: Option<String>,
    pub z_label: Option<String>,
    pub x_ticks: Option<AxisTickValues>,
    pub y_ticks: Option<AxisTickValues>,
    pub x_tick_labels: Option<AxisTickLabels>,
    pub y_tick_labels: Option<AxisTickLabels>,
    pub x_tick_format: Option<String>,
    pub y_tick_format: Option<String>,
    pub x_tick_label_rotation: Option<f64>,
    pub y_tick_label_rotation: Option<f64>,
    /// Axes `TickLabelInterpreter` ("tex", "latex", "none"); `None` is the
    /// default 'tex'.
    pub tick_label_interpreter: Option<String>,
    pub x_limits: Option<(f64, f64)>,
    pub y_limits: Option<(f64, f64)>,
    pub z_limits: Option<(f64, f64)>,
    pub x_limit_method: AxisLimitMethod,
    pub y_limit_method: AxisLimitMethod,
    pub z_limit_method: AxisLimitMethod,
    pub x_log: bool,
    pub y_log: bool,
    pub view_azimuth_deg: Option<f32>,
    pub view_elevation_deg: Option<f32>,
    pub view_revision: u64,
    pub grid_directions: Option<[bool; 3]>,
    pub grid_enabled: bool,
    pub minor_grid_enabled: bool,
    pub minor_grid_explicit: bool,
    pub hidden_line_removal: bool,
    pub box_enabled: bool,
    pub axis_equal: bool,
    pub square_plot_box: bool,
    pub frozen_plot_box: Option<[f64; 3]>,
    pub camera_view_angle_manual: bool,
    pub data_aspect_ratio: [f64; 3],
    pub data_aspect_ratio_mode: String,
    pub legend_enabled: bool,
    pub colorbar_enabled: bool,
    pub colormap: ColorMap,
    pub color_order: Option<Vec<Vec4>>,
    pub color_limits: Option<(f64, f64)>,
    pub axes_style: TextStyle,
    pub title_style: TextStyle,
    pub subtitle_style: TextStyle,
    pub x_label_style: TextStyle,
    pub y_label_style: TextStyle,
    pub z_label_style: TextStyle,
    pub legend_style: LegendStyle,
    /// Legend entry order as figure plot indices, set by `legend(subset, labels)`.
    /// Empty means plot order. Plot removal remaps it.
    pub legend_order: Vec<usize>,
    pub world_text_annotations: Vec<TextAnnotation>,
}

/// Identifies the axes object independently of its coordinate system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AxesPresentation {
    #[default]
    Plot,
    Ui,
}

impl AxesPresentation {
    pub(crate) fn is_plot(&self) -> bool {
        *self == Self::Plot
    }
}

/// Axes policy when a high-level plot is about to add a series.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AxesNextPlot {
    Add,
    ReplaceChildren,
    Replace,
    ReplaceAll,
}

impl AxesNextPlot {
    pub fn parse(text: &str) -> Option<Self> {
        [
            Self::Add,
            Self::ReplaceChildren,
            Self::Replace,
            Self::ReplaceAll,
        ]
        .into_iter()
        .find(|mode| mode.as_str().eq_ignore_ascii_case(text))
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::ReplaceChildren => "replacechildren",
            Self::Replace => "replace",
            Self::ReplaceAll => "replaceall",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AxesKind {
    #[default]
    Cartesian,
    Polar,
}

#[derive(Debug, Clone)]
pub struct TextAnnotation {
    pub position: glam::Vec3,
    pub text: String,
    pub style: TextStyle,
}

/// The text decorations an axes owns besides its world annotations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxesText {
    Title,
    Subtitle,
    XLabel,
    YLabel,
    ZLabel,
}

pub struct AxesClearRemap {
    pub plots: Vec<Option<usize>>,
    pub retained_annotations: HashMap<(usize, usize), usize>,
}

impl AxesMetadata {
    /// Major grid lines perpendicular to the x, y and z rulers.
    pub fn major_grid_directions(&self) -> [bool; 3] {
        self.grid_directions.unwrap_or([self.grid_enabled; 3])
    }
    fn retained_snapshot_bytes(&self) -> Option<usize> {
        let mut total = 0usize;
        crate::plots::clone_budget::add(&mut total, self.colormap.retained_snapshot_bytes()?)?;
        if let Some(other) = &self.alternate_y {
            crate::plots::clone_budget::add(&mut total, other.retained_bytes()?)?;
        }
        for value in [
            Some(&self.y_axis_location),
            Some(&self.units),
            self.title.as_ref(),
            self.subtitle.as_ref(),
            self.x_label.as_ref(),
            self.y_label.as_ref(),
            self.z_label.as_ref(),
            self.x_tick_format.as_ref(),
            self.y_tick_format.as_ref(),
            Some(&self.data_aspect_ratio_mode),
        ]
        .into_iter()
        .flatten()
        {
            crate::plots::clone_budget::add(&mut total, value.capacity())?;
        }
        for values in [&self.x_ticks, &self.y_ticks].into_iter().flatten() {
            crate::plots::clone_budget::add(
                &mut total,
                crate::plots::clone_budget::arc_slice::<f64>(values.len())?,
            )?;
        }
        for labels in [&self.x_tick_labels, &self.y_tick_labels]
            .into_iter()
            .flatten()
        {
            crate::plots::clone_budget::add(&mut total, labels.retained_bytes()?)?;
        }
        crate::plots::clone_budget::add(
            &mut total,
            crate::plots::clone_budget::vec::<Vec4>(
                self.color_order.as_ref().map_or(0, Vec::capacity),
            )?,
        )?;
        for style in [
            &self.axes_style,
            &self.title_style,
            &self.subtitle_style,
            &self.x_label_style,
            &self.y_label_style,
            &self.z_label_style,
        ] {
            crate::plots::clone_budget::add(&mut total, style.retained_snapshot_bytes()?)?;
        }
        crate::plots::clone_budget::add(&mut total, self.legend_style.retained_snapshot_bytes()?)?;
        crate::plots::clone_budget::add(
            &mut total,
            crate::plots::clone_budget::vec::<TextAnnotation>(
                self.world_text_annotations.capacity(),
            )?,
        )?;
        for annotation in &self.world_text_annotations {
            crate::plots::clone_budget::add(&mut total, annotation.text.capacity())?;
            crate::plots::clone_budget::add(
                &mut total,
                annotation.style.retained_snapshot_bytes()?,
            )?;
        }
        Some(total)
    }
}

/// A plot element that can be any type of plot
#[derive(Debug, Clone)]
pub enum PlotElement {
    Line(LinePlot),
    Scatter(ScatterPlot),
    Bar(BarChart),
    ErrorBar(Box<ErrorBar>),
    Stairs(StairsPlot),
    Stem(StemPlot),
    Area(AreaPlot),
    Quiver(QuiverPlot),
    Pie(PieChart),
    Surface(SurfacePlot),
    Mesh(Box<MeshPlot>),
    Patch(PatchPlot),
    Line3(Line3Plot),
    Scatter3(Scatter3Plot),
    Contour(ContourPlot),
    ContourFill(ContourFillPlot),
    ReferenceLine(ReferenceLine),
}

/// Legend entry for a plot
#[derive(Debug, Clone)]
pub struct LegendEntry {
    pub label: String,
    pub color: Vec4,
    pub plot_type: PlotType,
    /// The series' marker, drawn in its swatch as MATLAB's legend draws it.
    pub marker: Option<LegendMarker>,
    /// False for a marker-only line (`'o'` with no line style): the swatch has no segment.
    pub line_visible: bool,
    /// The segment's dash pattern, as the series draws it (`'--'`, `':'`, `'-.'`).
    pub line_style: crate::plots::line::LineStyle,
}

#[derive(Debug, Clone)]
pub struct LegendMarker {
    pub kind: crate::plots::scatter::MarkerStyle,
    pub face_color: Vec4,
    pub edge_color: Vec4,
    pub filled: bool,
}

/// Radius (in pie units) of the point each slice label hangs from.
pub const PIE_LABEL_RADIUS: f32 = 1.1;

#[derive(Debug, Clone)]
pub struct PieLabelEntry {
    pub label: String,
    pub position: glam::Vec2,
}

/// Type of plot for legend rendering
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlotType {
    Line,
    Scatter,
    Bar,
    ErrorBar,
    Stairs,
    Stem,
    Area,
    Quiver,
    Pie,
    Surface,
    Mesh,
    Patch,
    Line3,
    Scatter3,
    Contour,
    ContourFill,
    ReferenceLine,
}

#[path = "figure/metadata_budget.rs"]
mod metadata_budget;
pub use metadata_budget::FigureMetadataOverlay;
#[path = "figure/ui_table.rs"]
mod ui_table;
#[path = "figure/ui_table_raster.rs"]
mod ui_table_raster;
pub(crate) use ui_table::bounded_table_presentations;
pub use ui_table::{
    UiTableCellStyle, UiTableFontAngle, UiTableFontWeight, UiTableGridPlacement,
    UiTableHorizontalClipping, UiTableIcon, UiTableIconAlignment, UiTablePresentation,
    UiTablePreviewText, UiTableStyleLayer, UiTableStyleTarget, UiTableTextAlignment,
};
pub(super) use ui_table_raster::bounded_sequence;
pub use ui_table_raster::UiTableRasterIcon;

/// One bounded replacement of the table presentation list. Preparation does
/// not clone the Figure's plot or axes state.
pub struct PreparedUiTableProjection {
    tables: Vec<UiTablePresentation>,
    controls: Option<Vec<super::app_control::AppControlFrame>>,
    retained_bytes: usize,
}

impl PreparedUiTableProjection {
    pub fn retained_snapshot_bytes(&self) -> usize {
        self.retained_bytes
    }
}

fn retained_ui_table_bytes(tables: &[UiTablePresentation], capacity: usize) -> Option<usize> {
    let mut bytes = crate::plots::clone_budget::vec::<UiTablePresentation>(capacity)?;
    for table in tables {
        crate::plots::clone_budget::add(&mut bytes, table.retained_snapshot_bytes()?)?;
    }
    Some(bytes)
}

impl Figure {
    /// Proposed text metadata uses the same retained-body accounting as a
    /// real snapshot, without cloning plot data or its backing allocations.
    pub fn retained_snapshot_bytes_with_metadata<'a>(
        &self,
        overlays: impl IntoIterator<Item = FigureMetadataOverlay<'a>>,
    ) -> Option<usize> {
        let current = self.retained_snapshot_bytes()?;
        let body = current.checked_sub(self.metadata_overlay().retained_bytes(self)?)?;
        let mut maximum: Option<usize> = None;
        for overlay in overlays {
            let bytes = body.checked_add(overlay.retained_bytes(self)?)?;
            maximum = Some(maximum.map_or(bytes, |maximum| maximum.max(bytes)));
        }
        maximum.or(Some(current))
    }

    pub fn metadata_overlay(&self) -> FigureMetadataOverlay<'_> {
        FigureMetadataOverlay {
            name: self.name.as_ref(),
            sg_title: self.sg_title.as_ref(),
            sg_title_style: &self.sg_title_style,
            active_axes: None,
        }
    }

    /// Bound a selected clear's copy of the old scene plus any change to
    /// the active-axes mirror and the defaults installed in retired slots.
    pub fn grid_clear_retention_upper_bound(
        &self,
        active_axes: usize,
        retired_slots: usize,
    ) -> Option<usize> {
        let original = self.metadata_overlay();
        let mut overlay = original;
        overlay.active_axes = Some(active_axes);
        let projected = self.retained_snapshot_bytes_with_metadata([original, overlay])?;
        let defaults = Self::default_axes_metadata()
            .retained_snapshot_bytes()?
            .checked_add(self.default_colormap.retained_snapshot_bytes()?)?;
        projected.checked_add(defaults.checked_mul(retired_slots)?)
    }

    /// Heap bytes retained by an immutable snapshot of this figure.
    ///
    /// Shared GPU buffers are cheap resident handles. Reference-counted host
    /// tables are included because the snapshot pins their payloads in memory.
    pub fn retained_snapshot_bytes(&self) -> Option<usize> {
        let mut total = crate::plots::clone_budget::vec::<PlotElement>(self.plots.capacity())?;
        crate::plots::clone_budget::add(
            &mut total,
            crate::plots::clone_budget::vec::<Option<PreparedAxesGeometry>>(
                self.prepared_axes_geometry.capacity(),
            )?,
        )?;
        crate::plots::clone_budget::add(
            &mut total,
            retained_ui_table_bytes(&self.ui_tables, self.ui_tables.capacity())?,
        )?;
        crate::plots::clone_budget::add(
            &mut total,
            crate::plots::clone_budget::vec::<super::app_control::AppControlFrame>(
                self.app_control_frames.capacity(),
            )?,
        )?;
        for control in &self.app_control_frames {
            crate::plots::clone_budget::add(&mut total, control.retained_payload_bytes()?)?;
        }
        if let Some(menu) = &self.app_menu_bar {
            crate::plots::clone_budget::add(&mut total, menu.retained_bytes()?)?;
        }
        crate::plots::clone_budget::add(&mut total, self.colormap.retained_snapshot_bytes()?)?;
        crate::plots::clone_budget::add(
            &mut total,
            self.default_colormap.retained_snapshot_bytes()?,
        )?;
        crate::plots::clone_budget::add(
            &mut total,
            crate::plots::clone_budget::vec::<FigureAnnotation>(self.annotations.capacity())?,
        )?;
        for shape in &self.annotations {
            crate::plots::clone_budget::add(&mut total, shape.font_name.capacity())?;
            crate::plots::clone_budget::add(&mut total, shape.text.capacity())?;
        }
        for value in [
            self.name.as_ref(),
            self.title.as_ref(),
            self.sg_title.as_ref(),
            self.x_label.as_ref(),
            self.y_label.as_ref(),
            self.z_label.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            crate::plots::clone_budget::add(&mut total, value.capacity())?;
        }
        crate::plots::clone_budget::add(
            &mut total,
            crate::plots::clone_budget::vec::<usize>(self.plot_axes_indices.capacity())?,
        )?;
        crate::plots::clone_budget::add(
            &mut total,
            crate::plots::clone_budget::vec::<Option<AxesGridCell>>(
                self.axes_grid_cells.capacity(),
            )?,
        )?;
        crate::plots::clone_budget::add(
            &mut total,
            crate::plots::clone_budget::vec::<AxesMetadata>(self.axes_metadata.capacity())?,
        )?;
        crate::plots::clone_budget::add(
            &mut total,
            self.sg_title_style.retained_snapshot_bytes()?,
        )?;
        for plot in &self.plots {
            crate::plots::clone_budget::add(&mut total, plot.retained_snapshot_bytes()?)?;
        }
        for axes in &self.axes_metadata {
            crate::plots::clone_budget::add(&mut total, axes.retained_snapshot_bytes()?)?;
        }
        Some(total)
    }

    fn default_axes_metadata() -> AxesMetadata {
        AxesMetadata {
            axes_kind: AxesKind::Cartesian,
            overlay_parent: None,
            app_grid_placement: None,
            alternate_y: None,
            y_axis_location: "left".into(),
            position: [0.13, 0.11, 0.775, 0.815],
            position_explicit: false,
            units: "normalized".into(),
            x_limits: None,
            y_limits: None,
            z_limits: None,
            grid_directions: None,
            grid_enabled: true,
            minor_grid_enabled: false,
            hidden_line_removal: true,
            box_enabled: true,
            axis_equal: false,
            square_plot_box: false,
            frozen_plot_box: None,
            camera_view_angle_manual: false,
            data_aspect_ratio: [1.0, 1.0, 1.0],
            data_aspect_ratio_mode: "auto".into(),
            // As in MATLAB, a legend is shown only once `legend` is called.
            legend_enabled: false,
            colorbar_enabled: false,
            colormap: ColorMap::Parula,
            colormap_length: 256,
            color_limits: None,
            ..Default::default()
        }
    }

    /// Create a new empty figure
    pub fn new() -> Self {
        Self::new_with_kind(FigureKind::Plot)
    }

    /// Create an empty figure with a specified host presentation.
    pub fn new_with_kind(kind: FigureKind) -> Self {
        Self {
            kind,
            plots: Vec::new(),
            ui_tables: Vec::new(),
            app_control_frames: Vec::new(),
            app_menu_bar: None,
            name: None,
            number_title: kind == FigureKind::Plot,
            handle_visibility: "on",
            visible: true,
            position: [0.0, 0.0, 560.0, 420.0],
            position_explicit: false,
            title: None,
            annotations: Vec::new(),
            sg_title: None,
            x_label: None,
            y_label: None,
            z_label: None,
            legend_enabled: false,
            grid_enabled: true,
            minor_grid_enabled: false,
            box_enabled: true,
            background_color: Vec4::new(1.0, 1.0, 1.0, 1.0), // White background
            theme_mode: crate::styling::FigureThemeMode::Auto,
            x_limits: None,
            y_limits: None,
            z_limits: None,
            x_log: false,
            y_log: false,
            axis_equal: false,
            colormap: ColorMap::Parula,
            default_colormap: ColorMap::Parula,
            default_colormap_length: 256,
            colorbar_enabled: false,
            color_limits: None,
            bounds: None,
            dirty: true,
            prepared_axes_geometry: Vec::new(),
            axes_rows: 1,
            axes_cols: 1,
            plot_axes_indices: Vec::new(),
            axes_grid_cells: vec![None],
            active_axes_index: 0,
            axes_metadata: vec![Self::initial_axes_metadata(kind)],
            sg_title_style: TextStyle::default(),
            geometry_source: None,
        }
    }

    fn initial_axes_metadata(kind: FigureKind) -> AxesMetadata {
        // The renderer retains one layout slot even when the Figure has no
        // axes child. App figures begin with that slot unavailable.
        AxesMetadata {
            retired: kind == FigureKind::Ui,
            ..Self::default_axes_metadata()
        }
    }

    pub fn kind(&self) -> FigureKind {
        self.kind
    }

    pub fn ui_tables(&self) -> &[UiTablePresentation] {
        &self.ui_tables
    }

    pub fn insert_ui_table(&mut self, table: UiTablePresentation) -> Result<(), &'static str> {
        self.check_ui_table_insert(&table)?;
        if !Self::validates_table_placements(&self.app_control_frames, std::slice::from_ref(&table))
        {
            return Err("table placement has no live grid covering its cell");
        }
        self.ui_tables.push(table);
        if !self.validates_app_grid_axes() {
            self.ui_tables.pop();
            return Err("table overlaps a selected app grid axes");
        }
        Ok(())
    }

    fn check_ui_table_insert(&self, table: &UiTablePresentation) -> Result<(), &'static str> {
        if self.kind != FigureKind::Ui
            || self.geometry_source.is_some()
            || self.ui_tables.len() >= UiTablePresentation::MAX_COMPONENTS
            || !table.is_valid()
            || self.ui_tables.iter().any(|entry| entry.id() == table.id())
        {
            return Err("an app figure cannot admit this table projection");
        }
        Ok(())
    }

    fn validates_table_placements(
        frames: &[super::app_control::AppControlFrame],
        tables: &[UiTablePresentation],
    ) -> bool {
        tables.iter().all(|table| {
            table.grid_placement().is_none_or(|placement| {
                frames
                    .iter()
                    .find(|frame| frame.slot == placement.parent_slot)
                    .and_then(|frame| frame.grid.as_ref())
                    .is_some_and(|grid| grid.contains(placement.cell))
            })
        })
    }

    pub fn prepare_ui_table_insertion(
        &self,
        table: UiTablePresentation,
    ) -> Result<PreparedUiTableProjection, &'static str> {
        self.check_ui_table_insert(&table)?;
        let mut tables = self.ui_tables.clone();
        tables.push(table);
        self.prepare_ui_table_projection(tables, None)
    }

    /// Reserve the Table and its auto-grown GridLayout tracks in one scene.
    pub fn prepare_grid_ui_table_insertion(
        &self,
        table: UiTablePresentation,
        controls: Vec<super::app_control::AppControlFrame>,
    ) -> Result<PreparedUiTableProjection, &'static str> {
        self.check_ui_table_insert(&table)?;
        if !super::app_control::valid_tree(&controls) {
            return Err("invalid app grid while preparing table placement");
        }
        let mut tables = self.ui_tables.clone();
        tables.push(table);
        self.prepare_ui_table_projection(tables, Some(controls))
    }

    /// Budget the complete replacement using the same retained table list as
    /// insertion. The scene owner admits it before cloning the Figure.
    pub fn prepare_ui_table_style_replacement(
        &self,
        id: u32,
        styles: Vec<UiTableStyleLayer>,
    ) -> Result<PreparedUiTableProjection, &'static str> {
        let mut tables = self.ui_tables.clone();
        tables
            .iter_mut()
            .find(|table| table.id() == id)
            .ok_or("no table projection with that id")?
            .replace_styles(styles)?;
        self.prepare_ui_table_projection(tables, None)
    }

    /// Replace one table's Data preview. The table keeps its position and
    /// grid placement; `styles` is the paint list projected onto the new
    /// preview.
    pub fn prepare_ui_table_data_replacement(
        &self,
        mut table: UiTablePresentation,
        styles: Vec<UiTableStyleLayer>,
    ) -> Result<PreparedUiTableProjection, &'static str> {
        let mut tables = self.ui_tables.clone();
        let current = tables
            .iter_mut()
            .find(|entry| entry.id() == table.id())
            .ok_or("no table projection with that id")?;
        table.adopt_placement(current);
        table.replace_styles(styles)?;
        if !table.is_valid() {
            return Err("an app figure cannot admit this table projection");
        }
        *current = table;
        self.prepare_ui_table_projection(tables, None)
    }

    pub fn prepare_ui_table_placement_replacement(
        &self,
        id: u32,
        placement: UiTableGridPlacement,
    ) -> Result<PreparedUiTableProjection, &'static str> {
        let mut tables = self.ui_tables.clone();
        tables
            .iter_mut()
            .find(|table| table.id() == id)
            .ok_or("no table projection with that id")?
            .place_in_grid(placement);
        self.prepare_ui_table_projection(tables, None)
    }

    fn prepare_ui_table_projection(
        &self,
        tables: Vec<UiTablePresentation>,
        controls: Option<Vec<super::app_control::AppControlFrame>>,
    ) -> Result<PreparedUiTableProjection, &'static str> {
        if !Self::validates_table_placements(
            controls.as_deref().unwrap_or(&self.app_control_frames),
            &tables,
        ) || !self.validates_grid_axes_scene(
            controls.as_deref().unwrap_or(&self.app_control_frames),
            &tables,
        ) {
            return Err("table placement has no live grid covering its cell");
        }
        let retained_bytes = (|| {
            let scene_bytes = match &controls {
                Some(frames) => self.app_control_proposal_bytes(frames, frames.capacity())?,
                None => self.retained_snapshot_bytes()?,
            };
            scene_bytes
                .checked_sub(retained_ui_table_bytes(
                    &self.ui_tables,
                    self.ui_tables.capacity(),
                )?)?
                .checked_add(retained_ui_table_bytes(&tables, tables.capacity())?)
        })()
        .ok_or("app table scene retention overflowed")?;
        Ok(PreparedUiTableProjection {
            tables,
            controls,
            retained_bytes,
        })
    }

    /// Materialize only after the selected host admits the prepared bound.
    /// The caller authenticates the unchanged source Figure before publishing.
    pub fn clone_with_ui_table_projection(&self, projection: PreparedUiTableProjection) -> Self {
        let mut candidate = self.clone();
        candidate.ui_tables = projection.tables;
        if let Some(controls) = projection.controls {
            candidate.app_control_frames = controls;
        }
        candidate
    }

    pub fn remove_ui_table(&mut self, id: u32) -> bool {
        if let Some(index) = self.ui_tables.iter().position(|table| table.id() == id) {
            if let Some(placement) = self.ui_tables[index].grid_placement() {
                if let Some(parent) = self
                    .app_control_frames
                    .iter_mut()
                    .find(|frame| frame.slot == placement.parent_slot)
                {
                    parent
                        .grid_child_order
                        .retain(|key| *key != runmat_value::GraphicsGridChild::UiTable(id));
                }
            }
            self.ui_tables.remove(index);
            true
        } else {
            false
        }
    }

    /// Replace visual cell overrides on a locally owned Figure candidate.
    /// The runtime registry authenticates the live receiver before committing.
    pub fn replace_ui_table_styles(
        &mut self,
        id: u32,
        styles: Vec<UiTableStyleLayer>,
    ) -> Result<(), &'static str> {
        self.ui_tables
            .iter_mut()
            .find(|table| table.id() == id)
            .ok_or("no table projection with that id")?
            .replace_styles(styles)
    }

    pub fn app_control_frames(&self) -> &[super::app_control::AppControlFrame] {
        &self.app_control_frames
    }

    pub fn app_menu_bar(&self) -> Option<&super::menu_bar::MenuBarFrame> {
        self.app_menu_bar.as_ref()
    }

    pub fn replace_app_menu_bar(&mut self, bar: Option<super::menu_bar::MenuBarFrame>) {
        self.app_menu_bar = bar;
    }

    pub fn app_menu_proposal_bytes(
        &self,
        bar: Option<&super::menu_bar::MenuBarFrame>,
    ) -> Option<usize> {
        let current = self
            .app_menu_bar
            .as_ref()
            .map_or(Some(0), |bar| bar.retained_bytes())?;
        let next = bar.map_or(Some(0), |bar| bar.retained_bytes())?;
        self.retained_snapshot_bytes()?
            .checked_sub(current)?
            .checked_add(next)
    }

    pub fn app_control_proposal_bytes(
        &self,
        frames: &[super::app_control::AppControlFrame],
        capacity: usize,
    ) -> Option<usize> {
        let frame_bytes = |frames: &[super::app_control::AppControlFrame], capacity| {
            let mut bytes =
                crate::plots::clone_budget::vec::<super::app_control::AppControlFrame>(capacity)?;
            for frame in frames {
                crate::plots::clone_budget::add(&mut bytes, frame.retained_payload_bytes()?)?;
            }
            Some(bytes)
        };
        self.retained_snapshot_bytes()?
            .checked_sub(frame_bytes(
                &self.app_control_frames,
                self.app_control_frames.capacity(),
            )?)?
            .checked_add(frame_bytes(frames, capacity)?)
    }

    /// Replace the complete visualization payload, without creating live
    /// receiver identities or replacing any plot/axes data.
    pub fn replace_app_control_frames(
        &mut self,
        frames: Vec<super::app_control::AppControlFrame>,
    ) -> Result<(), &'static str> {
        if self.geometry_source.is_some()
            || (self.kind == FigureKind::Plot
                && frames
                    .iter()
                    .any(|frame| !frame.kind.supports_ordinary_figure()))
            || !super::app_control::valid_tree(&frames)
            || !Self::validates_table_placements(&frames, &self.ui_tables)
            || !self.validates_grid_axes_scene(&frames, &self.ui_tables)
        {
            return Err("invalid or oversized app control frame list");
        }
        self.app_control_frames = frames;
        Ok(())
    }

    /// Delete tables owned by containers absent from a prepared successor.
    pub fn prune_ui_table_grid_children(&mut self, frames: &[super::app_control::AppControlFrame]) {
        self.ui_tables.retain(|table| {
            table.grid_placement().is_none_or(|placement| {
                frames
                    .iter()
                    .any(|frame| frame.slot == placement.parent_slot)
            })
        });
    }

    /// A Figure's ordinary clear retains tables only through protected
    /// containers. Direct tables are Figure children and clear separately.
    pub fn remove_direct_ui_tables(&mut self) {
        self.ui_tables
            .retain(|table| table.grid_placement().is_some());
    }

    /// Drop ordering preferences for children that left this exact
    /// container. This runs on a proposed scene, before a slot can be reused.
    pub fn reconcile_app_grid_order(&self, frames: &mut [super::app_control::AppControlFrame]) {
        let mut parents = [None; super::app_control::MAX_APP_CONTROLS_PER_FIGURE];
        for frame in frames.iter() {
            if let Some(parent) = parents.get_mut(frame.slot as usize) {
                *parent = frame.parent_slot;
            }
        }
        for frame in frames {
            let parent = Some(frame.slot);
            frame.grid_child_order.retain(|key| match *key {
                runmat_value::GraphicsGridChild::AppControl(slot) => {
                    parents.get(slot as usize).copied().flatten() == parent
                }
                runmat_value::GraphicsGridChild::UiTable(id) => {
                    self.ui_tables.iter().any(|table| {
                        table.id() == id
                            && table
                                .grid_placement()
                                .is_some_and(|placement| Some(placement.parent_slot) == parent)
                    })
                }
                runmat_value::GraphicsGridChild::UiAxes(index) => self
                    .axes_app_grid_placement(index)
                    .is_some_and(|placement| Some(placement.parent_slot) == parent),
            });
        }
    }

    pub(crate) fn validates_app_grid_order(&self) -> bool {
        self.app_control_frames.iter().all(|frame| {
            super::app_control::grid_children_in_paint_order(
                &self.app_control_frames,
                &self.ui_tables,
                self.app_grid_axes(),
                frame.slot,
            )
            .starts_with(&frame.grid_child_order)
        })
    }

    fn ensure_axes_metadata_capacity(&mut self, min_len: usize) {
        while self.axes_metadata.len() < min_len.max(1) {
            self.axes_metadata.push(self.inherited_axes_metadata());
        }
        self.axes_grid_cells.resize(self.axes_metadata.len(), None);
    }

    fn sync_legacy_fields_from_active_axes(&mut self) {
        self.ensure_axes_metadata_capacity(self.active_axes_index + 1);
        if let Some(meta) = self.axes_metadata.get(self.active_axes_index).cloned() {
            self.title = meta.title;
            self.x_label = meta.x_label;
            self.y_label = meta.y_label;
            self.z_label = meta.z_label;
            self.x_limits = meta.x_limits;
            self.y_limits = meta.y_limits;
            self.z_limits = meta.z_limits;
            self.x_log = meta.x_log;
            self.y_log = meta.y_log;
            self.grid_enabled = meta.grid_enabled;
            self.box_enabled = meta.box_enabled;
            self.axis_equal = meta.axis_equal;
            self.legend_enabled = meta.legend_enabled;
            self.colorbar_enabled = meta.colorbar_enabled;
            self.colormap = meta.colormap.clone();
            self.color_limits = meta.color_limits;
        }
    }

    pub fn set_active_axes_index(&mut self, axes_index: usize) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        self.active_axes_index = axes_index;
        self.sync_legacy_fields_from_active_axes();
        self.dirty = true;
    }

    pub fn ensure_axes(&mut self, axes_index: usize) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.retired = false;
            meta.axes_kind = AxesKind::Cartesian;
            meta.overlay_parent = None;
        }
        self.dirty = true;
    }

    /// The slot used by the next app axes added to this scene.
    pub fn next_ui_axes_slot(&self) -> usize {
        self.axes_metadata
            .iter()
            .position(|metadata| metadata.retired)
            .unwrap_or(self.axes_metadata.len())
    }

    pub fn axes_app_grid_placement(
        &self,
        index: usize,
    ) -> Option<super::app_grid::AppGridPlacement> {
        self.axes_metadata(index)?.app_grid_placement
    }

    pub fn app_grid_axes(
        &self,
    ) -> impl Iterator<Item = (usize, super::app_grid::AppGridPlacement)> + Clone + '_ {
        self.axes_metadata
            .iter()
            .enumerate()
            .filter_map(|(index, meta)| {
                (!meta.retired)
                    .then_some(meta.app_grid_placement)
                    .flatten()
                    .map(|placement| (index, placement))
            })
    }

    pub(crate) fn validates_app_grid_axes(&self) -> bool {
        self.validates_grid_axes_scene(&self.app_control_frames, &self.ui_tables)
    }

    /// Validate exact placement and the bounded child set. Paint order,
    /// clipping, and backgrounds belong to the existing overlay compositor.
    fn validates_grid_axes_scene(
        &self,
        frames: &[super::app_control::AppControlFrame],
        tables: &[UiTablePresentation],
    ) -> bool {
        use super::app_control::MAX_APP_GRID_CHILDREN;
        if !self
            .axes_metadata
            .iter()
            .any(|axis| axis.app_grid_placement.is_some())
        {
            return true;
        }
        if self.kind != FigureKind::Ui
            || self.geometry_source.is_some()
            || self.axes_metadata.len() > MAX_APP_GRID_CHILDREN
            || self
                .axes_metadata
                .iter()
                .any(|axis| !axis.retired && axis.app_grid_placement.is_none())
        {
            return false;
        }
        self.axes_metadata.iter().all(|meta| {
            let Some(placement) = meta.app_grid_placement else {
                return true;
            };
            if meta.retired
                || meta.presentation != AxesPresentation::Ui
                || meta.overlay_parent.is_some()
                || !frames.iter().any(|frame| {
                    frame.slot == placement.parent_slot
                        && frame
                            .grid
                            .as_ref()
                            .is_some_and(|grid| grid.contains(placement.cell))
                })
            {
                return false;
            }
            let controls = frames
                .iter()
                .filter(|frame| frame.parent_slot == Some(placement.parent_slot))
                .count();
            let tables = tables
                .iter()
                .filter_map(UiTablePresentation::grid_placement)
                .filter(|child| child.parent_slot == placement.parent_slot)
                .count();
            let axes = self
                .app_grid_axes()
                .filter(|(_, child)| child.parent_slot == placement.parent_slot)
                .count();
            controls + tables + axes <= MAX_APP_GRID_CHILDREN
        })
    }

    pub fn place_ui_axes_in_app_grid(
        &mut self,
        index: usize,
        placement: super::app_grid::AppGridPlacement,
    ) -> Result<(), &'static str> {
        if self.kind != FigureKind::Ui || self.geometry_source.is_some() {
            return Err("app grid axes require a UI Figure");
        }
        if !self.app_control_frames.iter().any(|frame| {
            frame.slot == placement.parent_slot
                && frame
                    .grid
                    .as_ref()
                    .is_some_and(|grid| grid.contains(placement.cell))
        }) {
            return Err("UIAxes placement has no live grid covering its cell");
        }
        let meta = self
            .axes_metadata
            .get_mut(index)
            .filter(|meta| {
                !meta.retired
                    && meta.presentation == AxesPresentation::Ui
                    && meta.overlay_parent.is_none()
            })
            .ok_or("app grid placement requires a live standalone UIAxes")?;
        let before = meta.app_grid_placement.replace(placement);
        if !self.validates_app_grid_axes() {
            self.axes_metadata[index].app_grid_placement = before;
            return Err("selected grid axes require an admitted live cell and bounded scene");
        }
        self.dirty = true;
        Ok(())
    }

    /// Add an app axes to this figure without replacing a live axes.
    pub fn add_ui_axes(&mut self) -> usize {
        let index = self.next_ui_axes_slot();
        self.ensure_axes_metadata_capacity(index + 1);
        let mut metadata = self.inherited_axes_metadata();
        metadata.presentation = AxesPresentation::Ui;
        metadata.next_plot = Some(AxesNextPlot::ReplaceChildren);
        metadata.position = UI_AXES_DEFAULT_POSITION;
        metadata.position_explicit = true;
        metadata.units = "pixels".into();
        self.axes_metadata[index] = metadata;
        self.axes_grid_cells[index] = None;
        self.dirty = true;
        index
    }

    pub fn axes_metadata(&self, axes_index: usize) -> Option<&AxesMetadata> {
        self.axes_metadata
            .get(axes_index)
            .filter(|metadata| !metadata.retired)
    }

    pub fn set_axes_next_plot(&mut self, index: usize, next_plot: Option<AxesNextPlot>) {
        if let Some(meta) = self
            .axes_metadata
            .get_mut(index)
            .filter(|meta| !meta.retired)
        {
            meta.next_plot = next_plot;
        }
    }

    /// Record whether the runtime takes primary presses on this Axes.
    /// Returns whether the value changed.
    pub fn set_axes_takes_presses(&mut self, index: usize, takes_presses: bool) -> bool {
        match self
            .axes_metadata
            .get_mut(index)
            .filter(|meta| !meta.retired && meta.takes_presses != takes_presses)
        {
            Some(meta) => {
                meta.takes_presses = takes_presses;
                self.dirty = true;
                true
            }
            None => false,
        }
    }

    pub fn axes_is_live(&self, axes_index: usize) -> bool {
        self.axes_metadata(axes_index).is_some()
    }

    /// Whether a host paints the single-axes plot area (and, on the native
    /// window, the plot toolbar). An app Figure paints it only for a live
    /// axes. An ordinary Figure that holds only app controls shows no axes
    /// until a plot or an axes setting creates them, as a MATLAB Figure has
    /// no axes child until something is plotted.
    pub fn draws_default_plot_area(&self) -> bool {
        if self.kind == FigureKind::Ui {
            return (0..self.axes_count().max(1)).any(|index| self.axes_is_live(index));
        }
        if self.app_control_frames.is_empty() && self.ui_tables.is_empty() {
            return true;
        }
        !self.plots.is_empty()
            || self.axes_count() > 1
            || self.axes_metadata(0).is_some_and(|axes| {
                axes.title.is_some()
                    || axes.subtitle.is_some()
                    || axes.x_label.is_some()
                    || axes.y_label.is_some()
                    || axes.z_label.is_some()
                    || axes.x_limits.is_some()
                    || axes.y_limits.is_some()
                    || axes.z_limits.is_some()
                    || !axes.world_text_annotations.is_empty()
            })
    }

    /// Retire a layout slot without rebasing surviving axes. The registry
    /// transaction must retire its child and axes receivers before reuse.
    pub fn retire_axes(&mut self, axes_index: usize) {
        if !self.axes_is_live(axes_index) {
            return;
        }
        if let Some(placement) = self.axes_app_grid_placement(axes_index) {
            if let Some(parent) = self
                .app_control_frames
                .iter_mut()
                .find(|frame| frame.slot == placement.parent_slot)
            {
                parent
                    .grid_child_order
                    .retain(|child| *child != runmat_value::GraphicsGridChild::UiAxes(axes_index));
            }
        }
        self.clear_axes(axes_index);
        let mut metadata = self.inherited_axes_metadata();
        metadata.retired = true;
        self.axes_metadata[axes_index] = metadata;
        self.axes_grid_cells[axes_index] = None;
        if self.active_axes_index == axes_index {
            self.active_axes_index = self
                .axes_metadata
                .iter()
                .position(|axes| !axes.retired)
                .unwrap_or(0);
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    /// A 2D axes' automatic limits from its data extent, by its limit method, as MATLAB's
    /// `XLimitMethod`/`YLimitMethod` set them (`tickaligned` by default): an axes that holds only
    /// line-family series (lines, markers, stairs, stems, error bars) widens each linear axis out
    /// to its enclosing ticks, so a trace that runs flat at the top of the data sits under a
    /// labelled tick, clear of the border. Explicit limits, log axes, a fixed aspect and
    /// axes holding images, bars, areas, patches or fields keep the data extent.
    pub fn auto_axes_bounds_2d(
        &self,
        axes_index: usize,
        x: (f64, f64),
        y: (f64, f64),
    ) -> ((f64, f64), (f64, f64)) {
        let Some(meta) = self.axes_metadata(axes_index) else {
            return (x, y);
        };
        if meta.axis_equal || meta.data_aspect_ratio_mode == "manual" {
            return (x, y);
        }
        let mut lines_only = false;
        // Bar charts round only their value axis to ticks; the category
        // axis keeps its half-bar padding.
        let mut vertical_bars = false;
        let mut horizontal_bars = false;
        for (plot, idx) in self.plots().zip(self.plot_axes_indices().iter().copied()) {
            if idx != axes_index {
                continue;
            }
            match plot {
                PlotElement::Stem(stem) if stem.heights().is_some() => return (x, y),
                PlotElement::Line(_)
                | PlotElement::Scatter(_)
                | PlotElement::Stairs(_)
                | PlotElement::Stem(_)
                | PlotElement::ErrorBar(_) => lines_only = true,
                PlotElement::Bar(bar) => match bar.orientation {
                    crate::plots::bar::Orientation::Horizontal => horizontal_bars = true,
                    _ => vertical_bars = true,
                },
                PlotElement::ReferenceLine(_) => {}
                _ => return (x, y),
            }
        }
        if !lines_only && !vertical_bars && !horizontal_bars {
            return (x, y);
        }
        let axis = |(lo, hi): (f64, f64), explicit: Option<(f64, f64)>, log: bool, method| {
            // A flat series (lo == hi) still autoscales: resolve_axis_bounds pads it around its
            // value, so a constant trace draws mid-axes instead of on a zero-height range.
            if explicit.is_some() || log || !(lo.is_finite() && hi.is_finite() && lo <= hi) {
                (lo, hi)
            } else {
                resolve_axis_bounds(lo, hi, None, method)
            }
        };
        let round_x = !vertical_bars || horizontal_bars;
        let round_y = !horizontal_bars || vertical_bars;
        (
            if round_x {
                axis(x, meta.x_limits, meta.x_log, meta.x_limit_method)
            } else {
                x
            },
            if round_y {
                axis(y, meta.y_limits, meta.y_log, meta.y_limit_method)
            } else {
                y
            },
        )
    }

    pub fn axes_grid_cell(&self, axes_index: usize) -> Option<AxesGridCell> {
        self.axes_grid_cells.get(axes_index).copied().flatten()
    }

    /// Axes with their own layout must be placed against the figure, rather
    /// than positioned a second time inside the current uniform-grid cell.
    pub fn axes_use_independent_layout(&self) -> bool {
        self.axes_grid_cells
            .iter()
            .enumerate()
            .any(|(index, cell)| self.axes_is_live(index) && cell.is_some())
            || self.axes_metadata.iter().any(|axes| {
                !axes.retired && (axes.position_explicit || axes.app_grid_placement.is_some())
            })
    }

    pub fn set_axes_grid_cell(
        &mut self,
        axes_index: usize,
        cell: AxesGridCell,
    ) -> Result<(), String> {
        let position = cell
            .normalized_position()
            .ok_or_else(|| "axes grid-cell metadata is invalid".to_string())?;
        self.ensure_axes_metadata_capacity(axes_index + 1);
        self.axes_grid_cells[axes_index] = Some(cell);
        let metadata = &mut self.axes_metadata[axes_index];
        metadata.position_explicit = false;
        metadata.position = position;
        metadata.units = "normalized".into();
        self.dirty = true;
        Ok(())
    }

    /// Find the live axes that owns this layout. An overlay inherits its
    /// parent's layout until it receives an explicit position or grid cell.
    pub fn axes_layout_owner(&self, axes_index: usize) -> Option<usize> {
        let mut index = axes_index;
        for _ in 0..self.axes_metadata.len() {
            let metadata = self.axes_metadata(index)?;
            if metadata.position_explicit || self.axes_grid_cell(index).is_some() {
                return Some(index);
            }
            if let Some(parent) = metadata.overlay_parent {
                index = parent;
            } else {
                return Some(index);
            }
        }
        None
    }

    /// An independent axes owns its viewport and is not part of an overlay
    /// pair. A separately positioned overlay still belongs to that pair.
    pub fn axes_has_independent_layout(&self, axes_index: usize) -> bool {
        self.axes_layout_owner(axes_index) == Some(axes_index)
            && self.axes_overlay_parent(axes_index).is_none()
    }

    /// Resolve a per-axes or legacy uniform-grid cell without changing its
    /// serialized identity. Overlay axes inherit their parent's grid region.
    pub fn resolved_axes_grid_cell(&self, axes_index: usize) -> Option<AxesGridCell> {
        let index = self.axes_layout_owner(axes_index)?;
        if self.axes_metadata(index)?.position_explicit {
            return None;
        }
        if let Some(cell) = self.axes_grid_cell(index) {
            return Some(cell);
        }
        let cell = AxesGridCell::single(
            self.axes_rows.try_into().ok()?,
            self.axes_cols.try_into().ok()?,
            index.try_into().ok()?,
        );
        cell.is_valid().then_some(cell)
    }

    pub(crate) fn restore_axes_grid_cells(
        &mut self,
        cells: Vec<Option<AxesGridCell>>,
    ) -> Result<(), String> {
        if cells.len() > self.axes_metadata.len() {
            return Err("axes grid-cell metadata exceeds the axes count".into());
        }
        for cell in cells.iter().flatten() {
            if !cell.is_valid() {
                return Err("axes grid-cell metadata is invalid".into());
            }
        }
        self.axes_grid_cells = cells;
        self.axes_grid_cells.resize(self.axes_metadata.len(), None);
        Ok(())
    }

    pub fn active_axes_metadata(&self) -> Option<&AxesMetadata> {
        self.axes_metadata(self.active_axes_index)
    }

    pub fn with_sg_title<S: Into<String>>(mut self, title: S) -> Self {
        self.set_sg_title(title);
        self
    }

    pub fn set_sg_title<S: Into<String>>(&mut self, title: S) {
        self.sg_title = Some(title.into());
        self.dirty = true;
    }

    pub fn clear_sg_title(&mut self) {
        self.sg_title = None;
        self.dirty = true;
    }

    pub fn set_sg_title_style(&mut self, style: TextStyle) {
        self.sg_title_style = style;
        self.dirty = true;
    }

    pub fn set_name<S: Into<String>>(&mut self, name: S) {
        self.name = Some(name.into());
        self.dirty = true;
    }

    pub fn set_number_title(&mut self, enabled: bool) {
        self.number_title = enabled;
        self.dirty = true;
    }

    pub fn set_visible(&mut self, visible: bool) {
        self.visible = visible;
        self.dirty = true;
    }

    pub fn set_position(&mut self, position: [f64; 4]) {
        self.position = position;
        self.position_explicit = true;
        self.dirty = true;
    }

    pub fn window_title(&self, handle: Option<u32>) -> String {
        let name = self.name.as_deref().map(str::trim).unwrap_or_default();
        let numbered = if self.number_title {
            handle.filter(|h| *h > 0).map(|h| format!("Figure {h}"))
        } else {
            None
        };
        match (numbered, name.is_empty()) {
            (Some(numbered), false) => format!("{numbered}: {name}"),
            (Some(numbered), true) => numbered,
            (None, false) => name.to_string(),
            (None, true) => "RunMat Plot".to_string(),
        }
    }

    pub fn has_any_titles(&self) -> bool {
        let non_empty = |s: Option<&str>| s.map(str::trim).is_some_and(|t| !t.is_empty());
        self.annotations.iter().any(|a| a.visible)
            || non_empty(self.sg_title.as_deref())
            || non_empty(self.title.as_deref())
            || self
                .axes_metadata
                .iter()
                .any(|meta| non_empty(meta.title.as_deref()) || non_empty(meta.subtitle.as_deref()))
    }

    /// Set the figure title
    pub fn with_title<S: Into<String>>(mut self, title: S) -> Self {
        self.set_title(title);
        self
    }

    /// Set the figure title in-place
    pub fn set_title<S: Into<String>>(&mut self, title: S) {
        self.set_axes_title(self.active_axes_index, title);
    }

    /// Set axis labels
    pub fn with_labels<S: Into<String>>(mut self, x_label: S, y_label: S) -> Self {
        self.set_axis_labels(x_label, y_label);
        self
    }

    /// Set axis labels in-place
    pub fn set_axis_labels<S: Into<String>>(&mut self, x_label: S, y_label: S) {
        self.set_axes_labels(self.active_axes_index, x_label, y_label);
        self.dirty = true;
    }

    /// Clear axes annotations when a plot replaces the axes' previous contents.
    /// Figure/window names and the figure-wide title are unaffected.
    pub fn reset_axes_text(&mut self, axes_index: usize) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.title = None;
            meta.subtitle = None;
            meta.x_label = None;
            meta.y_label = None;
            meta.z_label = None;
            meta.title_style = TextStyle::default();
            meta.subtitle_style = TextStyle::default();
            meta.x_label_style = TextStyle::default();
            meta.y_label_style = TextStyle::default();
            meta.z_label_style = TextStyle::default();
        }
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    pub fn set_axes_title<S: Into<String>>(&mut self, axes_index: usize, title: S) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.title = Some(title.into());
        }
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    pub fn set_axes_subtitle<S: Into<String>>(&mut self, axes_index: usize, subtitle: S) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.subtitle = Some(subtitle.into());
        }
        self.dirty = true;
    }

    pub fn set_axes_xlabel<S: Into<String>>(&mut self, axes_index: usize, label: S) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.x_label = Some(label.into());
        }
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    pub fn set_axes_ylabel<S: Into<String>>(&mut self, axes_index: usize, label: S) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.y_label = Some(label.into());
        }
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    pub fn set_axes_zlabel<S: Into<String>>(&mut self, axes_index: usize, label: S) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.z_label = Some(label.into());
        }
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    pub fn add_axes_text_annotation<S: Into<String>>(
        &mut self,
        axes_index: usize,
        position: glam::Vec3,
        text: S,
        style: TextStyle,
    ) -> usize {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        let Some(meta) = self.axes_metadata.get_mut(axes_index) else {
            return 0;
        };
        meta.world_text_annotations.push(TextAnnotation {
            position,
            text: text.into(),
            style,
        });
        self.dirty = true;
        meta.world_text_annotations.len() - 1
    }

    pub fn axes_text_annotation(
        &self,
        axes_index: usize,
        annotation_index: usize,
    ) -> Option<&TextAnnotation> {
        self.axes_metadata
            .get(axes_index)
            .and_then(|meta| meta.world_text_annotations.get(annotation_index))
    }

    pub fn set_axes_text_annotation_text<S: Into<String>>(
        &mut self,
        axes_index: usize,
        annotation_index: usize,
        text: S,
    ) {
        if let Some(annotation) = self
            .axes_metadata
            .get_mut(axes_index)
            .and_then(|meta| meta.world_text_annotations.get_mut(annotation_index))
        {
            annotation.text = text.into();
            self.dirty = true;
        }
    }

    pub fn set_axes_text_annotation_position(
        &mut self,
        axes_index: usize,
        annotation_index: usize,
        position: glam::Vec3,
    ) {
        if let Some(annotation) = self
            .axes_metadata
            .get_mut(axes_index)
            .and_then(|meta| meta.world_text_annotations.get_mut(annotation_index))
        {
            annotation.position = position;
            self.dirty = true;
        }
    }

    pub fn set_axes_text_annotation_style(
        &mut self,
        axes_index: usize,
        annotation_index: usize,
        style: TextStyle,
    ) {
        if let Some(annotation) = self
            .axes_metadata
            .get_mut(axes_index)
            .and_then(|meta| meta.world_text_annotations.get_mut(annotation_index))
        {
            annotation.style = style;
            self.dirty = true;
        }
    }

    /// Remove world text annotations from one axes. Later annotations on
    /// that axes move down by the number removed before them.
    pub fn remove_axes_text_annotations(&mut self, axes_index: usize, indices: &[usize]) {
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            let mut position = 0;
            meta.world_text_annotations.retain(|_| {
                let keep = !indices.contains(&position);
                position += 1;
                keep
            });
            self.dirty = true;
        }
    }

    /// Remove an axes title, subtitle or label together with its style.
    pub fn clear_axes_text(&mut self, axes_index: usize, text: AxesText) {
        let Some(meta) = self.axes_metadata.get_mut(axes_index) else {
            return;
        };
        let (slot, style) = match text {
            AxesText::Title => (&mut meta.title, &mut meta.title_style),
            AxesText::Subtitle => (&mut meta.subtitle, &mut meta.subtitle_style),
            AxesText::XLabel => (&mut meta.x_label, &mut meta.x_label_style),
            AxesText::YLabel => (&mut meta.y_label, &mut meta.y_label_style),
            AxesText::ZLabel => (&mut meta.z_label, &mut meta.z_label_style),
        };
        *slot = None;
        *style = TextStyle::default();
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    pub fn axes_text_annotations(&self, axes_index: usize) -> &[TextAnnotation] {
        self.axes_metadata
            .get(axes_index)
            .map(|meta| meta.world_text_annotations.as_slice())
            .unwrap_or(&[])
    }

    pub fn set_axes_labels<S: Into<String>>(&mut self, axes_index: usize, x_label: S, y_label: S) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.x_label = Some(x_label.into());
            meta.y_label = Some(y_label.into());
        }
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    pub fn set_axes_tick_labels(
        &mut self,
        axes_index: usize,
        x_labels: Option<Vec<String>>,
        y_labels: Option<Vec<String>>,
    ) {
        self.set_axes_tick_label_values(
            axes_index,
            x_labels.map(Into::into),
            y_labels.map(Into::into),
        );
    }

    pub fn set_axes_tick_label_values(
        &mut self,
        axes_index: usize,
        x_labels: Option<AxisTickLabels>,
        y_labels: Option<AxisTickLabels>,
    ) -> [Option<AxisTickLabels>; 2] {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        let retired = self
            .axes_metadata
            .get_mut(axes_index)
            .map_or([None, None], |meta| {
                [
                    std::mem::replace(&mut meta.x_tick_labels, x_labels),
                    std::mem::replace(&mut meta.y_tick_labels, y_labels),
                ]
            });
        self.dirty = true;
        retired
    }

    /// Replace only the selected live axis' label backing. The caller
    /// supplies a prepared value and retires the displaced owner after
    /// leaving its scene transaction. An invalid Axes returns the input.
    pub fn replace_live_axis_tick_labels(
        &mut self,
        axes_index: usize,
        axis: AxisTickDimension,
        labels: AxisTickLabels,
    ) -> Result<Option<AxisTickLabels>, AxisTickLabels> {
        let Some(meta) = self
            .axes_metadata
            .get_mut(axes_index)
            .filter(|meta| !meta.retired)
        else {
            return Err(labels);
        };
        let slot = match axis {
            AxisTickDimension::X => &mut meta.x_tick_labels,
            AxisTickDimension::Y => &mut meta.y_tick_labels,
        };
        self.dirty = true;
        Ok(slot.replace(labels))
    }

    pub fn set_axes_tick_formats(
        &mut self,
        axes_index: usize,
        x_format: Option<String>,
        y_format: Option<String>,
    ) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.x_tick_format = x_format;
            meta.y_tick_format = y_format;
        }
        self.dirty = true;
    }

    pub fn set_axes_tick_label_rotations(
        &mut self,
        axes_index: usize,
        x_angle: Option<f64>,
        y_angle: Option<f64>,
    ) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.x_tick_label_rotation = x_angle;
            meta.y_tick_label_rotation = y_angle;
        }
        self.dirty = true;
    }

    /// Set the axes `TickLabelInterpreter` (`None` restores the 'tex' default).
    pub fn set_axes_tick_label_interpreter(
        &mut self,
        axes_index: usize,
        interpreter: Option<String>,
    ) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.tick_label_interpreter = interpreter;
        }
        self.dirty = true;
    }

    /// The interpreter for an axes' tick labels (TickLabelInterpreter, 'tex'
    /// by default).
    pub fn tick_label_interpreter_for_axes(
        &self,
        axes_index: usize,
    ) -> crate::plots::text_markup::TextInterpreter {
        crate::plots::text_markup::TextInterpreter::for_plot_text(
            self.axes_metadata
                .get(axes_index)
                .and_then(|meta| meta.tick_label_interpreter.as_deref()),
        )
    }

    pub fn set_axes_ticks(
        &mut self,
        axes_index: usize,
        x_ticks: Option<Vec<f64>>,
        y_ticks: Option<Vec<f64>>,
    ) {
        self.set_axes_tick_values(axes_index, x_ticks.map(Into::into), y_ticks.map(Into::into));
    }

    /// Set one axis's tick values (X when `x_axis`, else Y), leaving the other axis as is.
    pub fn set_axes_single_axis_ticks(&mut self, axes_index: usize, x_axis: bool, ticks: Vec<f64>) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            let slot = if x_axis {
                &mut meta.x_ticks
            } else {
                &mut meta.y_ticks
            };
            *slot = Some(ticks.into());
        }
        self.dirty = true;
    }

    pub fn set_axes_tick_values(
        &mut self,
        axes_index: usize,
        x_ticks: Option<AxisTickValues>,
        y_ticks: Option<AxisTickValues>,
    ) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.x_ticks = x_ticks;
            meta.y_ticks = y_ticks;
        }
        self.dirty = true;
    }

    pub fn set_axes_style(&mut self, axes_index: usize, style: TextStyle) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.axes_style = style;
        }
        self.dirty = true;
    }

    pub fn set_axes_title_style(&mut self, axes_index: usize, style: TextStyle) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.title_style = style;
        }
        self.dirty = true;
    }

    pub fn set_axes_subtitle_style(&mut self, axes_index: usize, style: TextStyle) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.subtitle_style = style;
        }
        self.dirty = true;
    }

    pub fn set_axes_xlabel_style(&mut self, axes_index: usize, style: TextStyle) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.x_label_style = style;
        }
        self.dirty = true;
    }

    pub fn set_axes_ylabel_style(&mut self, axes_index: usize, style: TextStyle) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.y_label_style = style;
        }
        self.dirty = true;
    }

    pub fn set_axes_zlabel_style(&mut self, axes_index: usize, style: TextStyle) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.z_label_style = style;
        }
        self.dirty = true;
    }

    /// Set axis limits manually
    pub fn with_limits(mut self, x_limits: (f64, f64), y_limits: (f64, f64)) -> Self {
        self.x_limits = Some(x_limits);
        self.y_limits = Some(y_limits);
        self.dirty = true;
        self
    }

    /// Enable or disable the legend
    pub fn with_legend(mut self, enabled: bool) -> Self {
        self.set_legend(enabled);
        self
    }

    pub fn set_legend(&mut self, enabled: bool) {
        self.set_axes_legend_enabled(self.active_axes_index, enabled);
    }

    pub fn set_axes_legend_enabled(&mut self, axes_index: usize, enabled: bool) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.legend_enabled = enabled;
        }
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    pub fn legend_is_visible(&self) -> bool {
        self.legend_enabled
            && self
                .axes_metadata(self.active_axes_index)
                .is_none_or(|meta| meta.legend_style.visible)
    }

    pub fn set_axes_legend_visible(&mut self, axes_index: usize, visible: bool) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.legend_style.visible = visible;
        }
        self.dirty = true;
    }

    pub fn set_axes_legend_style(&mut self, axes_index: usize, style: LegendStyle) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.legend_style = style;
        }
        self.dirty = true;
    }

    pub fn set_axes_log_modes(&mut self, axes_index: usize, x_log: bool, y_log: bool) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.x_log = x_log;
            meta.y_log = y_log;
        }
        self.refresh_prepared_tick_readback(axes_index);
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    pub fn set_axes_view(&mut self, axes_index: usize, azimuth_deg: f32, elevation_deg: f32) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.view_azimuth_deg = Some(azimuth_deg);
            meta.view_elevation_deg = Some(elevation_deg);
            meta.view_revision = meta.view_revision.wrapping_add(1);
        }
        self.dirty = true;
    }

    /// Enable or disable the grid
    pub fn with_grid(mut self, enabled: bool) -> Self {
        self.set_grid(enabled);
        self
    }

    pub fn set_grid(&mut self, enabled: bool) {
        self.set_axes_grid_enabled(self.active_axes_index, enabled);
        self.dirty = true;
    }

    pub fn set_axes_grid_enabled(&mut self, axes_index: usize, enabled: bool) {
        self.set_axes_grid_directions(axes_index, [enabled; 3]);
    }

    pub fn set_axes_grid_directions(&mut self, axes_index: usize, directions: [bool; 3]) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.grid_enabled = directions.iter().any(|&v| v);
            meta.grid_directions = (directions != [meta.grid_enabled; 3]).then_some(directions);
        }
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    pub fn set_axes_kind(&mut self, axes_index: usize, axes_kind: AxesKind) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.axes_kind = axes_kind;
        }
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    pub fn axes_kind(&self, axes_index: usize) -> AxesKind {
        self.axes_metadata(axes_index)
            .map(|meta| meta.axes_kind)
            .unwrap_or(AxesKind::Cartesian)
    }

    pub fn with_minor_grid(mut self, enabled: bool) -> Self {
        self.set_minor_grid(enabled);
        self
    }

    pub fn set_minor_grid(&mut self, enabled: bool) {
        self.set_axes_minor_grid_enabled(self.active_axes_index, enabled);
        self.dirty = true;
    }

    pub fn set_axes_minor_grid_enabled(&mut self, axes_index: usize, enabled: bool) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.minor_grid_enabled = enabled;
            meta.minor_grid_explicit = true;
        }
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    pub fn minor_grid_enabled_for_axes(&self, axes_index: usize) -> bool {
        self.axes_metadata(axes_index)
            .map(|meta| {
                if meta.minor_grid_explicit {
                    meta.minor_grid_enabled
                } else {
                    self.minor_grid_enabled
                }
            })
            .unwrap_or(self.minor_grid_enabled)
    }

    /// Set background color
    pub fn with_background_color(mut self, color: Vec4) -> Self {
        self.set_background_color(color);
        self
    }

    /// The Figure `Color` when it differs from the default white, which
    /// the selected theme paints instead (the renderers' background policy).
    pub fn authored_color(&self) -> Option<[f64; 3]> {
        const EPS: f32 = 1e-3;
        let color = self.background_color;
        let default = [color.x, color.y, color.z, color.w]
            .iter()
            .all(|channel| (channel - 1.0).abs() <= EPS);
        (!default).then(|| [color.x, color.y, color.z].map(f64::from))
    }

    pub fn set_background_color(&mut self, color: Vec4) {
        self.background_color = color;
        self.dirty = true;
    }

    /// Set log scale flags
    pub fn with_xlog(mut self, enabled: bool) -> Self {
        self.set_axes_log_modes(self.active_axes_index, enabled, self.y_log);
        self
    }
    pub fn with_ylog(mut self, enabled: bool) -> Self {
        self.set_axes_log_modes(self.active_axes_index, self.x_log, enabled);
        self
    }
    pub fn with_axis_equal(mut self, enabled: bool) -> Self {
        self.set_axis_equal(enabled);
        self
    }

    pub fn set_axis_equal(&mut self, enabled: bool) {
        self.set_axes_axis_equal(self.active_axes_index, enabled);
        self.dirty = true;
    }
    /// Preserve the renderer's current per-axis scale through view changes.
    pub fn freeze_axes_aspect(&mut self, axes_index: usize) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        let bounds = self.data_bounds_for_axes(axes_index);
        let meta = &mut self.axes_metadata[axes_index];
        if meta.frozen_plot_box.is_some() {
            return;
        }
        let display = display_bounds_3d(bounds, Some(meta));
        let spans: [f64; 3] = std::array::from_fn(|i| {
            let span = f64::from(display.max[i]) - f64::from(display.min[i]);
            if span.is_finite() && span > 0.0 {
                span
            } else {
                1.0
            }
        });
        // Automatic 3-D scaling maps each full data range to one box edge.
        // A manually chosen data ratio determines the relative edge lengths.
        let ratio = if meta.data_aspect_ratio_mode == "manual" || meta.axis_equal {
            meta.data_aspect_ratio
        } else {
            let shortest = spans.into_iter().fold(f64::INFINITY, f64::min);
            spans.map(|span| span / shortest)
        };
        let edges: [f64; 3] = std::array::from_fn(|i| spans[i] / ratio[i]);
        let shortest = edges.into_iter().fold(f64::INFINITY, f64::min);
        let box_ratio = edges.map(|edge| edge / shortest);
        meta.frozen_plot_box = Some(box_ratio);
        meta.camera_view_angle_manual = true;
        meta.data_aspect_ratio = ratio;
        meta.data_aspect_ratio_mode = "manual".into();
        self.refresh_prepared_tick_readback(axes_index);
        self.dirty = true;
    }

    pub fn set_square_plot_box(&mut self, axes_index: usize) {
        self.set_axes_axis_equal(axes_index, false);
        self.axes_metadata[axes_index].square_plot_box = true;
    }

    pub fn set_axes_axis_equal(&mut self, axes_index: usize, enabled: bool) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.square_plot_box = false;
            meta.frozen_plot_box = None;
            meta.axis_equal = enabled;
            meta.data_aspect_ratio_mode = if enabled { "manual" } else { "auto" }.into();
            if enabled {
                meta.data_aspect_ratio = [1.0, 1.0, 1.0];
            }
        }
        self.refresh_prepared_tick_readback(axes_index);
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    pub fn set_axes_data_aspect_ratio(
        &mut self,
        axes_index: usize,
        ratio: [f64; 3],
        mode: impl Into<String>,
    ) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.square_plot_box = false;
            meta.frozen_plot_box = None;
            meta.data_aspect_ratio = ratio;
            meta.data_aspect_ratio_mode = mode.into();
            meta.axis_equal = meta.data_aspect_ratio_mode == "manual" && ratio == [1.0, 1.0, 1.0];
        }
        self.refresh_prepared_tick_readback(axes_index);
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }
    pub fn with_colormap(mut self, cmap: ColorMap) -> Self {
        self.set_axes_colormap(self.active_axes_index, cmap);
        self
    }
    pub fn with_colorbar(mut self, enabled: bool) -> Self {
        self.set_axes_colorbar_enabled(self.active_axes_index, enabled);
        self
    }
    pub fn with_color_limits(mut self, limits: Option<(f64, f64)>) -> Self {
        self.set_axes_color_limits(self.active_axes_index, limits);
        self
    }

    /// Configure subplot grid (rows x cols). Axes are indexed row-major starting at 0.
    pub fn with_subplot_grid(mut self, rows: usize, cols: usize) -> Self {
        self.set_subplot_grid(rows, cols);
        self
    }

    /// Return subplot grid (rows, cols)
    pub fn axes_grid(&self) -> (usize, usize) {
        (self.axes_rows, self.axes_cols)
    }

    pub fn axes_count(&self) -> usize {
        let plotted_axes = self
            .plot_axes_indices
            .iter()
            .copied()
            .max()
            .map(|index| index + 1)
            .unwrap_or(0);
        let overlay_axes = self
            .axes_metadata
            .iter()
            .enumerate()
            .filter(|(_, meta)| meta.overlay_parent.is_some())
            .map(|(index, _)| index + 1)
            .max()
            .unwrap_or(0);
        self.total_axes()
            .max(plotted_axes)
            .max(overlay_axes)
            .max(self.axes_metadata.len())
            .max(1)
    }

    pub fn ensure_overlay_axes(&mut self, parent_axes_index: usize) -> usize {
        let parent = parent_axes_index.min(self.axes_count().saturating_sub(1));
        if let Some((index, _)) = self
            .axes_metadata
            .iter()
            .enumerate()
            .find(|(_, meta)| meta.overlay_parent == Some(parent))
        {
            return index;
        }

        let index = self.axes_metadata.len().max(self.total_axes());
        self.ensure_axes_metadata_capacity(index + 1);
        if let Some(parent_meta) = self.axes_metadata.get(parent).cloned() {
            if let Some(meta) = self.axes_metadata.get_mut(index) {
                *meta = parent_meta;
                meta.overlay_parent = Some(parent);
                meta.alternate_y = None;
                meta.position_explicit = false;
                meta.y_axis_location = "right".into();
                meta.y_limits = None;
                meta.y_ticks = None;
                meta.y_tick_labels = None;
                meta.y_tick_format = None;
                meta.y_label = None;
                meta.legend_enabled = false;
                meta.grid_directions = None;
                meta.grid_enabled = false;
                meta.minor_grid_enabled = false;
            }
        }
        self.axes_grid_cells[index] = None;
        self.dirty = true;
        index
    }

    pub fn axes_overlay_parent(&self, axes_index: usize) -> Option<usize> {
        self.axes_metadata
            .get(axes_index)
            .and_then(|meta| meta.overlay_parent)
    }

    pub fn set_axes_y_axis_location(&mut self, axes_index: usize, location: impl Into<String>) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.y_axis_location = location.into();
        }
        self.dirty = true;
    }

    pub fn set_axes_position(&mut self, axes_index: usize, position: [f64; 4]) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.position = position;
            meta.position_explicit = true;
        }
        self.axes_grid_cells[axes_index] = None;
        self.dirty = true;
    }

    pub fn set_axes_units(&mut self, axes_index: usize, units: impl Into<String>) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.units = units.into();
        }
        self.dirty = true;
    }

    /// Axes index mapping for plots (length equals number of plots)
    pub fn plot_axes_indices(&self) -> &[usize] {
        &self.plot_axes_indices
    }

    /// Assign a specific plot (by index) to an axes index in the subplot grid
    pub fn assign_plot_to_axes(
        &mut self,
        plot_index: usize,
        axes_index: usize,
    ) -> Result<(), String> {
        if plot_index >= self.plot_axes_indices.len() {
            return Err(format!(
                "assign_plot_to_axes: index {plot_index} out of bounds"
            ));
        }
        let max_axes = self.axes_count();
        let ai = axes_index.min(max_axes.saturating_sub(1));
        let before = self.plot_axes_indices[plot_index];
        if before != ai {
            self.plot_axes_indices[plot_index] = ai;
            if let Some(other) = self
                .axes_metadata
                .get_mut(before)
                .and_then(|meta| meta.alternate_y.as_mut())
            {
                other.right_plots.retain(|&i| i != plot_index);
            }
            if let Some(meta) = self.axes_metadata.get_mut(ai) {
                meta.assign_side(plot_index);
            }
            self.refresh_prepared_axes_geometry(before);
            self.refresh_prepared_axes_geometry(ai);
        }
        self.dirty = true;
        Ok(())
    }
    /// Mutably set subplot grid (rows x cols)
    pub fn set_subplot_grid(&mut self, rows: usize, cols: usize) {
        self.axes_rows = rows.max(1);
        self.axes_cols = cols.max(1);
        let grid_axes = self.axes_rows * self.axes_cols;
        self.ensure_axes_metadata_capacity(grid_axes);
        self.axes_grid_cells.fill(None);
        for axes_index in 0..grid_axes {
            if self
                .axes_metadata
                .get(axes_index)
                .is_some_and(|meta| meta.retired || meta.overlay_parent.is_some())
            {
                self.clear_axes(axes_index);
                self.axes_metadata[axes_index] = self.inherited_axes_metadata();
            }
        }
        self.active_axes_index = self.active_axes_index.min(
            self.axes_rows
                .saturating_mul(self.axes_cols)
                .saturating_sub(1),
        );
        self.sync_legacy_fields_from_active_axes();
        self.dirty = true;
    }

    /// Set color limits and propagate to existing surface plots
    pub fn set_color_limits(&mut self, limits: Option<(f64, f64)>) {
        self.set_axes_color_limits(self.active_axes_index, limits);
        self.dirty = true;
    }

    pub fn set_z_limits(&mut self, limits: Option<(f64, f64)>) {
        self.set_axes_z_limits(self.active_axes_index, limits);
        self.dirty = true;
    }

    pub fn set_axes_limits(
        &mut self,
        axes_index: usize,
        x: Option<(f64, f64)>,
        y: Option<(f64, f64)>,
    ) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.x_limits = x;
            meta.y_limits = y;
        }
        self.refresh_prepared_tick_readback(axes_index);
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    pub fn set_axes_z_limits(&mut self, axes_index: usize, limits: Option<(f64, f64)>) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.z_limits = limits;
        }
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    pub fn set_axes_limit_method(
        &mut self,
        axes_index: usize,
        axis: AxisLimitAxis,
        method: AxisLimitMethod,
    ) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            match axis {
                AxisLimitAxis::X => meta.x_limit_method = method,
                AxisLimitAxis::Y => meta.y_limit_method = method,
                AxisLimitAxis::Z => meta.z_limit_method = method,
            }
        }
        self.refresh_prepared_tick_readback(axes_index);
        self.dirty = true;
    }

    pub fn set_axes_box_enabled(&mut self, axes_index: usize, enabled: bool) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.box_enabled = enabled;
        }
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    pub fn set_axes_hidden_line_removal(&mut self, axes_index: usize, enabled: bool) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.hidden_line_removal = enabled;
        }
        self.dirty = true;
    }

    pub fn set_axes_colorbar_enabled(&mut self, axes_index: usize, enabled: bool) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.colorbar_enabled = enabled;
        }
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    pub fn set_axes_colormap(&mut self, axes_index: usize, cmap: ColorMap) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            if let ColorMap::Listed(colors) = &cmap {
                meta.colormap_length = colors.len();
            }
            meta.colormap = cmap.clone();
        }
        for (idx, plot) in self.plots.iter_mut().enumerate() {
            if self.plot_axes_indices.get(idx).copied().unwrap_or(0) != axes_index {
                continue;
            }
            Self::apply_colormap_to_plot(plot, &cmap);
        }
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    /// Color a colormapped plot (surface, scalar-colored scatter, contour) through `cmap`.
    fn apply_colormap_to_plot(plot: &mut PlotElement, cmap: &ColorMap) {
        match plot {
            PlotElement::Surface(surface) => {
                *surface = surface.clone().with_colormap(cmap.clone());
            }
            PlotElement::Scatter(scatter) => scatter.recolor_with_colormap(cmap),
            PlotElement::Scatter3(scatter) => scatter.recolor_with_colormap(cmap),
            PlotElement::Contour(contour) => contour.recolor_with_colormap(cmap),
            PlotElement::ContourFill(fill) => fill.recolor_with_colormap(cmap),
            _ => {}
        }
    }

    /// Plots from `start` on take their axes' colormap, as MATLAB colors new graphics.
    pub fn apply_axes_colormaps_from(&mut self, start: usize) {
        for idx in start..self.plots.len() {
            let axes_index = self.plot_axes_indices.get(idx).copied().unwrap_or(0);
            let Some(cmap) = self
                .axes_metadata
                .get(axes_index)
                .map(|m| m.colormap.clone())
            else {
                continue;
            };
            Self::apply_colormap_to_plot(&mut self.plots[idx], &cmap);
        }
        self.dirty = true;
    }

    pub fn set_axes_color_limits(&mut self, axes_index: usize, limits: Option<(f64, f64)>) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.color_limits = limits;
        }
        for (idx, plot) in self.plots.iter_mut().enumerate() {
            if self.plot_axes_indices.get(idx).copied().unwrap_or(0) != axes_index {
                continue;
            }
            if let PlotElement::Surface(surface) = plot {
                if surface.color_mapping == crate::plots::surface::SurfaceColorMapping::Scaled {
                    surface.set_color_limits(limits);
                }
            }
        }
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }

    pub fn set_axes_color_order(&mut self, axes_index: usize, colors: Vec<Vec4>) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.color_order = Some(colors.clone());
        }
        self.recolor_axes_plots(axes_index, &colors);
        self.dirty = true;
    }

    pub fn set_all_axes_color_order(&mut self, colors: Vec<Vec4>) {
        let total_axes = self.axes_count();
        self.ensure_axes_metadata_capacity(total_axes);
        for axes_index in 0..total_axes {
            if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
                meta.color_order = Some(colors.clone());
            }
            self.recolor_axes_plots(axes_index, &colors);
        }
        self.dirty = true;
    }

    fn recolor_axes_plots(&mut self, axes_index: usize, colors: &[Vec4]) {
        if colors.is_empty() {
            return;
        }
        let mut series = 0usize;
        for (plot_index, plot) in self.plots.iter_mut().enumerate() {
            if self.plot_axes_indices.get(plot_index).copied().unwrap_or(0) != axes_index {
                continue;
            }
            let color = colors[series % colors.len()];
            match plot {
                PlotElement::Line(line) => {
                    line.set_color(color);
                    series += 1;
                }
                PlotElement::Scatter(scatter) => {
                    scatter.set_color(color);
                    scatter.set_edge_color(color);
                    series += 1;
                }
                PlotElement::Bar(bar) => {
                    bar.set_color(color);
                    series += 1;
                }
                PlotElement::Stairs(stairs) => {
                    stairs.color = color;
                    series += 1;
                }
                PlotElement::Stem(stem) => {
                    stem.color = color;
                    series += 1;
                }
                PlotElement::Area(area) => {
                    area.color = Vec4::new(color.x, color.y, color.z, area.color.w);
                    series += 1;
                }
                PlotElement::ErrorBar(errorbar) => {
                    errorbar.color = color;
                    series += 1;
                }
                PlotElement::Quiver(quiver) => {
                    quiver.color = color;
                    series += 1;
                }
                PlotElement::Line3(line) => {
                    line.color = color;
                    series += 1;
                }
                PlotElement::Scatter3(scatter) => {
                    *scatter = scatter.clone().with_color(color);
                    scatter.edge_color = color;
                    series += 1;
                }
                _ => {}
            }
        }
    }

    fn total_axes(&self) -> usize {
        self.axes_rows.max(1) * self.axes_cols.max(1)
    }

    fn normalize_axes_index(&self, axes_index: usize) -> usize {
        let total = self.axes_count();
        axes_index.min(total - 1)
    }

    fn push_plot(&mut self, element: PlotElement, axes_index: usize) -> usize {
        let idx = self.normalize_axes_index(axes_index);
        self.plots.push(element);
        self.plot_axes_indices.push(idx);
        if let Some(meta) = self.axes_metadata.get_mut(idx) {
            meta.assign_side(self.plots.len() - 1);
        }
        self.invalidate_prepared_axes_geometry(idx);
        self.geometry_source = None;
        self.dirty = true;
        self.plots.len() - 1
    }

    /// Reserve both collections used to append plot elements. Failure leaves
    /// the scene, axes mapping and dirty state unchanged; capacity may grow.
    /// This does not reserve renderer resources or axes-clearing workspace.
    pub fn try_reserve_plot_elements(
        &mut self,
        additional: usize,
    ) -> Result<(), std::collections::TryReserveError> {
        self.plots.try_reserve(additional)?;
        self.plot_axes_indices.try_reserve(additional)?;
        for meta in &mut self.axes_metadata {
            if let Some(other) = &mut meta.alternate_y {
                other.right_plots.try_reserve(additional)?;
            }
        }
        Ok(())
    }

    /// Add an already-built plot element to the figure.
    pub fn add_plot_element_on_axes(&mut self, element: PlotElement, axes_index: usize) -> usize {
        self.push_plot(element, axes_index)
    }

    /// Add a line plot to the figure
    pub fn add_line_plot(&mut self, plot: LinePlot) -> usize {
        self.add_line_plot_on_axes(plot, 0)
    }

    pub fn add_line_plot_on_axes(&mut self, plot: LinePlot, axes_index: usize) -> usize {
        self.push_plot(PlotElement::Line(plot), axes_index)
    }

    pub fn add_reference_line_on_axes(&mut self, plot: ReferenceLine, axes_index: usize) -> usize {
        self.push_plot(PlotElement::ReferenceLine(plot), axes_index)
    }

    /// Add a scatter plot to the figure
    pub fn add_scatter_plot(&mut self, plot: ScatterPlot) -> usize {
        self.add_scatter_plot_on_axes(plot, 0)
    }

    pub fn add_scatter_plot_on_axes(&mut self, plot: ScatterPlot, axes_index: usize) -> usize {
        self.push_plot(PlotElement::Scatter(plot), axes_index)
    }

    /// Add a bar chart to the figure
    pub fn add_bar_chart(&mut self, plot: BarChart) -> usize {
        self.add_bar_chart_on_axes(plot, 0)
    }

    pub fn add_bar_chart_on_axes(&mut self, plot: BarChart, axes_index: usize) -> usize {
        self.push_plot(PlotElement::Bar(plot), axes_index)
    }

    /// Add an errorbar plot
    pub fn add_errorbar(&mut self, plot: ErrorBar) -> usize {
        self.add_errorbar_on_axes(plot, 0)
    }

    pub fn add_errorbar_on_axes(&mut self, plot: ErrorBar, axes_index: usize) -> usize {
        self.push_plot(PlotElement::ErrorBar(Box::new(plot)), axes_index)
    }

    /// Add a stairs plot
    pub fn add_stairs_plot(&mut self, plot: StairsPlot) -> usize {
        self.add_stairs_plot_on_axes(plot, 0)
    }

    pub fn add_stairs_plot_on_axes(&mut self, plot: StairsPlot, axes_index: usize) -> usize {
        self.push_plot(PlotElement::Stairs(plot), axes_index)
    }

    /// Add a stem plot
    pub fn add_stem_plot(&mut self, plot: StemPlot) -> usize {
        self.add_stem_plot_on_axes(plot, 0)
    }

    pub fn add_stem_plot_on_axes(&mut self, plot: StemPlot, axes_index: usize) -> usize {
        self.push_plot(PlotElement::Stem(plot), axes_index)
    }

    /// Add an area plot
    pub fn add_area_plot(&mut self, plot: AreaPlot) -> usize {
        self.add_area_plot_on_axes(plot, 0)
    }

    pub fn add_area_plot_on_axes(&mut self, plot: AreaPlot, axes_index: usize) -> usize {
        self.push_plot(PlotElement::Area(plot), axes_index)
    }

    pub fn add_quiver_plot(&mut self, plot: QuiverPlot) -> usize {
        self.add_quiver_plot_on_axes(plot, 0)
    }

    pub fn add_quiver_plot_on_axes(&mut self, plot: QuiverPlot, axes_index: usize) -> usize {
        self.push_plot(PlotElement::Quiver(plot), axes_index)
    }

    pub fn add_pie_chart(&mut self, plot: PieChart) -> usize {
        self.add_pie_chart_on_axes(plot, 0)
    }

    pub fn add_pie_chart_on_axes(&mut self, plot: PieChart, axes_index: usize) -> usize {
        self.push_plot(PlotElement::Pie(plot), axes_index)
    }

    /// Add a surface plot to the figure
    pub fn add_surface_plot(&mut self, plot: SurfacePlot) -> usize {
        self.add_surface_plot_on_axes(plot, 0)
    }

    pub fn add_surface_plot_on_axes(&mut self, plot: SurfacePlot, axes_index: usize) -> usize {
        self.push_plot(PlotElement::Surface(plot), axes_index)
    }

    pub fn add_patch_plot(&mut self, plot: PatchPlot) -> usize {
        self.add_patch_plot_on_axes(plot, 0)
    }

    pub fn add_patch_plot_on_axes(&mut self, plot: PatchPlot, axes_index: usize) -> usize {
        self.push_plot(PlotElement::Patch(plot), axes_index)
    }

    pub fn add_mesh_plot(&mut self, plot: MeshPlot) -> usize {
        self.add_mesh_plot_on_axes(plot, 0)
    }

    pub fn add_mesh_plot_on_axes(&mut self, plot: MeshPlot, axes_index: usize) -> usize {
        self.push_plot(PlotElement::Mesh(Box::new(plot)), axes_index)
    }

    pub fn add_line3_plot(&mut self, plot: Line3Plot) -> usize {
        self.add_line3_plot_on_axes(plot, self.active_axes_index)
    }

    pub fn add_line3_plot_on_axes(&mut self, plot: Line3Plot, axes_index: usize) -> usize {
        self.push_plot(PlotElement::Line3(plot), axes_index)
    }

    /// Add a 3D scatter plot to the figure
    pub fn add_scatter3_plot(&mut self, plot: Scatter3Plot) -> usize {
        self.add_scatter3_plot_on_axes(plot, 0)
    }

    pub fn add_scatter3_plot_on_axes(&mut self, plot: Scatter3Plot, axes_index: usize) -> usize {
        self.push_plot(PlotElement::Scatter3(plot), axes_index)
    }

    pub fn add_contour_plot(&mut self, plot: ContourPlot) -> usize {
        self.add_contour_plot_on_axes(plot, 0)
    }

    pub fn add_contour_plot_on_axes(&mut self, plot: ContourPlot, axes_index: usize) -> usize {
        self.push_plot(PlotElement::Contour(plot), axes_index)
    }

    pub fn add_contour_fill_plot(&mut self, plot: ContourFillPlot) -> usize {
        self.add_contour_fill_plot_on_axes(plot, 0)
    }

    pub fn add_contour_fill_plot_on_axes(
        &mut self,
        plot: ContourFillPlot,
        axes_index: usize,
    ) -> usize {
        self.push_plot(PlotElement::ContourFill(plot), axes_index)
    }

    /// Remove a plot by index
    pub fn remove_plot(&mut self, index: usize) -> Result<(), String> {
        if index >= self.plots.len() {
            return Err(format!("Plot index {index} out of bounds"));
        }
        self.plots.remove(index);
        let axes = self.plot_axes_indices.remove(index);
        self.remap_plot_indices(|plot| match plot.cmp(&index) {
            std::cmp::Ordering::Less => Some(plot),
            std::cmp::Ordering::Equal => None,
            std::cmp::Ordering::Greater => Some(plot - 1),
        });
        self.refresh_prepared_axes_geometry(axes);
        self.geometry_source = None;
        self.dirty = true;
        Ok(())
    }

    /// Clear all plots
    pub fn clear(&mut self) {
        self.plots.clear();
        self.plot_axes_indices.clear();
        self.remap_plot_indices(|_| None);
        self.prepare_geometry_for_cleared_figure();
        self.geometry_source = None;
        self.dirty = true;
    }

    /// Clear all plots assigned to a specific axes index
    pub fn clear_axes(&mut self, axes_index: usize) {
        let mut i = 0usize;
        while i < self.plots.len() {
            let ax = *self.plot_axes_indices.get(i).unwrap_or(&0);
            if ax == axes_index {
                self.plots.remove(i);
                self.plot_axes_indices.remove(i);
                self.remap_plot_indices(|plot| match plot.cmp(&i) {
                    std::cmp::Ordering::Less => Some(plot),
                    std::cmp::Ordering::Equal => None,
                    std::cmp::Ordering::Greater => Some(plot - 1),
                });
                self.geometry_source = None;
            } else {
                i += 1;
            }
        }
        self.refresh_prepared_axes_geometry(axes_index);
        self.ensure_axes_metadata_capacity(axes_index + 1);
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.world_text_annotations.clear();
        }
        self.dirty = true;
    }

    /// Remove selected plots and return each surviving plot's new scene index.
    /// Visible-handle clearing keeps children whose handle visibility is
    /// hidden or callback-only; visibility of the drawing is independent.
    pub fn clear_axes_children(
        &mut self,
        targets: &[usize],
        include_hidden: bool,
        keep_annotation: impl Fn(usize, usize) -> bool,
    ) -> AxesClearRemap {
        match self.clear_axes_children_with_preflight(
            targets,
            include_hidden,
            keep_annotation,
            |_| Ok::<_, std::convert::Infallible>(()),
        ) {
            Ok((mapping, ())) => mapping,
            Err(never) => match never {},
        }
    }

    /// Prepare complete plot and annotation remaps before removing children.
    /// The caller can prepare associated child state from these maps, or
    /// refuse without changing the scene, annotations or dirty state.
    ///
    /// Preparation runs while this figure is exclusively borrowed. It must not
    /// reenter its owner. After it succeeds, compaction uses the prepared maps
    /// without allocating. Workspace preparation uses ordinary host storage;
    /// this method does not provide finite-resource admission.
    pub fn clear_axes_children_with_preflight<P, E>(
        &mut self,
        targets: &[usize],
        include_hidden: bool,
        keep_annotation: impl Fn(usize, usize) -> bool,
        prepare: impl FnOnce(&AxesClearRemap) -> Result<P, E>,
    ) -> Result<(AxesClearRemap, P), E> {
        let mut next = 0;
        let plots: Vec<_> = self
            .plots
            .iter()
            .zip(&self.plot_axes_indices)
            .enumerate()
            .map(|(index, (plot, axes))| {
                let hidden = self
                    .axes_metadata
                    .get(*axes)
                    .is_some_and(|m| !m.plot_on_active_side(index))
                    || matches!(plot, PlotElement::Line(line)
                    if !line.handle_visibility.eq_ignore_ascii_case("on"));
                if targets.contains(axes) && (include_hidden || !hidden) {
                    None
                } else {
                    let destination = next;
                    next += 1;
                    Some(destination)
                }
            })
            .collect();
        let mut retained_annotations = HashMap::new();
        // Record decisions before touching annotations. Retain the sequence of
        // passes even for repeated targets, preserving the established index
        // and callback behavior of clear_axes_children.
        let mut annotation_passes: Vec<(usize, Vec<usize>)> = Vec::new();
        for &axes in targets {
            if let Some(meta) = self.axes_metadata.get(axes) {
                let count = annotation_passes
                    .iter()
                    .rev()
                    .find(|(previous_axes, _)| *previous_axes == axes)
                    .map_or(meta.world_text_annotations.len(), |(_, retained)| {
                        retained.len()
                    });
                if count == 0 {
                    continue;
                }
                let retained: Vec<_> = (0..count)
                    .filter(|&source| keep_annotation(axes, source))
                    .collect();
                for (destination, &source) in retained.iter().enumerate() {
                    retained_annotations.insert((axes, source), destination);
                }
                annotation_passes.push((axes, retained));
            }
        }
        let mapping = AxesClearRemap {
            plots,
            retained_annotations,
        };
        let prepared = prepare(&mapping)?;

        let mut retained = mapping.plots.iter();
        self.plots
            .retain(|_| retained.next().is_some_and(Option::is_some));
        let mut retained = mapping.plots.iter();
        self.plot_axes_indices
            .retain(|_| retained.next().is_some_and(Option::is_some));
        let remap = &mapping.plots;
        self.remap_plot_indices(|plot| remap.get(plot).copied().flatten());
        if next != mapping.plots.len() {
            self.geometry_source = None;
            for &axes in targets {
                self.refresh_prepared_axes_geometry(axes);
            }
        }
        for (axes, retained) in annotation_passes {
            let mut retained = retained.into_iter().peekable();
            let mut source = 0;
            self.axes_metadata[axes].world_text_annotations.retain(|_| {
                let keep = retained.peek() == Some(&source);
                if keep {
                    retained.next();
                }
                source += 1;
                keep
            });
        }
        self.dirty = true;
        Ok((mapping, prepared))
    }

    /// Get the number of plots
    pub fn len(&self) -> usize {
        self.plots.len()
    }

    /// Check if figure has no plots
    pub fn is_empty(&self) -> bool {
        self.plots.is_empty()
    }

    /// Get an iterator over all plots in this figure
    pub fn plots(&self) -> impl Iterator<Item = &PlotElement> {
        self.plots.iter()
    }

    /// Get a mutable reference to a plot
    pub fn get_plot_mut(&mut self, index: usize) -> Option<&mut PlotElement> {
        if let Some(axes) = self.plot_axes_indices.get(index).copied() {
            self.invalidate_prepared_axes_geometry(axes);
        }
        self.dirty = true;
        self.plots.get_mut(index)
    }

    /// Keep an existing prepared receipt across a scoped plot edit when the
    /// edited element still proves its contribution.
    pub fn edit_plot<R>(
        &mut self,
        index: usize,
        edit: impl FnOnce(&mut PlotElement) -> R,
    ) -> Option<R> {
        let axes = self.plot_axes_indices.get(index).copied()?;
        let previous = self
            .prepared_axes_geometry
            .get_mut(axes)
            .and_then(Option::take);
        let result = edit(self.get_plot_mut(index)?);
        if let Some(slot) = self.prepared_axes_geometry.get_mut(axes) {
            *slot = previous;
        }
        self.refresh_prepared_axes_geometry(axes);
        Some(result)
    }

    /// Get the combined bounds of all visible plots
    pub fn bounds(&mut self) -> BoundingBox {
        if self.dirty || self.bounds.is_none() {
            self.compute_bounds();
        }
        self.bounds.unwrap()
    }

    /// Get the combined bounds of visible data plots assigned to one axes.
    ///
    /// Reference lines are intentionally excluded so helpers that need the axes'
    /// data extent do not feed previously-created reference annotations back into
    /// their own range calculations.
    pub fn data_bounds_for_axes(&mut self, axes_index: usize) -> BoundingBox {
        let axes_index = self.normalize_axes_index(axes_index);
        let mut combined_bounds = None;
        let meta = self.axes_metadata.get(axes_index);
        for (plot_index, plot) in self.plots.iter_mut().enumerate() {
            if self.plot_axes_indices.get(plot_index).copied().unwrap_or(0) != axes_index {
                continue;
            }
            if !plot.is_visible() || matches!(plot, PlotElement::ReferenceLine(_)) {
                continue;
            }

            let plot_bounds = dual_y::side_extent(meta, plot_index, plot.bounds());
            combined_bounds = match combined_bounds {
                None => Some(plot_bounds),
                Some(existing) => Some(existing.union(&plot_bounds)),
            };
        }

        dual_y::default_empty_side(meta, combined_bounds).unwrap_or_default()
    }

    /// Compute the combined bounds from all plots
    fn compute_bounds(&mut self) {
        if self.plots.is_empty() {
            self.bounds = Some(BoundingBox::default());
            return;
        }

        let mut combined_bounds = None;
        let mut reference_lines = Vec::new();

        for plot in &mut self.plots {
            if !plot.is_visible() {
                continue;
            }
            if let PlotElement::ReferenceLine(reference_line) = plot {
                reference_lines.push(reference_line.clone());
                continue;
            }

            let plot_bounds = plot.bounds();

            combined_bounds = match combined_bounds {
                None => Some(plot_bounds),
                Some(existing) => Some(existing.union(&plot_bounds)),
            };
        }

        for line in reference_lines {
            let mut point_bounds = line.coordinate_bounds();
            if let Some(existing) = combined_bounds {
                match line.orientation {
                    ReferenceLineOrientation::Vertical => {
                        point_bounds.min.y = existing.min.y;
                        point_bounds.max.y = existing.max.y;
                    }
                    ReferenceLineOrientation::Horizontal => {
                        point_bounds.min.x = existing.min.x;
                        point_bounds.max.x = existing.max.x;
                    }
                }
            } else {
                let (x_range, y_range) =
                    Self::reference_line_ranges(self.x_limits, self.y_limits, None, None, &line);
                point_bounds.min.x = x_range.0 as f32;
                point_bounds.max.x = x_range.1 as f32;
                point_bounds.min.y = y_range.0 as f32;
                point_bounds.max.y = y_range.1 as f32;
            }
            combined_bounds = match combined_bounds {
                None => Some(point_bounds),
                Some(existing) => Some(existing.union(&point_bounds)),
            };
        }

        self.bounds = combined_bounds.or_else(|| Some(BoundingBox::default()));
        self.dirty = false;
    }

    /// Generate all render data for all visible plots
    pub fn render_data(&mut self) -> Vec<RenderData> {
        self.render_data_with_viewport(None)
    }

    /// Generate all render data for all visible plots, optionally providing the
    /// pixel size of the target viewport (width, height).
    ///
    /// Some plot types (notably thick 2D lines) need a viewport hint to convert
    /// pixel-based style parameters (e.g. `LineWidth`) into data-space geometry.
    pub fn render_data_with_viewport(
        &mut self,
        viewport_px: Option<(u32, u32)>,
    ) -> Vec<RenderData> {
        self.render_data_with_viewport_and_gpu(viewport_px, None)
    }

    pub fn render_data_with_viewport_and_gpu(
        &mut self,
        viewport_px: Option<(u32, u32)>,
        gpu: Option<&GpuPackContext<'_>>,
    ) -> Vec<RenderData> {
        self.render_data_with_axes_with_viewport_and_gpu(viewport_px, None, None, gpu)
            .into_iter()
            .map(|(_, render_data)| render_data)
            .collect()
    }

    pub fn render_data_with_axes_with_viewport_and_gpu(
        &mut self,
        viewport_px: Option<(u32, u32)>,
        axes_viewports_px: Option<&[(u32, u32)]>,
        axes_view_bounds: Option<PerAxesViewBoundsRef<'_>>,
        gpu: Option<&GpuPackContext<'_>>,
    ) -> Vec<(usize, RenderData)> {
        let mut out = Vec::new();
        self.emit_series_draws(
            viewport_px,
            axes_viewports_px,
            axes_view_bounds,
            gpu,
            |axes, _, data| {
                out.push((axes, data));
            },
        );
        out
    }

    /// Emit the existing render primitives without flattening their plotted
    /// source. Export callers may discard the identity; interactive scenes
    /// retain it on the same nodes they submit for paint.
    pub(crate) fn emit_series_draws(
        &mut self,
        viewport_px: Option<(u32, u32)>,
        axes_viewports_px: Option<&[(u32, u32)]>,
        axes_view_bounds: Option<PerAxesViewBoundsRef<'_>>,
        gpu: Option<&GpuPackContext<'_>>,
        mut emit: impl FnMut(usize, crate::core::FigureSeriesPrimitive, RenderData),
    ) {
        use crate::core::{FigureSeriesPrimitive, FigureSeriesPrimitiveKind as Primitive};
        let reference_base_bounds = self.reference_base_bounds_by_axes();
        // Preserve plot indices for picking, even when a band paints beneath earlier marks.
        let mut order = Vec::new();
        if self
            .plots
            .iter()
            .any(|p| matches!(p,PlotElement::ReferenceLine(line) if line.region.is_some()))
        {
            order.extend(0..self.plots.len());
            order.sort_by_key(|&i| match &self.plots[i] {
                PlotElement::ReferenceLine(line) => {
                    line.region.map_or(1, |r| if r.top { 2 } else { 0 })
                }
                _ => 1,
            });
        }
        for i in 0..self.plots.len() {
            let plot_idx = order.get(i).copied().unwrap_or(i);
            let p = &mut self.plots[plot_idx];
            if !p.is_visible() {
                continue;
            }
            let axes_index = self.plot_axes_indices.get(plot_idx).copied().unwrap_or(0);
            if self
                .axes_metadata
                .get(axes_index)
                .is_some_and(|metadata| metadata.retired)
            {
                continue;
            }
            let axes_view_bounds = axes_view_bounds
                .and_then(|bounds| bounds.get(axes_index).copied())
                .flatten();
            let resolved_viewport = crate::core::ResolvedViewport {
                pixels: axes_viewports_px
                    .and_then(|viewports| viewports.get(axes_index).copied())
                    .or(viewport_px),
                view: axes_view_bounds,
            };
            let hidden_line_removal = self
                .axes_metadata
                .get(axes_index)
                .map(|meta| meta.hidden_line_removal)
                .unwrap_or(true);
            if let PlotElement::Surface(s) = p {
                if let Some(meta) = self.axes_metadata.get(axes_index) {
                    if s.color_mapping == crate::plots::surface::SurfaceColorMapping::Scaled {
                        s.set_color_limits(meta.color_limits);
                    }
                    s.colormap_length = meta.colormap_length;
                    *s = s.clone().with_colormap(meta.colormap.clone());
                }
            }
            if let PlotElement::Patch(patch) = p {
                if let Some(meta) = self.axes_metadata.get(axes_index) {
                    patch.set_color_context(
                        meta.colormap.clone(),
                        meta.colormap_length,
                        meta.color_limits,
                    );
                }
            }

            let log_axes = self
                .axes_metadata
                .get(axes_index)
                .map(|meta| (meta.x_log, meta.y_log))
                .unwrap_or((self.x_log, self.y_log));
            let mut push = |kind, data| {
                emit(
                    axes_index,
                    FigureSeriesPrimitive {
                        plot_index: plot_idx,
                        kind,
                    },
                    data,
                )
            };
            match p {
                PlotElement::Line(plot) => {
                    let axes_viewport_px = axes_viewports_px
                        .and_then(|viewports| viewports.get(axes_index).copied())
                        .or(viewport_px);
                    trace!(
                        target: "runmat_plot",
                        "figure: render_data line viewport_px={:?} axes_index={} axes_viewport_px={:?} axes_view_bounds={:?} gpu_ctx_present={} gpu_line_inputs_present={} gpu_vertices_present={}",
                        viewport_px,
                        axes_index,
                        axes_viewport_px,
                        axes_view_bounds,
                        gpu.is_some(),
                        plot.has_gpu_line_inputs(),
                        plot.has_gpu_vertices()
                    );
                    push(
                        Primitive::LineStroke,
                        plot.render_data_with_viewport_gpu(
                            axes_viewport_px,
                            axes_view_bounds,
                            log_axes,
                            gpu,
                        ),
                    );
                    if let Some(marker) = plot.marker_render_data() {
                        push(Primitive::LineMarker, marker);
                    }
                }
                PlotElement::ErrorBar(plot) => {
                    push(
                        Primitive::Other,
                        plot.render_data_with_viewport_gpu(
                            resolved_viewport.pixels,
                            resolved_viewport.view,
                            log_axes,
                            gpu,
                        ),
                    );
                    if let Some(marker) = plot.marker_render_data() {
                        push(Primitive::Other, marker);
                    }
                }
                PlotElement::Stairs(plot) => {
                    push(
                        Primitive::Other,
                        plot.render_data_on_axes(
                            resolved_viewport.pixels,
                            resolved_viewport.view,
                            log_axes,
                        ),
                    );
                    if let Some(marker) = plot.marker_render_data() {
                        push(Primitive::Other, marker);
                    }
                }
                PlotElement::Stem(plot) => {
                    push(
                        Primitive::Other,
                        plot.render_data_on_axes(
                            resolved_viewport.pixels,
                            resolved_viewport.view,
                            log_axes,
                        ),
                    );
                    if let Some(marker) = plot.marker_render_data() {
                        push(Primitive::Other, marker);
                    }
                }
                PlotElement::Contour(plot) => push(
                    Primitive::Other,
                    plot.render_data_with_resolved_viewport(resolved_viewport),
                ),
                PlotElement::Bar(bar) => {
                    push(Primitive::Other, bar.render_data());
                    if let Some(line) = bar
                        .baseline
                        .as_ref()
                        .filter(|line| line.visible && line.color.w > 0.)
                    {
                        let (x, y) = Self::reference_line_ranges(
                            self.x_limits,
                            self.y_limits,
                            self.axes_metadata.get(axes_index),
                            reference_base_bounds.get(axes_index).copied().flatten(),
                            line,
                        );
                        push(
                            Primitive::Other,
                            line.render_data_with_range(x, y, resolved_viewport.pixels, log_axes),
                        );
                    }
                }
                PlotElement::ReferenceLine(plot) => {
                    let (x_range, y_range) = Self::reference_line_ranges(
                        self.x_limits,
                        self.y_limits,
                        self.axes_metadata.get(axes_index),
                        reference_base_bounds.get(axes_index).copied().flatten(),
                        plot,
                    );
                    if let Some(region) = plot.region {
                        if region.bounds.iter().any(|v| v.is_nan()) {
                            continue;
                        }
                        let (x, y) = axes_view_bounds
                            .map(|(a, b, c, d)| ((a, b), (c, d)))
                            .unwrap_or((x_range, y_range));
                        if region.face && plot.color.w > 0. {
                            push(
                                Primitive::Other,
                                plot.render_data_with_range(
                                    x,
                                    y,
                                    resolved_viewport.pixels,
                                    log_axes,
                                ),
                            );
                        }
                        if let Some([r, g, b]) = region.edge {
                            if plot.line_style != crate::plots::line::LineStyle::None
                                && region.edge_alpha > 0.
                            {
                                for v in region.bounds.into_iter().filter(|v| v.is_finite()) {
                                    let edge = ReferenceLine::new(plot.orientation, v)
                                        .expect("finite boundary")
                                        .with_style(
                                            glam::Vec4::new(r, g, b, region.edge_alpha),
                                            plot.line_width,
                                            plot.line_style,
                                        );
                                    push(
                                        Primitive::Other,
                                        edge.render_data_with_range(
                                            x,
                                            y,
                                            resolved_viewport.pixels,
                                            log_axes,
                                        ),
                                    );
                                }
                            }
                        }
                        continue;
                    }
                    push(
                        Primitive::Other,
                        plot.render_data_with_range(
                            x_range,
                            y_range,
                            resolved_viewport.pixels,
                            log_axes,
                        ),
                    );
                }
                PlotElement::Patch(plot) => {
                    push(Primitive::Other, plot.render_data());
                    if let Some(edge_data) =
                        plot.edge_render_data_with_resolved_viewport(resolved_viewport)
                    {
                        push(Primitive::Other, edge_data);
                    }
                }
                PlotElement::Mesh(plot) => {
                    push(Primitive::Other, plot.render_data());
                    if let Some(mut edge_data) = plot.edge_render_data() {
                        if !hidden_line_removal {
                            edge_data.pipeline_type = crate::core::PipelineType::LinesNoDepth;
                        }
                        push(Primitive::Other, edge_data);
                    }
                    if let Some(vector_data) = plot.vector_render_data() {
                        push(Primitive::Other, vector_data);
                    }
                }
                PlotElement::Line3(plot) => push(
                    Primitive::Other,
                    plot.render_data_with_viewport_gpu(
                        axes_viewports_px
                            .and_then(|viewports| viewports.get(axes_index).copied())
                            .or(viewport_px),
                        self.axes_metadata.get(axes_index).and_then(|meta| {
                            match (meta.view_azimuth_deg, meta.view_elevation_deg) {
                                (Some(az), Some(el)) => Some((az, el)),
                                _ => None,
                            }
                        }),
                        gpu,
                    ),
                ),
                PlotElement::Surface(plot) => {
                    let mut render_data = plot.render_data();
                    if !hidden_line_removal
                        && render_data.pipeline_type == crate::core::PipelineType::Lines
                    {
                        render_data.pipeline_type = crate::core::PipelineType::LinesNoDepth;
                    }
                    push(Primitive::Other, render_data);
                }
                _ => push(Primitive::Other, p.render_data()),
            }
        }
    }

    fn reference_base_bounds_by_axes(&mut self) -> Vec<Option<BoundingBox>> {
        let axes_count = self.axes_count();
        let mut bounds: Vec<Option<BoundingBox>> = vec![None; axes_count];
        for (plot_idx, plot) in self.plots.iter_mut().enumerate() {
            if !plot.is_visible() || matches!(plot, PlotElement::ReferenceLine(_)) {
                continue;
            }
            let axes_index = self
                .plot_axes_indices
                .get(plot_idx)
                .copied()
                .unwrap_or(0)
                .min(axes_count - 1);
            if self
                .axes_metadata
                .get(axes_index)
                .is_some_and(|metadata| metadata.retired)
            {
                continue;
            }
            let plot_bounds = plot.bounds();
            bounds[axes_index] = Some(match bounds[axes_index] {
                None => plot_bounds,
                Some(existing) => existing.union(&plot_bounds),
            });
        }
        bounds
    }

    fn reference_line_ranges(
        x_limits: Option<(f64, f64)>,
        y_limits: Option<(f64, f64)>,
        meta: Option<&AxesMetadata>,
        base: Option<BoundingBox>,
        line: &ReferenceLine,
    ) -> ((f64, f64), (f64, f64)) {
        let x_range = x_limits
            .or_else(|| meta.and_then(|m| m.x_limits))
            .or_else(|| base.map(|b| (b.min.x as f64, b.max.x as f64)))
            .unwrap_or(match line.orientation {
                ReferenceLineOrientation::Vertical => (line.span().0 - 0.5, line.span().1 + 0.5),
                ReferenceLineOrientation::Horizontal => (0.0, 1.0),
            });
        let y_range = y_limits
            .or_else(|| meta.and_then(|m| m.y_limits))
            .or_else(|| base.map(|b| (b.min.y as f64, b.max.y as f64)))
            .unwrap_or(match line.orientation {
                ReferenceLineOrientation::Vertical => (0.0, 1.0),
                ReferenceLineOrientation::Horizontal => (line.span().0 - 0.5, line.span().1 + 0.5),
            });
        (
            normalize_reference_range(x_range),
            normalize_reference_range(y_range),
        )
    }

    /// Figure plot indices in legend order for one axes: the `legend(subset, labels)`
    /// order first, then every other plot in plot order.
    pub fn legend_plot_order_for_axes(&self, axes_index: usize) -> Vec<usize> {
        let order = self
            .axes_metadata
            .get(axes_index)
            .map(|meta| meta.legend_order.as_slice())
            .unwrap_or(&[]);
        let mut plots: Vec<usize> = order
            .iter()
            .copied()
            .filter(|plot| *plot < self.plots.len())
            .collect();
        plots.extend((0..self.plots.len()).filter(|plot| !order.contains(plot)));
        plots
    }

    /// Figure plot indices in legend order across every axes: each axes' plots keep their
    /// slots in the plot list and take that axes' legend order within them.
    fn legend_plot_order(&self) -> Vec<usize> {
        let axes_of = |plot: usize| *self.plot_axes_indices.get(plot).unwrap_or(&0);
        let mut per_axes: HashMap<usize, std::vec::IntoIter<usize>> = HashMap::new();
        (0..self.plots.len())
            .map(|plot| {
                let axes = axes_of(plot);
                per_axes
                    .entry(axes)
                    .or_insert_with(|| {
                        self.legend_plot_order_for_axes(axes)
                            .into_iter()
                            .filter(|candidate| axes_of(*candidate) == axes)
                            .collect::<Vec<_>>()
                            .into_iter()
                    })
                    .next()
                    .unwrap_or(plot)
            })
            .collect()
    }

    /// Get legend entries for all labeled plots
    pub fn legend_entries(&self) -> Vec<LegendEntry> {
        let mut entries = Vec::new();

        for plot in self
            .legend_plot_order()
            .into_iter()
            .map(|plot| &self.plots[plot])
        {
            if plot.is_hidden_from_legend() {
                continue;
            }
            if let Some(label) = plot.label() {
                entries.push(LegendEntry {
                    label,
                    color: plot.color(),
                    plot_type: plot.plot_type(),
                    marker: plot.legend_marker(),
                    line_visible: plot.legend_line_visible(),
                    line_style: plot.legend_line_style(),
                });
            }
        }

        entries
    }

    pub fn legend_entries_for_axes(&self, axes_index: usize) -> Vec<LegendEntry> {
        let mut entries = Vec::new();
        for plot_idx in self.legend_plot_order_for_axes(axes_index) {
            let plot = &self.plots[plot_idx];
            let plot_axes = *self.plot_axes_indices.get(plot_idx).unwrap_or(&0);
            if plot_axes != axes_index {
                continue;
            }
            match plot {
                PlotElement::Pie(pie) => {
                    let legend_labels = pie.legend_labels.clone();
                    for (slice_index, slice) in pie.slice_meta().into_iter().enumerate() {
                        entries.push(LegendEntry {
                            label: legend_labels
                                .get(slice_index)
                                .cloned()
                                .unwrap_or(slice.label),
                            color: slice.color,
                            plot_type: plot.plot_type(),
                            marker: None,
                            line_visible: true,
                            line_style: crate::plots::line::LineStyle::Solid,
                        });
                    }
                }
                _ => {
                    if plot.is_hidden_from_legend() {
                        continue;
                    }
                    if let Some(label) = plot.label() {
                        entries.push(LegendEntry {
                            label,
                            color: plot.color(),
                            plot_type: plot.plot_type(),
                            marker: plot.legend_marker(),
                            line_visible: plot.legend_line_visible(),
                            line_style: plot.legend_line_style(),
                        });
                    }
                }
            }
        }
        entries
    }

    /// Pie labels sit at `PIE_LABEL_RADIUS` along each slice's middle angle;
    /// the overlay anchors them on their outward side (MATLAB pie text).
    pub fn pie_labels_for_axes(&self, axes_index: usize) -> Vec<PieLabelEntry> {
        let mut out = Vec::new();
        for (plot_idx, plot) in self.plots.iter().enumerate() {
            let plot_axes = *self.plot_axes_indices.get(plot_idx).unwrap_or(&0);
            if plot_axes != axes_index {
                continue;
            }
            if let PlotElement::Pie(pie) = plot {
                for slice in pie.slice_meta() {
                    out.push(PieLabelEntry {
                        label: slice.label,
                        position: glam::Vec2::new(
                            slice.mid_angle.cos() * PIE_LABEL_RADIUS + slice.offset.x,
                            slice.mid_angle.sin() * PIE_LABEL_RADIUS + slice.offset.y,
                        ),
                    });
                }
            }
        }
        out
    }

    /// The data range an axes' colormap spans (its `CLim`): the set limits, else the range of
    /// the colormapped data on the axes. `None` when nothing on the axes is colormapped.
    pub fn axes_color_range(&self, axes_index: usize) -> Option<(f64, f64)> {
        if let Some(limits) = self.axes_metadata(axes_index).and_then(|m| m.color_limits) {
            return Some(limits);
        }
        let mut range: Option<(f64, f64)> = None;
        let mut include = |lo: f64, hi: f64| {
            if lo.is_finite() && hi.is_finite() {
                range = Some(match range {
                    Some((a, b)) => (a.min(lo), b.max(hi)),
                    None => (lo, hi),
                });
            }
        };
        let finite_range = |values: &mut dyn Iterator<Item = f64>| {
            values
                .filter(|v| v.is_finite())
                .fold(None, |acc: Option<(f64, f64)>, v| match acc {
                    Some((a, b)) => Some((a.min(v), b.max(v))),
                    None => Some((v, v)),
                })
        };
        for (plot_idx, plot) in self.plots.iter().enumerate() {
            if *self.plot_axes_indices.get(plot_idx).unwrap_or(&0) != axes_index {
                continue;
            }
            let found = match plot {
                PlotElement::Surface(surface)
                    if surface.visible && surface.color_grid.is_none() =>
                {
                    surface.color_limits.or_else(|| {
                        surface
                            .z_data
                            .as_ref()
                            .and_then(|rows| finite_range(&mut rows.iter().flatten().copied()))
                    })
                }
                PlotElement::Scatter(scatter) if scatter.visible => {
                    scatter.color_limits.or_else(|| {
                        scatter
                            .color_values
                            .as_ref()
                            .and_then(|values| finite_range(&mut values.iter().copied()))
                    })
                }
                PlotElement::Contour(contour) if contour.visible => contour.value_range,
                PlotElement::ContourFill(fill) if fill.visible => fill.value_range,
                _ => None,
            };
            if let Some((lo, hi)) = found {
                include(lo, hi);
            }
        }
        range
    }

    /// `xline`/`yline` labels on an axes: orientation, line value, label text and line color.
    pub fn reference_line_labels_for_axes(
        &self,
        axes_index: usize,
    ) -> Vec<(ReferenceLineOrientation, f64, String, Option<Vec4>)> {
        let mut out = Vec::new();
        for (plot_idx, plot) in self.plots.iter().enumerate() {
            if *self.plot_axes_indices.get(plot_idx).unwrap_or(&0) != axes_index {
                continue;
            }
            if let PlotElement::ReferenceLine(line) = plot {
                if let Some(label) = line.label.as_ref().filter(|l| !l.trim().is_empty()) {
                    if line.visible && line.region.is_none() {
                        out.push((
                            line.orientation,
                            line.value,
                            label.clone(),
                            (!line.color_auto).then_some(line.color),
                        ));
                    }
                }
            }
        }
        out
    }

    /// Every visible reference line on an axes, labelled or not: where `best` legend placement
    /// keeps clear of them.
    pub fn reference_lines_for_axes(
        &self,
        axes_index: usize,
    ) -> Vec<(ReferenceLineOrientation, f64)> {
        self.plots
            .iter()
            .enumerate()
            .filter(|(i, _)| *self.plot_axes_indices.get(*i).unwrap_or(&0) == axes_index)
            .filter_map(|(_, plot)| match plot {
                PlotElement::ReferenceLine(line) if line.visible && line.region.is_none() => {
                    Some((line.orientation, line.value))
                }
                _ => None,
            })
            .collect()
    }

    /// Give reference lines without a set color the theme's axes color (in this copy).
    pub fn resolve_auto_reference_line_colors(&mut self, axes_color: Vec4) {
        for plot in &mut self.plots {
            if let PlotElement::ReferenceLine(line) = plot {
                if line.color_auto {
                    line.color = axes_color;
                }
            }
        }
    }

    /// Heatmap cell labels on an axes: position, text and the color of the cell under it.
    pub fn cell_label_marks_for_axes(
        &self,
        axes_index: usize,
    ) -> Vec<(glam::Vec3, String, glam::Vec4)> {
        let mut out = Vec::new();
        for (plot_idx, plot) in self.plots.iter().enumerate() {
            if *self.plot_axes_indices.get(plot_idx).unwrap_or(&0) != axes_index {
                continue;
            }
            if let PlotElement::Surface(surface) = plot {
                if surface.visible {
                    out.extend(surface.cell_label_marks());
                }
            }
        }
        out
    }

    /// Assign labels to visible plots in order
    pub fn set_labels(&mut self, labels: &[String]) {
        self.set_labels_for_axes(self.active_axes_index, labels);
    }

    pub fn set_labels_for_axes(&mut self, axes_index: usize, labels: &[String]) {
        if let Some(meta) = self.axes_metadata.get_mut(axes_index) {
            meta.legend_order.clear();
        }
        let mut idx = 0usize;
        for (plot_idx, plot) in self.plots.iter_mut().enumerate() {
            let plot_axes = *self.plot_axes_indices.get(plot_idx).unwrap_or(&0);
            if plot_axes != axes_index {
                continue;
            }
            // Objects hidden from the legend (HandleVisibility 'off') take no label, as in MATLAB.
            if !plot.is_visible() || plot.is_hidden_from_legend() {
                continue;
            }
            if idx >= labels.len() {
                // MATLAB: with fewer labels than objects the legend lists the first N
                // objects only, so later objects already in the axes leave the legend.
                if !matches!(plot, PlotElement::Pie(_)) {
                    plot.set_label(None);
                }
                continue;
            }
            match plot {
                PlotElement::Pie(pie) => {
                    let remaining = &labels[idx..];
                    // Legend names go in the legend, as in MATLAB; slices keep their text.
                    if remaining.len() >= pie.values.len() {
                        pie.set_legend_labels(remaining[..pie.values.len()].to_vec());
                        idx += pie.values.len();
                    } else {
                        pie.set_legend_labels(remaining.to_vec());
                        idx = labels.len();
                    }
                }
                _ => {
                    plot.set_label(Some(labels[idx].clone()));
                    idx += 1;
                }
            }
        }
        self.dirty = true;
    }

    /// `legend(subset, labels)`: label the plots at `subset` (figure plot
    /// indices) in order. Every other plot in the axes leaves the legend,
    /// as in MATLAB.
    pub fn set_labels_for_axes_subset(
        &mut self,
        axes_index: usize,
        subset: &[usize],
        labels: &[String],
    ) {
        for (plot_idx, plot) in self.plots.iter_mut().enumerate() {
            if *self.plot_axes_indices.get(plot_idx).unwrap_or(&0) != axes_index {
                continue;
            }
            let label = subset
                .iter()
                .position(|&index| index == plot_idx)
                .and_then(|position| labels.get(position))
                .cloned();
            match plot {
                PlotElement::Pie(pie) => pie.set_legend_labels(label.into_iter().collect()),
                _ => plot.set_label(label),
            }
        }
        // MATLAB lists the entries in subset order.
        self.ensure_axes_metadata_capacity(axes_index + 1);
        let in_axes = |plot: &usize| self.plot_axes_indices.get(*plot) == Some(&axes_index);
        let mut order: Vec<usize> = Vec::with_capacity(subset.len());
        for plot in subset.iter().copied().filter(in_axes) {
            if !order.contains(&plot) {
                order.push(plot);
            }
        }
        self.axes_metadata[axes_index].legend_order = order;
        self.dirty = true;
    }

    /// Applies `remap` (old plot index to new, or `None` when removed) to every axes'
    /// legend order.
    fn remap_plot_indices(&mut self, remap: impl Fn(usize) -> Option<usize>) {
        for meta in &mut self.axes_metadata {
            if let Some(other) = &mut meta.alternate_y {
                other.remap(&remap);
            }
            meta.legend_order.retain_mut(|plot| match remap(*plot) {
                Some(destination) => {
                    *plot = destination;
                    true
                }
                None => false,
            });
        }
    }

    /// Get figure statistics
    pub fn statistics(&self) -> FigureStatistics {
        let plot_counts = self.plots.iter().fold(HashMap::new(), |mut acc, plot| {
            let plot_type = plot.plot_type();
            *acc.entry(plot_type).or_insert(0) += 1;
            acc
        });

        let total_memory: usize = self
            .plots
            .iter()
            .map(|plot| plot.estimated_memory_usage())
            .sum();

        let visible_count = self.plots.iter().filter(|plot| plot.is_visible()).count();

        FigureStatistics {
            total_plots: self.plots.len(),
            visible_plots: visible_count,
            plot_type_counts: plot_counts,
            total_memory_usage: total_memory,
            has_legend: self.legend_is_visible() && !self.legend_entries().is_empty(),
        }
    }

    /// If the figure contains a bar/barh plot, return its categorical axis labels.
    /// Returns (is_x_axis, labels) where is_x_axis=true means X is categorical (vertical bars),
    /// false means Y is categorical (horizontal bars).
    pub fn categorical_axis_labels(&self) -> Option<(bool, Vec<String>)> {
        for plot in &self.plots {
            if let PlotElement::Bar(b) = plot {
                if b.histogram_bin_edges().is_some() || b.positions().is_some() {
                    continue;
                }
                let is_x = matches!(b.orientation, crate::plots::bar::Orientation::Vertical);
                return Some((is_x, b.labels.clone()));
            }
        }
        None
    }

    pub fn categorical_axis_labels_for_axes(
        &self,
        axes_index: usize,
    ) -> Option<(bool, Vec<String>)> {
        for (plot_idx, plot) in self.plots.iter().enumerate() {
            let plot_axes = *self.plot_axes_indices.get(plot_idx).unwrap_or(&0);
            if plot_axes != axes_index {
                continue;
            }
            if let PlotElement::Bar(b) = plot {
                if b.histogram_bin_edges().is_some() || b.positions().is_some() {
                    continue;
                }
                let is_x = matches!(b.orientation, crate::plots::bar::Orientation::Vertical);
                return Some((is_x, b.labels.clone()));
            }
        }
        None
    }

    pub fn x_axis_tick_labels_for_axes(&self, axes_index: usize) -> Option<Vec<String>> {
        self.axes_metadata
            .get(axes_index)
            .and_then(|meta| meta.x_tick_labels.as_deref().map(<[String]>::to_vec))
    }

    pub fn y_axis_tick_labels_for_axes(&self, axes_index: usize) -> Option<Vec<String>> {
        self.axes_metadata
            .get(axes_index)
            .and_then(|meta| meta.y_tick_labels.as_deref().map(<[String]>::to_vec))
    }

    pub fn x_axis_tick_format_for_axes(&self, axes_index: usize) -> Option<String> {
        self.axes_metadata
            .get(axes_index)
            .and_then(|meta| meta.x_tick_format.clone())
    }

    pub fn y_axis_tick_format_for_axes(&self, axes_index: usize) -> Option<String> {
        self.axes_metadata
            .get(axes_index)
            .and_then(|meta| meta.y_tick_format.clone())
    }

    pub fn x_axis_tick_label_rotation_for_axes(&self, axes_index: usize) -> Option<f64> {
        self.axes_metadata
            .get(axes_index)
            .and_then(|meta| meta.x_tick_label_rotation)
    }

    pub fn y_axis_tick_label_rotation_for_axes(&self, axes_index: usize) -> Option<f64> {
        self.axes_metadata
            .get(axes_index)
            .and_then(|meta| meta.y_tick_label_rotation)
    }

    pub fn x_axis_ticks_for_axes(&self, axes_index: usize) -> Option<Vec<f64>> {
        self.axes_metadata
            .get(axes_index)
            .and_then(|meta| meta.x_ticks.as_deref().map(<[f64]>::to_vec))
    }

    pub fn y_axis_ticks_for_axes(&self, axes_index: usize) -> Option<Vec<f64>> {
        self.axes_metadata
            .get(axes_index)
            .and_then(|meta| meta.y_ticks.as_deref().map(<[f64]>::to_vec))
    }

    pub fn histogram_axis_edges_for_axes(&self, axes_index: usize) -> Option<(bool, Vec<f64>)> {
        for (plot_idx, plot) in self.plots.iter().enumerate() {
            let plot_axes = *self.plot_axes_indices.get(plot_idx).unwrap_or(&0);
            if plot_axes != axes_index {
                continue;
            }
            if let PlotElement::Bar(b) = plot {
                if let Some(edges) = b.histogram_bin_edges() {
                    let is_x = matches!(b.orientation, crate::plots::bar::Orientation::Vertical);
                    return Some((is_x, edges.to_vec()));
                }
            }
        }
        None
    }
}

impl Default for Figure {
    fn default() -> Self {
        Self::new()
    }
}

fn normalize_reference_range(range: (f64, f64)) -> (f64, f64) {
    let (mut lo, mut hi) = range;
    if !lo.is_finite() || !hi.is_finite() {
        return (0.0, 1.0);
    }
    if hi < lo {
        std::mem::swap(&mut lo, &mut hi);
    }
    if (hi - lo).abs() < f64::EPSILON {
        let pad = lo.abs().max(1.0) * 0.5;
        return (lo - pad, hi + pad);
    }
    (lo, hi)
}

impl PlotElement {
    fn retained_snapshot_bytes(&self) -> Option<usize> {
        let (boxed, payload) = match self {
            Self::Line(plot) => (0, plot.retained_snapshot_bytes()?),
            Self::Scatter(plot) => (0, plot.retained_snapshot_bytes()?),
            Self::Bar(plot) => (0, plot.retained_snapshot_bytes()?),
            Self::ErrorBar(plot) => (
                std::mem::size_of::<ErrorBar>(),
                plot.retained_snapshot_bytes()?,
            ),
            Self::Stairs(plot) => (0, plot.retained_snapshot_bytes()?),
            Self::Stem(plot) => (0, plot.retained_snapshot_bytes()?),
            Self::Area(plot) => (0, plot.retained_snapshot_bytes()?),
            Self::Quiver(plot) => (0, plot.retained_snapshot_bytes()?),
            Self::Pie(plot) => (0, plot.retained_snapshot_bytes()?),
            Self::Surface(plot) => (0, plot.retained_snapshot_bytes()?),
            Self::Mesh(plot) => (
                std::mem::size_of::<MeshPlot>(),
                plot.retained_snapshot_bytes()?,
            ),
            Self::Patch(plot) => (0, plot.retained_snapshot_bytes()?),
            Self::Line3(plot) => (0, plot.retained_snapshot_bytes()?),
            Self::Scatter3(plot) => (0, plot.retained_snapshot_bytes()?),
            Self::Contour(plot) => (0, plot.retained_snapshot_bytes()?),
            Self::ContourFill(plot) => (0, plot.retained_snapshot_bytes()?),
            Self::ReferenceLine(plot) => (0, plot.retained_snapshot_bytes()?),
        };
        boxed.checked_add(payload)
    }

    /// Check if the plot is visible
    pub fn is_visible(&self) -> bool {
        match self {
            PlotElement::Line(plot) => plot.visible,
            PlotElement::Scatter(plot) => plot.visible,
            PlotElement::Bar(plot) => plot.visible,
            PlotElement::ErrorBar(plot) => plot.visible,
            PlotElement::Stairs(plot) => plot.visible,
            PlotElement::Stem(plot) => plot.visible,
            PlotElement::Area(plot) => plot.visible,
            PlotElement::Quiver(plot) => plot.visible,
            PlotElement::Pie(plot) => plot.visible,
            PlotElement::Surface(plot) => plot.visible,
            PlotElement::Mesh(plot) => plot.is_visible(),
            PlotElement::Patch(plot) => plot.is_visible(),
            PlotElement::Line3(plot) => plot.visible,
            PlotElement::Scatter3(plot) => plot.visible,
            PlotElement::Contour(plot) => plot.visible,
            PlotElement::ContourFill(plot) => plot.visible,
            PlotElement::ReferenceLine(plot) => {
                plot.visible
                    && plot
                        .region
                        .is_none_or(|r| !r.bounds.iter().any(|v| v.is_nan()))
            }
        }
    }

    /// Get the plot's label
    pub fn label(&self) -> Option<String> {
        match self {
            PlotElement::Line(plot) => plot.label.clone(),
            PlotElement::Scatter(plot) => plot.label.clone(),
            PlotElement::Bar(plot) => plot.label.clone(),
            PlotElement::ErrorBar(plot) => plot.label.clone(),
            PlotElement::Stairs(plot) => plot.label.clone(),
            PlotElement::Stem(plot) => plot.label.clone(),
            PlotElement::Area(plot) => plot.label.clone(),
            PlotElement::Quiver(plot) => plot.label.clone(),
            PlotElement::Pie(plot) => plot.label.clone(),
            PlotElement::Surface(plot) => plot.label.clone(),
            PlotElement::Mesh(plot) => plot.label().map(str::to_string),
            PlotElement::Patch(plot) => plot.label().map(str::to_string),
            PlotElement::Line3(plot) => plot.label.clone(),
            PlotElement::Scatter3(plot) => plot.label.clone(),
            PlotElement::Contour(plot) => plot.label.clone(),
            PlotElement::ContourFill(plot) => plot.label.clone(),
            PlotElement::ReferenceLine(plot) => plot.label_for_legend(),
        }
    }

    fn legend_marker(&self) -> Option<LegendMarker> {
        match self {
            PlotElement::Line(plot) => plot.marker.as_ref().map(|m| LegendMarker {
                kind: m.kind,
                face_color: m.face_color,
                edge_color: m.edge_color,
                filled: m.filled,
            }),
            _ => None,
        }
    }

    /// The dash pattern a line-like series' legend swatch repeats.
    fn legend_line_style(&self) -> crate::plots::line::LineStyle {
        match self {
            PlotElement::Line(plot) => plot.line_style,
            PlotElement::Line3(plot) => plot.line_style,
            PlotElement::ReferenceLine(plot) => plot.line_style,
            _ => crate::plots::line::LineStyle::Solid,
        }
    }

    fn legend_line_visible(&self) -> bool {
        !matches!(self, PlotElement::Line(plot) if plot.line_style == crate::plots::line::LineStyle::None)
    }

    fn is_hidden_from_legend(&self) -> bool {
        matches!(
            self,
            PlotElement::Line(plot) if plot.handle_visibility.eq_ignore_ascii_case("off")
        )
    }

    /// Mutate label
    pub fn set_label(&mut self, label: Option<String>) {
        match self {
            PlotElement::Line(plot) => plot.label = label,
            PlotElement::Scatter(plot) => plot.label = label,
            PlotElement::Bar(plot) => plot.label = label,
            PlotElement::ErrorBar(plot) => plot.label = label,
            PlotElement::Stairs(plot) => plot.label = label,
            PlotElement::Stem(plot) => plot.label = label,
            PlotElement::Area(plot) => plot.label = label,
            PlotElement::Quiver(plot) => plot.label = label,
            PlotElement::Pie(plot) => plot.label = label,
            PlotElement::Surface(plot) => plot.label = label,
            PlotElement::Mesh(plot) => plot.set_label(label),
            PlotElement::Patch(plot) => plot.set_label(label),
            PlotElement::Line3(plot) => plot.label = label,
            PlotElement::Scatter3(plot) => plot.label = label,
            PlotElement::Contour(plot) => plot.label = label,
            PlotElement::ContourFill(plot) => plot.label = label,
            PlotElement::ReferenceLine(plot) => plot.label = label,
        }
    }

    /// Get the plot's primary color
    pub fn color(&self) -> Vec4 {
        match self {
            PlotElement::Line(plot) => plot.color,
            PlotElement::Scatter(plot) => plot.color,
            PlotElement::Bar(plot) => plot.color,
            PlotElement::ErrorBar(plot) => plot.color,
            PlotElement::Stairs(plot) => plot.color,
            PlotElement::Stem(plot) => plot.color,
            PlotElement::Area(plot) => plot.color,
            PlotElement::Quiver(plot) => plot.color,
            PlotElement::Pie(_plot) => Vec4::new(1.0, 1.0, 1.0, 1.0),
            PlotElement::Surface(_plot) => Vec4::new(1.0, 1.0, 1.0, 1.0),
            PlotElement::Mesh(plot) => plot.effective_face_color(),
            PlotElement::Patch(plot) => plot.effective_face_color(),
            PlotElement::Line3(plot) => plot.color,
            PlotElement::Scatter3(plot) => plot.colors.first().copied().unwrap_or(Vec4::ONE),
            PlotElement::Contour(plot) => plot.legend_color(),
            PlotElement::ContourFill(_plot) => Vec4::new(0.9, 0.9, 0.9, 1.0),
            PlotElement::ReferenceLine(plot) => plot.color,
        }
    }

    /// Get the plot type
    pub fn plot_type(&self) -> PlotType {
        match self {
            PlotElement::Line(_) => PlotType::Line,
            PlotElement::Scatter(_) => PlotType::Scatter,
            PlotElement::Bar(_) => PlotType::Bar,
            PlotElement::ErrorBar(_) => PlotType::ErrorBar,
            PlotElement::Stairs(_) => PlotType::Stairs,
            PlotElement::Stem(_) => PlotType::Stem,
            PlotElement::Area(_) => PlotType::Area,
            PlotElement::Quiver(_) => PlotType::Quiver,
            PlotElement::Pie(_) => PlotType::Pie,
            PlotElement::Surface(_) => PlotType::Surface,
            PlotElement::Mesh(_) => PlotType::Mesh,
            PlotElement::Patch(_) => PlotType::Patch,
            PlotElement::Line3(_) => PlotType::Line3,
            PlotElement::Scatter3(_) => PlotType::Scatter3,
            PlotElement::Contour(_) => PlotType::Contour,
            PlotElement::ContourFill(_) => PlotType::ContourFill,
            PlotElement::ReferenceLine(_) => PlotType::ReferenceLine,
        }
    }

    /// Get the plot's bounds
    pub fn bounds(&mut self) -> BoundingBox {
        match self {
            PlotElement::Line(plot) => plot.bounds(),
            PlotElement::Scatter(plot) => plot.bounds(),
            PlotElement::Bar(plot) => plot.bounds(),
            PlotElement::ErrorBar(plot) => plot.bounds(),
            PlotElement::Stairs(plot) => plot.bounds(),
            PlotElement::Stem(plot) => plot.bounds(),
            PlotElement::Area(plot) => plot.bounds(),
            PlotElement::Quiver(plot) => plot.bounds(),
            PlotElement::Pie(plot) => plot.bounds(),
            PlotElement::Surface(plot) => plot.bounds(),
            PlotElement::Mesh(plot) => plot.bounds(),
            PlotElement::Patch(plot) => plot.bounds(),
            PlotElement::Line3(plot) => plot.bounds(),
            PlotElement::Scatter3(plot) => plot.bounds(),
            PlotElement::Contour(plot) => plot.bounds(),
            PlotElement::ContourFill(plot) => plot.bounds(),
            PlotElement::ReferenceLine(plot) => plot.coordinate_bounds(),
        }
    }

    /// Generate render data for this plot
    pub fn render_data(&mut self) -> RenderData {
        match self {
            PlotElement::Line(plot) => plot.render_data(),
            PlotElement::Scatter(plot) => plot.render_data(),
            PlotElement::Bar(plot) => plot.render_data(),
            PlotElement::ErrorBar(plot) => plot.render_data(),
            PlotElement::Stairs(plot) => plot.render_data(),
            PlotElement::Stem(plot) => plot.render_data(),
            PlotElement::Area(plot) => plot.render_data(),
            PlotElement::Quiver(plot) => plot.render_data(),
            PlotElement::Pie(plot) => plot.render_data(),
            PlotElement::Surface(plot) => plot.render_data(),
            PlotElement::Mesh(plot) => plot.render_data(),
            PlotElement::Patch(plot) => plot.render_data(),
            PlotElement::Line3(plot) => plot.render_data(),
            PlotElement::Scatter3(plot) => plot.render_data(),
            PlotElement::Contour(plot) => plot.render_data(),
            PlotElement::ContourFill(plot) => plot.render_data(),
            PlotElement::ReferenceLine(plot) => {
                plot.render_data_with_range((0.0, 1.0), (0.0, 1.0), None, (false, false))
            }
        }
    }

    /// Estimate memory usage
    pub fn estimated_memory_usage(&self) -> usize {
        match self {
            PlotElement::Line(plot) => plot.estimated_memory_usage(),
            PlotElement::Scatter(plot) => plot.estimated_memory_usage(),
            PlotElement::Bar(plot) => plot.estimated_memory_usage(),
            PlotElement::ErrorBar(plot) => plot.estimated_memory_usage(),
            PlotElement::Stairs(plot) => plot.estimated_memory_usage(),
            PlotElement::Stem(plot) => plot.estimated_memory_usage(),
            PlotElement::Area(plot) => plot.estimated_memory_usage(),
            PlotElement::Quiver(plot) => plot.estimated_memory_usage(),
            PlotElement::Pie(plot) => plot.estimated_memory_usage(),
            PlotElement::Surface(_plot) => 0,
            PlotElement::Mesh(plot) => plot.estimated_memory_usage(),
            PlotElement::Patch(plot) => plot.estimated_memory_usage(),
            PlotElement::Line3(plot) => plot.estimated_memory_usage(),
            PlotElement::Scatter3(plot) => plot.estimated_memory_usage(),
            PlotElement::Contour(plot) => plot.estimated_memory_usage(),
            PlotElement::ContourFill(plot) => plot.estimated_memory_usage(),
            PlotElement::ReferenceLine(plot) => plot.estimated_memory_usage(),
        }
    }
}

/// Figure statistics for debugging and optimization
#[derive(Debug)]
pub struct FigureStatistics {
    pub total_plots: usize,
    pub visible_plots: usize,
    pub plot_type_counts: HashMap<PlotType, usize>,
    pub total_memory_usage: usize,
    pub has_legend: bool,
}

/// MATLAB-compatible figure creation utilities
pub mod matlab_compat {
    use super::*;
    use crate::plots::{LinePlot, ScatterPlot};

    /// Create a new figure (equivalent to MATLAB's `figure`)
    pub fn figure() -> Figure {
        Figure::new()
    }

    /// Create a figure with a title
    pub fn figure_with_title<S: Into<String>>(title: S) -> Figure {
        Figure::new().with_title(title)
    }

    /// Add multiple line plots to a figure (`hold on` behavior)
    pub fn plot_multiple_lines(
        figure: &mut Figure,
        data_sets: Vec<(Vec<f64>, Vec<f64>, Option<String>)>,
    ) -> Result<Vec<usize>, String> {
        let mut indices = Vec::new();

        for (i, (x, y, label)) in data_sets.into_iter().enumerate() {
            let mut line = LinePlot::new(x, y)?;

            // Automatic color cycling (similar to MATLAB)
            let colors = [
                Vec4::new(0.0, 0.4470, 0.7410, 1.0),    // Blue
                Vec4::new(0.8500, 0.3250, 0.0980, 1.0), // Orange
                Vec4::new(0.9290, 0.6940, 0.1250, 1.0), // Yellow
                Vec4::new(0.4940, 0.1840, 0.5560, 1.0), // Purple
                Vec4::new(0.4660, 0.6740, 0.1880, 1.0), // Green
                Vec4::new(std::f64::consts::LOG10_2 as f32, 0.7450, 0.9330, 1.0), // Cyan
                Vec4::new(0.6350, 0.0780, 0.1840, 1.0), // Red
            ];
            let color = colors[i % colors.len()];
            line.set_color(color);

            if let Some(label) = label {
                line = line.with_label(label);
            }

            indices.push(figure.add_line_plot(line));
        }

        Ok(indices)
    }

    /// Add multiple scatter plots to a figure
    pub fn scatter_multiple(
        figure: &mut Figure,
        data_sets: Vec<(Vec<f64>, Vec<f64>, Option<String>)>,
    ) -> Result<Vec<usize>, String> {
        let mut indices = Vec::new();

        for (i, (x, y, label)) in data_sets.into_iter().enumerate() {
            let mut scatter = ScatterPlot::new(x, y)?;

            // Automatic color cycling
            let colors = [
                Vec4::new(1.0, 0.0, 0.0, 1.0), // Red
                Vec4::new(0.0, 1.0, 0.0, 1.0), // Green
                Vec4::new(0.0, 0.0, 1.0, 1.0), // Blue
                Vec4::new(1.0, 1.0, 0.0, 1.0), // Yellow
                Vec4::new(1.0, 0.0, 1.0, 1.0), // Magenta
                Vec4::new(0.0, 1.0, 1.0, 1.0), // Cyan
                Vec4::new(0.5, 0.5, 0.5, 1.0), // Gray
            ];
            let color = colors[i % colors.len()];
            scatter.set_color(color);

            if let Some(label) = label {
                scatter = scatter.with_label(label);
            }

            indices.push(figure.add_scatter_plot(scatter));
        }

        Ok(indices)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plots::line::LineStyle;
    use glam::Vec3;

    #[test]
    fn ordinary_figure_with_only_app_controls_shows_no_axes_until_plotted() {
        use crate::plots::app_control::{AppControlFrame, AppControlKind};
        let mut figure = Figure::new();
        assert!(figure.draws_default_plot_area());
        figure
            .replace_app_control_frames(vec![AppControlFrame::defaults(
                0,
                AppControlKind::PushButton,
            )])
            .unwrap();
        assert!(!figure.draws_default_plot_area());
        let mut titled = figure.clone();
        titled.set_axes_title(0, "Readings");
        assert!(titled.draws_default_plot_area());
        figure.add_line_plot(LinePlot::new(vec![0., 1.], vec![1., 2.]).unwrap());
        assert!(figure.draws_default_plot_area());
    }

    #[test]
    fn axes_clear_preflight_rejection_preserves_scene_and_prepares_exact_remaps() {
        let mut figure = Figure::new();
        figure.set_subplot_grid(1, 2);
        figure.add_line_plot_on_axes(LinePlot::new(vec![0., 1.], vec![1., 2.]).unwrap(), 0);
        let mut hidden = LinePlot::new(vec![0., 1.], vec![3., 4.]).unwrap();
        hidden.handle_visibility = "off".into();
        figure.add_line_plot_on_axes(hidden, 0);
        figure.add_line_plot_on_axes(LinePlot::new(vec![0., 1.], vec![5., 6.]).unwrap(), 1);
        for text in ["first", "retained", "last"] {
            figure.add_axes_text_annotation(0, Vec3::ZERO, text, TextStyle::default());
        }
        figure.add_axes_text_annotation(1, Vec3::ZERO, "other axes", TextStyle::default());
        figure.dirty = false;
        let result = figure.clear_axes_children_with_preflight(
            &[0],
            false,
            |_, index| index == 1,
            |mapping| {
                assert_eq!(mapping.plots, vec![None, Some(0), Some(1)]);
                assert_eq!(mapping.retained_annotations.get(&(0, 1)), Some(&0));
                assert_eq!(mapping.retained_annotations.len(), 1);
                Err::<(), _>("child preparation refused")
            },
        );
        assert!(matches!(result, Err("child preparation refused")));
        assert_eq!(figure.len(), 3);
        assert_eq!(figure.plot_axes_indices, vec![0, 0, 1]);
        assert_eq!(figure.axes_metadata[0].world_text_annotations.len(), 3);
        assert_eq!(
            figure.axes_metadata[0].world_text_annotations[0].text,
            "first"
        );
        assert_eq!(
            figure.axes_metadata[0].world_text_annotations[2].text,
            "last"
        );
        assert_eq!(
            figure.axes_metadata[1].world_text_annotations[0].text,
            "other axes"
        );
        assert!(!figure.dirty);

        let (mapping, prepared) = figure
            .clear_axes_children_with_preflight(
                &[0],
                false,
                |_, index| index == 1,
                |mapping| Ok::<_, std::convert::Infallible>(mapping.plots.clone()),
            )
            .unwrap();
        assert_eq!(prepared, mapping.plots);
        assert_eq!(mapping.plots, vec![None, Some(0), Some(1)]);
        assert_eq!(figure.len(), 2);
        assert_eq!(figure.plot_axes_indices, vec![0, 1]);
        assert_eq!(figure.axes_metadata[0].world_text_annotations.len(), 1);
        assert_eq!(
            figure.axes_metadata[0].world_text_annotations[0].text,
            "retained"
        );
        assert_eq!(
            figure.axes_metadata[1].world_text_annotations[0].text,
            "other axes"
        );
        assert!(figure.dirty);
    }

    #[test]
    fn axes_clear_preflight_preserves_repeated_target_callback_order() {
        let mut figure = Figure::new();
        for text in ["a", "b", "c", "d"] {
            figure.add_axes_text_annotation(0, Vec3::ZERO, text, TextStyle::default());
        }
        let calls = std::cell::RefCell::new(Vec::new());
        let mapping = figure.clear_axes_children(&[0, 0], true, |axes, index| {
            calls.borrow_mut().push((axes, index));
            index % 2 == 1
        });
        assert_eq!(
            *calls.borrow(),
            vec![(0, 0), (0, 1), (0, 2), (0, 3), (0, 0), (0, 1)]
        );
        assert_eq!(figure.axes_metadata[0].world_text_annotations.len(), 1);
        assert_eq!(figure.axes_metadata[0].world_text_annotations[0].text, "d");
        assert_eq!(mapping.retained_annotations.get(&(0, 1)), Some(&0));
        assert_eq!(mapping.retained_annotations.get(&(0, 3)), Some(&1));
    }

    #[test]
    fn plot_collection_reservation_preserves_scene_and_survives_axes_clear() {
        let mut figure = Figure::new();
        figure.add_line_plot(LinePlot::new(vec![0., 1.], vec![2., 3.]).unwrap());
        figure.dirty = false;
        assert!(figure.try_reserve_plot_elements(usize::MAX).is_err());
        assert_eq!(figure.len(), 1);
        assert_eq!(figure.plot_axes_indices, vec![0]);
        assert!(!figure.dirty);
        figure.try_reserve_plot_elements(3).unwrap();
        let capacity = (figure.plots.capacity(), figure.plot_axes_indices.capacity());
        assert!(capacity.0 >= 4 && capacity.1 >= 4);
        assert!(!figure.dirty);
        figure.clear_axes_children(&[0], true, |_, _| false);
        for y in 0..3 {
            figure.add_line_plot(LinePlot::new(vec![0., 1.], vec![y as f64; 2]).unwrap());
        }
        assert_eq!(
            (figure.plots.capacity(), figure.plot_axes_indices.capacity()),
            capacity
        );
        assert_eq!(figure.plot_axes_indices, vec![0, 0, 0]);
    }

    #[test]
    fn test_figure_creation() {
        let figure = Figure::new();

        assert_eq!(figure.len(), 0);
        assert!(figure.is_empty());
        assert!(!figure.legend_enabled);
        assert!(!figure.axes_metadata(0).unwrap().legend_enabled);
        assert!(figure.grid_enabled);
    }

    #[test]
    fn test_figure_styling() {
        let figure = Figure::new()
            .with_title("Test Figure")
            .with_sg_title("Overview")
            .with_labels("X Axis", "Y Axis")
            .with_legend(false)
            .with_grid(false);

        assert_eq!(figure.title, Some("Test Figure".to_string()));
        assert_eq!(figure.sg_title, Some("Overview".to_string()));
        assert_eq!(figure.x_label, Some("X Axis".to_string()));
        assert_eq!(figure.y_label, Some("Y Axis".to_string()));
        assert!(!figure.legend_enabled);
        assert!(!figure.grid_enabled);
    }

    #[test]
    fn test_window_title_follows_name_and_number_title() {
        let mut figure = Figure::new();
        assert_eq!(figure.window_title(Some(7)), "Figure 7");

        figure.set_name("demo");
        assert_eq!(figure.window_title(Some(7)), "Figure 7: demo");

        figure.set_number_title(false);
        assert_eq!(figure.window_title(Some(7)), "demo");

        figure.set_name("   ");
        assert_eq!(figure.window_title(Some(7)), "RunMat Plot");
    }

    #[test]
    fn test_has_any_titles_tracks_super_and_axes_titles() {
        let mut figure = Figure::new();
        assert!(!figure.has_any_titles());

        figure.set_sg_title("Summary");
        assert!(figure.has_any_titles());

        figure.clear_sg_title();
        assert!(!figure.has_any_titles());

        figure.set_axes_title(0, "Panel");
        assert!(figure.has_any_titles());
    }

    #[test]
    fn line_axes_autoscale_to_enclosing_ticks_so_a_flat_top_trace_clears_the_border() {
        // A Bode magnitude: a source flat at -66 dB over a filter that falls to -123 dB.
        let mut figure = Figure::new();
        figure.add_line_plot(LinePlot::new(vec![1.0, 2.0], vec![-66.0, -66.0]).unwrap());
        figure.add_line_plot(LinePlot::new(vec![1.0, 2.0], vec![-67.0, -123.0]).unwrap());
        let (x, y) = figure.auto_axes_bounds_2d(0, (1.0, 2.0), (-123.0, -66.0));
        assert_eq!(x, (1.0, 2.0));
        assert_eq!(y, (-140.0, -60.0));

        // Explicit limits and a fixed aspect keep the data extent.
        let mut limited = figure.clone();
        limited.set_axes_limits(0, None, Some((-130.0, -66.0)));
        assert_eq!(
            limited
                .auto_axes_bounds_2d(0, (1.0, 2.0), (-123.0, -66.0))
                .1,
            (-123.0, -66.0)
        );
        let mut equal = figure.clone();
        equal.set_axis_equal(true);
        assert_eq!(
            equal.auto_axes_bounds_2d(0, (1.0, 2.0), (-123.0, -66.0)).1,
            (-123.0, -66.0)
        );
    }

    #[test]
    fn a_flat_line_autoscales_to_a_padded_range_around_its_value() {
        // A steady speed: 660 everywhere draws mid-axes on whole ticks, not on an empty range.
        let mut figure = Figure::new();
        figure.add_line_plot(LinePlot::new(vec![0.0, 2.0], vec![660.0, 660.0]).unwrap());
        let (x, y) = figure.auto_axes_bounds_2d(0, (0.0, 2.0), (660.0, 660.0));
        assert_eq!(x, (0.0, 2.0));
        assert_eq!(y, (620.0, 700.0));

        // Zero gets a range of its own.
        let mut zero = Figure::new();
        zero.add_line_plot(LinePlot::new(vec![0.0, 2.0], vec![0.0, 0.0]).unwrap());
        let (_, y) = zero.auto_axes_bounds_2d(0, (0.0, 2.0), (0.0, 0.0));
        assert!(y.0 < 0.0 && y.1 > 0.0, "{y:?}");

        // Explicit limits still win.
        let mut limited = figure.clone();
        limited.set_axes_limits(0, None, Some((0.0, 1000.0)));
        assert_eq!(
            limited.auto_axes_bounds_2d(0, (0.0, 2.0), (660.0, 660.0)).1,
            (660.0, 660.0)
        );
    }

    #[test]
    fn test_multiple_line_plots() {
        let mut figure = Figure::new();

        // Add first line plot
        let line1 = LinePlot::new(vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 4.0])
            .unwrap()
            .with_label("Quadratic");
        let index1 = figure.add_line_plot(line1);

        // Add second line plot
        let line2 = LinePlot::new(vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 2.0])
            .unwrap()
            .with_style(Vec4::new(1.0, 0.0, 0.0, 1.0), 2.0, LineStyle::Dashed)
            .with_label("Linear");
        let index2 = figure.add_line_plot(line2);

        assert_eq!(figure.len(), 2);
        assert_eq!(index1, 0);
        assert_eq!(index2, 1);

        // Test legend entries
        let legend = figure.legend_entries();
        assert_eq!(legend.len(), 2);
        assert_eq!(legend[0].label, "Quadratic");
        assert_eq!(legend[1].label, "Linear");
    }

    #[test]
    fn test_mixed_plot_types() {
        let mut figure = Figure::new();

        // Add different plot types
        let line = LinePlot::new(vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 3.0])
            .unwrap()
            .with_label("Line");
        figure.add_line_plot(line);

        let scatter = ScatterPlot::new(vec![0.5, 1.5, 2.5], vec![1.5, 2.5, 3.5])
            .unwrap()
            .with_label("Scatter");
        figure.add_scatter_plot(scatter);

        let bar = BarChart::new(vec!["A".to_string(), "B".to_string()], vec![2.0, 4.0])
            .unwrap()
            .with_label("Bar");
        figure.add_bar_chart(bar);

        assert_eq!(figure.len(), 3);

        // Test render data generation
        let render_data = figure.render_data();
        assert_eq!(render_data.len(), 3);

        // Test statistics
        let stats = figure.statistics();
        assert_eq!(stats.total_plots, 3);
        assert_eq!(stats.visible_plots, 3);
        // Labels alone do not show a legend, as in MATLAB; `legend` turns it on.
        assert!(!stats.has_legend);
        figure.legend_enabled = true;
        assert!(figure.statistics().has_legend);
    }

    #[test]
    fn test_plot_visibility() {
        let mut figure = Figure::new();

        let mut line = LinePlot::new(vec![0.0, 1.0], vec![0.0, 1.0]).unwrap();
        line.set_visible(false); // Hide this plot
        figure.add_line_plot(line);

        let scatter = ScatterPlot::new(vec![0.0, 1.0], vec![1.0, 2.0]).unwrap();
        figure.add_scatter_plot(scatter);

        // Only one plot should be visible
        let render_data = figure.render_data();
        assert_eq!(render_data.len(), 1);

        let stats = figure.statistics();
        assert_eq!(stats.total_plots, 2);
        assert_eq!(stats.visible_plots, 1);
    }

    #[test]
    fn test_bounds_computation() {
        let mut figure = Figure::new();

        // Add plots with different ranges
        let line = LinePlot::new(vec![-1.0, 0.0, 1.0], vec![-2.0, 0.0, 2.0]).unwrap();
        figure.add_line_plot(line);

        let scatter = ScatterPlot::new(vec![2.0, 3.0, 4.0], vec![1.0, 3.0, 5.0]).unwrap();
        figure.add_scatter_plot(scatter);

        let bounds = figure.bounds();

        // Bounds should encompass all plots
        assert!(bounds.min.x <= -1.0);
        assert!(bounds.max.x >= 4.0);
        assert!(bounds.min.y <= -2.0);
        assert!(bounds.max.y >= 5.0);
    }

    #[test]
    fn test_reference_line_only_bounds_use_default_span() {
        let mut vertical_figure = Figure::new();
        vertical_figure.add_reference_line_on_axes(
            ReferenceLine::new(ReferenceLineOrientation::Vertical, 2.0).unwrap(),
            0,
        );
        let vertical_bounds = vertical_figure.bounds();
        assert_eq!(vertical_bounds.min.x, 1.5);
        assert_eq!(vertical_bounds.max.x, 2.5);
        assert_eq!(vertical_bounds.min.y, 0.0);
        assert_eq!(vertical_bounds.max.y, 1.0);

        let mut horizontal_figure = Figure::new();
        horizontal_figure.add_reference_line_on_axes(
            ReferenceLine::new(ReferenceLineOrientation::Horizontal, 3.0).unwrap(),
            0,
        );
        let horizontal_bounds = horizontal_figure.bounds();
        assert_eq!(horizontal_bounds.min.x, 0.0);
        assert_eq!(horizontal_bounds.max.x, 1.0);
        assert_eq!(horizontal_bounds.min.y, 2.5);
        assert_eq!(horizontal_bounds.max.y, 3.5);
    }

    #[test]
    fn test_reference_line_render_data_prefers_figure_limits() {
        let mut horizontal_figure = Figure::new().with_limits((-2.0, 8.0), (-10.0, 10.0));
        horizontal_figure.axes_metadata[0].x_limits = Some((0.0, 1.0));
        horizontal_figure.add_reference_line_on_axes(
            ReferenceLine::new(ReferenceLineOrientation::Horizontal, 3.0).unwrap(),
            0,
        );
        let horizontal_bounds = horizontal_figure.render_data()[0].bounds.unwrap();
        assert_eq!(horizontal_bounds.min.x, -2.0);
        assert_eq!(horizontal_bounds.max.x, 8.0);
        assert_eq!(horizontal_bounds.min.y, 3.0);
        assert_eq!(horizontal_bounds.max.y, 3.0);

        let mut vertical_figure = Figure::new().with_limits((-2.0, 8.0), (-10.0, 10.0));
        vertical_figure.axes_metadata[0].y_limits = Some((0.0, 1.0));
        vertical_figure.add_reference_line_on_axes(
            ReferenceLine::new(ReferenceLineOrientation::Vertical, 4.0).unwrap(),
            0,
        );
        let vertical_bounds = vertical_figure.render_data()[0].bounds.unwrap();
        assert_eq!(vertical_bounds.min.x, 4.0);
        assert_eq!(vertical_bounds.max.x, 4.0);
        assert_eq!(vertical_bounds.min.y, -10.0);
        assert_eq!(vertical_bounds.max.y, 10.0);
    }

    #[test]
    fn test_matlab_compat_multiple_lines() {
        use super::matlab_compat::*;

        let mut figure = figure_with_title("Multiple Lines Test");

        let data_sets = vec![
            (
                vec![0.0, 1.0, 2.0],
                vec![0.0, 1.0, 4.0],
                Some("Quadratic".to_string()),
            ),
            (
                vec![0.0, 1.0, 2.0],
                vec![0.0, 1.0, 2.0],
                Some("Linear".to_string()),
            ),
            (
                vec![0.0, 1.0, 2.0],
                vec![1.0, 1.0, 1.0],
                Some("Constant".to_string()),
            ),
        ];

        let indices = plot_multiple_lines(&mut figure, data_sets).unwrap();

        assert_eq!(indices.len(), 3);
        assert_eq!(figure.len(), 3);

        // Each plot should have different colors
        let legend = figure.legend_entries();
        assert_eq!(legend.len(), 3);
        assert_ne!(legend[0].color, legend[1].color);
        assert_ne!(legend[1].color, legend[2].color);
    }

    #[test]
    fn axes_metadata_and_labels_are_isolated_per_subplot() {
        let mut figure = Figure::new();
        figure.set_subplot_grid(1, 2);
        figure.set_axes_title(0, "Left Title");
        figure.set_axes_xlabel(0, "Left X");
        figure.set_axes_ylabel(0, "Left Y");
        figure.set_axes_title(1, "Right Title");
        figure.set_axes_style(
            1,
            TextStyle {
                font_size: Some(14.0),
                ..Default::default()
            },
        );
        figure.set_axes_legend_enabled(0, false);
        figure.set_axes_legend_style(
            1,
            LegendStyle {
                location: Some("southwest".into()),
                ..Default::default()
            },
        );

        assert_eq!(
            figure.axes_metadata(0).and_then(|m| m.title.as_deref()),
            Some("Left Title")
        );
        assert_eq!(
            figure.axes_metadata(1).and_then(|m| m.title.as_deref()),
            Some("Right Title")
        );
        assert_eq!(
            figure.axes_metadata(0).and_then(|m| m.x_label.as_deref()),
            Some("Left X")
        );
        assert_eq!(
            figure.axes_metadata(0).and_then(|m| m.y_label.as_deref()),
            Some("Left Y")
        );
        assert!(!figure.axes_metadata(0).unwrap().legend_enabled);
        assert_eq!(
            figure
                .axes_metadata(1)
                .unwrap()
                .legend_style
                .location
                .as_deref(),
            Some("southwest")
        );
        assert_eq!(figure.axes_metadata(0).unwrap().axes_style.font_size, None);
        assert_eq!(
            figure.axes_metadata(1).unwrap().axes_style.font_size,
            Some(14.0)
        );
    }

    #[test]
    fn legend_entry_carries_marker_and_omits_line_for_marker_only_series() {
        let mut figure = Figure::new();
        let mut plot = LinePlot::new(vec![2.0], vec![6.0])
            .unwrap()
            .with_label("optimum");
        plot.line_style = crate::plots::line::LineStyle::None;
        plot.marker = Some(crate::plots::line::LineMarkerAppearance {
            kind: crate::plots::scatter::MarkerStyle::Circle,
            size: 10.0,
            edge_color: Vec4::new(1.0, 0.0, 0.0, 1.0),
            face_color: Vec4::new(1.0, 0.0, 0.0, 1.0),
            filled: true,
        });
        figure.add_line_plot(plot);
        let entry = &figure.legend_entries()[0];
        assert!(!entry.line_visible);
        assert!(entry.marker.as_ref().is_some_and(|m| m.filled));
    }

    #[test]
    fn set_labels_skips_lines_hidden_from_legend() {
        let mut figure = Figure::new();
        figure.add_line_plot(LinePlot::new(vec![0.0, 1.0], vec![1.0, 2.0]).unwrap());
        let mut hidden = LinePlot::new(vec![0.0, 1.0], vec![2.0, 1.0]).unwrap();
        hidden.handle_visibility = "off".to_string();
        figure.add_line_plot(hidden);
        figure.add_line_plot(LinePlot::new(vec![0.0, 1.0], vec![3.0, 4.0]).unwrap());
        figure.set_labels(&["first".into(), "second".into()]);

        let labels: Vec<String> = figure
            .legend_entries()
            .into_iter()
            .map(|e| e.label)
            .collect();
        assert_eq!(labels, vec!["first".to_string(), "second".to_string()]);
    }

    #[test]
    fn fewer_labels_than_objects_lists_the_first_objects_only() {
        let mut figure = Figure::new();
        for (k, label) in ["a", "b", "c", "fit"].iter().enumerate() {
            figure.add_line_plot(
                LinePlot::new(vec![0.0, 1.0], vec![k as f64, 1.0])
                    .unwrap()
                    .with_label(*label),
            );
        }
        figure.set_labels(&["Al".into(), "Ti".into(), "Steel".into()]);
        let labels: Vec<String> = figure
            .legend_entries()
            .into_iter()
            .map(|e| e.label)
            .collect();
        assert_eq!(labels, vec!["Al", "Ti", "Steel"]);
        // An object plotted after the legend call joins it (AutoUpdate).
        figure.add_line_plot(
            LinePlot::new(vec![0.0, 1.0], vec![5.0, 1.0])
                .unwrap()
                .with_label("later"),
        );
        assert_eq!(figure.legend_entries().len(), 4);
    }

    #[test]
    fn subset_labels_name_only_the_listed_objects() {
        let mut figure = Figure::new();
        for k in 0..4 {
            figure.add_line_plot(LinePlot::new(vec![0.0, 1.0], vec![k as f64, 1.0]).unwrap());
        }
        figure.set_labels_for_axes_subset(0, &[2, 0], &["third".into(), "first".into()]);
        let labels = |figure: &Figure| -> Vec<String> {
            figure
                .legend_entries()
                .into_iter()
                .map(|e| e.label)
                .collect()
        };
        // MATLAB lists the entries in subset order.
        assert_eq!(labels(&figure), vec!["third", "first"]);
        let per_axes: Vec<String> = figure
            .legend_entries_for_axes(0)
            .into_iter()
            .map(|e| e.label)
            .collect();
        assert_eq!(per_axes, vec!["third", "first"]);
        // Removing a plot before both keeps the order on the shifted indices.
        figure.remove_plot(1).unwrap();
        assert_eq!(labels(&figure), vec!["third", "first"]);
        assert_eq!(figure.axes_metadata(0).unwrap().legend_order, vec![1, 0]);
        // Removing a listed plot drops it from the order.
        figure.remove_plot(1).unwrap();
        assert_eq!(labels(&figure), vec!["first"]);
        // Labelling every object returns to plot order.
        figure.set_labels_for_axes(0, &["a".into(), "b".into()]);
        assert_eq!(labels(&figure), vec!["a", "b"]);
    }

    #[test]
    fn set_labels_for_axes_only_updates_target_subplot() {
        let mut figure = Figure::new();
        figure.set_subplot_grid(1, 2);
        figure.add_line_plot_on_axes(
            LinePlot::new(vec![0.0, 1.0], vec![1.0, 2.0])
                .unwrap()
                .with_label("L0"),
            0,
        );
        figure.add_line_plot_on_axes(
            LinePlot::new(vec![0.0, 1.0], vec![2.0, 3.0])
                .unwrap()
                .with_label("R0"),
            1,
        );
        figure.set_labels_for_axes(1, &["Right Only".into()]);

        let left_entries = figure.legend_entries_for_axes(0);
        let right_entries = figure.legend_entries_for_axes(1);
        assert_eq!(left_entries[0].label, "L0");
        assert_eq!(right_entries[0].label, "Right Only");
    }

    #[test]
    fn axes_log_modes_are_isolated_per_subplot() {
        let mut figure = Figure::new();
        figure.set_subplot_grid(1, 2);
        figure.set_axes_log_modes(1, true, false);

        assert!(!figure.axes_metadata(0).unwrap().x_log);
        assert!(!figure.axes_metadata(0).unwrap().y_log);
        assert!(figure.axes_metadata(1).unwrap().x_log);
        assert!(!figure.axes_metadata(1).unwrap().y_log);

        figure.set_active_axes_index(1);
        assert!(figure.x_log);
        assert!(!figure.y_log);
    }

    #[test]
    fn z_label_and_view_state_are_isolated_per_subplot() {
        let mut figure = Figure::new();
        figure.set_subplot_grid(1, 2);
        figure.set_axes_zlabel(1, "Height");
        figure.set_axes_limits(1, Some((0., 8.)), Some((0., 4.)));
        figure.set_axes_z_limits(1, Some((-2., 2.)));
        figure.freeze_axes_aspect(1);
        figure.set_axes_view(1, 45.0, 20.0);
        let right = figure.axes_metadata(1).unwrap();
        assert_eq!(right.data_aspect_ratio, [2., 1., 1.]);
        assert_eq!(right.frozen_plot_box, Some([1.; 3]));
        assert!(right.camera_view_angle_manual);
        assert!(!figure.axes_metadata(0).unwrap().camera_view_angle_manual);
        figure.set_axes_axis_equal(1, true);
        figure.freeze_axes_aspect(1);
        assert_eq!(
            figure.axes_metadata(1).unwrap().frozen_plot_box,
            Some([2., 1., 1.])
        );
        figure.set_axes_axis_equal(1, false);
        let right = figure.axes_metadata(1).unwrap();
        assert_eq!(right.frozen_plot_box, None);
        assert_eq!(right.data_aspect_ratio_mode, "auto");
        assert_eq!(right.x_limits, Some((0., 8.)));

        assert_eq!(figure.axes_metadata(0).unwrap().z_label, None);
        assert_eq!(
            figure.axes_metadata(1).unwrap().z_label.as_deref(),
            Some("Height")
        );
        assert_eq!(
            figure.axes_metadata(1).unwrap().view_azimuth_deg,
            Some(45.0)
        );
        assert_eq!(
            figure.axes_metadata(1).unwrap().view_elevation_deg,
            Some(20.0)
        );
    }

    #[test]
    fn axes_view_revision_advances_for_each_explicit_view_update() {
        let mut figure = Figure::new();

        assert_eq!(figure.axes_metadata(0).unwrap().view_revision, 0);

        figure.set_axes_view(0, 45.0, 20.0);
        assert_eq!(figure.axes_metadata(0).unwrap().view_revision, 1);

        figure.set_axes_view(0, 45.0, 20.0);
        assert_eq!(figure.axes_metadata(0).unwrap().view_revision, 2);
    }

    #[test]
    fn pie_legend_entries_are_slice_based() {
        let mut figure = Figure::new();
        let pie = PieChart::new(vec![1.0, 2.0], None)
            .unwrap()
            .with_slice_labels(vec!["A".into(), "B".into()]);
        figure.add_pie_chart(pie);
        let entries = figure.legend_entries_for_axes(0);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].label, "A");
        assert_eq!(entries[1].label, "B");
    }

    #[test]
    fn histogram_bars_do_not_use_categorical_axis_labels() {
        let mut figure = Figure::new();
        let mut bar = BarChart::new(vec!["a".into(), "b".into()], vec![2.0, 3.0]).unwrap();
        bar.set_histogram_bin_edges(vec![0.0, 0.5, 1.0]);
        figure.add_bar_chart(bar);

        assert!(figure.categorical_axis_labels().is_none());
        assert_eq!(
            figure.histogram_axis_edges_for_axes(0),
            Some((true, vec![0.0, 0.5, 1.0]))
        );
    }

    #[test]
    fn plain_bar_charts_keep_categorical_axis_labels() {
        let mut figure = Figure::new();
        let bar = BarChart::new(vec!["A".into(), "B".into()], vec![1.0, 2.0]).unwrap();
        figure.add_bar_chart(bar);

        assert_eq!(
            figure.categorical_axis_labels(),
            Some((true, vec!["A".to_string(), "B".to_string()]))
        );
    }

    #[test]
    fn line3_contributes_to_3d_bounds_and_metadata() {
        let mut figure = Figure::new();
        let line3 = Line3Plot::new(vec![0.0, 1.0], vec![1.0, 2.0], vec![2.0, 4.0])
            .unwrap()
            .with_label("Trajectory");
        figure.add_line3_plot(line3);
        let bounds = figure.bounds();
        assert_eq!(bounds.min.z, 2.0);
        assert_eq!(bounds.max.z, 4.0);
        let entries = figure.legend_entries_for_axes(0);
        assert_eq!(entries[0].plot_type, PlotType::Line3);
    }

    #[test]
    fn hidden_line_removal_off_uses_no_depth_pipeline_for_mesh_edges() {
        let mut figure = Figure::new();
        let mesh = MeshPlot::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 1.0),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap();
        figure.add_mesh_plot(mesh);
        figure.set_axes_hidden_line_removal(0, false);

        let render_data = figure.render_data();
        assert_eq!(render_data.len(), 2);
        assert_eq!(
            render_data[0].pipeline_type,
            crate::core::PipelineType::Triangles
        );
        assert_eq!(
            render_data[1].pipeline_type,
            crate::core::PipelineType::LinesNoDepth
        );
    }

    #[test]
    fn hidden_line_removal_off_uses_no_depth_pipeline_for_wireframe_surfaces() {
        let mut figure = Figure::new();
        let surface = SurfacePlot::new(
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            vec![vec![0.0, 1.0], vec![1.0, 0.0]],
        )
        .unwrap()
        .with_wireframe(true);
        figure.add_surface_plot(surface);
        figure.set_axes_hidden_line_removal(0, false);

        let render_data = figure.render_data();
        assert_eq!(render_data.len(), 1);
        assert_eq!(
            render_data[0].pipeline_type,
            crate::core::PipelineType::LinesNoDepth
        );
    }

    #[test]
    fn stem_render_data_includes_marker_pass() {
        let mut figure = Figure::new();
        figure.add_stem_plot(StemPlot::new(vec![0.0, 1.0], vec![1.0, 2.0]).unwrap());

        let render_data = figure.render_data();
        assert_eq!(render_data.len(), 2);
        assert_eq!(
            render_data[0].pipeline_type,
            crate::core::PipelineType::Lines
        );
        assert_eq!(
            render_data[1].pipeline_type,
            crate::core::PipelineType::Points
        );
    }

    #[test]
    fn errorbar_render_data_includes_marker_pass() {
        let mut figure = Figure::new();
        let mut errorbar = ErrorBar::new_vertical(
            vec![0.0, 1.0],
            vec![1.0, 2.0],
            vec![0.1, 0.2],
            vec![0.1, 0.2],
        )
        .unwrap();
        errorbar.set_marker(Some(crate::plots::line::LineMarkerAppearance {
            kind: crate::plots::scatter::MarkerStyle::Circle,
            size: 6.0,
            edge_color: Vec4::ZERO,
            face_color: Vec4::ONE,
            filled: false,
        }));
        figure.add_errorbar(errorbar);

        let render_data = figure.render_data();
        assert_eq!(render_data.len(), 2);
        assert_eq!(
            render_data[0].pipeline_type,
            crate::core::PipelineType::Lines
        );
        assert_eq!(
            render_data[1].pipeline_type,
            crate::core::PipelineType::Points
        );
    }

    #[test]
    fn subplot_sensitive_axes_state_is_isolated_per_subplot() {
        let mut figure = Figure::new();
        figure.set_subplot_grid(1, 2);
        figure.set_axes_limits(1, Some((1.0, 2.0)), Some((3.0, 4.0)));
        figure.set_axes_z_limits(1, Some((5.0, 6.0)));
        figure.set_axes_grid_directions(1, [true, false, false]);
        assert_eq!(
            figure.axes_metadata(1).unwrap().major_grid_directions(),
            [true, false, false]
        );
        assert_eq!(
            figure.axes_metadata(0).unwrap().major_grid_directions(),
            [true; 3]
        );
        figure.set_axes_grid_enabled(1, false);
        assert_eq!(
            figure.axes_metadata(1).unwrap().major_grid_directions(),
            [false; 3]
        );
        figure.set_axes_minor_grid_enabled(1, true);
        figure.set_axes_box_enabled(1, false);
        figure.set_axes_axis_equal(1, true);
        figure.set_axes_colorbar_enabled(1, true);
        figure.set_axes_colormap(1, ColorMap::Hot);
        figure.set_axes_color_limits(1, Some((0.0, 10.0)));

        let left = figure.axes_metadata(0).unwrap();
        let right = figure.axes_metadata(1).unwrap();
        assert_eq!(left.x_limits, None);
        assert_eq!(right.x_limits, Some((1.0, 2.0)));
        assert!(!left.minor_grid_enabled);
        assert!(!left.minor_grid_explicit);
        assert!(!right.grid_enabled);
        assert!(right.minor_grid_enabled);
        assert!(right.minor_grid_explicit);
        assert!(!right.box_enabled);
        assert!(right.axis_equal);
        assert!(!right.square_plot_box);
        assert!(right.colorbar_enabled);
        assert_eq!(format!("{:?}", right.colormap), "Hot");
        assert_eq!(right.color_limits, Some((0.0, 10.0)));
        figure.set_square_plot_box(1);
        let right = figure.axes_metadata(1).unwrap();
        assert!(right.square_plot_box && !right.axis_equal);
        assert_eq!(right.x_limits, Some((1.0, 2.0)));
        assert!(!figure.axes_metadata(0).unwrap().square_plot_box);
    }

    #[test]
    fn subplot_grid_expansion_reclaims_overlay_axes_slots() {
        let mut figure = Figure::new();
        let overlay_axes = figure.ensure_overlay_axes(0);
        assert_eq!(overlay_axes, 1);
        figure.add_line_plot_on_axes(
            LinePlot::new(vec![0.0, 1.0], vec![10.0, 20.0]).unwrap(),
            overlay_axes,
        );
        assert_eq!(figure.axes_overlay_parent(overlay_axes), Some(0));
        assert_eq!(figure.axes_count(), 2);

        figure.set_subplot_grid(2, 1);

        let second_subplot = figure.axes_metadata(1).unwrap();
        assert_eq!(second_subplot.overlay_parent, None);
        assert_eq!(second_subplot.y_axis_location, "left");
        assert!(figure.plot_axes_indices().is_empty());
        assert_eq!(figure.axes_count(), 2);
    }

    #[test]
    fn active_axes_sync_does_not_clobber_figure_minor_grid_default() {
        let mut figure = Figure::new();
        figure.set_subplot_grid(1, 2);
        figure.minor_grid_enabled = true;

        assert!(figure.minor_grid_enabled_for_axes(0));
        assert!(figure.minor_grid_enabled_for_axes(1));

        figure.set_active_axes_index(1);

        assert!(figure.minor_grid_enabled);
        assert!(figure.minor_grid_enabled_for_axes(0));
        assert!(figure.minor_grid_enabled_for_axes(1));

        figure.set_axes_minor_grid_enabled(1, false);

        assert!(figure.minor_grid_enabled);
        assert!(figure.minor_grid_enabled_for_axes(0));
        assert!(!figure.minor_grid_enabled_for_axes(1));
    }
}
