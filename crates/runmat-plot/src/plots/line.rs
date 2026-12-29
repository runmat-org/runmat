//! Line plot implementation
//!
//! High-performance line plotting with GPU acceleration.

use crate::context::shared_wgpu_context;
use crate::core::{
    vertex_utils, AlphaMode, BoundingBox, DrawCall, GpuPackContext, GpuVertexBuffer, Material,
    PipelineType, RenderData, Vertex,
};
use crate::gpu::line::LineGpuInputs;
use crate::gpu::util::readback_scalar_buffer_f64_typed;
use crate::plots::scatter::MarkerStyle as ScatterMarkerStyle;
use crate::plots::{NumericPlotData, PlotDataExportError};
use glam::{Vec3, Vec4};
use log::{trace, warn};
use runmat_value::NumericStorage;

pub type HostLineData = (Vec<f64>, Vec<f64>);

/// Degree coordinates retained separately from the projected line geometry.
#[derive(Clone, Debug)]
pub struct GeographicCoordinates {
    pub latitude: NumericPlotData,
    pub longitude: NumericPlotData,
}

/// Calendar data shared by frame snapshots. Only the runtime constructs
/// datetime objects, so the renderer never retains session-owned values.
#[derive(Debug, Clone)]
pub enum DateCoordinates {
    Civil {
        shape: Vec<usize>,
        format: String,
        serials: Vec<f64>,
    },
    Zoned {
        shape: Vec<usize>,
        format: String,
        zone: String,
        instants: Vec<Option<runmat_value::zoned_datetime::PosixInstant>>,
    },
}

/// Polar coordinates retained separately from the tessellated arrow paths.
#[derive(Debug, Clone)]
pub struct CompassCoordinates {
    pub theta: Vec<f64>,
    pub radius: Vec<f64>,
    pub series: usize,
    pub theta_variable: Option<String>,
    pub radius_variable: Option<String>,
}

/// High-performance GPU-accelerated line plot
#[derive(Debug, Clone)]
pub struct LinePlot {
    /// Authoritative host source values. GPU-backed plots keep these empty and
    /// retain their source buffers in `gpu_line_inputs` instead.
    source_x: Option<NumericPlotData>,
    pub geographic: Option<std::sync::Arc<GeographicCoordinates>>,
    /// Original dates for XData. The renderer uses elapsed seconds in source_x.
    pub compass: Option<std::sync::Arc<CompassCoordinates>>,
    pub datetime_x: Option<std::sync::Arc<DateCoordinates>>,
    source_y: Option<NumericPlotData>,

    /// Visual styling
    pub color: Vec4,
    pub line_width: f32,
    pub line_style: LineStyle,
    pub line_join: LineJoin,
    pub line_cap: LineCap,
    pub marker: Option<LineMarkerAppearance>,

    /// Metadata
    pub label: Option<String>,
    pub handle_visibility: String,
    pub visible: bool,

    /// Generated rendering data (cached)
    vertices: Option<Vec<Vertex>>,
    bounds: Option<LineBounds>,
    dirty: bool,
    gpu_vertices: Option<GpuVertexBuffer>,
    gpu_vertex_count: Option<usize>,
    gpu_line_inputs: Option<LineGpuInputs>,
    marker_vertices: Option<Vec<Vertex>>,
    marker_gpu_vertices: Option<GpuVertexBuffer>,
    marker_dirty: bool,
    gpu_topology: Option<PipelineType>,
    gpu_pack_viewport_px: Option<(u32, u32)>,
    gpu_pack_view_bounds: Option<(f32, f32, f32, f32)>,
    gpu_pack_log_axes: (bool, bool),
}

#[derive(Debug, Clone, Copy)]
enum LineBounds {
    /// Computed from the exact host source during plot preparation.
    PreparedHost(BoundingBox),
    /// Supplied by a resident source or derived by the ordinary renderer.
    Rendering(BoundingBox),
}

impl LineBounds {
    fn extent(self) -> BoundingBox {
        match self {
            Self::PreparedHost(bounds) | Self::Rendering(bounds) => bounds,
        }
    }
}

fn host_line_bounds<E>(
    x: &NumericPlotData,
    y: &NumericPlotData,
    mut check: impl FnMut() -> Result<(), E>,
) -> Result<BoundingBox, E> {
    // Match the renderer's f64-to-f32 coordinate conversion, including wide
    // integer inputs. Do not create a temporary copy of the paired values.
    let point = |index| {
        let coordinate = |data: &NumericPlotData| {
            data.storage()
                .value_at(index)
                .expect("validated line host source")
                .materialize_f64() as f32
        };
        Vec3::new(coordinate(x), coordinate(y), 0.0)
    };
    check()?;
    if x.is_empty() {
        return Ok(BoundingBox::new(Vec3::ZERO, Vec3::ZERO));
    }
    let first = point(0);
    let mut bounds = BoundingBox::new(first, first);
    for index in 1..x.len() {
        if index % 4096 == 0 {
            check()?;
        }
        bounds.expand(point(index));
    }
    check()?;
    Ok(bounds)
}

#[derive(Debug, Clone)]
pub struct LineMarkerAppearance {
    pub kind: ScatterMarkerStyle,
    pub size: f32,
    pub edge_color: Vec4,
    pub face_color: Vec4,
    pub filled: bool,
}

#[derive(Debug, Clone)]
pub struct LineGpuStyle {
    pub color: Vec4,
    pub line_width: f32,
    pub line_style: LineStyle,
    pub marker: Option<LineMarkerAppearance>,
    pub handle_visibility: String,
}

/// Line rendering styles
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LineStyle {
    None,
    Solid,
    Dashed,
    Dotted,
    DashDot,
}

/// Line join style for thick polylines
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineJoin {
    Miter,
    Bevel,
    Round,
}

impl Default for LineJoin {
    fn default() -> Self {
        Self::Miter
    }
}

/// Line cap style for thick polylines
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineCap {
    Butt,
    Square,
    Round,
}

impl Default for LineCap {
    fn default() -> Self {
        Self::Butt
    }
}

impl LineStyle {
    /// Stroke patterns used by the CPU export and the direct grid pipeline.
    pub(crate) fn style_code(self) -> i32 {
        match self {
            Self::None => -1,
            Self::Solid => 0,
            Self::Dashed => 1,
            Self::Dotted => 2,
            Self::DashDot => 3,
        }
    }
}

impl Default for LineStyle {
    fn default() -> Self {
        Self::Solid
    }
}

impl LinePlot {
    pub(crate) fn has_gpu_line_inputs(&self) -> bool {
        self.gpu_line_inputs.is_some()
    }

    pub fn has_gpu_source_data(&self) -> bool {
        self.gpu_line_inputs.is_some()
    }

    #[cfg(runmat_plot_surface)]
    pub(crate) fn is_host_render_source(&self) -> bool {
        self.gpu_line_inputs.is_none()
            && self.gpu_vertices.is_none()
            && self.marker_gpu_vertices.is_none()
    }

    pub(crate) fn has_gpu_vertices(&self) -> bool {
        self.gpu_vertices.is_some()
    }

    pub async fn export_scene_xy_data(&self) -> Result<(Vec<f64>, Vec<f64>), String> {
        self.export_scene_xy_data_typed()
            .await
            .map_err(|error| error.to_string())
    }

    pub async fn export_scene_xy_data_typed(
        &self,
    ) -> Result<(Vec<f64>, Vec<f64>), PlotDataExportError> {
        if let Some((x, y)) = self.export_numeric_xy_data_typed().await? {
            return Ok((x.materialize_f64(), y.materialize_f64()));
        }
        Ok((Vec::new(), Vec::new()))
    }

    pub async fn export_numeric_xy_data(
        &self,
    ) -> Result<Option<(NumericPlotData, NumericPlotData)>, String> {
        self.export_numeric_xy_data_typed()
            .await
            .map_err(|error| error.to_string())
    }

    pub async fn export_numeric_xy_data_typed(
        &self,
    ) -> Result<Option<(NumericPlotData, NumericPlotData)>, PlotDataExportError> {
        match (&self.source_x, &self.source_y) {
            (Some(x), Some(y)) if x.len() == y.len() => {
                return Ok(Some((x.clone(), y.clone())));
            }
            (None, None) => {}
            _ => {
                return Err(PlotDataExportError::SourceUnavailable(
                    "line plot has partial CPU source data",
                ))
            }
        }

        if let Some(inputs) = &self.gpu_line_inputs {
            let context = shared_wgpu_context().ok_or(PlotDataExportError::SourceUnavailable(
                "line plot has GPU source data but no shared WGPU context is installed",
            ))?;
            let len = inputs.len as usize;
            let x = readback_scalar_buffer_f64_typed(
                &context.access,
                &inputs.x_buffer,
                len,
                inputs.scalar,
            )
            .await?;
            let y = readback_scalar_buffer_f64_typed(
                &context.access,
                &inputs.y_buffer,
                len,
                inputs.scalar,
            )
            .await?;
            let shape = vec![1, len];
            let (x, y) = match inputs.scalar {
                crate::gpu::ScalarType::F64 => (
                    NumericPlotData::new(NumericStorage::F64(x), shape.clone())
                        .map_err(PlotDataExportError::InvalidSourceLayout)?,
                    NumericPlotData::new(NumericStorage::F64(y), shape)
                        .map_err(PlotDataExportError::InvalidSourceLayout)?,
                ),
                crate::gpu::ScalarType::F32 => (
                    NumericPlotData::new(
                        NumericStorage::F32(x.into_iter().map(|v| v as f32).collect()),
                        shape.clone(),
                    )
                    .map_err(PlotDataExportError::InvalidSourceLayout)?,
                    NumericPlotData::new(
                        NumericStorage::F32(y.into_iter().map(|v| v as f32).collect()),
                        shape,
                    )
                    .map_err(PlotDataExportError::InvalidSourceLayout)?,
                ),
            };
            return Ok(Some((x, y)));
        }

        if self.gpu_vertices.is_some() {
            return Err(PlotDataExportError::SourceUnavailable(
                "line plot has GPU render vertices but no exportable source data",
            ));
        }

        Ok(None)
    }

    /// Create a new line plot with data
    pub fn new(x_data: Vec<f64>, y_data: Vec<f64>) -> Result<Self, String> {
        let x_len = x_data.len();
        let y_len = y_data.len();
        Self::from_numeric_data(
            NumericPlotData::from_f64(x_data, vec![1, x_len])?,
            NumericPlotData::from_f64(y_data, vec![1, y_len])?,
        )
    }

    pub fn from_numeric_data(
        x_data: NumericPlotData,
        y_data: NumericPlotData,
    ) -> Result<Self, String> {
        if x_data.len() != y_data.len() {
            return Err(format!(
                "Data length mismatch: x_data has {} points, y_data has {} points",
                x_data.len(),
                y_data.len()
            ));
        }

        Ok(Self {
            geographic: None,
            compass: None,
            datetime_x: None,
            source_x: Some(x_data),
            source_y: Some(y_data),
            color: Vec4::new(0.0, 0.5, 1.0, 1.0), // Default blue
            line_width: 1.0,
            line_style: LineStyle::default(),
            line_join: LineJoin::default(),
            line_cap: LineCap::default(),
            marker: None,
            label: None,
            handle_visibility: "on".to_string(),
            visible: true,
            vertices: None,
            bounds: None,
            dirty: true,
            gpu_vertices: None,
            gpu_vertex_count: None,
            gpu_line_inputs: None,
            marker_vertices: None,
            marker_gpu_vertices: None,
            marker_dirty: true,
            gpu_topology: None,
            gpu_pack_viewport_px: None,
            gpu_pack_view_bounds: None,
            gpu_pack_log_axes: (false, false),
        })
    }

    /// Build a line plot directly from a GPU vertex buffer.
    pub fn from_gpu_buffer(
        buffer: GpuVertexBuffer,
        vertex_count: usize,
        style: LineGpuStyle,
        bounds: BoundingBox,
        pipeline: PipelineType,
        marker_buffer: Option<GpuVertexBuffer>,
    ) -> Self {
        Self {
            geographic: None,
            compass: None,
            datetime_x: None,
            source_x: None,
            source_y: None,
            color: style.color,
            line_width: style.line_width,
            line_style: style.line_style,
            line_join: LineJoin::Miter,
            line_cap: LineCap::Butt,
            marker: style.marker,
            label: None,
            handle_visibility: style.handle_visibility,
            visible: true,
            vertices: None,
            bounds: Some(LineBounds::Rendering(bounds)),
            dirty: false,
            gpu_vertices: Some(buffer),
            gpu_vertex_count: Some(vertex_count),
            gpu_line_inputs: None,
            marker_vertices: None,
            marker_gpu_vertices: marker_buffer,
            marker_dirty: true,
            gpu_topology: Some(pipeline),
            gpu_pack_viewport_px: None,
            gpu_pack_view_bounds: None,
            gpu_pack_log_axes: (false, false),
        }
    }

    /// Create a GPU-backed line plot from X/Y device buffers.
    ///
    /// Geometry is packed at render-time when a viewport size is available so that pixel-based
    /// widths can be converted into data units.
    pub fn from_gpu_xy(
        inputs: LineGpuInputs,
        style: LineGpuStyle,
        bounds: BoundingBox,
        marker_buffer: Option<GpuVertexBuffer>,
    ) -> Self {
        Self {
            geographic: None,
            compass: None,
            datetime_x: None,
            source_x: None,
            source_y: None,
            color: style.color,
            line_width: style.line_width,
            line_style: style.line_style,
            line_join: LineJoin::Miter,
            line_cap: LineCap::Butt,
            marker: style.marker,
            label: None,
            handle_visibility: style.handle_visibility,
            visible: true,
            vertices: None,
            bounds: Some(LineBounds::Rendering(bounds)),
            dirty: false,
            gpu_vertices: None,
            gpu_vertex_count: None,
            gpu_line_inputs: Some(inputs),
            marker_vertices: None,
            marker_gpu_vertices: marker_buffer,
            marker_dirty: true,
            gpu_topology: None,
            gpu_pack_viewport_px: None,
            gpu_pack_view_bounds: None,
            gpu_pack_log_axes: (false, false),
        }
    }

    fn invalidate_gpu_render_cache(&mut self) {
        self.gpu_vertices = None;
        self.gpu_vertex_count = None;
        self.marker_gpu_vertices = None;
        self.marker_dirty = true;
        self.gpu_topology = None;
        self.gpu_pack_viewport_px = None;
        self.gpu_pack_view_bounds = None;
    }

    fn clear_gpu_source_inputs(&mut self) {
        self.gpu_line_inputs = None;
    }

    fn invalidate_marker_data(&mut self) {
        self.marker_vertices = None;
        self.marker_dirty = true;
        if self.gpu_vertices.is_none() {
            self.marker_gpu_vertices = None;
        }
    }

    /// Create a line plot with custom styling
    pub fn with_style(mut self, color: Vec4, line_width: f32, line_style: LineStyle) -> Self {
        self.color = color;
        self.line_width = line_width;
        self.line_style = line_style;
        self.dirty = true;
        self.invalidate_gpu_render_cache();
        self
    }

    /// Set the plot label for legends
    pub fn with_label<S: Into<String>>(mut self, label: S) -> Self {
        self.label = Some(label.into());
        self
    }

    pub fn with_handle_visibility<S: Into<String>>(mut self, visibility: S) -> Self {
        self.handle_visibility = visibility.into();
        self
    }

    /// Update the data points
    pub fn update_data(&mut self, x_data: Vec<f64>, y_data: Vec<f64>) -> Result<(), String> {
        let x_len = x_data.len();
        let y_len = y_data.len();
        self.update_numeric_data(
            NumericPlotData::from_f64(x_data, vec![1, x_len])?,
            NumericPlotData::from_f64(y_data, vec![1, y_len])?,
        )
    }

    pub fn update_numeric_data(
        &mut self,
        x_data: NumericPlotData,
        y_data: NumericPlotData,
    ) -> Result<(), String> {
        if x_data.len() != y_data.len() {
            return Err(format!(
                "Data length mismatch: x_data has {} points, y_data has {} points",
                x_data.len(),
                y_data.len()
            ));
        }

        if !self
            .source_x
            .as_ref()
            .is_some_and(|old| old.shares_storage_with(&x_data))
        {
            self.datetime_x = None;
        }
        if self.geographic.is_some()
            && !(self
                .source_x
                .as_ref()
                .is_some_and(|x| x.shares_storage_with(&x_data))
                && self
                    .source_y
                    .as_ref()
                    .is_some_and(|y| y.shares_storage_with(&y_data)))
        {
            self.geographic = None;
        }
        self.source_x = Some(x_data);
        self.source_y = Some(y_data);
        self.dirty = true;
        self.bounds = None;
        self.invalidate_gpu_render_cache();
        self.clear_gpu_source_inputs();
        self.invalidate_marker_data();
        Ok(())
    }

    /// Set the color of the line
    pub fn set_color(&mut self, color: Vec4) {
        self.color = color;
        self.dirty = true;
        self.invalidate_gpu_render_cache();
        self.invalidate_marker_data();
    }

    /// Set the line width
    pub fn set_line_width(&mut self, width: f32) {
        self.line_width = width.max(0.1); // Minimum line width
        self.dirty = true;
        self.invalidate_gpu_render_cache();
    }

    /// Set the line style
    pub fn set_line_style(&mut self, style: LineStyle) {
        self.line_style = style;
        self.dirty = true;
        self.invalidate_gpu_render_cache();
    }

    /// Attach marker metadata so renderers can emit hybrid line+marker plots.
    pub fn set_marker(&mut self, marker: Option<LineMarkerAppearance>) {
        self.marker = marker;
        self.invalidate_marker_data();
    }

    /// Set the line join style for thick lines
    pub fn set_line_join(&mut self, join: LineJoin) {
        self.line_join = join;
        self.dirty = true;
        self.invalidate_gpu_render_cache();
    }

    /// Set the line cap style for thick lines
    pub fn set_line_cap(&mut self, cap: LineCap) {
        self.line_cap = cap;
        self.dirty = true;
        self.invalidate_gpu_render_cache();
    }

    /// Show or hide the plot
    pub fn set_visible(&mut self, visible: bool) {
        self.visible = visible;
    }

    /// Get the number of data points
    pub fn len(&self) -> usize {
        if let Some(source) = &self.source_x {
            source.len()
        } else {
            self.gpu_vertex_count.unwrap_or(0)
        }
    }

    /// Check if the plot has no data
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn source_data(&self) -> (Option<&NumericPlotData>, Option<&NumericPlotData>) {
        (self.source_x.as_ref(), self.source_y.as_ref())
    }

    pub fn host_xy_f64(&self) -> Result<Option<HostLineData>, String> {
        match (&self.source_x, &self.source_y) {
            (Some(x), Some(y)) if x.len() == y.len() => {
                Ok(Some((x.materialize_f64(), y.materialize_f64())))
            }
            (None, None) => Ok(None),
            (x, y) => Err(format!(
                "line plot has partial CPU source data: x has {} values, y has {} values",
                x.as_ref().map_or(0, NumericPlotData::len),
                y.as_ref().map_or(0, NumericPlotData::len)
            )),
        }
    }

    /// Generate vertices for GPU rendering
    pub fn generate_vertices(&mut self) -> &Vec<Vertex> {
        if self.gpu_vertices.is_some() {
            if self.vertices.is_none() {
                self.vertices = Some(Vec::new());
            }
            return self.vertices.as_ref().unwrap();
        }
        if self.dirty || self.vertices.is_none() {
            let (x_data, y_data) = self
                .host_xy_f64()
                .expect("validated line host source")
                .unwrap_or_default();
            if self.line_width > 1.0 {
                // Use triangle extrusion for thicker lines; switch pipeline in render_data
                let base_tris = match self.line_cap {
                    LineCap::Butt => vertex_utils::create_thick_polyline_with_join(
                        &x_data,
                        &y_data,
                        self.color,
                        self.line_width,
                        self.line_join,
                    ),
                    LineCap::Square => vertex_utils::create_thick_polyline_square_caps(
                        &x_data,
                        &y_data,
                        self.color,
                        self.line_width,
                    ),
                    LineCap::Round => vertex_utils::create_thick_polyline_round_caps(
                        &x_data,
                        &y_data,
                        self.color,
                        self.line_width,
                        12,
                    ),
                };
                let tris = match self.line_style {
                    LineStyle::None => Vec::new(),
                    LineStyle::Solid => base_tris,
                    LineStyle::Dashed | LineStyle::DashDot | LineStyle::Dotted => {
                        vertex_utils::create_thick_polyline_dashed(
                            &x_data,
                            &y_data,
                            self.color,
                            self.line_width,
                            self.line_style,
                        )
                    }
                };
                self.vertices = Some(tris);
            } else {
                let verts = match self.line_style {
                    LineStyle::None => Vec::new(),
                    LineStyle::Solid => {
                        vertex_utils::create_line_plot(&x_data, &y_data, self.color)
                    }
                    LineStyle::Dashed | LineStyle::DashDot => {
                        vertex_utils::create_line_plot_dashed(
                            &x_data,
                            &y_data,
                            self.color,
                            self.line_style,
                        )
                    }
                    LineStyle::Dotted => {
                        // Render as a sequence of tiny dashes to approximate dots
                        vertex_utils::create_line_plot_dashed(
                            &x_data,
                            &y_data,
                            self.color,
                            LineStyle::Dashed,
                        )
                    }
                };
                self.vertices = Some(verts);
            }
            self.dirty = false;
        }
        self.vertices.as_ref().unwrap()
    }

    fn generate_thin_line_vertices(&self) -> Vec<Vertex> {
        let (x_data, y_data) = self
            .host_xy_f64()
            .expect("validated line host source")
            .unwrap_or_default();
        match self.line_style {
            LineStyle::None => Vec::new(),
            LineStyle::Solid => vertex_utils::create_line_plot(&x_data, &y_data, self.color),
            LineStyle::Dashed | LineStyle::DashDot => {
                vertex_utils::create_line_plot_dashed(&x_data, &y_data, self.color, self.line_style)
            }
            LineStyle::Dotted => vertex_utils::create_line_plot_dashed(
                &x_data,
                &y_data,
                self.color,
                LineStyle::Dashed,
            ),
        }
    }

    /// Prepare exact host bounds before committing a new line to a figure.
    /// No renderer buffers, allocation, or resident readback are needed.
    pub fn prepare_host_bounds<E>(
        &mut self,
        check: impl FnMut() -> Result<(), E>,
    ) -> Result<(), E> {
        if let (Some(x), Some(y)) = (&self.source_x, &self.source_y) {
            let bounds = host_line_bounds(x, y, check)?;
            self.bounds = Some(LineBounds::PreparedHost(bounds));
        }
        Ok(())
    }

    pub(super) fn prepared_host_bounds(&self) -> Option<BoundingBox> {
        match self.bounds {
            Some(LineBounds::PreparedHost(bounds)) => Some(bounds),
            _ => None,
        }
    }

    /// Get the bounding box of the data.
    pub fn bounds(&mut self) -> BoundingBox {
        // Source replacement invalidates bounds; style/geometry dirtiness does not.
        if let Some(bounds) = self.bounds {
            return bounds.extent();
        }
        let bounds = match (&self.source_x, &self.source_y) {
            (Some(x), Some(y)) => host_line_bounds(x, y, || Ok::<_, std::convert::Infallible>(()))
                .expect("infallible bounds projection"),
            (None, None) => BoundingBox::new(Vec3::ZERO, Vec3::ZERO),
            _ => unreachable!("validated line host source"),
        };
        self.bounds = Some(LineBounds::Rendering(bounds));
        bounds
    }

    fn pack_gpu_vertices_if_needed(
        &mut self,
        gpu: &GpuPackContext<'_>,
        viewport_px: (u32, u32),
        view_bounds: Option<(f64, f64, f64, f64)>,
        log_axes: (bool, bool),
    ) -> Result<(), String> {
        let bounds = self
            .bounds
            .map(LineBounds::extent)
            .ok_or_else(|| "missing line bounds".to_string())?;
        let stroke_bounds = super::stroke::stroke_bounds(bounds, view_bounds);
        let pack_bounds_key = (
            stroke_bounds.min.x,
            stroke_bounds.max.x,
            stroke_bounds.min.y,
            stroke_bounds.max.y,
        );
        if self.gpu_vertices.is_some() {
            if self.gpu_pack_viewport_px == Some(viewport_px)
                && self.gpu_pack_view_bounds == Some(pack_bounds_key)
                && self.gpu_pack_log_axes == log_axes
            {
                return Ok(());
            }
            self.gpu_vertices = None;
            self.gpu_vertex_count = None;
            self.gpu_topology = None;
        }
        let Some(inputs) = self.gpu_line_inputs.as_ref() else {
            return Ok(());
        };

        let stroke_width_px = self.line_width.max(1.0);
        // Extrusion runs in pixel space, so log axes map through log10 like the draw shader.
        let x_axis = super::stroke::StrokeAxis::new(
            stroke_bounds.min.x,
            stroke_bounds.max.x,
            viewport_px.0 as f32,
            log_axes.0,
            &[],
        );
        let y_axis = super::stroke::StrokeAxis::new(
            stroke_bounds.min.y,
            stroke_bounds.max.y,
            viewport_px.1 as f32,
            log_axes.1,
            &[],
        );
        trace!(
            target: "runmat_plot",
            "line-pack: begin len={} line_width_px={} stroke_width_px={} viewport_px={:?} bounds=({:?}..{:?}) stroke_bounds=({:?}..{:?})",
            inputs.len,
            self.line_width,
            stroke_width_px,
            viewport_px,
            bounds.min,
            bounds.max,
            stroke_bounds.min,
            stroke_bounds.max
        );

        let params = crate::gpu::line::LineGpuParams {
            color: self.color,
            half_width_px: stroke_width_px * 0.5,
            viewport_width_px: viewport_px.0 as f32,
            viewport_height_px: viewport_px.1 as f32,
            x_min: x_axis.origin as f32,
            x_span: x_axis.span as f32,
            y_min: y_axis.origin as f32,
            y_span: y_axis.span as f32,
            x_log: log_axes.0,
            y_log: log_axes.1,
            line_style: self.line_style,
            marker_size: 1.0,
        };
        let packed = crate::gpu::line::pack_vertices_from_xy(gpu.emission, inputs, &params)
            .map_err(|e| format!("gpu line packing failed: {e}"))?;
        trace!(
            target: "runmat_plot",
            "line-pack: complete max_vertices={} indirect_present={}",
            packed.vertex_count,
            packed.indirect.is_some()
        );

        self.gpu_vertices = Some(packed);
        self.gpu_vertex_count = Some(self.gpu_vertices.as_ref().unwrap().vertex_count);
        self.gpu_topology = Some(PipelineType::Triangles);
        self.gpu_pack_viewport_px = Some(viewport_px);
        self.gpu_pack_view_bounds = Some(pack_bounds_key);
        self.gpu_pack_log_axes = log_axes;
        Ok(())
    }

    pub fn render_data_with_viewport_gpu(
        &mut self,
        viewport_px: Option<(u32, u32)>,
        view_bounds: Option<(f64, f64, f64, f64)>,
        log_axes: (bool, bool),
        gpu: Option<&GpuPackContext<'_>>,
    ) -> RenderData {
        trace!(
            target: "runmat_plot",
            "line: render_data_with_viewport_gpu viewport_px={:?} view_bounds={:?} gpu_ctx_present={} gpu_line_inputs_present={} gpu_vertices_present={}",
            viewport_px,
            view_bounds,
            gpu.is_some(),
            self.gpu_line_inputs.is_some(),
            self.gpu_vertices.is_some()
        );
        if self.gpu_line_inputs.is_some() {
            if let (Some(gpu), Some(vp)) = (gpu, viewport_px) {
                if let Err(err) = self.pack_gpu_vertices_if_needed(gpu, vp, view_bounds, log_axes) {
                    warn!("line gpu pack failed: {err}");
                }
            }
        }
        self.render_data_with_viewport_and_view_bounds(viewport_px, view_bounds, log_axes)
    }

    /// Generate complete render data for the graphics pipeline
    pub fn render_data(&mut self) -> RenderData {
        let using_gpu = self.gpu_vertices.is_some();
        let gpu_vertices = self.gpu_vertices.clone();
        let (vertices, vertex_count) = if using_gpu {
            (Vec::new(), self.gpu_vertex_count.unwrap_or(0))
        } else if self.line_width > 1.0 {
            // Without a viewport there is no meaningful conversion from pixel width to data
            // units. Keep fallback geometry thin; viewport-aware paths rebuild pixel-stable
            // triangle strokes once an actual plot rect is known.
            let verts = self.generate_thin_line_vertices();
            let count = verts.len();
            (verts, count)
        } else {
            let verts = self.generate_vertices().clone();
            let count = verts.len();
            (verts, count)
        };

        // Encode width/style/cap/join into material for exporters:
        // - roughness: line width
        // - metallic: line style code (-1 none,0 solid,1 dashed,2 dotted,3 dashdot)
        // - emissive.x: cap (0 butt,1 square,2 round)
        // - emissive.y: join (0 miter,1 bevel,2 round)
        let style_code = self.line_style.style_code() as f32;
        let cap_code = match self.line_cap {
            LineCap::Butt => 0.0,
            LineCap::Square => 1.0,
            LineCap::Round => 2.0,
        };
        let join_code = match self.line_join {
            LineJoin::Miter => 0.0,
            LineJoin::Bevel => 1.0,
            LineJoin::Round => 2.0,
        };
        let mut material = Material {
            albedo: self.color,
            ..Default::default()
        };
        material.roughness = self.line_width.max(0.0);
        material.metallic = style_code;
        material.emissive = Vec4::new(cap_code, join_code, -1.0, 0.0);

        let draw_call = DrawCall {
            vertex_offset: 0,
            vertex_count,
            index_offset: None,
            index_count: None,
            instance_count: 1,
        };

        // If thick polyline was generated, we must render as triangles
        let pipeline = if using_gpu {
            self.gpu_topology.unwrap_or(if self.line_width > 1.0 {
                PipelineType::Triangles
            } else {
                PipelineType::Lines
            })
        } else {
            PipelineType::Lines
        };
        RenderData {
            pipeline_type: pipeline,
            vertices,
            indices: None,
            gpu_vertices,
            bounds: Some(self.bounds()),
            material,
            draw_calls: vec![draw_call],
            image: None,
        }
    }

    /// Generate render data, using an optional viewport size hint (width, height in pixels).
    ///
    /// With a viewport available, 2D lines are always rendered as triangle strokes so dense
    /// polylines remain visually continuous at all zoom levels and lengths. The user-facing
    /// `line_width` is expressed in *pixels* and extrusion is performed in viewport space,
    /// then mapped back to data coordinates for the rest of the render pipeline.
    pub fn render_data_with_viewport(&mut self, viewport_px: Option<(u32, u32)>) -> RenderData {
        self.render_data_with_viewport_and_view_bounds(viewport_px, None, (false, false))
    }

    pub fn render_data_with_viewport_and_view_bounds(
        &mut self,
        viewport_px: Option<(u32, u32)>,
        view_bounds: Option<(f64, f64, f64, f64)>,
        log_axes: (bool, bool),
    ) -> RenderData {
        if self.gpu_vertices.is_some() {
            // GPU paths already handle sizing via pipeline/state; keep existing behavior.
            return self.render_data();
        }

        let Some(viewport_px) = viewport_px else {
            return self.render_data();
        };
        let bounds = self.bounds();
        let stroke_bounds = super::stroke::stroke_bounds(bounds, view_bounds);
        let stroke_width_px = self.line_width.max(1.0);
        let tris = self.build_viewport_stroke_vertices(
            stroke_bounds,
            viewport_px,
            stroke_width_px,
            log_axes,
        );
        let vertex_count = tris.len();

        let style_code = self.line_style.style_code() as f32;
        let cap_code = match self.line_cap {
            LineCap::Butt => 0.0,
            LineCap::Square => 1.0,
            LineCap::Round => 2.0,
        };
        let join_code = match self.line_join {
            LineJoin::Miter => 0.0,
            LineJoin::Bevel => 1.0,
            LineJoin::Round => 2.0,
        };
        let mut material = Material {
            albedo: self.color,
            ..Default::default()
        };
        // Keep the user-facing width in pixels for exporters/metadata.
        material.roughness = self.line_width.max(0.0);
        material.metallic = style_code;
        material.emissive = Vec4::new(cap_code, join_code, -1.0, 0.0);

        let draw_call = DrawCall {
            vertex_offset: 0,
            vertex_count,
            index_offset: None,
            index_count: None,
            instance_count: 1,
        };

        RenderData {
            pipeline_type: PipelineType::Triangles,
            vertices: tris,
            indices: None,
            gpu_vertices: None,
            bounds: Some(bounds),
            material,
            draw_calls: vec![draw_call],
            image: None,
        }
    }

    fn build_viewport_stroke_vertices(
        &self,
        bounds: BoundingBox,
        viewport_px: (u32, u32),
        stroke_width_px: f32,
        log_axes: (bool, bool),
    ) -> Vec<Vertex> {
        #[cfg(test)]
        VIEWPORT_TESSELLATIONS.with(|count| count.set(count.get() + 1));
        let (x_data, y_data) = self
            .host_xy_f64()
            .expect("validated line host source")
            .unwrap_or_default();
        let vw = (viewport_px.0 as f32).max(1.0);
        let vh = (viewport_px.1 as f32).max(1.0);
        let x_axis =
            super::stroke::StrokeAxis::new(bounds.min.x, bounds.max.x, vw, log_axes.0, &x_data);
        let y_axis =
            super::stroke::StrokeAxis::new(bounds.min.y, bounds.max.y, vh, log_axes.1, &y_data);
        let x_px: Vec<f64> = x_data.iter().map(|&x| x_axis.to_px(x)).collect();
        let y_px: Vec<f64> = y_data.iter().map(|&y| y_axis.to_px(y)).collect();

        // Points that cannot be drawn (NaN, or non-positive on a log axis) break the line;
        // each unbroken run is extruded on its own.
        let mut tris = Vec::new();
        let mut run_start = 0;
        for end in 0..=x_px.len() {
            let drawable = end < x_px.len() && x_px[end].is_finite() && y_px[end].is_finite();
            if drawable {
                continue;
            }
            if end - run_start >= 2 {
                tris.extend(self.extrude_stroke(
                    &x_px[run_start..end],
                    &y_px[run_start..end],
                    stroke_width_px,
                ));
            }
            run_start = end + 1;
        }

        for v in &mut tris {
            v.position[0] = x_axis.data_at_px(v.position[0]);
            v.position[1] = y_axis.data_at_px(v.position[1]);
        }
        tris
    }

    fn extrude_stroke(&self, x_px: &[f64], y_px: &[f64], stroke_width_px: f32) -> Vec<Vertex> {
        match self.line_style {
            LineStyle::None => Vec::new(),
            LineStyle::Dashed | LineStyle::DashDot | LineStyle::Dotted => {
                vertex_utils::create_thick_polyline_dashed_px(
                    x_px,
                    y_px,
                    self.color,
                    stroke_width_px,
                    self.line_style,
                )
            }
            LineStyle::Solid => match self.line_cap {
                LineCap::Butt => vertex_utils::create_thick_polyline_with_join(
                    x_px,
                    y_px,
                    self.color,
                    stroke_width_px,
                    self.line_join,
                ),
                LineCap::Square => vertex_utils::create_thick_polyline_square_caps(
                    x_px,
                    y_px,
                    self.color,
                    stroke_width_px,
                ),
                LineCap::Round => vertex_utils::create_thick_polyline_round_caps(
                    x_px,
                    y_px,
                    self.color,
                    stroke_width_px,
                    12,
                ),
            },
        }
    }

    /// Generate render data representing the markers for this line plot.
    pub fn marker_render_data(&mut self) -> Option<RenderData> {
        let marker = self.marker.clone()?;
        let material = Self::build_marker_material(&marker);

        if let Some(gpu_vertices) = self.marker_gpu_vertices.clone() {
            let vertex_count = gpu_vertices.vertex_count;
            if vertex_count == 0 {
                return None;
            }
            let draw_call = DrawCall {
                vertex_offset: 0,
                vertex_count,
                index_offset: None,
                index_count: None,
                instance_count: 1,
            };
            return Some(RenderData {
                pipeline_type: PipelineType::Points,
                vertices: Vec::new(),
                indices: None,
                gpu_vertices: Some(gpu_vertices),
                bounds: Some(self.bounds()),
                material,
                draw_calls: vec![draw_call],
                image: None,
            });
        }

        let vertices = self.marker_vertices_slice(&marker)?;
        if vertices.is_empty() {
            return None;
        }
        let draw_call = DrawCall {
            vertex_offset: 0,
            vertex_count: vertices.len(),
            index_offset: None,
            index_count: None,
            instance_count: 1,
        };

        Some(RenderData {
            pipeline_type: PipelineType::Points,
            vertices: vertices.to_vec(),
            indices: None,
            gpu_vertices: None,
            bounds: Some(self.bounds()),
            material,
            draw_calls: vec![draw_call],
            image: None,
        })
    }

    fn build_marker_material(marker: &LineMarkerAppearance) -> Material {
        let mut material = Material {
            albedo: marker.face_color,
            ..Default::default()
        };
        if !marker.filled {
            material.albedo.w = 0.0;
        }
        material.emissive = marker.edge_color;
        material.roughness = 1.0;
        material.metallic = marker_style_code(marker.kind);
        material.alpha_mode = AlphaMode::Blend;
        material
    }

    fn marker_vertices_slice(&mut self, marker: &LineMarkerAppearance) -> Option<&[Vertex]> {
        let (x_data, y_data) = self.host_xy_f64().ok().flatten()?;
        if x_data.len() != y_data.len() || x_data.is_empty() {
            return None;
        }

        if self.marker_vertices.is_none() || self.marker_dirty {
            let mut verts = Vec::with_capacity(x_data.len());
            for (&x, &y) in x_data.iter().zip(y_data.iter()) {
                let mut vertex = Vertex::new(Vec3::new(x as f32, y as f32, 0.0), marker.face_color);
                vertex.normal[2] = marker.size.max(1.0);
                verts.push(vertex);
            }
            self.marker_vertices = Some(verts);
            self.marker_dirty = false;
        }
        self.marker_vertices.as_deref()
    }

    /// Get plot statistics for debugging
    pub fn statistics(&self) -> PlotStatistics {
        let (x_data, y_data) = self
            .host_xy_f64()
            .expect("validated line host source")
            .unwrap_or_default();
        let (min_x, max_x) = x_data
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), &x| {
                (min.min(x), max.max(x))
            });
        let (min_y, max_y) = y_data
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), &y| {
                (min.min(y), max.max(y))
            });

        PlotStatistics {
            point_count: x_data.len(),
            x_range: (min_x, max_x),
            y_range: (min_y, max_y),
            memory_usage: self.estimated_memory_usage(),
        }
    }

    /// Estimate memory usage in bytes
    pub fn estimated_memory_usage(&self) -> usize {
        self.source_x
            .as_ref()
            .map_or(0, NumericPlotData::estimated_byte_len)
            .saturating_add(
                self.source_y
                    .as_ref()
                    .map_or(0, NumericPlotData::estimated_byte_len),
            )
            + self
                .vertices
                .as_ref()
                .map_or(0, |v| v.len() * std::mem::size_of::<Vertex>())
            + self.gpu_vertex_count.unwrap_or(0) * std::mem::size_of::<Vertex>()
    }

    pub(crate) fn retained_snapshot_bytes(&self) -> Option<usize> {
        let mut total = self.label.as_ref().map_or(0, String::capacity);
        crate::plots::clone_budget::add(&mut total, self.handle_visibility.capacity())?;
        for source in [&self.source_x, &self.source_y].into_iter().flatten() {
            crate::plots::clone_budget::add(&mut total, source.retained_snapshot_bytes()?)?;
        }
        for vertices in [&self.vertices, &self.marker_vertices]
            .into_iter()
            .flatten()
        {
            crate::plots::clone_budget::add(
                &mut total,
                crate::plots::clone_budget::vec::<Vertex>(vertices.capacity())?,
            )?;
        }
        Some(total)
    }
}

fn marker_style_code(kind: ScatterMarkerStyle) -> f32 {
    match kind {
        ScatterMarkerStyle::Circle => 0.0,
        ScatterMarkerStyle::Square => 1.0,
        ScatterMarkerStyle::Triangle => 2.0,
        ScatterMarkerStyle::Diamond => 3.0,
        ScatterMarkerStyle::Plus => 4.0,
        ScatterMarkerStyle::Cross => 5.0,
        ScatterMarkerStyle::Star => 6.0,
        ScatterMarkerStyle::Hexagon => 7.0,
    }
}

/// Plot performance and data statistics
#[derive(Debug, Clone)]
pub struct PlotStatistics {
    pub point_count: usize,
    pub x_range: (f64, f64),
    pub y_range: (f64, f64),
    pub memory_usage: usize,
}

/// MATLAB-compatible line plot creation utilities
pub mod matlab_compat {
    use super::*;

    /// Create a simple line plot (equivalent to MATLAB's `plot(x, y)`)
    pub fn plot(x: Vec<f64>, y: Vec<f64>) -> Result<LinePlot, String> {
        LinePlot::new(x, y)
    }

    /// Create a line plot with specified color (`plot(x, y, 'r')`)
    pub fn plot_with_color(x: Vec<f64>, y: Vec<f64>, color: &str) -> Result<LinePlot, String> {
        let color_vec = parse_matlab_color(color)?;
        Ok(LinePlot::new(x, y)?.with_style(color_vec, 1.0, LineStyle::Solid))
    }

    /// Parse MATLAB color specifications
    fn parse_matlab_color(color: &str) -> Result<Vec4, String> {
        match color {
            "r" | "red" => Ok(Vec4::new(1.0, 0.0, 0.0, 1.0)),
            "g" | "green" => Ok(Vec4::new(0.0, 1.0, 0.0, 1.0)),
            "b" | "blue" => Ok(Vec4::new(0.0, 0.0, 1.0, 1.0)),
            "c" | "cyan" => Ok(Vec4::new(0.0, 1.0, 1.0, 1.0)),
            "m" | "magenta" => Ok(Vec4::new(1.0, 0.0, 1.0, 1.0)),
            "y" | "yellow" => Ok(Vec4::new(1.0, 1.0, 0.0, 1.0)),
            "k" | "black" => Ok(Vec4::new(0.0, 0.0, 0.0, 1.0)),
            "w" | "white" => Ok(Vec4::new(1.0, 1.0, 1.0, 1.0)),
            _ => Err(format!("Unknown color: {color}")),
        }
    }
}

#[cfg(test)]
thread_local! {
    static VIEWPORT_TESSELLATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn take_viewport_tessellations() -> usize {
    VIEWPORT_TESSELLATIONS.with(|count| count.replace(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_data_bounds_survive_style_changes_but_not_source_replacement() {
        let mut line = LinePlot::new(vec![0., 2.], vec![1., 3.]).unwrap();
        let original = line.bounds();
        assert!(line.prepared_host_bounds().is_none());
        line.prepare_host_bounds(|| Ok::<(), ()>(())).unwrap();
        line.set_line_width(8.);
        let prepared = line.prepared_host_bounds().unwrap();
        assert_eq!(prepared.min, original.min);
        assert_eq!(prepared.max, original.max);
        line.update_data(vec![-5., 9.], vec![-2., 7.]).unwrap();
        assert!(line.prepared_host_bounds().is_none());
        let mut checks = 0;
        let preparation = line.prepare_host_bounds(|| {
            checks += 1;
            if checks == 2 {
                Err("cancelled before publication")
            } else {
                Ok(())
            }
        });
        assert_eq!(preparation, Err("cancelled before publication"));
        assert!(line.prepared_host_bounds().is_none());
        let updated = line.bounds();
        assert_eq!(updated.min, Vec3::new(-5., -2., 0.));
        assert_eq!(updated.max, Vec3::new(9., 7., 0.));
    }

    #[test]
    fn test_line_plot_creation() {
        let x = vec![0.0, 1.0, 2.0, 3.0];
        let y = vec![0.0, 1.0, 0.0, 1.0];

        let plot = LinePlot::new(x.clone(), y.clone()).unwrap();

        assert_eq!(plot.host_xy_f64().unwrap(), Some((x, y)));
        assert_eq!(plot.len(), 4);
        assert!(!plot.is_empty());
        assert!(plot.visible);
    }

    #[test]
    fn test_line_plot_data_validation() {
        // Mismatched lengths should fail
        let x = vec![0.0, 1.0, 2.0];
        let y = vec![0.0, 1.0];
        assert!(LinePlot::new(x, y).is_err());

        // Empty data is a valid empty line object.
        let empty_x: Vec<f64> = vec![];
        let empty_y: Vec<f64> = vec![];
        let empty = LinePlot::new(empty_x, empty_y).unwrap();
        assert!(empty.is_empty());
    }

    #[test]
    fn test_line_plot_update_data_to_empty_invalidates_render_data() {
        let mut plot = LinePlot::new(vec![0.0, 1.0], vec![2.0, 3.0]).unwrap();
        assert!(!plot.render_data().vertices.is_empty());

        plot.update_data(Vec::new(), Vec::new()).unwrap();
        assert!(plot.is_empty());
        assert_eq!(plot.render_data().vertices.len(), 0);
        assert_eq!(plot.bounds().min, Vec3::ZERO);
        assert_eq!(plot.bounds().max, Vec3::ZERO);
    }

    #[test]
    fn test_line_plot_styling() {
        let x = vec![0.0, 1.0, 2.0];
        let y = vec![1.0, 2.0, 1.5];
        let color = Vec4::new(1.0, 0.0, 0.0, 1.0);

        let plot = LinePlot::new(x, y)
            .unwrap()
            .with_style(color, 2.0, LineStyle::Dashed)
            .with_label("Test Line");

        assert_eq!(plot.color, color);
        assert_eq!(plot.line_width, 2.0);
        assert_eq!(plot.line_style, LineStyle::Dashed);
        assert_eq!(plot.label, Some("Test Line".to_string()));
    }

    #[test]
    fn test_line_plot_data_update() {
        let mut plot = LinePlot::new(vec![0.0, 1.0], vec![0.0, 1.0]).unwrap();

        let new_x = vec![0.0, 0.5, 1.0, 1.5];
        let new_y = vec![0.0, 0.25, 1.0, 2.25];

        plot.update_data(new_x.clone(), new_y.clone()).unwrap();

        assert_eq!(plot.host_xy_f64().unwrap(), Some((new_x, new_y)));
        assert_eq!(plot.len(), 4);
    }

    #[test]
    fn test_line_plot_bounds() {
        let x = vec![-1.0, 0.0, 1.0, 2.0];
        let y = vec![-2.0, 0.0, 1.0, 3.0];

        let mut plot = LinePlot::new(x, y).unwrap();
        let bounds = plot.bounds();

        assert_eq!(bounds.min.x, -1.0);
        assert_eq!(bounds.max.x, 2.0);
        assert_eq!(bounds.min.y, -2.0);
        assert_eq!(bounds.max.y, 3.0);
    }

    #[test]
    fn style_invalidation_preserves_gpu_source_bounds() {
        let expected = BoundingBox::new(Vec3::new(-2.0, -1.0, 0.0), Vec3::new(3.0, 4.0, 0.0));
        let mut plot = LinePlot::new(Vec::new(), Vec::new()).unwrap();
        plot.source_x = None;
        plot.source_y = None;
        plot.bounds = Some(LineBounds::Rendering(expected));
        plot.dirty = false;

        plot.set_line_width(3.0);

        let bounds = plot.bounds();
        assert_eq!(bounds.min, expected.min);
        assert_eq!(bounds.max, expected.max);
    }

    #[test]
    fn test_line_plot_vertex_generation() {
        let x = vec![0.0, 1.0, 2.0];
        let y = vec![0.0, 1.0, 0.0];

        let mut plot = LinePlot::new(x, y).unwrap();
        let vertices = plot.generate_vertices();

        // Should have 2 line segments (4 vertices total)
        assert_eq!(vertices.len(), 4);

        // Check first line segment
        assert_eq!(vertices[0].position, [0.0, 0.0, 0.0]);
        assert_eq!(vertices[1].position, [1.0, 1.0, 0.0]);
    }

    #[test]
    fn test_line_plot_render_data() {
        let x = vec![0.0, 1.0, 2.0];
        let y = vec![1.0, 2.0, 1.0];

        let mut plot = LinePlot::new(x, y).unwrap();
        let render_data = plot.render_data();

        assert_eq!(render_data.pipeline_type, PipelineType::Lines);
        assert_eq!(render_data.vertices.len(), 4); // 2 line segments
        assert!(render_data.indices.is_none());
        assert_eq!(render_data.draw_calls.len(), 1);
    }

    #[test]
    fn test_line_plot_statistics() {
        let x = vec![0.0, 1.0, 2.0, 3.0];
        let y = vec![-1.0, 0.0, 1.0, 2.0];

        let plot = LinePlot::new(x, y).unwrap();
        let stats = plot.statistics();

        assert_eq!(stats.point_count, 4);
        assert_eq!(stats.x_range, (0.0, 3.0));
        assert_eq!(stats.y_range, (-1.0, 2.0));
        assert!(stats.memory_usage > 0);
    }

    #[test]
    fn test_matlab_compat_colors() {
        use super::matlab_compat::*;

        let x = vec![0.0, 1.0];
        let y = vec![0.0, 1.0];

        let red_plot = plot_with_color(x.clone(), y.clone(), "r").unwrap();
        assert_eq!(red_plot.color, Vec4::new(1.0, 0.0, 0.0, 1.0));

        let blue_plot = plot_with_color(x.clone(), y.clone(), "blue").unwrap();
        assert_eq!(blue_plot.color, Vec4::new(0.0, 0.0, 1.0, 1.0));

        // Invalid color should fail
        assert!(plot_with_color(x, y, "invalid").is_err());
    }

    #[test]
    fn marker_render_data_produces_point_draw_call() {
        let mut plot = LinePlot::new(vec![0.0, 1.0], vec![0.0, 1.0]).unwrap();
        plot.set_marker(Some(LineMarkerAppearance {
            kind: ScatterMarkerStyle::Circle,
            size: 8.0,
            edge_color: Vec4::new(0.0, 0.0, 0.0, 1.0),
            face_color: Vec4::new(1.0, 0.0, 0.0, 1.0),
            filled: true,
        }));
        let marker_data = plot.marker_render_data().expect("marker render data");
        assert_eq!(marker_data.pipeline_type, PipelineType::Points);
        assert_eq!(marker_data.draw_calls[0].vertex_count, 2);
    }

    #[test]
    fn line_plot_handles_large_trace() {
        let n = 50_000;
        let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.001).sin()).collect();
        let mut plot = LinePlot::new(x, y).unwrap();
        let render_data = plot.render_data();
        assert_eq!(render_data.vertices.len(), (n - 1) * 2);
    }

    #[test]
    fn thin_line_with_viewport_uses_triangle_stroke_geometry() {
        let x = vec![0.0, 1.0, 2.0];
        let y = vec![0.0, 1.0, 0.0];
        let mut plot = LinePlot::new(x, y).unwrap();
        plot.set_line_width(1.0);
        let render_data = plot.render_data_with_viewport(Some((800, 600)));
        assert_eq!(render_data.pipeline_type, PipelineType::Triangles);
        assert!(render_data.vertices.len() >= 12); // at least 2 segments worth of stroke triangles
        assert_eq!(render_data.vertices.len() % 3, 0);
    }

    #[test]
    fn thin_line_without_viewport_keeps_legacy_line_path() {
        let x = vec![0.0, 1.0, 2.0];
        let y = vec![0.0, 1.0, 0.0];
        let mut plot = LinePlot::new(x, y).unwrap();
        plot.set_line_width(1.0);
        let render_data = plot.render_data_with_viewport(None);
        assert_eq!(render_data.pipeline_type, PipelineType::Lines);
        assert_eq!(render_data.vertices.len(), 4); // 2 segments * 2 vertices
    }

    #[test]
    fn thick_line_without_viewport_keeps_legacy_line_path() {
        let x = vec![0.0, 1.0, 2.0];
        let y = vec![0.0, 1.0, 0.0];
        let mut plot = LinePlot::new(x, y).unwrap();
        plot.set_line_width(2.0);
        let render_data = plot.render_data_with_viewport(None);
        assert_eq!(render_data.pipeline_type, PipelineType::Lines);
        assert_eq!(render_data.vertices.len(), 4); // 2 segments * 2 vertices
    }

    #[test]
    fn viewport_stroke_width_is_pixel_stable_across_anisotropic_axes() {
        let x = vec![-100.0, 0.0];
        let y = vec![10000.0, 0.0];
        let mut plot = LinePlot::new(x, y).unwrap();
        plot.set_line_width(1.0);
        let viewport = (1400, 1000);
        let render_data = plot.render_data_with_viewport(Some(viewport));
        assert_eq!(render_data.pipeline_type, PipelineType::Triangles);
        assert!(render_data.vertices.len() >= 6);

        let bounds = render_data.bounds.expect("bounds");
        let v0 = render_data.vertices[0].position;
        let v1 = render_data.vertices[1].position;
        let px_per_x = viewport.0 as f32 / (bounds.max.x - bounds.min.x).abs().max(1e-12);
        let px_per_y = viewport.1 as f32 / (bounds.max.y - bounds.min.y).abs().max(1e-12);
        let dx_px = (v0[0] - v1[0]) * px_per_x;
        let dy_px = (v0[1] - v1[1]) * px_per_y;
        let width_px = (dx_px * dx_px + dy_px * dy_px).sqrt();
        assert!(
            (width_px - 1.0).abs() < 0.05,
            "expected ~1px stroke, got {width_px}"
        );
    }

    #[test]
    fn viewport_stroke_width_uses_visible_view_bounds_when_zoomed() {
        let x = vec![0.0, 500.0];
        let y = vec![0.0, 0.0];
        let mut plot = LinePlot::new(x, y).unwrap();
        plot.set_line_width(2.0);
        let viewport = (1000, 500);
        let view_bounds = (0.0, 30.0, -1.0, 1.0);

        let render_data = plot.render_data_with_viewport_and_view_bounds(
            Some(viewport),
            Some(view_bounds),
            (false, false),
        );

        assert_eq!(render_data.pipeline_type, PipelineType::Triangles);
        let v0 = render_data.vertices[0].position;
        let v1 = render_data.vertices[1].position;
        let px_per_y = viewport.1 as f32 / (view_bounds.3 - view_bounds.2) as f32;
        let width_px = (v0[1] - v1[1]).abs() * px_per_y;
        assert!(
            (width_px - 2.0).abs() < 0.05,
            "expected zoomed stroke to remain ~2px, got {width_px}"
        );
    }

    #[test]
    fn viewport_stroke_on_log_axes_keeps_pixel_width_and_positive_vertices() {
        // A steep power law spanning four decades on both axes.
        let x: Vec<f64> = (0..=40)
            .map(|i| 10f64.powf(1.0 + i as f64 * 0.05))
            .collect();
        let y: Vec<f64> = x.iter().map(|v| 1.0 / (v * v)).collect();
        let mut plot = LinePlot::new(x, y).unwrap();
        plot.set_line_width(2.0);
        let viewport = (400, 400);
        let view_bounds = (10.0, 1000.0, 1e-6, 1e-2);

        let render_data = plot.render_data_with_viewport_and_view_bounds(
            Some(viewport),
            Some(view_bounds),
            (true, true),
        );

        // 400 px over two decades of x and four decades of y.
        let to_px = |p: [f32; 3]| {
            (
                ((p[0] as f64).log10() - 1.0) * 200.0,
                ((p[1] as f64).log10() + 6.0) * 100.0,
            )
        };
        assert!(!render_data.vertices.is_empty());
        for v in &render_data.vertices {
            assert!(v.position[0] > 0.0 && v.position[1] > 0.0);
        }
        // The first quad's two start corners sit a full stroke width apart in log-pixel space.
        let (ax, ay) = to_px(render_data.vertices[0].position);
        let (bx, by) = to_px(render_data.vertices[1].position);
        let width_px = ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt();
        assert!(
            (width_px - 2.0).abs() < 0.05,
            "expected ~2px stroke on log axes, got {width_px}"
        );
    }

    #[test]
    fn viewport_stroke_on_log_axes_breaks_at_non_positive_values() {
        let x = vec![1.0, 10.0, 100.0, 1000.0];
        let y = vec![1.0, -1.0, 1.0, 10.0];
        let mut plot = LinePlot::new(x, y).unwrap();
        plot.set_line_width(2.0);

        let render_data = plot.render_data_with_viewport_and_view_bounds(
            Some((400, 400)),
            Some((1.0, 1000.0, 0.1, 10.0)),
            (true, true),
        );

        // Only the segment from x = 100 to x = 1000 can be drawn.
        assert!(!render_data.vertices.is_empty());
        for v in &render_data.vertices {
            assert!(
                v.position[0] >= 90.0 && v.position[1] > 0.0,
                "{:?}",
                v.position
            );
        }
    }
}
