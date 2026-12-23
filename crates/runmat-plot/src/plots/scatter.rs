//! Scatter plot implementation
//!
//! High-performance scatter plotting with GPU acceleration.

use crate::context::shared_wgpu_context;
use crate::core::{
    vertex_utils, BoundingBox, DrawCall, GpuVertexBuffer, Material, PipelineType, RenderData,
    Vertex,
};
use crate::gpu::scatter2::Scatter2GpuInputs;
use crate::gpu::util::readback_scalar_buffer_f64_typed;
use crate::plots::surface::ColorMap;
use crate::plots::{NumericPlotData, PlotDataExportError};
use glam::{Vec3, Vec4};
use runmat_value::NumericStorage;

pub type HostScatterData = (Vec<f64>, Vec<f64>);

/// Convert marker area in typographic points squared to the rendered diameter.
pub fn marker_area_points2_to_diameter_px(area_points2: f64) -> f32 {
    (area_points2.max(0.1).sqrt() as f32 * (96.0_f32 / 72.0_f32)).max(1.0)
}

/// High-performance GPU-accelerated scatter plot
#[derive(Debug, Clone)]
pub struct ScatterPlot {
    /// Authoritative host source values. GPU-backed plots retain their source
    /// buffers in `gpu_inputs` instead.
    source_x: Option<NumericPlotData>,
    source_y: Option<NumericPlotData>,
    swarm: bool,
    bubbles: Option<Vec<f64>>,
    pub theta_data: Option<Vec<f64>>,
    pub r_data: Option<Vec<f64>>,

    /// Visual styling
    pub color: Vec4,
    pub edge_color: Vec4,
    pub edge_thickness: f32,
    pub marker_size: f32,
    pub marker_style: MarkerStyle,
    pub per_point_sizes: Option<Vec<f32>>, // pixel diameters per point
    pub per_point_colors: Option<Vec<Vec4>>, // per-point RGBA
    pub color_values: Option<Vec<f64>>,    // scalar values mapped by colormap
    pub color_limits: Option<(f64, f64)>,
    pub colormap: ColorMap,
    pub filled: bool,
    pub edge_color_from_vertex_colors: bool,

    /// Metadata
    pub label: Option<String>,
    pub visible: bool,

    /// Generated rendering data (cached)
    vertices: Option<Vec<Vertex>>,
    bounds: Option<BoundingBox>,
    dirty: bool,
    gpu_vertices: Option<GpuVertexBuffer>,
    gpu_point_count: Option<usize>,
    gpu_inputs: Option<Scatter2GpuInputs>,
    gpu_has_per_point_sizes: bool,
    gpu_has_per_point_colors: bool,
}

/// Marker styles for scatter plots
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkerStyle {
    Circle,
    Square,
    Triangle,
    Diamond,
    Plus,
    Cross,
    Star,
    Hexagon,
}

impl Default for MarkerStyle {
    fn default() -> Self {
        Self::Circle
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ScatterGpuStyle {
    pub color: Vec4,
    pub edge_color: Vec4,
    pub edge_thickness: f32,
    pub marker_size: f32,
    pub marker_style: MarkerStyle,
    pub filled: bool,
    pub has_per_point_sizes: bool,
    pub has_per_point_colors: bool,
    pub edge_from_vertex_colors: bool,
}

impl ScatterPlot {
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
                    "scatter plot has partial CPU source data",
                ))
            }
        }

        if let Some(inputs) = &self.gpu_inputs {
            let context = shared_wgpu_context().ok_or(PlotDataExportError::SourceUnavailable(
                "scatter plot has GPU source data but no shared WGPU context is installed",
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
                "scatter plot has GPU render vertices but no exportable source data",
            ));
        }

        Ok(None)
    }

    /// Create a new scatter plot with data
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
            source_x: Some(x_data),
            source_y: Some(y_data),
            swarm: false,
            bubbles: None,
            theta_data: None,
            r_data: None,
            color: Vec4::new(1.0, 0.2, 0.2, 1.0), // Brighter red
            edge_color: Vec4::new(0.0, 0.0, 0.0, 1.0),
            edge_thickness: 1.0,
            marker_size: 12.0,
            marker_style: MarkerStyle::default(),
            per_point_sizes: None,
            per_point_colors: None,
            color_values: None,
            color_limits: None,
            colormap: ColorMap::Parula,
            filled: false,
            edge_color_from_vertex_colors: false,
            label: None,
            visible: true,
            vertices: None,
            bounds: None,
            dirty: true,
            gpu_vertices: None,
            gpu_point_count: None,
            gpu_inputs: None,
            gpu_has_per_point_sizes: false,
            gpu_has_per_point_colors: false,
        })
    }

    /// Build a scatter plot directly from a GPU vertex buffer to avoid CPU copies.
    pub fn from_gpu_buffer(
        buffer: GpuVertexBuffer,
        point_count: usize,
        bounds: BoundingBox,
        style: ScatterGpuStyle,
    ) -> Self {
        Self {
            source_x: None,
            source_y: None,
            swarm: false,
            bubbles: None,
            theta_data: None,
            r_data: None,
            color: style.color,
            edge_color: style.edge_color,
            edge_thickness: style.edge_thickness,
            marker_size: style.marker_size,
            marker_style: style.marker_style,
            per_point_sizes: None,
            per_point_colors: None,
            color_values: None,
            color_limits: None,
            colormap: ColorMap::Parula,
            filled: style.filled,
            edge_color_from_vertex_colors: style.edge_from_vertex_colors,
            label: None,
            visible: true,
            vertices: None,
            bounds: Some(bounds),
            dirty: false,
            gpu_vertices: Some(buffer),
            gpu_point_count: Some(point_count),
            gpu_inputs: None,
            gpu_has_per_point_sizes: style.has_per_point_sizes,
            gpu_has_per_point_colors: style.has_per_point_colors,
        }
    }

    pub fn with_gpu_source_inputs(mut self, inputs: Scatter2GpuInputs) -> Self {
        self.gpu_inputs = Some(inputs);
        self
    }

    pub fn with_polar_data(mut self, theta: Vec<f64>, r: Vec<f64>) -> Self {
        self.theta_data = Some(theta);
        self.r_data = Some(r);
        self
    }

    fn invalidate_gpu_vertices(&mut self) {
        self.gpu_vertices = None;
        self.gpu_point_count = None;
    }

    fn clear_gpu_source_inputs(&mut self) {
        self.gpu_inputs = None;
        self.gpu_has_per_point_sizes = false;
        self.gpu_has_per_point_colors = false;
    }

    /// Create a scatter plot with custom styling
    pub fn with_style(mut self, color: Vec4, marker_size: f32, marker_style: MarkerStyle) -> Self {
        self.color = color;
        self.marker_size = marker_size;
        self.marker_style = marker_style;
        self.dirty = true;
        self.invalidate_gpu_vertices();
        self.gpu_has_per_point_sizes = false;
        self.gpu_has_per_point_colors = false;
        self
    }

    /// Set the plot label for legends
    pub fn with_label<S: Into<String>>(mut self, label: S) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Set marker face color
    pub fn set_face_color(&mut self, color: Vec4) {
        self.color = color;
        self.dirty = true;
        self.invalidate_gpu_vertices();
    }
    /// Set marker edge color
    pub fn set_edge_color(&mut self, color: Vec4) {
        self.edge_color = color;
        self.dirty = true;
        self.invalidate_gpu_vertices();
    }
    pub fn set_edge_color_from_vertex(&mut self, enabled: bool) {
        self.edge_color_from_vertex_colors = enabled;
    }
    /// Set marker edge thickness (pixels)
    pub fn set_edge_thickness(&mut self, px: f32) {
        self.edge_thickness = px.max(0.0);
        self.dirty = true;
        self.invalidate_gpu_vertices();
    }
    pub fn set_sizes(&mut self, sizes: Vec<f32>) {
        self.per_point_sizes = Some(sizes);
        self.dirty = true;
        self.invalidate_gpu_vertices();
        self.gpu_has_per_point_sizes = false;
    }
    pub fn set_colors(&mut self, colors: Vec<Vec4>) {
        self.per_point_colors = Some(colors);
        self.dirty = true;
        self.invalidate_gpu_vertices();
        self.gpu_has_per_point_colors = false;
    }
    pub fn set_color_values(&mut self, values: Vec<f64>, limits: Option<(f64, f64)>) {
        self.color_values = Some(values);
        self.color_limits = limits;
        self.dirty = true;
        self.invalidate_gpu_vertices();
        self.gpu_has_per_point_colors = false;
    }
    pub fn with_colormap(mut self, cmap: ColorMap) -> Self {
        self.colormap = cmap;
        self.dirty = true;
        self.invalidate_gpu_vertices();
        self
    }

    /// Map scalar color data (`C`) through `cmap`; RGB colors are left as they are.
    pub fn recolor_with_colormap(&mut self, cmap: &ColorMap) {
        if self.color_values.is_none() {
            return;
        }
        self.per_point_colors = None;
        self.colormap = cmap.clone();
        self.dirty = true;
        self.invalidate_gpu_vertices();
        self.gpu_has_per_point_colors = false;
    }
    pub fn set_filled(&mut self, filled: bool) {
        self.filled = filled;
        self.dirty = true;
        self.invalidate_gpu_vertices();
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

        self.source_x = Some(x_data);
        self.source_y = Some(y_data);
        self.theta_data = None;
        self.r_data = None;
        self.dirty = true;
        self.invalidate_gpu_vertices();
        self.clear_gpu_source_inputs();
        Ok(())
    }

    /// Set the color of the markers
    pub fn set_color(&mut self, color: Vec4) {
        self.color = color;
        self.dirty = true;
        self.invalidate_gpu_vertices();
    }

    /// Set the marker size
    pub fn set_marker_size(&mut self, size: f32) {
        self.marker_size = size.max(0.1); // Minimum marker size
        self.dirty = true;
        self.invalidate_gpu_vertices();
    }

    /// Set the marker style
    pub fn set_marker_style(&mut self, style: MarkerStyle) {
        self.marker_style = style;
        self.dirty = true;
        self.invalidate_gpu_vertices();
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
            self.gpu_point_count.unwrap_or(0)
        }
    }

    /// Check if the plot has no data
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn source_data(&self) -> (Option<&NumericPlotData>, Option<&NumericPlotData>) {
        (self.source_x.as_ref(), self.source_y.as_ref())
    }

    pub fn host_xy_f64(&self) -> Result<Option<HostScatterData>, String> {
        match (&self.source_x, &self.source_y) {
            (Some(x), Some(y)) if x.len() == y.len() => {
                Ok(Some((x.materialize_f64(), y.materialize_f64())))
            }
            (None, None) => Ok(None),
            (x, y) => Err(format!(
                "scatter plot has partial CPU source data: x has {} values, y has {} values",
                x.as_ref().map_or(0, NumericPlotData::len),
                y.as_ref().map_or(0, NumericPlotData::len)
            )),
        }
    }

    pub fn chart_type(&self) -> &'static str {
        if self.bubbles.is_some() {
            "bubblechart"
        } else {
            "scatter"
        }
    }

    pub fn bubble_data(&self) -> Option<&[f64]> {
        self.bubbles.as_deref()
    }

    /// Interpolate area, keeping raw sizes separate from display diameters.
    pub fn set_bubble_data(&mut self, values: Vec<f64>) {
        let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sizes = values
            .iter()
            .map(|&v| {
                let ratio = if lo == hi {
                    0.5
                } else if (hi - lo).is_finite() {
                    (v - lo) / (hi - lo)
                } else {
                    (v * 0.5 - lo * 0.5) / (hi * 0.5 - lo * 0.5)
                };
                marker_area_points2_to_diameter_px(9. + ratio * (2500. - 9.))
            })
            .collect::<Vec<_>>();
        if let [size] = sizes.as_slice() {
            self.per_point_sizes = None;
            self.set_marker_size(*size);
        } else {
            self.set_sizes(sizes);
        }
        self.bubbles = Some(values);
    }

    /// Apply density jitter only to display coordinates. XData and YData
    /// continue to expose the original samples, even after a redraw.
    pub fn enable_swarm(&mut self) {
        self.swarm = true;
        self.bounds = None;
        self.dirty = true;
    }

    pub fn display_xy_f64(&self) -> Result<Option<HostScatterData>, String> {
        let mut coordinates = self.host_xy_f64()?;
        if self.swarm {
            if let Some((x, y)) = &mut coordinates {
                swarm_positions(x, y);
            }
        }
        Ok(coordinates)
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
                .display_xy_f64()
                .expect("validated scatter host source")
                .unwrap_or_default();
            let base_color = self.color;
            if self.per_point_colors.is_some() || self.color_values.is_some() { /* vertex color takes precedence; shader blends by face alpha */
            }
            let mut verts = vertex_utils::create_scatter_plot(&x_data, &y_data, base_color);
            // per-point colors
            if let Some(ref colors) = self.per_point_colors {
                let m = colors.len().min(verts.len());
                for i in 0..m {
                    verts[i].color = colors[i].to_array();
                }
            } else if let Some(ref vals) = self.color_values {
                let n = verts.len();
                let (mut cmin, mut cmax) = if let Some(lims) = self.color_limits {
                    lims
                } else {
                    let mut lo = f64::INFINITY;
                    let mut hi = f64::NEG_INFINITY;
                    for &v in vals {
                        if v.is_finite() {
                            if v < lo {
                                lo = v;
                            }
                            if v > hi {
                                hi = v;
                            }
                        }
                    }
                    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                        (0.0, 1.0)
                    } else {
                        (lo, hi)
                    }
                };
                if !(cmin.is_finite() && cmax.is_finite()) || cmax <= cmin {
                    cmin = 0.0;
                    cmax = 1.0;
                }
                let denom = (cmax - cmin).max(f64::EPSILON);
                for (i, vert) in verts.iter_mut().enumerate().take(n) {
                    let t = ((vals[i] - cmin) / denom) as f32;
                    let rgb = self.colormap.map_value(t);
                    vert.color = [rgb.x, rgb.y, rgb.z, 1.0];
                }
            }
            // Store marker size in normal.z for direct point expansion
            if let Some(ref sizes) = self.per_point_sizes {
                for (i, vert) in verts.iter_mut().enumerate() {
                    let s = sizes.get(i).copied().unwrap_or(self.marker_size);
                    vert.normal[2] = s.max(1.0);
                }
            } else {
                for v in &mut verts {
                    v.normal[2] = self.marker_size.max(1.0);
                }
            }
            self.vertices = Some(verts);
            self.dirty = false;
        }
        self.vertices.as_ref().unwrap()
    }

    /// Get the bounding box of the data
    pub fn bounds(&mut self) -> BoundingBox {
        if self.gpu_vertices.is_some() {
            return self.bounds.unwrap_or_default();
        }
        if self.dirty || self.bounds.is_none() {
            let (x_data, y_data) = self
                .display_xy_f64()
                .expect("validated scatter host source")
                .unwrap_or_default();
            let points: Vec<Vec3> = x_data
                .iter()
                .zip(y_data.iter())
                .map(|(&x, &y)| Vec3::new(x as f32, y as f32, 0.0))
                .collect();
            self.bounds = Some(BoundingBox::from_points(&points));
        }
        self.bounds.unwrap()
    }

    /// Generate complete render data for the graphics pipeline
    pub fn render_data(&mut self) -> RenderData {
        let using_gpu = self.gpu_vertices.is_some();
        let gpu_vertices = self.gpu_vertices.clone();
        let bounds = self.bounds();
        let (vertices, vertex_count) = if using_gpu {
            let count = self
                .gpu_point_count
                .or_else(|| gpu_vertices.as_ref().map(|buf| buf.vertex_count))
                .unwrap_or(0);
            (Vec::new(), count)
        } else {
            let verts = self.generate_vertices().clone();
            let count = verts.len();
            (verts, count)
        };

        let mut material = Material {
            albedo: self.color,
            ..Default::default()
        };
        // If vertex colors vary across points, prefer per-vertex colors (alpha=0)
        let is_multi_color = if using_gpu {
            self.gpu_has_per_point_colors
                || self.per_point_colors.is_some()
                || self.color_values.is_some()
        } else if vertices.is_empty() {
            false
        } else {
            let first = vertices[0].color;
            vertices.iter().any(|v| v.color != first)
        };
        if is_multi_color {
            material.albedo.w = 0.0;
        } else if self.filled {
            material.albedo.w = 1.0;
        }
        material.emissive = self.edge_color; // stash edge color
        material.roughness = self.edge_thickness; // stash thickness in roughness
        material.metallic = match self.marker_style {
            MarkerStyle::Circle => 0.0,
            MarkerStyle::Square => 1.0,
            MarkerStyle::Triangle => 2.0,
            MarkerStyle::Diamond => 3.0,
            MarkerStyle::Plus => 4.0,
            MarkerStyle::Cross => 5.0,
            MarkerStyle::Star => 6.0,
            MarkerStyle::Hexagon => 7.0,
        };
        let has_vertex_colors = if using_gpu {
            self.gpu_has_per_point_colors
        } else {
            self.per_point_colors.is_some() || self.color_values.is_some()
        };
        let use_vertex_edge_color = self.edge_color_from_vertex_colors && has_vertex_colors;
        material.emissive.w = if use_vertex_edge_color { 0.0 } else { 1.0 };

        let draw_call = DrawCall {
            vertex_offset: 0,
            vertex_count,
            index_offset: None,
            index_count: None,
            instance_count: 1,
        };

        RenderData {
            pipeline_type: PipelineType::Points,
            vertices,
            indices: None,
            gpu_vertices,
            bounds: Some(bounds),
            material,
            draw_calls: vec![draw_call],
            image: None,
        }
    }

    /// Get plot statistics for debugging
    pub fn statistics(&self) -> PlotStatistics {
        let (min_x, max_x, min_y, max_y) = if self.source_x.is_some() {
            let (x_data, y_data) = self
                .host_xy_f64()
                .expect("validated scatter host source")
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
            (min_x, max_x, min_y, max_y)
        } else if let Some(bounds) = &self.bounds {
            (
                bounds.min.x as f64,
                bounds.max.x as f64,
                bounds.min.y as f64,
                bounds.max.y as f64,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        PlotStatistics {
            point_count: self.len(),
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
            + self.gpu_point_count.unwrap_or(0) * std::mem::size_of::<Vertex>()
    }

    pub(crate) fn retained_snapshot_bytes(&self) -> Option<usize> {
        let mut total = self.label.as_ref().map_or(0, String::capacity);
        crate::plots::clone_budget::add(&mut total, self.colormap.retained_snapshot_bytes()?)?;
        for source in [&self.source_x, &self.source_y].into_iter().flatten() {
            crate::plots::clone_budget::add(&mut total, source.retained_snapshot_bytes()?)?;
        }
        for len in [
            self.theta_data.as_ref().map_or(0, Vec::capacity),
            self.r_data.as_ref().map_or(0, Vec::capacity),
            self.color_values.as_ref().map_or(0, Vec::capacity),
        ] {
            crate::plots::clone_budget::add(
                &mut total,
                crate::plots::clone_budget::vec::<f64>(len)?,
            )?;
        }
        crate::plots::clone_budget::add(
            &mut total,
            crate::plots::clone_budget::vec::<f32>(
                self.per_point_sizes.as_ref().map_or(0, Vec::capacity),
            )?,
        )?;
        crate::plots::clone_budget::add(
            &mut total,
            crate::plots::clone_budget::vec::<Vec4>(
                self.per_point_colors.as_ref().map_or(0, Vec::capacity),
            )?,
        )?;
        crate::plots::clone_budget::add(
            &mut total,
            crate::plots::clone_budget::vec::<Vertex>(
                self.vertices.as_ref().map_or(0, Vec::capacity),
            )?,
        )?;
        Some(total)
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

/// MATLAB-compatible scatter plot creation utilities
pub mod matlab_compat {
    use super::*;

    /// Create a simple scatter plot (equivalent to MATLAB's `scatter(x, y)`)
    pub fn scatter(x: Vec<f64>, y: Vec<f64>) -> Result<ScatterPlot, String> {
        ScatterPlot::new(x, y)
    }

    /// Create a scatter plot with specified color and size (`scatter(x, y, size, color)`)
    pub fn scatter_with_style(
        x: Vec<f64>,
        y: Vec<f64>,
        size: f32,
        color: &str,
    ) -> Result<ScatterPlot, String> {
        let color_vec = parse_matlab_color(color)?;
        Ok(ScatterPlot::new(x, y)?.with_style(color_vec, size, MarkerStyle::Circle))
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

// A binned Gaussian kernel bounds the cost for large groups. A base-two
// low-discrepancy sequence spreads ties without consuming the user's RNG.
fn swarm_positions(x: &mut [f64], y: &[f64]) {
    let mut indices: Vec<_> = (0..x.len())
        .filter(|&i| x[i].is_finite() && y[i].is_finite())
        .collect();
    indices.sort_by(|&a, &b| {
        x[a].partial_cmp(&x[b])
            .unwrap()
            .then_with(|| y[a].total_cmp(&y[b]))
    });
    let spacing = indices
        .windows(2)
        .map(|w| x[w[1]] - x[w[0]])
        .filter(|&v| v > 0.0)
        .fold(f64::INFINITY, f64::min);
    let width = if spacing.is_finite() {
        0.9 * spacing
    } else {
        0.9
    };
    let mut remaining = indices.as_slice();
    while let Some(&first) = remaining.first() {
        let end = remaining.iter().take_while(|&&i| x[i] == x[first]).count();
        let group = &remaining[..end];
        remaining = &remaining[end..];
        if group.len() < 2 {
            continue;
        }
        let center = x[group[0]];
        let low = y[group[0]];
        let high = y[*group.last().unwrap()];
        if low == high {
            for (k, &i) in group.iter().enumerate() {
                x[i] = center + width * ((k as f64 + 0.5) / group.len() as f64 - 0.5);
            }
            continue;
        }
        let scale = low.abs().max(high.abs());
        let unit = |v: f64| {
            if (high - low).is_finite() {
                (v - low) / (high - low)
            } else {
                (v / scale - low / scale) / (high / scale - low / scale)
            }
        };
        const BINS: usize = 128;
        let bin = |i: usize| (unit(y[i]) * (BINS - 1) as f64).round() as usize;
        let mut histogram = [0usize; BINS];
        let mut mean = 0.;
        let mut m2 = 0.;
        for (k, &i) in group.iter().enumerate() {
            histogram[bin(i)] += 1;
            let v = unit(y[i]);
            let delta = v - mean;
            mean += delta / (k + 1) as f64;
            m2 += delta * (v - mean);
        }
        let n = group.len() as f64;
        let bandwidth = (1.06 * (m2 / (n - 1.)).sqrt() * n.powf(-0.2) * (BINS - 1) as f64).max(1.);
        let mut density = [0_f64; BINS];
        let mut peak = 0_f64;
        for (a, &count) in histogram.iter().enumerate() {
            if count == 0 {
                continue;
            }
            for (b, &weight) in histogram.iter().enumerate() {
                if weight == 0 {
                    continue;
                }
                let distance = a.abs_diff(b) as f64 / bandwidth;
                density[a] += weight as f64 * (-0.5 * distance * distance).exp();
            }
            peak = peak.max(density[a]);
        }
        for (k, &i) in group.iter().enumerate() {
            let u = ((k + 2) as u32).reverse_bits() as f64 / 4294967296.0;
            x[i] = center + width * (u - 0.5) * density[bin(i)] / peak;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scatter_plot_creation() {
        let x = vec![0.0, 1.0, 2.0, 3.0];
        let y = vec![0.0, 1.0, 4.0, 9.0];

        let plot = ScatterPlot::new(x.clone(), y.clone()).unwrap();

        assert_eq!(plot.host_xy_f64().unwrap(), Some((x, y)));
        assert_eq!(plot.len(), 4);
        assert!(!plot.is_empty());
        assert!(plot.visible);
    }

    #[test]
    fn swarm_offsets_are_stable_and_leave_source_coordinates_intact() {
        let x = vec![1., 1., 1., 1., 3., 3.];
        let y = vec![2., 2., 2., 20., 0., f64::NAN];
        let mut plot = ScatterPlot::new(x.clone(), y).unwrap();
        plot.enable_swarm();
        let (display, _) = plot.display_xy_f64().unwrap().unwrap();
        assert_ne!(display[0], display[1]);
        assert!((display[0] - 1.).abs() > (display[3] - 1.).abs());
        assert!(display[..4].iter().all(|v| (v - 1.).abs() < 0.9));
        assert_eq!(&display[4..], &[3., 3.]);
        assert_eq!(plot.host_xy_f64().unwrap().unwrap().0, x);
        assert_eq!(plot.display_xy_f64().unwrap().unwrap().0, display);
        plot.update_data(vec![1., 2.], vec![5., 5.]).unwrap();
        assert_eq!(plot.display_xy_f64().unwrap().unwrap().0, vec![1., 2.]);
    }

    #[test]
    fn bubble_sizes_preserve_input_and_scale_area() {
        let mut plot = ScatterPlot::new(vec![1., 2., 3.], vec![1., 2., 3.]).unwrap();
        plot.set_bubble_data(vec![10., 15., 20.]);
        assert_eq!(plot.bubble_data().unwrap(), &[10., 15., 20.]);
        let d = plot.per_point_sizes.as_ref().unwrap();
        assert!((d[0] - 4.).abs() < 1e-5 && (d[2] - 50. * 96. / 72.).abs() < 1e-5);
        assert!((d[1] * d[1] - (d[0] * d[0] + d[2] * d[2]) * 0.5).abs() < 0.001);
        plot.set_bubble_data(vec![42.]);
        assert!(plot.per_point_sizes.is_none() && plot.marker_size.is_finite());
    }

    #[test]
    fn test_scatter_plot_styling() {
        let x = vec![0.0, 1.0, 2.0];
        let y = vec![1.0, 2.0, 1.5];
        let color = Vec4::new(0.0, 1.0, 0.0, 1.0);

        let plot = ScatterPlot::new(x, y)
            .unwrap()
            .with_style(color, 5.0, MarkerStyle::Square)
            .with_label("Test Scatter");

        assert_eq!(plot.color, color);
        assert_eq!(plot.marker_size, 5.0);
        assert_eq!(plot.marker_style, MarkerStyle::Square);
        assert_eq!(plot.label, Some("Test Scatter".to_string()));
    }

    #[test]
    fn test_scatter_plot_render_data() {
        let x = vec![0.0, 1.0, 2.0];
        let y = vec![1.0, 2.0, 1.0];

        let mut plot = ScatterPlot::new(x, y).unwrap();
        let render_data = plot.render_data();

        assert_eq!(render_data.pipeline_type, PipelineType::Points);
        assert_eq!(render_data.vertices.len(), 3); // One vertex per point
        assert!(render_data.indices.is_none());
        assert_eq!(render_data.draw_calls.len(), 1);
    }

    #[test]
    fn test_matlab_compat_scatter() {
        use super::matlab_compat::*;

        let x = vec![0.0, 1.0];
        let y = vec![0.0, 1.0];

        let basic_scatter = scatter(x.clone(), y.clone()).unwrap();
        assert_eq!(basic_scatter.len(), 2);

        let styled_scatter = scatter_with_style(x.clone(), y.clone(), 5.0, "g").unwrap();
        assert_eq!(styled_scatter.color, Vec4::new(0.0, 1.0, 0.0, 1.0));
        assert_eq!(styled_scatter.marker_size, 5.0);
    }

    #[test]
    fn empty_scatter_draws_nothing() {
        // scatter([], []) is valid MATLAB: a scatter object with no points.
        let mut plot = ScatterPlot::new(Vec::new(), Vec::new()).unwrap();
        let render = plot.render_data();
        assert!(render.vertices.is_empty());
        let _ = plot.bounds();
    }
}
