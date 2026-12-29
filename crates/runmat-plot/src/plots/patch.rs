//! MATLAB-compatible polygon patch plot implementation.

use crate::core::{AlphaMode, BoundingBox, DrawCall, Material, PipelineType, RenderData, Vertex};
use crate::geometry::stroke3d::{tessellate_polyline, StrokeCap3D, StrokeStyle3D};
use crate::plots::line::LineStyle;
use crate::plots::surface::{ColorMap, SurfaceColorMapping};
use crate::plots::NumericPlotData;
use glam::{Vec2, Vec3, Vec4};

const TRIANGULATION_EPSILON: f32 = 1.0e-6;

const POINTS_TO_PX: f32 = 96.0 / 72.0;

#[path = "patch/color_data.rs"]
mod color_data;
use color_data::{is_vector_shape, PatchColorContext, PatchColorLayout};

pub type PatchSourceData<'a> = (
    Option<&'a NumericPlotData>,
    Option<&'a NumericPlotData>,
    Option<&'a NumericPlotData>,
    Option<&'a NumericPlotData>,
    Option<&'a NumericPlotData>,
    Option<&'a NumericPlotData>,
);

#[derive(Debug, Default)]
pub struct PatchSourceDataOwned {
    pub x: Option<NumericPlotData>,
    pub y: Option<NumericPlotData>,
    pub z: Option<NumericPlotData>,
    pub colors: Option<NumericPlotData>,
    pub color_kind: PatchColorSourceKind,
    pub faces: Option<NumericPlotData>,
    pub vertices: Option<NumericPlotData>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchFaceColorMode {
    Color,
    Flat,
    Interp,
    None,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PatchColorSourceKind {
    #[default]
    FaceVertex,
    CoordinateGrid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchEdgeColorMode {
    Color,
    Flat,
    None,
}

#[derive(Debug, Clone)]
pub struct PatchPlot {
    // Keep data-space geometry at source precision across scene copies.
    rectangle: Option<([f64; 4], [f64; 2])>,
    vertices: Vec<Vec3>,
    faces: Vec<Vec<usize>>,
    face_color: Vec4,
    edge_color: Vec4,
    face_color_mode: PatchFaceColorMode,
    edge_color_mode: PatchEdgeColorMode,
    face_alpha: f32,
    edge_alpha: f32,
    line_width: f32,
    label: Option<String>,
    visible: bool,
    face_vertices: Option<Vec<Vertex>>,
    face_indices: Option<Vec<u32>>,
    edge_vertices: Option<Vec<Vertex>>,
    bounds: Option<BoundingBox>,
    force_3d: bool,
    dirty: bool,
    x_data: Option<NumericPlotData>,
    y_data: Option<NumericPlotData>,
    z_data: Option<NumericPlotData>,
    c_data: Option<NumericPlotData>,
    color_layout: Option<PatchColorLayout>,
    color_source_kind: PatchColorSourceKind,
    color_source_indices: Option<Vec<usize>>,
    color_map: ColorMap,
    color_map_length: usize,
    color_limits: Option<(f64, f64)>,
    color_mapping: SurfaceColorMapping,
    faces_data: Option<NumericPlotData>,
    vertices_data: Option<NumericPlotData>,
}

impl PatchPlot {
    pub fn rectangle_geometry(&self) -> Option<([f64; 4], [f64; 2])> {
        self.rectangle
    }
    pub fn rectangle(position: [f64; 4], curvature: [f64; 2]) -> Result<Self, String> {
        let [x, y, w, h] = position;
        if !position.iter().all(|v| v.is_finite())
            || w <= 0.
            || h <= 0.
            || !curvature.iter().all(|v| (0.0..=1.0).contains(v))
        {
            return Err("rectangle requires finite coordinates, positive dimensions and curvature between zero and one".into());
        }
        let rx = w * curvature[0] / 2.;
        let ry = h * curvature[1] / 2.;
        let mut vertices = Vec::new();
        if rx == 0. || ry == 0. {
            for (a, b) in [(x, y), (x + w, y), (x + w, y + h), (x, y + h)] {
                vertices.push(Vec3::new(a as f32, b as f32, 0.));
            }
        } else {
            for (quadrant, (cx, cy)) in [
                (x + w - rx, y + h - ry),
                (x + rx, y + h - ry),
                (x + rx, y + ry),
                (x + w - rx, y + ry),
            ]
            .into_iter()
            .enumerate()
            {
                for step in 0..=24 {
                    let a = (quadrant * 24 + step) as f64 * std::f64::consts::FRAC_PI_2 / 24.;
                    // Use exact cardinal points to avoid slivers at ellipse seams.
                    let (sine, cosine) = if step == 0 || step == 24 {
                        [(0., 1.), (1., 0.), (0., -1.), (-1., 0.)][(quadrant + step / 24) % 4]
                    } else {
                        a.sin_cos()
                    };
                    let point = Vec3::new((cx + rx * cosine) as f32, (cy + ry * sine) as f32, 0.);
                    if vertices.last() != Some(&point) {
                        vertices.push(point);
                    }
                }
            }
            if vertices.len() > 1 && vertices.first() == vertices.last() {
                vertices.pop();
            }
        }
        let face = (0..vertices.len()).collect();
        let mut plot = Self::new(vertices, vec![face])?;
        plot.rectangle = Some((position, curvature));
        plot.set_face_color_mode(PatchFaceColorMode::None);
        Ok(plot)
    }
    pub fn set_rectangle_geometry(
        &mut self,
        position: [f64; 4],
        curvature: [f64; 2],
    ) -> Result<(), String> {
        let geometry = Self::rectangle(position, curvature)?;
        self.vertices = geometry.vertices;
        self.faces = geometry.faces;
        self.rectangle = geometry.rectangle;
        self.mark_dirty();
        Ok(())
    }

    pub fn new(vertices: Vec<Vec3>, faces: Vec<Vec<usize>>) -> Result<Self, String> {
        if vertices.is_empty() {
            return Err("patch: Vertices must not be empty".to_string());
        }
        validate_finite_vertices(&vertices)?;
        let faces = normalize_faces(faces);
        if faces.is_empty() {
            return Err("patch: Faces must contain at least one polygon".to_string());
        }
        validate_faces(&vertices, &faces)?;
        Ok(Self {
            rectangle: None,
            vertices,
            faces,
            face_color: Vec4::new(0.0, 0.447, 0.741, 1.0),
            edge_color: Vec4::new(0.0, 0.0, 0.0, 1.0),
            face_color_mode: PatchFaceColorMode::Color,
            edge_color_mode: PatchEdgeColorMode::Color,
            face_alpha: 1.0,
            edge_alpha: 1.0,
            line_width: 0.5,
            label: None,
            visible: true,
            face_vertices: None,
            face_indices: None,
            edge_vertices: None,
            bounds: None,
            force_3d: false,
            dirty: true,
            x_data: None,
            y_data: None,
            z_data: None,
            c_data: None,
            color_layout: None,
            color_source_kind: PatchColorSourceKind::FaceVertex,
            color_source_indices: None,
            color_map: ColorMap::Parula,
            color_map_length: 256,
            color_limits: None,
            color_mapping: SurfaceColorMapping::Scaled,
            faces_data: None,
            vertices_data: None,
        })
    }

    pub fn vertices(&self) -> &[Vec3] {
        &self.vertices
    }

    pub fn source_data(&self) -> PatchSourceData<'_> {
        (
            self.x_data.as_ref(),
            self.y_data.as_ref(),
            self.z_data.as_ref(),
            self.c_data.as_ref(),
            self.faces_data.as_ref(),
            self.vertices_data.as_ref(),
        )
    }

    pub fn set_source_data(&mut self, source: PatchSourceDataOwned) -> Result<(), String> {
        let PatchSourceDataOwned {
            x: x_data,
            y: y_data,
            z: z_data,
            colors: c_data,
            color_kind: color_source_kind,
            faces: faces_data,
            vertices: vertices_data,
        } = source;
        let (color_layout, color_source_indices) = self.prepare_color_source(
            c_data.as_ref(),
            color_source_kind,
            x_data.as_ref(),
            y_data.as_ref(),
            z_data.as_ref(),
        )?;
        self.x_data = x_data;
        self.y_data = y_data;
        self.z_data = z_data;
        self.c_data = c_data;
        self.color_layout = color_layout;
        self.color_source_kind = color_source_kind;
        self.color_source_indices = color_source_indices;
        self.faces_data = faces_data;
        self.vertices_data = vertices_data;
        self.mark_dirty();
        Ok(())
    }

    pub fn set_color_data(&mut self, data: NumericPlotData) -> Result<(), String> {
        self.set_color_data_kind(data, PatchColorSourceKind::FaceVertex)
    }

    pub fn set_color_data_kind(
        &mut self,
        data: NumericPlotData,
        kind: PatchColorSourceKind,
    ) -> Result<(), String> {
        if data.is_empty() {
            if self.face_color_mode == PatchFaceColorMode::Interp {
                return Err("patch: interpolated faces require per-vertex color data".into());
            }
            self.c_data = None;
            self.color_layout = None;
            self.color_source_indices = None;
            self.mark_dirty();
            return Ok(());
        }
        let (layout, indices) = self.prepare_color_source(
            Some(&data),
            kind,
            self.x_data.as_ref(),
            self.y_data.as_ref(),
            self.z_data.as_ref(),
        )?;
        let layout = layout.expect("present color source has a layout");
        if !layout.supports(self.face_color_mode) {
            return Err("patch: interpolated faces require per-vertex color data".into());
        }
        self.c_data = Some(data);
        self.color_layout = Some(layout);
        self.color_source_kind = kind;
        self.color_source_indices = indices;
        self.mark_dirty();
        Ok(())
    }

    fn prepare_color_source(
        &self,
        data: Option<&NumericPlotData>,
        kind: PatchColorSourceKind,
        x: Option<&NumericPlotData>,
        y: Option<&NumericPlotData>,
        z: Option<&NumericPlotData>,
    ) -> Result<(Option<PatchColorLayout>, Option<Vec<usize>>), String> {
        let Some(data) = data else {
            return Ok((None, None));
        };
        let coordinate_shape = if kind == PatchColorSourceKind::CoordinateGrid {
            let x = x.ok_or("patch: coordinate CData requires XData")?;
            let y = y.ok_or("patch: coordinate CData requires YData")?;
            let matching = |other: &NumericPlotData| {
                other.shape() == x.shape()
                    || (is_vector_shape(other.shape())
                        && is_vector_shape(x.shape())
                        && other.len() == x.len())
            };
            if !matching(y) || z.is_some_and(|z| !matching(z)) {
                return Err("patch: coordinate CData requires matching XData/YData/ZData".into());
            }
            Some(x.shape())
        } else {
            None
        };
        let layout = PatchColorLayout::validate(
            data,
            self.faces.len(),
            self.vertices.len(),
            coordinate_shape,
        )?;
        let indices = if kind == PatchColorSourceKind::CoordinateGrid {
            let x = x.expect("coordinate source checked");
            let y = y.expect("coordinate source checked");
            let mut indices = Vec::new();
            indices
                .try_reserve_exact(x.len())
                .map_err(|_| "patch: coordinate color index allocation failed")?;
            for index in 0..x.len() {
                let usable = [Some(x), Some(y), z].into_iter().flatten().all(|source| {
                    !source
                        .storage()
                        .value_at(index)
                        .expect("matching coordinate extent")
                        .materialize_f64()
                        .is_nan()
                });
                if usable {
                    indices.push(index);
                }
            }
            if indices.len() != self.vertices.len() {
                return Err("patch: coordinate colors do not match retained vertices".into());
            }
            Some(indices)
        } else {
            None
        };
        Ok((Some(layout), indices))
    }

    pub fn color_source_kind(&self) -> PatchColorSourceKind {
        self.color_source_kind
    }

    pub fn validate_color_mode(&self) -> Result<(), String> {
        if self.face_color_mode == PatchFaceColorMode::Interp
            && !self
                .color_layout
                .is_some_and(|layout| layout.supports(self.face_color_mode))
        {
            return Err("patch: interpolated faces require per-vertex color data".into());
        }
        Ok(())
    }

    pub fn set_color_context(
        &mut self,
        color_map: ColorMap,
        color_map_length: usize,
        color_limits: Option<(f64, f64)>,
    ) {
        if self.color_map != color_map
            || self.color_map_length != color_map_length
            || self.color_limits != color_limits
        {
            self.color_map = color_map;
            self.color_map_length = color_map_length;
            self.color_limits = color_limits;
            self.mark_dirty();
        }
    }

    pub fn color_mapping(&self) -> SurfaceColorMapping {
        self.color_mapping
    }

    pub fn set_color_mapping(&mut self, mapping: SurfaceColorMapping) {
        if self.color_mapping != mapping {
            self.color_mapping = mapping;
            self.mark_dirty();
        }
    }

    pub fn faces(&self) -> &[Vec<usize>] {
        &self.faces
    }

    pub fn face_color(&self) -> Vec4 {
        self.face_color
    }

    pub fn edge_color(&self) -> Vec4 {
        self.edge_color
    }

    pub fn face_color_mode(&self) -> PatchFaceColorMode {
        self.face_color_mode
    }

    pub fn edge_color_mode(&self) -> PatchEdgeColorMode {
        self.edge_color_mode
    }

    pub fn face_alpha(&self) -> f32 {
        self.face_alpha
    }

    pub fn edge_alpha(&self) -> f32 {
        self.edge_alpha
    }

    pub fn line_width(&self) -> f32 {
        self.line_width
    }

    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    pub fn is_visible(&self) -> bool {
        self.visible
    }

    pub fn force_3d(&self) -> bool {
        self.force_3d
    }

    pub fn set_force_3d(&mut self, force_3d: bool) {
        self.force_3d = force_3d;
        self.mark_dirty();
    }

    pub fn set_vertices(&mut self, vertices: Vec<Vec3>) -> Result<(), String> {
        if vertices.is_empty() {
            return Err("patch: Vertices must not be empty".to_string());
        }
        validate_finite_vertices(&vertices)?;
        validate_faces(&vertices, &self.faces)?;
        self.vertices = vertices;
        self.mark_dirty();
        Ok(())
    }

    pub fn set_faces(&mut self, faces: Vec<Vec<usize>>) -> Result<(), String> {
        let faces = normalize_faces(faces);
        if faces.is_empty() {
            return Err("patch: Faces must contain at least one polygon".to_string());
        }
        validate_faces(&self.vertices, &faces)?;
        self.faces = faces;
        self.mark_dirty();
        Ok(())
    }

    pub fn set_face_color(&mut self, color: Vec4) {
        self.face_color = sanitize_color(color);
        self.mark_dirty();
    }

    pub fn set_edge_color(&mut self, color: Vec4) {
        self.edge_color = sanitize_color(color);
        self.mark_dirty();
    }

    pub fn set_face_color_mode(&mut self, mode: PatchFaceColorMode) {
        self.face_color_mode = mode;
        self.mark_dirty();
    }

    pub fn set_face_color_mode_checked(&mut self, mode: PatchFaceColorMode) -> Result<(), String> {
        if mode == PatchFaceColorMode::Interp
            && !self
                .color_layout
                .is_some_and(|layout| layout.supports(mode))
        {
            return Err("patch: interpolated faces require per-vertex color data".into());
        }
        self.set_face_color_mode(mode);
        Ok(())
    }

    pub fn set_edge_color_mode(&mut self, mode: PatchEdgeColorMode) {
        self.edge_color_mode = mode;
        self.mark_dirty();
    }

    pub fn set_face_alpha(&mut self, alpha: f32) {
        self.face_alpha = sanitize_alpha(alpha);
        self.mark_dirty();
    }

    pub fn set_edge_alpha(&mut self, alpha: f32) {
        self.edge_alpha = sanitize_alpha(alpha);
        self.mark_dirty();
    }

    pub fn set_line_width(&mut self, line_width: f32) {
        self.line_width = line_width.max(0.0);
        self.mark_dirty();
    }

    pub fn set_label(&mut self, label: Option<String>) {
        self.label = label;
        self.mark_dirty();
    }

    pub fn set_visible(&mut self, visible: bool) {
        self.visible = visible;
        self.mark_dirty();
    }

    pub fn mark_dirty(&mut self) {
        self.dirty = true;
        self.bounds = None;
        self.face_vertices = None;
        self.face_indices = None;
        self.edge_vertices = None;
    }

    pub fn effective_face_color(&self) -> Vec4 {
        let mut color = self.face_color;
        color.w *= self.face_alpha.clamp(0.0, 1.0);
        color
    }

    pub fn effective_edge_color(&self) -> Vec4 {
        let mut color = self.edge_color;
        color.w *= self.edge_alpha.clamp(0.0, 1.0);
        color
    }

    fn generate_face_geometry(&mut self) -> (&Vec<Vertex>, &Vec<u32>) {
        if self.dirty || self.face_vertices.is_none() || self.face_indices.is_none() {
            let mut out_vertices = Vec::new();
            let mut out_indices = Vec::new();
            if self.face_color_mode != PatchFaceColorMode::None {
                let color = self.effective_face_color();
                let color_context = PatchColorContext {
                    colormap: &self.color_map,
                    colormap_length: self.color_map_length,
                    limits: self.color_limits,
                    mapping: self.color_mapping,
                    alpha: self.face_alpha,
                    source_indices: self.color_source_indices.as_deref(),
                };
                for (face_index, face) in self.faces.iter().enumerate() {
                    if face.len() < 3 {
                        continue;
                    }
                    let base = out_vertices.len() as u32;
                    for &idx in face {
                        let color_vertex = if self.face_color_mode == PatchFaceColorMode::Flat {
                            face[0]
                        } else {
                            idx
                        };
                        let vertex_color = self
                            .color_layout
                            .filter(|_| self.face_color_mode != PatchFaceColorMode::Color)
                            .and_then(|layout| {
                                self.c_data.as_ref().map(|data| {
                                    layout.color_for(
                                        data,
                                        face_index,
                                        color_vertex,
                                        self.face_color_mode,
                                        &color_context,
                                    )
                                })
                            })
                            .unwrap_or(color);
                        out_vertices.push(Vertex::new(self.vertices[idx], vertex_color));
                    }
                    triangulate_face(&self.vertices, face, base, &mut out_indices)
                        .expect("validated patch face should triangulate");
                }
            }
            self.face_vertices = Some(out_vertices);
            self.face_indices = Some(out_indices);
            self.dirty = false;
        }
        (
            self.face_vertices.as_ref().unwrap(),
            self.face_indices.as_ref().unwrap(),
        )
    }

    // A flat edge takes the color of its starting vertex, including the
    // closing edge. The thin and tessellated paths share this lookup.
    fn segment_color(&self, face_index: usize, vertex_index: usize) -> Vec4 {
        if let (PatchEdgeColorMode::Flat, Some(layout), Some(data)) = (
            self.edge_color_mode,
            self.color_layout,
            self.c_data.as_ref(),
        ) {
            return layout.color_for(
                data,
                face_index,
                vertex_index,
                PatchFaceColorMode::Flat,
                &PatchColorContext {
                    colormap: &self.color_map,
                    colormap_length: self.color_map_length,
                    limits: self.color_limits,
                    mapping: self.color_mapping,
                    alpha: self.edge_alpha,
                    source_indices: self.color_source_indices.as_deref(),
                },
            );
        }
        self.effective_edge_color()
    }

    fn generate_edge_vertices(&mut self) -> &Vec<Vertex> {
        if self.dirty || self.edge_vertices.is_none() {
            let mut out = Vec::new();
            if self.edge_color_mode != PatchEdgeColorMode::None {
                for (face_index, face) in self.faces.iter().enumerate() {
                    if face.len() < 2 {
                        continue;
                    }
                    for pos in 0..face.len() {
                        let color = self.segment_color(face_index, face[pos]);
                        let a = self.vertices[face[pos]];
                        let b = self.vertices[face[(pos + 1) % face.len()]];
                        out.push(Vertex::new(a, color));
                        out.push(Vertex::new(b, color));
                    }
                }
            }
            self.edge_vertices = Some(out);
        }
        self.edge_vertices.as_ref().unwrap()
    }

    pub fn bounds(&mut self) -> BoundingBox {
        if self.dirty || self.bounds.is_none() {
            let points: Vec<Vec3> = self
                .vertices
                .iter()
                .copied()
                .filter(|point| point.is_finite())
                .collect();
            self.bounds = Some(if points.is_empty() {
                BoundingBox::new(Vec3::ZERO, Vec3::ZERO)
            } else {
                BoundingBox::from_points(&points)
            });
        }
        self.bounds.unwrap()
    }

    pub fn render_data(&mut self) -> RenderData {
        let bounds = self.bounds();
        let (vertices, indices) = {
            let (vertices, indices) = self.generate_face_geometry();
            (vertices.clone(), indices.clone())
        };
        let color = self.effective_face_color();
        let vertex_count = vertices.len();
        let index_count = indices.len();
        RenderData {
            pipeline_type: PipelineType::Triangles,
            vertices,
            indices: Some(indices.clone()),
            gpu_vertices: None,
            bounds: Some(bounds),
            material: Material {
                albedo: color,
                alpha_mode: if color.w < 1.0 {
                    AlphaMode::Blend
                } else {
                    AlphaMode::Opaque
                },
                double_sided: true,
                ..Default::default()
            },
            draw_calls: vec![DrawCall {
                vertex_offset: 0,
                vertex_count,
                index_offset: Some(0),
                index_count: Some(index_count),
                instance_count: 1,
            }],
            image: None,
        }
    }

    pub fn edge_render_data(&mut self) -> Option<RenderData> {
        self.edge_render_data_with_viewport(None)
    }

    pub fn edge_render_data_with_viewport(
        &mut self,
        viewport_px: Option<(u32, u32)>,
    ) -> Option<RenderData> {
        self.edge_render_data_with_resolved_viewport(crate::core::ResolvedViewport {
            pixels: viewport_px,
            view: None,
        })
    }

    pub(crate) fn edge_render_data_with_resolved_viewport(
        &mut self,
        viewport: crate::core::ResolvedViewport,
    ) -> Option<RenderData> {
        let viewport_px = viewport.pixels;
        let bounds = self.bounds();
        let line_width = self.line_width.max(0.0);
        if line_width == 0.0 || self.edge_color_mode == PatchEdgeColorMode::None {
            return None;
        }

        let color = self.effective_edge_color();
        let width_px = (line_width.max(0.1) * POINTS_TO_PX).max(0.1);
        if let Some(vp) = viewport_px.filter(|_| width_px > 1.0) {
            let has_3d_content =
                self.force_3d || self.vertices.iter().any(|point| point.z.abs() > 1e-6);
            let data_per_px = if has_3d_content {
                crate::core::data_units_per_px_3d(&bounds, vp)
            } else {
                crate::core::data_units_per_px(&viewport.bounds(bounds), vp)
            };
            let half_width_data = (width_px * 0.5) * data_per_px;
            let style = StrokeStyle3D::new(half_width_data, LineStyle::Solid, StrokeCap3D::Butt);
            let mut tri_vertices = Vec::new();
            for (face_index, face) in self.faces.iter().enumerate() {
                if face.len() < 2 {
                    continue;
                }
                if self.edge_color_mode == PatchEdgeColorMode::Flat {
                    for (pos, &idx) in face.iter().enumerate() {
                        let segment = [
                            self.vertices[idx],
                            self.vertices[face[(pos + 1) % face.len()]],
                        ];
                        tri_vertices.extend(tessellate_polyline(
                            &segment,
                            self.segment_color(face_index, idx),
                            style,
                        ));
                    }
                    continue;
                }
                let mut polyline = Vec::with_capacity(face.len() + 1);
                for &idx in face {
                    polyline.push(self.vertices[idx]);
                }
                polyline.push(self.vertices[face[0]]);
                tri_vertices.extend(tessellate_polyline(&polyline, color, style));
            }
            if !tri_vertices.is_empty() {
                let indices = (0..tri_vertices.len() as u32).collect::<Vec<u32>>();
                let index_count = indices.len();
                let vertex_count = tri_vertices.len();
                return Some(RenderData {
                    pipeline_type: PipelineType::Triangles,
                    vertices: tri_vertices,
                    indices: Some(indices),
                    gpu_vertices: None,
                    bounds: Some(bounds),
                    material: Material {
                        albedo: color,
                        roughness: width_px.max(0.5),
                        alpha_mode: if color.w < 1.0 {
                            AlphaMode::Blend
                        } else {
                            AlphaMode::Opaque
                        },
                        ..Default::default()
                    },
                    draw_calls: vec![DrawCall {
                        vertex_offset: 0,
                        vertex_count,
                        index_offset: Some(0),
                        index_count: Some(index_count),
                        instance_count: 1,
                    }],
                    image: None,
                });
            }
        }

        let vertices = self.generate_edge_vertices().clone();
        if vertices.is_empty() {
            return None;
        }
        Some(RenderData {
            pipeline_type: PipelineType::Lines,
            vertices,
            indices: None,
            gpu_vertices: None,
            bounds: Some(bounds),
            material: Material {
                albedo: color,
                roughness: width_px.max(0.5),
                alpha_mode: if color.w < 1.0 {
                    AlphaMode::Blend
                } else {
                    AlphaMode::Opaque
                },
                ..Default::default()
            },
            draw_calls: vec![DrawCall {
                vertex_offset: 0,
                vertex_count: self.edge_vertices.as_ref().map(|v| v.len()).unwrap_or(0),
                index_offset: None,
                index_count: None,
                instance_count: 1,
            }],
            image: None,
        })
    }

    pub fn estimated_memory_usage(&self) -> usize {
        self.face_vertices
            .as_ref()
            .map_or(0, |v| v.len() * std::mem::size_of::<Vertex>())
            + self
                .face_indices
                .as_ref()
                .map_or(0, |i| i.len() * std::mem::size_of::<u32>())
            + self
                .edge_vertices
                .as_ref()
                .map_or(0, |v| v.len() * std::mem::size_of::<Vertex>())
    }

    pub(crate) fn retained_snapshot_bytes(&self) -> Option<usize> {
        let mut total = crate::plots::clone_budget::optional_string(self.label.as_ref());
        for bytes in [
            crate::plots::clone_budget::vec::<Vec3>(self.vertices.capacity())?,
            crate::plots::clone_budget::nested_vec(&self.faces)?,
            crate::plots::clone_budget::vec::<Vertex>(
                self.face_vertices.as_ref().map_or(0, Vec::capacity),
            )?,
            crate::plots::clone_budget::vec::<u32>(
                self.face_indices.as_ref().map_or(0, Vec::capacity),
            )?,
            crate::plots::clone_budget::vec::<Vertex>(
                self.edge_vertices.as_ref().map_or(0, Vec::capacity),
            )?,
            crate::plots::clone_budget::vec::<usize>(
                self.color_source_indices.as_ref().map_or(0, Vec::capacity),
            )?,
        ] {
            crate::plots::clone_budget::add(&mut total, bytes)?;
        }
        for source in [
            &self.x_data,
            &self.y_data,
            &self.z_data,
            &self.c_data,
            &self.faces_data,
            &self.vertices_data,
        ]
        .into_iter()
        .flatten()
        {
            crate::plots::clone_budget::add(&mut total, source.retained_snapshot_bytes()?)?;
        }
        crate::plots::clone_budget::add(&mut total, self.color_map.retained_snapshot_bytes()?)?;
        Some(total)
    }
}

fn sanitize_color(color: Vec4) -> Vec4 {
    Vec4::new(
        sanitize_color_component(color.x),
        sanitize_color_component(color.y),
        sanitize_color_component(color.z),
        sanitize_color_component(color.w),
    )
}

fn sanitize_color_component(value: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

fn sanitize_alpha(alpha: f32) -> f32 {
    if alpha.is_finite() {
        alpha.clamp(0.0, 1.0)
    } else {
        1.0
    }
}

fn validate_finite_vertices(vertices: &[Vec3]) -> Result<(), String> {
    if vertices
        .iter()
        .any(|v| !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite())
    {
        return Err(
            "patch: Vertices must contain finite Vec3 coordinates before bounds/render_data"
                .to_string(),
        );
    }
    Ok(())
}

fn validate_faces(vertices: &[Vec3], faces: &[Vec<usize>]) -> Result<(), String> {
    for face in faces {
        for &idx in face {
            if idx >= vertices.len() {
                return Err("patch: Faces index exceeds Vertices row count".to_string());
            }
        }
        let mut indices = Vec::new();
        triangulate_face(vertices, face, 0, &mut indices)?;
    }
    Ok(())
}

fn triangulate_face(
    vertices: &[Vec3],
    face: &[usize],
    base: u32,
    out_indices: &mut Vec<u32>,
) -> Result<(), String> {
    match face.len() {
        0..=2 => Ok(()),
        3 => {
            out_indices.extend_from_slice(&[base, base + 1, base + 2]);
            Ok(())
        }
        _ => {
            if let Some(result) = triangulate_profile(vertices, face, base, out_indices) {
                return result;
            }
            let projected = project_face_to_2d(vertices, face)?;
            ear_clip_projected_face(&projected, base, out_indices)
        }
    }
}

/// A waterfall profile that touches its baseline forms several adjoining
/// polygons. Clip each above-baseline span independently. Keep the original
/// indices for edge drawing, color lookup and round trips through Faces.
fn triangulate_profile(
    vertices: &[Vec3],
    face: &[usize],
    base: u32,
    out: &mut Vec<u32>,
) -> Option<Result<(), String>> {
    let last = face.len() - 1;
    let point = |i: usize| vertices[face[i]];
    let floor = point(0).z;
    if point(last).z != floor
        || point(0).truncate() != point(1).truncate()
        || point(last).truncate() != point(last - 1).truncate()
        || face.iter().any(|&i| vertices[i].z < floor)
    {
        return None;
    }
    let coordinate = (0..2).find(|&axis| {
        let increasing = point(1)[axis] < point(last - 1)[axis];
        (2..last).all(|i| {
            let a = point(i - 1)[axis];
            let b = point(i)[axis];
            if increasing {
                a < b
            } else {
                a > b
            }
        })
    })?;
    let mut start = 0;
    for i in 1..=last {
        if point(i).z != floor {
            continue;
        }
        if i > start + 1 {
            let projected: Vec<_> = (start..=i)
                .map(|k| Vec2::new(point(k)[coordinate], point(k).z))
                .collect();
            if let Err(e) = ear_clip_projected_face(&projected, base + start as u32, out) {
                return Some(Err(e));
            }
        }
        start = i;
    }
    Some(Ok(()))
}

fn project_face_to_2d(vertices: &[Vec3], face: &[usize]) -> Result<Vec<Vec2>, String> {
    let mut normal = Vec3::ZERO;
    for pos in 0..face.len() {
        let current = vertices[face[pos]];
        let next = vertices[face[(pos + 1) % face.len()]];
        normal.x += (current.y - next.y) * (current.z + next.z);
        normal.y += (current.z - next.z) * (current.x + next.x);
        normal.z += (current.x - next.x) * (current.y + next.y);
    }

    let abs = normal.abs();
    if abs.max_element() <= TRIANGULATION_EPSILON {
        return Err("patch: Face polygon must have non-zero area".to_string());
    }

    Ok(face
        .iter()
        .map(|&idx| {
            let vertex = vertices[idx];
            if abs.x >= abs.y && abs.x >= abs.z {
                Vec2::new(vertex.y, vertex.z)
            } else if abs.y >= abs.z {
                Vec2::new(vertex.x, vertex.z)
            } else {
                Vec2::new(vertex.x, vertex.y)
            }
        })
        .collect())
}

fn ear_clip_projected_face(
    points: &[Vec2],
    base: u32,
    out_indices: &mut Vec<u32>,
) -> Result<(), String> {
    let signed_area = polygon_signed_area(points);
    if signed_area.abs() <= TRIANGULATION_EPSILON {
        return Err("patch: Face polygon must have non-zero area".to_string());
    }
    let ccw = signed_area > 0.0;
    let mut polygon: Vec<usize> = (0..points.len()).collect();
    let mut scan_start = 1;

    while polygon.len() > 3 {
        let len = polygon.len();
        let mut ear_pos = None;
        for step in 0..len {
            let pos = (scan_start + step) % len;
            if is_ear(points, &polygon, pos, ccw) {
                ear_pos = Some(pos);
                break;
            }
        }

        let Some(pos) = ear_pos else {
            return Err(
                "patch: Face polygon could not be triangulated; faces must be simple polygons"
                    .to_string(),
            );
        };
        let len = polygon.len();
        let prev = polygon[(pos + len - 1) % len];
        let current = polygon[pos];
        let next = polygon[(pos + 1) % len];
        out_indices.extend_from_slice(&[
            base + prev as u32,
            base + current as u32,
            base + next as u32,
        ]);
        polygon.remove(pos);
        scan_start = pos.min(polygon.len() - 1);
    }

    out_indices.extend_from_slice(&[
        base + polygon[0] as u32,
        base + polygon[1] as u32,
        base + polygon[2] as u32,
    ]);
    Ok(())
}

fn is_ear(points: &[Vec2], polygon: &[usize], pos: usize, ccw: bool) -> bool {
    let len = polygon.len();
    let prev = polygon[(pos + len - 1) % len];
    let current = polygon[pos];
    let next = polygon[(pos + 1) % len];
    let a = points[prev];
    let b = points[current];
    let c = points[next];

    if !is_convex(a, b, c, ccw) {
        return false;
    }

    !polygon.iter().any(|&idx| {
        idx != prev && idx != current && idx != next && point_in_triangle(points[idx], a, b, c, ccw)
    })
}

fn is_convex(a: Vec2, b: Vec2, c: Vec2, ccw: bool) -> bool {
    let cross = cross_2d(a, b, c);
    if ccw {
        cross > TRIANGULATION_EPSILON
    } else {
        cross < -TRIANGULATION_EPSILON
    }
}

fn point_in_triangle(point: Vec2, a: Vec2, b: Vec2, c: Vec2, ccw: bool) -> bool {
    let ab = cross_2d(a, b, point);
    let bc = cross_2d(b, c, point);
    let ca = cross_2d(c, a, point);
    if ccw {
        ab >= -TRIANGULATION_EPSILON && bc >= -TRIANGULATION_EPSILON && ca >= -TRIANGULATION_EPSILON
    } else {
        ab <= TRIANGULATION_EPSILON && bc <= TRIANGULATION_EPSILON && ca <= TRIANGULATION_EPSILON
    }
}

fn cross_2d(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    let ab = b - a;
    let ac = c - a;
    ab.x * ac.y - ab.y * ac.x
}

fn polygon_signed_area(points: &[Vec2]) -> f32 {
    let mut area = 0.0;
    for pos in 0..points.len() {
        let current = points[pos];
        let next = points[(pos + 1) % points.len()];
        area += current.x * next.y - next.x * current.y;
    }
    area * 0.5
}

fn normalize_faces(faces: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
    faces
        .into_iter()
        .filter_map(|mut face| {
            face.dedup();
            if face.len() > 1 && face.first() == face.last() {
                face.pop();
            }
            if face.len() >= 3 {
                Some(face)
            } else {
                None
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_face_vertex_truecolor_is_flat_or_interpolated_at_real_vertices() {
        let mut patch =
            PatchPlot::new(vec![Vec3::ZERO, Vec3::X, Vec3::Y], vec![vec![0, 1, 2]]).unwrap();
        let colors = NumericPlotData::from_f64(
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            vec![3, 3],
        )
        .unwrap();
        patch.set_color_data(colors).unwrap();
        patch
            .set_face_color_mode_checked(PatchFaceColorMode::Flat)
            .unwrap();
        patch.set_edge_color_mode(PatchEdgeColorMode::Flat);
        let edges = patch.edge_render_data().unwrap().vertices;
        assert_eq!(edges[0].color, [1., 0., 0., 1.]);
        assert_eq!(edges[2].color, [0., 1., 0., 1.]);
        assert_eq!(edges[4].color, [0., 0., 1., 1.]);
        patch.set_line_width(3.);
        let thick = patch
            .edge_render_data_with_viewport(Some((500, 500)))
            .unwrap();
        assert!(thick.vertices.iter().any(|v| v.color == edges[2].color));
        patch.set_edge_color_mode(PatchEdgeColorMode::None);
        assert!(patch
            .edge_render_data_with_viewport(Some((500, 500)))
            .is_none());
        let flat = patch.render_data();
        assert!(flat
            .vertices
            .iter()
            .all(|vertex| vertex.color == [1.0, 0.0, 0.0, 1.0]));
        patch
            .set_face_color_mode_checked(PatchFaceColorMode::Interp)
            .unwrap();
        let interpolated = patch.render_data();
        assert_eq!(interpolated.vertices[0].color, [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(interpolated.vertices[1].color, [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(interpolated.vertices[2].color, [0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn patch_indexed_colors_use_source_extent_or_direct_indices() {
        let mut patch =
            PatchPlot::new(vec![Vec3::ZERO, Vec3::X, Vec3::Y], vec![vec![0, 1, 2]]).unwrap();
        patch
            .set_color_data(
                NumericPlotData::from_f64(vec![300.0, 400.0, 500.0], vec![3, 1]).unwrap(),
            )
            .unwrap();
        patch
            .set_face_color_mode_checked(PatchFaceColorMode::Interp)
            .unwrap();
        let scaled = patch.render_data().vertices;
        assert_ne!(scaled[0].color, scaled[2].color);
        patch.set_color_mapping(SurfaceColorMapping::Direct);
        let direct = patch.render_data().vertices;
        assert_eq!(direct[0].color, direct[2].color);
    }

    #[test]
    fn patch_triangulates_quad_and_closes_edges() {
        let mut patch = PatchPlot::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            vec![vec![0, 1, 2, 3]],
        )
        .unwrap();
        let face = patch.render_data();
        assert_eq!(face.indices.as_ref().unwrap(), &[0, 1, 2, 0, 2, 3]);
        let edge = patch.edge_render_data().unwrap();
        assert_eq!(edge.vertices.len(), 8);
        let mut rect = PatchPlot::rectangle([1., 2., 3., 4.], [0., 0.]).unwrap();
        assert_eq!(rect.edge_render_data().unwrap().vertices.len(), 8);
        rect.set_rectangle_geometry([1., 2., 3., 4.], [1., 1.])
            .unwrap();
        rect.set_face_color_mode(PatchFaceColorMode::Color);
        let face = rect.render_data();
        let area = triangle_area_sum(&face.vertices, face.indices.as_ref().unwrap());
        assert!((area - 3. * std::f32::consts::PI).abs() < 0.01);
        assert!(rect
            .set_rectangle_geometry([1., 2., 3., 4.], [1.1, 0.])
            .is_err());
        assert_eq!(
            rect.rectangle_geometry(),
            Some(([1., 2., 3., 4.], [1., 1.]))
        );
    }

    #[test]
    fn patch_triangulates_concave_face_without_triangle_fan() {
        let mut patch = PatchPlot::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(2.0, 1.0, 0.0),
                Vec3::new(1.0, 0.4, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            vec![vec![0, 1, 2, 3, 4]],
        )
        .unwrap();

        let render = patch.render_data();
        let indices = render.indices.as_ref().unwrap();
        assert_eq!(indices.len(), 9);
        assert_ne!(indices, &[0, 1, 2, 0, 2, 3, 0, 3, 4]);
        assert_eq!(indices, &[1, 2, 3, 3, 4, 0, 0, 1, 3]);
        assert!(
            (triangle_area_sum(&render.vertices, indices) - polygon_area(&render.vertices)).abs()
                < 1.0e-5
        );
    }

    #[test]
    fn patch_set_face_color_invalidates_cached_geometry() {
        let mut patch = PatchPlot::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            vec![vec![0, 1, 2]],
        )
        .unwrap();
        let initial = patch.render_data();
        assert_eq!(initial.vertices[0].color, [0.0, 0.447, 0.741, 1.0]);

        patch.set_face_color(Vec4::new(1.0, 0.0, 0.0, 1.0));
        let updated = patch.render_data();
        assert_eq!(updated.vertices[0].color, [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn patch_new_rejects_non_finite_vertices_before_render_data() {
        let err = PatchPlot::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(f32::NAN, 0.0, 0.0),
                Vec3::new(0.0, 1.0, f32::INFINITY),
            ],
            vec![vec![0, 1, 2]],
        )
        .expect_err("PatchPlot::new should reject non-finite Vec3 coordinates");
        assert!(err.contains("finite Vec3 coordinates"));
    }

    #[test]
    fn patch_style_setters_sanitize_non_finite_values() {
        let mut patch = PatchPlot::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            vec![vec![0, 1, 2]],
        )
        .unwrap();

        patch.set_face_color(Vec4::new(f32::NAN, 0.25, f32::INFINITY, 1.0));
        patch.set_edge_color(Vec4::new(0.5, f32::NEG_INFINITY, 0.75, f32::NAN));
        patch.set_face_alpha(f32::NAN);
        patch.set_edge_alpha(f32::INFINITY);

        assert_eq!(patch.face_color(), Vec4::new(0.0, 0.25, 0.0, 1.0));
        assert_eq!(patch.edge_color(), Vec4::new(0.5, 0.0, 0.75, 0.0));
        assert_eq!(patch.face_alpha(), 1.0);
        assert_eq!(patch.edge_alpha(), 1.0);

        let render = patch.render_data();
        assert!(render.vertices[0]
            .color
            .iter()
            .all(|component| component.is_finite()));
        assert!(render.material.albedo.is_finite());
    }

    #[test]
    fn patch_accepts_explicitly_closed_face() {
        let patch = PatchPlot::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            vec![vec![0, 1, 2, 0]],
        )
        .unwrap();
        assert_eq!(patch.faces(), &[vec![0, 1, 2]]);

        // The ends coincide with the floor and the middle touches it again.
        let profile = [
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(1., 0., 2.),
            Vec3::new(2., 0., 0.),
            Vec3::new(3., 0., 1.),
            Vec3::new(4., 0., 0.),
            Vec3::new(4., 0., 0.),
        ];
        let mut indices = Vec::new();
        triangulate_face(&profile, &[0, 1, 2, 3, 4, 5, 6], 10, &mut indices).unwrap();
        assert_eq!(indices, [11, 12, 13, 13, 14, 15]);
    }

    fn triangle_area_sum(vertices: &[Vertex], indices: &[u32]) -> f32 {
        indices
            .chunks_exact(3)
            .map(|tri| {
                let a = Vec2::new(
                    vertices[tri[0] as usize].position[0],
                    vertices[tri[0] as usize].position[1],
                );
                let b = Vec2::new(
                    vertices[tri[1] as usize].position[0],
                    vertices[tri[1] as usize].position[1],
                );
                let c = Vec2::new(
                    vertices[tri[2] as usize].position[0],
                    vertices[tri[2] as usize].position[1],
                );
                cross_2d(a, b, c).abs() * 0.5
            })
            .sum()
    }

    fn polygon_area(vertices: &[Vertex]) -> f32 {
        let points: Vec<Vec2> = vertices
            .iter()
            .map(|vertex| Vec2::new(vertex.position[0], vertex.position[1]))
            .collect();
        polygon_signed_area(&points).abs()
    }
}
