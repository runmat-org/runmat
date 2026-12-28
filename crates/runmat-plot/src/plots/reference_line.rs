//! Reference line plot implementation for MATLAB-compatible xline/yline.

use crate::core::{BoundingBox, RenderData};
use crate::plots::line::{LinePlot, LineStyle};
use glam::{Vec3, Vec4};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceLineOrientation {
    Vertical,
    Horizontal,
}

/// A filled interval shares the axes-relative layout of a reference line.
/// String coordinates preserve signed infinities and NaNs in JSON scenes.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Region {
    #[serde(with = "bounds_codec")]
    pub bounds: [f64; 2],
    pub face: bool,
    pub edge: Option<[f32; 3]>,
    pub edge_alpha: f32,
    pub top: bool,
}

mod bounds_codec {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(bounds: &[f64; 2], s: S) -> Result<S::Ok, S::Error> {
        bounds.map(|x| x.to_string()).serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[f64; 2], D::Error> {
        let [lo, hi] = <[String; 2]>::deserialize(d)?;
        Ok([
            lo.parse().map_err(serde::de::Error::custom)?,
            hi.parse().map_err(serde::de::Error::custom)?,
        ])
    }
}

#[derive(Debug, Clone)]
pub struct ReferenceLine {
    pub orientation: ReferenceLineOrientation,
    pub value: f64,
    pub region: Option<Region>,
    pub color: Vec4,
    pub line_width: f32,
    pub line_style: LineStyle,
    pub label: Option<String>,
    pub display_name: Option<String>,
    pub label_orientation: String,
    pub visible: bool,
    /// No color was given: drawn in the theme's axes color, so it reads on dark and light
    /// backgrounds alike. `color` holds MATLAB's default for exports without a theme.
    pub color_auto: bool,
}

impl ReferenceLine {
    pub fn new(orientation: ReferenceLineOrientation, value: f64) -> Result<Self, String> {
        if !value.is_finite() {
            return Err("reference line coordinate must be finite".to_string());
        }
        Ok(Self {
            orientation,
            value,
            region: None,
            color: Vec4::new(0.0, 0.0, 0.0, 1.0),
            line_width: 1.0,
            line_style: LineStyle::Solid,
            label: None,
            display_name: None,
            label_orientation: "aligned".to_string(),
            color_auto: false,
            visible: true,
        })
    }

    pub fn region(orientation: ReferenceLineOrientation, bounds: [f64; 2]) -> Self {
        let mut line = Self::new(orientation, 0.).expect("finite origin");
        line.line_width = 0.5;
        line.color = Vec4::new(0., 0.447, 0.741, 0.3);
        line.region = Some(Region {
            bounds,
            face: true,
            edge: None,
            edge_alpha: 1.,
            top: false,
        });
        line
    }

    pub(crate) fn span(&self) -> (f64, f64) {
        let Some(region) = self.region else {
            return (self.value, self.value);
        };
        let [a, b] = region.bounds;
        match (a.is_finite(), b.is_finite()) {
            (true, true) => (a.min(b), a.max(b)),
            (true, false) => (a, a),
            (false, true) => (b, b),
            _ => (0., 1.),
        }
    }

    pub fn with_style(mut self, color: Vec4, line_width: f32, line_style: LineStyle) -> Self {
        self.color = color;
        self.line_width = line_width;
        self.line_style = line_style;
        self
    }

    pub fn label_for_legend(&self) -> Option<String> {
        self.display_name.clone().or_else(|| self.label.clone())
    }

    pub fn coordinate_bounds(&self) -> BoundingBox {
        let (lo, hi) = self.span();
        match self.orientation {
            ReferenceLineOrientation::Vertical => BoundingBox::new(
                Vec3::new(lo as f32, 0.0, 0.0),
                Vec3::new(hi as f32, 0.0, 0.0),
            ),
            ReferenceLineOrientation::Horizontal => BoundingBox::new(
                Vec3::new(0.0, lo as f32, 0.0),
                Vec3::new(0.0, hi as f32, 0.0),
            ),
        }
    }

    pub(crate) fn range_bounds(&self, x_range: (f64, f64), y_range: (f64, f64)) -> BoundingBox {
        let (lo, hi) = self.span();
        match self.orientation {
            ReferenceLineOrientation::Vertical => BoundingBox::new(
                Vec3::new(lo as f32, y_range.0 as f32, 0.0),
                Vec3::new(hi as f32, y_range.1 as f32, 0.0),
            ),
            ReferenceLineOrientation::Horizontal => BoundingBox::new(
                Vec3::new(x_range.0 as f32, lo as f32, 0.0),
                Vec3::new(x_range.1 as f32, hi as f32, 0.0),
            ),
        }
    }

    pub fn render_data_with_range(
        &self,
        x_range: (f64, f64),
        y_range: (f64, f64),
        viewport_px: Option<(u32, u32)>,
        log_axes: (bool, bool),
    ) -> RenderData {
        if let Some(region) = self.region {
            use crate::core::{AlphaMode, DrawCall, Material, PipelineType, Vertex};
            let [a, b] = region.bounds;
            let clamp = |v: f64, r: (f64, f64)| v.max(r.0.min(r.1)).min(r.0.max(r.1));
            let (x, y) = match self.orientation {
                ReferenceLineOrientation::Vertical => (
                    (clamp(a.min(b), x_range), clamp(a.max(b), x_range)),
                    y_range,
                ),
                ReferenceLineOrientation::Horizontal => (
                    x_range,
                    (clamp(a.min(b), y_range), clamp(a.max(b), y_range)),
                ),
            };
            let vertex =
                |x: f64, y: f64| Vertex::new(Vec3::new(x as f32, y as f32, 0.), self.color);
            let show = region.face && !a.is_nan() && !b.is_nan() && x.0 != x.1 && y.0 != y.1;
            return RenderData {
                pipeline_type: PipelineType::Triangles,
                vertices: vec![
                    vertex(x.0, y.0),
                    vertex(x.1, y.0),
                    vertex(x.1, y.1),
                    vertex(x.0, y.1),
                ],
                indices: Some(vec![0, 1, 2, 0, 2, 3]),
                gpu_vertices: None,
                bounds: Some(self.range_bounds(x_range, y_range)),
                material: Material {
                    albedo: self.color,
                    alpha_mode: AlphaMode::Blend,
                    double_sided: true,
                    ..Default::default()
                },
                draw_calls: if show {
                    vec![DrawCall {
                        vertex_offset: 0,
                        vertex_count: 4,
                        index_offset: Some(0),
                        index_count: Some(6),
                        instance_count: 1,
                    }]
                } else {
                    vec![]
                },
                image: None,
            };
        }
        let (x, y) = match self.orientation {
            ReferenceLineOrientation::Vertical => {
                (vec![self.value, self.value], vec![y_range.0, y_range.1])
            }
            ReferenceLineOrientation::Horizontal => {
                (vec![x_range.0, x_range.1], vec![self.value, self.value])
            }
        };
        let mut line = LinePlot::new(x, y)
            .expect("reference line builds finite two-point line")
            .with_style(self.color, self.line_width, self.line_style);
        if let Some(label) = self.label_for_legend() {
            line = line.with_label(label);
        }
        // Size the stroke against the axes ranges; the line's own bounds are flat on one axis.
        line.render_data_with_viewport_and_view_bounds(
            viewport_px,
            Some((x_range.0, x_range.1, y_range.0, y_range.1)),
            log_axes,
        )
    }

    pub fn estimated_memory_usage(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.label.as_ref().map_or(0, String::len)
            + self.display_name.as_ref().map_or(0, String::len)
            + self.label_orientation.len()
    }

    pub(crate) fn retained_snapshot_bytes(&self) -> Option<usize> {
        let mut total = self.label_orientation.capacity();
        crate::plots::clone_budget::add(
            &mut total,
            crate::plots::clone_budget::optional_string(self.label.as_ref()),
        )?;
        crate::plots::clone_budget::add(
            &mut total,
            crate::plots::clone_budget::optional_string(self.display_name.as_ref()),
        )?;
        Some(total)
    }
}
