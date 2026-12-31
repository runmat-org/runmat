use crate::core::{Camera, ImageData, PipelineType, RenderData};
use crate::plots::surface::ColorMap;
use crate::plots::{AxesKind, Figure, PlotElement};
use crate::styling::PlotThemeConfig;
use font8x8::{UnicodeFonts, BASIC_FONTS};
use glam::{Vec2, Vec3, Vec4};

#[derive(Clone, Debug)]
struct AxesView {
    right_y: bool,
    y_direction: crate::plots::figure::YDirection,
    viewport: (u32, u32, u32, u32),
    plot_rect: (u32, u32, u32, u32),
    bounds_2d: (f32, f32, f32, f32),
    bounds_3d: (Vec3, Vec3),
    camera_3d: Option<Camera>,
    has_3d_content: bool,
    title: Option<String>,
    subtitle: Option<String>,
    x_label: Option<String>,
    y_label: Option<String>,
    z_label: Option<String>,
    x_ticks: Option<Vec<f64>>,
    y_ticks: Option<Vec<f64>>,
    x_tick_format: Option<String>,
    y_tick_format: Option<String>,
    x_tick_label_rotation: f64,
    y_tick_label_rotation: f64,
    title_scale: u32,
    label_scale: u32,
    tick_scale: u32,
    show_grid: bool,
    grid_directions: [bool; 3],
    hidden_rulers: [bool; 2],
    grid_line_style: crate::plots::LineStyle,
    show_minor_grid: bool,
    show_box: bool,
    axes_kind: AxesKind,
    colorbar_enabled: bool,
    colormap: ColorMap,
}

#[derive(Clone, Debug, Default)]
struct AxesTextLabels {
    title: Option<String>,
    subtitle: Option<String>,
    x_label: Option<String>,
    y_label: Option<String>,
    z_label: Option<String>,
}

#[derive(Clone, Copy, Debug)]
struct ScreenVertex {
    x: f32,
    y: f32,
    z: f32,
    color: [u8; 4],
}

#[derive(Clone, Copy, Debug)]
struct TextAnchor {
    x: i32,
    y: i32,
    frac_x: f32,
    frac_y: f32,
}

struct Canvas {
    font: &'static ab_glyph::FontRef<'static>,
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    depth: Vec<f32>,
    palette: Box<dyn crate::styling::config::PlotTheme>,
}

impl Canvas {
    fn new(
        width: u32,
        height: u32,
        background: [u8; 4],
        palette: Box<dyn crate::styling::config::PlotTheme>,
    ) -> Self {
        let mut pixels = vec![0u8; (width.max(1) * height.max(1) * 4) as usize];
        for px in pixels.chunks_exact_mut(4) {
            px.copy_from_slice(&background);
        }
        let depth = vec![f32::INFINITY; (width.max(1) * height.max(1)) as usize];
        Self {
            font: export_font(None),
            width: width.max(1),
            height: height.max(1),
            pixels,
            palette,
            depth,
        }
    }

    fn rgba(self) -> Vec<u8> {
        self.pixels
    }

    fn blend_pixel(&mut self, x: i32, y: i32, rgba: [u8; 4], depth: f32, use_depth: bool) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let idx = (y as u32 * self.width + x as u32) as usize;
        if use_depth {
            if !depth.is_finite() || depth >= self.depth[idx] {
                return;
            }
            self.depth[idx] = depth;
        }

        let p = idx * 4;
        let src_a = rgba[3] as f32 / 255.0;
        let dst_a = self.pixels[p + 3] as f32 / 255.0;
        let out_a = src_a + dst_a * (1.0 - src_a);
        if out_a <= f32::EPSILON {
            self.pixels[p..p + 4].copy_from_slice(&[0, 0, 0, 0]);
            return;
        }
        for (i, src_u8) in rgba.iter().take(3).enumerate() {
            let src = *src_u8 as f32 / 255.0;
            let dst = self.pixels[p + i] as f32 / 255.0;
            let out = (src * src_a + dst * dst_a * (1.0 - src_a)) / out_a;
            self.pixels[p + i] = (out.clamp(0.0, 1.0) * 255.0) as u8;
        }
        self.pixels[p + 3] = (out_a.clamp(0.0, 1.0) * 255.0) as u8;
    }

    fn draw_disc(&mut self, center: Vec2, radius: f32, rgba: [u8; 4], depth: f32, use_depth: bool) {
        let r = radius.max(0.5);
        let min_x = (center.x - r).floor() as i32;
        let max_x = (center.x + r).ceil() as i32;
        let min_y = (center.y - r).floor() as i32;
        let max_y = (center.y + r).ceil() as i32;
        let rr = r * r;
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let dx = x as f32 + 0.5 - center.x;
                let dy = y as f32 + 0.5 - center.y;
                if dx * dx + dy * dy <= rr {
                    self.blend_pixel(x, y, rgba, depth, use_depth);
                }
            }
        }
    }

    fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, rgba: [u8; 4]) {
        if w <= 0 || h <= 0 {
            return;
        }
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w).min(self.width as i32);
        let y1 = (y + h).min(self.height as i32);
        for yy in y0..y1 {
            for xx in x0..x1 {
                self.blend_pixel(xx, yy, rgba, 0.0, false);
            }
        }
    }

    fn stroke_rect(&mut self, x: i32, y: i32, w: i32, h: i32, rgba: [u8; 4], width_px: f32) {
        let l = x as f32;
        let r = (x + w - 1) as f32;
        let t = y as f32;
        let b = (y + h - 1) as f32;
        let c = rgba;
        self.draw_line(
            ScreenVertex {
                x: l,
                y: t,
                z: 0.0,
                color: c,
            },
            ScreenVertex {
                x: r,
                y: t,
                z: 0.0,
                color: c,
            },
            width_px,
            0,
            false,
        );
        self.draw_line(
            ScreenVertex {
                x: r,
                y: t,
                z: 0.0,
                color: c,
            },
            ScreenVertex {
                x: r,
                y: b,
                z: 0.0,
                color: c,
            },
            width_px,
            0,
            false,
        );
        self.draw_line(
            ScreenVertex {
                x: r,
                y: b,
                z: 0.0,
                color: c,
            },
            ScreenVertex {
                x: l,
                y: b,
                z: 0.0,
                color: c,
            },
            width_px,
            0,
            false,
        );
        self.draw_line(
            ScreenVertex {
                x: l,
                y: b,
                z: 0.0,
                color: c,
            },
            ScreenVertex {
                x: l,
                y: t,
                z: 0.0,
                color: c,
            },
            width_px,
            0,
            false,
        );
    }

    fn draw_line(
        &mut self,
        a: ScreenVertex,
        b: ScreenVertex,
        width_px: f32,
        style_code: i32,
        use_depth: bool,
    ) {
        let radius = width_px.max(1.0) * 0.5;
        let segments = dash_segments(a, b, style_code, radius.max(1.0));
        for (s0, s1) in segments {
            self.draw_capsule_segment(s0, s1, radius, use_depth);
        }
    }

    fn draw_capsule_segment(
        &mut self,
        a: ScreenVertex,
        b: ScreenVertex,
        radius: f32,
        use_depth: bool,
    ) {
        let min_x = (a.x.min(b.x) - radius - 1.0).floor() as i32;
        let max_x = (a.x.max(b.x) + radius + 1.0).ceil() as i32;
        let min_y = (a.y.min(b.y) - radius - 1.0).floor() as i32;
        let max_y = (a.y.max(b.y) + radius + 1.0).ceil() as i32;

        let av = Vec2::new(a.x, a.y);
        let bv = Vec2::new(b.x, b.y);
        let ab = bv - av;
        let ab_len2 = ab.length_squared().max(1e-8);

        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let t = ((p - av).dot(ab) / ab_len2).clamp(0.0, 1.0);
                let closest = av + ab * t;
                let dist = p.distance(closest);
                if dist > radius + 1.0 {
                    continue;
                }
                let coverage = (radius + 1.0 - dist).clamp(0.0, 1.0);
                if coverage <= 0.0 {
                    continue;
                }

                let depth = a.z + (b.z - a.z) * t;
                let mut color = lerp_rgba(a.color, b.color, t);
                color[3] = ((color[3] as f32) * coverage).round().clamp(0.0, 255.0) as u8;
                self.blend_pixel(x, y, color, depth, use_depth);
            }
        }
    }

    fn fill_triangle(
        &mut self,
        v0: ScreenVertex,
        v1: ScreenVertex,
        v2: ScreenVertex,
        use_depth: bool,
    ) {
        let min_x = v0.x.min(v1.x).min(v2.x).floor() as i32;
        let max_x = v0.x.max(v1.x).max(v2.x).ceil() as i32;
        let min_y = v0.y.min(v1.y).min(v2.y).floor() as i32;
        let max_y = v0.y.max(v1.y).max(v2.y).ceil() as i32;

        let p0 = Vec2::new(v0.x, v0.y);
        let p1 = Vec2::new(v1.x, v1.y);
        let p2 = Vec2::new(v2.x, v2.y);
        let area = edge_fn(p0, p1, p2);
        if area.abs() <= f32::EPSILON {
            return;
        }

        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let w0 = edge_fn(p1, p2, p) / area;
                let w1 = edge_fn(p2, p0, p) / area;
                let w2 = edge_fn(p0, p1, p) / area;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let depth = w0 * v0.z + w1 * v1.z + w2 * v2.z;
                let color = blend_barycentric_rgba(v0.color, v1.color, v2.color, w0, w1, w2);
                self.blend_pixel(x, y, color, depth, use_depth);
            }
        }
    }
}

fn edge_fn(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    (c.x - a.x) * (b.y - a.y) - (c.y - a.y) * (b.x - a.x)
}

fn blend_barycentric_rgba(
    c0: [u8; 4],
    c1: [u8; 4],
    c2: [u8; 4],
    w0: f32,
    w1: f32,
    w2: f32,
) -> [u8; 4] {
    let mix = |a: u8, b: u8, c: u8| -> u8 {
        (a as f32 * w0 + b as f32 * w1 + c as f32 * w2)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    [
        mix(c0[0], c1[0], c2[0]),
        mix(c0[1], c1[1], c2[1]),
        mix(c0[2], c1[2], c2[2]),
        mix(c0[3], c1[3], c2[3]),
    ]
}

fn lerp_rgba(a: [u8; 4], b: [u8; 4], t: f32) -> [u8; 4] {
    let mix = |x: u8, y: u8| -> u8 {
        (x as f32 + (y as f32 - x as f32) * t)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    [
        mix(a[0], b[0]),
        mix(a[1], b[1]),
        mix(a[2], b[2]),
        mix(a[3], b[3]),
    ]
}

fn with_alpha(color: [u8; 4], alpha_scale: f32) -> [u8; 4] {
    let mut out = color;
    out[3] = ((out[3] as f32) * alpha_scale).round().clamp(0.0, 255.0) as u8;
    out
}

fn dash_segments(
    a: ScreenVertex,
    b: ScreenVertex,
    style_code: i32,
    width_px: f32,
) -> Vec<(ScreenVertex, ScreenVertex)> {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len = (dx * dx + dy * dy).sqrt();
    if len <= 1e-5 {
        return vec![(a, b)];
    }
    let pattern = match style_code {
        1 => vec![(6.0 * width_px, true), (6.0 * width_px, false)],
        2 => vec![(1.5 * width_px, true), (5.0 * width_px, false)],
        3 => vec![
            (6.0 * width_px, true),
            (4.0 * width_px, false),
            (1.5 * width_px, true),
            (4.0 * width_px, false),
        ],
        _ => return vec![(a, b)],
    };

    let mut out = Vec::new();
    let mut s = 0.0f32;
    let mut pi = 0usize;
    while s < len {
        let (step, draw) = pattern[pi % pattern.len()];
        let e = (s + step.max(1.0)).min(len);
        if draw {
            let t0 = s / len;
            let t1 = e / len;
            out.push((lerp_screen(a, b, t0), lerp_screen(a, b, t1)));
        }
        s = e;
        pi += 1;
    }
    out
}

fn lerp_screen(a: ScreenVertex, b: ScreenVertex, t: f32) -> ScreenVertex {
    ScreenVertex {
        x: a.x + (b.x - a.x) * t,
        y: a.y + (b.y - a.y) * t,
        z: a.z + (b.z - a.z) * t,
        color: lerp_rgba(a.color, b.color, t),
    }
}

fn to_u8_rgba(color: [f32; 4]) -> [u8; 4] {
    [
        (color[0].clamp(0.0, 1.0) * 255.0) as u8,
        (color[1].clamp(0.0, 1.0) * 255.0) as u8,
        (color[2].clamp(0.0, 1.0) * 255.0) as u8,
        (color[3].clamp(0.0, 1.0) * 255.0) as u8,
    ]
}

fn is_default_figure_bg(bg: Vec4) -> bool {
    const EPS: f32 = 1e-3;
    (bg.x - 1.0).abs() <= EPS
        && (bg.y - 1.0).abs() <= EPS
        && (bg.z - 1.0).abs() <= EPS
        && (bg.w - 1.0).abs() <= EPS
}

fn rotation_margin(angle_degrees: f64, margin: u32) -> u32 {
    if angle_degrees.abs() <= f64::EPSILON {
        0
    } else {
        margin
    }
}

fn compute_plot_rect(
    viewport: (u32, u32, u32, u32),
    has_3d: bool,
    x_tick_label_rotation: f64,
    y_tick_label_rotation: f64,
) -> (u32, u32, u32, u32) {
    let (vx, vy, vw, vh) = viewport;
    let left = if has_3d {
        48
    } else {
        62 + rotation_margin(y_tick_label_rotation, 24)
    };
    let right = 36;
    let top = if has_3d { 34 } else { 40 };
    let bottom = if has_3d {
        48
    } else {
        54 + rotation_margin(x_tick_label_rotation, 32)
    };

    // On small tiles scale both opposing margins together.
    let inset = |size: u32, a: u32, b: u32| {
        let limit = size / 2;
        let total = (a + b).min(limit);
        (a * total / (a + b), size.saturating_sub(total).max(1))
    };
    let (dx, pw) = inset(vw, left, right);
    let (dy, ph) = inset(vh, top, bottom);
    (vx + dx, vy + dy, pw, ph)
}

fn square_plot_rect(rect: (u32, u32, u32, u32)) -> (u32, u32, u32, u32) {
    let (x, y, w, h) = rect;
    let size = w.min(h).max(1);
    let x = x + (w.saturating_sub(size) / 2);
    let y = y + (h.saturating_sub(size) / 2);
    (x, y, size, size)
}

fn project_2d(
    pos: Vec3,
    plot_rect: (u32, u32, u32, u32),
    bounds: (f32, f32, f32, f32),
    color: [u8; 4],
) -> ScreenVertex {
    let (x_min, x_max, y_min, y_max) = bounds;
    let xr = (x_max - x_min).max(1e-6);
    let yr = (y_max - y_min).max(1e-6);
    let tx = ((pos.x - x_min) / xr).clamp(0.0, 1.0);
    let ty = ((pos.y - y_min) / yr).clamp(0.0, 1.0);
    let sx = plot_rect.0 as f32 + tx * plot_rect.2.saturating_sub(1) as f32;
    let sy = plot_rect.1 as f32 + (1.0 - ty) * plot_rect.3.saturating_sub(1) as f32;
    ScreenVertex {
        x: sx,
        y: sy,
        z: 0.0,
        color,
    }
}

fn project_3d(
    pos: Vec3,
    plot_rect: (u32, u32, u32, u32),
    camera: &Camera,
    color: [u8; 4],
) -> Option<ScreenVertex> {
    let mut cam = camera.clone();
    cam.update_aspect_ratio((plot_rect.2.max(1) as f32) / (plot_rect.3.max(1) as f32));
    let vp = cam.view_proj_matrix();
    let clip = vp * pos.extend(1.0);
    if clip.w.abs() <= 1e-6 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    if ndc.z < -1.2 || ndc.z > 1.2 {
        return None;
    }
    let sx = plot_rect.0 as f32 + (ndc.x * 0.5 + 0.5) * plot_rect.2.max(1) as f32;
    let sy = plot_rect.1 as f32 + (1.0 - (ndc.y * 0.5 + 0.5)) * plot_rect.3.max(1) as f32;
    let depth = ndc.z * 0.5 + 0.5;
    Some(ScreenVertex {
        x: sx,
        y: sy,
        z: depth,
        color,
    })
}

fn axes_has_3d_content(figure: &Figure, axes_index: usize) -> bool {
    figure
        .plots()
        .zip(figure.plot_axes_indices().iter().copied())
        .any(|(plot, idx)| {
            idx == axes_index
                && match plot {
                    PlotElement::Surface(surface) => !surface.image_mode,
                    PlotElement::Mesh(_) => true,
                    PlotElement::Stem(stem) => stem.heights().is_some(),
                    PlotElement::Patch(patch) => {
                        patch.force_3d() || patch.vertices().iter().any(|p| p.z.abs() > 1e-6)
                    }
                    PlotElement::Line3(_) | PlotElement::Scatter3(_) => true,
                    _ => false,
                }
        })
}

fn choose_axes_bounds(
    figure: &Figure,
    axes_index: usize,
    data_bounds: Option<crate::core::BoundingBox>,
) -> (f32, f32, f32, f32) {
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    if let Some(bounds) = data_bounds {
        min_x = bounds.min.x;
        max_x = bounds.max.x;
        min_y = bounds.min.y;
        max_y = bounds.max.y;
    }

    if !min_x.is_finite() || !max_x.is_finite() || !min_y.is_finite() || !max_y.is_finite() {
        min_x = -1.0;
        max_x = 1.0;
        min_y = -1.0;
        max_y = 1.0;
    } else {
        let ((x0, x1), (y0, y1)) = figure.auto_axes_bounds_2d(
            axes_index,
            (f64::from(min_x), f64::from(max_x)),
            (f64::from(min_y), f64::from(max_y)),
        );
        (min_x, max_x, min_y, max_y) = (x0 as f32, x1 as f32, y0 as f32, y1 as f32);
    }

    if let Some(meta) = figure.axes_metadata(axes_index) {
        if let Some((l, r)) = meta.x_limits {
            min_x = l as f32;
            max_x = r as f32;
        }
        if let Some((b, t)) = meta.y_limits {
            min_y = b as f32;
            max_y = t as f32;
        }
        if meta.axis_equal || meta.data_aspect_ratio_mode == "manual" {
            (min_x, max_x, min_y, max_y) =
                data_aspect_adjusted_bounds(min_x, max_x, min_y, max_y, meta.data_aspect_ratio);
        }
    }

    (min_x, max_x, min_y, max_y)
}

fn data_aspect_adjusted_bounds(
    x_min: f32,
    x_max: f32,
    y_min: f32,
    y_max: f32,
    ratio: [f64; 3],
) -> (f32, f32, f32, f32) {
    let x_ratio = (ratio[0].abs().max(1.0e-12)) as f32;
    let y_ratio = (ratio[1].abs().max(1.0e-12)) as f32;
    let cx = (x_min + x_max) * 0.5;
    let cy = (y_min + y_max) * 0.5;
    let x_span = (x_max - x_min).abs().max(0.1);
    let y_span = (y_max - y_min).abs().max(0.1);
    let units = (x_span / x_ratio).max(y_span / y_ratio).max(0.1);
    let next_x = units * x_ratio;
    let next_y = units * y_ratio;
    (
        cx - next_x * 0.5,
        cx + next_x * 0.5,
        cy - next_y * 0.5,
        cy + next_y * 0.5,
    )
}

fn choose_axes_bounds_3d(
    figure: &Figure,
    axes_index: usize,
    data_bounds: Option<crate::core::BoundingBox>,
    bounds_2d: (f32, f32, f32, f32),
) -> (Vec3, Vec3) {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);

    if let Some(bounds) = data_bounds {
        min = bounds.min;
        max = bounds.max;
    }

    let (min, max) = if !min.x.is_finite() || !max.x.is_finite() {
        (
            Vec3::new(bounds_2d.0, bounds_2d.2, -1.0),
            Vec3::new(bounds_2d.1, bounds_2d.3, 1.0),
        )
    } else {
        (min, max)
    };

    let bounds = crate::plots::figure::display_bounds_3d(
        crate::core::BoundingBox { min, max },
        figure.axes_metadata(axes_index),
    );
    (bounds.min, bounds.max)
}

fn default_3d_camera_for_bounds(min: Vec3, max: Vec3, viewport: (u32, u32)) -> Camera {
    let center = (min + max) * 0.5;
    let mut cam = Camera::new();
    let dir = Vec3::new(1.0, -1.0, 0.8).normalize_or_zero();
    cam.target = center;
    cam.position = center + dir;
    cam.up = Vec3::Z;
    cam.fit_figure_perspective_bounds(min, max, viewport);
    cam
}

fn choose_axes_camera(
    figure: &Figure,
    axes_index: usize,
    axes_cameras: Option<&[Camera]>,
    min: Vec3,
    max: Vec3,
    viewport: (u32, u32),
) -> Camera {
    if let Some(cams) = axes_cameras {
        if let Some(cam) = cams.get(axes_index) {
            return cam.clone();
        }
    }

    let mut cam = default_3d_camera_for_bounds(min, max, viewport);

    if let Some(meta) = figure.axes_metadata(axes_index) {
        if let (Some(az), Some(el)) = (meta.view_azimuth_deg, meta.view_elevation_deg) {
            cam.set_view_angles_deg(az, el);
            cam.fit_figure_perspective_bounds(min, max, viewport);
        }
    }

    cam
}

fn get_axes_title_and_labels(figure: &Figure, axes_index: usize) -> AxesTextLabels {
    let meta = figure.axes_metadata(axes_index);
    let title = meta
        .and_then(|m| m.title.as_ref())
        .or(figure.title.as_ref())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let subtitle = meta
        .and_then(|m| m.subtitle.as_ref())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let x_label = meta
        .and_then(|m| m.x_label.as_ref())
        .or(figure.x_label.as_ref())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let y_label = meta
        .and_then(|m| m.y_label.as_ref())
        .or(figure.y_label.as_ref())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let z_label = meta
        .and_then(|m| m.z_label.as_ref())
        .or(figure.z_label.as_ref())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    AxesTextLabels {
        title,
        subtitle,
        x_label,
        y_label,
        z_label,
    }
}

fn text_scale_from_font_size(font_size: Option<f32>, default_scale: u32) -> u32 {
    let base = font_size.unwrap_or((default_scale.max(1) * 8) as f32);
    ((base / 8.0).round() as i32).clamp(1, 4) as u32
}

fn get_axes_style_and_display_prefs(
    figure: &Figure,
    axes_index: usize,
) -> (u32, u32, u32, bool, bool, bool) {
    let Some(meta) = figure.axes_metadata(axes_index) else {
        return (
            2,
            2,
            1,
            figure.grid_enabled,
            figure.minor_grid_enabled,
            figure.box_enabled,
        );
    };

    let title_scale = text_scale_from_font_size(
        meta.title_style.font_size.or(meta.subtitle_style.font_size),
        2,
    );
    let label_font = meta
        .x_label_style
        .font_size
        .or(meta.y_label_style.font_size)
        .or(meta.z_label_style.font_size);
    let label_scale = text_scale_from_font_size(label_font, 2);
    let tick_scale = text_scale_from_font_size(meta.axes_style.font_size, 1);

    (
        title_scale,
        label_scale,
        tick_scale,
        meta.grid_enabled,
        figure.minor_grid_enabled_for_axes(axes_index),
        meta.box_enabled,
    )
}

fn project_vertex(vertex: &crate::core::Vertex, axes: &AxesView) -> Option<ScreenVertex> {
    let pos = Vec3::from_array(vertex.position);
    let color = to_u8_rgba(vertex.color);
    if axes.has_3d_content {
        project_axes_3d(pos, axes, color)
    } else {
        let pos = axes
            .y_direction
            .model_matrix(axes.bounds_2d.2, axes.bounds_2d.3)
            .transform_point3(pos);
        Some(project_2d(pos, axes.plot_rect, axes.bounds_2d, color))
    }
}

fn project_axes_3d(pos: Vec3, axes: &AxesView, color: [u8; 4]) -> Option<ScreenVertex> {
    let pos = axes
        .y_direction
        .model_matrix(axes.bounds_3d.0.y, axes.bounds_3d.1.y)
        .transform_point3(pos);
    axes.camera_3d
        .as_ref()
        .and_then(|camera| project_3d(pos, axes.plot_rect, camera, color))
}

// Use the same bundled proportional face as egui, including for headless builds.
/// Resolve the same named faces as the overlay without relying on host fonts.
fn export_font(name: Option<&str>) -> &'static ab_glyph::FontRef<'static> {
    static FONTS: std::sync::OnceLock<[ab_glyph::FontRef<'static>; 5]> = std::sync::OnceLock::new();
    let faces = FONTS.get_or_init(|| {
        let [regular, medium, semibold] = crate::ui_font_data::faces();
        [
            epaint_default_fonts::UBUNTU_LIGHT,
            epaint_default_fonts::HACK_REGULAR,
            regular,
            medium,
            semibold,
        ]
        .map(|bytes| ab_glyph::FontRef::try_from_slice(bytes).expect("bundled plot font"))
    });
    let index = [
        "proportional",
        "monospace",
        "Inter",
        "Inter Medium",
        "Inter SemiBold",
    ]
    .iter()
    .position(|family| family.eq_ignore_ascii_case(name.unwrap_or_default()))
    .unwrap_or(0);
    &faces[index]
}

fn layout_text(
    font: &ab_glyph::FontRef<'_>,
    text: &str,
    scale: u32,
    mut visit: impl FnMut(ab_glyph::Glyph),
) -> (i32, i32) {
    use ab_glyph::{Font, ScaleFont};
    let face = font.as_scaled(8.0 * scale.max(1) as f32 + 5.0);
    let mut x = 0.;
    let mut previous = None;
    for ch in text.chars() {
        let id = face.glyph_id(ch);
        if let Some(prev) = previous {
            x += face.kern(prev, id);
        }
        visit(id.with_scale_and_position(face.scale(), ab_glyph::point(x, face.ascent())));
        x += face.h_advance(id);
        previous = Some(id);
    }
    (x.ceil() as i32, face.height().ceil() as i32)
}

fn text_size(font: &ab_glyph::FontRef<'_>, text: &str, scale: u32) -> (i32, i32) {
    layout_text(font, text, scale, |_| {})
}

fn draw_text(canvas: &mut Canvas, x: i32, y: i32, text: &str, scale: u32, color: [u8; 4]) {
    draw_tick_text(
        canvas,
        TextAnchor {
            x,
            y,
            frac_x: 0.,
            frac_y: 0.,
        },
        text,
        scale,
        color,
        0.,
    );
}

fn draw_tick_text(
    canvas: &mut Canvas,
    anchor: TextAnchor,
    text: &str,
    scale: u32,
    color: [u8; 4],
    angle_degrees: f64,
) {
    use ab_glyph::Font;
    let font = canvas.font;
    let (w, h) = text_size(font, text, scale);
    let (sin, cos) = (angle_degrees as f32).to_radians().sin_cos();
    // Snap the anchor once so rounding across zero cannot split a glyph.
    let origin = Vec2::new(w as f32 * anchor.frac_x, h as f32 * anchor.frac_y).round();
    layout_text(font, text, scale, |glyph| {
        if let Some(outline) = font.outline_glyph(glyph) {
            let bounds = outline.px_bounds();
            outline.draw(|x, y, coverage| {
                let p = Vec2::new(bounds.min.x + x as f32, bounds.min.y + y as f32) - origin;
                let px = anchor.x + (p.x * cos - p.y * sin).round() as i32;
                let py = anchor.y + (p.x * sin + p.y * cos).round() as i32;
                canvas.blend_pixel(px, py, with_alpha(color, coverage), 0., false);
            });
        }
    });
}

fn draw_text_centered(
    canvas: &mut Canvas,
    center_x: i32,
    y: i32,
    text: &str,
    scale: u32,
    color: [u8; 4],
) {
    let text_w = text_size(canvas.font, text, scale).0;
    let x = center_x - text_w / 2;
    draw_text(canvas, x, y, text, scale, color);
}

fn draw_2d_axes_decorations(canvas: &mut Canvas, axes: &AxesView) {
    let frame_color = to_u8_rgba(canvas.palette.get_axis_color().to_array());
    let grid_color = to_u8_rgba(canvas.palette.get_grid_color().to_array());
    let minor_grid_color = with_alpha(grid_color, 0.5);
    let text_color = to_u8_rgba(canvas.palette.get_text_color().to_array());

    let (px, py, pw, ph) = axes.plot_rect;
    let left = px as i32;
    let right = (px + pw.saturating_sub(1)) as i32;
    let top = py as i32;
    let bottom = (py + ph.saturating_sub(1)) as i32;

    if axes.axes_kind == AxesKind::Polar {
        draw_polar_axes_decorations(
            canvas,
            axes,
            (left, right, top, bottom),
            grid_color,
            minor_grid_color,
            frame_color,
            text_color,
        );
        draw_axes_titles_and_labels(canvas, axes, text_color);
        return;
    }

    let (x_min, x_max, y_min, y_max) = axes.bounds_2d;
    let data_to_x = |value: f32| -> Option<i32> {
        if value < x_min || value > x_max {
            return None;
        }
        let span = x_max - x_min;
        if !span.is_finite() || span.abs() <= f32::EPSILON {
            return None;
        }
        let t = (value - x_min) / span;
        Some((left as f32 + t * (right - left) as f32).round() as i32)
    };
    let data_to_y = |value: f32| -> Option<i32> {
        if value < y_min || value > y_max {
            return None;
        }
        let span = y_max - y_min;
        if !span.is_finite() || span.abs() <= f32::EPSILON {
            return None;
        }
        let t = (y_max - value) / span;
        let t = axes.y_direction.orient(t, 0., 1.);
        Some((top as f32 + t * (bottom - top) as f32).round() as i32)
    };

    // Project each tick once so grid lines and labels share the exact pixel.
    let ticks =
        |explicit: Option<&[f64]>, min: f32, max: f32, project: &dyn Fn(f32) -> Option<i32>| {
            let values = explicit.map(<[f64]>::to_vec).unwrap_or_else(|| {
                crate::core::plot_renderer::plot_utils::generate_major_ticks(min as f64, max as f64)
            });
            values
                .into_iter()
                .filter_map(|v| project(v as f32).map(|p| (v, p)))
                .collect::<Vec<_>>()
        };
    let x_ticks = ticks(axes.x_ticks.as_deref(), x_min, x_max, &data_to_x);
    let y_ticks = ticks(axes.y_ticks.as_deref(), y_min, y_max, &data_to_y);
    for (vertical, marks, enabled) in [
        (true, &x_ticks, axes.grid_directions[0]),
        (false, &y_ticks, axes.grid_directions[1]),
    ] {
        let mut stroke = |pos: f32, color: [u8; 4], width: f32, style| {
            let vertex = |x, y| ScreenVertex { x, y, z: 0., color };
            let (a, b) = if vertical {
                (vertex(pos, top as f32), vertex(pos, bottom as f32))
            } else {
                (vertex(left as f32, pos), vertex(right as f32, pos))
            };
            canvas.draw_line(a, b, width, style, false);
        };
        if axes.show_minor_grid {
            for pair in marks.windows(2) {
                let start = pair[0].1 as f32;
                let end = pair[1].1 as f32;
                for i in 1..5 {
                    stroke(
                        start + (end - start) * i as f32 / 5.,
                        minor_grid_color,
                        0.8,
                        0,
                    );
                }
            }
        }
        if enabled && axes.grid_line_style != crate::plots::LineStyle::None {
            for &(_, pos) in marks {
                stroke(
                    pos as f32,
                    grid_color,
                    1.,
                    axes.grid_line_style.style_code(),
                );
            }
        }
    }

    if axes.show_box {
        let corners = [
            (left as f32, top as f32),
            (right as f32, top as f32),
            (right as f32, bottom as f32),
            (left as f32, bottom as f32),
        ];
        for i in 0..4 {
            if axes.hidden_rulers[i % 2] {
                continue;
            }
            let a = corners[i];
            let b = corners[(i + 1) % 4];
            canvas.draw_line(
                ScreenVertex {
                    x: a.0,
                    y: a.1,
                    z: 0.0,
                    color: frame_color,
                },
                ScreenVertex {
                    x: b.0,
                    y: b.1,
                    z: 0.0,
                    color: frame_color,
                },
                1.2,
                0,
                false,
            );
        }
    }

    let tick_sc = axes.tick_scale as i32;
    let x_tick_formatter = crate::core::plot_renderer::plot_utils::TickLabelFormatter::new(
        axes.x_tick_format.as_deref(),
    );
    let y_tick_formatter = crate::core::plot_renderer::plot_utils::TickLabelFormatter::new(
        axes.y_tick_format.as_deref(),
    );
    for (xv, x) in x_ticks.into_iter().filter(|_| !axes.hidden_rulers[0]) {
        draw_tick_text(
            canvas,
            TextAnchor {
                x,
                y: bottom + 6 + tick_sc,
                frac_x: 0.5,
                frac_y: 0.0,
            },
            &x_tick_formatter.format(xv),
            axes.tick_scale,
            with_alpha(text_color, 0.9),
            axes.x_tick_label_rotation,
        );
    }
    for (yv, y) in y_ticks.into_iter().filter(|_| !axes.hidden_rulers[1]) {
        draw_tick_text(
            canvas,
            TextAnchor {
                x: if axes.right_y {
                    right + 8 * tick_sc
                } else {
                    left - 8 * tick_sc
                },
                y,
                frac_x: if axes.right_y { 0. } else { 1. },
                frac_y: 0.5,
            },
            &y_tick_formatter.format(yv),
            axes.tick_scale,
            with_alpha(text_color, 0.9),
            axes.y_tick_label_rotation,
        );
    }

    draw_axes_titles_and_labels(canvas, axes, text_color);
}

fn draw_axes_titles_and_labels(canvas: &mut Canvas, axes: &AxesView, text_color: [u8; 4]) {
    if let Some(title) = &axes.title {
        draw_text_centered(
            canvas,
            (axes.viewport.0 + axes.viewport.2 / 2) as i32,
            axes.viewport.1 as i32 + 6,
            title,
            axes.title_scale,
            text_color,
        );
    }
    if let Some(subtitle) = &axes.subtitle {
        draw_text_centered(
            canvas,
            (axes.viewport.0 + axes.viewport.2 / 2) as i32,
            axes.viewport.1 as i32 + 8 + (10 * axes.title_scale) as i32,
            subtitle,
            axes.title_scale.saturating_sub(1).max(1),
            with_alpha(text_color, 0.9),
        );
    }
    if let Some(x_label) = &axes.x_label {
        let label_sc = axes.label_scale as i32;
        draw_text_centered(
            canvas,
            (axes.viewport.0 + axes.viewport.2 / 2) as i32,
            (axes.viewport.1 + axes.viewport.3).saturating_sub((12 + 10 * label_sc) as u32) as i32,
            x_label,
            axes.label_scale,
            text_color,
        );
    }
    if let Some(y_label) = &axes.y_label {
        draw_tick_text(
            canvas,
            TextAnchor {
                x: if axes.right_y {
                    (axes.viewport.0 + axes.viewport.2) as i32 - 13
                } else {
                    axes.viewport.0 as i32 + 13
                },
                y: (axes.plot_rect.1 + axes.plot_rect.3 / 2) as i32,
                frac_x: 0.5,
                frac_y: 0.5,
            },
            y_label,
            axes.label_scale,
            text_color,
            -90.,
        );
    }
}

fn draw_polar_axes_decorations(
    canvas: &mut Canvas,
    axes: &AxesView,
    bounds: (i32, i32, i32, i32),
    grid_color: [u8; 4],
    minor_grid_color: [u8; 4],
    frame_color: [u8; 4],
    text_color: [u8; 4],
) {
    let (left, right, top, bottom) = bounds;
    let cx = (left + right) as f32 * 0.5;
    let cy = (top + bottom) as f32 * 0.5;
    let max_r = ((right - left).min(bottom - top) as f32 * 0.5).max(1.0);

    if axes.show_minor_grid {
        for i in 1..30 {
            if i % 5 == 0 {
                continue;
            }
            draw_screen_circle(canvas, cx, cy, max_r * i as f32 / 30.0, minor_grid_color, 0);
        }
    }
    if axes.show_grid {
        let visible = axes.grid_line_style != crate::plots::LineStyle::None;
        if visible {
            for i in 1..=6 {
                draw_screen_circle(
                    canvas,
                    cx,
                    cy,
                    max_r * i as f32 / 6.0,
                    grid_color,
                    axes.grid_line_style.style_code(),
                );
            }
        }
        for i in 0..12 {
            let theta = i as f32 * std::f32::consts::TAU / 12.0;
            if visible {
                let x = cx + theta.cos() * max_r;
                let y = cy - theta.sin() * max_r;
                canvas.draw_line(
                    ScreenVertex {
                        x: cx,
                        y: cy,
                        z: 0.0,
                        color: grid_color,
                    },
                    ScreenVertex {
                        x,
                        y,
                        z: 0.0,
                        color: grid_color,
                    },
                    1.0,
                    axes.grid_line_style.style_code(),
                    false,
                );
            }
            if i % 3 == 0 {
                let label = format!("{}deg", i * 30);
                draw_text_centered(
                    canvas,
                    (cx + theta.cos() * (max_r + 18.0)) as i32,
                    (cy - theta.sin() * (max_r + 18.0)) as i32,
                    &label,
                    axes.tick_scale,
                    with_alpha(text_color, 0.9),
                );
            }
        }
    }

    if axes.show_box {
        draw_screen_circle(canvas, cx, cy, max_r, frame_color, 0);
    }
}

fn draw_screen_circle(
    canvas: &mut Canvas,
    cx: f32,
    cy: f32,
    radius: f32,
    color: [u8; 4],
    style: i32,
) {
    if !radius.is_finite() || radius <= 0.0 {
        return;
    }
    // Dash the circumference once so the phase continues across polygon edges.
    let length = std::f32::consts::TAU * radius;
    let at = |x| ScreenVertex {
        x,
        y: 0.0,
        z: 0.,
        color,
    };
    let point = |s: f32| {
        let theta = s / radius;
        ScreenVertex {
            x: cx + theta.cos() * radius,
            y: cy - theta.sin() * radius,
            z: 0.,
            color,
        }
    };
    for (a, b) in dash_segments(at(0.), at(length), style, 1.) {
        let n = (96. * (b.x - a.x) / length).ceil().max(1.) as usize;
        let mut prev = point(a.x);
        for i in 1..=n {
            let next = point(a.x + (b.x - a.x) * i as f32 / n as f32);
            canvas.draw_capsule_segment(prev, next, 0.5, false);
            prev = next;
        }
    }
}

fn draw_3d_axes_decorations(canvas: &mut Canvas, axes: &AxesView) {
    let floor_grid_minor = [44, 54, 70, 68];
    let axis_x_color = [235, 80, 80, 230];
    let axis_y_color = [90, 220, 120, 230];
    let axis_z_color = [90, 160, 255, 230];
    let text_color = to_u8_rgba(canvas.palette.get_text_color().to_array());

    let (bmin, bmax) = axes.bounds_3d;
    let Some(_) = axes.camera_3d.as_ref() else {
        return;
    };

    let origin_component = |lo: f32, hi: f32| -> f32 {
        if lo <= 0.0 && hi >= 0.0 {
            0.0
        } else {
            lo
        }
    };
    let ox = origin_component(bmin.x, bmax.x);
    let oy = origin_component(bmin.y, bmax.y);
    let oz = origin_component(bmin.z, bmax.z);
    let floor_z = oz;
    let grid_level = bmin.z - (bmax - bmin).length().max(1.0) * 0.001;
    let min_u = bmin.x;
    let max_u = bmax.x;
    let min_v = bmin.y;
    let max_v = bmax.y;
    let on_grid = |u: f32, v: f32| Vec3::new(u, v, grid_level);

    if axes.show_minor_grid {
        let divisions = 28usize;
        for i in 0..=divisions {
            if i % 4 == 0 {
                continue;
            }
            let t = i as f32 / divisions as f32;
            let u = min_u + t * (max_u - min_u);
            let v = min_v + t * (max_v - min_v);

            let gx0 = on_grid(u, min_v);
            let gx1 = on_grid(u, max_v);
            let gy0 = on_grid(min_u, v);
            let gy1 = on_grid(max_u, v);

            let Some(a0) = project_axes_3d(gx0, axes, floor_grid_minor) else {
                continue;
            };
            let Some(a1) = project_axes_3d(gx1, axes, floor_grid_minor) else {
                continue;
            };
            canvas.draw_line(a0, a1, 0.9, 0, false);

            let Some(b0) = project_axes_3d(gy0, axes, floor_grid_minor) else {
                continue;
            };
            let Some(b1) = project_axes_3d(gy1, axes, floor_grid_minor) else {
                continue;
            };
            canvas.draw_line(b0, b1, 0.9, 0, false);
        }
    }

    if axes.show_grid {
        let divisions = 7usize;
        let floor_grid_major = [74, 86, 106, 116];
        for i in 0..=divisions {
            let t = i as f32 / divisions as f32;
            let u = min_u + t * (max_u - min_u);
            let v = min_v + t * (max_v - min_v);

            let gx0 = on_grid(u, min_v);
            let gx1 = on_grid(u, max_v);
            let gy0 = on_grid(min_u, v);
            let gy1 = on_grid(max_u, v);

            let Some(a0) = project_axes_3d(gx0, axes, floor_grid_major) else {
                continue;
            };
            let Some(a1) = project_axes_3d(gx1, axes, floor_grid_major) else {
                continue;
            };
            canvas.draw_line(a0, a1, 1.1, 0, false);

            let Some(b0) = project_axes_3d(gy0, axes, floor_grid_major) else {
                continue;
            };
            let Some(b1) = project_axes_3d(gy1, axes, floor_grid_major) else {
                continue;
            };
            canvas.draw_line(b0, b1, 1.1, 0, false);
        }
    }

    let x_end = if bmax.x >= ox {
        Vec3::new(bmax.x, oy, floor_z)
    } else {
        Vec3::new(bmin.x, oy, floor_z)
    };
    let y_end = if bmax.y >= oy {
        Vec3::new(ox, bmax.y, floor_z)
    } else {
        Vec3::new(ox, bmin.y, floor_z)
    };
    let z_end = if bmax.z >= oz {
        Vec3::new(ox, oy, bmax.z)
    } else {
        Vec3::new(ox, oy, bmin.z)
    };
    let origin = Vec3::new(ox, oy, oz);

    if let (Some(o), Some(xp)) = (
        project_axes_3d(origin, axes, axis_x_color),
        project_axes_3d(x_end, axes, axis_x_color),
    ) {
        canvas.draw_line(o, xp, 1.8, 0, false);
        draw_text(
            canvas,
            xp.x as i32 + 6,
            xp.y as i32 + 2,
            axes.x_label.as_deref().unwrap_or("x"),
            axes.label_scale,
            axis_x_color,
        );
    }
    if let (Some(o), Some(yp)) = (
        project_axes_3d(origin, axes, axis_y_color),
        project_axes_3d(y_end, axes, axis_y_color),
    ) {
        canvas.draw_line(o, yp, 1.8, 0, false);
        draw_text(
            canvas,
            yp.x as i32 + 6,
            yp.y as i32 + 2,
            axes.y_label.as_deref().unwrap_or("y"),
            axes.label_scale,
            axis_y_color,
        );
    }
    if let (Some(o), Some(zp)) = (
        project_axes_3d(origin, axes, axis_z_color),
        project_axes_3d(z_end, axes, axis_z_color),
    ) {
        canvas.draw_line(o, zp, 1.8, 0, false);
        draw_text(
            canvas,
            zp.x as i32 + 6,
            zp.y as i32 + 2,
            axes.z_label.as_deref().unwrap_or("z"),
            axes.label_scale,
            axis_z_color,
        );
    }

    if let Some(title) = &axes.title {
        draw_text_centered(
            canvas,
            (axes.viewport.0 + axes.viewport.2 / 2) as i32,
            axes.viewport.1 as i32 + 6,
            title,
            axes.title_scale,
            text_color,
        );
    }
}

fn draw_3d_orientation_gizmo(canvas: &mut Canvas, axes: &AxesView) {
    let Some(cam) = axes.camera_3d.as_ref() else {
        return;
    };
    let forward = (cam.target - cam.position).normalize_or_zero();
    if forward.length_squared() < 1e-9 {
        return;
    }
    let world_up = cam.up.normalize_or_zero();
    let right = forward.cross(world_up).normalize_or_zero();
    if right.length_squared() < 1e-9 {
        return;
    }
    let up = right.cross(forward).normalize_or_zero();
    if up.length_squared() < 1e-9 {
        return;
    }

    #[derive(Clone, Copy)]
    struct AxisItem {
        label: &'static str,
        dir_world: Vec3,
        color: [u8; 4],
        z_sort: f32,
    }

    let mut axis_items = [
        AxisItem {
            label: "X",
            dir_world: Vec3::X,
            color: [235, 80, 80, 255],
            z_sort: 0.0,
        },
        AxisItem {
            label: "Y",
            dir_world: Vec3::Y * axes.y_direction.orient(1., -1., 1.),
            color: [90, 220, 120, 255],
            z_sort: 0.0,
        },
        AxisItem {
            label: "Z",
            dir_world: Vec3::Z,
            color: [90, 160, 255, 255],
            z_sort: 0.0,
        },
    ];

    for a in &mut axis_items {
        let x = a.dir_world.dot(right);
        let y = a.dir_world.dot(up);
        let z = a.dir_world.dot(-forward);
        a.z_sort = z;
        a.dir_world = Vec3::new(x, y, z);
    }
    axis_items.sort_by(|a, b| a.z_sort.total_cmp(&b.z_sort));

    let scale = ((axes.viewport.2.min(axes.viewport.3) as f32) / 720.0).clamp(0.8, 1.6);
    let gizmo_size =
        ((axes.viewport.2.min(axes.viewport.3) as f32) * 0.16).clamp(44.0, 110.0) * scale;
    let axis_len = gizmo_size * 0.65;
    // Inset the origin so every arm and its label stays whole (see `core::triad`).
    let dirs: Vec<[f32; 2]> = axis_items
        .iter()
        .filter_map(|a| {
            let d = Vec2::new(a.dir_world.x, -a.dir_world.y);
            let m = d.length();
            (m.is_finite() && m >= 1e-4).then(|| [d.x / m, d.y / m])
        })
        .collect();
    let (vx, vy, vw, vh) = (
        axes.viewport.0 as f32,
        axes.viewport.1 as f32,
        axes.viewport.2 as f32,
        axes.viewport.3 as f32,
    );
    let [ox, oy] = crate::core::triad::triad_origin(
        [vx, vy],
        [vx + vw, vy + vh],
        (30.0 * scale).round(),
        axis_len + 24.0 * scale,
        &dirs,
    );
    let origin = Vec2::new(ox.round(), oy.round());
    canvas.draw_disc(
        origin,
        (2.0 * scale).max(1.0),
        [210, 214, 224, 255],
        0.0,
        false,
    );

    let head_len = (8.0 * scale).min(axis_len * 0.35);
    let head_w = 5.0 * scale;
    for a in &axis_items {
        let dir2 = Vec2::new(a.dir_world.x, -a.dir_world.y);
        let mag = dir2.length();
        if !mag.is_finite() || mag < 1e-4 {
            continue;
        }
        let d = dir2 / mag;
        let end = origin + d * axis_len;
        canvas.draw_line(
            ScreenVertex {
                x: origin.x,
                y: origin.y,
                z: 0.0,
                color: a.color,
            },
            ScreenVertex {
                x: end.x,
                y: end.y,
                z: 0.0,
                color: a.color,
            },
            (2.0 * scale).max(1.2),
            0,
            false,
        );

        let base = end - d * head_len;
        let perp = Vec2::new(-d.y, d.x);
        canvas.draw_line(
            ScreenVertex {
                x: end.x,
                y: end.y,
                z: 0.0,
                color: a.color,
            },
            ScreenVertex {
                x: (base + perp * head_w).x,
                y: (base + perp * head_w).y,
                z: 0.0,
                color: a.color,
            },
            (2.0 * scale).max(1.2),
            0,
            false,
        );
        canvas.draw_line(
            ScreenVertex {
                x: end.x,
                y: end.y,
                z: 0.0,
                color: a.color,
            },
            ScreenVertex {
                x: (base - perp * head_w).x,
                y: (base - perp * head_w).y,
                z: 0.0,
                color: a.color,
            },
            (2.0 * scale).max(1.2),
            0,
            false,
        );

        let label_pos = end + d * (10.0 * scale);
        draw_text(
            canvas,
            label_pos.x as i32 - 3,
            label_pos.y as i32 - 3,
            a.label,
            1,
            a.color,
        );
    }
}

fn draw_legend_for_axes(canvas: &mut Canvas, figure: &Figure, index: usize, axes: &AxesView) {
    let visible = if index == figure.active_axes_index {
        figure.legend_is_visible()
    } else {
        figure
            .axes_metadata(index)
            .is_some_and(|meta| meta.legend_enabled && meta.legend_style.visible)
    };
    if !visible {
        return;
    }
    let entries = figure.legend_entries_for_axes(index);
    if entries.is_empty() {
        return;
    }

    let max_entries = entries.len().min(8);
    let pad = 10i32;
    let row_h = 20i32;
    // Fit the longest label (drawn after a 34 px swatch column), within the axes.
    let widest_label = entries
        .iter()
        .take(max_entries)
        .map(|entry| {
            text_size(
                canvas.font,
                if entry.label.is_empty() {
                    "Series"
                } else {
                    &entry.label
                },
                1,
            )
            .0
        })
        .max()
        .unwrap_or(0);
    let legend_w = (34 + widest_label + pad)
        .max(92)
        .min((axes.viewport.2 as i32 - 2 * pad).max(92));
    let legend_h = row_h * max_entries as i32 + 10;
    let x = (axes.plot_rect.0 + axes.plot_rect.2) as i32 - legend_w - pad;
    let y = axes.plot_rect.1 as i32 + pad;

    canvas.fill_rect(
        x,
        y,
        legend_w,
        legend_h,
        to_u8_rgba(canvas.palette.get_background_color().to_array()),
    );
    canvas.stroke_rect(
        x,
        y,
        legend_w,
        legend_h,
        to_u8_rgba(canvas.palette.get_axis_color().to_array()),
        1.0,
    );

    for (i, entry) in entries.into_iter().take(max_entries).enumerate() {
        let yy = y + 6 + i as i32 * row_h + row_h / 2;
        let swatch_x0 = x + 10;
        let swatch_x1 = swatch_x0 + 18;
        let swatch_color = to_u8_rgba(entry.color.to_array());
        // The swatch repeats the series' dash pattern, as the interactive legend draws it.
        for (a, b) in crate::plots::legend_swatch::legend_dashes(
            entry.line_style,
            swatch_x0 as f32,
            swatch_x1 as f32,
            1.0,
        ) {
            canvas.draw_line(
                ScreenVertex {
                    x: a,
                    y: yy as f32,
                    z: 0.0,
                    color: swatch_color,
                },
                ScreenVertex {
                    x: b,
                    y: yy as f32,
                    z: 0.0,
                    color: swatch_color,
                },
                2.0,
                0,
                false,
            );
        }

        let label = if entry.label.is_empty() {
            "Series".to_string()
        } else {
            entry.label
        };
        let color = to_u8_rgba(canvas.palette.get_text_color().to_array());
        draw_text(canvas, x + 34, yy - 7, &label, 1, color);
    }
}

pub async fn render_figure_rgba_bytes(
    mut figure: Figure,
    width: u32,
    height: u32,
    theme: Option<PlotThemeConfig>,
    camera: Option<&Camera>,
    axes_cameras: Option<&[Camera]>,
    _textmark: Option<&str>,
) -> Result<Vec<u8>, String> {
    let width = width.max(1);
    let height = height.max(1);
    let palette = theme
        .unwrap_or_else(crate::styling::export_theme_config)
        .for_figure(figure.theme_mode)
        .build_theme();
    let bg = if is_default_figure_bg(figure.background_color) {
        palette.get_background_color()
    } else {
        figure.background_color
    };
    let mut canvas = Canvas::new(width, height, to_u8_rgba(bg.to_array()), palette);

    figure.project_y_overlays();
    let viewports = crate::core::axes_layout::figure_viewports_px(&figure, width, height);
    let axes_count = viewports.len();
    let mut right_margin = vec![0; axes_count];
    for i in 0..axes_count {
        if let Some(parent) = figure.axes_overlay_parent(i).filter(|&p| p < axes_count) {
            let rotation = figure
                .axes_metadata(i)
                .and_then(|m| m.y_tick_label_rotation)
                .unwrap_or(0.);
            let margin = (40 + rotation_margin(rotation, 24)).min(viewports[parent].2 / 5);
            right_margin[parent] = margin;
            right_margin[i] = margin;
        }
    }
    // The two rulers share the exact same data rectangle. Reserve extra
    // space for right-side tick text without moving the left-side labels.
    let plot_rect_for = |i: usize, has_3d: bool| {
        let owner = figure
            .axes_overlay_parent(i)
            .filter(|&p| p < axes_count)
            .unwrap_or(i);
        let meta = figure.axes_metadata(owner);
        let mut viewport = viewports[owner];
        viewport.2 = viewport.2.saturating_sub(right_margin[i]);
        let mut rect = compute_plot_rect(
            viewport,
            has_3d,
            meta.and_then(|m| m.x_tick_label_rotation).unwrap_or(0.),
            meta.and_then(|m| m.y_tick_label_rotation).unwrap_or(0.),
        );
        if !has_3d
            && (figure.axes_kind(owner) == AxesKind::Polar
                || meta.is_some_and(|m| m.square_plot_box))
        {
            rect = square_plot_rect(rect);
        }
        rect
    };

    let has_3d_flags: Vec<bool> = (0..axes_count)
        .map(|axes_index| axes_has_3d_content(&figure, axes_index))
        .collect();
    let plot_rects: Vec<_> = has_3d_flags
        .iter()
        .enumerate()
        .map(|(i, &has_3d)| plot_rect_for(i, has_3d))
        .collect();
    let axes_sizes: Vec<_> = plot_rects
        .iter()
        .map(|r| (r.2.max(1), r.3.max(1)))
        .collect();

    let prepared = figure.prepare_axes_extents(&axes_sizes);

    let mut axes_views = Vec::with_capacity(axes_count);
    for axes_index in 0..axes_count {
        let has_3d = has_3d_flags[axes_index];
        let viewport = viewports[axes_index];
        let meta = figure.axes_metadata(axes_index);
        let plot_rect = plot_rects[axes_index];
        let bounds_2d = choose_axes_bounds(&figure, axes_index, prepared.bounds[axes_index]);
        let (bmin, bmax) =
            choose_axes_bounds_3d(&figure, axes_index, prepared.bounds[axes_index], bounds_2d);
        let camera_3d = if has_3d {
            Some(if axes_count == 1 {
                camera.cloned().unwrap_or_else(|| {
                    choose_axes_camera(
                        &figure,
                        axes_index,
                        axes_cameras,
                        bmin,
                        bmax,
                        (plot_rect.2, plot_rect.3),
                    )
                })
            } else {
                choose_axes_camera(
                    &figure,
                    axes_index,
                    axes_cameras,
                    bmin,
                    bmax,
                    (plot_rect.2, plot_rect.3),
                )
            })
        } else {
            None
        };

        let text = get_axes_title_and_labels(&figure, axes_index);
        let (
            x_ticks,
            y_ticks,
            x_tick_format,
            y_tick_format,
            x_tick_label_rotation,
            y_tick_label_rotation,
        ) = figure
            .axes_metadata(axes_index)
            .map(|meta| {
                (
                    meta.x_ticks.as_deref().map(<[f64]>::to_vec),
                    meta.y_ticks.as_deref().map(<[f64]>::to_vec),
                    meta.x_tick_format.clone(),
                    meta.y_tick_format.clone(),
                    meta.x_tick_label_rotation.unwrap_or(0.0),
                    meta.y_tick_label_rotation.unwrap_or(0.0),
                )
            })
            .unwrap_or((None, None, None, None, 0.0, 0.0));
        let (title_scale, label_scale, tick_scale, show_grid, show_minor_grid, show_box) =
            get_axes_style_and_display_prefs(&figure, axes_index);
        let (colorbar_enabled, colormap) = get_axes_colorbar_prefs(&figure, axes_index);

        let overlay = figure.axes_overlay_parent(axes_index).is_some();
        axes_views.push(AxesView {
            right_y: meta.is_some_and(|m| m.y_axis_location == "right"),
            y_direction: figure
                .axes_metadata(axes_index)
                .map(|meta| meta.y_direction)
                .unwrap_or_default(),
            viewport,
            plot_rect,
            bounds_2d,
            bounds_3d: (bmin, bmax),
            camera_3d,
            has_3d_content: has_3d,
            title: if overlay { None } else { text.title },
            subtitle: if overlay { None } else { text.subtitle },
            x_label: if overlay { None } else { text.x_label },
            y_label: if overlay || right_margin[axes_index] != 0 {
                meta.and_then(|m| m.y_label.clone())
            } else {
                text.y_label
            },
            z_label: text.z_label,
            x_ticks,
            y_ticks,
            x_tick_format,
            y_tick_format,
            x_tick_label_rotation,
            y_tick_label_rotation,
            title_scale,
            label_scale,
            tick_scale,
            show_grid,
            hidden_rulers: figure
                .axes_metadata(axes_index)
                .map(|m| [m.ruler.hide_x_ruler, m.ruler.hide_y_ruler])
                .unwrap_or_default(),
            grid_line_style: figure
                .axes_metadata(axes_index)
                .and_then(|m| m.ruler.grid_line_style)
                .unwrap_or_default(),
            grid_directions: figure
                .axes_metadata(axes_index)
                .map(|m| m.major_grid_directions())
                .unwrap_or([show_grid; 3]),
            show_minor_grid,
            show_box,
            axes_kind: figure.axes_kind(axes_index),
            colorbar_enabled,
            colormap,
        });
    }

    // Resolve domain extents before the single geometry pass. Pixel-sized
    // decorations use the final display scale; direction remains separate.
    let axes_view_bounds: Vec<_> = axes_views
        .iter()
        .map(|axes| {
            let (left, right, bottom, top) = axes.bounds_2d;
            (!axes.has_3d_content).then_some((left as f64, right as f64, bottom as f64, top as f64))
        })
        .collect();
    let render_items = figure.render_data_with_axes_with_viewport_and_gpu(
        Some((width, height)),
        Some(&axes_sizes),
        Some(&axes_view_bounds),
        None,
    );

    for (index, axes) in axes_views.iter().enumerate() {
        if !figure.axes_is_live(index) {
            continue;
        }
        canvas.font = export_font(
            figure
                .axes_metadata(index)
                .and_then(|meta| meta.ruler.font_name.as_deref()),
        );
        if axes.has_3d_content {
            draw_3d_axes_decorations(&mut canvas, axes);
        } else {
            draw_2d_axes_decorations(&mut canvas, axes);
        }
    }

    canvas.font = export_font(None);
    for (axes_index, rd) in render_items.iter() {
        if !figure.axes_is_live(*axes_index) {
            continue;
        }
        if rd.vertices.is_empty() {
            continue;
        }
        let Some(axes) = axes_views.get(*axes_index) else {
            continue;
        };
        draw_render_data(&mut canvas, rd, axes);
    }
    for (index, axes) in axes_views.iter().enumerate() {
        if !figure.axes_is_live(index) {
            continue;
        }
        if axes.has_3d_content {
            draw_3d_orientation_gizmo(&mut canvas, axes);
        }
        draw_legend_for_axes(&mut canvas, &figure, index, axes);
        draw_colorbar_for_axes(&mut canvas, axes);
    }

    Ok(canvas.rgba())
}

fn get_axes_colorbar_prefs(figure: &Figure, axes_index: usize) -> (bool, ColorMap) {
    let meta = figure.axes_metadata(axes_index);
    let enabled = figure.colorbar_enabled
        || meta
            .map(|meta| meta.colorbar_enabled)
            .unwrap_or(figure.colorbar_enabled);
    let colormap = meta
        .map(|meta| meta.colormap.clone())
        .unwrap_or_else(|| figure.colormap.clone());
    (enabled, colormap)
}

fn draw_colorbar_for_axes(canvas: &mut Canvas, axes: &AxesView) {
    if !axes.colorbar_enabled {
        return;
    }
    let (_, py, pw, ph) = axes.plot_rect;
    if pw < 48 || ph < 48 {
        return;
    }

    let bar_width = 12_i32;
    let pad = 8_i32;
    let x = (axes.plot_rect.0 + pw) as i32 + pad;
    let y = py as i32 + pad;
    let h = ph as i32 - 2 * pad;
    if h <= 0 {
        return;
    }

    for row in 0..h {
        let t = 1.0 - (row as f32 / (h - 1).max(1) as f32);
        let color = axes.colormap.map_value(t);
        let rgba = [
            (color.x.clamp(0.0, 1.0) * 255.0).round() as u8,
            (color.y.clamp(0.0, 1.0) * 255.0).round() as u8,
            (color.z.clamp(0.0, 1.0) * 255.0).round() as u8,
            255,
        ];
        canvas.fill_rect(x, y + row, bar_width, 1, rgba);
    }
    canvas.stroke_rect(x, y, bar_width, h, [50, 58, 72, 255], 1.0);
}

fn draw_render_data(canvas: &mut Canvas, render_data: &RenderData, axes: &AxesView) {
    let width_px = render_data.material.roughness.max(1.0);
    let style_code = render_data.material.metallic as i32;

    match render_data.pipeline_type {
        PipelineType::AnnotationStroke | PipelineType::AnnotationStrokeDepth => {
            let depth_test = axes.has_3d_content
                && render_data.pipeline_type == PipelineType::AnnotationStrokeDepth;
            let projection = axes.camera_3d.as_ref().map(|camera| {
                let mut camera = camera.clone();
                camera.update_aspect_ratio(
                    axes.plot_rect.2.max(1) as f32 / axes.plot_rect.3.max(1) as f32,
                );
                camera.view_proj_matrix()
            });
            for stroke in render_data.vertices.chunks_exact(6) {
                let face_span = stroke[0].color[3];
                if face_span > 0.0 {
                    if let Some(view_proj) = projection {
                        let clip = view_proj * Vec3::from_array(stroke[0].position).extend(1.0);
                        let span_px =
                            face_span * view_proj.y_axis.y.abs() * axes.plot_rect.3.max(1) as f32
                                / (2.0 * clip.w.abs().max(0.0001));
                        if span_px < 105.0 {
                            continue;
                        }
                    }
                }
                let Some(a) = project_vertex(&stroke[0], axes) else {
                    continue;
                };
                let Some(b) = project_vertex(&stroke[2], axes) else {
                    continue;
                };
                let mut a = a;
                let mut b = b;
                a.color[3] = 255;
                b.color[3] = 255;
                canvas.draw_line(a, b, 2.8, style_code, depth_test);
            }
        }
        PipelineType::EdgeStroke | PipelineType::EdgeStrokeNoDepth => {
            // Six vertices per segment; the first and third are its two endpoints, and
            // tex_coords.y carries the stroke width in CSS px.
            let depth_test =
                axes.has_3d_content && render_data.pipeline_type == PipelineType::EdgeStroke;
            for stroke in render_data.vertices.chunks_exact(6) {
                let Some(a) = project_vertex(&stroke[0], axes) else {
                    continue;
                };
                let Some(b) = project_vertex(&stroke[2], axes) else {
                    continue;
                };
                let width = stroke[0].tex_coords[1].max(1.0);
                canvas.draw_line(a, b, width, style_code, depth_test);
            }
        }
        PipelineType::Lines | PipelineType::LinesNoDepth => {
            let depth_test =
                axes.has_3d_content && render_data.pipeline_type != PipelineType::LinesNoDepth;
            for segment in render_data.vertices.chunks_exact(2) {
                let Some(a) = project_vertex(&segment[0], axes) else {
                    continue;
                };
                let Some(b) = project_vertex(&segment[1], axes) else {
                    continue;
                };
                canvas.draw_line(a, b, width_px, style_code, depth_test);
            }
        }
        PipelineType::Points | PipelineType::Scatter3 => {
            for v in &render_data.vertices {
                let Some(p) = project_vertex(v, axes) else {
                    continue;
                };
                let marker_radius = (v.normal[2].max(1.0) * 0.5).max(1.0);
                canvas.draw_disc(
                    Vec2::new(p.x, p.y),
                    marker_radius,
                    p.color,
                    p.z,
                    axes.has_3d_content,
                );
            }
        }
        PipelineType::Triangles => {
            if axes.has_3d_content && render_data.indices.is_none() {
                return;
            }
            if let Some(indices) = &render_data.indices {
                for tri in indices.chunks_exact(3) {
                    let (Some(v0), Some(v1), Some(v2)) = (
                        render_data.vertices.get(tri[0] as usize),
                        render_data.vertices.get(tri[1] as usize),
                        render_data.vertices.get(tri[2] as usize),
                    ) else {
                        continue;
                    };
                    let (Some(p0), Some(p1), Some(p2)) = (
                        project_vertex(v0, axes),
                        project_vertex(v1, axes),
                        project_vertex(v2, axes),
                    ) else {
                        continue;
                    };
                    canvas.fill_triangle(p0, p1, p2, axes.has_3d_content);
                }
            } else {
                for tri in render_data.vertices.chunks_exact(3) {
                    let (Some(p0), Some(p1), Some(p2)) = (
                        project_vertex(&tri[0], axes),
                        project_vertex(&tri[1], axes),
                        project_vertex(&tri[2], axes),
                    ) else {
                        continue;
                    };
                    canvas.fill_triangle(p0, p1, p2, axes.has_3d_content);
                }
            }
        }
        PipelineType::Textured => {
            if draw_textured_image(canvas, render_data, axes) {
                return;
            }

            if let Some(indices) = &render_data.indices {
                for tri in indices.chunks_exact(3) {
                    let (Some(v0), Some(v1), Some(v2)) = (
                        render_data.vertices.get(tri[0] as usize),
                        render_data.vertices.get(tri[1] as usize),
                        render_data.vertices.get(tri[2] as usize),
                    ) else {
                        continue;
                    };
                    let (Some(p0), Some(p1), Some(p2)) = (
                        project_vertex(v0, axes),
                        project_vertex(v1, axes),
                        project_vertex(v2, axes),
                    ) else {
                        continue;
                    };
                    canvas.fill_triangle(p0, p1, p2, axes.has_3d_content);
                }
            } else {
                for tri in render_data.vertices.chunks_exact(3) {
                    let (Some(p0), Some(p1), Some(p2)) = (
                        project_vertex(&tri[0], axes),
                        project_vertex(&tri[1], axes),
                        project_vertex(&tri[2], axes),
                    ) else {
                        continue;
                    };
                    canvas.fill_triangle(p0, p1, p2, axes.has_3d_content);
                }
            }
        }
    }
}

fn draw_textured_image(canvas: &mut Canvas, render_data: &RenderData, axes: &AxesView) -> bool {
    let Some(ImageData::Rgba8 {
        width,
        height,
        data,
    }) = render_data.image.as_ref()
    else {
        return false;
    };
    if *width == 0 || *height == 0 || data.len() < (*width as usize * *height as usize * 4) {
        return false;
    }

    let projected: Vec<ScreenVertex> = render_data
        .vertices
        .iter()
        .filter_map(|vertex| project_vertex(vertex, axes))
        .collect();
    if projected.is_empty() {
        return false;
    }

    let min_x = projected
        .iter()
        .map(|vertex| vertex.x)
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(0.0) as i32;
    let max_x = projected
        .iter()
        .map(|vertex| vertex.x)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min(canvas.width as f32 - 1.0) as i32;
    let min_y = projected
        .iter()
        .map(|vertex| vertex.y)
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(0.0) as i32;
    let max_y = projected
        .iter()
        .map(|vertex| vertex.y)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min(canvas.height as f32 - 1.0) as i32;
    if min_x > max_x || min_y > max_y {
        return false;
    }

    let dst_w = (max_x - min_x).max(1) as f32;
    let dst_h = (max_y - min_y).max(1) as f32;
    let src_w = (*width).saturating_sub(1).max(1) as f32;
    let src_h = (*height).saturating_sub(1).max(1) as f32;
    let depth = projected.iter().map(|vertex| vertex.z).sum::<f32>() / projected.len() as f32;

    for y in min_y..=max_y {
        let v = (y - min_y) as f32 / dst_h;
        let v = axes.y_direction.orient(v, 0., 1.);
        let src_y = (v * src_h).round().clamp(0.0, src_h) as usize;
        for x in min_x..=max_x {
            let u = (x - min_x) as f32 / dst_w;
            let src_x = (u * src_w).round().clamp(0.0, src_w) as usize;
            let src = (src_y * *width as usize + src_x) * 4;
            canvas.blend_pixel(
                x,
                y,
                [data[src], data[src + 1], data[src + 2], data[src + 3]],
                depth,
                axes.has_3d_content,
            );
        }
    }

    true
}

/// The 8 × 8 bitmap the CPU rasterizer sets `ch` in (one byte per row, top row first, bit 0 the
/// leftmost column), from the basic Latin and Latin-1 sets; `None` for a character neither has.
pub fn glyph_bitmap(ch: char) -> Option<[u8; 8]> {
    use font8x8::LATIN_FONTS;
    BASIC_FONTS.get(ch).or_else(|| LATIN_FONTS.get(ch))
}

pub fn encode_png_bytes(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    use image::{ImageBuffer, ImageFormat, Rgba};

    let image = ImageBuffer::<Rgba<u8>, _>::from_raw(width.max(1), height.max(1), rgba.to_vec())
        .ok_or_else(|| "Failed to create image buffer for CPU PNG encoding".to_string())?;
    let mut out = std::io::Cursor::new(Vec::new());
    image
        .write_to(&mut out, ImageFormat::Png)
        .map_err(|err| format!("Failed to encode CPU PNG bytes: {err}"))?;
    Ok(out.into_inner())
}

pub async fn render_figure_png_bytes(
    figure: Figure,
    width: u32,
    height: u32,
    theme: Option<PlotThemeConfig>,
    camera: Option<&Camera>,
    axes_cameras: Option<&[Camera]>,
    textmark: Option<&str>,
) -> Result<Vec<u8>, String> {
    let rgba =
        render_figure_rgba_bytes(figure, width, height, theme, camera, axes_cameras, textmark)
            .await?;
    encode_png_bytes(width.max(1), height.max(1), &rgba)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plots::{MeshEdgeMode, MeshFieldLocation, MeshPlot, MeshScalarField};
    use glam::Vec3;
    use std::collections::BTreeSet;

    #[test]
    fn cpu_figure_fit_uses_plot_rect_and_keeps_explicit_camera() {
        let figure = Figure::new();
        let min = Vec3::new(-3.0, -2.0, -1.0);
        let max = Vec3::new(5.0, 4.0, 8.0);
        let wide = choose_axes_camera(&figure, 0, None, min, max, (1200, 400));
        let narrow = choose_axes_camera(&figure, 0, None, min, max, (200, 700));
        assert!(
            (narrow.position - narrow.target).length() > (wide.position - wide.target).length()
        );
        let mut explicit = Camera::new();
        explicit.position = Vec3::new(40.0, 30.0, 20.0);
        let chosen =
            choose_axes_camera(&figure, 0, Some(&[explicit.clone()]), min, max, (200, 700));
        assert_eq!(chosen.position, explicit.position);
        assert_eq!(chosen.target, explicit.target);
    }

    #[test]
    fn cpu_export_large_line_tessellates_once_after_limit_resolution() {
        let mut figure = Figure::new();
        let n = 16_384;
        figure.add_line_plot(
            crate::plots::LinePlot::new(
                (0..n).map(|i| i as f64 / (n - 1) as f64).collect(),
                (0..n)
                    .map(|i| 0.2 + 0.1 * (i as f64 * 0.001).sin())
                    .collect(),
            )
            .unwrap(),
        );
        figure.set_axes_limits(0, Some((-1.0, 2.0)), Some((-1.0, 2.0)));
        crate::plots::line::take_viewport_tessellations();
        let output = pollster::block_on(render_figure_rgba_bytes(
            figure, 160, 120, None, None, None, None,
        ))
        .unwrap();
        assert_eq!(output.len(), 160 * 120 * 4);
        assert_eq!(crate::plots::line::take_viewport_tessellations(), 1);
    }

    #[test]
    fn cpu_export_places_independent_axes_and_spans_in_their_own_regions() {
        for spanned in [false, true] {
            let mut figure = Figure::new();
            for (axes, color) in [Vec4::new(1., 0., 0., 1.), Vec4::new(0., 0., 1., 1.)]
                .into_iter()
                .enumerate()
            {
                figure.ensure_axes(axes);
                if spanned {
                    let region = if axes == 0 {
                        crate::plots::AxesGridCell::from_slots(1, 3, [0, 1]).unwrap()
                    } else {
                        crate::plots::AxesGridCell::single(1, 3, 2)
                    };
                    figure.set_axes_grid_cell(axes, region).unwrap();
                } else {
                    figure.set_axes_position(axes, [0.05 + axes as f64 * 0.5, 0.1, 0.4, 0.8]);
                }
                figure.set_axes_limits(axes, Some((0., 10.)), Some((0., 10.)));
                figure.set_axes_grid_enabled(axes, false);
                figure.set_axes_legend_enabled(axes, false);
                figure.add_line_plot_on_axes(
                    crate::plots::LinePlot::new(vec![2., 8.], vec![5., 5.])
                        .unwrap()
                        .with_style(color, 3., crate::plots::LineStyle::Solid),
                    axes,
                );
            }
            let rgba = pollster::block_on(render_figure_rgba_bytes(
                figure, 480, 240, None, None, None, None,
            ))
            .unwrap();
            let boundary = if spanned { 320 } else { 240 };
            let mut counts = [0_usize; 2];
            for (pixel, rgba) in rgba.chunks_exact(4).enumerate() {
                if rgba[0] > 200 && rgba[1] < 60 && rgba[2] < 60 {
                    assert!(pixel % 480 < boundary, "left series escaped its region");
                    counts[0] += 1;
                } else if rgba[0] < 60 && rgba[1] < 60 && rgba[2] > 200 {
                    assert!(pixel % 480 >= boundary, "right series escaped its region");
                    counts[1] += 1;
                }
            }
            assert!(
                counts.iter().all(|count| *count > 10),
                "missing series: {counts:?}"
            );
        }
    }

    #[test]
    fn cpu_export_y_direction_flips_asymmetric_data_with_ordered_limits() {
        use crate::plots::figure::YDirection;
        let mut figure = Figure::new();
        figure.add_line_plot(
            crate::plots::LinePlot::new(vec![1., 9.], vec![2., 2.])
                .unwrap()
                .with_style(
                    Vec4::new(1., 0., 0., 1.),
                    3.,
                    crate::plots::LineStyle::Solid,
                ),
        );
        figure.set_axes_limits(0, Some((0., 10.)), Some((0., 10.)));
        figure.set_axes_grid_enabled(0, false);
        figure.set_axes_legend_enabled(0, false);
        let red_centroid = |figure| {
            let rgba = pollster::block_on(render_figure_rgba_bytes(
                figure, 320, 240, None, None, None, None,
            ))
            .unwrap();
            let ys: Vec<_> = rgba
                .chunks_exact(4)
                .enumerate()
                .filter(|(_, p)| p[0] > 200 && p[1] < 60 && p[2] < 60)
                .map(|(index, _)| (index / 320) as f64)
                .collect();
            assert!(ys.len() > 10);
            ys.iter().sum::<f64>() / ys.len() as f64
        };
        let normal = red_centroid(figure.clone());
        figure.set_axes_y_direction(0, YDirection::Reverse);
        assert_eq!(figure.axes_metadata(0).unwrap().y_limits, Some((0., 10.)));
        let reverse = red_centroid(figure.clone());
        assert!(normal - reverse > 60., "normal={normal}, reverse={reverse}");

        // Keep the existing reversed ruler and use independent limits on
        // the other side. Switching the active ruler must not move a trace.
        assert!(figure.select_y_side(0, true));
        figure.set_axes_limits(0, Some((0., 10.)), Some((100., 200.)));
        figure.add_line_plot(
            crate::plots::LinePlot::new(vec![1., 9.], vec![120., 120.])
                .unwrap()
                .with_style(
                    Vec4::new(0., 0., 1., 1.),
                    3.,
                    crate::plots::LineStyle::Solid,
                ),
        );
        let render = |f| {
            pollster::block_on(render_figure_rgba_bytes(
                f, 320, 240, None, None, None, None,
            ))
            .unwrap()
        };
        let right = render(figure.clone());
        let saved = crate::event::FigureScene::capture(&figure);
        let restored = saved.into_figure().unwrap();
        assert_eq!(restored.axes_count(), 1);
        assert!(right == render(restored));
        assert!(figure.select_y_side(0, false));
        assert!(right == render(figure));
        let pixels = |channel: usize| {
            right
                .chunks_exact(4)
                .enumerate()
                .filter(|(_, p)| p[channel] > 200 && p[1] < 60 && p[2 - channel] < 60)
                .map(|(index, _)| index / 320)
                .collect::<Vec<_>>()
        };
        let (red, blue) = (pixels(0), pixels(2));
        assert!(red.len() > 10 && blue.len() > 10);
        assert!(red.iter().max().unwrap() + 60 < *blue.iter().min().unwrap());
    }

    #[test]
    fn headless_axes_keep_frame_grid_and_tick_labels_inside_image() {
        let render = |name: Option<&str>, hidden| {
            let mut figure = Figure::new().with_title("Wide W, narrow i");
            figure.update_axes_ruler_style(0, |style| {
                style.font_name = name.map(str::to_owned);
                style.hide_y_ruler = hidden;
            });
            pollster::block_on(render_figure_rgba_bytes(
                figure, 320, 240, None, None, None, None,
            ))
            .unwrap()
        };
        let default = render(None, false);
        assert!(default != render(None, true));
        assert!(default == render(Some("Unavailable family"), false));
        assert!(default != render(Some("monospace"), false));
        assert!(default != render(Some("Inter"), false));
        for (width, height) in [(640, 480), (768, 512), (1280, 720)] {
            let mut figure = Figure::new()
                .with_title("Range against speed")
                .with_labels("Speed", "Range");
            figure.add_line_plot(
                crate::plots::LinePlot::new(vec![0., 10., 20.], vec![0., 17., 3.])
                    .unwrap()
                    .with_label("Calculated range"),
            );
            figure.set_axes_limits(0, Some((0., 20.)), Some((0., 20.)));
            figure.set_axes_grid_enabled(0, true);
            figure.set_axes_box_enabled(0, true);
            figure.set_axes_legend_enabled(0, true);
            let vp = crate::core::axes_layout::figure_viewports_px(&figure, width, height)[0];
            let (l, t, w, h) = compute_plot_rect(vp, false, 0., 0.);
            let (r, b) = (l + w - 1, t + h - 1);
            assert!(l > 0 && t > 0 && r < width - 1 && b < height - 1);
            let rgba = pollster::block_on(render_figure_rgba_bytes(
                figure, width, height, None, None, None, None,
            ))
            .unwrap();
            let ink = |x: u32, y: u32| {
                let i = ((width * y + x) * 4) as usize;
                rgba[i..i + 3] != rgba[..3]
            };
            // The legend's top edge spans the otherwise empty upper right corner.
            assert!(
                (r - 80..r - 15).all(|x| ink(x, t + 10)),
                "missing 2D legend"
            );
            for (x, y) in [(l, t), (r, t), (l, b), (r, b)] {
                assert!(ink(x, y), "missing border at {x},{y}");
            }
            for v in crate::core::plot_renderer::plot_utils::generate_major_ticks(0., 20.) {
                if v <= 0. || v >= 20. {
                    continue;
                }
                let x = (l as f64 + v / 20. * (w - 1) as f64).round() as u32;
                let y = (t as f64 + (20. - v) / 20. * (h - 1) as f64).round() as u32;
                assert!((t..b).filter(|&py| ink(x, py)).count() > h as usize / 2);
                assert!((l..r).filter(|&px| ink(px, y)).count() > w as usize / 2);
                assert!((x - 6..=x + 6).any(|px| (b + 5..b + 24).any(|py| ink(px, py))));
                assert!((y - 6..=y + 6).any(|py| (l - 32..l - 5).any(|px| ink(px, py))));
            }
        }
    }

    #[test]
    fn cpu_export_respects_explicit_axes_minor_grid_override() {
        let mut figure = Figure::new();
        figure.minor_grid_enabled = true;
        figure.set_axes_minor_grid_enabled(0, false);

        let (_, _, _, _, show_minor_grid, _) = get_axes_style_and_display_prefs(&figure, 0);
        assert!(!show_minor_grid);

        let mut inherited = Figure::new();
        inherited.minor_grid_enabled = true;
        let (_, _, _, _, inherited_minor_grid, _) = get_axes_style_and_display_prefs(&inherited, 0);
        assert!(inherited_minor_grid);

        // Setting the major stroke does not turn minor lines back on.
        figure.set_axes_limits(0, Some((0., 20.)), Some((0., 20.)));
        figure.set_axes_grid_directions(0, [true, false, false]);
        let (l, t, w, h) = compute_plot_rect(
            crate::core::axes_layout::figure_viewports_px(&figure, 640, 480)[0],
            false,
            0.,
            0.,
        );
        let mut count = |style| {
            figure.update_axes_ruler_style(0, |r| r.grid_line_style = Some(style));
            let rgba = pollster::block_on(render_figure_rgba_bytes(
                figure.clone(),
                640,
                480,
                None,
                None,
                None,
                None,
            ))
            .unwrap();
            let x = l + w / 2;
            (t + 5..t + h - 5)
                .filter(|y| {
                    let i = ((y * 640 + x) * 4) as usize;
                    rgba[i..i + 3] != rgba[..3]
                })
                .count()
        };
        use crate::plots::LineStyle;
        assert_eq!(count(LineStyle::None), 0);
        let dotted = count(LineStyle::Dotted);
        let dashed = count(LineStyle::Dashed);
        let solid = count(LineStyle::Solid);
        assert!(0 < dotted && dotted < dashed && dashed < solid);
    }

    #[test]
    fn cpu_export_renders_scalar_mesh_with_colorbar() {
        let mut mesh = MeshPlot::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
            ],
            vec![[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]],
        )
        .expect("tetrahedron boundary mesh should be valid");
        mesh.set_edge_mode(MeshEdgeMode::None);
        mesh.set_scalar_field(Some(MeshScalarField::new(
            "structural.von_mises",
            MeshFieldLocation::Triangle,
            vec![0.0, 0.33, 0.66, 1.0],
        )))
        .expect("triangle scalar field should attach");

        let mut figure = Figure::new();
        figure.colorbar_enabled = true;
        figure.add_mesh_plot(mesh);

        let width = 320;
        let height = 240;
        let rgba = pollster::block_on(render_figure_rgba_bytes(
            figure, width, height, None, None, None, None,
        ))
        .expect("CPU render should succeed");

        let background = &rgba[..4];
        let non_background = rgba
            .chunks_exact(4)
            .filter(|pixel| *pixel != background)
            .count();
        assert!(
            non_background > 2_000,
            "scalar mesh render should not be blank"
        );

        let mut max_vertical_color_variation = 0;
        for x in (width / 2)..(width - 12) {
            let mut colorbar_colors = BTreeSet::new();
            for y in 40..(height - 40) {
                let idx = ((y * width + x) * 4) as usize;
                colorbar_colors.insert([rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]);
            }
            max_vertical_color_variation = max_vertical_color_variation.max(colorbar_colors.len());
        }
        assert!(
            max_vertical_color_variation > 12,
            "colorbar strip should contain a visible gradient; saw {max_vertical_color_variation} unique colors"
        );
    }
}
