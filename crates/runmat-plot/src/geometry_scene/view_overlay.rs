//! Items a host draws over a geometry scene's model: sketch geometry, labels, marks and handles.
//!
//! They are part of the view's own frame. The egui overlay pass paints them after the model on native
//! surfaces and in the browser alike, so a host never needs page elements over the view. World items
//! are projected with the view's camera every frame; screen items are in CSS px from the view's
//! top-left corner. Layers are separate renderer state from [`super::GeometryScenePresentation`]:
//! a layer can change on every pointer move without rebuilding the scene's render data.

use glam::{Mat4, Vec2, Vec3, Vec4};
use serde::{Deserialize, Serialize};

use crate::core::Camera;

/// One named group of items. Setting a layer replaces all its items; an empty layer is removed.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ViewOverlayLayer {
    pub id: String,
    /// Draw order between layers, ascending; ties by id. Items draw in list order.
    #[serde(default)]
    pub z: i32,
    #[serde(default)]
    pub items: Vec<ViewOverlayItem>,
}

/// World: model coordinates (the scene's). Screen: CSS px from the view's top-left (z ignored).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewOverlaySpace {
    #[default]
    World,
    Screen,
}

/// A line's look. Colors are sRGB 0..1 with straight alpha.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ViewOverlayStroke {
    pub color: [f32; 4],
    #[serde(default = "default_width_px")]
    pub width_px: f32,
    /// `[dash, gap]` in CSS px; `None` draws solid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dash_px: Option<[f32; 2]>,
}

fn default_width_px() -> f32 {
    1.0
}

fn default_text_size_px() -> f32 {
    12.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewOverlayMarkerShape {
    Circle,
    Square,
    Diamond,
    Triangle,
    Cross,
    Plus,
}

/// Which part of a text's box sits at its anchor point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewOverlayTextAnchor {
    TopLeft,
    Top,
    TopRight,
    Left,
    #[default]
    Center,
    Right,
    BottomLeft,
    Bottom,
    BottomRight,
}

impl ViewOverlayTextAnchor {
    /// The anchor's place in the box, from (0, 0) top-left to (1, 1) bottom-right.
    pub fn fraction(self) -> [f32; 2] {
        match self {
            Self::TopLeft => [0.0, 0.0],
            Self::Top => [0.5, 0.0],
            Self::TopRight => [1.0, 0.0],
            Self::Left => [0.0, 0.5],
            Self::Center => [0.5, 0.5],
            Self::Right => [1.0, 0.5],
            Self::BottomLeft => [0.0, 1.0],
            Self::Bottom => [0.5, 1.0],
            Self::BottomRight => [1.0, 1.0],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    rename_all = "snake_case",
    rename_all_fields = "camelCase"
)]
pub enum ViewOverlayItem {
    Polyline {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default)]
        space: ViewOverlaySpace,
        points: Vec<[f32; 3]>,
        #[serde(default)]
        closed: bool,
        stroke: ViewOverlayStroke,
    },
    /// A filled simple polygon (concave allowed, no holes), with an optional outline.
    Polygon {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default)]
        space: ViewOverlaySpace,
        points: Vec<[f32; 3]>,
        fill: [f32; 4],
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stroke: Option<ViewOverlayStroke>,
    },
    /// A glyph of constant screen size at a point.
    Marker {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default)]
        space: ViewOverlaySpace,
        at: [f32; 3],
        shape: ViewOverlayMarkerShape,
        size_px: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fill: Option<[f32; 4]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stroke: Option<ViewOverlayStroke>,
    },
    /// Text of constant screen size. `at` plus `offset_px` is the anchor point; `anchor` says which
    /// part of the text's box sits there.
    Text {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default)]
        space: ViewOverlaySpace,
        at: [f32; 3],
        text: String,
        color: [f32; 4],
        #[serde(default = "default_text_size_px")]
        size_px: f32,
        #[serde(default)]
        anchor: ViewOverlayTextAnchor,
        #[serde(default)]
        offset_px: [f32; 2],
        #[serde(default, skip_serializing_if = "Option::is_none")]
        background: Option<[f32; 4]>,
        #[serde(default)]
        angle_deg: f32,
        /// For a label beside its point: when the box would cross the view's edge, it goes to the
        /// point's other side, or is shifted inward if it fits on neither. It also turns to a side
        /// where it covers neither the legend nor another such label. The point never moves.
        /// Rotated text, and a point outside the view, stay as placed.
        #[serde(default)]
        keep_in_view: bool,
    },
}

impl ViewOverlayItem {
    pub fn id(&self) -> Option<&str> {
        match self {
            Self::Polyline { id, .. }
            | Self::Polygon { id, .. }
            | Self::Marker { id, .. }
            | Self::Text { id, .. } => id.as_deref(),
        }
    }
}

/// The item under a point: the topmost one with an id (highest layer, then last in its list).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ViewOverlayPick {
    pub layer_id: String,
    pub item_id: String,
    pub distance_px: f32,
}

/// A view's layers, kept in draw order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ViewOverlay {
    layers: Vec<ViewOverlayLayer>,
}

impl ViewOverlay {
    /// Replaces the layer with this id; a layer without items is removed. Returns whether anything changed.
    pub fn set_layer(&mut self, layer: ViewOverlayLayer) -> bool {
        let existing = self
            .layers
            .iter()
            .position(|current| current.id == layer.id);
        match (existing, layer.items.is_empty()) {
            (Some(index), true) => {
                self.layers.remove(index);
                true
            }
            (None, true) => false,
            (Some(index), false) if self.layers[index] == layer => false,
            (Some(index), false) => {
                self.layers[index] = layer;
                self.sort();
                true
            }
            (None, false) => {
                self.layers.push(layer);
                self.sort();
                true
            }
        }
    }

    pub fn clear(&mut self) -> bool {
        let changed = !self.layers.is_empty();
        self.layers.clear();
        changed
    }

    pub fn layers(&self) -> &[ViewOverlayLayer] {
        &self.layers
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    fn sort(&mut self) {
        self.layers
            .sort_by(|a, b| a.z.cmp(&b.z).then_with(|| a.id.cmp(&b.id)));
    }

    /// The topmost item with an id within `tolerance_px` of `at` (CSS px in the view).
    pub fn pick(
        &self,
        projector: &ViewOverlayProjector,
        at: [f32; 2],
        tolerance_px: f32,
    ) -> Option<ViewOverlayPick> {
        let point = Vec2::from(at);
        for layer in self.layers.iter().rev() {
            for item in layer.items.iter().rev() {
                let Some(id) = item.id() else {
                    continue;
                };
                if let Some(distance) = item_distance(projector, item, point) {
                    if distance <= tolerance_px {
                        return Some(ViewOverlayPick {
                            layer_id: layer.id.clone(),
                            item_id: id.to_string(),
                            distance_px: distance,
                        });
                    }
                }
            }
        }
        None
    }
}

/// Projects world points into a view's CSS px with its camera.
#[derive(Debug, Clone, Copy)]
pub struct ViewOverlayProjector {
    pub view_projection: Mat4,
    /// The view's size in CSS px.
    pub viewport: [f32; 2],
}

impl ViewOverlayProjector {
    /// Projects with `camera` into a view of `viewport` CSS px. The model is drawn with the view's own
    /// aspect ratio, but the camera still holds the previous frame's (a new camera: 16:9) while the
    /// overlay is laid out, so the ratio comes from the view.
    pub fn for_view(camera: &Camera, viewport: [f32; 2]) -> Self {
        let mut camera = camera.clone();
        if viewport[0] > 0.0 && viewport[1] > 0.0 {
            camera.update_aspect_ratio(viewport[0] / viewport[1]);
        }
        Self {
            view_projection: camera.view_proj_matrix(),
            viewport,
        }
    }

    fn screen_of(&self, clip: Vec4) -> Vec2 {
        let ndc = clip.truncate() / clip.w;
        Vec2::new(
            (ndc.x + 1.0) * 0.5 * self.viewport[0],
            (1.0 - ndc.y) * 0.5 * self.viewport[1],
        )
    }

    fn clip(&self, point: [f32; 3]) -> Vec4 {
        self.view_projection * Vec3::from(point).extend(1.0)
    }

    /// A point's place in the view, or `None` behind the camera.
    pub fn point(&self, space: ViewOverlaySpace, point: [f32; 3]) -> Option<Vec2> {
        match space {
            ViewOverlaySpace::Screen => Some(Vec2::new(point[0], point[1])),
            ViewOverlaySpace::World => {
                let clip = self.clip(point);
                (clip.is_finite() && clip.w > NEAR_W).then(|| self.screen_of(clip))
            }
        }
    }

    /// A polyline's visible runs in view px. World segments that cross behind the camera are cut at
    /// the near plane, so a line through the eye splits in two instead of wrapping across the view.
    pub fn polyline(
        &self,
        space: ViewOverlaySpace,
        points: &[[f32; 3]],
        closed: bool,
    ) -> Vec<Vec<Vec2>> {
        if space == ViewOverlaySpace::Screen {
            let mut run: Vec<Vec2> = points.iter().map(|p| Vec2::new(p[0], p[1])).collect();
            if closed && run.len() > 2 {
                run.push(run[0]);
            }
            return if run.len() >= 2 {
                vec![run]
            } else {
                Vec::new()
            };
        }
        let mut path: Vec<Vec4> = points.iter().map(|p| self.clip(*p)).collect();
        if closed && path.len() > 2 {
            path.push(path[0]);
        }
        let mut runs: Vec<Vec<Vec2>> = Vec::new();
        let mut current: Vec<Vec2> = Vec::new();
        for pair in path.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if !a.is_finite() || !b.is_finite() {
                flush(&mut runs, &mut current);
                continue;
            }
            let (a_in, b_in) = (a.w > NEAR_W, b.w > NEAR_W);
            match (a_in, b_in) {
                (false, false) => flush(&mut runs, &mut current),
                (true, true) => {
                    if current.is_empty() {
                        current.push(self.screen_of(a));
                    }
                    current.push(self.screen_of(b));
                }
                (true, false) => {
                    if current.is_empty() {
                        current.push(self.screen_of(a));
                    }
                    current.push(self.screen_of(near_cut(a, b)));
                    flush(&mut runs, &mut current);
                }
                (false, true) => {
                    flush(&mut runs, &mut current);
                    current.push(self.screen_of(near_cut(b, a)));
                    current.push(self.screen_of(b));
                }
            }
        }
        flush(&mut runs, &mut current);
        runs
    }
}

/// Clip-space w below which a point counts as behind the camera.
const NEAR_W: f32 = 1e-5;

/// The point on segment `inside`–`outside` where w reaches the near threshold.
fn near_cut(inside: Vec4, outside: Vec4) -> Vec4 {
    let t = (inside.w - NEAR_W * 2.0) / (inside.w - outside.w);
    inside + (outside - inside) * t.clamp(0.0, 1.0)
}

fn flush(runs: &mut Vec<Vec<Vec2>>, current: &mut Vec<Vec2>) {
    if current.len() >= 2 {
        runs.push(std::mem::take(current));
    } else {
        current.clear();
    }
}

/// Distance from `p` to segment `a`–`b`.
pub fn segment_distance(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let length = ab.length_squared();
    let t = if length <= f32::EPSILON {
        0.0
    } else {
        ((p - a).dot(ab) / length).clamp(0.0, 1.0)
    };
    p.distance(a + ab * t)
}

/// Whether `p` is inside the polygon (even-odd).
pub fn polygon_contains(polygon: &[Vec2], p: Vec2) -> bool {
    let mut inside = false;
    let mut j = polygon.len().wrapping_sub(1);
    for i in 0..polygon.len() {
        let (a, b) = (polygon[i], polygon[j]);
        if (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// The width a text takes, estimated without fonts (pick and layout fallbacks): 0.6 em per char.
pub fn estimated_text_size(text: &str, size_px: f32) -> Vec2 {
    let longest = text
        .lines()
        .map(|line| line.chars().count())
        .max()
        .unwrap_or(0);
    let lines = text.lines().count().max(1);
    Vec2::new(
        longest as f32 * size_px * 0.6,
        lines as f32 * size_px * 1.25,
    )
}

/// The top-left corner of a box of `size` whose `anchor` sits at `point`.
pub fn anchored_box_min(point: Vec2, size: Vec2, anchor: ViewOverlayTextAnchor) -> Vec2 {
    let [fx, fy] = anchor.fraction();
    point - Vec2::new(size.x * fx, size.y * fy)
}

/// Space between a text kept in the view and the view's edge; its background reaches 3 px out.
const VIEW_MARGIN_PX: f32 = 4.0;

/// The top-left corner of a text's box of `size` for the point `at` in the view (both in view px).
/// A text kept in the view takes the first of its point's sides (as placed, across it, below it,
/// both) that is inside the view and clear of the `taken` boxes (`[min, max]`: the legend and the
/// labels placed before it). When none is, it only stays inside the view.
pub fn text_box_min(
    viewport: [f32; 2],
    at: Vec2,
    offset: Vec2,
    size: Vec2,
    anchor: ViewOverlayTextAnchor,
    keep_in_view: bool,
    taken: &[[Vec2; 2]],
) -> Vec2 {
    let min = anchored_box_min(at + offset, size, anchor);
    let in_view = at.cmpge(Vec2::ZERO).all() && at.cmple(Vec2::from(viewport)).all();
    if !keep_in_view || !in_view {
        return min;
    }
    let turned = 2.0 * at - min - size;
    let sides = [
        min,
        Vec2::new(turned.x, min.y),
        Vec2::new(min.x, turned.y),
        turned,
    ];
    let clear = |low: &Vec2| {
        let high = *low + size;
        low.cmpge(Vec2::splat(VIEW_MARGIN_PX)).all()
            && high.cmple(Vec2::from(viewport) - VIEW_MARGIN_PX).all()
            && taken
                .iter()
                .all(|[from, to]| high.cmple(*from).any() || low.cmpge(*to).any())
    };
    if let Some(side) = sides.into_iter().find(clear) {
        return side;
    }
    let place = |min: f32, size: f32, at: f32, view: f32| {
        let last = view - VIEW_MARGIN_PX - size;
        let fits = |min: f32| min >= VIEW_MARGIN_PX && min <= last;
        let other_side = 2.0 * at - min - size;
        if fits(min) {
            min
        } else if fits(other_side) {
            other_side
        } else {
            min.min(last).max(VIEW_MARGIN_PX)
        }
    };
    Vec2::new(
        place(min.x, size.x, at.x, viewport[0]),
        place(min.y, size.y, at.y, viewport[1]),
    )
}

fn item_distance(projector: &ViewOverlayProjector, item: &ViewOverlayItem, p: Vec2) -> Option<f32> {
    match item {
        ViewOverlayItem::Polyline {
            space,
            points,
            closed,
            stroke,
            ..
        } => projector
            .polyline(*space, points, *closed)
            .iter()
            .flat_map(|run| run.windows(2).map(|s| segment_distance(p, s[0], s[1])))
            .reduce(f32::min)
            .map(|d| (d - stroke.width_px * 0.5).max(0.0)),
        ViewOverlayItem::Polygon { space, points, .. } => {
            let runs = projector.polyline(*space, points, true);
            let ring: Vec<Vec2> = runs.first()?.clone();
            if runs.len() == 1 && polygon_contains(&ring, p) {
                return Some(0.0);
            }
            runs.iter()
                .flat_map(|run| run.windows(2).map(|s| segment_distance(p, s[0], s[1])))
                .reduce(f32::min)
        }
        ViewOverlayItem::Marker {
            space, at, size_px, ..
        } => {
            let centre = projector.point(*space, *at)?;
            Some((centre.distance(p) - size_px * 0.5).max(0.0))
        }
        ViewOverlayItem::Text {
            space,
            at,
            text,
            size_px,
            anchor,
            offset_px,
            angle_deg,
            keep_in_view,
            ..
        } => {
            let point = projector.point(*space, *at)?;
            let size = estimated_text_size(text, *size_px);
            let keep = *keep_in_view && *angle_deg == 0.0;
            let offset = Vec2::from(*offset_px);
            // The legend and the other labels aren't known here; a label they turn is picked by its
            // marker.
            let min = text_box_min(projector.viewport, point, offset, size, *anchor, keep, &[]);
            let max = min + size;
            let dx = (min.x - p.x).max(p.x - max.x).max(0.0);
            let dy = (min.y - p.y).max(p.y - max.y).max(0.0);
            Some((dx * dx + dy * dy).sqrt())
        }
    }
}

/// Triangles of a simple polygon by ear clipping (concave allowed). Indices into `points`.
pub fn triangulate(points: &[Vec2]) -> Vec<[usize; 3]> {
    let n = points.len();
    if n < 3 {
        return Vec::new();
    }
    let area: f32 = (0..n)
        .map(|i| {
            let (a, b) = (points[i], points[(i + 1) % n]);
            a.x * b.y - b.x * a.y
        })
        .sum();
    let ccw = area > 0.0;
    let mut remaining: Vec<usize> = (0..n).collect();
    let mut triangles = Vec::with_capacity(n - 2);
    let cross = |a: Vec2, b: Vec2, c: Vec2| (b - a).perp_dot(c - a);
    let mut guard = 0;
    while remaining.len() > 3 && guard < n * n {
        guard += 1;
        let m = remaining.len();
        let mut clipped = false;
        for i in 0..m {
            let (ia, ib, ic) = (
                remaining[(i + m - 1) % m],
                remaining[i],
                remaining[(i + 1) % m],
            );
            let (a, b, c) = (points[ia], points[ib], points[ic]);
            let turn = cross(a, b, c);
            if (turn > 0.0) != ccw || turn.abs() <= f32::EPSILON {
                continue;
            }
            let contains_other = remaining.iter().any(|&k| {
                if k == ia || k == ib || k == ic {
                    return false;
                }
                let p = points[k];
                let (d1, d2, d3) = (cross(a, b, p), cross(b, c, p), cross(c, a, p));
                if ccw {
                    d1 >= 0.0 && d2 >= 0.0 && d3 >= 0.0
                } else {
                    d1 <= 0.0 && d2 <= 0.0 && d3 <= 0.0
                }
            });
            if contains_other {
                continue;
            }
            triangles.push([ia, ib, ic]);
            remaining.remove(i);
            clipped = true;
            break;
        }
        if !clipped {
            // Degenerate (self-touching) input: fan the rest so the fill still covers it.
            break;
        }
    }
    for i in 1..remaining.len().saturating_sub(1) {
        triangles.push([remaining[0], remaining[i], remaining[i + 1]]);
    }
    triangles
}

#[cfg(test)]
#[path = "view_overlay_tests.rs"]
mod tests;
