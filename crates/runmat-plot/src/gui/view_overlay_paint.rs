//! Paints a geometry scene's view overlay (see `geometry_scene::view_overlay`) in the egui pass,
//! over the model, on native surfaces and in the browser alike.

use crate::geometry_scene::view_overlay::{text_box_min, triangulate};
use crate::geometry_scene::{
    ViewOverlay, ViewOverlayItem, ViewOverlayMarkerShape, ViewOverlayProjector, ViewOverlayStroke,
};
use glam::Vec2;

fn color(rgba: [f32; 4]) -> egui::Color32 {
    let channel = |value: f32| (value.clamp(0.0, 1.0) * 255.0).round() as u8;
    egui::Color32::from_rgba_unmultiplied(
        channel(rgba[0]),
        channel(rgba[1]),
        channel(rgba[2]),
        channel(rgba[3]),
    )
}

fn egui_stroke(stroke: &ViewOverlayStroke) -> egui::Stroke {
    egui::Stroke::new(stroke.width_px.max(0.0), color(stroke.color))
}

/// Paints every layer in draw order into `rect` (the view; CSS px = egui points). Labels kept in
/// the view keep clear of the `legend` drawn there and of each other.
pub(crate) fn paint_view_overlay(
    ctx: &egui::Context,
    rect: egui::Rect,
    overlay: &ViewOverlay,
    projector: &ViewOverlayProjector,
    legend: Option<egui::Rect>,
) {
    if overlay.is_empty() {
        return;
    }
    let painter = ctx
        .layer_painter(egui::LayerId::new(
            egui::Order::Middle,
            egui::Id::new("runmat_geometry_view_overlay"),
        ))
        .with_clip_rect(rect);
    let origin = rect.min.to_vec2();
    let at = |p: Vec2| egui::pos2(p.x, p.y) + origin;
    let mut taken: Vec<[Vec2; 2]> = legend
        .map(|legend| legend.translate(-origin))
        .map(|legend| {
            [
                Vec2::new(legend.min.x, legend.min.y),
                Vec2::new(legend.max.x, legend.max.y),
            ]
        })
        .into_iter()
        .collect();
    for layer in overlay.layers() {
        for item in &layer.items {
            paint_item(&painter, projector, item, &at, &mut taken);
        }
    }
}

fn paint_runs(
    painter: &egui::Painter,
    runs: &[Vec<Vec2>],
    stroke: &ViewOverlayStroke,
    at: &impl Fn(Vec2) -> egui::Pos2,
) {
    let line = egui_stroke(stroke);
    if line.width <= 0.0 || line.color.a() == 0 {
        return;
    }
    for run in runs {
        let points: Vec<egui::Pos2> = run.iter().map(|p| at(*p)).collect();
        match stroke.dash_px {
            Some([dash, gap]) if dash > 0.0 && gap > 0.0 => {
                painter.extend(egui::Shape::dashed_line(&points, line, dash, gap));
            }
            _ => {
                painter.add(egui::Shape::line(points, line));
            }
        }
    }
}

fn paint_item(
    painter: &egui::Painter,
    projector: &ViewOverlayProjector,
    item: &ViewOverlayItem,
    at: &impl Fn(Vec2) -> egui::Pos2,
    taken: &mut Vec<[Vec2; 2]>,
) {
    match item {
        ViewOverlayItem::Polyline {
            space,
            points,
            closed,
            stroke,
            ..
        } => {
            let runs = projector.polyline(*space, points, *closed);
            paint_runs(painter, &runs, stroke, at);
        }
        ViewOverlayItem::Polygon {
            space,
            points,
            fill,
            stroke,
            ..
        } => {
            let runs = projector.polyline(*space, points, true);
            // A polygon cut by the near plane is outlined only: its fill would be a guess.
            if runs.len() == 1 && fill[3] > 0.0 {
                let mut ring = runs[0].clone();
                ring.pop();
                let mut mesh = egui::Mesh::default();
                let fill = color(*fill);
                for p in &ring {
                    mesh.colored_vertex(at(*p), fill);
                }
                for [a, b, c] in triangulate(&ring) {
                    mesh.add_triangle(a as u32, b as u32, c as u32);
                }
                painter.add(egui::Shape::mesh(mesh));
            }
            if let Some(stroke) = stroke {
                paint_runs(painter, &runs, stroke, at);
            }
        }
        ViewOverlayItem::Marker {
            space,
            at: point,
            shape,
            size_px,
            fill,
            stroke,
            ..
        } => {
            let Some(centre) = projector.point(*space, *point) else {
                return;
            };
            paint_marker(
                painter,
                at(centre),
                *shape,
                *size_px,
                fill.map(color),
                stroke.as_ref().map(egui_stroke),
            );
        }
        ViewOverlayItem::Text {
            space,
            at: point,
            text,
            color: text_color,
            size_px,
            anchor,
            offset_px,
            background,
            angle_deg,
            keep_in_view,
            ..
        } => {
            let Some(point) = projector.point(*space, *point) else {
                return;
            };
            let galley = painter.layout_no_wrap(
                text.clone(),
                egui::FontId::proportional(size_px.max(1.0)),
                color(*text_color),
            );
            let size = Vec2::new(galley.size().x, galley.size().y);
            let offset = Vec2::from(*offset_px);
            let anchor_point = point + offset;
            let keep = *keep_in_view && *angle_deg == 0.0;
            let min = text_box_min(
                projector.viewport,
                point,
                offset,
                size,
                *anchor,
                keep,
                taken,
            );
            if keep {
                taken.push([min, min + size]);
            }
            if let Some(background) = background {
                let padding = egui::vec2(3.0, 1.0);
                let rect = egui::Rect::from_min_size(at(min), galley.size()).expand2(padding);
                painter.rect_filled(rect, 2.0, color(*background));
            }
            if angle_deg.abs() > f32::EPSILON {
                let angle = angle_deg.to_radians();
                // Rotate about the anchor point: place the unrotated corner, then turn it.
                let offset = min - anchor_point;
                let (sin, cos) = angle.sin_cos();
                let turned = Vec2::new(
                    offset.x * cos - offset.y * sin,
                    offset.x * sin + offset.y * cos,
                );
                let shape = egui::epaint::TextShape::new(
                    at(anchor_point + turned),
                    galley,
                    color(*text_color),
                )
                .with_angle(angle);
                painter.add(shape);
            } else {
                painter.galley(at(min), galley, color(*text_color));
            }
        }
    }
}

fn paint_marker(
    painter: &egui::Painter,
    centre: egui::Pos2,
    shape: ViewOverlayMarkerShape,
    size_px: f32,
    fill: Option<egui::Color32>,
    stroke: Option<egui::Stroke>,
) {
    let r = (size_px * 0.5).max(0.5);
    let fill = fill.unwrap_or(egui::Color32::TRANSPARENT);
    let outline = stroke.unwrap_or(egui::Stroke::NONE);
    let polygon = |points: Vec<egui::Pos2>| {
        painter.add(egui::Shape::convex_polygon(points, fill, outline));
    };
    match shape {
        ViewOverlayMarkerShape::Circle => {
            painter.circle(centre, r, fill, outline);
        }
        ViewOverlayMarkerShape::Square => polygon(vec![
            centre + egui::vec2(-r, -r),
            centre + egui::vec2(r, -r),
            centre + egui::vec2(r, r),
            centre + egui::vec2(-r, r),
        ]),
        ViewOverlayMarkerShape::Diamond => polygon(vec![
            centre + egui::vec2(0.0, -r),
            centre + egui::vec2(r, 0.0),
            centre + egui::vec2(0.0, r),
            centre + egui::vec2(-r, 0.0),
        ]),
        ViewOverlayMarkerShape::Triangle => polygon(vec![
            centre + egui::vec2(0.0, -r),
            centre + egui::vec2(r, r * 0.8),
            centre + egui::vec2(-r, r * 0.8),
        ]),
        ViewOverlayMarkerShape::Cross | ViewOverlayMarkerShape::Plus => {
            // A cross or plus has no area: its stroke, else its fill colour, draws the arms.
            let arms = if stroke.is_some() {
                outline
            } else {
                egui::Stroke::new(1.5, fill)
            };
            let d = if shape == ViewOverlayMarkerShape::Cross {
                [egui::vec2(r, r), egui::vec2(r, -r)]
            } else {
                [egui::vec2(r, 0.0), egui::vec2(0.0, r)]
            };
            for arm in d {
                painter.line_segment([centre - arm, centre + arm], arms);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry_scene::{ViewOverlayLayer, ViewOverlaySpace, ViewOverlayTextAnchor};
    use glam::{Mat4, Vec3};

    #[test]
    fn every_item_kind_paints_shapes_in_the_view() {
        let ctx = egui::Context::default();
        let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, Vec3::Y);
        let projection = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 2.0, 0.1, 100.0);
        let projector = ViewOverlayProjector {
            view_projection: projection * view,
            viewport: [200.0, 100.0],
        };
        let stroke = ViewOverlayStroke {
            color: [0.2, 0.6, 1.0, 1.0],
            width_px: 1.5,
            dash_px: Some([4.0, 3.0]),
        };
        let mut overlay = ViewOverlay::default();
        overlay.set_layer(ViewOverlayLayer {
            id: "all".into(),
            z: 0,
            items: vec![
                ViewOverlayItem::Polyline {
                    id: None,
                    space: ViewOverlaySpace::World,
                    points: vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                    closed: false,
                    stroke: stroke.clone(),
                },
                ViewOverlayItem::Polygon {
                    id: None,
                    space: ViewOverlaySpace::Screen,
                    points: vec![
                        [0.0, 0.0, 0.0],
                        [20.0, 0.0, 0.0],
                        [20.0, 20.0, 0.0],
                        [10.0, 5.0, 0.0],
                        [0.0, 20.0, 0.0],
                    ],
                    fill: [1.0, 0.5, 0.0, 0.3],
                    stroke: Some(ViewOverlayStroke {
                        dash_px: None,
                        ..stroke.clone()
                    }),
                },
                ViewOverlayItem::Marker {
                    id: None,
                    space: ViewOverlaySpace::World,
                    at: [0.0, 0.0, 0.0],
                    shape: ViewOverlayMarkerShape::Plus,
                    size_px: 8.0,
                    fill: Some([1.0, 1.0, 1.0, 1.0]),
                    stroke: None,
                },
                ViewOverlayItem::Text {
                    id: None,
                    space: ViewOverlaySpace::World,
                    at: [0.0, 0.0, 0.0],
                    text: "Top".into(),
                    color: [1.0, 1.0, 1.0, 1.0],
                    size_px: 12.0,
                    anchor: ViewOverlayTextAnchor::BottomLeft,
                    offset_px: [4.0, -4.0],
                    background: Some([0.0, 0.0, 0.0, 0.5]),
                    angle_deg: 30.0,
                    keep_in_view: false,
                },
            ],
        });
        let output = ctx.run(egui::RawInput::default(), |ctx| {
            paint_view_overlay(
                ctx,
                egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(200.0, 100.0)),
                &overlay,
                &projector,
                None,
            );
        });
        // Dashes, the polygon fill and outline, two marker arms, the text and its background.
        assert!(output.shapes.len() >= 6, "{} shapes", output.shapes.len());
    }

    /// Where a mark at `x`, `y` of a 200x100 view and its label are painted: the label's text box
    /// and the mark's center.
    fn painted_label(at: [f32; 2], keep_in_view: bool) -> (egui::Rect, egui::Pos2) {
        let point = [at[0], at[1], 0.0];
        let mut overlay = ViewOverlay::default();
        overlay.set_layer(ViewOverlayLayer {
            id: "marks".into(),
            z: 0,
            items: vec![
                ViewOverlayItem::Marker {
                    id: None,
                    space: ViewOverlaySpace::Screen,
                    at: point,
                    shape: ViewOverlayMarkerShape::Circle,
                    size_px: 12.0,
                    fill: Some([1.0, 0.0, 0.0, 1.0]),
                    stroke: None,
                },
                ViewOverlayItem::Text {
                    id: None,
                    space: ViewOverlaySpace::Screen,
                    at: point,
                    text: "Max 9.848e-6 m".into(),
                    color: [1.0; 4],
                    size_px: 11.0,
                    anchor: ViewOverlayTextAnchor::BottomLeft,
                    offset_px: [8.0, -8.0],
                    background: None,
                    angle_deg: 0.0,
                    keep_in_view,
                },
            ],
        });
        let view = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(200.0, 100.0));
        let projector = ViewOverlayProjector {
            view_projection: Mat4::IDENTITY,
            viewport: [200.0, 100.0],
        };
        let output = egui::Context::default().run(egui::RawInput::default(), |ctx| {
            paint_view_overlay(ctx, view, &overlay, &projector, None);
        });
        let (mut label, mut mark) = (None, None);
        for clipped in &output.shapes {
            match &clipped.shape {
                egui::Shape::Text(text) => {
                    label = Some(egui::Rect::from_min_size(text.pos, text.galley.size()));
                }
                egui::Shape::Circle(circle) => mark = Some(circle.center),
                _ => {}
            }
        }
        (label.expect("a label"), mark.expect("a mark"))
    }

    #[test]
    fn a_label_kept_in_the_view_moves_to_its_marks_other_side_and_the_mark_stays() {
        let view = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(200.0, 100.0));
        for (at, left, above) in [
            ([40.0, 60.0], false, true),
            ([180.0, 60.0], true, true),
            ([40.0, 6.0], false, false),
            ([199.0, 1.0], true, false),
        ] {
            let (label, mark) = painted_label(at, true);
            assert_eq!(mark, egui::pos2(at[0], at[1]), "the mark at {at:?} moved");
            assert!(view.contains_rect(label), "{at:?}: {label:?} is cut off");
            assert_eq!(label.max.x < mark.x, left, "{at:?}: {label:?}");
            assert_eq!(label.max.y < mark.y, above, "{at:?}: {label:?}");
        }
        // Without the option the label stays as placed, across the view's edge.
        assert!(painted_label([180.0, 60.0], false).0.max.x > view.max.x);
    }
}
