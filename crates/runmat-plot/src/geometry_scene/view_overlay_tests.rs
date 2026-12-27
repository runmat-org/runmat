use super::*;

fn layer(id: &str, z: i32, items: Vec<ViewOverlayItem>) -> ViewOverlayLayer {
    ViewOverlayLayer {
        id: id.to_string(),
        z,
        items,
    }
}

fn red() -> [f32; 4] {
    [1.0, 0.0, 0.0, 1.0]
}

fn screen_line(id: &str, from: [f32; 2], to: [f32; 2]) -> ViewOverlayItem {
    ViewOverlayItem::Polyline {
        id: Some(id.to_string()),
        space: ViewOverlaySpace::Screen,
        points: vec![[from[0], from[1], 0.0], [to[0], to[1], 0.0]],
        closed: false,
        stroke: ViewOverlayStroke {
            color: red(),
            width_px: 2.0,
            dash_px: None,
        },
    }
}

/// A camera at +z looking down -z with a 90 degree field of view over a 200 x 100 px view.
fn projector() -> ViewOverlayProjector {
    let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, Vec3::Y);
    let projection = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 2.0, 0.1, 100.0);
    ViewOverlayProjector {
        view_projection: projection * view,
        viewport: [200.0, 100.0],
    }
}

/// The camera a frame starts with can hold another view's ratio: the last frame's, or a new camera's.
#[test]
fn a_view_projects_with_its_own_ratio_whatever_the_camera_holds() {
    let point = [1.0, 0.5, -0.5];
    for viewport in [[576.0, 784.0], [900.0, 400.0]] {
        let mut right = Camera::new();
        right.aspect_ratio = viewport[0] / viewport[1];
        right.mark_dirty();
        let expected = ViewOverlayProjector {
            view_projection: right.view_proj_matrix(),
            viewport,
        }
        .point(ViewOverlaySpace::World, point)
        .unwrap();
        for held in [16.0 / 9.0, 0.5, viewport[0] / viewport[1]] {
            let mut camera = Camera::new();
            camera.update_aspect_ratio(held);
            let got = ViewOverlayProjector::for_view(&camera, viewport)
                .point(ViewOverlaySpace::World, point)
                .unwrap();
            assert!(
                (got - expected).length() < 0.01,
                "{viewport:?} from {held}: {got} instead of {expected}"
            );
        }
    }
}

#[test]
fn layers_parse_from_the_desktop_json() {
    let json = r#"{
        "id": "sketch.entities", "z": 10,
        "items": [
            {"kind": "polyline", "id": "sketch.s1.l1", "points": [[0,0,0],[1,0,0]], "stroke": {"color": [1,0,0,1], "widthPx": 2, "dashPx": [4, 3]}},
            {"kind": "polygon", "space": "screen", "points": [[0,0,0],[10,0,0],[0,10,0]], "fill": [0,0,1,0.2]},
            {"kind": "marker", "at": [0,0,0], "shape": "circle", "sizePx": 6, "fill": [1,1,1,1]},
            {"kind": "text", "at": [0,0,0], "text": "Top", "color": [1,1,1,1], "anchor": "bottom_left", "offsetPx": [4, -4]}
        ]
    }"#;
    let parsed: ViewOverlayLayer = serde_json::from_str(json).expect("layer parses");
    assert_eq!(parsed.items.len(), 4);
    match &parsed.items[0] {
        ViewOverlayItem::Polyline { stroke, space, .. } => {
            assert_eq!(*space, ViewOverlaySpace::World);
            assert_eq!(stroke.dash_px, Some([4.0, 3.0]));
        }
        other => panic!("expected a polyline, got {other:?}"),
    }
    match &parsed.items[3] {
        ViewOverlayItem::Text {
            size_px,
            anchor,
            angle_deg,
            ..
        } => {
            assert_eq!(*size_px, 12.0);
            assert_eq!(*anchor, ViewOverlayTextAnchor::BottomLeft);
            assert_eq!(*angle_deg, 0.0);
        }
        other => panic!("expected text, got {other:?}"),
    }
    let round_trip: ViewOverlayLayer =
        serde_json::from_str(&serde_json::to_string(&parsed).unwrap()).unwrap();
    assert_eq!(round_trip, parsed);
}

#[test]
fn a_layer_replaces_itself_sorts_by_z_and_empties_away() {
    let mut overlay = ViewOverlay::default();
    assert!(overlay.set_layer(layer(
        "b",
        5,
        vec![screen_line("x", [0.0, 0.0], [1.0, 1.0])]
    )));
    assert!(overlay.set_layer(layer(
        "a",
        10,
        vec![screen_line("y", [0.0, 0.0], [1.0, 1.0])]
    )));
    assert!(overlay.set_layer(layer(
        "c",
        0,
        vec![screen_line("z", [0.0, 0.0], [1.0, 1.0])]
    )));
    let order: Vec<&str> = overlay.layers().iter().map(|l| l.id.as_str()).collect();
    assert_eq!(order, ["c", "b", "a"]);
    // The same layer again changes nothing; an empty one removes it; removing it twice changes nothing.
    assert!(!overlay.set_layer(layer(
        "b",
        5,
        vec![screen_line("x", [0.0, 0.0], [1.0, 1.0])]
    )));
    assert!(overlay.set_layer(layer("b", 5, Vec::new())));
    assert!(!overlay.set_layer(layer("b", 5, Vec::new())));
    assert_eq!(overlay.layers().len(), 2);
    assert!(overlay.clear());
    assert!(overlay.is_empty());
}

#[test]
fn a_pick_takes_the_topmost_item_with_an_id_near_the_point() {
    let mut overlay = ViewOverlay::default();
    overlay.set_layer(layer(
        "low",
        0,
        vec![screen_line("under", [0.0, 50.0], [200.0, 50.0])],
    ));
    overlay.set_layer(layer(
        "high",
        10,
        vec![
            screen_line("over", [0.0, 52.0], [200.0, 52.0]),
            // No id: drawn, never picked.
            ViewOverlayItem::Polyline {
                id: None,
                space: ViewOverlaySpace::Screen,
                points: vec![[0.0, 51.0, 0.0], [200.0, 51.0, 0.0]],
                closed: false,
                stroke: ViewOverlayStroke {
                    color: red(),
                    width_px: 1.0,
                    dash_px: None,
                },
            },
        ],
    ));
    let projector = projector();
    let pick = overlay
        .pick(&projector, [100.0, 50.0], 4.0)
        .expect("a pick");
    assert_eq!(
        (pick.layer_id.as_str(), pick.item_id.as_str()),
        ("high", "over")
    );
    assert!(overlay.pick(&projector, [100.0, 80.0], 4.0).is_none());
}

#[test]
fn markers_polygons_and_text_pick_by_their_drawn_extent() {
    let projector = projector();
    let mut overlay = ViewOverlay::default();
    overlay.set_layer(layer(
        "items",
        0,
        vec![
            ViewOverlayItem::Polygon {
                id: Some("face".into()),
                space: ViewOverlaySpace::Screen,
                points: vec![
                    [10.0, 10.0, 0.0],
                    [60.0, 10.0, 0.0],
                    [60.0, 40.0, 0.0],
                    [10.0, 40.0, 0.0],
                ],
                fill: red(),
                stroke: None,
            },
            ViewOverlayItem::Marker {
                id: Some("origin".into()),
                space: ViewOverlaySpace::World,
                at: [0.0, 0.0, 0.0],
                shape: ViewOverlayMarkerShape::Circle,
                size_px: 8.0,
                fill: Some(red()),
                stroke: None,
            },
            ViewOverlayItem::Text {
                id: Some("label".into()),
                space: ViewOverlaySpace::Screen,
                at: [150.0, 80.0, 0.0],
                text: "Top".into(),
                color: red(),
                size_px: 10.0,
                anchor: ViewOverlayTextAnchor::TopLeft,
                offset_px: [0.0, 0.0],
                background: None,
                angle_deg: 0.0,
                keep_in_view: false,
            },
        ],
    ));
    // The world origin projects to the view's middle.
    let centre = projector
        .point(ViewOverlaySpace::World, [0.0, 0.0, 0.0])
        .unwrap();
    assert!(
        (centre - Vec2::new(100.0, 50.0)).length() < 1e-3,
        "{centre:?}"
    );
    assert_eq!(
        overlay
            .pick(&projector, [103.0, 50.0], 0.5)
            .unwrap()
            .item_id,
        "origin"
    );
    assert_eq!(
        overlay.pick(&projector, [30.0, 25.0], 0.0).unwrap().item_id,
        "face"
    );
    assert_eq!(
        overlay
            .pick(&projector, [155.0, 85.0], 0.0)
            .unwrap()
            .item_id,
        "label"
    );
}

#[test]
fn a_world_line_through_the_eye_is_cut_at_the_near_plane() {
    let projector = projector();
    // From in front of the camera to behind it.
    let runs = projector.polyline(
        ViewOverlaySpace::World,
        &[[0.0, -1.0, 0.0], [0.0, -1.0, 20.0]],
        false,
    );
    assert_eq!(runs.len(), 1);
    assert!(runs[0].iter().all(|p| p.is_finite()));
    // Entirely behind: nothing drawn.
    assert!(projector
        .polyline(
            ViewOverlaySpace::World,
            &[[0.0, 0.0, 20.0], [1.0, 0.0, 30.0]],
            false
        )
        .is_empty());
    // A closed screen ring repeats its first point.
    let ring = projector.polyline(
        ViewOverlaySpace::Screen,
        &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
        true,
    );
    assert_eq!(ring[0].len(), 4);
}

#[test]
fn a_concave_polygon_triangulates_inside_itself() {
    // An L shape (concave), clockwise and counter-clockwise.
    let l: Vec<Vec2> = [
        [0.0, 0.0],
        [2.0, 0.0],
        [2.0, 1.0],
        [1.0, 1.0],
        [1.0, 2.0],
        [0.0, 2.0],
    ]
    .iter()
    .map(|p| Vec2::new(p[0], p[1]))
    .collect();
    for points in [l.clone(), l.iter().rev().copied().collect::<Vec<_>>()] {
        let triangles = triangulate(&points);
        assert_eq!(triangles.len(), 4);
        let area: f32 = triangles
            .iter()
            .map(|[a, b, c]| {
                (points[*b] - points[*a])
                    .perp_dot(points[*c] - points[*a])
                    .abs()
                    * 0.5
            })
            .sum();
        assert!((area - 3.0).abs() < 1e-4, "area {area}");
        // No triangle covers the notch.
        let notch = Vec2::new(1.5, 1.5);
        assert!(!triangles
            .iter()
            .any(|[a, b, c]| polygon_contains(&[points[*a], points[*b], points[*c]], notch)));
    }
}

#[test]
fn a_text_kept_in_the_view_changes_sides_or_shifts_inward() {
    let anchor = ViewOverlayTextAnchor::BottomLeft;
    let place = |at: [f32; 2], width: f32| {
        let (at, size) = (Vec2::from(at), Vec2::new(width, 14.0));
        text_box_min(
            [200.0, 100.0],
            at,
            Vec2::new(8.0, -8.0),
            size,
            anchor,
            true,
            &[],
        )
    };
    // Right of its point while it fits, else as far to the left of it.
    assert_eq!(place([80.0, 60.0], 80.0), Vec2::new(88.0, 38.0));
    assert_eq!(place([150.0, 60.0], 80.0), Vec2::new(62.0, 38.0));
    // On neither side: shifted in, still above its point.
    assert_eq!(place([100.0, 60.0], 120.0), Vec2::new(76.0, 38.0));
    // Wider than the view: its start shows.
    assert_eq!(place([100.0, 60.0], 300.0), Vec2::new(4.0, 38.0));
    // A point outside the view keeps its label where it was, outside too.
    assert_eq!(place([230.0, 60.0], 80.0), Vec2::new(238.0, 38.0));
}

#[test]
fn a_text_kept_in_the_view_is_picked_where_it_is_drawn() {
    let mut overlay = ViewOverlay::default();
    let item = |keep_in_view: bool| ViewOverlayItem::Text {
        id: Some("label".into()),
        space: ViewOverlaySpace::Screen,
        at: [180.0, 60.0, 0.0],
        text: "Max 9.848e-6 m".into(),
        color: [1.0; 4],
        size_px: 11.0,
        anchor: ViewOverlayTextAnchor::BottomLeft,
        offset_px: [8.0, -8.0],
        background: None,
        angle_deg: 0.0,
        keep_in_view,
    };
    let projector = ViewOverlayProjector {
        view_projection: Mat4::IDENTITY,
        viewport: [200.0, 100.0],
    };
    for keep in [true, false] {
        overlay.set_layer(ViewOverlayLayer {
            id: "marks".into(),
            z: 0,
            items: vec![item(keep)],
        });
        assert_eq!(overlay.pick(&projector, [140.0, 46.0], 0.0).is_some(), keep);
        assert_eq!(
            overlay.pick(&projector, [195.0, 46.0], 0.0).is_some(),
            !keep
        );
    }
}

/// A label up and right of its point, 60 x 14 in a 200 x 100 view.
fn placed(point: [f32; 2], taken: &[[Vec2; 2]]) -> Vec2 {
    text_box_min(
        [200.0, 100.0],
        Vec2::from(point),
        Vec2::new(8.0, -8.0),
        Vec2::new(60.0, 14.0),
        ViewOverlayTextAnchor::BottomLeft,
        true,
        taken,
    )
}

#[test]
fn a_label_turns_to_the_side_of_its_point_with_room() {
    assert_eq!(placed([100.0, 50.0], &[]), Vec2::new(108.0, 28.0));
    // At the right edge it goes to the left, at the top edge below, in the corner both.
    assert_eq!(placed([170.0, 50.0], &[]), Vec2::new(102.0, 28.0));
    assert_eq!(placed([100.0, 10.0], &[]), Vec2::new(108.0, 18.0));
    assert_eq!(placed([170.0, 10.0], &[]), Vec2::new(102.0, 18.0));
    // A point out of the view keeps its label where it is.
    assert_eq!(placed([205.0, 50.0], &[]), Vec2::new(213.0, 28.0));
}

#[test]
fn a_label_keeps_clear_of_the_legend_and_of_other_labels() {
    let legend = [Vec2::new(110.0, 0.0), Vec2::new(200.0, 40.0)];
    let first = placed([100.0, 40.0], &[legend]);
    assert_eq!(first, Vec2::new(32.0, 18.0));
    // A second label at the same point takes the next free side.
    let first = [first, first + Vec2::new(60.0, 14.0)];
    assert_eq!(
        placed([100.0, 40.0], &[legend, first]),
        Vec2::new(108.0, 48.0)
    );
    // With no side clear it still stays inside the view.
    let everything = [Vec2::ZERO, Vec2::new(200.0, 100.0)];
    assert_eq!(placed([170.0, 50.0], &[everything]), Vec2::new(102.0, 28.0));
}
