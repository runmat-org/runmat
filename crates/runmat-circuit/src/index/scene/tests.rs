use super::*;
use std::collections::HashSet;

fn line(size: f64, rotation: f64, mirrored: bool) -> TextGeometry {
    TextGeometry {
        id: None,
        layer: "F.SilkS".into(),
        x_mm: 10.0,
        y_mm: 20.0,
        text: "R1".into(),
        size_mm: size,
        rotation,
        mirrored,
    }
}

#[test]
fn text_is_centered_on_its_point_whichever_way_it_turns() {
    let at = |t: TextGeometry, placed: bool| {
        let line = legend(&t, t.text.clone(), placed);
        ([line.x, line.y], line.rotation, line.size)
    };
    assert_eq!(at(line(1.0, 0.0, false), true), ([10.0, 19.67], 0.0, 1.0));
    assert_eq!(at(line(1.0, 90.0, false), true), ([10.33, 20.0], 90.0, 1.0));
    // A part on the bottom carries its half turn; a board text doesn't.
    assert_eq!(at(line(1.0, 180.0, true), true), ([10.0, 19.67], 0.0, 1.0));
    assert_eq!(at(line(1.0, 0.0, true), false), ([10.0, 19.67], 0.0, 1.0));
    assert_eq!(at(line(0.2, 0.0, false), true).2, 0.6, "never too small");
}

#[test]
fn a_finding_reads_as_its_two_figures() {
    let message = "clearance 0.1036 mm < 0.1500 mm between R1.2 and track 4";
    assert_eq!(gap_label(message), "0.104 mm, min 0.150 mm");
    assert_eq!(gap_label("copper touches"), "copper touches");
}

#[test]
fn a_pad_turns_about_its_middle() {
    let Shape::Polyline { points, closed } = pad_ring([0.0, 0.0], [2.0, 1.0], 0.0, 90.0) else {
        panic!("a ring");
    };
    let near = [0.5, 1.0, -0.5, 1.0, -0.5, -1.0, 0.5, -1.0];
    assert!(closed && points.len() == near.len());
    assert!(points.iter().zip(near).all(|(a, b)| (a - b).abs() < 1e-9));
}

/// A pad's short stub to a via of a poured net is a plane connection; a long run is a track.
#[test]
fn a_short_stub_on_a_poured_net_is_a_plane_connection() {
    let params = crate::fixture::LargeParams {
        channels: 1,
        ..Default::default()
    };
    let mut board = crate::fixture::large_index(&params).board.expect("a board");
    let zone = board.zones.iter().find(|z| z.net.is_some());
    let zone = zone.expect("a pour with a net");
    let (net, poured) = (zone.net.clone(), &zone.polygons[0].layer);
    let elsewhere = |l: &&crate::index::LayerRow| l.kind == "copper" && l.name != *poured;
    let layer = board
        .layers
        .iter()
        .find(elsewhere)
        .expect("a layer")
        .name
        .clone();
    let mut style = |length: f64| {
        let track = &mut board.tracks[0];
        track.net.clone_from(&net);
        track.layer.clone_from(&layer);
        track.points = vec![[0.0, 0.0], [length, 0.0]];
        let id = format!("track:{}", track.id);
        let scene = board_scene(&board);
        let item = scene.items.into_iter().find(|i| i.id == id);
        item.expect("the track is drawn").style
    };
    assert_eq!(style(1.0), "planetrack");
    assert_eq!(style(3.0), "track");
}

/// A part on the bottom hands its turn and its mirrored letters on to the drawing.
#[test]
fn a_bottom_parts_text_is_turned_and_mirrored() {
    let mut board = large_board();
    let mark = TextGeometry {
        layer: "B.SilkS".into(),
        text: "MARK".into(),
        ..line(1.0, 270.0, true)
    };
    board.footprints[0].side = "bottom".into();
    board.footprints[0].texts = vec![mark];
    let scene = board_scene(&board);
    let drawn = scene.items.iter().find_map(|i| match &i.shape {
        Shape::Text(t) if t.text == "MARK" => Some(t),
        _ => None,
    });
    let text = drawn.expect("the text is drawn");
    assert!(text.mirrored);
    assert_eq!((text.x, text.y, text.rotation), (10.33, 20.0, 90.0));
}

/// Every copper layer of a deep stack has its place in the draw order, the top one last.
#[test]
fn a_deep_stack_draws_every_copper_layer_in_order() {
    let mut board = large_board();
    let copper = |l: &&crate::index::LayerRow| l.kind == "copper";
    let row = board.layers.iter().find(copper).expect("copper").clone();
    let inner = (1..39).map(|i| format!("In{i}.Cu"));
    let names: Vec<String> = std::iter::once("F.Cu".to_owned())
        .chain(inner)
        .chain(std::iter::once("B.Cu".to_owned()))
        .collect();
    let named = |name: &String| crate::index::LayerRow {
        name: name.clone(),
        ..row.clone()
    };
    board.layers = names.iter().map(named).collect();
    board.tracks[0].layer = "In38.Cu".into();
    let id = format!("track:{}", board.tracks[0].id);
    let scene = board_scene(&board);
    let drawn: Vec<&String> = scene.layers.iter().filter(|l| l.ends_with(".Cu")).collect();
    assert_eq!(drawn, names.iter().rev().collect::<Vec<_>>());
    let track = scene.items.iter().find(|i| i.id == id).expect("drawn");
    assert_eq!(track.layer, "In38.Cu");
}

/// Every item of the large fixture picks as a row of the board, and is on a layer with a place
/// in the draw order.
#[test]
fn items_pick_as_rows_on_layers_in_order() {
    let params = crate::fixture::LargeParams {
        channels: 4,
        ..Default::default()
    };
    let index = crate::fixture::large_index(&params);
    let board = index.board.expect("a board");
    let scene = board_scene(&board);
    let count = |kind: &str, layer: &str| {
        let of = |i: &&Item| i.kind == kind && i.layer != layer;
        scene.items.iter().filter(of).count()
    };
    assert_eq!(count("pad", "Drills"), board.pads.len());
    assert_eq!(count("via", "Drills"), board.vias.len());
    let drawn = board.tracks.iter().filter(|t| !t.points.is_empty());
    assert_eq!(count("track", ""), drawn.count());
    assert!(scene.items.iter().all(|i| scene.layers.contains(&i.layer)));
    let kinds = [
        "outline",
        "zone",
        "track",
        "pad",
        "via",
        "component",
        "room",
    ];
    for item in scene
        .items
        .iter()
        .filter(|i| kinds.contains(&i.kind.as_str()))
    {
        assert!(item.id.contains(':'), "{item:?} picks as nothing");
    }
}

fn large_board() -> BoardIndex {
    let params = crate::fixture::LargeParams {
        channels: 1,
        ..Default::default()
    };
    crate::fixture::large_index(&params).board.expect("a board")
}

/// A clearance finding draws its gap across the two points with its figures, under its own ID.
#[test]
fn a_clearance_finding_shows_its_gap() {
    let mut board = large_board();
    let mut row: crate::index::CheckRow = serde_json::from_value(serde_json::json!({
        "code": "clearance", "severity": "error", "message": "", "items": []
    }))
    .expect("a finding");
    row.message = "clearance 0.1036 mm < 0.1500 mm between R1.2 and track 4".into();
    (row.at, row.gap) = (Some([10.0, 5.0]), Some([[10.0, 5.0], [10.1, 5.0]]));
    let bare = crate::index::CheckRow {
        gap: None,
        ..row.clone()
    };
    board.drc = vec![row, bare];
    let scene = board_scene(&board);
    let of = |id: &str| -> Vec<&Item> { scene.items.iter().filter(|i| i.id == id).collect() };
    let figures =
        |i: &&&Item| matches!(&i.shape, Shape::Text(t) if t.text == "0.104 mm, min 0.150 mm");
    assert_eq!(of("drc:0").iter().filter(figures).count(), 1);
    let marks = |id| of(id).iter().filter(|i| i.kind == "drc").count();
    assert_eq!((marks("drc:0"), marks("drc:1")), (1, 1), "each is marked");
    let gaps = |id| of(id).iter().filter(|i| i.kind == "drc-gap").count();
    assert_eq!((gaps("drc:0"), gaps("drc:1")), (5, 0));
}

/// Each flex item picks under its own name, the band kept clear picks as nothing, and the arrow
/// points to the side that moves.
#[test]
fn flex_items_pick_by_name() {
    let mut board = large_board();
    let square = [[4.0, 0.0], [6.0, 0.0], [6.0, 5.0], [4.0, 5.0]];
    let flex = serde_json::json!({
        "stackups": [], "states": [],
        "coverlays": [{ "name": "film", "side": "top", "written": [], "film": [square], "windows": [square], "overlap_mm": 0.5 }],
        "regions": [{ "name": "link", "stackup": "thin", "flexible": true, "thickness_mm": 0.1, "rings": [square] }],
        "stiffeners": [{ "name": "plate", "tape": false, "side": "bottom", "rings": [square], "thickness_mm": 0.2,
            "adhesive_mm": 0.05, "pressure_sensitive": false }],
        "bends": [{ "name": "lift", "a": [5.0, 0.0], "b": [5.0, 5.0], "radius_mm": 1.0, "angle": -90.0,
            "keepout_mm": 1.0, "length_mm": 1.7, "thickness_mm": 0.1, "strip": [square], "keep_clear": [square],
            "moves": [1.0, 0.0] }]
    });
    board.flex = Some(serde_json::from_value(flex).expect("flex rows"));
    let scene = board_scene(&board);
    let flex: Vec<&Item> = scene.items.iter().filter(|i| i.layer == "Flex").collect();
    let ids: HashSet<&str> = flex.iter().map(|i| i.id.as_str()).collect();
    assert_eq!(
        ids,
        HashSet::from([
            "",
            "region:link",
            "coverlay:film",
            "stiffener:plate",
            "bend:lift"
        ])
    );
    let styled = |style: &str| flex.iter().find(|i| i.style == style).expect("drawn");
    assert_eq!(styled("bendclear").id, "");
    assert_eq!(styled("benddown").id, "bend:lift");
    assert_eq!(
        styled("bendarrow").shape,
        path(&[[5.0, 2.5], [6.45, 2.5]], false)
    );
    let label = |i: &&&Item| matches!(&i.shape, Shape::Text(t) if t.text == "lift 90° down, R1");
    assert_eq!(flex.iter().filter(label).count(), 1);
}
