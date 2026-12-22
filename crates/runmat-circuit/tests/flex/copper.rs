//! Copper by region.

use super::*;

#[test]
fn a_wrong_layer_crossing_is_found_with_both_ends_outside_the_tail() {
    let mut b = with_copper(
        "tracks = [{ layer = B.Cu, width = 0.2 mm, from = [10, 12] mm, to = [60, 12] mm }]",
    );
    let f = assert_only(&check(&mut b), "layer-not-in-region");
    assert_eq!(f.layer, Some(3));
    assert!(f.at.x > mm(20.0) && f.at.x < mm(50.0), "{:?}", f.at);
    assert!(f.message.contains("30.000 × 0.200 mm"), "{}", f.message);
    // The exact illegal copper: the 30 mm inside the tail.
    let part = layer_fragment(&b, &f).unwrap();
    let r = part.bbox();
    assert_eq!((r.min.x, r.max.x), (mm(20.0), mm(50.0)));
    assert!((part.area() - 30e6 * 0.2e6).abs() < 1.0);
    // The same crossing on a foil the tail has is clean.
    let mut b = with_copper(
        "tracks = [{ layer = In1.Cu, width = 0.2 mm, from = [10, 12] mm, to = [60, 12] mm }]",
    );
    assert_clean(&check(&mut b));
}

#[test]
fn a_grazing_pad_and_an_arc_are_measured_not_sampled() {
    // A track whose centre stays in the rigid stack and whose edge enters the tail.
    let ends = |x: f64| {
        with_copper(&format!(
            "tracks = [{{ layer = B.Cu, width = 0.2 mm, from = [{x}, 8] mm, to = [{x}, 12] mm }}]"
        ))
    };
    assert_clean(&check(&mut ends(19.9)));
    assert_only(&check(&mut ends(19.900005)), "layer-not-in-region");
    // An arc with both ends in the rigid island and its middle in the tail.
    let arc = |x: f64| {
        with_copper(&format!(
            "tracks = [{{ layer = B.Cu, width = 0.2 mm, from = [18, 8] mm, mid = [{x}, 10] mm, to = [18, 12] mm }}]"
        ))
    };
    assert_clean(&check(&mut arc(19.8)));
    assert_only(&check(&mut arc(20.0)), "layer-not-in-region");
    // A land of U1 moved onto the seam.
    let f = found(
        RIGID_FLEX_LAYOUT,
        &[(
            "footprint U1 = { package = header, at = [60, 10] mm",
            "footprint U1 = { package = header, at = [50.499, 10] mm",
        )],
    );
    let pads: Vec<_> = f
        .iter()
        .filter(|f| f.code == "layer-not-in-region")
        .collect();
    assert_eq!(pads.len(), 2, "{}", show(&f));
    assert!(pads.iter().all(|f| matches!(f.items[0], BItem::Pad(..))));
    let clear = found(
        RIGID_FLEX_LAYOUT,
        &[(
            "footprint U1 = { package = header, at = [60, 10] mm",
            "footprint U1 = { package = header, at = [50.5, 10] mm",
        )],
    );
    assert!(!has(&clear, "layer-not-in-region"), "{}", show(&clear));
}

#[test]
fn pours_stop_at_the_seam_and_a_stray_island_is_found() {
    let mut b = board(RIGID_FLEX_LAYOUT, &[]);
    assert_clean(&check(&mut b));
    let tail = Point::mm(35.0, 12.5);
    let z = b.zones.values().next().unwrap().clone();
    assert_eq!(z.fill[&0].contains(tail), Some(false));
    assert_eq!(z.fill[&2].contains(tail), Some(true));
    assert_eq!(z.fill[&0].contains(Point::mm(15.0, 15.0)), Some(true));
    // The top pour is in two pieces now, so what it joined is open.
    assert!(z.fill[&0].polys.len() >= 2);
    // A pour drawn only where its layer is missing.
    let mut b = board(
        RIGID_FLEX_LAYOUT,
        &[(
            "    pour GND = {",
            "    pour GND = { name = stray, layers = [B.Cu], outline = [[30, 8], [34, 8], [34, 12], [30, 12]] mm }\n    pour GND = {",
        )],
    );
    let f = assert_only(&check(&mut b), "layer-not-in-region");
    assert!(matches!(f.items[0], BItem::Zone(_)));
    // Stored copper on a missing layer, as an import brings it.
    let id = *b.zones.iter().find(|(_, z)| z.name == "stray").unwrap().0;
    let outline = b.zones[&id].outline.clone();
    let z = b.zones.get_mut(&id).unwrap();
    z.fill.insert(
        3,
        PolySet {
            polys: vec![outline],
        },
    );
    let rules = rules_of(&b);
    let drc = Drc::run(&b, &rules, &[], &[]);
    let f = drc
        .findings()
        .into_iter()
        .find(|f| f.code == "layer-not-in-region")
        .unwrap();
    assert!((layer_fragment(&b, f).unwrap().area() - 16e12).abs() < 1.0);
}

#[test]
fn a_hole_through_the_tail_is_a_through_via_there() {
    let via = |layers: &str| {
        with_copper(&format!(
            "vias = [{{ at = [35, 12] mm, size = 0.5 mm, drill = 0.2 mm{layers} }}]"
        ))
    };
    assert_clean(&check(&mut via("")));
    // Blind from a foil the tail doesn't have.
    let f = check(&mut via(", layers = [F.Cu, In1.Cu]"));
    assert_only(&f, "layer-not-in-region");
    // Through both of the tail's foils is a through via, not a buried one.
    let b = via(", layers = [In1.Cu, In2.Cu]");
    let v = b.vias.values().find(|v| v.at.x == mm(35.0)).unwrap();
    assert_eq!(BoardGraph::new(&b, &[]).via_kind(v), ViaKind::Through);
    let mut buried = v.clone();
    buried.at = Point::mm(10.0, 12.0);
    assert_eq!(BoardGraph::new(&b, &[]).via_kind(&buried), ViaKind::Buried);
}

#[test]
fn a_surface_land_sits_on_the_local_outer_foil() {
    let f = found(RIGID_FLEX_LAYOUT, &[(" land = In1.Cu,", "")]);
    let first = assert_has(&f, "layer-not-in-region");
    assert!(first.message.contains("land = In1.Cu"), "{}", first.message);
    // The same foil is buried on a rigid island.
    let f = found(
        RIGID_FLEX_LAYOUT,
        &[(
            "footprint J1 = { package = header, at = [5, 10] mm,",
            "footprint J1 = { package = header, at = [5, 10] mm, land = In1.Cu,",
        )],
    );
    assert_has(&f, "land-not-outer");
}

#[test]
fn a_net_a_seam_cuts_in_two_is_open() {
    // The shield joins a pad on each island. On the top foil the tail cuts it; the inner foil
    // runs through, once vias reach it.
    let joined = |vias: &str| {
        let shield = format!(
            "    route GND = {{ vias = [{vias}] }}\n    footprint G1 = {{ package = lone, at = [15, 16] mm, pads = {{ \"1\" = GND }} }}\n    footprint G2 = {{ package = lone, at = [55, 16] mm, pads = {{ \"1\" = GND }} }}\n    package lone = {{ pads = [{{ number = \"1\", shape = rect, size = [1, 1] mm, at = [0, 0] mm, layers = smd }}] }}\n    pour GND = {{"
        );
        let mut b = board(RIGID_FLEX_LAYOUT, &[("    pour GND = {", &shield)]);
        let gnd = b.net("GND").unwrap();
        let rules = rules_of(&b);
        let pairs = pairs(&b);
        let spokes = fill_zones(&mut b, &rules, &pairs);
        let drc = Drc::run(&b, &rules, &pairs, &spokes);
        let open = drc
            .findings()
            .iter()
            .any(|f| f.code == "unrouted" && f.items.contains(&BItem::Net(gnd.0)));
        !open
    };
    assert!(!joined(
        "{ at = [17, 16] mm, size = 0.6 mm, drill = 0.3 mm }"
    ));
    assert!(joined(
        "{ at = [17, 16] mm, size = 0.6 mm, drill = 0.3 mm }, { at = [53, 16] mm, size = 0.6 mm, drill = 0.3 mm }"
    ));
}
