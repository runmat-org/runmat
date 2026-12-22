//! Bends.

use super::*;

#[test]
fn the_side_key_radius_is_checked_below_at_and_above_its_limit() {
    let r = |v: &str| {
        let to = format!("radius = {v} mm");
        found(SIDE_KEY_LAYOUT, &[("radius = 0.7 mm", &to)])
    };
    // One layer, 0.07 mm finished: ten times that, bent once.
    assert_clean(&r("0.700001"));
    assert_clean(&r("0.7"));
    let f = assert_only(&r("0.699999"), "bend-radius");
    assert_eq!((f.actual, f.required), (Some(699_999.0), Some(700_000.0)));
    assert_eq!(f.items, [BItem::Flex(Subject::Bend(0))]);
    // RunMat's screening ratio warns; the fabricator's written one is a rule.
    assert_eq!(f.severity, Severity::Warning);
    assert_eq!(f.rule, "default.install_one_layer");
    let written = |v: &str| {
        let to = format!("radius = {v} mm");
        found(
            SIDE_KEY_LAYOUT,
            &[
                ("radius = 0.7 mm", to.as_str()),
                (
                    "    net KEY\n",
                    "    flex_limits = { install_one_layer = 6 }\n    net KEY\n",
                ),
            ],
        )
    };
    assert_clean(&written("0.42"));
    let f = assert_only(&written("0.419"), "bend-radius");
    assert_eq!(f.severity, Severity::Error);
    assert_eq!(f.rule, "flex_limits.install_one_layer");
    assert_eq!(f.source.file, "side_key.circuit.layout");
}

/// A strip 0.15 mm thick with two copper layers, and one bend.
fn hinge(radius: &str, duty: &str) -> Vec<DrcFinding> {
    let text = r#"layout hinge {
        stackup flex {
            finish = ENIG
            flexible = true
            layer top = { kind = coverlay, thickness = 0.025 mm, material = polyimide }
            layer "top adhesive" = { kind = adhesive, thickness = 0.0195 mm, material = acrylic_adhesive }
            layer "F.Cu" = { kind = copper, thickness = 0.018 mm, weight = 0.5, foil = rolled_annealed, material = copper }
            layer base = { kind = core, thickness = 0.025 mm, material = polyimide }
            layer "B.Cu" = { kind = copper, thickness = 0.018 mm, weight = 0.5, foil = rolled_annealed, material = copper }
            layer "bottom adhesive" = { kind = adhesive, thickness = 0.0195 mm, material = acrylic_adhesive }
            layer bottom = { kind = coverlay, thickness = 0.025 mm, material = polyimide }
        }
        bend hinge = { from = [60, 0] mm, to = [60, 5] mm, radius = RADIUS mm, angle = 90 deg DUTY }
        folding = { fixed = [1, 1] mm }
        outline = [[0, 0], [120, 0], [120, 5], [0, 5]] mm
    }"#;
    found(text, &[("RADIUS", radius), ("DUTY", duty)])
}

const SERVICE: &str = ", duty = repeated, motion = { from = 0 deg, to = 90 deg, cycles = 200000 }";

#[test]
fn duty_and_layer_count_choose_the_ratio() {
    let once = ", duty = install";
    assert_clean(&hinge("1.5", once));
    assert_only(&hinge("1.499999", once), "bend-radius");
    assert_clean(&hinge("22.5", SERVICE));
    let f = assert_only(&hinge("22.499999", SERVICE), "bend-radius");
    assert_eq!(f.required, Some(mm(22.5) as f64));
    assert_only(&hinge("1.5", ""), "bend-duty");
    // A supplier's agreement stands in for the ratio, down to its own radius.
    let agreed = format!("{SERVICE}, exception = {{ radius = 15 mm, reference = \"FA-7\" }}");
    assert_clean(&hinge("15", &agreed));
    let f = assert_only(&hinge("14.999999", &agreed), "bend-radius");
    assert_eq!(f.severity, Severity::Error);
    // A crease is reported whatever the ratio.
    assert_has(&hinge("0.149", once), "bend-qualification");
}

#[test]
fn many_layers_in_motion_and_loose_leaves_need_their_own_evidence() {
    let middle = "layer base = { kind = core, thickness = 0.025 mm, material = polyimide }";
    let text = |gap: &str| {
        format!(
            r#"layout leaves {{
        stackup flex {{
            finish = ENIG
            flexible = true
            layer "F.Cu" = {{ kind = copper, thickness = 0.018 mm, weight = 0.5, material = copper }}
            {middle}
            layer "In1.Cu" = {{ kind = copper, thickness = 0.018 mm, weight = 0.5, material = copper }}
            layer join = {gap}
            layer "B.Cu" = {{ kind = copper, thickness = 0.018 mm, weight = 0.5, material = copper }}
            layer "base 2" = {{ kind = core, thickness = 0.025 mm, material = polyimide }}
        }}
        bend fold = {{ from = [60, 0] mm, to = [60, 5] mm, radius = 25 mm, angle = 90 deg, duty = install }}
        folding = {{ fixed = [1, 1] mm }}
        outline = [[0, 0], [120, 0], [120, 5], [0, 5]] mm
    }}"#
        )
    };
    let bonded = text("{ kind = bondply, thickness = 0.026 mm, material = acrylic_adhesive }");
    // Three bonded layers, 0.13 mm: twenty times the thickness.
    let r = |v: &str| {
        let to = format!("radius = {v} mm");
        found(&bonded, &[("radius = 25 mm", &to)])
    };
    assert_clean(&r("2.6"));
    assert_only(&r("2.599999"), "bend-radius");
    let f = found(&bonded, &[(", duty = install", SERVICE)]);
    let f = assert_only(&f, "bend-qualification");
    assert!(f.message.contains("3 copper layers"), "{}", f.message);
    // With an air gap the leaves bend apart: two layers of 0.061 mm govern, and it is said.
    let loose = text("{ kind = air, thickness = 0.026 mm, material = air }");
    let f = found(&loose, &[("radius = 25 mm", "radius = 0.61 mm")]);
    assert_only(&f, "bend-qualification");
    let f = found(&loose, &[("radius = 25 mm", "radius = 0.609 mm")]);
    assert_has(&f, "bend-radius");
}

#[test]
fn foil_in_service_is_rolled_with_its_grain_across_the_line() {
    let f = |foil: &str| {
        found(
            SIDE_KEY_LAYOUT,
            &[
                ("foil = rolled_annealed, grain = 0 deg", foil),
                ("radius = 0.7 mm", "radius = 7 mm"),
                (
                    "from = [15, 0] mm, to = [15, 5] mm",
                    "from = [12.4, 0] mm, to = [12.4, 5] mm",
                ),
                ("angle = 90 deg", "angle = 30 deg"),
                (
                    ", duty = install",
                    ", duty = repeated, motion = { from = 0 deg, to = 30 deg, cycles = 5000 }",
                ),
            ],
        )
    };
    assert_clean(&f("foil = rolled_annealed, grain = 45 deg"));
    assert_only(&f("foil = rolled_annealed, grain = 46 deg"), "bend-foil");
    assert_only(&f("foil = electrodeposited"), "bend-foil");
}

/// The side key with something added near its bend, checked against a setback of 0.5 mm from
/// a curve that ends 0.577268 mm from the line at x = 15 mm.
fn beside(edits: &[(&str, &str)]) -> Vec<DrcFinding> {
    let mut all = vec![
        (" keepout = 1.2 mm,", ""),
        (
            "    net KEY\n",
            "    flex_limits = { inside_radius = 0 mm }\n    net KEY\n",
        ),
    ];
    all.extend(edits);
    found(SIDE_KEY_LAYOUT, &all)
}

#[test]
fn surface_lands_keep_off_the_side_key_bend() {
    let add = |x: &str| {
        format!("    footprint SW1 = {{ package = dome, at = [{x}, 2.5] mm, pads = {{ \"1\" = KEY, \"2\" = RET }} }}\n    footprint SW2 =")
    };
    let old = "    footprint SW1 =";
    // The land's edge is 1.5 mm before the part's centre.
    let clear = beside(&[(old, &add("17.577268"))]);
    assert!(!has(&clear, "land-in-bend"), "{}", show(&clear));
    let f = assert_has(&beside(&[(old, &add("17.577266"))]), "land-in-bend");
    assert_eq!((f.actual, f.required), (Some(499_998.0), Some(500_000.0)));
    // An authored keepout of 1.2 mm is a wider wall; it doesn't replace the setback.
    let kept = |x: &str, keepout: &str| {
        let keepout = format!("keepout = {keepout} mm");
        found(
            SIDE_KEY_LAYOUT,
            &[(old, &add(x)), ("keepout = 1.2 mm", &keepout)],
        )
    };
    assert!(!has(&kept("17.7", "1.2"), "land-in-bend"));
    let f = assert_has(&kept("17.699", "1.2"), "land-in-bend");
    assert_eq!(
        (f.rule.as_str(), f.severity),
        ("bend.side.keepout", Severity::Error)
    );
    assert_has(&kept("17.5", "0.1"), "land-in-bend");
}

#[test]
fn slots_run_right_through_a_bend_or_stop_short() {
    let slot = |a: &str, b: &str| {
        let to = format!(
            "    cutout = [[{a}, 2.2], [{b}, 2.2], [{b}, 2.8], [{a}, 2.8]] mm\n    net RET\n"
        );
        beside(&[("    net RET\n", &to)])
    };
    assert_clean(&slot("13.922", "16.078"));
    assert_only(&slot("13.923", "16.078"), "cutout-in-bend");
    assert_only(&slot("14", "15.5"), "cutout-in-bend");
    assert_only(&slot("14.8", "15.2"), "cutout-in-bend");
    assert_clean(&slot("16.078", "17"));
    assert_only(&slot("16.077", "17"), "cutout-in-bend");
}

#[test]
fn stiffener_and_tape_edges_keep_off_a_bend() {
    let tape = |x: &str| {
        let to = format!("outline = [[{x}, 0], [25, 0], [25, 5], [{x}, 5]] mm");
        beside(&[("outline = [[18, 0], [25, 0], [25, 5], [18, 5]] mm", &to)])
    };
    assert_clean(&tape("16.077268"));
    let f = assert_only(&tape("16.077267"), "stiffener-in-bend");
    assert_eq!(f.items[0], BItem::Flex(Subject::Bend(0)));
    // Right across the bend.
    assert_only(&tape("10"), "stiffener-in-bend");
}

#[test]
fn coverlay_covers_a_bend_whole() {
    let window = |x: &str| {
        let to = format!("windows = [{{ outline = [[{x}, 2.2], [17, 2.2], [17, 2.8], [{x}, 2.8]] mm }}, {{ outline = [[1");
        beside(&[("windows = [{ outline = [[1", &to)])
    };
    assert_clean(&window("15.578"));
    assert_only(&window("15.57"), "coverlay-in-bend");
}

#[test]
fn tracks_run_straight_through_a_bend_at_one_width() {
    let track = |x: &str, w: &str, y: &str| {
        let to = format!("tracks = [{{ layer = F.Cu, width = 0.2 mm, from = [3, 1.5] mm, to = [{x}, 1.5] mm }}, {{ layer = F.Cu, width = {w} mm, from = [{x}, 1.5] mm, to = [21.5, {y}] mm }}]");
        beside(&[(
            "tracks = [{ layer = F.Cu, width = 0.2 mm, from = [3, 1.5] mm, to = [21.5, 1.5] mm }]",
            &to,
        )])
    };
    assert_clean(&track("15", "0.2", "1.5"));
    assert_only(&track("15", "0.3", "1.5"), "track-in-bend");
    assert_clean(&track("15.58", "0.3", "1.5"));
    assert_only(&track("15.3", "0.2", "2.2"), "track-in-bend");
}

#[test]
fn a_bend_keeps_clear_of_rigid_material_and_vias() {
    let line = "from = [28, 7] mm, to = [28, 13] mm";
    let at = |x: &str| {
        let to = format!("from = [{x}, 7] mm, to = [{x}, 13] mm");
        found(RIGID_FLEX_LAYOUT, &[(line, &to)])
    };
    // 1.258 mm to the neutral surface: the curve ends 0.988031 mm from its line.
    assert_clean(&at("21.488031"));
    assert_only(&at("21.488029"), "bend-to-transition");
    let f = at("20.5");
    assert_has(&f, "bend-in-rigid");
    // A via, a part and a hole at the bend.
    let via = |x: &str| {
        let mut b = with_copper(&format!(
            "vias = [{{ at = [{x}, 12] mm, size = 0.5 mm, drill = 0.2 mm }}]"
        ));
        check(&mut b)
    };
    assert_clean(&via("29.738031"));
    assert_only(&via("29.738029"), "via-in-bend");
    let f = found(
        RIGID_FLEX_LAYOUT,
        &[(
            "footprint U1 = { package = header, at = [60, 10] mm",
            "footprint U1 = { package = header, land = In1.Cu, at = [29.9, 10] mm",
        )],
    );
    assert_has(&f, "part-in-bend");
    assert_has(&f, "land-in-bend");
}

#[test]
fn holes_keep_off_the_line_between_flex_and_rigid_on_both_sides() {
    let via = |x: &str| {
        let mut b = with_copper(&format!(
            "vias = [{{ at = [{x}, 12] mm, size = 0.5 mm, drill = 0.2 mm }}]"
        ));
        check(&mut b)
    };
    // On the rigid side the hole's edge counts, 1 mm from the seam at x = 20 mm.
    assert_clean(&via("18.9"));
    let f = assert_only(&via("18.900001"), "transition-setback");
    assert_eq!(f.rule, "default.rigid_setback");
    // On the flex side the land's edge.
    assert_clean(&via("21.25"));
    let f = assert_only(&via("21.249999"), "transition-setback");
    assert_eq!(f.rule, "default.flex_setback");
    // Each side has its own limit.
    let f = found(
        RIGID_FLEX_LAYOUT,
        &[
            (
                "inside_radius = 0 mm",
                "inside_radius = 0 mm, rigid_setback = 9.9 mm",
            ),
            ("{ at = [10, 8.2] mm, size", "{ at = [10, 8.2] mm, size"),
        ],
    );
    assert_only(&f, "transition-setback");
}

#[test]
fn inside_corners_of_flex_are_round() {
    // The tail leaves both islands at sharp corners.
    let sharp = found(
        RIGID_FLEX_LAYOUT,
        &[("    flex_limits = { inside_radius = 0 mm }\n", "")],
    );
    assert_only(&sharp, "inside-corner");
    let hole = |r: f64| {
        let mut b = board(SIDE_KEY_LAYOUT, &[]);
        let ring = runmat_circuit::geom::poly::circle_ring(Point::mm(10.0, 2.5), mm(r), 2_000);
        b.outline.holes.push(ring);
        b.tracks.clear();
        check(&mut b)
    };
    assert_clean(&hole(0.8));
    let f = assert_only(&hole(0.79), "inside-corner");
    assert!((f.actual.unwrap() - 790_000.0).abs() < 3_000.0);
}
