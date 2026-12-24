//! Regional rules.

use super::*;

/// The rigid-flex board with `rules` added.
fn ruled(rules: &str, edits: &[(&str, &str)]) -> Vec<DrcFinding> {
    let to = format!("    {rules}\n    net GND\n");
    let mut all = vec![("    net GND\n", to.as_str())];
    all.extend(edits);
    found(RIGID_FLEX_LAYOUT, &all)
}

#[test]
fn battery_width_holds_along_the_tail_only() {
    let rule = |w: &str| {
        format!("rule battery = {{ select = \"track:net(VBAT):in-region(link)\", track_width_min = {w} mm }}")
    };
    assert_clean(&ruled(&rule("1.2"), &[]));
    let f = assert_only(&ruled(&rule("1.201"), &[]), "track-width");
    assert_eq!((f.actual, f.required), (Some(1.2e6), Some(1.201e6)));
    assert_eq!(f.rule, "battery");
    assert!(f.at.x >= mm(20.0) && f.at.x <= mm(50.0), "{:?}", f.at);
    // A wider minimum in the rigid stack holds for the same track's other parts, whichever
    // rule is written last.
    let both = format!(
        "{}\n    rule island = {{ select = \"track:net(VBAT):in-region(rigid)\", track_width_min = 1.3 mm }}",
        rule("1.0")
    );
    let f = assert_only(&ruled(&both, &[]), "track-width");
    assert_eq!(f.rule, "island");
    assert!(f.at.x <= mm(20.0) || f.at.x >= mm(50.0), "{:?}", f.at);
}

#[test]
fn camera_pair_spacing_holds_in_the_tail() {
    let rule = |gap: &str| {
        format!(
            "rule pair = {{ select = \"track:in-region(link):diff-pair\", diff_gap = {gap} mm }}"
        )
    };
    // The pair runs 0.15 mm apart; a gap may be off by a tenth.
    assert_clean(&ruled(&rule("0.15"), &[]));
    let f = assert_only(&ruled(&rule("0.18"), &[]), "diff-pair-gap");
    assert_eq!((f.rule.as_str(), f.required), ("pair", Some(180_000.0)));
    assert!(f.at.x >= mm(20.0), "{:?}", f.at);
}

#[test]
fn clearance_is_each_place_s_own_on_both_sides_of_a_seam() {
    // The pair's tracks are 0.15 mm apart along 50 mm; only the tail asks for more.
    let rule = |c: &str, place: &str| {
        format!("rule r = {{ between = [\"track:{place}\", \"track\"], clearance = {c} mm }}")
    };
    assert_clean(&ruled(&rule("0.15", "in-region(link)"), &[]));
    let f = assert_only(&ruled(&rule("0.1501", "in-region(link)"), &[]), "clearance");
    assert!(f.at.x > mm(20.0) && f.at.x < mm(50.0), "{:?}", f.at);
    // A tighter clearance in the tail doesn't loosen the islands.
    let f = ruled(
        &rule("0.12", "in-region(link)"),
        &[(
            "limits = { clearance = 0.1 mm",
            "limits = { clearance = 0.2 mm",
        )],
    );
    let f = assert_has(&f, "clearance");
    assert!(f.at.x < mm(20.0) || f.at.x > mm(50.0), "{:?}", f.at);
    // Inside one bend.
    let f = assert_only(&ruled(&rule("0.1501", "in-bend(first)"), &[]), "clearance");
    assert!((f.at.x - mm(28.0)).abs() <= mm(1.0), "{:?}", f.at);
    // Copper in the rigid stack 0.15 mm from copper that ends at the seam: the tail's rule
    // reaches across.
    let near = |x: f64| {
        let copper = format!(
            "    route SDA = {{ tracks = [{{ layer = In1.Cu, width = 0.2 mm, from = [20.2, 12] mm, to = [40, 12] mm }}] }}\n    route = {{ tracks = [{{ layer = In1.Cu, width = 0.2 mm, from = [19, 12] mm, to = [{x}, 12] mm }}] }}\n    route CAM_P = {{"
        );
        ruled(
            "rule r = { between = [\"track:net(SDA):in-region(link)\", \"copper\"], clearance = 0.3 mm }",
            &[("    route CAM_P = {", copper.as_str())],
        )
    };
    assert_clean(&near(19.7));
    assert_only(&near(19.701), "clearance");
}

#[test]
fn via_rules_follow_the_place_a_via_is_drilled() {
    let rule = "rule holes = { select = \"via:in-region(link)\", annular_min = 0.2 mm }";
    let via = |x: &str| {
        let copper = format!("    route SDA = {{ vias = [{{ at = [{x}, 12] mm, size = 0.5 mm, drill = 0.2 mm }}] }}\n    route CAM_P = {{");
        ruled(rule, &[("    route CAM_P = {", copper.as_str())])
    };
    assert_only(&via("35"), "annular-ring");
    assert_clean(&via("12"));
}

#[test]
fn rules_no_track_can_meet_are_found_before_routing() {
    let f = ruled(
        "rule low = { select = \":net(SDA):in-region(link)\", track_width_min = 0.3 mm }\n    rule high = { select = \":net(SDA)\", track_width_max = 0.25 mm }",
        &[],
    );
    let f = assert_only(&f, "rule-conflict");
    assert!(
        f.message.contains("`SDA`") && f.message.contains("`link`"),
        "{}",
        f.message
    );
    let d = diagnostics(&edited(
        RIGID_FLEX_LAYOUT,
        &[("    net GND\n", "    rule r = { select = \"track:in-region(lnk)\", track_width_min = 1 mm }\n    net GND\n")],
    ));
    assert!(d.iter().any(|(_, m)| m.contains("region `lnk`")), "{d:?}");
}

#[test]
fn a_pair_s_width_and_gap_fit_the_track_and_clearance_rules() {
    let conflicts = |rules: &str| {
        let mut f = ruled(rules, &[]);
        f.retain(|f| f.code == "rule-conflict");
        f
    };
    // A pair width above the widest track, then below the narrowest.
    let width = |w: &str, limit: &str| {
        conflicts(&format!(
            "rule pair = {{ select = \":diff-pair:in-region(link)\", diff_width = {w} mm }}\n    rule tail = {{ select = \":in-region(link)\", {limit} }}"
        ))
    };
    for w in ["0.249", "0.25"] {
        assert_clean(&width(w, "track_width_max = 0.25 mm"));
    }
    let f = assert_only(
        &width("0.251", "track_width_max = 0.25 mm"),
        "rule-conflict",
    );
    assert_eq!((f.actual, f.required), (Some(251_000.0), Some(250_000.0)));
    for w in ["0.151", "0.15"] {
        assert_clean(&width(w, "track_width_min = 0.15 mm"));
    }
    let f = assert_only(
        &width("0.149", "track_width_min = 0.15 mm"),
        "rule-conflict",
    );
    assert_eq!((f.actual, f.required), (Some(149_000.0), Some(150_000.0)));
    // A gap under the clearance.
    let gap = |g: &str| {
        conflicts(&format!(
            "rule pair = {{ select = \":diff-pair:in-region(link)\", diff_gap = {g} mm }}\n    rule apart = {{ between = [\"track:in-region(link)\", \"track\"], clearance = 0.15 mm }}"
        ))
    };
    assert_clean(&gap("0.151"));
    assert_clean(&gap("0.15"));
    let f = assert_only(&gap("0.149"), "rule-conflict");
    assert_eq!((f.actual, f.required), (Some(149_000.0), Some(150_000.0)));
    assert!(
        f.message.contains("a pair gap of 0.149 mm (pair)"),
        "{}",
        f.message
    );
}
