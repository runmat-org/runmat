//! Coverlay and stiffeners.

use super::*;

#[test]
fn side_key_contacts_stay_bare_enough() {
    let window =
        "outline = [[19.8, 0.8], [23.2, 0.8], [23.2, 4.2], [19.8, 4.2]] mm, exposure = 1.1 mm";
    let of = |exposure: &str| {
        let to = window.replace("exposure = 1.1 mm", &format!("exposure = {exposure} mm"));
        found(SIDE_KEY_LAYOUT, &[(window, &to)])
    };
    // A land 1.2 mm wide in an opening that clears it by 0.2 mm: 0.1 mm of shift and 0.1 mm
    // of flow leave all of it bare.
    assert_clean(&of("1.2"));
    let f = assert_only(&of("1.201"), "coverlay-exposure");
    assert_eq!(f.severity, Severity::Error);
    assert!((f.actual.unwrap() - mm(1.2) as f64).abs() <= 4.0);
    // A film allowed to shift further covers some of it.
    let f = found(
        SIDE_KEY_LAYOUT,
        &[
            (window, &window.replace("1.1", "1.2")),
            (
                "    net KEY\n",
                "    flex_limits = { coverlay_registration = 0.101 mm }\n    net KEY\n",
            ),
        ],
    );
    assert_only(&f, "coverlay-exposure");
}

#[test]
fn connector_contacts_are_bare_along_their_length() {
    // The window's edge is at 75.5 mm and the board ends at 80 mm: 4.5 mm less flow at the
    // edge, over a land from 75.5 to 79.5 mm.
    let ask = |mm: &str| {
        let to = format!("exposure_length = {mm} mm");
        found(RIGID_FLEX_LAYOUT, &[("exposure_length = 3 mm", &to)])
    };
    // 0.1 mm of flow and 0.1 mm of shift off a 4 mm land.
    assert_clean(&ask("3.8"));
    let f = assert_only(&ask("3.801"), "coverlay-exposure");
    assert_eq!(f.required, Some(mm(3.801) as f64));
}

#[test]
fn windows_leave_a_web_and_open_over_every_land() {
    // Two windows, 0.35 mm of film between them by default.
    let split = |gap: f64| {
        let to = format!(
            "windows = [{{ outline = [[70.5, 6.5], [{}, 6.5], [{0}, 7.2], [70.5, 7.2]] mm }}, {{",
            75.5 - gap
        );
        found(
            RIGID_FLEX_LAYOUT,
            &[
                ("windows = [{", to.as_str()),
                (
                    "{ kind = service }",
                    "{ kind = service }\n    keepout x = { outline = [[1, 1], [2, 1], [2, 2]] mm }",
                ),
            ],
        )
    };
    assert_clean(&split(0.35));
    let f = assert_only(&split(0.3499), "coverlay-web");
    assert_eq!(f.severity, Severity::Warning);
    // With no window, the contacts are covered.
    let window = ", { outline = [[19.8, 0.8], [23.2, 0.8], [23.2, 4.2], [19.8, 4.2]] mm, exposure = 1.1 mm, exposure_length = 2.5 mm }";
    let f = found(SIDE_KEY_LAYOUT, &[(window, "")]);
    assert_only(&f, "land-covered");
    assert_eq!(f.len(), 2);
    // Windows made around each land do as well.
    let grown = found(
        SIDE_KEY_LAYOUT,
        &[
            (window, ""),
            (
                "coverlay top = { side = top,",
                "coverlay top = { side = top, pad_windows = 0.1 mm,",
            ),
        ],
    );
    assert_clean(&grown);
}

#[test]
fn the_plug_is_as_thick_as_its_connector_takes() {
    // 0.018 + 0.025 + 0.018 + 0.015 + 0.0125 of flex, 0.025 of adhesive, and the plate.
    let plate = |t: &str| {
        let to = format!("thickness = {t} mm, attach");
        found(RIGID_FLEX_LAYOUT, &[("thickness = 0.175 mm, attach", &to)])
    };
    assert_clean(&plate("0.2165"));
    let f = assert_only(&plate("0.216501"), "finished-thickness");
    assert_eq!((f.actual, f.required), (Some(330_001.0), Some(330_000.0)));
    assert_clean(&plate("0.1565"));
    let f = assert_only(&plate("0.156499"), "finished-thickness");
    assert_eq!((f.actual, f.required), (Some(269_999.0), Some(270_000.0)));
    // The plate's own tolerance counts.
    assert_only(&plate("0.2165 mm, tolerance = 0.001"), "finished-thickness");
}

#[test]
fn stiffeners_stay_on_the_board_and_off_contacts() {
    let at = |outline: &str| {
        found(
            RIGID_FLEX_LAYOUT,
            &[(
                "outline = [[74, 6], [80, 6], [80, 14], [74, 14]] mm",
                outline,
            )],
        )
    };
    assert_only(
        &at("outline = [[74, 6], [80.1, 6], [80.1, 14], [74, 14]] mm"),
        "stiffener-outline",
    );
    let f = found(
        RIGID_FLEX_LAYOUT,
        &[("backing = { side = bottom", "backing = { side = top")],
    );
    assert_has(&f, "stiffener-clash");
    // A written edge margin.
    let margin = |x: &str| {
        let outline = format!("outline = [[74, 6.5], [{x}, 6.5], [{x}, 13.5], [74, 13.5]] mm");
        found(
            RIGID_FLEX_LAYOUT,
            &[
                (
                    "outline = [[74, 6], [80, 6], [80, 14], [74, 14]] mm",
                    &outline,
                ),
                (
                    "inside_radius = 0 mm",
                    "inside_radius = 0 mm, stiffener_to_edge = 0.5 mm",
                ),
            ],
        )
    };
    assert_clean(&margin("79.5"));
    let f = assert_only(&margin("79.51"), "stiffener-outline");
    assert_eq!(f.actual, Some(mm(0.49) as f64));
}

#[test]
fn coverlay_laps_onto_the_rigid_stack() {
    let lap = |v: &str| {
        let to = format!("coverlay bottom = {{ side = bottom, overlap = {v} mm }}");
        found(
            RIGID_FLEX_LAYOUT,
            &[("coverlay bottom = { side = bottom, overlap = 0.5 mm }", &to)],
        )
    };
    assert_clean(&lap("0.3"));
    let f = assert_only(&lap("0.299"), "coverlay-overlap");
    assert!((f.actual.unwrap() - 299_000.0).abs() < 2.0);
}

#[test]
fn a_window_s_corners_fit_the_tool_that_cuts_them() {
    let cut = |r: f64| {
        let mut b = board(SIDE_KEY_LAYOUT, &[]);
        b.flex
            .limits
            .set("coverlay_radius", mm(0.4) as f64, Default::default());
        for w in &mut b.flex.coverlays[0].windows {
            let c = PolySet::from_rings(vec![w.outline.outer.clone()])
                .bbox()
                .center();
            let ring = runmat_circuit::geom::poly::circle_ring(c, mm(2.6), 500);
            w.outline = Polygon::from_ring(ring);
            w.exposure_length = 0;
        }
        let hole = runmat_circuit::geom::poly::circle_ring(Point::mm(9.0, 2.5), mm(r), 500);
        b.flex.coverlays[0].windows.push(CoverWindow {
            outline: Polygon::from_ring(hole),
            exposure: 0,
            exposure_length: 0,
        });
        check(&mut b)
    };
    assert_clean(&cut(0.4));
    assert_only(&cut(0.39), "coverlay-corner");
}
