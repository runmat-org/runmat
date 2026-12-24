//! Regions and foils.

use super::*;

#[test]
fn an_inner_foil_keeps_its_identity_across_both_islands() {
    let b = board(RIGID_FLEX_LAYOUT, &[]);
    let c = Construction::of(&b);
    assert!(c.issues.is_empty(), "{:?}", c.issues);
    let at = |x: f64, y: f64| c.area_at(Point::mm(x, y)).unwrap();
    let (left, tail, right, plug) = (
        at(5.0, 10.0),
        at(35.0, 10.0),
        at(60.0, 10.0),
        at(75.0, 10.0),
    );
    assert_eq!(left.region, None);
    assert_eq!(left.name, right.name);
    assert_eq!((tail.name.as_str(), plug.name.as_str()), ("link", "plug"));
    assert_eq!(left.foils, [0, 1, 2, 3]);
    assert_eq!(tail.foils, [1, 2]);
    // The foil is outermost in the tail and buried in the rigid stack, at one height.
    assert_eq!(tail.outer_foil(Side::Top), Some(1));
    let height = |a: &runmat_circuit::flex::construction::Area, foil: &str| {
        let k = a
            .stackup
            .layers
            .iter()
            .position(|l| l.name == foil)
            .unwrap();
        let (top, bottom) = a.stackup.base_span(k);
        (a.depth + top, a.depth + bottom)
    };
    for foil in ["In1.Cu", "In2.Cu"] {
        assert_eq!(height(left, foil), height(tail, foil), "{foil}");
    }
    // The tail's faces sit inside the rigid stack's.
    let (rigid, thin) = (left.faces(), tail.faces());
    assert!(rigid.0 < thin.0 && thin.1 < rigid.1, "{rigid:?} {thin:?}");
    assert_eq!(thin.1 - thin.0, mm(0.116));
}

#[test]
fn missing_stacks_and_foils_are_rejected_where_they_are_written() {
    let one = |edit: (&str, &str), what: &str| {
        let d = diagnostics(&edited(RIGID_FLEX_LAYOUT, &[edit]));
        assert!(
            d.iter()
                .any(|(c, m)| c == "circuit.board.flex" && m.contains(what)),
            "{what}: {d:?}"
        );
    };
    one(
        (
            "region link = { stackup = tail",
            "region link = { stackup = tale",
        ),
        "`tale`, which the board doesn't have",
    );
    one(
        ("region plug", "region link"),
        "region `link` is given twice",
    );
    one(
        ("region plug", "region rigid"),
        "has the name of the first stackup",
    );
    one(("bends = [second]", "bends = [third]"), "bend `third`");
    one(
        ("lamination = [[\"bond 1\"", "lamination = [[\"bond 3\""),
        "presses `bond 3`",
    );
    let text = RIGID_FLEX_LAYOUT.replacen(
        "acrylic_adhesive }\n        layer \"In1.Cu\"",
        "acrylic_adhesive }\n        layer \"In7.Cu\"",
        1,
    );
    let d = diagnostics(&text);
    assert!(d.iter().any(|(_, m)| m.contains("foil `In7.Cu`")), "{d:?}");
}

#[test]
fn ambiguous_seams_are_rejected() {
    let link =
        "region link = { stackup = tail, outline = [[20, 7], [50, 7], [50, 13], [20, 13]] mm }";
    let with = |outline: &str| {
        let to = format!("region link = {{ stackup = tail, outline = {outline} mm }}");
        let b = board(RIGID_FLEX_LAYOUT, &[(link, &to)]);
        let c = Construction::of(&b);
        c.issues.iter().map(|i| i.code).collect::<Vec<_>>()
    };
    assert!(with("[[20, 7], [50, 7], [50, 13], [20, 13]]").is_empty());
    // Reaching the plug's area is an overlap; past the board edge, off the board.
    assert_eq!(
        with("[[20, 7], [71, 7], [71, 13], [20, 13]]"),
        ["region-overlap"]
    );
    assert_eq!(
        with("[[20, 6], [50, 6], [50, 13], [20, 13]]"),
        ["region-outline"]
    );
    // A strip of rigid stack along the tail's edge: 0.1 mm wide is a drawn strip, less is a
    // seam that missed.
    assert_eq!(
        with("[[20, 7.099], [50, 7.099], [50, 13], [20, 13]]"),
        ["region-seam"]
    );
    assert!(with("[[20, 7.101], [50, 7.101], [50, 13], [20, 13]]").is_empty());
}

#[test]
fn stacks_that_cannot_share_a_foil_are_rejected() {
    let codes = |edits: &dyn Fn(&mut Stackup)| {
        let mut b = board(RIGID_FLEX_LAYOUT, &[]);
        edits(b.stackups.get_mut("tail").unwrap());
        let c = Construction::of(&b);
        c.issues.iter().map(|i| i.code).collect::<Vec<_>>()
    };
    assert_eq!(
        codes(&|s| s.layers[2].thickness = mm(0.012)),
        ["foil-mismatch"]
    );
    assert_eq!(codes(&|s| s.layers[3].thickness = mm(0.05)), ["stack-step"]);
    assert_eq!(
        codes(&|s| {
            s.layers.swap(2, 4);
        }),
        ["foil-order", "stack-step"]
    );
    // Plating may differ: the foil under it is the same.
    assert!(codes(&|s| {
        s.layers[2].thickness += mm(0.01);
        s.layers[2].foil.plating = mm(0.01);
    })
    .is_empty());
}

#[test]
fn tails_cutouts_and_shared_stacks_round_trip() {
    let b = board(
        RIGID_FLEX_LAYOUT,
        &[(
            "    net GND\n",
            "    cutout = [[33, 9.8], [36, 9.8], [36, 10.2], [33, 10.2]] mm\n    net GND\n",
        )],
    );
    assert_eq!(b.regions.len(), 2);
    let c = Construction::of(&b);
    assert!(c.issues.is_empty());
    assert!(c.area_at(Point::mm(34.0, 10.0)).is_none());
}
