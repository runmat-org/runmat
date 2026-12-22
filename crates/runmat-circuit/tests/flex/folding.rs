//! Folding.

use super::*;

fn close(a: [f64; 3], b: [f64; 3]) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() < 2.0)
}

#[test]
fn opposing_folds_leave_the_far_island_parallel_and_lifted() {
    let b = board(RIGID_FLEX_LAYOUT, &[]);
    let m = FlexModel::of(&b);
    let folds = &m.folds;
    assert_eq!(folds.islands.len(), 3);
    assert!(folds.issues.is_empty(), "{:?}", folds.issues);
    let state = |n: &str| b.flex.states.iter().find(|s| s.name == n).unwrap();
    let far = folds.island_at(Point::mm(60.0, 10.0)).unwrap();
    let flat = folds.state_pose(&b, state("flat"));
    let p = [60e6, 10e6, 0.0];
    assert!(close(flat[far].unwrap().apply(p), p));
    let full = folds.state_pose(&b, state("installed"))[far].unwrap();
    // Up at the first fold, level again after the second.
    assert!(close(full.rotate([1.0, 0.0, 0.0]), [1.0, 0.0, 0.0]));
    // Rise: the straight web between the curves plus both bend radii at the neutral surface.
    let strip = folds.strips[0].as_ref().unwrap();
    let r = b.flex.bends[0].radius as f64 + strip.neutral;
    assert!((strip.length - std::f64::consts::FRAC_PI_2 * r).abs() < 1.0);
    let rise = 14e6 - strip.length + 2.0 * r;
    let moved = full.apply(p);
    assert!((moved[2] - rise).abs() < 50.0, "{} {rise}", moved[2]);
    assert!((moved[1] - p[1]).abs() < 1.0);
    // The steps run in order: after one, the far island stands up.
    let first = folds.step_pose(&b, 1, 0.0)[far].unwrap();
    assert!(close(first.rotate([1e3, 0.0, 0.0]), [0.0, 0.0, 1e3]));
    // Half way through the first, 45°.
    let part = folds.step_pose(&b, 0, 0.5)[far].unwrap();
    let half = folds.state_pose(&b, state("half"))[far].unwrap();
    assert!(close(part.apply(p), half.apply(p)));
}

#[test]
fn reversing_a_fold_keeps_the_fixed_connector_and_the_order() {
    let mut b = board(RIGID_FLEX_LAYOUT, &[]);
    let before = b.clone();
    assert!(b.reverse_bend("first"));
    let saved = print_board(&b, &[]);
    let back = board(&saved, &[]);
    assert_eq!(back.flex.folding, before.flex.folding);
    assert_eq!(back.bend("first").unwrap().angle, -90.0);
    assert_eq!(
        back.bend("first").unwrap().a,
        before.bend("first").unwrap().a
    );
    let pose = |b: &Board, x: f64| {
        let f = FlexModel::of(b).folds;
        let k = f.island_at(Point::mm(x, 10.0)).unwrap();
        let s = b.flex.states.iter().find(|s| s.name == "half").unwrap();
        f.state_pose(b, s)[k].unwrap().apply([x * 1e6, 10e6, 0.0])
    };
    // The connector stays put; the camera side goes down as far as it went up.
    assert_eq!(pose(&back, 5.0), [5e6, 10e6, 0.0]);
    assert!(pose(&before, 60.0)[2] > 1e6);
    assert!(pose(&back, 60.0)[2] < -1e6);
    assert!(b.reverse_bend("first"));
    assert_eq!(b.flex, before.flex);
    // The order of the line's ends has no meaning.
    let turned = board(
        RIGID_FLEX_LAYOUT,
        &[(
            "from = [28, 7] mm, to = [28, 13] mm",
            "from = [28, 13] mm, to = [28, 7] mm",
        )],
    );
    assert!(close(pose(&turned, 60.0), pose(&before, 60.0)));
}

#[test]
fn impossible_folds_are_rejected() {
    let first = "from = [28, 7] mm, to = [28, 13] mm, radius = 1.2 mm, angle = 90 deg";
    let d = |to: &str| diagnostics(&edited(RIGID_FLEX_LAYOUT, &[(first, to)]));
    let zero = d("from = [28, 7] mm, to = [28, 7] mm, radius = 1.2 mm, angle = 90 deg");
    assert!(zero[0].1.contains("zero length"), "{zero:?}");
    let over = d("from = [28, 7] mm, to = [28, 13] mm, radius = 1.2 mm, angle = 181 deg");
    assert!(over[0].1.contains("180°"), "{over:?}");
    let with = |to: &str| found(RIGID_FLEX_LAYOUT, &[(first, to)]);
    // A line that stops short of the edge.
    let f = with("from = [28, 7] mm, to = [28, 12] mm, radius = 1.2 mm, angle = 90 deg");
    assert_has(&f, "bend-span");
    // Two bends on the same strip: 1.976 mm each, so lines closer than that overlap.
    let f = with("from = [40.1, 7] mm, to = [40.1, 13] mm, radius = 1.2 mm, angle = 90 deg");
    assert_has(&f, "bend-overlap");
    let f = with("from = [40, 7] mm, to = [40, 13] mm, radius = 1.2 mm, angle = 90 deg");
    assert!(!has(&f, "bend-overlap"), "{}", show(&f));
    // A fixed part that isn't there leaves the file readable, with nothing to fold around.
    let f = found(RIGID_FLEX_LAYOUT, &[("fixed = J1", "fixed = J9")]);
    let f = assert_only(&f, "fold-fixed");
    assert!(
        f.message.contains("`J9` is not on the board"),
        "{}",
        f.message
    );
    // A pose past the bend's angle, a bend in no step, and one in two.
    let f = found(RIGID_FLEX_LAYOUT, &[("first = 45 deg", "first = 91 deg")]);
    assert_only(&f, "fold-state");
    let f = found(
        RIGID_FLEX_LAYOUT,
        &[(", { name = level, bends = [second] }", "")],
    );
    assert_only(&f, "fold-order");
    let f = found(
        RIGID_FLEX_LAYOUT,
        &[("bends = [second]", "bends = [second, first]")],
    );
    assert_only(&f, "fold-order");
}

#[test]
fn a_loop_that_folding_would_tear_is_found() {
    // A ring of board with one bend across one arm: the arm can't fold alone.
    let ring = r#"layout ring {
        stackup flex {
            finish = ENIG
            flexible = true
            layer "F.Cu" = { kind = copper, thickness = 0.018 mm, weight = 0.5, material = copper }
            layer base = { kind = core, thickness = 0.025 mm, material = polyimide }
        }
        bend one = { from = [20, 0] mm, to = [20, 5] mm, radius = 1 mm, angle = 90 deg, duty = install }
        folding = { fixed = [2, 2] mm }
        outline = [[0, 0], [40, 0], [40, 20], [0, 20]] mm
        cutout = [[5, 5], [35, 5], [35, 15], [5, 15]] mm
        flex_limits = { inside_radius = 0 mm }
    }"#;
    assert_has(&found(ring, &[]), "bend-span");
    // Both arms with the same angle fold as one.
    let both = "duty = install }\n bend two = { from = [20, 15] mm, to = [20, 20] mm, radius = 1 mm, angle = 90 deg, duty = install }\n folding";
    let together = [
        ("duty = install }\n        folding", both),
        (
            "fixed = [2, 2] mm",
            "fixed = [2, 2] mm, steps = [[one, two]]",
        ),
    ];
    assert_clean(&found(ring, &together));
    let mut torn = edited(ring, &together);
    torn = torn.replacen("angle = 90 deg", "angle = 60 deg", 1);
    assert_only(&found(&torn, &[]), "fold-loop");
}
