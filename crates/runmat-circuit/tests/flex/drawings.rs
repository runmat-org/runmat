//! The fabrication and fold drawings, read the way a fabricator would: from the ruled tables,
//! without the layout. The expected numbers are worked out by hand from the fixture's stated
//! dimensions.

use super::*;
use runmat_circuit::board3d::{folded_layers, SkinLayers};
use runmat_circuit::fab::drawing::{fabrication_drawing, fold_drawing, Drawing, Mark, SheetText};
use runmat_circuit::flex::pose::PoseRequest;
use runmat_circuit::geom::Rect;
use std::collections::BTreeMap;

fn texts(d: &Drawing) -> Vec<(&Point, &str)> {
    d.marks
        .iter()
        .filter_map(|m| match m {
            Mark::Text { at, text, .. } => Some((at, text.as_str())),
            _ => None,
        })
        .collect()
}

/// The rows of the table whose title starts with `title`, by column heading. The table is the
/// ruled frame right under the title.
fn table(d: &Drawing, title: &str) -> Vec<BTreeMap<String, String>> {
    let all = texts(d);
    let (at, _) = all
        .iter()
        .find(|(_, t)| t.starts_with(title))
        .unwrap_or_else(|| panic!("no table {title}: {all:#?}"));
    let corner = Point::new(at.x, at.y - mm(0.8));
    let frame = d
        .marks
        .iter()
        .find_map(|m| match m {
            Mark::Line { points, .. } if points.len() == 5 => {
                let r = Rect::from_points(points.iter().copied());
                ((r.min.x, r.max.y) == (corner.x, corner.y)).then_some(r)
            }
            _ => None,
        })
        .expect("a frame under the title");
    let mut rows: BTreeMap<i64, BTreeMap<i64, String>> = BTreeMap::new();
    for (p, t) in all {
        if frame.contains(*p) {
            rows.entry(-p.y).or_default().insert(p.x, t.to_owned());
        }
    }
    let mut rows = rows.into_values();
    let head = rows.next().expect("a heading row");
    rows.map(|r| {
        head.iter()
            .map(|(x, h)| (h.clone(), r[x].clone()))
            .collect()
    })
    .collect()
}

fn row<'a>(
    t: &'a [BTreeMap<String, String>],
    column: &str,
    value: &str,
) -> &'a BTreeMap<String, String> {
    t.iter()
        .find(|r| r[column] == value)
        .unwrap_or_else(|| panic!("no {column} {value} in {t:#?}"))
}

fn number(s: &str) -> f64 {
    s.parse().unwrap_or_else(|_| panic!("{s} is not a number"))
}

fn numbers(s: &str) -> Vec<f64> {
    s.split(' ').map(number).collect()
}

fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 0.0011, "{a}, not {b}");
}

fn sheets(text: &str) -> (Board, Drawing, Drawing) {
    let board = read(text).board.expect("a board");
    let text = SheetText::default();
    let fab = fabrication_drawing(&board, &text);
    let fold = fold_drawing(&board, &text).expect("a fold drawing");
    (board, fab, fold)
}

#[test]
fn each_stack_is_on_the_fabrication_drawing_with_the_regions_that_have_it() {
    let (board, fab, _) = sheets(RIGID_FLEX_LAYOUT);
    let tail = table(
        &fab,
        "STACKUP tail, flexible, top to bottom: regions link, plug",
    );
    let column = |t: &[BTreeMap<String, String>], c: &str| -> Vec<String> {
        t.iter().map(|r| r[c].clone()).collect()
    };
    assert_eq!(
        column(&tail, "Layer"),
        [
            "F.Coverlay",
            "F.Coverlay adhesive",
            "In1.Cu",
            "base",
            "In2.Cu",
            "B.Coverlay adhesive",
            "B.Coverlay"
        ]
    );
    let foil = row(&tail, "Layer", "In1.Cu");
    assert_eq!(foil["Foil"], "rolled annealed");
    // The layout states no grain, so the drawing says none.
    assert_eq!(foil["Grain deg"], "-");
    let rigid = table(
        &fab,
        "STACKUP rigid, rigid, top to bottom: the board outside every region",
    );
    assert_eq!(rigid.len(), 9);
    assert_eq!(row(&rigid, "Layer", "bond 1")["+/- mm"], "0.0200");
    assert_eq!(row(&rigid, "Layer", "F.Cu")["Plating mm"], "0.0170");
    let sum = |t: &[BTreeMap<String, String>]| -> f64 {
        column(t, "Thickness mm").iter().map(|t| number(t)).sum()
    };
    let regions = table(&fab, "FINISHED THICKNESS OF EACH REGION");
    near(number(&row(&regions, "Region", "link")["Thickness"]), 0.116);
    near(sum(&tail), 0.116);
    near(
        number(&row(&regions, "Region", "rigid")["Thickness"]),
        0.571,
    );
    near(sum(&rigid), 0.571);
    near(number(&row(&regions, "Region", "rigid")["Least"]), 0.531);
    // Its coverlay open on both sides leaves two foils and the base.
    near(
        number(&row(&regions, "Region", "plug")["Coverlay open"]),
        0.061,
    );

    // One flex stack over the whole board, with the grain it states.
    let (_, key, _) = sheets(SIDE_KEY_LAYOUT);
    let stack = table(
        &key,
        "STACKUP flex, flexible, top to bottom: the whole board",
    );
    assert_eq!(stack.len(), 4);
    assert_eq!(row(&stack, "Layer", "F.Cu")["Grain deg"], "0");
    assert_eq!(board.regions.len(), 2);
}

#[test]
fn the_blank_s_transitions_stiffener_and_connector_gauge_can_be_measured() {
    let (_, fab, _) = sheets(RIGID_FLEX_LAYOUT);
    let blank = table(&fab, "FLAT BLANK, FROM THE DATUM");
    let extent = |name: &str| {
        let r = row(&blank, "Feature", name);
        ["X from", "X to", "Y from", "Y to"].map(|c| number(&r[c]))
    };
    assert_eq!(extent("region link"), [20.0, 50.0, 7.0, 13.0]);
    assert_eq!(extent("region rigid, part 1 of 2")[0..2], [0.0, 20.0]);
    assert_eq!(extent("region rigid, part 2 of 2")[0..2], [50.0, 70.0]);
    assert_eq!(extent("bend first, line"), [28.0, 28.0, 7.0, 13.0]);
    assert_eq!(extent("stiffener backing"), [74.0, 80.0, 6.0, 14.0]);
    assert_eq!(extent("top coverlay window 1"), [75.5, 80.0, 6.5, 13.5]);
    // The film reaches half a millimetre under the rigid material.
    let film = blank
        .iter()
        .find(|r| r["Feature"].starts_with("top coverlay, part 1"))
        .expect("the film over the link");
    assert_eq!(film["X from"], "19.500");
    assert_eq!(
        row(&blank, "Feature", "region link")["Outline in"],
        "camera_tail-Region_link.gbr"
    );
    // The same positions stand on the plan itself.
    let plan: Vec<&str> = texts(&fab).into_iter().map(|(_, t)| t).collect();
    for x in ["20.000", "28.000", "42.000", "50.000", "74.000"] {
        assert!(plan.contains(&x), "{x} is not dimensioned");
    }
    let gauge = table(&fab, "STIFFENERS, ADHESIVE AND CONNECTOR GAUGE");
    let g = row(&gauge, "Name", "backing");
    // In the contact window: both foils, the base, the film below, then 0.025 + 0.175.
    near(number(&g["Nominal"]), 0.018 + 0.025 + 0.018 + 0.0275 + 0.2);
    assert_eq!(g["Nominal"], "0.2885");
    // No layer here states a tolerance, so the sheet gives no limits.
    assert_eq!(
        (g["Built up, least"].as_str(), g["Most"].as_str()),
        ("-", "-")
    );
    assert_eq!(g["Gauge required"], "0.300 +/-0.030");
    assert_eq!(g["Bond"], "bonded");
    let (_, key, _) = sheets(SIDE_KEY_LAYOUT);
    let gauge = table(&key, "STIFFENERS, ADHESIVE AND CONNECTOR GAUGE");
    let g = row(&gauge, "Name", "mount");
    assert_eq!(
        (g["Bond"].as_str(), g["Plate"].as_str()),
        ("pressure sensitive", "-")
    );
}

#[test]
fn the_fold_drawing_s_installed_dimensions_are_the_camera_s_pose() {
    let (board, _, fold) = sheets(RIGID_FLEX_LAYOUT);
    let ops = table(&fold, "FOLD OPERATIONS, IN ORDER");
    let read: Vec<[&str; 5]> = ops
        .iter()
        .map(|r| ["Step", "Operation", "Bend", "Folds toward", "Angle"].map(|c| r[c].as_str()))
        .collect();
    assert_eq!(
        read,
        [
            ["1", "lift", "first", "top", "90"],
            ["2", "level", "second", "bottom", "90"]
        ]
    );
    // Folding the blank by hand, from the table alone. Each bend takes its developed length
    // out of the flat and gives its neutral radius forward and up.
    let rho = |r: &BTreeMap<String, String>| {
        let neutral = r["Neutral depth"].split(' ').next().unwrap();
        number(&r["Inside radius"]) + number(neutral)
    };
    let quarter = std::f64::consts::FRAC_PI_2;
    for r in &ops {
        near(number(&r["Developed length"]), quarter * rho(r));
        near(number(&r["Developed length"]), quarter * 1.258);
    }
    let line = |r: &BTreeMap<String, String>| numbers(&r["Axis from X Y"])[0];
    let (l1, l2) = (quarter * rho(&ops[0]), quarter * rho(&ops[1]));
    let riser = (line(&ops[1]) - l2 / 2.0) - (line(&ops[0]) + l1 / 2.0);
    let rise = rho(&ops[0]) + riser + rho(&ops[1]);
    let forward = line(&ops[0]) - l1 / 2.0 + rho(&ops[0]) + rho(&ops[1]);
    let installed = |x: f64| forward + (x - (line(&ops[1]) + l2 / 2.0));

    let at = table(&fold, "INSTALLED POSITIONS, STATE installed");
    let place = |name: &str| {
        let r = row(&at, "Point", name);
        (
            ["X", "Y", "Z"].map(|c| number(&r[c])),
            r["Face points to X Y Z"].clone(),
        )
    };
    let (j, _) = place("J1");
    assert_eq!(j, [5.0, 10.0, 0.0], "the header stays");
    // The camera sits level, 14.54 mm above the header's board.
    let (u, up) = place("U1");
    near(u[0], installed(60.0));
    near(u[1], 10.0);
    near(u[2], rise);
    near(u[2], 14.540);
    assert_eq!(up, "0.000 0.000 1.000");
    // The plug's contacts are on In1.Cu, under the mask, outer copper and first bond.
    let (p, _) = place("P1");
    near(p[0], installed(77.5));
    near(p[2], rise - 0.255);

    // The solid the 3D view and STEP show has the size the state table gives.
    let states = table(&fold, "FOLD STATES, AND THE SIZE OF THE BOARD IN EACH");
    let installed = row(&states, "State", "installed");
    assert_eq!(installed["Bend angles"], "first 90, second -90");
    assert_eq!(row(&states, "State", "flat")["X size"], "80.000");
    let pose = PoseRequest::State {
        name: "installed".into(),
    };
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for piece in folded_layers(&board, &pose, SkinLayers::default()).unwrap() {
        let (a, b) = piece.bounds();
        for k in 0..3 {
            lo[k] = lo[k].min(a[k]);
            hi[k] = hi[k].max(b[k]);
        }
    }
    for (k, c) in ["X size", "Y size", "Z size"].into_iter().enumerate() {
        let got = number(&installed[c]);
        assert!(
            (got - (hi[k] - lo[k])).abs() < 0.03,
            "{c}: {got}, solid {}",
            hi[k] - lo[k]
        );
    }
}

#[test]
fn a_repeated_bend_s_cycles_and_a_refused_pose_are_on_the_sheet() {
    let text = RIGID_FLEX_LAYOUT.replacen(
        "radius = 1.2 mm, angle = 90 deg, duty = install",
        "radius = 1.2 mm, angle = 90 deg, duty = repeated, motion = { from = 0 deg, to = 90 deg, cycles = 20000 }",
        1,
    );
    let read_text = read(&text);
    assert!(read_text.board.is_some(), "{:?}", read_text.diagnostics);
    let (_, _, fold) = sheets(&text);
    let duty = table(&fold, "DUTY OF EACH BEND");
    let first = row(&duty, "Bend", "first");
    assert_eq!(
        (first["Cycles"].as_str(), first["Range deg"].as_str()),
        ("20000", "0 to 90")
    );
    assert_eq!(
        row(&duty, "Bend", "second")["Duty"],
        "bent once, to install"
    );

    // Without a fixed part there is no folded view, and the sheet says why.
    let mut board = read(RIGID_FLEX_LAYOUT).board.unwrap();
    board.flex.folding = None;
    let d = fold_drawing(&board, &SheetText::default()).unwrap();
    let all = texts(&d);
    assert!(all.iter().any(|(_, t)| t.contains("No folded view:")));
    assert!(!all.iter().any(|(_, t)| t.starts_with("INSTALLED")));
    assert_eq!(table(&d, "FOLD OPERATIONS").len(), 2);
}

#[test]
fn every_region_and_stiffener_is_cut_by_a_section() {
    for (text, want) in [
        (
            RIGID_FLEX_LAYOUT,
            vec![
                "rigid 0.571",
                "link 0.116",
                "plug 0.116",
                "stiffener backing 0.200",
            ],
        ),
        (
            SIDE_KEY_LAYOUT,
            vec!["flex 0.070", "stiffener tongue 0.250", "tape mount 0.050"],
        ),
    ] {
        let (_, fab, _) = sheets(text);
        let all: Vec<&str> = texts(&fab).into_iter().map(|(_, t)| t).collect();
        assert!(all.iter().any(|t| t.starts_with("SECTION A-A")));
        for w in want {
            assert!(all.contains(&w), "{w} is in no section");
        }
    }
}

#[test]
fn the_layout_s_notes_are_printed_and_a_rigid_board_has_no_fold_drawing() {
    let mut board = read(RIGID_FLEX_LAYOUT).board.unwrap();
    let notes = vec!["Class 3".to_owned()];
    let sheet = SheetText {
        revision: Some("b"),
        notes: &notes,
    };
    for d in [
        fabrication_drawing(&board, &sheet),
        fold_drawing(&board, &sheet).unwrap(),
    ] {
        assert!(d.title.ends_with("revision b"), "{}", d.title);
        assert!(texts(&d).iter().any(|(_, t)| *t == "1. Class 3"));
    }
    board.regions.clear();
    board.flex = Default::default();
    assert!(fold_drawing(&board, &sheet).is_none());
    let d = fabrication_drawing(&board, &sheet);
    assert_eq!(table(&d, "LAYERS AND STACKUP (top to bottom)").len(), 9);
    assert!(texts(&d).iter().any(|(_, t)| t.ends_with(". Class 3")));
}
