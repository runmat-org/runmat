//! The board as exact solids and as masses, flat and folded.

use super::*;
use runmat_circuit::board3d::{folded_solid, posed_model, BoardPiece, PieceShape};
use runmat_circuit::flex::pose::PoseRequest;
use runmat_circuit::mass::posed_mass;

fn pieces(b: &Board, pose: &str) -> Vec<BoardPiece> {
    folded_solid(b, &PoseRequest::named(b, pose)).unwrap()
}

fn volume(p: &[BoardPiece], reference: &str) -> f64 {
    p.iter()
        .filter(|p| p.reference == reference)
        .map(BoardPiece::volume)
        .sum()
}

fn bounds<'a>(p: impl Iterator<Item = &'a BoardPiece>) -> ([f64; 3], [f64; 3]) {
    p.map(BoardPiece::bounds).fold(
        ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
        |(l, h), (a, b)| {
            (
                std::array::from_fn(|k| l[k].min(a[k])),
                std::array::from_fn(|k| h[k].max(b[k])),
            )
        },
    )
}

#[test]
fn the_solids_hold_the_boards_own_volume_flat_and_folded() {
    let b = board(RIGID_FLEX_LAYOUT, &[]);
    // The stiffener is 6 x 8 mm: 0.025 mm of adhesive and a 0.175 mm plate.
    let flat = pieces(&b, "");
    assert!((volume(&flat, "stiffener:backing") - 48.0 * 0.2).abs() < 1e-6);
    // Two islands of 400 mm² at the rigid stack's 0.571 mm. The tail and the plug are 116 µm
    // with both films and 88.5 µm where one is open or stops short, so theirs is between.
    let whole = volume(&flat, "board");
    let islands = 2.0 * 400.0 * 0.571;
    let flexible = whole - islands;
    assert!(
        flexible > 260.0 * 0.0885 && flexible < 260.0 * 0.116 + 1e-6,
        "{flexible}"
    );
    // The neutral surface is mid-thickness, so bending keeps the volume.
    let folded = pieces(&b, "installed");
    assert!((volume(&folded, "board") - whole).abs() < 1e-6 * whole);
    let sectors = |p: &[BoardPiece]| {
        p.iter()
            .filter(|p| matches!(p.shape, PieceShape::Sector { .. }))
            .count()
    };
    // One exact sector for each straight bend.
    assert_eq!((sectors(&flat), sectors(&folded)), (0, 2));
}

#[test]
fn the_solids_fill_the_box_the_3d_view_draws() {
    let b = board(RIGID_FLEX_LAYOUT, &[]);
    for pose in ["", "half", "installed"] {
        let drawn = posed_model(&b, &PoseRequest::named(&b, pose)).unwrap();
        let edges: Vec<[f64; 3]> = drawn
            .bodies
            .iter()
            .filter(|m| m.reference.ends_with("edge"))
            .flat_map(|m| &m.faces)
            .flat_map(|f| f.positions.chunks_exact(3))
            .map(|p| [p[0], p[1], p[2]])
            .collect();
        let p = pieces(&b, pose);
        let (lo, hi) = bounds(p.iter().filter(|p| p.reference == "board"));
        for k in 0..3 {
            let (a, z) = edges
                .iter()
                .fold((f64::MAX, f64::MIN), |(a, z), p| (a.min(p[k]), z.max(p[k])));
            // The view draws a bend in chords, inside the true curve.
            // It rounds to a micrometre.
            assert!(
                lo[k] <= a + 1e-3 && a - lo[k] < 5e-3,
                "{pose} {k}: {} {a}",
                lo[k]
            );
            assert!(
                hi[k] >= z - 1e-3 && hi[k] - z < 5e-3,
                "{pose} {k}: {} {z}",
                hi[k]
            );
        }
    }
}

#[test]
fn a_slanted_edge_in_a_bend_is_never_cut_short() {
    // The tail widens by 1 mm on one side between x = 26 and x = 30, across the first bend.
    let b = board(
        RIGID_FLEX_LAYOUT,
        &[
            (
                "region link = { stackup = tail, outline = [[20, 7], [50, 7],",
                "region link = { stackup = tail, outline = [[20, 7], [26, 7], [30, 6], [50, 6],",
            ),
            (
                "bend first = { from = [28, 7]",
                "bend first = { from = [28, 6]",
            ),
            (
                "bend second = { from = [42, 7]",
                "bend second = { from = [42, 6]",
            ),
            (
                "[20, 7], [50, 7], [50, 0]",
                "[20, 7], [26, 7], [30, 6], [50, 6], [50, 0]",
            ),
        ],
    );
    let (flat, folded) = (pieces(&b, ""), pieces(&b, "installed"));
    let extra = volume(&folded, "board") - volume(&flat, "board");
    // At most 0.05 mm past the slant, over the bend's 1.98 mm and 0.116 mm.
    assert!(extra > 0.0 && extra < 0.05 * 2.0 * 0.116, "{extra}");
}

#[test]
fn a_pose_is_refused_with_the_layouts_own_reason() {
    let b = board(SIDE_KEY_LAYOUT, &[("    folding = { fixed = J1 }\n", "")]);
    let e = folded_solid(&b, &PoseRequest::Folded).unwrap_err();
    assert!(e.contains("stays still"), "{e}");
    let e = folded_solid(&b, &PoseRequest::named(&b, "open")).unwrap_err();
    assert!(e.contains("no fold state `open`"), "{e}");
    assert_eq!(PoseRequest::offered(&b), ["installed", "folded"]);
}

#[test]
fn a_flex_board_weighs_its_own_layers_and_balances_where_it_folds() {
    let b = board(RIGID_FLEX_LAYOUT, &[]);
    let mass = |pose: &str| posed_mass(&b, None, None, &PoseRequest::named(&b, pose)).unwrap();
    let (flat, folded) = (mass(""), mass("installed"));
    let of = |m: &runmat_circuit::mass::BoardMass, name: &str| -> f64 {
        m.items
            .iter()
            .filter(|i| i.name == name)
            .map(|i| i.mass)
            .sum()
    };
    // The prepreg is only in the two rigid islands.
    let density = b.stackup.layers[2].material.density;
    let bond = 800e-6 * 0.2e-3 * density;
    assert!((of(&flat, "dielectric/bond 1") - bond).abs() < 1e-9 * bond.max(1.0));
    // Bands round out to the nanometre.
    assert!((folded.mass - flat.mass).abs() < 1e-6 * flat.mass);
    // The camera board lifts 14.54 mm and comes 13.46 mm back over the fixed one.
    assert!(folded.center[2] > flat.center[2] + 5e-3);
    assert!(folded.center[0] < flat.center[0] - 4e-3);
    // A folded board's inertia tensor is still symmetric.
    for i in 0..3 {
        for j in 0..3 {
            assert!((folded.inertia[i][j] - folded.inertia[j][i]).abs() < 1e-18);
        }
    }
}
