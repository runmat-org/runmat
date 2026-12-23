//! The board in 3D at its local thickness, flat and folded.

use super::*;
use runmat_circuit::board3d::{posed_model, BoardModel, LocalBoard};
use runmat_circuit::flex::pose::{Place, PoseRequest};
use std::collections::BTreeSet;
use std::f64::consts::FRAC_PI_2;

fn installed() -> PoseRequest {
    PoseRequest::State {
        name: "installed".into(),
    }
}

/// The vertices of the bodies `names`, mm.
fn vertices(m: &BoardModel, names: &[&str]) -> Vec<[f64; 3]> {
    m.bodies
        .iter()
        .filter(|b| names.contains(&b.reference.as_str()))
        .flat_map(|b| &b.faces)
        .flat_map(|f| f.positions.chunks_exact(3))
        .map(|p| [p[0], p[1], p[2]])
        .collect()
}

fn span(v: impl Iterator<Item = f64>) -> f64 {
    let (lo, hi) = v.fold((f64::MAX, f64::MIN), |(l, h), x| (l.min(x), h.max(x)));
    hi - lo
}

/// A tail 0.12 mm thick: 25 µm of film and 30 µm of adhesive, two 18 µm foils on 29 µm of base.
const THICKER_BASE: (&str, &str) = (
    "kind = core, thickness = 0.025 mm",
    "kind = core, thickness = 0.029 mm",
);

#[test]
fn a_tail_of_0_12_mm_is_drawn_and_folded_0_12_mm_thick() {
    let b = board(RIGID_FLEX_LAYOUT, &[THICKER_BASE]);
    let flat = posed_model(&b, &PoseRequest::Flat).unwrap();
    // The film's faces between the first bend and the rigid island, and the rigid island's own.
    let film = vertices(&flat, &["Coverlay"]);
    let tail = film.iter().filter(|p| p[0] > 20.5 && p[0] < 49.5);
    assert!((span(tail.map(|p| p[2])) - 0.12).abs() < 1e-9);
    let island = vertices(&flat, &["Board edge"]);
    let rigid = span(island.iter().filter(|p| p[0] < 19.0).map(|p| p[2]));
    assert!((rigid - 0.575).abs() < 1e-6, "{rigid}");
    // Between the folds the tail stands up, so its thickness runs along x.
    let folded = posed_model(&b, &installed()).unwrap();
    let film = vertices(&folded, &["Coverlay"]);
    let m = FlexModel::of(&b);
    let edge = 28.0 + m.folds.strips[0].as_ref().unwrap().length * 0.5e-6;
    let l = LocalBoard::of(&b, &m, &installed()).unwrap();
    let place = l.pose.place_at(Point::mm(35.0, 10.0)).unwrap();
    let z = l.apply(place, [edge, 10.0, 0.0])[2];
    let upright: Vec<_> = film
        .iter()
        .filter(|p| (p[2] - z).abs() < 1e-3)
        .map(|p| p[0])
        .collect();
    assert!(!upright.is_empty());
    assert!((span(upright.into_iter()) - 0.12).abs() < 2e-4);
}

#[test]
fn two_folds_put_both_connectors_where_the_arithmetic_says() {
    let b = board(RIGID_FLEX_LAYOUT, &[]);
    let m = FlexModel::of(&b);
    let folded = LocalBoard::of(&b, &m, &installed()).unwrap();
    // 0.116 mm of tail, so the neutral surface is 1.258 mm from each bend's centre.
    let r = 1.2 + 0.116 / 2.0;
    let l = FRAC_PI_2 * r;
    let (x, z) = (
        28.0 - l / 2.0 + 2.0 * r - 42.0 - l / 2.0,
        14.0 - l + 2.0 * r,
    );
    // Lands of the camera board are on the rigid outer foil, under the mask; the plug's are on
    // the tail's outer foil, under the film.
    let stack = b.stackup.thickness() as f64 * 1e-6;
    let first = 0.02;
    let inner = 0.02 + 0.035 + 0.2;
    for (part, at, land) in [("U1", 60.0, first), ("P1", 77.5, inner)] {
        let (p, out) = folded.connector(part).unwrap();
        let want = [at + x, 10.0, stack - land + z];
        for k in 0..3 {
            assert!((p[k] - want[k]).abs() < 1e-5, "{part} {p:?} {want:?}");
        }
        assert!((out[2] - 1.0).abs() < 1e-12);
    }
    let (fixed, _) = folded.connector("J1").unwrap();
    assert!((fixed[0] - 5.0).abs() < 1e-9 && (fixed[2] - (stack - first)).abs() < 1e-9);
}

#[test]
fn the_neutral_surface_keeps_its_length_through_the_folds() {
    let b = board(RIGID_FLEX_LAYOUT, &[]);
    let m = FlexModel::of(&b);
    // Mid-tail height: 0.255 mm of rigid stack over the tail's outer foil, which has 27.5 µm of
    // film and adhesive over it and is 58 µm above the tail's middle with them.
    let stack = b.stackup.thickness() as f64 * 1e-6;
    let z = stack - 0.255 + 0.0275 - 0.058;
    for part in [0.0, 0.3, 1.0] {
        for done in 0..2 {
            let l = LocalBoard::of(
                &b,
                &m,
                &PoseRequest::Step {
                    done,
                    part,
                    to: None,
                },
            )
            .unwrap();
            let at = |x: f64| {
                let place = l.pose.place_at(Point::mm(x, 10.0)).unwrap();
                l.apply(place, [x, 10.0, z])
            };
            let n = 40_000;
            let points: Vec<_> = (0..=n)
                .map(|i| at(20.0 + 30.0 * i as f64 / n as f64))
                .collect();
            let step = |w: &[[f64; 3]]| {
                (0..3)
                    .map(|k| (w[1][k] - w[0][k]).powi(2))
                    .sum::<f64>()
                    .sqrt()
            };
            let length: f64 = points.windows(2).map(step).sum();
            assert!((length - 30.0).abs() < 1e-4, "{done} {part} {length}");
            // No jump at a bend's edges either.
            assert!(points.windows(2).all(|w| step(w) < 1.01 * 30.0 / n as f64));
        }
    }
}

#[test]
fn a_selection_holds_from_flat_to_folded() {
    for text in [RIGID_FLEX_LAYOUT, SIDE_KEY_LAYOUT] {
        let b = board(text, &[]);
        let faces = |request| -> BTreeSet<(String, String)> {
            let m = posed_model(&b, &request).unwrap();
            let name = |b: &runmat_circuit::board3d::Body3d| b.reference.clone();
            m.bodies
                .iter()
                .flat_map(|b| {
                    b.faces
                        .iter()
                        .map(|f| (name(b), f.reference.clone().unwrap()))
                })
                .collect()
        };
        let flat = faces(PoseRequest::Flat);
        assert_eq!(flat, faces(installed()));
        assert!(flat.iter().any(|(_, r)| r == "component:J1"), "{flat:?}");
        assert!(flat.iter().any(|(_, r)| r.starts_with("stiffener:")));
        assert!(flat.iter().any(|(_, r)| r.starts_with("net:")));
    }
}

#[test]
fn the_side_key_stands_up_and_its_tape_follows() {
    let b = board(SIDE_KEY_LAYOUT, &[]);
    let m = FlexModel::of(&b);
    let l = LocalBoard::of(&b, &m, &installed()).unwrap();
    // The key faces back toward the connector.
    let (_, out) = l.connector("SW1").unwrap();
    assert!((out[0] + 1.0).abs() < 1e-12, "{out:?}");
    let (plates, glue): (Vec<_>, Vec<_>) = l.backings.iter().partition(|b| !b.adhesive);
    assert!((plates[0].z1 - plates[0].z0 - 0.225).abs() < 1e-9);
    let tape = glue.iter().find(|g| g.stiffener == 1).unwrap();
    assert!((tape.z1 - tape.z0 - 0.05).abs() < 1e-9);
    assert_eq!(tape.place, l.pose.place_at(Point::mm(21.5, 2.5)).unwrap());
    // The bare contact is where the film isn't: 27 µm lower.
    let bare = l.cells.iter().find(|c| !c.film[0]).unwrap();
    let covered = l.cells.iter().find(|c| c.film[0]).unwrap();
    assert!((covered.z1 - bare.z1 - 0.027).abs() < 1e-9);
    assert!(l
        .cells
        .iter()
        .any(|c| matches!(c.place, Place::Strip { .. })));
}

#[test]
fn a_pose_the_board_cannot_take_says_why() {
    let b = board(SIDE_KEY_LAYOUT, &[]);
    let wrong = PoseRequest::State {
        name: "shut".into(),
    };
    let e = posed_model(&b, &wrong).unwrap_err();
    assert!(e.contains("no fold state `shut`"), "{e}");
    let loose = board(SIDE_KEY_LAYOUT, &[("    folding = { fixed = J1 }\n", "")]);
    assert!(posed_model(&loose, &PoseRequest::Flat).is_ok());
    let e = posed_model(&loose, &PoseRequest::Folded).unwrap_err();
    assert!(e.contains("stays still"), "{e}");
}
