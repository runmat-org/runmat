//! Folding from flat to a pose as a check follows it.

use super::*;
use runmat_circuit::board3d::{folded_solid, posed_model, FoldMotion};
use runmat_circuit::flex::pose::{Place, PoseRequest};

fn step(done: usize, part: f64, to: Option<&str>) -> PoseRequest {
    PoseRequest::Step {
        done,
        part,
        to: to.map(str::to_owned),
    }
}

#[test]
fn the_steps_run_from_flat_to_the_pose_and_back() {
    let b = board(RIGID_FLEX_LAYOUT, &[]);
    let model = |r: &PoseRequest| serde_json::to_string(&posed_model(&b, r)).unwrap();
    let flat = model(&PoseRequest::Flat);
    // `half` turns only the first bend, to 45°.
    let half = PoseRequest::named(&b, "half");
    assert_ne!(model(&step(1, 0.0, Some("half"))), flat);
    assert_eq!(model(&step(2, 0.0, None)), model(&PoseRequest::Folded));
    assert_eq!(model(&step(2, 0.0, Some("half"))), model(&half));
    // Played back to the start, it is the flat board again.
    assert_eq!(model(&step(0, 0.0, None)), flat);
    assert_eq!(model(&step(0, 0.0, Some("half"))), flat);
}

#[test]
fn a_motion_moves_the_rigid_parts_and_makes_the_bent_ones_again() {
    let b = board(RIGID_FLEX_LAYOUT, &[]);
    let flex = FlexModel::of(&b);
    let motion = FoldMotion::of(&b, &flex, "installed").unwrap();
    let turns: Vec<_> = motion.turns.iter().map(|t| t.bends.clone()).collect();
    assert_eq!(
        turns,
        [
            vec![("first".to_owned(), 90.0)],
            vec![("second".to_owned(), -90.0)]
        ]
    );
    let u1 = flex.folds.island_at(Point::mm(60.0, 10.0)).unwrap();
    let j1 = flex.folds.island_at(Point::mm(5.0, 10.0)).unwrap();
    assert_eq!(motion.still(), Some(j1));
    assert_eq!(motion.name(Place::Island(j1)), "J1");
    assert_eq!(motion.name(Place::Island(u1)), "P1 and U1");

    // The pieces of any moment hold the volume the flat board has.
    let volume = |at: f64| {
        let f = motion.frame(at).unwrap();
        let rigid: f64 = motion.rigid().iter().map(|p| p.volume()).sum();
        rigid + f.bent.iter().map(|p| p.volume()).sum::<f64>()
    };
    let whole: f64 = folded_solid(&b, &PoseRequest::Flat)
        .unwrap()
        .iter()
        .map(|p| p.volume())
        .sum();
    for at in [0.0, 0.3, 1.0, 1.5, 2.0] {
        assert!((volume(at) - whole).abs() < 1e-6 * whole, "at {at}");
    }
    // Upright after the first step; level and lifted after the second.
    let along = |at: f64| {
        let (r, _) = motion.frame(at).unwrap().islands[u1];
        [r[0][0], r[1][0], r[2][0]]
    };
    let near = |a: [f64; 3], b: [f64; 3]| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-9);
    assert!(near(along(0.0), [1.0, 0.0, 0.0]));
    assert!(near(along(1.0), [0.0, 0.0, 1.0]));
    assert!(near(along(2.0), [1.0, 0.0, 0.0]));
    assert!(FoldMotion::of(&b, &flex, "flat").is_err());
}
