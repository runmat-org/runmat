use super::super::mesh::Spacing;
use super::*;
use futures::executor::block_on;
fn cooperation() -> ScalarCooperation {
    ScalarCooperation::for_builtin(
        runmat_builtins::BuiltinCatalogIdentity { name: "fseminf" },
        None,
    )
}
fn grid(spacing: f64) -> Arc<Samples> {
    let n = (1.0 / spacing).round() as usize + 1;
    Arc::new(
        Samples::new(
            (0..n)
                .map(|i| -1.0 - (i as f64 * spacing - 0.5).powi(2))
                .collect(),
            1,
            n,
            Spacing {
                column: spacing,
                row: None,
            },
        )
        .unwrap(),
    )
}
#[test]
fn proposed_mesh_cannot_retarget_trials_or_reuse_stale_optimality_rows() {
    let mut state = State::new(1).unwrap();
    assert!(state.intervals().unwrap().iter().all(|x| x.is_nan()));
    let extents = FiniteExtents {
        inequality: 1,
        equality: 0,
    };
    let first =
        block_on(state.propose(vec![grid(0.25)], extents, &[], 1e-6, &mut cooperation())).unwrap();
    let (old, warm) = state.commit(first).unwrap();
    assert_eq!(warm.values().len(), old.generation().rows.len());
    let initial = block_on(old.evaluate(&[grid(0.25)], &[-2.0], &mut cooperation())).unwrap();
    let proposed = block_on(state.propose(
        vec![grid(0.125)],
        extents,
        warm.values(),
        1e-6,
        &mut cooperation(),
    ))
    .unwrap();
    assert!(state.require_current(&old, &old).is_ok());
    assert_eq!(
        block_on(old.evaluate(&[grid(0.25)], &[-2.0], &mut cooperation())).unwrap(),
        initial
    );
    let (new, _) = state.commit(proposed).unwrap();
    assert!(state.require_current(&old, &old).is_err());
    assert!(state.require_current(&new, &old).is_err());
    assert!(state.require_current(&new, &new).is_ok());
    let resampled = block_on(old.evaluate(&[grid(0.125)], &[-2.0], &mut cooperation())).unwrap();
    for (actual, expected) in resampled.iter().zip(initial) {
        assert!(
            (actual - expected).abs() < 1e-10,
            "sampling changes do not retarget frozen physical rows"
        );
    }
}
