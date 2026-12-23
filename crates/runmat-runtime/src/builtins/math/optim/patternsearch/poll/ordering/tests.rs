use super::*;
#[tokio::test]
async fn permutation_uses_original_stream_is_reproducible_and_releases_before_callbacks() {
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    let foreign = crate::user_functions::test_support::exact_fixture_runtime();
    let _foreign = foreign.enter();
    let mut cooperation = ScalarCooperation::for_builtin(
        runmat_builtins::PATTERNSEARCH_CATALOG_ENTRY.identity,
        Some(&runtime),
    );
    let mut first = Vec::new();
    for pass in 0..2 {
        let mut turn = random::acquire_turn(Some(&runtime), "patternsearch")
            .await
            .unwrap();
        random::set_seed_in_turn(&mut turn, 42).unwrap();
        drop(turn);
        let order = Order::new(OptimPatternOrder::Random, 600, &mut cooperation)
            .await
            .unwrap();
        let actual: Vec<_> = (0..600).map(|index| order.at(index)).collect();
        let mut sorted = actual.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..600).collect::<Vec<_>>());
        assert_ne!(actual, sorted);
        if pass == 0 {
            first = actual;
        } else {
            assert_eq!(actual, first);
        }
        let turn = random::try_acquire_turn(Some(&runtime), "callback").unwrap();
        drop(turn);
    }
    let mut turn = random::acquire_turn(Some(&runtime), "patternsearch")
        .await
        .unwrap();
    random::set_seed_in_turn(&mut turn, 42).unwrap();
    let before = random::snapshot_in_turn(&mut turn).unwrap();
    drop(turn);
    let order = Order::new(OptimPatternOrder::Consecutive, 600, &mut cooperation)
        .await
        .unwrap();
    assert_eq!(order.at(499), 499);
    let mut turn = random::try_acquire_turn(Some(&runtime), "callback").unwrap();
    let after = random::snapshot_in_turn(&mut turn).unwrap();
    assert_eq!(before, after, "Consecutive must not draw random words");
    drop(turn);
    let mut foreign_turn = random::acquire_turn(Some(&foreign), "foreign snapshot")
        .await
        .unwrap();
    let foreign_before = random::snapshot_in_turn(&mut foreign_turn).unwrap();
    drop(foreign_turn);
    let mut context_free =
        ScalarCooperation::for_builtin(runmat_builtins::PATTERNSEARCH_CATALOG_ENTRY.identity, None);
    Order::new(OptimPatternOrder::Random, 17, &mut context_free)
        .await
        .unwrap();
    let mut foreign_turn = random::acquire_turn(Some(&foreign), "foreign snapshot")
        .await
        .unwrap();
    assert_eq!(
        random::snapshot_in_turn(&mut foreign_turn).unwrap(),
        foreign_before,
        "context-free Pattern must not consume a foreign ambient stream"
    );
}
