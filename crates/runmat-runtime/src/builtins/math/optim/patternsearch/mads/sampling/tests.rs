use super::*;
#[tokio::test]
async fn coefficients_keep_exact_wide_integer_range_and_original_seed_replay() {
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    let mut cooperation = ScalarCooperation::for_builtin(
        runmat_builtins::PATTERNSEARCH_CATALOG_ENTRY.identity,
        Some(&runtime),
    );
    for mesh in [1.0, 0.0625, 2f64.powi(-120), f64::from_bits(1)] {
        let level = Level::for_mesh(mesh).unwrap();
        let q = level.integer();
        let mut first = None;
        for _ in 0..2 {
            let mut turn = random::acquire_turn(Some(&runtime), "patternsearch")
                .await
                .unwrap();
            random::set_seed_in_turn(&mut turn, 17).unwrap();
            let value = off_diagonal(&mut turn, level, &mut cooperation)
                .await
                .unwrap();
            assert!(value > -&q && value < q);
            let sign = diagonal(&mut turn, level, &mut cooperation).await.unwrap();
            assert!(sign == q || sign == -&q);
            let actual_pivot = pivot(&mut turn, 7, &mut cooperation).await.unwrap();
            assert!(actual_pivot < 7);
            if let Some(prior) = &first {
                assert_eq!(prior, &(value, sign, actual_pivot));
            } else {
                first = Some((value, sign, actual_pivot));
            }
        }
    }
}
