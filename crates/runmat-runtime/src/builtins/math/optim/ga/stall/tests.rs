use super::*;
#[test]
fn completed_windows_do_not_turn_unknown_values_into_convergence() {
    futures::executor::block_on(async {
        let runtime = crate::user_functions::test_support::exact_fixture_runtime();
        let mut cooperation =
            ScalarCooperation::for_builtin(super::super::IDENTITY, Some(&runtime));
        let mut window = Window::new(2);
        for best in [Some(f64::MAX), Some(-f64::MAX), Some(-f64::MAX)] {
            window.observe(best, &mut cooperation).await.unwrap();
        }
        assert_eq!(window.average(OptimGeneticStall::AverageChange), Some(1.));
        let weighted = window
            .average(OptimGeneticStall::GeometricWeighted)
            .unwrap();
        assert!((weighted - 2. / 3.).abs() < 1e-15);
        assert!(!window.small(OptimGeneticStall::AverageChange, 0.));
        window
            .observe(Some(-f64::MAX), &mut cooperation)
            .await
            .unwrap();
        assert!(window.small(OptimGeneticStall::AverageChange, 0.));
        window.observe(None, &mut cooperation).await.unwrap();
        assert!(!window.small(OptimGeneticStall::AverageChange, 1.));
        window.reset(usize::MAX);
        window.observe(Some(0.), &mut cooperation).await.unwrap();
        assert!(
            window.changes.is_empty(),
            "no limit-sized speculative allocation"
        );
    });
}
