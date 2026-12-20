use super::super::ranking::{order, Score};
use super::*;
#[test]
fn target_ratio_and_equal_score_degeneracy_preserve_nonnegative_parent_counts() {
    futures::executor::block_on(async {
        let runtime = crate::user_functions::test_support::exact_fixture_runtime();
        let mut cooperation =
            ScalarCooperation::for_builtin(super::super::super::IDENTITY, Some(&runtime));
        let ranked = order(
            &[Score::Defined(0.), Score::Defined(1.), Score::Defined(2.)],
            &mut cooperation,
        )
        .await
        .unwrap();
        let values = expectation(&[0., 1., 2.], &ranked, 2., 3, &mut cooperation)
            .await
            .unwrap();
        assert_eq!(values, [2., 1., 0.]);
        let tied = order(
            &[Score::Defined(-f64::MAX), Score::Defined(-f64::MAX)],
            &mut cooperation,
        )
        .await
        .unwrap();
        assert_eq!(
            expectation(&[-f64::MAX, -f64::MAX], &tied, 2., 4, &mut cooperation)
                .await
                .unwrap(),
            [2., 2.]
        );
    });
}
