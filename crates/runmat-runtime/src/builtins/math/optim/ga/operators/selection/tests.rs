use super::*;
#[test]
fn stochastic_and_deterministic_parent_counts_are_distinct() {
    futures::executor::block_on(async {
        let mut cooperation = ScalarCooperation::for_builtin(super::super::super::IDENTITY, None);
        let draws = [0., 0.25, 0.5, f64::from_bits(1.0f64.to_bits() - 1)];
        assert_eq!(
            roulette(&[0., 2., 0., 2., 0.], &draws, &mut cooperation)
                .await
                .unwrap(),
            [1, 1, 3, 3]
        );
        assert_eq!(
            uniform(4, &draws, &mut cooperation).await.unwrap(),
            [0, 1, 2, 3]
        );
        let remainder = Remainder::prepare(&[2.25, 0.75, 1.], 4, &mut cooperation)
            .await
            .unwrap();
        assert_eq!(remainder.remaining(), 1);
        assert_eq!(
            remainder.finish(&[0.5], &mut cooperation).await.unwrap(),
            [0, 0, 2, 1]
        );
        let deterministic = Remainder::prepare(&[0., 2., 1.], 3, &mut cooperation)
            .await
            .unwrap();
        assert_eq!(deterministic.remaining(), 0);
        assert_eq!(
            deterministic.finish(&[], &mut cooperation).await.unwrap(),
            [1, 1, 2]
        );
    });
}
