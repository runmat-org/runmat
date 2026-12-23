use super::*;
#[test]
fn gaussian_uses_recursive_schedule_and_uniform_changes_only_selected_genes() {
    futures::executor::block_on(async {
        let mut cooperation = ScalarCooperation::for_builtin(super::super::super::IDENTITY, None);
        assert_eq!(
            bit_flip(&[0., 1., 0.], 0.5, &[0.1, 0.9, 0.3], &mut cooperation)
                .await
                .unwrap(),
            [1., 1., 1.]
        );
        let mut gaussian = Gaussian::new(&[(0.0, 10.0)], 1.0, 1.0, &mut cooperation)
            .await
            .unwrap();
        assert!(gaussian.advance(1, 4, &mut cooperation).await.unwrap());
        assert!(gaussian.advance(2, 4, &mut cooperation).await.unwrap());
        assert_eq!(
            gaussian
                .child(&[2.0], &[1.0], &mut cooperation)
                .await
                .unwrap()
                .unwrap(),
            [5.75]
        );
        let mutated = uniform(
            &[2.0, 3.0],
            &[(0.0, 10.0), (0.0, 20.0)],
            0.5,
            &[0.1, 0.9, 0.7, 0.4],
            &mut cooperation,
        )
        .await
        .unwrap();
        assert_eq!(mutated, [7.0, 3.0]);
        let power = power(
            &[5.0, 4.0],
            &[(0.0, 10.0), (4.0, 4.0)],
            &[0.9, 0.2, 0.5, 0.7],
            &mut cooperation,
        )
        .await
        .unwrap();
        assert_eq!(power, [3.75, 4.0]);
    });
}
