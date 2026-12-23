use super::*;
#[test]
fn real_forward_and_both_direction_plans_wrap_without_overwriting_two_neighbours() {
    futures::executor::block_on(async {
        let mut cooperation = ScalarCooperation::for_builtin(super::super::super::IDENTITY, None);
        let layout = Layout::new(&[4, 4, 4], &mut cooperation).await.unwrap();
        let scores = (0..12)
            .map(|value| super::super::super::operators::ranking::Score::Defined(value as f64))
            .collect::<Vec<_>>();
        let order = super::super::super::operators::ranking::order(&scores, &mut cooperation)
            .await
            .unwrap();
        let forward = plan(
            &layout,
            &order,
            0.25,
            OptimGeneticMigration::Forward,
            &mut cooperation,
        )
        .await
        .unwrap();
        assert_eq!(
            forward,
            [
                Copy {
                    source: 8,
                    target: 3
                },
                Copy {
                    source: 0,
                    target: 7
                },
                Copy {
                    source: 4,
                    target: 11
                }
            ]
        );
        let both = plan(
            &layout,
            &order,
            0.25,
            OptimGeneticMigration::Both,
            &mut cooperation,
        )
        .await
        .unwrap();
        assert_eq!(
            both,
            [
                Copy {
                    source: 8,
                    target: 3
                },
                Copy {
                    source: 4,
                    target: 2
                },
                Copy {
                    source: 0,
                    target: 7
                },
                Copy {
                    source: 8,
                    target: 6
                },
                Copy {
                    source: 4,
                    target: 11
                },
                Copy {
                    source: 0,
                    target: 10
                }
            ]
        );
        let full = plan(
            &layout,
            &order,
            1.0,
            OptimGeneticMigration::Both,
            &mut cooperation,
        )
        .await
        .unwrap();
        assert_eq!(full.len(), 12);
        assert!(full
            .chunks(4)
            .all(|rows| rows[0].source / 4 != rows[1].source / 4));
    });
}
