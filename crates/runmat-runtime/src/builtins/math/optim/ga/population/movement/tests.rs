use super::*;
#[test]
fn simultaneous_cycles_and_fanout_preserve_source_generation() {
    futures::executor::block_on(async {
        let mut cooperation = ScalarCooperation::for_builtin(super::super::super::IDENTITY, None);
        let mut population = common::population::Population::new(
            POLICY,
            runmat_value::Tensor::new(
                vec![10., 20., 30., 40., 50., 100., 200., 300., 400., 500.],
                vec![5, 2],
            )
            .unwrap(),
            5,
            2,
        )
        .unwrap();
        let old = population.value(); // Real retained predecessor exercises normal COW.
        let schedule = Schedule::new(
            5,
            &[
                Copy {
                    source: 1,
                    target: 0,
                },
                Copy {
                    source: 0,
                    target: 1,
                },
                Copy {
                    source: 0,
                    target: 2,
                },
                Copy {
                    source: 2,
                    target: 3,
                },
            ],
            &mut cooperation,
        )
        .await
        .unwrap();
        schedule
            .apply(&mut population, &mut cooperation)
            .await
            .unwrap();
        assert_eq!(
            population.positions.as_f64_slice().unwrap(),
            [20., 10., 10., 30., 50., 200., 100., 100., 300., 500.]
        );
        let runmat_value::Value::Tensor(old) = old else {
            panic!("numeric predecessor")
        };
        assert_eq!(
            old.as_f64_slice().unwrap(),
            [10., 20., 30., 40., 50., 100., 200., 300., 400., 500.]
        );
        assert!(Schedule::new(
            5,
            &[
                Copy {
                    source: 1,
                    target: 0
                },
                Copy {
                    source: 2,
                    target: 0
                }
            ],
            &mut cooperation
        )
        .await
        .is_err());
    });
}
