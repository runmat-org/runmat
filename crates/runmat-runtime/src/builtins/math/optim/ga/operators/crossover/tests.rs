use super::*;
#[test]
fn crossover_is_actual_gene_reproduction_and_finite_convex_mixing() {
    futures::executor::block_on(async {
        let mut cooperation = ScalarCooperation::for_builtin(super::super::super::IDENTITY, None);
        let first = [1.0, 2.0, 3.0, 4.0];
        let second = [10.0, 20.0, 30.0, 40.0];
        let result = child(
            Parameters {
                kind: OptimGeneticCrossover::Scattered,
                ratio: &[],
                first_is_better: true,
            },
            &first,
            &second,
            &[0.1, 0.9, 0.1, 0.9],
            &mut cooperation,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(result, [1.0, 20.0, 3.0, 40.0]);
        assert_eq!(interpolate(-1e308, 1e308, 0.5), Some(0.0));
        let result = child(
            Parameters {
                kind: OptimGeneticCrossover::Arithmetic,
                ratio: &[],
                first_is_better: true,
            },
            &first,
            &second,
            &[0.5],
            &mut cooperation,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(result, [5.5, 11.0, 16.5, 22.0]);
    });
}
