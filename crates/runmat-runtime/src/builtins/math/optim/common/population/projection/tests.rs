use super::*;
use runmat_builtins::BuiltinCatalogIdentity;
#[test]
fn numeric_projection_preserves_full_backing_and_ordered_rows() {
    futures::executor::block_on(async {
        let policy = super::super::Policy {
            identity: BuiltinCatalogIdentity {
                name: "particleswarm",
            },
            error: &runmat_builtins::PARTICLESWARM_ERROR_INVALID_ARGUMENT,
        };
        let population = Population::new(
            policy,
            Tensor::new(vec![1., 2., 3., 4., 5., 6.], vec![3, 2]).unwrap(),
            3,
            2,
        )
        .unwrap();
        let mut cooperation = ScalarCooperation::for_builtin(policy.identity, None);
        let (full, lease) = population
            .project(&[0, 1, 2], &mut cooperation)
            .await
            .unwrap()
            .into_parts();
        let Value::Tensor(full) = full else {
            panic!("numeric matrix")
        };
        assert!(lease.is_none());
        assert_eq!(
            full.as_f64_slice().unwrap().as_ptr(),
            population.positions.as_f64_slice().unwrap().as_ptr()
        );
        let (subset, _) = population
            .project(&[2, 0], &mut cooperation)
            .await
            .unwrap()
            .into_parts();
        let Value::Tensor(subset) = subset else {
            panic!("numeric subset")
        };
        assert_eq!(subset.shape(), [2, 2]);
        assert_eq!(subset.as_f64_slice().unwrap(), [3., 1., 6., 4.]);
        assert!(population.project(&[3], &mut cooperation).await.is_err());
    });
}
