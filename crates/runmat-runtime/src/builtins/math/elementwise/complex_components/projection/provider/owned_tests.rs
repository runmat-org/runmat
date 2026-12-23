use super::*;

#[test]
fn real_identity_may_alias_but_imaginary_zero_result_requires_fresh_allocation() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let tensor = runmat_value::Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap();
        let input = gpu_helpers::upload_tensor(provider, &tensor).unwrap();
        let alias = input.with_view(input.view().clone()).unwrap();
        assert!(valid_output(ProjectionKind::Real, &alias, &input, provider));
        assert!(!valid_output(
            ProjectionKind::Imaginary,
            &alias,
            &input,
            provider
        ));
        let output = gpu_helpers::upload_tensor(provider, &tensor).unwrap();
        assert!(valid_output(
            ProjectionKind::Imaginary,
            &output,
            &input,
            provider
        ));
        drop(alias);
        input.allocation_lease().validate_live().unwrap();
    });
}
