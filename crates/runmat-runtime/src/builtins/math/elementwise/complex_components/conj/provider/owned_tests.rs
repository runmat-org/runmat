use super::*;

#[test]
fn complex_conjugation_requires_fresh_physical_output_but_real_identity_may_alias() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let real = runmat_value::Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap();
        let real = gpu_helpers::upload_tensor(provider, &real).unwrap();
        assert!(valid_output(&real, &real, provider));
        let complex =
            runmat_value::ComplexTensor::new(vec![(1.0, 2.0), (3.0, -4.0)], vec![1, 2]).unwrap();
        let source = gpu_helpers::upload_complex_tensor(provider, &complex).unwrap();
        let alias = source.with_view(source.view().clone()).unwrap();
        assert_ne!(alias.view_identity(), source.view_identity());
        assert!(!valid_output(&alias, &source, provider));
        let output = gpu_helpers::upload_complex_tensor(provider, &complex).unwrap();
        assert!(valid_output(&output, &source, provider));
        drop(alias);
        source.allocation_lease().validate_live().unwrap();
    });
}
