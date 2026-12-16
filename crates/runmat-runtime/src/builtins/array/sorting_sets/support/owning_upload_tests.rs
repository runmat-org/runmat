use super::*;

#[test]
fn set_outputs_are_genuinely_logical_before_adoption() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let output = upload_logical_output(provider, &[1, 0, 1, 0], &[2, 2], "ismember").unwrap();
        let Value::GpuTensor(handle) = &output else {
            panic!("resident logical output")
        };
        assert!(handle.view().is_logical());
        assert_eq!(handle.shape(), &[2, 2]);
        let host = futures::executor::block_on(gpu_helpers::gather_value_async(&output)).unwrap();
        let Value::LogicalArray(array) = host else {
            panic!("logical host class")
        };
        assert_eq!(array.data.as_slice(), &[1, 0, 1, 0]);
        assert_eq!(array.shape, vec![2, 2]);
    });
}
