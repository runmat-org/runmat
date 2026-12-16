use super::*;
use crate::builtins::common::test_support;
use futures::executor::block_on;

#[test]
fn device_constants_preserve_every_numeric_component_class() {
    test_support::with_test_provider(|provider| {
        for element in [
            NumericElementType::F32,
            NumericElementType::F64,
            NumericElementType::I8,
            NumericElementType::I16,
            NumericElementType::I32,
            NumericElementType::I64,
            NumericElementType::U8,
            NumericElementType::U16,
            NumericElementType::U32,
            NumericElementType::U64,
        ] {
            for storage in [GpuTensorStorage::Real, GpuTensorStorage::ComplexInterleaved] {
                let host = numeric_constant(element, storage, &[1, 1], 1, Constant::One).unwrap();
                let input = provider.upload_numeric(&host.as_view()).unwrap();
                for constant in [Constant::Zero, Constant::One] {
                    let Value::GpuTensor(output) = like(&input, &[2, 3], constant).unwrap() else {
                        panic!("resident constant")
                    };
                    assert!(!output.shares_allocation_with(&input));
                    assert_eq!(output.physical().element_type(), element);
                    assert_eq!(output.physical().storage(), storage);
                    let actual = block_on(provider.download_numeric(&output)).unwrap();
                    let expected =
                        numeric_constant(element, storage, &[2, 3], 6, constant).unwrap();
                    assert_eq!(actual, expected);
                }
                assert_eq!(block_on(provider.download_numeric(&input)).unwrap(), host);
            }
        }
    });
}

#[test]
fn logical_constants_have_logical_producer_and_preserve_input() {
    test_support::with_test_provider(|provider| {
        let input = provider
            .upload_logical(&HostLogicalTensorView {
                data: &[1],
                shape: &[1, 1],
            })
            .unwrap();
        for constant in [Constant::Zero, Constant::One] {
            let output = like(&input, &[2, 3], constant).unwrap();
            let Value::GpuTensor(handle) = &output else {
                panic!("resident logical")
            };
            assert!(handle.view().is_logical());
            assert!(!handle.shares_allocation_with(&input));
            let host = test_support::gather(output).unwrap();
            assert_eq!(
                host.materialize_f64(),
                vec![f64::from(u8::from(constant.bit())); 6]
            );
        }
        assert_eq!(
            test_support::gather(Value::GpuTensor(input))
                .unwrap()
                .materialize_f64(),
            vec![1.0]
        );
    });
}

#[test]
fn zero_extents_precede_overflow_and_complex_components_are_checked() {
    assert_eq!(count(&[usize::MAX, 2, 0]).unwrap(), 0);
    assert!(count(&[usize::MAX, 2]).is_err());
    assert!(numeric_constant(
        NumericElementType::F64,
        GpuTensorStorage::ComplexInterleaved,
        &[usize::MAX],
        usize::MAX,
        Constant::One
    )
    .is_err());
}
