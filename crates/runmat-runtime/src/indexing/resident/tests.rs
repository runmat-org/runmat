use super::*;
use runmat_accelerate_api::{GpuTensorStorage, HostNumericDataView, HostNumericTensorView};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn logical_restore_preserves_low_rank_shape_and_owner() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        for shape in [Vec::new(), vec![2]] {
            let count = shape.iter().product::<usize>();
            let input = runmat_accelerate_api::upload_logical_protecting(
                provider,
                &runmat_accelerate_api::HostLogicalTensorView {
                    data: &vec![0; count],
                    shape: &shape,
                },
                &[],
            )
            .expect("logical input");
            let host = runmat_value::Tensor::new(vec![1.0; count], shape.clone()).unwrap();
            let runmat_value::Value::GpuTensor(output) =
                restore_in_context(None, &input, runmat_value::Value::Tensor(host), &[]).unwrap()
            else {
                panic!("resident logical output expected")
            };
            assert_eq!(output.shape(), shape.as_slice());
            assert!(runmat_accelerate_api::handle_is_logical(&output));
            assert!(!output.shares_allocation_with(&input));
            assert!(runmat_accelerate_api::same_provider_instance(
                owner(&output).unwrap(),
                owner(&input).unwrap(),
            ));
            let gathered = futures::executor::block_on(gather_in_context(None, &output)).unwrap();
            let runmat_value::Value::LogicalArray(gathered) = gathered else {
                panic!("logical host output expected")
            };
            assert_eq!(gathered.shape, shape);
            assert_eq!(gathered.data.as_slice(), vec![1; count]);
        }
    });
}

#[test]
fn scalar_assignment_preserves_single_and_paired_integer_payloads() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let single = runmat_accelerate_api::upload_numeric_protecting(
            provider,
            &HostNumericTensorView {
                data: HostNumericDataView::F32(&[1.0, 2.0]),
                shape: &[1, 2],
                storage: GpuTensorStorage::Real,
            },
            &[],
        )
        .unwrap();
        let output = futures::executor::block_on(crate::indexing::write_linear::assign_gpu_scalar(
            &single,
            &[1],
            &runmat_value::Value::Num(7.0),
            false,
        ))
        .unwrap();
        let runmat_value::Value::GpuTensor(output) = output else {
            panic!("resident");
        };
        assert_eq!(
            output.physical().element_type(),
            single.physical().element_type()
        );
        let actual = futures::executor::block_on(provider.download_numeric(&output)).unwrap();
        assert_eq!(
            actual.data,
            runmat_accelerate_api::HostNumericDataOwned::F32(vec![7.0, 2.0])
        );
        assert!(!output.shares_allocation_with(&single));
        let original = futures::executor::block_on(provider.download_numeric(&single)).unwrap();
        assert_eq!(
            original.data,
            runmat_accelerate_api::HostNumericDataOwned::F32(vec![1.0, 2.0])
        );

        let complex = runmat_accelerate_api::upload_numeric_protecting(
            provider,
            &HostNumericTensorView {
                data: HostNumericDataView::U64(&[u64::MAX, 9_007_199_254_740_993, 4, 5]),
                shape: &[1, 2],
                storage: GpuTensorStorage::ComplexInterleaved,
            },
            &[],
        )
        .unwrap();
        let output = futures::executor::block_on(crate::indexing::write_linear::assign_gpu_scalar(
            &complex,
            &[2],
            &runmat_value::Value::Int(runmat_value::IntValue::U64(7)),
            false,
        ))
        .unwrap();
        let runmat_value::Value::GpuTensor(output) = output else {
            panic!("resident complex");
        };
        let actual = futures::executor::block_on(provider.download_numeric(&output)).unwrap();
        assert_eq!(actual.storage, GpuTensorStorage::ComplexInterleaved);
        assert_eq!(
            actual.data,
            runmat_accelerate_api::HostNumericDataOwned::U64(vec![
                u64::MAX,
                9_007_199_254_740_993,
                7,
                0
            ])
        );
    });
}
#[test]
fn empty_reads_preserve_single_complex_and_logical_producer_classes() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        for storage in [GpuTensorStorage::Real, GpuTensorStorage::ComplexInterleaved] {
            let data = if storage == GpuTensorStorage::Real {
                &[3.0_f32][..]
            } else {
                &[3.0_f32, 4.0][..]
            };
            let input = runmat_accelerate_api::upload_numeric_protecting(
                provider,
                &HostNumericTensorView {
                    data: HostNumericDataView::F32(data),
                    shape: &[1, 1],
                    storage,
                },
                &[],
            )
            .unwrap();
            let runmat_value::Value::GpuTensor(output) =
                empty_read_in_context(None, &input, &[1, 0]).unwrap()
            else {
                panic!("resident result");
            };
            assert_eq!(output.shape(), &[1, 0]);
            assert_eq!(
                output.physical().element_type(),
                input.physical().element_type()
            );
            assert_eq!(runmat_accelerate_api::handle_storage(&output), storage);
            assert!(!output.shares_allocation_with(&input));
        }
        let input = provider
            .upload_logical(&runmat_accelerate_api::HostLogicalTensorView {
                data: &[1],
                shape: &[1, 1],
            })
            .unwrap();
        let runmat_value::Value::GpuTensor(output) =
            empty_read_in_context(None, &input, &[0, 1]).unwrap()
        else {
            panic!("resident logical");
        };
        assert!(runmat_accelerate_api::handle_is_logical(&output));
        assert_eq!(output.shape(), &[0, 1]);
        assert!(!output.shares_allocation_with(&input));
    });
}
