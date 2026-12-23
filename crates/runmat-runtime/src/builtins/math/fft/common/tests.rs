use super::*;
use crate::builtins::common::test_support;
use futures::executor::block_on;
use runmat_value::IntegerStorage;

#[test]
fn fft_gpu_handle_identity_uses_physical_lease_not_view() {
    use runmat_accelerate_api::{test_support::TestAllocationOwner, NumericElementType};
    let owner = TestAllocationOwner::new();
    let left = owner
        .allocate_zeroed(vec![2], NumericElementType::F64, GpuTensorStorage::Real)
        .unwrap()
        .handle;
    let same = left.clone();
    let view = left
        .with_view(left.view().clone().with_shape(vec![1, 2]))
        .unwrap();
    let independent = owner
        .allocate_zeroed(vec![2], NumericElementType::F64, GpuTensorStorage::Real)
        .unwrap()
        .handle;
    assert!(same_gpu_handle(&left, &same));
    assert!(same_gpu_handle(&left, &view));
    assert_ne!(left.view_identity(), view.view_identity());
    assert!(!same_gpu_handle(&left, &independent));
}

#[test]
fn fft_snapshot_restore_preserves_immutable_logical_view() {
    use runmat_accelerate_api::{
        test_support::TestAllocationOwner, GpuHandleProvenance, ProviderPrecision,
    };
    let owner = TestAllocationOwner::new();
    let allocation = owner
        .allocate_logical_zeroed(vec![2, 1], ProviderPrecision::F32)
        .unwrap();
    let handle = allocation
        .handle
        .with_provenance(GpuHandleProvenance::Explicit)
        .unwrap();
    let snapshot = gpu_metadata_snapshot(&handle);
    let identity = handle.view_identity();
    restore_gpu_metadata(&handle, snapshot);
    assert_eq!(handle.view_identity(), identity);
    assert_eq!(gpu_metadata_snapshot(&handle), snapshot);
    assert!(runmat_accelerate_api::handle_is_logical(&handle));
    assert!(runmat_accelerate_api::handle_is_explicit(&handle));
    assert_eq!(allocation.probe.retirements(), 0);
}

#[test]
fn fft_provider_unsupported_classifier_is_exact() {
    use runmat_accelerate_api::{unsupported_provider_operation, ProviderExecutionError};
    assert!(ProviderExecutionError::from(unsupported_provider_operation(
        "ifft_dim not supported by provider"
    ))
    .is_unsupported());
    assert!(ProviderExecutionError::from(
        unsupported_provider_operation("ifft_dim not supported by provider")
            .context("provider context")
    )
    .is_unsupported());
    assert!(
        !ProviderExecutionError::from(anyhow::anyhow!("ifft_dim not supported by provider"))
            .is_unsupported()
    );
    assert!(
        !ProviderExecutionError::from(anyhow::anyhow!("ifft_dim failed on provider"))
            .is_unsupported()
    );
}

#[test]
fn fft_gather_downloads_integer_storage_exactly_without_clearing_source_residency() {
    test_support::with_test_provider(|provider| {
        let tensor = Tensor::new_integer(IntegerStorage::I32(vec![1, -2, 3]), vec![1, 3]).unwrap();
        let handle = gpu_helpers::upload_tensor(provider, &tensor).expect("upload integer");
        let gathered =
            block_on(gather_gpu_complex_tensor(&handle, "ifft")).expect("exact integer download");
        assert_eq!(
            gathered.materialize_f64(),
            vec![(1.0, 0.0), (-2.0, 0.0), (3.0, 0.0)]
        );
        assert!(runmat_accelerate_api::provider_for_handle(&handle).is_some());
        assert_eq!(
            runmat_accelerate_api::handle_integer_type(&handle),
            Some(IntegerElementType::I32)
        );
        handle.release().expect("release integer source");
    });
}

#[test]
fn fft_gather_rejects_resident_wide_integer_before_materialization() {
    test_support::with_test_provider(|provider| {
        let tensor =
            Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1])
                .unwrap();
        let handle = gpu_helpers::upload_tensor(provider, &tensor).expect("upload integer");
        let error = block_on(gather_gpu_complex_tensor(&handle, "ifft"))
            .expect_err("wide resident integer must not materialize through f64");
        assert!(error.message().contains("exact provider transform"));
        assert_eq!(error.gpu_gather_retry(), crate::GpuGatherRetry::Never);
        assert_eq!(
            runmat_accelerate_api::handle_integer_type(&handle),
            Some(IntegerElementType::U64)
        );
        handle.release().expect("release wide integer source");
    });
}

#[test]
fn fft_length_preserves_typed_integer_scalar_tensors() {
    #[cfg(target_pointer_width = "64")]
    {
        let exact_value = 9_007_199_254_740_993_u64;
        let exact =
            Tensor::new_integer(IntegerStorage::U64(vec![exact_value]), vec![1, 1]).unwrap();
        assert_eq!(
            parse_length(&Value::Tensor(exact), "fft").unwrap(),
            Some(exact_value as usize)
        );
    }

    let err = parse_length(
        &Value::Tensor(Tensor::new_integer(IntegerStorage::I64(vec![-1]), vec![1, 1]).unwrap()),
        "fft",
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("non-negative"), "unexpected error: {err}");
}

#[test]
fn fft_single_inputs_preserve_native_complex_single_storage() {
    let input = Tensor::from_f32(vec![0.1, -2.0], vec![1, 2]).unwrap();
    let complex = tensor_to_complex_tensor(input, "fft").expect("complex input");
    assert_eq!(
        complex.as_f32_slice().map(|values| values
            .iter()
            .copied()
            .map(<(f32, f32)>::from)
            .collect::<Vec<_>>()),
        Some(vec![(0.1_f32, 0.0), (-2.0_f32, 0.0)])
    );
    let transformed =
        transform_complex_tensor(complex, None, None, TransformDirection::Forward, "fft")
            .expect("single FFT");
    assert_eq!(transformed.numeric_dtype(), NumericDType::F32);
    assert!(transformed.as_f32_slice().is_some());

    let length = Tensor::from_f32(vec![4.0], vec![1, 1]).unwrap();
    assert_eq!(
        parse_length(&Value::Tensor(length), "fft").unwrap(),
        Some(4)
    );
}

#[test]
fn fft_2d_lengths_preserve_typed_integer_size_vectors() {
    #[cfg(target_pointer_width = "64")]
    {
        let exact = 9_007_199_254_740_993_u64;
        let sizes = Tensor::new_integer(IntegerStorage::U64(vec![1, exact]), vec![1, 2]).unwrap();

        assert_eq!(
            parse_2d_lengths_from_tensor(&sizes, "fft2").unwrap(),
            (Some(1), Some(exact as usize))
        );
    }

    let negative = Tensor::new_integer(IntegerStorage::I16(vec![4, -1]), vec![1, 2]).unwrap();
    let err = parse_2d_lengths_from_tensor(&negative, "fft2")
        .unwrap_err()
        .to_string();
    assert!(err.contains("non-negative"), "unexpected error: {err}");
}

#[test]
#[cfg(target_pointer_width = "64")]
fn nd_sizes_preserve_typed_integer_values_and_bounds() {
    let sizes = Tensor::new_integer(
        IntegerStorage::U64(vec![1, 9_007_199_254_740_993]),
        vec![1, 2],
    )
    .unwrap();
    assert_eq!(
        parse_nd_sizes_value(&Value::Tensor(sizes), "fftn").unwrap(),
        vec![1, 9_007_199_254_740_993usize]
    );

    let err = parse_nd_sizes_value(&Value::Int(IntValue::I64(-1)), "fftn")
        .unwrap_err()
        .to_string();
    assert!(err.contains("non-negative"), "unexpected error: {err}");

    let boundary = if usize::BITS == 64 {
        usize::MAX as f64
    } else {
        (usize::MAX as f64) + 1.0
    };
    let err = parse_nd_sizes_value(&Value::Num(boundary), "fftn")
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("maximum supported size"),
        "unexpected error: {err}"
    );
}

#[test]
#[cfg(target_pointer_width = "32")]
fn nd_sizes_reject_typed_integer_values_outside_platform_range() {
    let sizes = Tensor::new_integer(
        IntegerStorage::U64(vec![1, 9_007_199_254_740_993]),
        vec![1, 2],
    )
    .unwrap();

    let err = parse_nd_sizes_value(&Value::Tensor(sizes), "fftn")
        .expect_err("dimension must fit usize")
        .to_string();
    assert!(err.contains("platform integers"), "unexpected error: {err}");
}

#[test]
fn shift_dims_preserve_typed_integer_vectors_without_rank_extension() {
    #[cfg(target_pointer_width = "64")]
    {
        let exact_dim = 9_007_199_254_740_993_u64;
        let dims =
            Tensor::new_integer(IntegerStorage::U64(vec![1, exact_dim]), vec![1, 2]).unwrap();
        assert_eq!(
            compute_shift_dims(&[2, 2], Some(&Value::Tensor(dims)), "fftshift").unwrap(),
            vec![0, exact_dim as usize - 1]
        );

        let plan = build_shift_plan(&[2, 2], &[exact_dim as usize - 1], ShiftKind::Fft);
        assert_eq!(plan.ext_shape, vec![2, 2]);
        assert_eq!(plan.positive, vec![0, 0]);
        assert_eq!(
            apply_shift(
                "fftshift",
                &[1.0, 2.0, 3.0, 4.0],
                &plan.ext_shape,
                &plan.positive
            )
            .unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
    }
}
