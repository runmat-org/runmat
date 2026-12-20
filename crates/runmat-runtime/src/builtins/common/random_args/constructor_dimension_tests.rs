use super::*;
use futures::executor::block_on;
use runmat_value::{IntegerStorage, Tensor};

#[test]
fn constructor_validation_releases_rejected_output_through_its_actual_owner() {
    use runmat_accelerate_api::{AccelProvider, GpuTensorStorage, ProviderPrecision};
    crate::builtins::common::test_support::with_rejecting_native_result_provider(|provider| {
        // This fixture deliberately returns an allocation owned by another provider.
        let dummy = provider
            .upload(&runmat_accelerate_api::HostTensorView {
                data: &[1.0],
                shape: &[1, 1],
            })
            .unwrap();
        let output = provider
            .cross(&dummy, &dummy, None)
            .expect("foreign-owner result");
        assert_ne!(output.device_id(), provider.device_id());
        let retained = output.clone();
        let physical = output.allocation_lease().downgrade();
        let before = provider.free_count();
        let error = validate_constructor_gpu_output(
            "constructor",
            provider,
            output,
            &[1, 1],
            GpuTensorStorage::ComplexInterleaved,
            Some(ProviderPrecision::F64),
            None,
            false,
        )
        .expect_err("wrong owner must not be adopted");
        assert!(error.contains("invalid constructor result"));
        assert_eq!(provider.free_count(), before);
        retained.allocation_lease().validate_live().unwrap();
        drop(retained);
        assert!(physical.acquire().is_none());
        assert_eq!(provider.free_count(), before + 1);
        assert!(block_on(provider.download(&dummy)).is_ok());
    });
}

#[test]
fn constructor_validation_preserves_borrowed_prototype_and_its_metadata() {
    use runmat_accelerate_api::{GpuTensorStorage, ProviderPrecision};
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let tensor = Tensor::new(vec![1.0, 2.0], vec![1, 2]).expect("tensor");
        let prototype = crate::builtins::common::gpu_helpers::upload_tensor(provider, &tensor)
            .expect("prototype");
        let original_class = runmat_accelerate_api::handle_class_identity(&prototype);
        let original_logical = runmat_accelerate_api::handle_is_logical(&prototype);
        for (expected_shape, expected_logical) in [
            (&[1, 2][..], false),
            (&[1, 2][..], true),
            (&[2, 1][..], false),
        ] {
            let error = validate_constructor_gpu_output_protecting(
                "constructor",
                provider,
                prototype.clone(),
                expected_shape,
                GpuTensorStorage::Real,
                Some(ProviderPrecision::F64),
                None,
                expected_logical,
                &[&prototype],
            )
            .expect_err("borrowed alias must not be adopted or freed");
            assert!(error.contains("invalid constructor result"));
            assert_eq!(
                runmat_accelerate_api::handle_class_identity(&prototype),
                original_class
            );
            assert_eq!(
                runmat_accelerate_api::handle_is_logical(&prototype),
                original_logical
            );
            assert_eq!(
                block_on(provider.download(&prototype))
                    .expect("prototype remains live")
                    .data,
                vec![1.0, 2.0]
            );
        }
        drop(prototype);
    });
}

#[test]
fn exact_integer_size_vectors_cover_every_integer_class() {
    let storages = [
        IntegerStorage::I8(vec![2, 3]),
        IntegerStorage::I16(vec![2, 3]),
        IntegerStorage::I32(vec![2, 3]),
        IntegerStorage::I64(vec![2, 3]),
        IntegerStorage::U8(vec![2, 3]),
        IntegerStorage::U16(vec![2, 3]),
        IntegerStorage::U32(vec![2, 3]),
        IntegerStorage::U64(vec![2, 3]),
    ];
    for storage in storages {
        let tensor = Tensor::new_integer(storage, vec![1, 2]).expect("size vector");
        let parsed = block_on(extract_constructor_dimensions(
            &Value::Tensor(tensor),
            "constructor",
        ))
        .expect("parse")
        .expect("dimensions");
        assert_eq!(parsed.values, vec![2, 3]);
        assert!(!parsed.is_column_vector);
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn constructor_dimensions_preserve_scalar_and_rank_one_shapes() {
    for (shape, values) in [(vec![], vec![3.0]), (vec![2], vec![2.0, 3.0])] {
        let value = Value::Tensor(Tensor::new(values.clone(), shape.clone()).unwrap());
        let parsed = block_on(extract_constructor_dimensions(&value, "constructor"))
            .unwrap()
            .unwrap();
        assert_eq!(
            parsed.values,
            values.iter().map(|v| *v as usize).collect::<Vec<_>>()
        );
        assert!(!parsed.is_column_vector);
        assert_eq!(shape_from_value(&value, "constructor").unwrap(), shape);
    }
}

#[test]
fn signed_negative_sizes_clamp_and_column_vectors_are_identified() {
    let negative = Value::Int(IntValue::I64(-7));
    let parsed = block_on(extract_constructor_dimensions(&negative, "constructor"))
        .expect("parse")
        .expect("dimensions");
    assert_eq!(parsed.values, vec![0]);

    let column = Tensor::new_integer(IntegerStorage::U64(vec![2, 3]), vec![2, 1])
        .expect("column size vector");
    let parsed = block_on(extract_constructor_dimensions(
        &Value::Tensor(column),
        "constructor",
    ))
    .expect("parse")
    .expect("dimensions");
    assert!(parsed.is_column_vector);
}

#[test]
fn constructor_shapes_drop_only_trailing_singletons_beyond_dimension_two() {
    assert_eq!(normalize_constructor_shape(vec![3]), vec![3, 3]);
    assert_eq!(normalize_constructor_shape(vec![3, 1, 1, 1]), vec![3, 1]);
    assert_eq!(normalize_constructor_shape(vec![3, 1, 2, 1]), vec![3, 1, 2]);
    assert_eq!(normalize_constructor_shape(Vec::new()), vec![0, 0]);
}

#[test]
fn constructor_validation_never_relabels_physical_double_as_single() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let tensor = Tensor::new(vec![1.0, 2.0], vec![1, 2]).expect("tensor");
        let handle =
            crate::builtins::common::gpu_helpers::upload_tensor(provider, &tensor).expect("upload");
        let error = validate_constructor_gpu_output(
            "constructor",
            provider,
            handle,
            &[1, 2],
            runmat_accelerate_api::GpuTensorStorage::Real,
            Some(runmat_accelerate_api::ProviderPrecision::F32),
            None,
            false,
        )
        .expect_err("physical double output cannot satisfy single precision");
        assert!(error.contains("invalid constructor result"));
    });
}

#[test]
fn constructor_validation_ignores_stale_floating_side_metadata_on_integer_output() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let values = [1_i32, 2_i32];
        let handle = provider
            .upload_integer(&runmat_accelerate_api::HostIntegerTensorView {
                data: runmat_accelerate_api::HostIntegerDataView::I32(&values),
                shape: &[1, 2],
            })
            .expect("integer upload");
        let output = validate_constructor_gpu_output(
            "constructor",
            provider,
            handle,
            &[1, 2],
            runmat_accelerate_api::GpuTensorStorage::Real,
            None,
            Some(runmat_accelerate_api::IntegerElementType::I32),
            false,
        )
        .expect("durable integer descriptor must override stale side metadata");
        assert_eq!(
            output.descriptor().element_type,
            Some(runmat_accelerate_api::NumericElementType::I32)
        );
    });
}
