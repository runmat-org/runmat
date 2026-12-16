use super::{
    build_component_selectors, build_component_selectors_with_context, build_scalar_selectors,
    build_slice_selectors, indices_from_value_linear, selector_from_value_dim, SliceSelector,
};
use runmat_value::{IntValue, IntegerStorage, LogicalArray, Tensor, Value};

#[test]
fn selector_from_value_dim_rejects_fractional_numeric_indices() {
    let err =
        futures::executor::block_on(selector_from_value_dim(&Value::Num(2.5), 8)).unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:UnsupportedIndexType"));
}

#[test]
fn linear_indices_reject_fractional_tensor_indices() {
    let value =
        Value::Tensor(Tensor::new(vec![1.0, 2.5], vec![1, 2]).expect("fractional index tensor"));
    let err = futures::executor::block_on(indices_from_value_linear(&value, 8)).unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:UnsupportedIndexType"));
}

#[test]
fn linear_logical_indices_accept_prefix_masks_and_false_overhang() {
    let shorter = Value::LogicalArray(
        LogicalArray::new(vec![0, 1, 1], vec![1, 3]).expect("short logical mask"),
    );
    let indices = futures::executor::block_on(indices_from_value_linear(&shorter, 5))
        .expect("short linear logical mask");
    assert_eq!(indices, vec![2, 3]);

    let false_overhang = Value::LogicalArray(
        LogicalArray::new(vec![1, 0, 0, 0, 0, 0], vec![1, 6]).expect("long logical mask"),
    );
    let indices = futures::executor::block_on(indices_from_value_linear(&false_overhang, 5))
        .expect("false logical overhang");
    assert_eq!(indices, vec![1]);
}

#[test]
fn linear_logical_indices_reject_true_positions_beyond_target() {
    let value =
        Value::LogicalArray(LogicalArray::new(vec![0, 0, 0, 1], vec![1, 4]).expect("logical mask"));
    let error = futures::executor::block_on(indices_from_value_linear(&value, 3))
        .expect_err("true logical overhang must reject");
    assert_eq!(error.identifier(), Some("RunMat:IndexOutOfBounds"));
}

#[test]
fn linear_logical_assignment_routes_share_original_extent_bounds() {
    for (bits, accepted) in [
        (vec![0, 1], true),
        (vec![0, 1, 0, 0, 0], true),
        (vec![0, 0, 0, 1], false),
    ] {
        let mask =
            Value::LogicalArray(LogicalArray::new(bits.clone(), vec![1, bits.len()]).unwrap());
        let numeric = [mask.clone()];
        let host = super::build_assignment_selectors_host(1, 0, 0, &numeric, &[1, 3])
            .map(|selectors| selectors.expect("host selector"));
        let asynchronous = futures::executor::block_on(super::build_assignment_selectors(
            1,
            0,
            0,
            &numeric,
            &[1, 3],
        ));
        let components = [crate::object::indexing::ObjectIndexComponent::Value(mask)];
        let object =
            futures::executor::block_on(build_component_selectors(&components, &[1, 3], true));
        for result in [host, asynchronous, object] {
            if accepted {
                let selectors = result.expect("prefix/false-overhang assignment");
                assert_eq!(selectors[0].iter_indices(3).collect::<Vec<_>>(), vec![2]);
            } else {
                assert_eq!(
                    result.unwrap_err().identifier(),
                    Some("RunMat:IndexOutOfBounds")
                );
            }
        }
    }
    // Scalar logical true cannot grow an empty target either.
    for value in [
        Value::Bool(true),
        Value::LogicalArray(LogicalArray::new(vec![1], vec![1, 1]).unwrap()),
    ] {
        let error = super::build_assignment_selectors_host(1, 0, 0, &[value], &[1, 0]).unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:IndexOutOfBounds"));
    }
}

#[test]
fn per_dimension_logical_indices_still_require_exact_length() {
    let value =
        Value::LogicalArray(LogicalArray::new(vec![1, 0], vec![1, 2]).expect("logical mask"));
    let error = futures::executor::block_on(selector_from_value_dim(&value, 3))
        .expect_err("short per-dimension logical mask must reject");
    assert_eq!(error.identifier(), Some("RunMat:IndexShape"));
}

#[test]
fn build_scalar_selectors_rejects_zero_index() {
    let err = futures::executor::block_on(build_scalar_selectors(&[Value::Num(0.0)]))
        .expect_err("zero cell scalar index should fail");
    assert_eq!(err.identifier(), Some("RunMat:IndexOutOfBounds"));
}

#[test]
fn build_scalar_selectors_rejects_negative_index() {
    let err = futures::executor::block_on(build_scalar_selectors(&[Value::Num(-2.0)]))
        .expect_err("negative cell scalar index should fail");
    assert_eq!(err.identifier(), Some("RunMat:IndexOutOfBounds"));
    let err = futures::executor::block_on(build_scalar_selectors(&[Value::String(
        "not an index".into(),
    )]))
    .expect_err("scalar selector conversion preserves its diagnostic");
    assert_eq!(err.identifier(), Some("RunMat:ScalarIndexRequired"));
}

#[test]
fn uint64_scalar_indices_do_not_clamp_through_i64() {
    let err = futures::executor::block_on(indices_from_value_linear(
        &Value::Int(IntValue::U64(u64::MAX)),
        8,
    ))
    .expect_err("huge uint64 index should be out of bounds");
    assert_eq!(err.identifier(), Some("RunMat:IndexOutOfBounds"));

    let selector =
        futures::executor::block_on(selector_from_value_dim(&Value::Int(IntValue::U64(3)), 8))
            .expect("representable uint64 selector");
    assert!(matches!(selector, SliceSelector::Scalar(3)));
}

#[test]
fn scalar_integer_tensor_indices_use_exact_integer_storage() {
    let exact = (1_u64 << 53) + 1;
    let tensor = Tensor::new_integer(IntegerStorage::U64(vec![exact]), vec![1, 1])
        .expect("scalar uint64 tensor");
    let err = futures::executor::block_on(indices_from_value_linear(&Value::Tensor(tensor), 8))
        .expect_err("huge scalar integer tensor index should be out of bounds");
    assert_eq!(err.identifier(), Some("RunMat:IndexOutOfBounds"));
}

#[test]
fn integer_index_vectors_use_exact_storage() {
    let wide = (1_u64 << 53) + 1;
    let indices = Tensor::new_integer(IntegerStorage::U64(vec![2, wide]), vec![1, 2])
        .expect("uint64 index tensor");

    let error = futures::executor::block_on(indices_from_value_linear(&Value::Tensor(indices), 3))
        .expect_err("wide exact uint64 vector index must not be ignored");
    assert_eq!(error.identifier(), Some("RunMat:IndexOutOfBounds"));

    let signed = Tensor::new_integer(IntegerStorage::I64(vec![1, i64::MIN]), vec![1, 2])
        .expect("int64 index tensor");
    let error = futures::executor::block_on(selector_from_value_dim(&Value::Tensor(signed), 2))
        .expect_err("signed boundary index must remain out of bounds");
    assert_eq!(error.identifier(), Some("RunMat:IndexOutOfBounds"));
}

#[test]
fn integer_index_vector_selectors_preserve_typed_values() {
    let indices = Tensor::new_integer(IntegerStorage::U16(vec![2, 1]), vec![1, 2])
        .expect("uint16 index tensor");

    let selector = futures::executor::block_on(selector_from_value_dim(&Value::Tensor(indices), 2))
        .expect("typed integer vector selector");
    assert!(matches!(selector, SliceSelector::Indices(values) if values == vec![2, 1]));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn numeric_linear_selectors_preserve_exact_low_rank_output_shape() {
    for (shape, values) in [(Vec::new(), vec![2]), (vec![2], vec![2, 1])] {
        let input = Value::Tensor(
            Tensor::new_integer(IntegerStorage::U16(values.clone()), shape.clone()).unwrap(),
        );
        let components = [crate::object::indexing::ObjectIndexComponent::Value(
            input.clone(),
        )];
        let component_selectors =
            futures::executor::block_on(build_component_selectors(&components, &[2, 2], false))
                .unwrap();
        let slice_selectors =
            futures::executor::block_on(build_slice_selectors(1, 0, 0, &[input], &[2, 2])).unwrap();
        for selectors in [component_selectors, slice_selectors] {
            let [SliceSelector::LinearIndices {
                values: indices,
                output_shape,
            }] = selectors.as_slice()
            else {
                panic!("expected numeric linear selector");
            };
            assert_eq!(
                indices,
                &values
                    .iter()
                    .map(|value| usize::from(*value))
                    .collect::<Vec<_>>()
            );
            assert_eq!(output_shape, &shape);
        }
    }
    let components = [
        crate::object::indexing::ObjectIndexComponent::Value(Value::Num(1.0)),
        crate::object::indexing::ObjectIndexComponent::End,
    ];
    let selectors = futures::executor::block_on(build_component_selectors_with_context(
        None,
        &components,
        &[2, 3, 4],
        false,
    ))
    .unwrap();
    assert!(matches!(selectors[1], SliceSelector::Scalar(12)));
    let plan = crate::indexing::plan::build_index_plan(&selectors, 2, &[2, 3, 4]).unwrap();
    assert_eq!(&*plan.indices, &[22]);
    let error = crate::object::indexing::ObjectIndexComponent::End
        .protocol_value()
        .expect_err("unresolved syntax cannot be public protocol text");
    assert_eq!(error.identifier(), Some("RunMat:UnresolvedObjectIndexEnd"));
}

#[test]
fn index_gather_error_maps_to_acceleration_identifier() {
    let err = super::map_index_gather_error("boom");
    assert_eq!(err.identifier(), Some("RunMat:AccelerationOperationFailed"));
    assert!(err.message().contains("index gather"));
    assert!(err.message().contains("boom"));
}

#[test]
fn build_slice_selectors_supports_dims_beyond_mask_width() {
    let numeric: Vec<Value> = (0..31).map(|v| Value::Num((v + 1) as f64)).collect();
    let base_shape = vec![40usize; 33];
    let selectors =
        futures::executor::block_on(build_slice_selectors(33, 0b1, 0b10, &numeric, &base_shape))
            .expect("slice selectors for dims beyond mask width");
    assert_eq!(selectors.len(), 33);
    assert!(matches!(selectors[0], SliceSelector::Colon));
    assert!(matches!(selectors[1], SliceSelector::Scalar(40)));
    assert!(matches!(selectors[32], SliceSelector::Scalar(31)));
}
