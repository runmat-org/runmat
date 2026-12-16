use super::{
    build_assignment_plan, build_expr_index_plan, build_index_plan, build_sparse_assignment_plan,
    checked_selection_cardinality, numeric_linear_output_shape, ExprPlanSpec,
};
use crate::indexing::selectors::{build_slice_selectors, SliceSelector};
use crate::indexing::EndExpr;
use runmat_value::{IntegerStorage, LogicalArray, Tensor, Value};

#[test]
fn numeric_linear_vector_result_uses_source_orientation_only_for_vector_pairs() {
    for (source, selector, count, expected) in [
        (vec![4, 1], vec![1, 2], 2, vec![2, 1]),
        (vec![1, 4], vec![2, 1], 2, vec![1, 2]),
        (vec![4, 1], vec![2, 2], 4, vec![2, 2]),
        (vec![2, 2], vec![1, 2], 2, vec![1, 2]),
        (vec![2, 2], vec![2], 2, vec![2]),
        (vec![0, 1], vec![1, 0], 0, vec![0, 1]),
    ] {
        assert_eq!(
            numeric_linear_output_shape(&source, &selector, count),
            expected
        );
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn expression_numeric_selector_uses_vector_source_orientation() {
    let numeric = [Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![2, 1]), vec![2]).unwrap(),
    )];
    let plan = futures::executor::block_on(build_expr_index_plan(
        ExprPlanSpec {
            dims: 1,
            colon_mask: 0,
            end_mask: 0,
            range_dims: &[],
            range_params: &[],
            range_start_exprs: &[],
            range_step_exprs: &[],
            range_end_exprs: &[],
            numeric: &numeric,
            shape: &[1, 2],
        },
        |_, _| async { Ok(0.0) },
    ))
    .expect("rank-one selector");
    assert_eq!(plan.indices, vec![1, 0]);
    assert_eq!(plan.output_shape, vec![1, 2]);
}

#[test]
fn sparse_assignment_plan_expands_numeric_dimensions_but_keeps_colon_at_old_extent() {
    let selectors = vec![
        SliceSelector::Indices(vec![3, 4].into()),
        SliceSelector::Colon,
    ];
    let plan = build_sparse_assignment_plan(&selectors, 2, &[2, 2])
        .expect("sparse assignment plan should grow rows");
    assert_eq!(plan.base_shape, vec![4, 2]);
    assert_eq!(plan.selection_lengths, vec![2, 2]);
    assert_eq!(plan.indices, vec![2, 3, 6, 7]);
}

#[test]
fn growth_colon_on_an_empty_dimension_takes_the_rhs_extent() {
    use super::{build_indexed_store_plan, IndexedStorePlanMode};
    let plan = |colon_mask: u32, numeric: Vec<Value>, base: &[usize], rhs: &[usize]| {
        futures::executor::block_on(build_indexed_store_plan(
            2,
            colon_mask,
            0,
            &numeric,
            base,
            IndexedStorePlanMode::GrowFrom { rhs_shape: rhs },
        ))
    };
    // y = []; y(:,1) = [1;2;3]
    let grown = plan(0b01, vec![Value::Num(1.0)], &[0, 0], &[3, 1]).unwrap();
    assert_eq!(grown.base_shape, vec![3, 1]);
    assert_eq!(grown.indices, vec![0, 1, 2]);
    // y = []; y(1,:) = [4 5]
    let row = plan(0b10, vec![Value::Num(1.0)], &[0, 0], &[1, 2]).unwrap();
    assert_eq!(row.base_shape, vec![1, 2]);
    // y = []; y(:,2) = [1;2] pads the first column.
    let padded = plan(0b01, vec![Value::Num(2.0)], &[0, 0], &[2, 1]).unwrap();
    assert_eq!(padded.base_shape, vec![2, 2]);
    assert_eq!(padded.indices, vec![2, 3]);
    // y = []; y(:,1) = [1 2 3]: the element count sizes the colon.
    let from_row = plan(0b01, vec![Value::Num(1.0)], &[0, 0], &[1, 3]).unwrap();
    assert_eq!(from_row.base_shape, vec![3, 1]);
    // Scalar RHS: the colon selects one element.
    let scalar = plan(0b01, vec![Value::Num(1.0)], &[0, 0], &[1, 1]).unwrap();
    assert_eq!(scalar.base_shape, vec![1, 1]);
    // zeros(0,3): only the empty dimension grows.
    let wide = plan(0b01, vec![Value::Num(2.0)], &[0, 3], &[2, 1]).unwrap();
    assert_eq!(wide.base_shape, vec![2, 3]);
    assert_eq!(wide.indices, vec![2, 3]);
    // A nonempty colon keeps its extent.
    let kept = plan(0b01, vec![Value::Num(3.0)], &[2, 2], &[2, 1]).unwrap();
    assert_eq!(kept.base_shape, vec![2, 3]);
    // Bounded plans never take the RHS extent.
    let bounded = futures::executor::block_on(build_indexed_store_plan(
        2,
        0b01,
        0,
        &[Value::Num(1.0)],
        &[0, 0],
        IndexedStorePlanMode::Bounded,
    ));
    assert!(bounded.map_or(true, |plan| plan.indices.is_empty()));
}

#[test]
fn fewer_subscripts_collapse_remaining_dimensions() {
    let plan = build_index_plan(
        &[SliceSelector::Scalar(2), SliceSelector::Scalar(4)],
        2,
        &[2, 2, 2],
    )
    .unwrap();
    assert_eq!(plan.indices, vec![7]);
}

#[test]
fn bounded_plan_preserves_selector_geometry_separately_from_result_shape() {
    let shape = [1, 1, 3];
    let scalar = build_index_plan(
        &[
            SliceSelector::Scalar(1),
            SliceSelector::Scalar(1),
            SliceSelector::Scalar(2),
        ],
        3,
        &shape,
    )
    .unwrap();
    assert_eq!(scalar.output_shape, vec![1, 1]);
    assert_eq!(scalar.selection_lengths, vec![1, 1, 1]);
    assert_eq!(scalar.indices, vec![1]);

    let empty = build_index_plan(
        &[
            SliceSelector::Scalar(1),
            SliceSelector::Scalar(1),
            SliceSelector::Indices(Vec::new().into()),
        ],
        3,
        &shape,
    )
    .unwrap();
    assert!(empty.indices.is_empty());
    assert_eq!(empty.selection_lengths, vec![1, 1, 0]);
}

#[test]
fn assignment_plan_grows_linear_and_multidimensional_targets() {
    let linear = build_assignment_plan(&[SliceSelector::Scalar(5)], 1, &[2, 2]).unwrap();
    assert_eq!(linear.indices, vec![4]);
    assert_eq!(linear.base_shape, vec![2, 3]);

    let subscripts = build_assignment_plan(
        &[SliceSelector::Scalar(3), SliceSelector::Scalar(2)],
        2,
        &[2, 2],
    )
    .unwrap();
    assert_eq!(subscripts.indices, vec![5]);
    assert_eq!(subscripts.base_shape, vec![3, 2]);

    let nd_shape = [2, 1, 3];
    let bounded_linear = build_assignment_plan(&[SliceSelector::Scalar(4)], 1, &nd_shape)
        .expect("in-bounds N-D linear assignment");
    assert_eq!(bounded_linear.base_shape, nd_shape.to_vec());
    let growing_linear = build_assignment_plan(&[SliceSelector::Scalar(7)], 1, &nd_shape)
        .expect("N-D linear assignment grows the final axis");
    assert_eq!(growing_linear.base_shape, vec![2, 1, 4]);
    let nd_with_leading_singleton = [1, 2, 3];
    let growing_leading_singleton =
        build_assignment_plan(&[SliceSelector::Scalar(7)], 1, &nd_with_leading_singleton)
            .expect("N-D linear growth retains nonsingleton trailing axes");
    assert_eq!(growing_leading_singleton.base_shape, vec![1, 2, 4]);

    let bounded_nd = build_assignment_plan(
        &[
            SliceSelector::Scalar(1),
            SliceSelector::Scalar(1),
            SliceSelector::Scalar(2),
        ],
        3,
        &nd_shape,
    )
    .expect("in-bounds three-subscript assignment");
    assert_eq!(bounded_nd.base_shape, nd_shape.to_vec());
    let growing_nd = build_assignment_plan(
        &[
            SliceSelector::Scalar(1),
            SliceSelector::Scalar(1),
            SliceSelector::Scalar(4),
        ],
        3,
        &nd_shape,
    )
    .expect("three-subscript assignment grows the third axis");
    assert_eq!(growing_nd.base_shape, vec![2, 1, 4]);

    let collapsed_growth = build_assignment_plan(
        &[SliceSelector::Scalar(2), SliceSelector::Scalar(4)],
        2,
        &nd_shape,
    )
    .expect("fewer subscripts intentionally collapse trailing axes");
    assert_eq!(collapsed_growth.base_shape, vec![2, 4]);
}

#[test]
fn plain_and_expr_linear_range_plans_match() {
    futures::executor::block_on(async {
        let shape = vec![1, 10];
        let numeric = vec![Value::Tensor(
            Tensor::new(vec![2.0, 4.0, 6.0, 8.0], vec![1, 4]).unwrap(),
        )];
        let plain_selectors = build_slice_selectors(1, 0, 0, &numeric, &shape)
            .await
            .unwrap();
        let plain = build_index_plan(&plain_selectors, 1, &shape).unwrap();
        let expr = build_expr_index_plan(
            ExprPlanSpec {
                dims: 1,
                colon_mask: 0,
                end_mask: 0,
                range_dims: &[0],
                range_params: &[(2.0, 2.0)],
                range_start_exprs: &[None],
                range_step_exprs: &[None],
                range_end_exprs: &[EndExpr::Sub(
                    Box::new(EndExpr::End),
                    Box::new(EndExpr::Const(1.0)),
                )],
                numeric: &[],
                shape: &shape,
            },
            |dim_len, expr| {
                let expr = expr.clone();
                async move {
                    Ok(match &expr {
                        EndExpr::End => dim_len as f64,
                        EndExpr::Const(value) => *value,
                        EndExpr::Sub(lhs, rhs) => {
                            let lhs_val = match lhs.as_ref() {
                                EndExpr::End => dim_len as f64,
                                EndExpr::Const(value) => *value,
                                other => panic!("unsupported lhs expr: {other:?}"),
                            };
                            let rhs_val = match rhs.as_ref() {
                                EndExpr::Const(value) => *value,
                                other => panic!("unsupported rhs expr: {other:?}"),
                            };
                            lhs_val - rhs_val
                        }
                        other => panic!("unsupported expr: {other:?}"),
                    })
                }
            },
        )
        .await
        .unwrap();
        assert_eq!(plain.indices, expr.indices);
        assert_eq!(plain.output_shape, expr.output_shape);
        assert_eq!(plain.selection_lengths, expr.selection_lengths);
        assert_eq!(plain.properties.full_row, expr.properties.full_row);
        assert_eq!(plain.properties.full_column, expr.properties.full_column);
    })
}

#[test]
fn expr_integer_index_vectors_use_exact_storage_for_all_classes() {
    macro_rules! assert_indices {
        ($storage:expr) => {{
            let indices =
                Tensor::new_integer($storage, vec![1, 2]).expect("typed integer index tensor");
            let numeric = vec![Value::Tensor(indices)];
            let plan = futures::executor::block_on(build_expr_index_plan(
                ExprPlanSpec {
                    dims: 1,
                    colon_mask: 0,
                    end_mask: 0,
                    range_dims: &[],
                    range_params: &[],
                    range_start_exprs: &[],
                    range_step_exprs: &[],
                    range_end_exprs: &[],
                    numeric: &numeric,
                    shape: &[1, 2],
                },
                |_, _| async { Ok(0.0) },
            ))
            .expect("exact integer vector index plan");
            assert_eq!(plan.indices, vec![0, 1]);
        }};
    }

    assert_indices!(IntegerStorage::I8(vec![1, 2]));
    assert_indices!(IntegerStorage::I16(vec![1, 2]));
    assert_indices!(IntegerStorage::I32(vec![1, 2]));
    assert_indices!(IntegerStorage::I64(vec![1, 2]));
    assert_indices!(IntegerStorage::U8(vec![1, 2]));
    assert_indices!(IntegerStorage::U16(vec![1, 2]));
    assert_indices!(IntegerStorage::U32(vec![1, 2]));
    assert_indices!(IntegerStorage::U64(vec![1, 2]));
}

#[test]
fn expr_integer_index_vectors_reject_wide_values() {
    let indices = Tensor::new_integer(IntegerStorage::U64(vec![1, u64::MAX]), vec![1, 2])
        .expect("typed integer index tensor");
    let numeric = vec![Value::Tensor(indices)];

    let err = futures::executor::block_on(build_expr_index_plan(
        ExprPlanSpec {
            dims: 1,
            colon_mask: 0,
            end_mask: 0,
            range_dims: &[],
            range_params: &[],
            range_start_exprs: &[],
            range_step_exprs: &[],
            range_end_exprs: &[],
            numeric: &numeric,
            shape: &[1, 2],
        },
        |_, _| async { Ok(0.0) },
    ))
    .expect_err("wide exact integer index must not use its float mirror");
    assert_eq!(err.identifier(), Some("RunMat:IndexOutOfBounds"));
}

#[test]
fn plain_and_expr_column_plans_match_properties() {
    futures::executor::block_on(async {
        let shape = vec![3, 4];
        let numeric = vec![Value::Num(3.0)];
        let plain_selectors = build_slice_selectors(2, 1, 0, &numeric, &shape)
            .await
            .unwrap();
        let plain = build_index_plan(&plain_selectors, 2, &shape).unwrap();
        let expr = build_expr_index_plan(
            ExprPlanSpec {
                dims: 2,
                colon_mask: 1,
                end_mask: 0,
                range_dims: &[],
                range_params: &[],
                range_start_exprs: &[],
                range_step_exprs: &[],
                range_end_exprs: &[],
                numeric: &numeric,
                shape: &shape,
            },
            |_dim_len, _expr| async move { unreachable!() },
        )
        .await
        .unwrap();
        assert_eq!(plain.indices, expr.indices);
        assert_eq!(plain.properties.full_column, Some(2));
        assert_eq!(plain.properties.full_column, expr.properties.full_column);
        assert_eq!(plain.properties.full_row, expr.properties.full_row);
    })
}

#[test]
fn expr_linear_range_on_column_vector_uses_source_orientation() {
    futures::executor::block_on(async {
        let plan = build_expr_index_plan(
            ExprPlanSpec {
                dims: 1,
                colon_mask: 0,
                end_mask: 0,
                range_dims: &[0],
                range_params: &[(1.0, 1.0)],
                range_start_exprs: &[None],
                range_step_exprs: &[None],
                range_end_exprs: &[EndExpr::Var(0)],
                numeric: &[],
                shape: &[10, 1],
            },
            |_dim_len, expr| {
                let expr = expr.clone();
                async move {
                    match expr {
                        EndExpr::Var(_) => Ok(6.0),
                        other => panic!("unsupported expr: {other:?}"),
                    }
                }
            },
        )
        .await
        .unwrap();
        assert_eq!(plan.indices, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(plan.output_shape, vec![6, 1]);
        assert_eq!(plan.selection_lengths, vec![6]);
    })
}

#[test]
fn expr_empty_linear_range_uses_source_orientation() {
    futures::executor::block_on(async {
        let plan = build_expr_index_plan(
            ExprPlanSpec {
                dims: 1,
                colon_mask: 0,
                end_mask: 0,
                range_dims: &[0],
                range_params: &[(1.0, 1.0)],
                range_start_exprs: &[None],
                range_step_exprs: &[None],
                range_end_exprs: &[EndExpr::Var(0)],
                numeric: &[],
                shape: &[10, 1],
            },
            |_dim_len, expr| {
                let expr = expr.clone();
                async move {
                    match expr {
                        EndExpr::Var(_) => Ok(0.0),
                        other => panic!("unsupported expr: {other:?}"),
                    }
                }
            },
        )
        .await
        .unwrap();
        assert!(plan.indices.is_empty());
        assert_eq!(plan.output_shape, vec![0, 1]);
        assert_eq!(plan.selection_lengths, vec![0]);
    })
}

#[test]
fn expr_plan_rejects_range_dim_conflicting_with_colon_mask() {
    futures::executor::block_on(async {
        let err = build_expr_index_plan(
            ExprPlanSpec {
                dims: 2,
                colon_mask: 0b01,
                end_mask: 0,
                range_dims: &[0],
                range_params: &[(1.0, 1.0)],
                range_start_exprs: &[None],
                range_step_exprs: &[None],
                range_end_exprs: &[EndExpr::End],
                numeric: &[Value::Num(1.0)],
                shape: &[3, 3],
            },
            |_dim_len, _expr| async move { unreachable!() },
        )
        .await
        .expect_err("range/colon conflict should fail");
        assert_eq!(err.identifier(), Some("RunMat:InvalidRangeSelectorPlan"));
    })
}

#[test]
fn expr_plan_rejects_range_dim_conflicting_with_end_mask() {
    futures::executor::block_on(async {
        let err = build_expr_index_plan(
            ExprPlanSpec {
                dims: 2,
                colon_mask: 0,
                end_mask: 0b10,
                range_dims: &[1],
                range_params: &[(1.0, 1.0)],
                range_start_exprs: &[None],
                range_step_exprs: &[None],
                range_end_exprs: &[EndExpr::End],
                numeric: &[Value::Num(1.0)],
                shape: &[3, 3],
            },
            |_dim_len, _expr| async move { unreachable!() },
        )
        .await
        .expect_err("range/end conflict should fail");
        assert_eq!(err.identifier(), Some("RunMat:InvalidRangeSelectorPlan"));
    })
}

#[test]
fn expr_plan_rejects_duplicate_range_dims() {
    futures::executor::block_on(async {
        let err = build_expr_index_plan(
            ExprPlanSpec {
                dims: 2,
                colon_mask: 0,
                end_mask: 0,
                range_dims: &[1, 1],
                range_params: &[(1.0, 1.0), (1.0, 1.0)],
                range_start_exprs: &[None, None],
                range_step_exprs: &[None, None],
                range_end_exprs: &[EndExpr::End, EndExpr::End],
                numeric: &[Value::Num(1.0)],
                shape: &[3, 3],
            },
            |_dim_len, _expr| async move { unreachable!() },
        )
        .await
        .expect_err("duplicate range dims should fail");
        assert_eq!(err.identifier(), Some("RunMat:InvalidRangeSelectorPlan"));
    })
}

#[test]
fn expr_plan_rejects_out_of_bounds_range_dim() {
    futures::executor::block_on(async {
        let err = build_expr_index_plan(
            ExprPlanSpec {
                dims: 2,
                colon_mask: 0,
                end_mask: 0,
                range_dims: &[2],
                range_params: &[(1.0, 1.0)],
                range_start_exprs: &[None],
                range_step_exprs: &[None],
                range_end_exprs: &[EndExpr::End],
                numeric: &[Value::Num(1.0), Value::Num(1.0)],
                shape: &[3, 3],
            },
            |_dim_len, _expr| async move { unreachable!() },
        )
        .await
        .expect_err("out-of-bounds range dim should fail");
        assert_eq!(err.identifier(), Some("RunMat:InvalidRangeSelectorDim"));
    })
}

#[test]
fn expr_plan_rejects_inconsistent_range_metadata_lengths() {
    futures::executor::block_on(async {
        let err = build_expr_index_plan(
            ExprPlanSpec {
                dims: 2,
                colon_mask: 0,
                end_mask: 0,
                range_dims: &[1],
                range_params: &[],
                range_start_exprs: &[None],
                range_step_exprs: &[None],
                range_end_exprs: &[EndExpr::End],
                numeric: &[Value::Num(1.0)],
                shape: &[3, 3],
            },
            |_dim_len, _expr| async move { unreachable!() },
        )
        .await
        .expect_err("inconsistent range metadata should fail");
        assert_eq!(err.identifier(), Some("RunMat:InvalidRangeSelectorPlan"));
    })
}

#[test]
#[cfg(target_pointer_width = "64")]
fn index_plan_rejects_sparse_sized_indices_beyond_u32_storage() {
    let selectors = vec![SliceSelector::Scalar((u32::MAX as usize) + 2)];
    let err = build_index_plan(&selectors, 1, &[u32::MAX as usize + 2, 1])
        .expect_err("linear index should exceed u32 plan storage");
    assert_eq!(err.identifier(), Some("RunMat:IndexOutOfBounds"));
    let wide = super::build_virtual_index_plan_with_context(
        None,
        &selectors,
        1,
        &[u32::MAX as usize + 2, 1],
    )
    .expect("virtual metadata uses actual usize indices");
    assert_eq!(&*wide.indices, &[u32::MAX as usize + 1]);
    assert_eq!(&*wide.output_shape, &[1, 1]);
    let exact = (1usize << 53) + 3;
    let wide = super::build_virtual_index_plan_with_context(
        None,
        &[SliceSelector::Scalar(exact)],
        1,
        &[exact, 1],
    )
    .expect("virtual offset never passes through binary64");
    assert_eq!(&*wide.indices, &[exact - 1]);
}

#[test]
fn index_plan_rejects_dimension_product_overflow() {
    let selectors = vec![SliceSelector::Colon];
    let err = build_index_plan(&selectors, 1, &[usize::MAX, 2])
        .expect_err("linearized sparse shape should overflow");
    assert_eq!(err.identifier(), Some("RunMat:IndexOutOfBounds"));
}

#[test]
fn index_plan_rejects_oversized_linear_colon_before_materialization() {
    let err = build_index_plan(
        &[SliceSelector::Colon],
        1,
        &[super::MAX_INDEX_PLAN_ELEMENTS + 1, 1],
    )
    .expect_err("oversized colon must fail before allocating indices");
    assert_eq!(err.identifier(), Some("RunMat:IndexOutOfBounds"));
    assert!(err.message().contains("materialization limit"));
}

#[test]
fn index_plan_rejects_oversized_cartesian_product_before_enumeration() {
    let repeated = vec![1; 10_000];
    let selectors = [
        SliceSelector::Indices(repeated.clone().into()),
        SliceSelector::Indices(repeated.into()),
    ];
    let err = build_index_plan(&selectors, 2, &[1, 1])
        .expect_err("oversized Cartesian selection must fail before enumeration");
    assert_eq!(err.identifier(), Some("RunMat:IndexOutOfBounds"));
    assert!(err.message().contains("materialization limit"));
}

#[test]
fn index_plan_cardinality_overflow_is_deterministic() {
    let err = checked_selection_cardinality(&[usize::MAX, 2])
        .expect_err("overflowing selection cardinality must fail");
    assert_eq!(err.identifier(), Some("RunMat:IndexOutOfBounds"));
    assert!(err.message().contains("cardinality overflow"));
}

#[test]
fn expr_plan_supports_dims_beyond_mask_width() {
    futures::executor::block_on(async {
        let numeric = vec![Value::Num(1.0); 31];
        let shape = vec![1usize; 33];
        let plan = build_expr_index_plan(
            ExprPlanSpec {
                dims: 33,
                colon_mask: 0b1,
                end_mask: 0b10,
                range_dims: &[],
                range_params: &[],
                range_start_exprs: &[],
                range_step_exprs: &[],
                range_end_exprs: &[],
                numeric: &numeric,
                shape: &shape,
            },
            |_dim_len, _expr| async move { unreachable!() },
        )
        .await
        .expect("expr plan for dims beyond mask width");
        assert_eq!(plan.dims, 33);
        assert!(!plan.indices.is_empty());
    })
}

#[test]
fn expr_plan_tensor_selector_length_match_uses_numeric_indices() {
    futures::executor::block_on(async {
        let shape = vec![3, 2];
        let numeric = vec![Value::Tensor(
            Tensor::new(vec![2.0, 1.0, 3.0], vec![1, 3]).expect("selector tensor"),
        )];
        let plain_selectors = build_slice_selectors(2, 0b10, 0, &numeric, &shape)
            .await
            .unwrap();
        let plain = build_index_plan(&plain_selectors, 2, &shape).unwrap();
        let expr = build_expr_index_plan(
            ExprPlanSpec {
                dims: 2,
                colon_mask: 0b10,
                end_mask: 0,
                range_dims: &[],
                range_params: &[],
                range_start_exprs: &[],
                range_step_exprs: &[],
                range_end_exprs: &[],
                numeric: &numeric,
                shape: &shape,
            },
            |_dim_len, _expr| async move { unreachable!() },
        )
        .await
        .unwrap();
        assert_eq!(plain.indices, expr.indices);
        assert_eq!(plain.output_shape, expr.output_shape);
        assert_eq!(plain.selection_lengths, expr.selection_lengths);
    })
}

#[test]
fn expr_plan_logical_selector_remains_logical_mask() {
    futures::executor::block_on(async {
        let shape = vec![3, 2];
        let numeric = vec![Value::LogicalArray(
            LogicalArray::new(vec![0, 1, 1], vec![1, 3]).expect("logical selector"),
        )];
        let plain_selectors = build_slice_selectors(2, 0b10, 0, &numeric, &shape)
            .await
            .unwrap();
        let plain = build_index_plan(&plain_selectors, 2, &shape).unwrap();
        let expr = build_expr_index_plan(
            ExprPlanSpec {
                dims: 2,
                colon_mask: 0b10,
                end_mask: 0,
                range_dims: &[],
                range_params: &[],
                range_start_exprs: &[],
                range_step_exprs: &[],
                range_end_exprs: &[],
                numeric: &numeric,
                shape: &shape,
            },
            |_dim_len, _expr| async move { unreachable!() },
        )
        .await
        .unwrap();
        assert_eq!(plain.indices, expr.indices);
        assert_eq!(plain.output_shape, expr.output_shape);
        assert_eq!(plain.selection_lengths, expr.selection_lengths);
    })
}

#[test]
fn expr_plan_linear_numeric_vector_selector_uses_source_orientation() {
    futures::executor::block_on(async {
        let shape = vec![1, 10];
        let numeric = vec![Value::Tensor(
            Tensor::new(vec![2.0, 4.0], vec![2, 1]).expect("selector tensor"),
        )];
        let plain_selectors = build_slice_selectors(1, 0, 0, &numeric, &shape)
            .await
            .unwrap();
        let plain = build_index_plan(&plain_selectors, 1, &shape).unwrap();
        let expr = build_expr_index_plan(
            ExprPlanSpec {
                dims: 1,
                colon_mask: 0,
                end_mask: 0,
                range_dims: &[],
                range_params: &[],
                range_start_exprs: &[],
                range_step_exprs: &[],
                range_end_exprs: &[],
                numeric: &numeric,
                shape: &shape,
            },
            |_dim_len, _expr| async move { unreachable!() },
        )
        .await
        .unwrap();
        assert_eq!(plain.indices, expr.indices);
        assert_eq!(plain.output_shape, vec![1, 2]);
        assert_eq!(plain.output_shape, expr.output_shape);
        assert_eq!(plain.selection_lengths, expr.selection_lengths);
    })
}

#[test]
fn expr_plan_linear_colon_selector_matches_plain_shape() {
    futures::executor::block_on(async {
        let shape = vec![1, 5];
        let plain = build_index_plan(&[SliceSelector::Colon], 1, &shape).unwrap();
        let expr = build_expr_index_plan(
            ExprPlanSpec {
                dims: 1,
                colon_mask: 0b1,
                end_mask: 0,
                range_dims: &[],
                range_params: &[],
                range_start_exprs: &[],
                range_step_exprs: &[],
                range_end_exprs: &[],
                numeric: &[],
                shape: &shape,
            },
            |_dim_len, _expr| async move { unreachable!() },
        )
        .await
        .unwrap();
        assert_eq!(plain.indices, expr.indices);
        assert_eq!(plain.output_shape, expr.output_shape);
        assert_eq!(plain.selection_lengths, expr.selection_lengths);
    })
}

#[test]
fn linear_logical_mask_preserves_vector_source_orientation_across_plans() {
    futures::executor::block_on(async {
        for (shape, mask_shape, data, expected) in [
            (vec![1, 5], vec![1, 5], vec![1, 0, 1, 0, 1], vec![1, 3]),
            (vec![1, 5], vec![5, 1], vec![1, 0, 1, 0, 1], vec![1, 3]),
            (vec![5, 1], vec![1, 5], vec![1, 0, 1, 0, 1], vec![3, 1]),
            (vec![2, 3], vec![1, 6], vec![1, 0, 1, 0, 1, 0], vec![3, 1]),
            (vec![1, 6], vec![2, 3], vec![1, 0, 1, 0, 1, 0], vec![3, 1]),
        ] {
            let numeric = vec![Value::LogicalArray(
                LogicalArray::new(data, mask_shape).expect("logical selector"),
            )];
            let plain_selectors = build_slice_selectors(1, 0, 0, &numeric, &shape)
                .await
                .unwrap();
            let plain = build_index_plan(&plain_selectors, 1, &shape).unwrap();
            let host_selectors =
                crate::indexing::selectors::build_slice_selectors_host(1, 0, 0, &numeric, &shape)
                    .unwrap()
                    .expect("host logical selector stays available");
            let host = build_index_plan(&host_selectors, 1, &shape).unwrap();
            let object_selectors = crate::indexing::selectors::build_component_selectors(
                &[crate::object::indexing::ObjectIndexComponent::Value(
                    numeric[0].clone(),
                )],
                &shape,
                false,
            )
            .await
            .unwrap();
            let object = build_index_plan(&object_selectors, 1, &shape).unwrap();
            let expr = build_expr_index_plan(
                ExprPlanSpec {
                    dims: 1,
                    colon_mask: 0,
                    end_mask: 0,
                    range_dims: &[],
                    range_params: &[],
                    range_start_exprs: &[],
                    range_step_exprs: &[],
                    range_end_exprs: &[],
                    numeric: &numeric,
                    shape: &shape,
                },
                |_dim_len, _expr| async move { unreachable!() },
            )
            .await
            .unwrap();
            for plan in [&plain, &host, &object, &expr] {
                assert_eq!(plan.output_shape, expected);
                assert_eq!(plan.indices, plain.indices);
                assert_eq!(plan.selection_lengths, plain.selection_lengths);
            }
        }
        for (shape, expected) in [(vec![1, 5], vec![1, 0]), (vec![2, 3], vec![0, 1])] {
            let numeric = vec![Value::Bool(false)];
            let plain_selectors = build_slice_selectors(1, 0, 0, &numeric, &shape)
                .await
                .unwrap();
            let plain = build_index_plan(&plain_selectors, 1, &shape).unwrap();
            let host_selectors =
                crate::indexing::selectors::build_slice_selectors_host(1, 0, 0, &numeric, &shape)
                    .unwrap()
                    .expect("host scalar logical selector stays available");
            let host = build_index_plan(&host_selectors, 1, &shape).unwrap();
            let object_selectors = crate::indexing::selectors::build_component_selectors(
                &[crate::object::indexing::ObjectIndexComponent::Value(
                    Value::Bool(false),
                )],
                &shape,
                false,
            )
            .await
            .unwrap();
            let object = build_index_plan(&object_selectors, 1, &shape).unwrap();
            let expr = build_expr_index_plan(
                ExprPlanSpec {
                    dims: 1,
                    colon_mask: 0,
                    end_mask: 0,
                    range_dims: &[],
                    range_params: &[],
                    range_start_exprs: &[],
                    range_step_exprs: &[],
                    range_end_exprs: &[],
                    numeric: &numeric,
                    shape: &shape,
                },
                |_dim_len, _expr| async move { unreachable!() },
            )
            .await
            .unwrap();
            for plan in [&plain, &host, &object, &expr] {
                assert!(plan.indices.is_empty());
                assert_eq!(plan.output_shape, expected);
            }
        }
    })
}

#[test]
fn expr_plan_short_linear_logical_mask_matches_plain_column_shape() {
    futures::executor::block_on(async {
        let shape = vec![2, 3];
        let numeric = vec![Value::LogicalArray(
            LogicalArray::new(vec![0, 1, 1], vec![1, 3]).expect("logical selector"),
        )];
        let plain_selectors = build_slice_selectors(1, 0, 0, &numeric, &shape)
            .await
            .unwrap();
        let plain = build_index_plan(&plain_selectors, 1, &shape).unwrap();
        let expr = build_expr_index_plan(
            ExprPlanSpec {
                dims: 1,
                colon_mask: 0,
                end_mask: 0,
                range_dims: &[],
                range_params: &[],
                range_start_exprs: &[],
                range_step_exprs: &[],
                range_end_exprs: &[],
                numeric: &numeric,
                shape: &shape,
            },
            |_dim_len, _expr| async move { unreachable!() },
        )
        .await
        .unwrap();
        assert_eq!(plain.indices, vec![1, 2]);
        assert_eq!(plain.indices, expr.indices);
        assert_eq!(plain.output_shape, vec![2, 1]);
        assert_eq!(plain.output_shape, expr.output_shape);
        assert_eq!(plain.selection_lengths, expr.selection_lengths);
    })
}

#[test]
fn linear_empty_selector_uses_empty_column_shape() {
    let plan = build_index_plan(&[SliceSelector::Indices(Vec::new().into())], 1, &[1, 5])
        .expect("empty linear selector should build");
    assert!(plan.indices.is_empty());
    assert_eq!(plan.output_shape, vec![0, 1]);
}

#[test]
fn expr_plan_linear_empty_logical_mask_matches_plain_shape() {
    futures::executor::block_on(async {
        let shape = vec![1, 5];
        let numeric = vec![Value::LogicalArray(
            LogicalArray::new(vec![0, 0, 0, 0, 0], vec![1, 5]).expect("logical selector"),
        )];
        let plain_selectors = build_slice_selectors(1, 0, 0, &numeric, &shape)
            .await
            .unwrap();
        let plain = build_index_plan(&plain_selectors, 1, &shape).unwrap();
        let expr = build_expr_index_plan(
            ExprPlanSpec {
                dims: 1,
                colon_mask: 0,
                end_mask: 0,
                range_dims: &[],
                range_params: &[],
                range_start_exprs: &[],
                range_step_exprs: &[],
                range_end_exprs: &[],
                numeric: &numeric,
                shape: &shape,
            },
            |_dim_len, _expr| async move { unreachable!() },
        )
        .await
        .unwrap();
        assert!(plain.indices.is_empty());
        assert!(expr.indices.is_empty());
        assert_eq!(plain.output_shape, vec![1, 0]);
        assert_eq!(plain.output_shape, expr.output_shape);
        assert_eq!(plain.selection_lengths, expr.selection_lengths);
    })
}
