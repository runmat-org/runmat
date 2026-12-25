use super::*;
use crate::builtins::common::test_support;
use futures::executor::block_on;
use runmat_builtins::{LiteralValue, ResolveContext, Type};
use runmat_value::IntegerStorage;

fn eval(a: Value, b: Value, rest: &[Value]) -> BuiltinResult<IsMemberTolEvaluation> {
    block_on(evaluate(a, b, rest))
}

fn builtin(a: Value, b: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
    block_on(ismembertol_builtin(
        a,
        b,
        crate::builtins::common::test_support::builtin_arguments(rest),
    ))
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn public_invocation_preserves_rank_zero_rows_and_rank_one_element_geometry() {
    let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let rank_zero = Tensor::new(vec![7.0], vec![]).expect("rank-zero input");
    let Value::OutputList(outputs) = builtin(
        Value::Tensor(rank_zero.clone()),
        Value::Tensor(rank_zero),
        vec![
            Value::Num(1.0e-12),
            Value::from("ByRows"),
            Value::Bool(true),
        ],
    )
    .expect("rank-zero rows membership") else {
        panic!("expected two outputs");
    };
    assert_eq!(outputs.as_slice(), &[Value::Bool(true), Value::Num(1.0)]);

    let rank_one = Tensor::new(vec![1.0, 2.0], vec![2]).expect("rank-one input");
    let set = Tensor::new(vec![2.0], vec![1]).expect("rank-one set");
    let Value::OutputList(outputs) = builtin(
        Value::Tensor(rank_one),
        Value::Tensor(set),
        vec![Value::Num(1.0e-12)],
    )
    .expect("rank-one element membership") else {
        panic!("expected two outputs");
    };
    let Value::LogicalArray(mask) = &outputs[0] else {
        panic!("expected logical rank-one output");
    };
    assert_eq!(mask.shape, vec![2]);
    assert_eq!(mask.data.as_slice(), &[0, 1]);
    let Value::Tensor(locations) = &outputs[1] else {
        panic!("expected rank-one location tensor");
    };
    assert_eq!(locations.shape(), &[2]);
    assert_eq!(locations.materialize_f64(), vec![0.0, 1.0]);
}

#[test]
fn type_resolver_returns_logical_shape() {
    assert_eq!(
        ismembertol_output_type(
            &[Type::Tensor {
                shape: Some(vec![Some(1), Some(3)])
            }],
            &ResolveContext::new(Vec::new()),
        ),
        Type::Logical {
            shape: Some(vec![Some(1), Some(3)])
        }
    );
}

#[test]
fn type_resolver_returns_row_shape_for_literal_by_rows() {
    assert_eq!(
        ismembertol_output_type(
            &[Type::Tensor {
                shape: Some(vec![Some(4), Some(3)])
            }],
            &ResolveContext::new(vec![
                LiteralValue::Unknown,
                LiteralValue::Unknown,
                LiteralValue::Number(0.01),
                LiteralValue::String("ByRows".to_string()),
                LiteralValue::Bool(true),
            ]),
        ),
        Type::Logical {
            shape: Some(vec![Some(4), Some(1)])
        }
    );
}

#[test]
fn default_tolerance_uses_scaled_double_data() {
    let a = Tensor::new(vec![0.1, 1.0e10], vec![1, 2]).unwrap();
    let b = Tensor::new(vec![0.1 + 1.0e-14, 1.0e10 + 5.0e-3], vec![1, 2]).unwrap();
    let result = eval(Value::Tensor(a), Value::Tensor(b), &[]).unwrap();
    assert_eq!(result.mask.data, vec![1, 1]);
}

#[test]
fn default_tolerance_uses_native_single_class_before_materialization() {
    let single_a = Tensor::from_f32(vec![1.0], vec![1, 1]).unwrap();
    let single_b = Tensor::from_f32(vec![1.0 + 5.0e-7], vec![1, 1]).unwrap();
    let single = eval(Value::Tensor(single_a), Value::Tensor(single_b), &[]).unwrap();
    assert_eq!(single.mask_value(), Value::Bool(true));

    let double_a = Tensor::new(vec![1.0], vec![1, 1]).unwrap();
    let double_b = Tensor::new(vec![1.0 + 5.0e-7], vec![1, 1]).unwrap();
    let double = eval(Value::Tensor(double_a), Value::Tensor(double_b), &[]).unwrap();
    assert_eq!(double.mask_value(), Value::Bool(false));
}

#[test]
fn data_scale_one_uses_absolute_tolerance() {
    let a = Tensor::new(vec![1.0e10], vec![1, 1]).unwrap();
    let b = Tensor::new(vec![1.0e10 + 5.0e-3], vec![1, 1]).unwrap();
    let result = eval(
        Value::Tensor(a),
        Value::Tensor(b),
        &[
            Value::Num(1.0e-6),
            Value::from("DataScale"),
            Value::Num(1.0),
        ],
    )
    .unwrap();
    assert_eq!(result.mask_value(), Value::Bool(false));
}

#[test]
fn typed_integer_inputs_are_compared_from_exact_storage() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let a = Tensor::new_integer(IntegerStorage::I16(vec![10, 20, 30]), vec![1, 3]).unwrap();
    let b = Tensor::new_integer(IntegerStorage::I16(vec![9, 31]), vec![1, 2]).unwrap();

    let result = eval(
        Value::Tensor(a),
        Value::Tensor(b),
        &[Value::Num(0.2), Value::from("DataScale"), Value::Num(10.0)],
    )
    .unwrap();

    assert_eq!(result.mask.data, vec![1, 0, 1]);
}

#[test]
fn wide_integers_enter_explicit_f64_tolerance_domain() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let a =
        Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1]).unwrap();
    let b =
        Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_992]), vec![1, 1]).unwrap();

    let result = eval(
        Value::Tensor(a),
        Value::Tensor(b),
        &[
            Value::Num(1.0e-12),
            Value::from("DataScale"),
            Value::Num(1.0),
        ],
    )
    .unwrap();

    assert_eq!(result.mask_value(), Value::Bool(true));
}

#[test]
fn typed_integer_tolerance_and_datascale_read_exact_storage() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let a = Tensor::new(vec![10.0, 20.0], vec![1, 2]).unwrap();
    let b = Tensor::new(vec![11.0, 24.0], vec![1, 2]).unwrap();
    let tolerance = Tensor::new_integer(IntegerStorage::U16(vec![1]), vec![1, 1]).unwrap();
    let scale = Tensor::new_integer(IntegerStorage::U16(vec![1, 4]), vec![1, 2]).unwrap();

    let result = eval(
        Value::Tensor(a),
        Value::Tensor(b),
        &[
            Value::Tensor(tolerance),
            Value::from("DataScale"),
            Value::Tensor(scale),
            Value::from("ByRows"),
            Value::Bool(true),
        ],
    )
    .unwrap();

    assert_eq!(result.mask.data, vec![1]);
}

#[test]
fn loc_returns_first_matching_index() {
    let a = Tensor::new(vec![1.0, 2.0, 4.0], vec![1, 3]).unwrap();
    let b = Tensor::new(vec![2.01, 2.02, 4.2], vec![1, 3]).unwrap();
    let (_, loc) = eval(Value::Tensor(a), Value::Tensor(b), &[Value::Num(0.05)])
        .unwrap()
        .into_pair();
    match loc {
        Value::Tensor(tensor) => assert_eq!(tensor.materialize_f64(), vec![0.0, 1.0, 3.0]),
        other => panic!("expected tensor loc, got {other:?}"),
    }
}

#[test]
fn mask_only_request_does_not_materialize_locations() {
    let a = Tensor::new(vec![2.0, 9.0], vec![1, 2]).unwrap();
    let b = Tensor::new(vec![1.99, 2.01, 9.5], vec![1, 3]).unwrap();
    let opts = parse_options(&[
        Value::Num(0.01),
        Value::from("OutputAllIndices"),
        Value::Bool(true),
    ])
    .unwrap();
    let result = block_on(evaluate_with_options(
        Value::Tensor(a),
        Value::Tensor(b),
        opts,
        LocRequest::None,
    ))
    .unwrap();
    assert_eq!(result.mask.data, vec![1, 0]);
    assert!(result.loc.is_none());
}

#[test]
fn output_all_indices_returns_cell_array() {
    let a = Tensor::new(vec![2.0, 9.0], vec![1, 2]).unwrap();
    let b = Tensor::new(vec![1.99, 2.01, 9.5], vec![1, 3]).unwrap();
    let (_, loc) = eval(
        Value::Tensor(a),
        Value::Tensor(b),
        &[
            Value::Num(0.01),
            Value::from("OutputAllIndices"),
            Value::Bool(true),
        ],
    )
    .unwrap()
    .into_pair();
    let Value::Cell(cell) = loc else {
        panic!("expected cell loc");
    };
    assert_eq!(cell.shape, vec![1, 2]);
    match &cell.data()[0] {
        Value::Tensor(indices) => assert_eq!(indices.materialize_f64(), vec![1.0, 2.0]),
        other => panic!("expected tensor indices, got {other:?}"),
    }
    match &cell.data()[1] {
        Value::Tensor(indices) => assert_eq!(indices.materialize_f64(), vec![0.0]),
        other => panic!("expected tensor zero indices, got {other:?}"),
    }
}

#[test]
fn output_all_indices_matrix_cells_follow_public_cell_indexing() {
    let a = Tensor::new(vec![1.0, 3.0, 2.0, 4.0], vec![2, 2]).unwrap();
    let b = Tensor::new(vec![10.0, 2.0, 3.0, 20.0], vec![1, 4]).unwrap();
    let (_, loc) = eval(
        Value::Tensor(a),
        Value::Tensor(b),
        &[
            Value::Num(1.0e-12),
            Value::from("OutputAllIndices"),
            Value::Bool(true),
        ],
    )
    .unwrap()
    .into_pair();
    let Value::Cell(cell) = loc else {
        panic!("expected cell loc");
    };
    assert_eq!(cell.shape, vec![2, 2]);
    let top_right = cell.get(0, 1).unwrap();
    match top_right {
        Value::Tensor(indices) => assert_eq!(indices.materialize_f64(), vec![2.0]),
        other => panic!("expected tensor indices, got {other:?}"),
    }
    let bottom_left = cell.get(1, 0).unwrap();
    match bottom_left {
        Value::Tensor(indices) => assert_eq!(indices.materialize_f64(), vec![3.0]),
        other => panic!("expected tensor indices, got {other:?}"),
    }
}

#[test]
fn by_rows_uses_column_scales_and_inf_ignores_column() {
    let a = Tensor::new(vec![0.0, 10.0, 0.5, 20.0], vec![2, 2]).unwrap();
    let b = Tensor::new(vec![0.05, 10.2, 999.0, -999.0], vec![2, 2]).unwrap();
    let result = eval(
        Value::Tensor(a),
        Value::Tensor(b),
        &[
            Value::Num(0.1),
            Value::from("ByRows"),
            Value::Bool(true),
            Value::from("DataScale"),
            Value::Tensor(Tensor::new(vec![1.0, f64::INFINITY], vec![1, 2]).unwrap()),
        ],
    )
    .unwrap();
    assert_eq!(result.mask.data, vec![1, 0]);
    let (_, loc) = result.into_pair();
    match loc {
        Value::Tensor(tensor) => {
            assert_eq!(tensor.shape(), &[2, 1]);
            assert_eq!(tensor.materialize_f64(), vec![1.0, 0.0]);
        }
        other => panic!("expected tensor loc, got {other:?}"),
    }
}

#[test]
fn by_rows_typed_integer_inputs_are_compared_from_exact_storage() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let a = Tensor::new_integer(IntegerStorage::U16(vec![10, 20, 30, 40]), vec![2, 2]).unwrap();
    let b = Tensor::new_integer(IntegerStorage::U16(vec![11, 21, 31, 41]), vec![2, 2]).unwrap();

    let result = eval(
        Value::Tensor(a),
        Value::Tensor(b),
        &[
            Value::Num(0.2),
            Value::from("ByRows"),
            Value::Bool(true),
            Value::from("DataScale"),
            Value::Num(10.0),
        ],
    )
    .unwrap();

    assert_eq!(result.mask.data, vec![1, 1]);
}

#[test]
fn by_rows_output_all_indices_returns_row_cells() {
    let a = Tensor::new(vec![0.0, 1.0], vec![1, 2]).unwrap();
    let b = Tensor::new(vec![0.01, -0.01, 5.0, 1.0, 1.0, 5.0], vec![3, 2]).unwrap();
    let (_, loc) = eval(
        Value::Tensor(a),
        Value::Tensor(b),
        &[
            Value::Num(0.02),
            Value::from("ByRows"),
            Value::Bool(true),
            Value::from("OutputAllIndices"),
            Value::Bool(true),
        ],
    )
    .unwrap()
    .into_pair();
    let Value::Cell(cell) = loc else {
        panic!("expected cell loc");
    };
    assert_eq!(cell.shape, vec![1, 1]);
    match &cell.data()[0] {
        Value::Tensor(indices) => assert_eq!(indices.materialize_f64(), vec![1.0, 2.0]),
        other => panic!("expected tensor indices, got {other:?}"),
    }
}

#[test]
fn rejects_bad_options_and_shape_mismatch() {
    let err = parse_options(&[Value::Num(-1.0)]).unwrap_err();
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:ismembertol:InvalidArgument")
    );

    let a = Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap();
    let b = Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap();
    let err = eval(
        Value::Tensor(a),
        Value::Tensor(b),
        &[Value::from("ByRows"), Value::Bool(true)],
    )
    .unwrap_err();
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:ismembertol:RowsColumnMismatch")
    );
}

#[test]
fn host_integer_logical_and_typed_tolerance_forms_are_mode_gated() {
    let integer = Tensor::new_integer(IntegerStorage::I16(vec![1, 2]), vec![2, 1]).unwrap();
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = eval(
            Value::Tensor(integer.clone()),
            Value::Tensor(integer.clone()),
            &[],
        )
        .expect_err("host integer data must be gated");
        assert_eq!(
            error.identifier(),
            HOST_INTEGER_DATA_EXTENSION.error_identifier
        );

        let error = eval(Value::Bool(true), Value::Bool(true), &[])
            .expect_err("host logical data must be gated");
        assert_eq!(
            error.identifier(),
            HOST_LOGICAL_DATA_EXTENSION.error_identifier
        );

        let tolerance = Tensor::new_integer(IntegerStorage::U8(vec![1]), vec![1, 1]).unwrap();
        let error = eval(
            Value::Num(1.0),
            Value::Num(1.0),
            &[Value::Tensor(tolerance)],
        )
        .expect_err("typed tolerance must be gated");
        assert_eq!(
            error.identifier(),
            TYPED_TOLERANCE_CONTROL_EXTENSION.error_identifier
        );

        let error = eval(
            Value::Num(1.0),
            Value::Num(1.0),
            &[Value::from("DataScale"), Value::Bool(true)],
        )
        .expect_err("logical DataScale must be gated");
        assert_eq!(
            error.identifier(),
            LOGICAL_TOLERANCE_CONTROL_EXTENSION.error_identifier
        );
    }
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        assert_eq!(
            eval(Value::Tensor(integer.clone()), Value::Tensor(integer), &[])
                .unwrap()
                .mask,
            LogicalArray::new(vec![1, 1], vec![2, 1]).unwrap()
        );
        assert_eq!(
            eval(Value::Bool(true), Value::Bool(true), &[])
                .unwrap()
                .mask_value(),
            Value::Bool(true)
        );
    }
}

#[test]
fn documented_resident_integer_outputs_restore_and_excess_arity_rejects() {
    test_support::with_test_provider(|provider| {
        let a = Tensor::new_integer(IntegerStorage::I32(vec![1, 3]), vec![2, 1]).unwrap();
        let b = Tensor::new_integer(IntegerStorage::I32(vec![1, 2]), vec![2, 1]).unwrap();
        let a = Value::GpuTensor(gpu_helpers::upload_tensor(provider, &a).unwrap());
        let b = Value::GpuTensor(gpu_helpers::upload_tensor(provider, &b).unwrap());
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
        let Value::OutputList(outputs) = builtin(a, b, Vec::new()).unwrap() else {
            panic!("expected output list");
        };
        assert_eq!(outputs.len(), 2);
        let Value::GpuTensor(mask) = &outputs[0] else {
            panic!("expected resident logical mask");
        };
        assert!(runmat_accelerate_api::handle_is_logical(mask));
        assert!(matches!(outputs[1], Value::GpuTensor(_)));
        assert_eq!(
            test_support::gather(outputs[0].clone())
                .unwrap()
                .materialize_f64(),
            vec![1.0, 0.0]
        );
        assert_eq!(
            test_support::gather(outputs[1].clone())
                .unwrap()
                .materialize_f64(),
            vec![1.0, 0.0]
        );
    });

    let _outputs = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let error = builtin(Value::Num(1.0), Value::Num(1.0), Vec::new())
        .expect_err("excess outputs must reject");
    assert_eq!(error.identifier(), ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn resident_wide_integer_and_restricted_options_are_mode_gated_before_gather() {
    test_support::with_test_provider(|provider| {
        let wide = Tensor::new_integer(IntegerStorage::U64(vec![1, 2]), vec![2, 1]).unwrap();
        let wide_handle = gpu_helpers::upload_tensor(provider, &wide).unwrap();
        {
            let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
            let error = eval(
                Value::GpuTensor(wide_handle.clone()),
                Value::GpuTensor(wide_handle.clone()),
                &[],
            )
            .expect_err("resident uint64 must be gated");
            assert_eq!(
                error.identifier(),
                GPU_WIDE_INTEGER_EXTENSION.error_identifier
            );
        }
        {
            let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
            assert_eq!(
                eval(
                    Value::GpuTensor(wide_handle.clone()),
                    Value::GpuTensor(wide_handle),
                    &[]
                )
                .unwrap()
                .mask
                .data,
                vec![1, 1]
            );
        }

        let data = Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap();
        let data_handle = gpu_helpers::upload_tensor(provider, &data).unwrap();
        let options = [
            Value::from("ByRows"),
            Value::Int(runmat_value::IntValue::I8(1)),
        ];
        {
            let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
            let error = eval(
                Value::GpuTensor(data_handle.clone()),
                Value::GpuTensor(data_handle.clone()),
                &options,
            )
            .expect_err("resident ByRows must be gated");
            assert_eq!(error.identifier(), GPU_OPTIONS_EXTENSION.error_identifier);
        }
        {
            let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
            assert_eq!(
                eval(
                    Value::GpuTensor(data_handle.clone()),
                    Value::GpuTensor(data_handle.clone()),
                    &options,
                )
                .unwrap()
                .mask
                .data,
                vec![1, 1]
            );

            let _outputs =
                crate::output_count::push_output_count(Some(2)).expect("output-count scope");
            let Value::OutputList(outputs) = builtin(
                Value::GpuTensor(data_handle.clone()),
                Value::GpuTensor(data_handle),
                vec![
                    Value::from("OutputAllIndices"),
                    Value::Int(runmat_value::IntValue::I8(1)),
                ],
            )
            .unwrap() else {
                panic!("expected output list");
            };
            assert!(matches!(outputs[0], Value::LogicalArray(_)));
            assert!(matches!(outputs[1], Value::Cell(_)));
        }
    });
}

#[test]
fn gpu_inputs_gather_to_host() {
    test_support::with_test_provider(|provider| {
        let a = Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap();
        let b = Tensor::new(vec![1.0 + 1e-13, 3.0], vec![2, 1]).unwrap();
        let handle_a = provider
            .upload(&runmat_accelerate_api::HostTensorView {
                data: &a.materialize_f64(),
                shape: a.shape(),
            })
            .expect("upload a");
        let handle_b = provider
            .upload(&runmat_accelerate_api::HostTensorView {
                data: &b.materialize_f64(),
                shape: b.shape(),
            })
            .expect("upload b");
        let result = eval(Value::GpuTensor(handle_a), Value::GpuTensor(handle_b), &[]).unwrap();
        assert_eq!(result.mask.data, vec![1, 0]);
    });
}
