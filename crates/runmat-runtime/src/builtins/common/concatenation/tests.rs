use super::*;
use runmat_value::{SymbolicArray, SymbolicExpr};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn concatenation_errors_use_admitted_matrix_geometry() {
    let vector = Tensor::new(vec![1.0, 2.0], vec![2]).unwrap();
    let row = Tensor::new(vec![3.0, 4.0], vec![1, 2]).unwrap();
    assert!(hcat_matrices(&vector, &row)
        .unwrap_err()
        .contains("row counts: 2 vs 1"));
    assert!(vcat_matrices(&vector, &row)
        .unwrap_err()
        .contains("column counts: 1 vs 2"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_hcat_matrices() {
    let a = Tensor::new_2d(vec![1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
    let b = Tensor::new_2d(vec![5.0, 6.0], 2, 1).unwrap();

    let result = hcat_matrices(&a, &b).unwrap();
    assert_eq!(result.rows(), 2);
    assert_eq!(result.cols(), 3);
    // Column-major result: [ [1 3 5]; [2 4 6] ] data
    assert_eq!(
        result.as_f64_slice().expect("double result"),
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_vcat_matrices() {
    let a = Tensor::new_2d(vec![1.0, 2.0], 1, 2).unwrap();
    let b = Tensor::new_2d(vec![3.0, 4.0], 1, 2).unwrap();

    let result = vcat_matrices(&a, &b).unwrap();
    assert_eq!(result.rows(), 2);
    assert_eq!(result.cols(), 2);
    // [1 2; 3 4] in column-major storage.
    assert_eq!(
        result.as_f64_slice().expect("double result"),
        &[1.0, 3.0, 2.0, 4.0]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_hcat_values_scalars() {
    let values = vec![Value::Num(1.0), Value::Num(2.0), Value::Num(3.0)];
    let result = hcat_values(&values).unwrap();

    if let Value::Tensor(m) = result {
        assert_eq!(m.rows(), 1);
        assert_eq!(m.cols(), 3);
        // Column-major: 1x3 row vector still row-major visually, data order follows cols
        assert_eq!(m.as_f64_slice().expect("double result"), &[1.0, 2.0, 3.0]);
    } else {
        panic!("Expected matrix result");
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_hcat_values_mixed_symbolic_numeric() {
    let values = vec![
        Value::Symbolic(SymbolicExpr::variable("dA")),
        Value::Num(95.0),
        Value::Num(0.0),
    ];
    let result = hcat_values(&values).unwrap();

    if let Value::SymbolicArray(array) = result {
        assert_eq!(array.shape, vec![1, 3]);
        assert_eq!(
            array
                .data()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            vec!["dA", "95", "0"]
        );
    } else {
        panic!("Expected symbolic array result");
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_hcat_values_promotes_numeric_and_logical_arrays() {
    let numeric = Tensor::new_2d(vec![1.0, 2.0], 2, 1).unwrap();
    let logical = runmat_value::LogicalArray::new(vec![1, 0], vec![2, 1]).unwrap();
    let values = vec![
        Value::SymbolicArray(
            SymbolicArray::new_2d(
                vec![SymbolicExpr::variable("x"), SymbolicExpr::variable("y")],
                2,
                1,
            )
            .unwrap(),
        ),
        Value::Tensor(numeric),
        Value::LogicalArray(logical),
    ];
    let result = hcat_values(&values).unwrap();

    if let Value::SymbolicArray(array) = result {
        assert_eq!(array.shape, vec![2, 3]);
        assert_eq!(
            array
                .data()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            vec!["x", "y", "1", "2", "1", "0"]
        );
    } else {
        panic!("Expected symbolic array result");
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_hcat_values_promotes_one_dimensional_logical_array() {
    let logical = runmat_value::LogicalArray::new(vec![1], vec![1]).unwrap();
    let values = vec![
        Value::Symbolic(SymbolicExpr::variable("x")),
        Value::LogicalArray(logical),
    ];
    let result = hcat_values(&values).unwrap();

    if let Value::SymbolicArray(array) = result {
        assert_eq!(array.shape, vec![1, 2]);
        assert_eq!(
            array
                .data()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            vec!["x", "1"]
        );
    } else {
        panic!("Expected symbolic array result");
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_hcat_values_promotes_non_scalar_one_dimensional_logical_array() {
    let logical = runmat_value::LogicalArray::new(vec![1, 0], vec![2]).unwrap();
    let values = vec![
        Value::Symbolic(SymbolicExpr::variable("x")),
        Value::LogicalArray(logical),
    ];
    let result = hcat_values(&values).unwrap();

    if let Value::SymbolicArray(array) = result {
        assert_eq!(array.shape, vec![1, 3]);
        assert_eq!(
            array
                .data()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            vec!["x", "1", "0"]
        );
    } else {
        panic!("Expected symbolic array result");
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_hcat_values_promotes_one_dimensional_empty_numeric_tensor_as_empty_row() {
    let empty = Tensor::new(vec![], vec![0]).unwrap();
    let values = vec![
        Value::Symbolic(SymbolicExpr::variable("x")),
        Value::Tensor(empty),
    ];
    let result = hcat_values(&values).unwrap();

    if let Value::SymbolicArray(array) = result {
        assert_eq!(array.shape, vec![1, 1]);
        assert_eq!(
            array
                .data()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            vec!["x"]
        );
    } else {
        panic!("Expected symbolic array result");
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_hcat_values_normalizes_one_dimensional_symbolic_array_as_row() {
    let array = SymbolicArray::new(
        vec![SymbolicExpr::variable("y"), SymbolicExpr::variable("z")],
        vec![2],
    )
    .unwrap();
    let values = vec![
        Value::Symbolic(SymbolicExpr::variable("x")),
        Value::SymbolicArray(array),
    ];
    let result = hcat_values(&values).unwrap();

    if let Value::SymbolicArray(array) = result {
        assert_eq!(array.shape, vec![1, 3]);
        assert_eq!(
            array
                .data()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            vec!["x", "y", "z"]
        );
    } else {
        panic!("Expected symbolic array result");
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_hcat_values_normalizes_one_dimensional_empty_symbolic_array_as_empty_row() {
    let empty = SymbolicArray::new(vec![], vec![0]).unwrap();
    let values = vec![
        Value::Symbolic(SymbolicExpr::variable("x")),
        Value::SymbolicArray(empty),
    ];
    let result = hcat_values(&values).unwrap();

    if let Value::SymbolicArray(array) = result {
        assert_eq!(array.shape, vec![1, 1]);
        assert_eq!(
            array
                .data()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            vec!["x"]
        );
    } else {
        panic!("Expected symbolic array result");
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_hcat_values_preserves_trailing_symbolic_dimensions() {
    let left = SymbolicArray::new(
        vec![SymbolicExpr::variable("a1"), SymbolicExpr::variable("a2")],
        vec![1, 1, 2],
    )
    .unwrap();
    let right = SymbolicArray::new(
        vec![SymbolicExpr::variable("b1"), SymbolicExpr::variable("b2")],
        vec![1, 1, 2],
    )
    .unwrap();
    let result = hcat_values(&[Value::SymbolicArray(left), Value::SymbolicArray(right)])
        .expect("symbolic hcat");

    if let Value::SymbolicArray(array) = result {
        assert_eq!(array.shape, vec![1, 2, 2]);
        assert_eq!(
            array
                .data()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            vec!["a1", "b1", "a2", "b2"]
        );
    } else {
        panic!("Expected symbolic array result");
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_hcat_values_preserves_nd_column_major_order_with_multiple_rows() {
    let left = SymbolicArray::new(
        vec![
            SymbolicExpr::variable("a1"),
            SymbolicExpr::variable("a2"),
            SymbolicExpr::variable("a3"),
            SymbolicExpr::variable("a4"),
        ],
        vec![2, 1, 2],
    )
    .unwrap();
    let right = SymbolicArray::new(
        vec![
            SymbolicExpr::variable("b1"),
            SymbolicExpr::variable("b2"),
            SymbolicExpr::variable("b3"),
            SymbolicExpr::variable("b4"),
        ],
        vec![2, 1, 2],
    )
    .unwrap();
    let result = hcat_values(&[Value::SymbolicArray(left), Value::SymbolicArray(right)])
        .expect("symbolic hcat");

    if let Value::SymbolicArray(array) = result {
        assert_eq!(array.shape, vec![2, 2, 2]);
        assert_eq!(
            array
                .data()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            vec!["a1", "a2", "b1", "b2", "a3", "a4", "b3", "b4"]
        );
    } else {
        panic!("Expected symbolic array result");
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_hcat_values_rejects_trailing_symbolic_dimension_mismatch() {
    let left = SymbolicArray::new(
        vec![SymbolicExpr::variable("a1"), SymbolicExpr::variable("a2")],
        vec![1, 1, 2],
    )
    .unwrap();
    let right = SymbolicArray::new(
        vec![
            SymbolicExpr::variable("b1"),
            SymbolicExpr::variable("b2"),
            SymbolicExpr::variable("b3"),
        ],
        vec![1, 1, 3],
    )
    .unwrap();

    assert!(hcat_values(&[Value::SymbolicArray(left), Value::SymbolicArray(right)]).is_err());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_vcat_values_scalars() {
    let values = vec![Value::Num(1.0), Value::Num(2.0)];
    let result = vcat_values(&values).unwrap();

    if let Value::Tensor(m) = result {
        assert_eq!(m.rows(), 2);
        assert_eq!(m.cols(), 1);
        assert_eq!(m.as_f64_slice().expect("double result"), &[1.0, 2.0]);
    } else {
        panic!("Expected matrix result");
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_vcat_values_mixed_symbolic_numeric() {
    let values = vec![
        Value::Symbolic(SymbolicExpr::variable("dA")),
        Value::Num(95.0),
        Value::Num(0.0),
    ];
    let result = vcat_values(&values).unwrap();

    if let Value::SymbolicArray(array) = result {
        assert_eq!(array.shape, vec![3, 1]);
        assert_eq!(
            array
                .data()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            vec!["dA", "95", "0"]
        );
    } else {
        panic!("Expected symbolic array result");
    }
}

#[test]
fn floating_concatenation_preserves_native_single_and_layout() {
    let single_row = Tensor::from_f32(vec![1.0, 2.0], vec![1, 2]).unwrap();
    let double_row = Tensor::new(vec![3.25, 4.5], vec![1, 2]).unwrap();
    let vertical = vcat_matrices(&single_row, &double_row).unwrap();
    assert_eq!(vertical.shape(), &[2, 2]);
    assert_eq!(
        vertical.into_numeric_storage().unwrap(),
        NumericStorage::F32(vec![1.0, 3.25, 2.0, 4.5])
    );

    let single_column = Tensor::from_f32(vec![1.0, 2.0], vec![2, 1]).unwrap();
    let double_column = Tensor::new(vec![3.25, 4.5], vec![2, 1]).unwrap();
    let horizontal = hcat_matrices(&single_column, &double_column).unwrap();
    assert_eq!(horizontal.shape(), &[2, 2]);
    assert_eq!(
        horizontal.into_numeric_storage().unwrap(),
        NumericStorage::F32(vec![1.0, 2.0, 3.25, 4.5])
    );
}

#[test]
fn all_neutral_double_operands_return_empty_matrix() {
    let empty = Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap());
    let Value::Tensor(horizontal) = hcat_values(&[empty.clone(), empty.clone()]).unwrap() else {
        panic!("expected horizontal empty tensor");
    };
    let Value::Tensor(vertical) = vcat_values(&[empty.clone(), empty]).unwrap() else {
        panic!("expected vertical empty tensor");
    };
    assert_eq!(horizontal.shape(), &[0, 0]);
    assert_eq!(vertical.shape(), &[0, 0]);
    assert!(horizontal.is_empty());
    assert!(vertical.is_empty());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_vcat_values_preserves_trailing_symbolic_dimensions() {
    let top = SymbolicArray::new(
        vec![SymbolicExpr::variable("a1"), SymbolicExpr::variable("a2")],
        vec![1, 1, 2],
    )
    .unwrap();
    let bottom = SymbolicArray::new(
        vec![SymbolicExpr::variable("b1"), SymbolicExpr::variable("b2")],
        vec![1, 1, 2],
    )
    .unwrap();
    let result = vcat_values(&[Value::SymbolicArray(top), Value::SymbolicArray(bottom)])
        .expect("symbolic vcat");

    if let Value::SymbolicArray(array) = result {
        assert_eq!(array.shape, vec![2, 1, 2]);
        assert_eq!(
            array
                .data()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            vec!["a1", "b1", "a2", "b2"]
        );
    } else {
        panic!("Expected symbolic array result");
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn direct_matrix_concatenation_preserves_leftmost_integer_storage() {
    let left = Tensor::new_integer(
        runmat_value::IntegerStorage::U64(vec![u64::MAX, 9_223_372_036_854_775_808]),
        vec![2, 1],
    )
    .expect("left integer tensor");
    let right = Tensor::new(vec![3.5, 4.5], vec![2, 1]).expect("right double tensor");

    let horizontal = hcat_matrices(&left, &right).expect("integer hcat");
    assert_eq!(horizontal.shape(), &[2, 2]);
    assert_eq!(
        horizontal.integer_storage(),
        Some(&runmat_value::IntegerStorage::U64(vec![
            u64::MAX,
            9_223_372_036_854_775_808,
            4,
            5,
        ]))
    );

    let top = Tensor::new_integer(runmat_value::IntegerStorage::I8(vec![12, -8]), vec![1, 2])
        .expect("top integer tensor");
    let bottom = Tensor::new_integer(
        runmat_value::IntegerStorage::U64(vec![u64::MAX, 2]),
        vec![1, 2],
    )
    .expect("bottom integer tensor");
    let vertical = vcat_matrices(&top, &bottom).expect("integer vcat");
    assert_eq!(vertical.shape(), &[2, 2]);
    assert_eq!(
        vertical.integer_storage(),
        Some(&runmat_value::IntegerStorage::I8(vec![12, i8::MAX, -8, 2,]))
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn test_vcat_values_preserves_nd_column_major_order_with_multiple_columns() {
    let top = SymbolicArray::new(
        vec![
            SymbolicExpr::variable("a1"),
            SymbolicExpr::variable("a2"),
            SymbolicExpr::variable("a3"),
            SymbolicExpr::variable("a4"),
        ],
        vec![1, 2, 2],
    )
    .unwrap();
    let bottom = SymbolicArray::new(
        vec![
            SymbolicExpr::variable("b1"),
            SymbolicExpr::variable("b2"),
            SymbolicExpr::variable("b3"),
            SymbolicExpr::variable("b4"),
        ],
        vec![1, 2, 2],
    )
    .unwrap();
    let result = vcat_values(&[Value::SymbolicArray(top), Value::SymbolicArray(bottom)])
        .expect("symbolic vcat");

    if let Value::SymbolicArray(array) = result {
        assert_eq!(array.shape, vec![2, 2, 2]);
        assert_eq!(
            array
                .data()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            vec!["a1", "b1", "a2", "b2", "a3", "b3", "a4", "b4"]
        );
    } else {
        panic!("Expected symbolic array result");
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn direct_value_concatenation_preserves_exact_integer_scalars() {
    let row = hcat_values(&[
        Value::Int(runmat_value::IntValue::U64(9_223_372_036_854_775_808)),
        Value::Num(2.5),
        Value::Int(runmat_value::IntValue::U64(u64::MAX)),
    ])
    .expect("integer hcat values");
    let Value::Tensor(row) = row else {
        panic!("expected integer tensor row");
    };
    assert_eq!(row.shape(), &[1, 3]);
    assert_eq!(
        row.integer_storage(),
        Some(&runmat_value::IntegerStorage::U64(vec![
            9_223_372_036_854_775_808,
            3,
            u64::MAX,
        ]))
    );

    let column = vcat_values(&[
        Value::Int(runmat_value::IntValue::I16(-7)),
        Value::Num(40000.0),
        Value::Int(runmat_value::IntValue::U64(u64::MAX)),
    ])
    .expect("integer vcat values");
    let Value::Tensor(column) = column else {
        panic!("expected integer tensor column");
    };
    assert_eq!(column.shape(), &[3, 1]);
    assert_eq!(
        column.integer_storage(),
        Some(&runmat_value::IntegerStorage::I16(vec![
            -7,
            i16::MAX,
            i16::MAX,
        ]))
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn direct_value_concatenation_preserves_empty_integer_class() {
    let empty = Tensor::new_integer(runmat_value::IntegerStorage::U32(Vec::new()), vec![0, 0])
        .expect("empty integer tensor");

    let Value::Tensor(row) = hcat_values(&[Value::Tensor(empty.clone())]).expect("hcat empty")
    else {
        panic!("expected tensor");
    };
    assert_eq!(row.shape(), &[0, 0]);
    assert_eq!(
        row.integer_storage(),
        Some(&runmat_value::IntegerStorage::U32(Vec::new()))
    );

    let Value::Tensor(column) = vcat_values(&[Value::Tensor(empty)]).expect("vcat empty") else {
        panic!("expected tensor");
    };
    assert_eq!(column.shape(), &[0, 0]);
    assert_eq!(
        column.integer_storage(),
        Some(&runmat_value::IntegerStorage::U32(Vec::new()))
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn string_concatenation_preserves_exact_uint64_scalar_text() {
    let maximum = Value::Int(runmat_value::IntValue::U64(u64::MAX));

    let Value::StringArray(horizontal) =
        hcat_values(&[Value::string("id".to_string()), maximum.clone()]).expect("hcat")
    else {
        panic!("expected string array");
    };
    assert_eq!(horizontal.shape, vec![1, 2]);
    assert_eq!(horizontal.data(), vec!["id", "18446744073709551615"]);

    let Value::StringArray(vertical) =
        vcat_values(&[Value::string("id".to_string()), maximum]).expect("vcat")
    else {
        panic!("expected string array");
    };
    assert_eq!(vertical.shape, vec![2, 1]);
    assert_eq!(vertical.data(), vec!["id", "18446744073709551615"]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn string_vertical_concatenation_stacks_each_column() {
    let top = runmat_value::StringArray::new(
        ["a", "b", "c", "d"].into_iter().map(String::from).collect(),
        vec![2, 2],
    )
    .unwrap();
    let bottom = runmat_value::StringArray::new(
        ["e", "f", "g", "h"].into_iter().map(String::from).collect(),
        vec![2, 2],
    )
    .unwrap();
    let Value::StringArray(output) =
        vcat_values(&[Value::StringArray(top), Value::StringArray(bottom)]).unwrap()
    else {
        panic!("expected string array")
    };
    assert_eq!(output.shape.as_slice(), &[4, 2]);
    assert_eq!(
        output
            .data()
            .iter()
            .map(|text| text.as_str().expect("present concatenated fixture"))
            .collect::<Vec<_>>(),
        ["a", "b", "e", "f", "c", "d", "g", "h"]
    );
}
