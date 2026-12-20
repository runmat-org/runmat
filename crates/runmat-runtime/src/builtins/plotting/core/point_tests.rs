use super::*;
use futures::executor::block_on;
use runmat_value::IntegerStorage;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn point_rgb_colors_keep_rank_one_rows_and_reject_rank_zero_matrices() {
    let row = Tensor::new(vec![0.25, 0.5, 0.75], vec![3]).unwrap();
    let arg = PointColorArg::from_value(
        Value::Tensor(row.clone()),
        &LineStyleParseOptions::scatter(),
    )
    .unwrap();
    let expected = Vec4::new(0.25, 0.5, 0.75, 1.0);
    assert!(matches!(arg, PointColorArg::Uniform(color) if color == expected));
    assert_eq!(
        convert_rgb_color_tensor(row, 2, "scatter").unwrap(),
        vec![expected; 2]
    );

    let scalar = Tensor::new(vec![0.5], Vec::new()).unwrap();
    let error = convert_rgb_color_tensor(scalar, 1, "scatter")
        .expect_err("rank-zero color input has no RGB columns");
    assert!(error
        .message()
        .contains("three (RGB) or four (RGBA) columns"));

    let matrix = Tensor::new(vec![0.25, 0.5, 0.5, 0.75, 0.75, 1.0], vec![2, 3]).unwrap();
    assert_eq!(
        block_on(async { convert_rgb_color_matrix(&Value::Tensor(matrix), 2, "scatter").unwrap() }),
        vec![expected, Vec4::new(0.5, 0.75, 1.0, 1.0)]
    );
}

#[test]
fn point_size_and_color_vectors_read_typed_integer_storage() {
    let sizes = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![4, 9]), vec![1, 2]).expect("sizes"),
    );
    let colors = Value::Tensor(
        Tensor::new_integer(IntegerStorage::I16(vec![7, 8]), vec![1, 2]).expect("colors"),
    );

    // The sync host projection must also work while an async setter is
    // being polled, without entering another executor.
    let size_px = block_on(async {
        convert_size_vector(&sizes, 2, "scatter").expect("sizes inside async transaction")
    });
    let color_values =
        block_on(convert_scalar_color_values_async(&colors, 2, "scatter")).expect("colors");

    assert_eq!(size_px.len(), 2);
    assert_eq!(color_values, vec![7.0, 8.0]);
}

#[test]
fn point_scalar_helpers_accept_typed_integer_without_double_mirror() {
    let scalar = Tensor::new_integer(IntegerStorage::U16(vec![12]), vec![1, 1]).expect("scalar");
    let value = Value::Tensor(scalar);

    assert!(is_scalar_numeric(&value));
    assert!(matches!(
        PointColorArg::from_value(value, &LineStyleParseOptions::scatter()).expect("color"),
        PointColorArg::ScalarValues(Value::Tensor(_))
    ));
}
