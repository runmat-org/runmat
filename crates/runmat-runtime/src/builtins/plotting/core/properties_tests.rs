use super::*;
use runmat_value::IntegerStorage;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn surface_property_rank_boundaries_keep_host_grid_geometry() {
    let scalar = Value::Tensor(Tensor::new(vec![7.0], Vec::new()).unwrap());
    assert!(surface_coordinate_data_from_value(&scalar, "XData", "set").is_err());
    assert!(surface_z_grid_from_value(&scalar, 1, 1, "set").is_err());

    let vector = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![4]).unwrap());
    let SurfaceCoordinateData::Vector(coordinates) =
        surface_coordinate_data_from_value(&vector, "XData", "set").unwrap()
    else {
        panic!("rank-one coordinates must stay a vector")
    };
    assert_eq!(coordinates, vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        surface_z_grid_from_value(&vector, 2, 2, "set").unwrap(),
        vec![vec![1.0, 2.0], vec![3.0, 4.0]]
    );
}

#[test]
fn label_strings_preserve_exact_uint64_text() {
    let labels = label_strings_from_value(
        &Value::Int(runmat_value::IntValue::U64(u64::MAX)),
        "legend",
        "labels",
    )
    .expect("labels");
    assert_eq!(labels, vec!["18446744073709551615"]);
    let unicode = Value::CharArray(CharArray::new_row("🦀"));
    assert_eq!(
        ValidatedStyleValue::new(&unicode, "set")
            .unwrap()
            .text()
            .as_deref(),
        Some("🦀")
    );
    let malformed = Value::CharArray(
        CharArray::from_code_units(vec![runmat_value::Utf16CodeUnit::from_raw(0xd800)], 1, 1)
            .unwrap(),
    );
    let Err(error) = ValidatedStyleValue::new(&malformed, "set") else {
        panic!("malformed text must fail before a mutation callback")
    };
    assert!(error
        .source
        .as_deref()
        .unwrap()
        .downcast_ref::<runmat_value::Utf16DecodeError>()
        .is_some());
    assert!(!super::super::style::value_text_equals_ascii(
        &malformed, "on", true
    ));
    let padded = Value::CharArray(CharArray::new_row("\u{2003} On\t"));
    assert!(super::super::style::value_text_equals_ascii(
        &padded, "on", true
    ));
}

#[test]
fn numeric_property_helpers_read_typed_integer_storage() {
    let aspect_tensor =
        Tensor::new_integer(IntegerStorage::U16(vec![1, 2, 3]), vec![1, 3]).expect("aspect");
    let aspect = Value::Tensor(aspect_tensor);
    let position_tensor =
        Tensor::new_integer(IntegerStorage::U32(vec![10, 20, 300, 200]), vec![1, 4])
            .expect("position");
    let position = Value::Tensor(position_tensor);
    let text_tensor =
        Tensor::new_integer(IntegerStorage::I16(vec![-2, 5, 9]), vec![1, 3]).expect("text");
    let text = Value::Tensor(text_tensor);

    assert_eq!(
        data_aspect_ratio_from_value(&aspect, "daspect").expect("aspect"),
        [1.0, 2.0, 3.0]
    );
    assert_eq!(
        parse_figure_position(&position, "figure").expect("position"),
        [10.0, 20.0, 300.0, 200.0]
    );
    let parsed = parse_text_position(&text, "text").expect("text position");
    assert_eq!(parsed, glam::Vec3::new(-2.0, 5.0, 9.0));

    let zdata =
        Tensor::new_integer(IntegerStorage::I16(vec![1, 2, 3, 4]), vec![2, 2]).expect("zdata");
    let zgrid = surface_z_grid_from_value(&Value::Tensor(zdata), 2, 2, "surf").expect("zdata");
    assert_eq!(zgrid, vec![vec![1.0, 2.0], vec![3.0, 4.0]]);

    let scalar = Tensor::new_integer(IntegerStorage::U16(vec![7]), vec![1, 1]).expect("scalar");
    let scalar = Value::Tensor(scalar);
    assert_eq!(scalar_numeric_value(&scalar), Some(7.0));
    assert_eq!(handle_scalar(&scalar, "plot").expect("handle"), 7.0);

    let empty_labels =
        Tensor::new_integer(IntegerStorage::U16(Vec::new()), vec![1, 0]).expect("empty labels");
    assert_eq!(
        tick_labels_from_value(&Value::Tensor(empty_labels), "xticklabels").expect("labels"),
        Vec::<String>::new()
    );
}
