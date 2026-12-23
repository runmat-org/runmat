use super::*;

fn run(value: impl std::future::Future<Output = BuiltinResult<Value>>) -> BuiltinResult<Value> {
    futures::executor::block_on(value)
}

#[test]
fn imfinfo_reports_png_dimensions() {
    let _guard = runmat_filesystem::provider_override_lock();
    let root = tempfile::TempDir::new().unwrap();
    let path = root.path().join("image.png");
    let image = image::RgbImage::from_pixel(3, 2, image::Rgb([1, 2, 3]));
    image.save(&path).unwrap();
    let value = run(imfinfo_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            path_to_string(&path).into(),
        )]),
    ))
    .unwrap();
    match value {
        Value::Struct(st) => {
            assert_eq!(st.fields.get("Width"), Some(&Value::Num(3.0)));
            assert_eq!(st.fields.get("Height"), Some(&Value::Num(2.0)));
            assert_eq!(st.fields.get("Format"), Some(&char_value("png")));
        }
        other => panic!("unexpected value {other:?}"),
    }
}

#[test]
fn supported_format_adds_extension_only_when_original_path_is_missing() {
    let _guard = runmat_filesystem::provider_override_lock();
    let root = tempfile::TempDir::new().unwrap();
    let bare = root.path().join("sample");
    let with_extension = root.path().join("sample.png");
    let image = image::RgbImage::from_pixel(3, 2, image::Rgb([1, 2, 3]));
    image.save(&with_extension).unwrap();
    let info = run(imfinfo_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String(path_to_string(&bare).into()),
            Value::String("png".into()),
        ]),
    ))
    .unwrap();
    let Value::Struct(fields) = info else {
        panic!("expected metadata struct")
    };
    assert_eq!(
        fields.fields.get("Filename"),
        Some(&char_value(&path_to_string(&with_extension)))
    );
    assert_eq!(fields.fields.get("Width"), Some(&Value::Num(3.0)));

    std::fs::copy(&with_extension, &bare).unwrap();
    let info = run(imfinfo_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String(path_to_string(&bare).into()),
            Value::String("png".into()),
        ]),
    ))
    .unwrap();
    let Value::Struct(fields) = info else {
        panic!("expected metadata struct")
    };
    assert_eq!(
        fields.fields.get("Filename"),
        Some(&char_value(&path_to_string(&bare)))
    );

    let upper = root.path().join("upper.PNG");
    std::fs::copy(&with_extension, &upper).unwrap();
    let info = run(imfinfo_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String(path_to_string(&root.path().join("upper")).into()),
            Value::String("PNG".into()),
        ]),
    ))
    .unwrap();
    let Value::Struct(fields) = info else {
        panic!("expected metadata struct")
    };
    assert_eq!(
        fields.fields.get("Filename"),
        Some(&char_value(&path_to_string(&upper)))
    );
}

#[test]
fn invalid_output_and_format_precede_missing_file_read() {
    let root = tempfile::TempDir::new().unwrap();
    let missing = Value::String(path_to_string(&root.path().join("missing.png")).into());
    let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let error = run(imfinfo_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![missing.clone()]),
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), IMFINFO_ERROR_OUTPUTS.identifier);
    drop(_outputs);
    let error = run(imfinfo_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            missing,
            Value::String("not_an_image_format".into()),
        ]),
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), IMFINFO_ERROR_FORMAT.identifier);
}

#[test]
fn nontext_path_rejects_before_filesystem_access() {
    let error = run(imfinfo_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(42.0)]),
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), IMFINFO_ERROR_ARGUMENT.identifier);
}
