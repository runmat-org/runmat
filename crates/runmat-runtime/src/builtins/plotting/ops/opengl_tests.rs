use super::*;

#[test]
fn opengl_info_reports_renderer_struct() {
    let value = opengl_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "info".into(),
        )]),
    )
    .unwrap();
    let Value::Struct(st) = value else {
        panic!("expected info struct");
    };
    assert_eq!(
        st.fields.get("Renderer"),
        Some(&Value::String("runmat-plot".into()))
    );
    assert_eq!(st.fields.get("Software"), Some(&Value::Bool(false)));
}

#[test]
fn opengl_accepts_compatibility_modes() {
    let scalar = runmat_value::StringArray::new(vec!["info".into()], vec![1, 1]).unwrap();
    assert!(matches!(
        opengl_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::StringArray(
                scalar
            )])
        )
        .unwrap(),
        Value::Struct(_)
    ));
    let paged = runmat_value::CharArray::from_unicode_scalars_with_shape(
        "info".chars().collect(),
        vec![1, 2, 2],
    )
    .unwrap();
    let error = opengl_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::CharArray(paged)]),
    )
    .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:opengl:InvalidArgument"));
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    assert_eq!(
        opengl_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(Vec::new())
        )
        .unwrap(),
        Value::String("hardware".into())
    );
    assert_eq!(
        opengl_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
                "software".into()
            )])
        )
        .unwrap(),
        Value::String("software".into())
    );
    assert_eq!(
        opengl_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
                "hardwarebasic".into()
            )])
        )
        .unwrap(),
        Value::String("hardwarebasic".into())
    );
    assert_eq!(
        opengl_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::String("save".into()),
                Value::String("hardware".into())
            ])
        )
        .unwrap(),
        Value::String("ok".into())
    );
    assert_eq!(
        opengl_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::String("save".into()),
                Value::String("none".into())
            ])
        )
        .unwrap(),
        Value::String("ok".into())
    );
}
