use super::*;

fn code_coverage_plugin_for_folder(
    runtime: Option<crate::context::RuntimeContext>,
    args: Vec<Value>,
) -> BuiltinResult<crate::execution::RootedValue> {
    super::code_coverage_plugin_for_folder(
        runtime,
        crate::execution::RootedValues::new(args)
            .map_err(|error| error.into_runtime_error())?
            .into(),
    )
}

#[test]
fn coverage_plugin_preserves_folder_policy() {
    let plugin = code_coverage_plugin_for_folder(
        None,
        vec![
            Value::String("src".into()),
            Value::String("IncludingSubfolders".into()),
            Value::Bool(true),
        ],
    )
    .unwrap();
    let Value::Object(plugin) = plugin.value() else {
        panic!("coverage plugin must be an object");
    };
    assert!(plugin
        .class_name()
        .is(runmat_types::standard::UNIT_TEST_CODE_COVERAGE_PLUGIN));
    assert_eq!(
        plugin.properties().get("IncludingSubfolders"),
        Some(&Value::Bool(true))
    );
}

#[test]
fn character_row_option_name_is_recognized() {
    let option = runmat_value::CharArray::new_row("IncludingSubfolders");
    let plugin = code_coverage_plugin_for_folder(
        None,
        vec![
            Value::String("src".into()),
            Value::CharArray(option),
            Value::Bool(true),
        ],
    )
    .unwrap();
    let Value::Object(plugin) = plugin.value() else {
        panic!("coverage plugin must be an object");
    };
    assert_eq!(
        plugin.properties().get("IncludingSubfolders"),
        Some(&Value::Bool(true))
    );
}

#[test]
fn unsupported_options_are_not_silently_recorded_as_folders() {
    for name in ["Producing", "MetricLevel", "Filter"] {
        for value in [
            Value::String(name.into()),
            Value::CharArray(runmat_value::CharArray::new_row(name)),
        ] {
            let error = code_coverage_plugin_for_folder(
                None,
                vec![
                    Value::String("src".into()),
                    value,
                    Value::String("ignored".into()),
                ],
            )
            .unwrap_err();
            assert_eq!(
                error.identifier(),
                Some("RunMat:Testing:UnsupportedPluginOption")
            );
        }
    }
}

#[test]
fn dangling_supported_option_is_not_a_folder() {
    let error = code_coverage_plugin_for_folder(
        None,
        vec![
            Value::String("src".into()),
            Value::String("IncludingSubfolders".into()),
        ],
    )
    .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:Testing:InvalidPlugin"));
}

#[test]
fn first_folder_may_have_an_option_spelling_and_later_folder_options_still_work() {
    let plugin = code_coverage_plugin_for_folder(
        None,
        vec![
            Value::String("Filter".into()),
            Value::String("src".into()),
            Value::String("IncludingSubfolders".into()),
            Value::Bool(true),
        ],
    )
    .unwrap();
    let Value::Object(plugin) = plugin.value() else {
        panic!("coverage plugin must be an object");
    };
    let Some(Value::StringArray(folders)) = plugin.properties().get("Folders") else {
        panic!("folder array must be retained");
    };
    assert_eq!(
        folders.data(),
        vec!["Filter".to_string(), "src".to_string()]
    );
    assert_eq!(
        plugin.properties().get("IncludingSubfolders"),
        Some(&Value::Bool(true))
    );
}
