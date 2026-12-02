//! Display and property enumeration of the live settings hierarchy.
use super::*;
use crate::context::settings::language::{display_lines, property_names};

async fn add_group(runtime: &RuntimeContext, parent: &RootedValue, extra: &[Value]) -> RootedValue {
    let mut values = vec![parent.value().clone()];
    values.extend_from_slice(extra);
    add_group_builtin(Some(runtime.clone()), args(runtime, &values))
        .await
        .unwrap()
}
async fn add_setting(
    runtime: &RuntimeContext,
    parent: &RootedValue,
    extra: &[Value],
) -> RootedValue {
    let mut values = vec![parent.value().clone()];
    values.extend_from_slice(extra);
    add_setting_builtin(Some(runtime.clone()), args(runtime, &values))
        .await
        .unwrap()
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn settings_display_lists_visible_children_and_value_layers() {
    block_on(async {
        let (runtime, _host) = runtime();
        let root = settings_builtin(Some(runtime.clone()), args(&runtime, &[]))
            .await
            .unwrap();
        assert_eq!(
            display_lines(&runtime, root.value())
                .await
                .unwrap()
                .unwrap(),
            vec![
                "  SettingsGroup with properties:".to_owned(),
                String::new(),
                "    matlab: [1×1 SettingsGroup]".to_owned(),
            ]
        );
        let tool = add_group(&runtime, &root, &[Value::string("tool")]).await;
        add_group(&runtime, &tool, &[Value::string("appearance")]).await;
        add_group(
            &runtime,
            &tool,
            &[
                Value::string("internal"),
                Value::string("Hidden"),
                Value::Bool(true),
            ],
        )
        .await;
        let width = add_setting(
            &runtime,
            &tool,
            &[
                Value::string("MaxWidth"),
                Value::string("PersonalValue"),
                Value::Num(75.0),
            ],
        )
        .await;
        add_setting(
            &runtime,
            &tool,
            &[
                Value::string("Secret"),
                Value::string("Hidden"),
                Value::Bool(true),
            ],
        )
        .await;

        assert_eq!(
            display_lines(&runtime, root.value())
                .await
                .unwrap()
                .unwrap(),
            vec![
                "  SettingsGroup with properties:".to_owned(),
                String::new(),
                "    matlab: [1×1 SettingsGroup]".to_owned(),
                "      tool: [1×1 SettingsGroup]".to_owned(),
            ]
        );
        assert_eq!(
            display_lines(&runtime, tool.value())
                .await
                .unwrap()
                .unwrap(),
            vec![
                "  SettingsGroup 'tool' with properties:".to_owned(),
                String::new(),
                "    appearance: [1×1 SettingsGroup]".to_owned(),
                "      MaxWidth: [1×1 Setting]".to_owned(),
            ]
        );
        let expected = |active: &str, temporary: &str| {
            vec![
                "  Setting 'tool.MaxWidth' with properties:".to_owned(),
                String::new(),
                format!("          ActiveValue: {active}"),
                format!("       TemporaryValue: {temporary}"),
                "        PersonalValue: 75".to_owned(),
                "    InstallationValue: <no value>".to_owned(),
                "         FactoryValue: <no value>".to_owned(),
            ]
        };
        assert_eq!(
            display_lines(&runtime, width.value())
                .await
                .unwrap()
                .unwrap(),
            expected("75", "<no value>")
        );
        store(&runtime, &width, "TemporaryValue", Value::Num(80.0)).await;
        assert_eq!(
            display_lines(&runtime, width.value())
                .await
                .unwrap()
                .unwrap(),
            expected("80", "80")
        );

        assert_eq!(
            property_names(&runtime, tool.value())
                .await
                .unwrap()
                .unwrap(),
            vec!["appearance".to_owned(), "MaxWidth".to_owned()]
        );
        assert_eq!(
            property_names(&runtime, width.value())
                .await
                .unwrap()
                .unwrap(),
            vec![
                "ActiveValue",
                "TemporaryValue",
                "PersonalValue",
                "InstallationValue",
                "FactoryValue"
            ]
        );
        // Values that are not settings receivers keep their own renderer.
        assert!(display_lines(&runtime, &Value::Num(1.0)).await.is_none());
    });
}
