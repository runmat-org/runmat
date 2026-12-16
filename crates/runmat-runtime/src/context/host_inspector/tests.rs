use super::*;
#[test]
fn inspector_wire_shapes_are_exact() {
    let open = PropertyInspectorRequest::Open {
        types: vec!["figure".into()],
        properties: vec![PropertyInspectorRow {
            name: "Name".into(),
            value: None,
            editable: true,
        }],
    };
    assert_eq!(
        serde_json::to_value(&open).unwrap(),
        serde_json::json!({"kind":"open","types":["figure"],"properties":[{"name":"Name","value":null,"editable":true}]})
    );
    assert_eq!(
        serde_json::to_value(PropertyInspectorRequest::Close).unwrap(),
        serde_json::json!({"kind":"close"})
    );
    assert!(serde_json::from_value::<PropertyInspectorResponse>(
        serde_json::json!({"kind":"shown","extra":1})
    )
    .is_err());
    assert_eq!(
        serde_json::from_value::<PropertyInspectorResponse>(serde_json::json!({"kind":"closed"}))
            .unwrap(),
        PropertyInspectorResponse::Closed
    );
}

#[test]
fn inspector_values_become_language_values() {
    let parse = |json: serde_json::Value| {
        serde_json::from_value::<PropertyInspectorValue>(json)
            .unwrap()
            .into_value()
            .unwrap()
    };
    assert_eq!(
        parse(serde_json::json!("on")),
        runmat_value::Value::from("on")
    );
    assert_eq!(parse(serde_json::json!(2.5)), runmat_value::Value::Num(2.5));
    assert_eq!(
        parse(serde_json::json!(true)),
        runmat_value::Value::Bool(true)
    );
    assert_eq!(
        parse(serde_json::json!([1, 0, 0])),
        runmat_value::Value::Tensor(
            runmat_value::Tensor::new(vec![1.0, 0.0, 0.0], vec![1, 3]).unwrap()
        )
    );
    for refused in [
        serde_json::json!(null),
        serde_json::json!({"a": 1}),
        serde_json::json!(["x"]),
    ] {
        assert!(serde_json::from_value::<PropertyInspectorValue>(refused).is_err());
    }
}
