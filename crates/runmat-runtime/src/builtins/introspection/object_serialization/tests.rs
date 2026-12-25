use super::*;
use futures::executor::block_on;
use runmat_value::{IntValue, IntegerStorage, StructArray, Tensor};

use tempfile::tempdir;

fn structure(field: &str, value: Value) -> StructValue {
    let mut structure = runmat_value::UnboundedStructValueBuilder::new();
    structure.insert(field, value);
    structure.finish()
}

#[test]
fn loadobj_preserves_nested_integer_payloads_without_materialization() {
    let mut payload = runmat_value::UnboundedStructValueBuilder::new();
    payload.insert("scalar", Value::Int(IntValue::U64(u64::MAX)));
    payload.insert(
        "array",
        Value::Tensor(
            Tensor::new_integer(IntegerStorage::I64(vec![i64::MIN, i64::MAX]), vec![2, 1])
                .expect("integer payload"),
        ),
    );
    let restored = block_on(loadobj_builtin(Value::Struct(payload.finish()))).expect("loadobj");
    let Value::Struct(restored) = restored.value() else {
        panic!("expected structure payload");
    };
    assert_eq!(
        restored.fields.get("scalar"),
        Some(&Value::Int(IntValue::U64(u64::MAX)))
    );
    let Value::Tensor(array) = restored.fields.get("array").expect("array") else {
        panic!("expected integer array");
    };
    assert_eq!(
        array.integer_storage(),
        Some(&IntegerStorage::I64(vec![i64::MIN, i64::MAX]))
    );
}

#[test]
fn loadobj_preserves_empty_and_nd_structure_arrays() {
    let empty = StructArray::with_fields(vec!["payload".into()], Vec::new(), vec![0, 2, 3])
        .expect("empty structure array");
    let saved = block_on(loadobj_builtin(Value::StructArray(empty))).expect("restore empty array");
    let Value::StructArray(saved) = saved.value() else {
        panic!("expected typed empty structure array");
    };
    assert_eq!(saved.shape(), [0, 2, 3]);
    assert_eq!(
        saved
            .field_names()
            .map(ToOwned::to_owned)
            .collect::<Vec<_>>(),
        ["payload"]
    );

    let elements = (0..4)
        .map(|index| structure("payload", Value::Int(IntValue::U64(index))))
        .collect();
    let array = StructArray::with_fields(vec!["payload".into()], elements, vec![2, 1, 2])
        .expect("N-D structure array");
    let restored = block_on(loadobj_builtin(Value::StructArray(array))).expect("restore");
    let Value::StructArray(restored) = restored.value() else {
        panic!("expected typed N-D structure array");
    };
    assert_eq!(restored.shape(), [2, 1, 2]);
    for (index, element) in restored.elements().enumerate() {
        assert_eq!(
            element.fields.get("payload"),
            Some(&Value::Int(IntValue::U64(index as u64)))
        );
    }
}

#[test]
fn loadobj_preserves_nested_value_and_handle_objects() {
    let mut value_object = runmat_value::UnboundedObjectBuilder::new("NestedValue");
    value_object.insert("payload".into(), Value::Int(IntValue::U64(u64::MAX)));

    let mut handle_object = runmat_value::UnboundedObjectBuilder::new("NestedHandle");
    handle_object.insert("payload".into(), Value::String("entry".into()));
    let target =
        runmat_gc::gc_allocate(Value::Object(handle_object.finish())).expect("handle target");
    let handle = Value::HandleObject(runmat_value::HandleRef {
        class_name: "NestedHandle".into(),
        target,
        valid: true,
    });

    let array = StructArray::with_fields(
        vec!["payload".into()],
        vec![
            structure("payload", Value::Object(value_object.finish())),
            structure("payload", handle),
        ],
        vec![2, 1],
    )
    .expect("structure array");
    let restored = block_on(loadobj_builtin(Value::StructArray(array))).expect("restore");
    let Value::StructArray(restored) = restored.value() else {
        panic!("expected typed structure array");
    };
    assert!(matches!(
        restored.get_linear(0).unwrap().fields.get("payload"),
        Some(Value::Object(object)) if object.class_name().display_name() == "NestedValue"
    ));
    let Some(Value::HandleObject(handle)) = restored.get_linear(1).unwrap().fields.get("payload")
    else {
        panic!("expected nested handle object");
    };
    assert_eq!(handle.class_name.display_name(), "NestedHandle");
    assert!(runmat_gc::gc_with_value(&handle.target, |target| {
        matches!(target, Value::Object(object)
                if object.property("payload") == Some(&Value::String("entry".into())))
    })
    .expect("live handle target"));
}

#[test]
fn loadobj_reports_nested_depth() {
    let mut nested = Value::Num(1.0);
    for _ in 0..=MAX_SERIALIZATION_DEPTH {
        nested = Value::Struct(structure("next", nested));
    }
    let array = StructArray::with_fields(
        vec!["payload".into()],
        vec![
            structure("payload", nested),
            structure("payload", Value::Num(2.0)),
        ],
        vec![2, 1],
    )
    .expect("structure array");
    let error =
        block_on(loadobj_builtin(Value::StructArray(array))).expect_err("nested depth must fail");
    assert_eq!(error.identifier(), SERIALIZATION_ERROR_RECURSION.identifier);
}

#[test]
fn loadobj_plain_integer_passthrough_is_declared_and_mode_gated() {
    assert_eq!(LOADOBJ_INTEGER_CAPABILITIES.len(), 2);
    assert_eq!(LOADOBJ_EXTENSIONS.len(), 1);
    let value = Value::Int(IntValue::U64(u64::MAX));
    let runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    assert_eq!(
        block_on(loadobj_builtin(value.clone()))
            .expect("RunMat passthrough")
            .value(),
        &value
    );
    drop(runmat);
    let strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = block_on(loadobj_builtin(value)).expect_err("strict mode must reject");
    drop(strict);
    assert_eq!(
        error.identifier(),
        LOADOBJ_PASSTHROUGH_EXTENSION.error_identifier
    );
}

#[test]
fn loadobj_accepts_typed_struct_arrays_in_compatibility_mode() {
    let array = StructArray::with_fields(
        vec!["payload".into()],
        vec![
            structure("payload", Value::Num(1.0)),
            structure("payload", Value::Num(2.0)),
        ],
        vec![2, 1],
    )
    .unwrap();
    let strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let restored = block_on(loadobj_builtin(Value::StructArray(array.clone())))
        .expect("structure arrays are part of the compatible loadobj domain");
    drop(strict);
    assert_eq!(restored.value(), &Value::StructArray(array));
}

#[test]
fn saveobj_without_overload_returns_property_struct() {
    let mut object = runmat_value::UnboundedObjectBuilder::new("NoIdx");
    object.insert("x".to_string(), Value::Num(4.0));
    let saved = block_on(saveobj_builtin(Value::Object(object.finish()))).expect("saveobj");
    let Value::Struct(st) = saved.value() else {
        panic!("expected struct payload");
    };
    assert_eq!(st.fields.get("x"), Some(&Value::Num(4.0)));
}

#[test]
fn saveobj_dispatches_registered_method() {
    block_on(crate::register_test_classes_builtin()).expect("test classes");
    let mut object = runmat_value::UnboundedObjectBuilder::new("OverIdx");
    object.insert("k".to_string(), Value::Num(9.0));
    object.insert("nargs".to_string(), Value::Num(5.0));

    let saved = block_on(saveobj_builtin(Value::Object(object.finish()))).expect("saveobj");
    let Value::Struct(st) = saved.value() else {
        panic!("expected saveobj struct");
    };
    assert_eq!(st.fields.get("k"), Some(&Value::Num(9.0)));
    assert_eq!(
        st.fields.get("saved_by"),
        Some(&Value::String("OverIdx.saveobj".to_string().into()))
    );
}

#[test]
fn former_marker_fields_roundtrip_as_an_ordinary_mat_struct() {
    // Level5 stores text as char arrays; isolate ordinary-struct
    // classification from the format's existing string conversion.
    let mut fields = runmat_value::UnboundedStructValueBuilder::new();
    fields.insert(
        "__runmat_serialized_object_class__",
        Value::CharArray(runmat_value::CharArray::new_row("NotAnObject")),
    );
    fields.insert(
        "__runmat_serialized_object_kind__",
        Value::CharArray(runmat_value::CharArray::new_row("value")),
    );
    fields.insert(
        "__runmat_serialized_object_had_saveobj__",
        Value::Bool(true),
    );
    fields.insert("__runmat_serialized_object_payload__", Value::Num(7.0));
    let expected = Value::Struct(fields.finish());
    assert_eq!(
        block_on(loadobj_builtin(expected.clone()))
            .expect("direct loadobj preserves ordinary struct")
            .value(),
        &expected
    );
    let bytes = block_on(
        crate::builtins::io::mat::save::encode_workspace_to_mat_bytes(&[(
            "marker_fields".to_string(),
            expected.clone(),
        )]),
    )
    .expect("encode ordinary struct");
    let entries = crate::builtins::io::mat::load::decode_workspace_from_mat_bytes(&bytes)
        .expect("decode ordinary struct");
    assert_eq!(
        entries.value().0[0],
        ("marker_fields".to_string(), expected)
    );
}

#[test]
fn mat_roundtrip_calls_saveobj_and_loadobj() {
    block_on(crate::register_test_classes_builtin()).expect("test classes");
    // Typed MAT restoration admits only an actual compile-time builtin
    // issuance. The shared OverIdx registration is ordinary for other
    // tests; this fixture explicitly issues its builtin method catalog.
    let identity = runmat_types::StaticClassIdentity::new("OverIdx");
    let class = crate::class_registry::get_class(&identity.owned()).expect("OverIdx class");
    crate::class_registry::register_builtin_class(identity, class);
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("object_roundtrip.mat");

    let mut object = runmat_value::UnboundedObjectBuilder::new("OverIdx");
    object.insert("k".to_string(), Value::Num(13.0));
    object.insert("nargs".to_string(), Value::Num(2.0));

    let array_elements = [13.0, 22.0]
        .into_iter()
        .map(|number| {
            let mut element = runmat_value::UnboundedObjectBuilder::new("OverIdx");
            element.insert("k".to_owned(), Value::Num(number));
            Value::Object(element.finish())
        })
        .collect();
    let array = runmat_value::ObjectArray::new("OverIdx", array_elements, vec![2, 1])
        .expect("object array");
    let empty =
        runmat_value::ObjectArray::empty("OverIdx", vec![0, 2]).expect("empty object array");

    let bytes = block_on(
        crate::builtins::io::mat::save::encode_workspace_to_mat_bytes(&[
            ("obj".to_string(), Value::Object(object.finish())),
            ("array".to_string(), Value::ObjectArray(array)),
            ("empty".to_string(), Value::ObjectArray(empty)),
        ]),
    )
    .expect("encode");
    std::fs::write(&path, bytes).expect("write mat file");

    let entries =
        block_on(crate::builtins::io::mat::load::read_mat_file(&path)).expect("load mat file");
    let loaded = entries
        .value()
        .0
        .iter()
        .find(|(name, _)| name == "obj")
        .map(|(_, value)| value)
        .expect("obj entry");
    let Value::Object(restored_object) = loaded else {
        panic!("expected restored object");
    };
    assert_eq!(restored_object.class_name().display_name(), "OverIdx");
    assert_eq!(restored_object.property("k"), Some(&Value::Num(13.0)));
    assert_eq!(
        restored_object.property("loaded_by"),
        Some(&Value::String("OverIdx.loadobj".to_string().into()))
    );
    let loaded_array = entries
        .value()
        .0
        .iter()
        .find(|(name, _)| name == "array")
        .map(|(_, value)| value)
        .expect("array entry");
    let Value::ObjectArray(loaded_array) = loaded_array else {
        panic!("expected object array");
    };
    assert_eq!(loaded_array.shape(), &[2, 1]);
    let keys: Vec<_> = loaded_array
        .data()
        .iter()
        .map(|value| match value {
            Value::Object(object) => {
                assert_eq!(
                    object.property("loaded_by"),
                    Some(&Value::String("OverIdx.loadobj".to_string().into()))
                );
                object.property("k").cloned()
            }
            _ => panic!("expected restored object element"),
        })
        .collect();
    assert_eq!(keys, vec![Some(Value::Num(13.0)), Some(Value::Num(22.0))]);
    let loaded_empty = entries
        .value()
        .0
        .iter()
        .find(|(name, _)| name == "empty")
        .map(|(_, value)| value)
        .expect("empty entry");
    let Value::ObjectArray(loaded_empty) = loaded_empty else {
        panic!("expected empty object array");
    };
    assert_eq!(loaded_empty.shape(), &[0, 2]);
    assert_eq!(loaded_empty.class_name().display_name(), "OverIdx");

    let decoded = crate::builtins::io::mat::load::decode_workspace_from_mat_bytes(
        &std::fs::read(&path).unwrap(),
    )
    .expect("decode workspace bytes");
    let decoded_value = decoded
        .value()
        .0
        .iter()
        .find(|(name, _)| name == "obj")
        .map(|(_, value)| value)
        .expect("decoded obj entry");
    let Value::Object(decoded_object) = decoded_value else {
        panic!("expected decoded object");
    };
    assert_eq!(decoded_object.class_name().display_name(), "OverIdx");
    assert_eq!(
        decoded_object.property("loaded_by"),
        Some(&Value::String("OverIdx.loadobj".to_string().into()))
    );
}
