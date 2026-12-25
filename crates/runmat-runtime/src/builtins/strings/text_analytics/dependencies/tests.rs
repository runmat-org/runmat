use super::*;
use crate::builtins::strings::text_analytics::details::token_details_builtin;
use crate::builtins::strings::text_analytics::documents::tokenized_document_builtin;
use crate::builtins::table::{table_variable_names_from_object, table_variables};
use runmat_value::IntegerStorage;

fn run_tokenized(args: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(tokenized_document_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}

fn run_add_dependency(args: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(add_dependency_details_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}

fn run_token_details(value: Value) -> BuiltinResult<Value> {
    futures::executor::block_on(token_details_builtin(value))
}

fn object(value: Value) -> ObjectInstance {
    let Value::Object(object) = value else {
        panic!("expected object");
    };
    object
}

fn table_column(table: &ObjectInstance, name: &str) -> Value {
    table_variables(table)
        .expect("table variables")
        .fields
        .get(name)
        .cloned()
        .unwrap_or_else(|| panic!("missing table column {name}"))
}

fn string_column(table: &ObjectInstance, name: &str) -> Vec<String> {
    match table_column(table, name) {
        Value::StringArray(array) => array
            .data()
            .iter()
            .map(|text| text.as_str().expect("nonmissing test text").to_owned())
            .collect(),
        other => panic!("expected string column {name}, got {other:?}"),
    }
}

fn numeric_column(table: &ObjectInstance, name: &str) -> Vec<f64> {
    match table_column(table, name) {
        Value::Tensor(tensor) => tensor.materialize_f64(),
        other => panic!("expected numeric column {name}, got {other:?}"),
    }
}

fn poisoned_integer_vector(storage: IntegerStorage, cols: usize) -> Value {
    let tensor = Tensor::new_integer(storage, vec![1, cols]).expect("integer tensor");
    Value::Tensor(tensor)
}

#[test]
fn dependency_numeric_properties_read_typed_integer_storage_exactly() {
    let mut object = ObjectInstance::new(TOKENIZED_DOCUMENT_CLASS.to_string());
    object.replace_property_unbounded(
        HEAD_DETAILS_PROPERTY.to_string(),
        Value::Cell(
            CellArray::new(
                vec![poisoned_integer_vector(IntegerStorage::U16(vec![0, 1]), 2)],
                1,
                1,
            )
            .unwrap(),
        ),
    );
    object.replace_property_unbounded(
        "SentenceNumbers".to_string(),
        Value::Cell(
            CellArray::new(
                vec![poisoned_integer_vector(IntegerStorage::I16(vec![1, 2]), 2)],
                1,
                1,
            )
            .unwrap(),
        ),
    );

    assert_eq!(
        dependency_heads_from_object(&object, "tokenDetails")
            .expect("heads")
            .expect("stored"),
        vec![vec![0.0, 1.0]]
    );
    assert_eq!(
        sentence_numbers_from_object(&object, "addDependencyDetails")
            .expect("numbers")
            .expect("stored"),
        vec![vec![1.0, 2.0]]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn dependency_numeric_properties_preserve_row_vector_projection() {
    let row = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2]).unwrap());
    let mut object = ObjectInstance::new(TOKENIZED_DOCUMENT_CLASS.to_string());
    object.replace_property_unbounded(
        HEAD_DETAILS_PROPERTY.to_string(),
        Value::Cell(CellArray::new(vec![row.clone()], 1, 1).unwrap()),
    );
    object.replace_property_unbounded(
        "SentenceNumbers".to_string(),
        Value::Cell(CellArray::new(vec![row], 1, 1).unwrap()),
    );

    assert_eq!(
        dependency_heads_from_object(&object, "tokenDetails")
            .expect("heads")
            .expect("stored"),
        vec![vec![1.0, 2.0]]
    );
    assert_eq!(
        sentence_numbers_from_object(&object, "addDependencyDetails")
            .expect("numbers")
            .expect("stored"),
        vec![vec![1.0, 2.0]]
    );

    let scalar = Value::Tensor(Tensor::new(vec![1.0], vec![]).unwrap());
    object.replace_property_unbounded(
        HEAD_DETAILS_PROPERTY.to_string(),
        Value::Cell(CellArray::new(vec![scalar.clone()], 1, 1).unwrap()),
    );
    object.replace_property_unbounded(
        "SentenceNumbers".to_string(),
        Value::Cell(CellArray::new(vec![scalar], 1, 1).unwrap()),
    );
    assert!(dependency_heads_from_object(&object, "tokenDetails").is_err());
    assert!(sentence_numbers_from_object(&object, "addDependencyDetails").is_err());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_dependency_details_adds_head_dependency_and_sentence_columns() {
    let docs =
        run_tokenized(vec![Value::String("The dogs chase cats.".into())]).expect("tokenized");
    let updated = run_add_dependency(vec![docs]).expect("dependencies");
    let table = object(run_token_details(updated).expect("details"));

    assert_eq!(
        table_variable_names_from_object(&table).expect("names"),
        vec![
            "Token",
            "DocumentNumber",
            "SentenceNumber",
            "LineNumber",
            "Type",
            "Language",
            "Head",
            "Dependency"
        ]
    );
    assert_eq!(
        string_column(&table, "Token"),
        vec!["The", "dogs", "chase", "cats", "."]
    );
    assert_eq!(
        numeric_column(&table, "Head"),
        vec![2.0, 3.0, 0.0, 3.0, 3.0]
    );
    assert_eq!(
        string_column(&table, "Dependency"),
        vec!["det", "nsubj", "root", "obj", "punct"]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_dependency_details_respects_sentence_boundaries() {
    let docs =
        run_tokenized(vec![Value::String("Dogs run. Cats sleep.".into())]).expect("tokenized");
    let updated = run_add_dependency(vec![docs]).expect("dependencies");
    let table = object(run_token_details(updated).expect("details"));
    assert_eq!(
        numeric_column(&table, "Head"),
        vec![2.0, 0.0, 2.0, 5.0, 0.0, 5.0]
    );
    assert_eq!(
        string_column(&table, "Dependency"),
        vec!["nsubj", "root", "punct", "nsubj", "root", "punct"]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_dependency_details_rejects_options_and_bad_languages() {
    let docs = run_tokenized(vec![Value::String("dogs run".into())]).expect("tokenized");
    let err = run_add_dependency(vec![
        docs.clone(),
        Value::String("DiscardKnownValues".into()),
        Value::Bool(true),
    ])
    .expect_err("expected bad option");
    assert!(err
        .to_string()
        .contains("name-value options are not supported"));

    let mut unsupported = object(docs);
    unsupported.replace_property_unbounded("Language".into(), Value::String("fr".into()));
    let err =
        run_add_dependency(vec![Value::Object(unsupported)]).expect_err("unsupported language");
    assert!(err.to_string().contains("unsupported document language"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_dependency_details_rejects_malformed_sentence_numbers() {
    let docs = object(run_tokenized(vec![Value::String("dogs run".into())]).unwrap());
    let mut malformed = docs;
    malformed.replace_property_unbounded(
        "SentenceNumbers".to_string(),
        Value::Cell(
            CellArray::new(
                vec![Value::Tensor(Tensor::new(vec![1.0], vec![1, 1]).unwrap())],
                1,
                1,
            )
            .unwrap(),
        ),
    );
    let err = run_add_dependency(vec![Value::Object(malformed)]).expect_err("expected bad numbers");
    assert!(err.to_string().contains("SentenceNumbers entry"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn token_details_rejects_malformed_dependency_details() {
    let docs = object(run_tokenized(vec![Value::String("dogs run".into())]).unwrap());
    let mut malformed = docs.clone();
    malformed.replace_property_unbounded(
        HEAD_DETAILS_PROPERTY.to_string(),
        Value::Cell(
            CellArray::new(
                vec![Value::Tensor(Tensor::new(vec![0.0], vec![1, 1]).unwrap())],
                1,
                1,
            )
            .unwrap(),
        ),
    );
    malformed.replace_property_unbounded(
        DEPENDENCY_DETAILS_PROPERTY.to_string(),
        Value::Cell(
            CellArray::new(
                vec![Value::StringArray(
                    StringArray::new(vec!["root".into(), "dep".into()], vec![1, 2]).unwrap(),
                )],
                1,
                1,
            )
            .unwrap(),
        ),
    );
    let err = run_token_details(Value::Object(malformed)).expect_err("expected error");
    assert!(err.to_string().contains("HeadDetails entry"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_dependency_details_accepts_german_language_metadata() {
    let docs = object(run_tokenized(vec![Value::String("Hunde laufen.".into())]).unwrap());
    let mut german = docs;
    german.replace_property_unbounded("Language".into(), Value::String("de".into()));
    let updated = run_add_dependency(vec![Value::Object(german)]).expect("german deps");
    let table = object(run_token_details(updated).expect("details"));
    assert!(string_column(&table, "Dependency").contains(&"root".to_string()));
}
