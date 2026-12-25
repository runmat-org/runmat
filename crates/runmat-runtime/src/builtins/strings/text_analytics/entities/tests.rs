use super::*;
use crate::builtins::strings::text_analytics::details::token_details_builtin;
use crate::builtins::strings::text_analytics::documents::tokenized_document_builtin;
use crate::builtins::table::{table_variable_names_from_object, table_variables};
use runmat_value::{IntegerStorage, LogicalArray, Tensor};

fn run_tokenized(args: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(tokenized_document_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}

fn run_add_entity(args: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(add_entity_details_builtin(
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

fn poisoned_integer_scalar(storage: IntegerStorage) -> Value {
    let tensor = Tensor::new_integer(storage, vec![1, 1]).expect("integer tensor");
    Value::Tensor(tensor)
}

#[test]
fn logical_scalar_rejects_typed_integer_storage() {
    for value in [
        poisoned_integer_scalar(IntegerStorage::U8(vec![1])),
        poisoned_integer_scalar(IntegerStorage::I16(vec![0])),
    ] {
        let err = logical_scalar(&value).expect_err("typed integer is not logical");
        assert!(err.message().contains("must be a logical true or false"));
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_entity_details_adds_sentence_pos_and_entity_columns() {
    let docs = run_tokenized(vec![Value::String("Mary uses MATLAB at MathWorks.".into())]).unwrap();
    let updated = run_add_entity(vec![docs]).expect("entities");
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
            "PartOfSpeech",
            "Entity"
        ]
    );
    assert_eq!(
        string_column(&table, "Entity"),
        vec![
            "person",
            "non-entity",
            "other",
            "non-entity",
            "organization",
            "non-entity"
        ]
    );
    assert_eq!(
        string_column(&table, "PartOfSpeech"),
        vec![
            "proper-noun",
            "verb",
            "proper-noun",
            "adposition",
            "proper-noun",
            "punctuation"
        ]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_entity_details_retokenizes_multiword_entities() {
    let docs = run_tokenized(vec![Value::String("Mary moved to New York.".into())]).unwrap();
    let updated = run_add_entity(vec![docs]).expect("entities");
    let table = object(run_token_details(updated).expect("details"));
    assert_eq!(
        string_column(&table, "Token"),
        vec!["Mary", "moved", "to", "New York", "."]
    );
    assert_eq!(
        string_column(&table, "Entity"),
        vec![
            "person",
            "non-entity",
            "non-entity",
            "location",
            "non-entity"
        ]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_entity_details_preserves_existing_known_values_unless_discarding() {
    let docs = object(
        run_tokenized(vec![
            Value::StringArray(
                StringArray::new(vec!["dogs".into(), "run".into()], vec![1, 2]).unwrap(),
            ),
            Value::String("TokenizeMethod".into()),
            Value::String("none".into()),
        ])
        .expect("tokenized"),
    );
    let mut stale = docs.clone();
    stale.replace_property_unbounded(
        ENTITY_DETAILS_PROPERTY.to_string(),
        Value::Cell(
            CellArray::new(
                vec![Value::StringArray(
                    StringArray::new(vec!["custom".into(), "".into()], vec![1, 2]).unwrap(),
                )],
                1,
                1,
            )
            .unwrap(),
        ),
    );

    let preserved = run_add_entity(vec![
        Value::Object(stale.clone()),
        Value::String("RetokenizeMethod".into()),
        Value::String("none".into()),
    ])
    .expect("preserve");
    let table = object(run_token_details(preserved).expect("details"));
    assert_eq!(
        string_column(&table, "Entity"),
        vec!["custom", "non-entity"]
    );

    let recomputed = run_add_entity(vec![
        Value::Object(stale),
        Value::String("RetokenizeMethod".into()),
        Value::String("none".into()),
        Value::String("DiscardKnownValues".into()),
        Value::LogicalArray(LogicalArray::new(vec![1], vec![1, 1]).unwrap()),
    ])
    .expect("recompute");
    let table = object(run_token_details(recomputed).expect("details"));
    assert_eq!(
        string_column(&table, "Entity"),
        vec!["non-entity", "non-entity"]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_entity_details_adds_sentence_details_when_pos_already_exists() {
    let docs = object(
        run_tokenized(vec![
            Value::StringArray(
                StringArray::new(vec!["Mary".into(), "runs".into()], vec![1, 2]).unwrap(),
            ),
            Value::String("TokenizeMethod".into()),
            Value::String("none".into()),
        ])
        .expect("tokenized"),
    );
    let mut with_pos = docs;
    with_pos.replace_property_unbounded(
        POS_DETAILS_PROPERTY.to_string(),
        Value::Cell(
            CellArray::new(
                vec![Value::StringArray(
                    StringArray::new(vec!["custom".into(), "verb".into()], vec![1, 2]).unwrap(),
                )],
                1,
                1,
            )
            .unwrap(),
        ),
    );

    let updated = run_add_entity(vec![
        Value::Object(with_pos),
        Value::String("RetokenizeMethod".into()),
        Value::String("none".into()),
    ])
    .expect("entities");
    let table = object(run_token_details(updated).expect("details"));
    assert!(table_variable_names_from_object(&table)
        .expect("names")
        .contains(&"SentenceNumber".to_string()));
    assert_eq!(
        string_column(&table, "PartOfSpeech"),
        vec!["proper-noun", "verb"]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_entity_details_rejects_bad_options_languages_and_models() {
    let docs = run_tokenized(vec![Value::String("Mary runs".into())]).unwrap();
    let err = run_add_entity(vec![
        docs.clone(),
        Value::String("RetokenizeMethod".into()),
        Value::String("bogus".into()),
    ])
    .expect_err("bad retokenizer");
    assert!(err.to_string().contains("unsupported RetokenizeMethod"));

    let err = run_add_entity(vec![
        docs.clone(),
        Value::String("Model".into()),
        Value::String("custom".into()),
    ])
    .expect_err("bad model");
    assert!(err.to_string().contains("only Model value"));

    let mut unsupported = object(docs);
    unsupported.replace_property_unbounded("Language".into(), Value::String("fr".into()));
    let err = run_add_entity(vec![Value::Object(unsupported)]).expect_err("unsupported language");
    assert!(err.to_string().contains("unsupported document language"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn token_details_rejects_malformed_entity_details() {
    let docs = object(run_tokenized(vec![Value::String("Mary runs".into())]).unwrap());
    let mut malformed = docs.clone();
    malformed.replace_property_unbounded(
        ENTITY_DETAILS_PROPERTY.to_string(),
        Value::Cell(
            CellArray::new(
                vec![Value::StringArray(
                    StringArray::new(vec!["person".into()], vec![1, 1]).unwrap(),
                )],
                1,
                1,
            )
            .unwrap(),
        ),
    );
    let err = run_token_details(Value::Object(malformed)).expect_err("expected error");
    assert!(err.to_string().contains("EntityDetails entry"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_entity_details_discard_known_values_ignores_malformed_stored_tags() {
    let docs = object(run_tokenized(vec![Value::String("Mary runs".into())]).unwrap());
    let mut malformed = docs.clone();
    malformed.replace_property_unbounded(
        ENTITY_DETAILS_PROPERTY.to_string(),
        Value::String("bad".into()),
    );
    let updated = run_add_entity(vec![
        Value::Object(malformed),
        Value::String("DiscardKnownValues".into()),
        Value::Bool(true),
    ])
    .expect("discard malformed");
    let table = object(run_token_details(updated).expect("details"));
    assert_eq!(
        string_column(&table, "Entity"),
        vec!["person", "non-entity"]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_entity_details_accepts_german_language_metadata() {
    let docs =
        object(run_tokenized(vec![Value::String("Volkswagen ist in Wolfsburg.".into())]).unwrap());
    let mut german = docs;
    german.replace_property_unbounded("Language".into(), Value::String("de".into()));
    let updated = run_add_entity(vec![Value::Object(german)]).expect("german entities");
    let table = object(run_token_details(updated).expect("details"));
    assert_eq!(
        string_column(&table, "Entity"),
        vec![
            "organization",
            "non-entity",
            "non-entity",
            "location",
            "non-entity"
        ]
    );
}

#[test]
fn logical_scalar_rejects_non_logical_numeric_values() {
    let err = logical_scalar(&Value::Tensor(Tensor::new(vec![2.0], vec![1, 1]).unwrap()))
        .expect_err("bad logical");
    assert!(err.to_string().contains("logical scalar"));
}
