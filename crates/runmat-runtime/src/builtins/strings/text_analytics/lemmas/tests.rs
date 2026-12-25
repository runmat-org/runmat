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

fn run_add_lemma(args: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(add_lemma_details_builtin(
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
fn add_lemma_details_adds_lemma_column() {
    let docs = run_tokenized(vec![Value::StringArray(
        StringArray::new(
            vec![
                "The dogs ran after the cat.".into(),
                "I am building a house.".into(),
            ],
            vec![2, 1],
        )
        .unwrap(),
    )])
    .expect("tokenized");
    let updated = run_add_lemma(vec![docs]).expect("lemmas");
    let table = object(run_token_details(updated).expect("details"));

    assert_eq!(
        table_variable_names_from_object(&table).expect("names"),
        vec![
            "Token",
            "DocumentNumber",
            "LineNumber",
            "Type",
            "Language",
            "Lemma"
        ]
    );
    assert_eq!(
        string_column(&table, "Lemma"),
        vec![
            "the", "dog", "run", "after", "the", "cat", ".", "i", "be", "build", "a", "house", "."
        ]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_lemma_details_preserves_existing_known_values_unless_discarding() {
    let docs = object(
        run_tokenized(vec![
            Value::StringArray(
                StringArray::new(vec!["dogs".into(), "ran".into()], vec![1, 2]).unwrap(),
            ),
            Value::String("TokenizeMethod".into()),
            Value::String("none".into()),
        ])
        .expect("tokenized"),
    );
    let mut stale = docs.clone();
    stale.replace_property_unbounded(
        LEMMA_DETAILS_PROPERTY.to_string(),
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

    let preserved = run_add_lemma(vec![Value::Object(stale.clone())]).expect("preserve");
    let table = object(run_token_details(preserved).expect("details"));
    assert_eq!(string_column(&table, "Lemma"), vec!["custom", "run"]);

    let recomputed = run_add_lemma(vec![
        Value::Object(stale),
        Value::String("DiscardKnownValues".into()),
        Value::LogicalArray(LogicalArray::new(vec![1], vec![1, 1]).unwrap()),
    ])
    .expect("recompute");
    let table = object(run_token_details(recomputed).expect("details"));
    assert_eq!(string_column(&table, "Lemma"), vec!["dog", "run"]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_lemma_details_preserves_complex_and_non_word_tokens() {
    let docs = run_tokenized(vec![
        Value::StringArray(
            StringArray::new(
                vec![
                    "RunMat2S".into(),
                    "https://example.com".into(),
                    "dogs".into(),
                    "42".into(),
                ],
                vec![1, 4],
            )
            .unwrap(),
        ),
        Value::String("TokenizeMethod".into()),
        Value::String("none".into()),
    ])
    .expect("tokenized");
    let updated = run_add_lemma(vec![docs]).expect("lemmas");
    let table = object(run_token_details(updated).expect("details"));
    assert_eq!(
        string_column(&table, "Lemma"),
        vec!["RunMat2S", "https://example.com", "dog", "42"]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_lemma_details_rejects_unsupported_options_and_languages() {
    let docs = run_tokenized(vec![Value::String("dogs ran".into())]).expect("tokenized");
    let err = run_add_lemma(vec![
        docs.clone(),
        Value::String("Unknown".into()),
        Value::Bool(true),
    ])
    .expect_err("expected bad option");
    assert!(err.to_string().contains("unsupported option"));

    let mut german = object(docs);
    german.replace_property_unbounded("Language".into(), Value::String("de".into()));
    let err = run_add_lemma(vec![Value::Object(german)]).expect_err("expected bad language");
    assert!(err.to_string().contains("German lemmatization"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn token_details_rejects_malformed_lemma_details() {
    let docs = object(run_tokenized(vec![Value::String("dogs ran".into())]).expect("tokenized"));
    let mut malformed = docs.clone();
    malformed.replace_property_unbounded(
        LEMMA_DETAILS_PROPERTY.to_string(),
        Value::Cell(
            CellArray::new(
                vec![Value::StringArray(
                    StringArray::new(vec!["dog".into()], vec![1, 1]).unwrap(),
                )],
                1,
                1,
            )
            .unwrap(),
        ),
    );
    let err = run_token_details(Value::Object(malformed)).expect_err("expected error");
    assert!(err.to_string().contains("LemmaDetails entry"));

    let docs = object(
        run_tokenized(vec![Value::StringArray(
            StringArray::new(vec!["dogs".into(), "cats".into()], vec![2, 1]).unwrap(),
        )])
        .expect("tokenized"),
    );
    let mut transposed = docs.clone();
    transposed.replace_property_unbounded(
        LEMMA_DETAILS_PROPERTY.to_string(),
        Value::Cell(
            CellArray::new(
                vec![
                    Value::StringArray(StringArray::new(vec!["dog".into()], vec![1, 1]).unwrap()),
                    Value::StringArray(StringArray::new(vec!["cat".into()], vec![1, 1]).unwrap()),
                ],
                1,
                2,
            )
            .unwrap(),
        ),
    );
    let err = run_token_details(Value::Object(transposed)).expect_err("expected shape error");
    assert!(err.to_string().contains("LemmaDetails shape"));

    let docs = object(run_tokenized(vec![Value::String("dogs ran".into())]).expect("tokenized"));
    let mut column_entry = docs.clone();
    column_entry.replace_property_unbounded(
        LEMMA_DETAILS_PROPERTY.to_string(),
        Value::Cell(
            CellArray::new(
                vec![Value::StringArray(
                    StringArray::new(vec!["dog".into(), "run".into()], vec![2, 1]).unwrap(),
                )],
                1,
                1,
            )
            .unwrap(),
        ),
    );
    let err =
        run_token_details(Value::Object(column_entry)).expect_err("expected entry shape error");
    assert!(err.to_string().contains("LemmaDetails entry shape"));
}
