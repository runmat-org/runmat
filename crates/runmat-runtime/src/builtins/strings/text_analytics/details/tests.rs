use super::*;
use crate::builtins::strings::text_analytics::documents::tokenized_document_builtin;
use crate::builtins::table::{
    categorical_from_args, table_variable_names_from_object, table_variables,
};
use runmat_value::{IntegerStorage, LogicalArray};

fn run_tokenized(args: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(tokenized_document_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}

fn run_token_details(value: Value) -> BuiltinResult<Value> {
    futures::executor::block_on(token_details_builtin(value))
}

fn run_add_type(args: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(add_type_details_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}

fn run_add_sentence(args: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(add_sentence_details_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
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

fn poisoned_integer_scalar(storage: IntegerStorage) -> Value {
    let tensor = Tensor::new_integer(storage, vec![1, 1]).expect("integer tensor");
    Value::Tensor(tensor)
}

fn poisoned_integer_vector(storage: IntegerStorage, cols: usize) -> Value {
    let tensor = Tensor::new_integer(storage, vec![1, cols]).expect("integer tensor");
    Value::Tensor(tensor)
}

#[test]
fn logical_scalar_rejects_typed_integer_storage() {
    for value in [
        poisoned_integer_scalar(IntegerStorage::U64(vec![1])),
        poisoned_integer_scalar(IntegerStorage::I16(vec![0])),
    ] {
        let err =
            logical_scalar(&value, "addSentenceDetails").expect_err("typed integer is not logical");
        assert!(err.message().contains("must be a logical true or false"));
    }
}

#[test]
fn sentence_numbers_from_object_reads_typed_integer_storage_exactly() {
    let mut object = ObjectInstance::new(TOKENIZED_DOCUMENT_CLASS.to_string());
    object.replace_property_unbounded(
        SENTENCE_NUMBERS_PROPERTY.to_string(),
        Value::Cell(
            CellArray::new(
                vec![poisoned_integer_vector(IntegerStorage::I16(vec![2, 3]), 2)],
                1,
                1,
            )
            .unwrap(),
        ),
    );

    assert_eq!(
        sentence_numbers_from_object(&object, "tokenDetails")
            .expect("numbers")
            .expect("stored"),
        vec![vec![2.0, 3.0]]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_sentence_details_adds_sentence_number_column() {
    let docs = run_tokenized(vec![Value::StringArray(
        StringArray::new(
            vec![
                "This is an example document. It has two sentences.".to_string(),
                "This document has one sentence.".to_string(),
                "Here is another example document. It also has two sentences.".to_string(),
            ],
            vec![3, 1],
        )
        .unwrap(),
    )])
    .expect("tokenized");
    let updated = run_add_sentence(vec![docs]).expect("sentences");
    let table = object(run_token_details(updated).expect("details"));

    assert_eq!(
        table_variable_names_from_object(&table).expect("names"),
        vec![
            "Token",
            "DocumentNumber",
            "SentenceNumber",
            "LineNumber",
            "Type",
            "Language"
        ]
    );
    assert_eq!(
        numeric_column(&table, "SentenceNumber"),
        vec![
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0
        ]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_sentence_details_handles_abbreviations_and_starters() {
    let docs = run_tokenized(vec![Value::String(
        "Dr. Smith measured 30 in. The width is 10 in. wide. Try fig. 3.".into(),
    )])
    .expect("tokenized");
    let updated = run_add_sentence(vec![docs]).expect("sentences");
    let table = object(run_token_details(updated).expect("details"));
    assert_eq!(
        string_column(&table, "Token"),
        vec![
            "Dr", ".", "Smith", "measured", "30", "in", ".", "The", "width", "is", "10", "in", ".",
            "wide", ".", "Try", "fig", ".", "3", "."
        ]
    );
    assert_eq!(
        numeric_column(&table, "SentenceNumber"),
        vec![
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0,
            3.0, 3.0, 3.0
        ]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_sentence_details_accepts_custom_abbreviations_and_starters() {
    let docs = run_tokenized(vec![Value::String(
        "Book an appt. We'll meet then. Book an appt. today.".into(),
    )])
    .expect("tokenized");
    let updated = run_add_sentence(vec![
        docs,
        Value::String("Abbreviations".into()),
        Value::String("appt".into()),
        Value::String("Starters".into()),
        Value::StringArray(StringArray::new(vec!["we'll".into()], vec![1, 1]).unwrap()),
    ])
    .expect("sentences");
    let table = object(run_token_details(updated).expect("details"));
    assert_eq!(
        numeric_column(&table, "SentenceNumber"),
        vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_sentence_details_accepts_abbreviation_usage_table() {
    let docs = run_tokenized(vec![Value::String(
        "The dept. chair spoke. See ref. 2. Try ref. again.".into(),
    )])
    .expect("tokenized");
    let abbreviations = table_from_columns(
        vec!["Abbreviation".into(), "Usage".into()],
        vec![
            Value::StringArray(
                StringArray::new(vec!["dept".into(), "ref".into()], vec![2, 1]).unwrap(),
            ),
            Value::StringArray(
                StringArray::new(vec!["inner".into(), "reference".into()], vec![2, 1]).unwrap(),
            ),
        ],
    )
    .expect("abbreviation table");

    let updated = run_add_sentence(vec![
        docs,
        Value::String("Abbreviations".into()),
        abbreviations,
    ])
    .expect("sentences");
    let table = object(run_token_details(updated).expect("details"));
    assert_eq!(
        numeric_column(&table, "SentenceNumber"),
        vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_sentence_details_does_not_split_inside_initialisms() {
    let docs = run_tokenized(vec![Value::String("U.S.A. Today wins.".into())]).expect("tokenized");
    let updated = run_add_sentence(vec![docs]).expect("sentences");
    let table = object(run_token_details(updated).expect("details"));
    assert_eq!(
        string_column(&table, "Token"),
        vec!["U", ".", "S", ".", "A", ".", "Today", "wins", "."]
    );
    assert_eq!(
        numeric_column(&table, "SentenceNumber"),
        vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_sentence_details_accepts_categorical_abbreviation_usage() {
    let docs =
        run_tokenized(vec![Value::String("The dept. chair spoke.".into())]).expect("tokenized");
    let usage = categorical_from_args(crate::call::FunctionArgumentView::from_slice(&[
        Value::StringArray(StringArray::new(vec!["inner".into()], vec![1, 1]).unwrap()),
    ]))
    .expect("categorical usage");
    let abbreviations = table_from_columns(
        vec!["Abbreviation".into(), "Usage".into()],
        vec![
            Value::StringArray(StringArray::new(vec!["dept".into()], vec![1, 1]).unwrap()),
            usage,
        ],
    )
    .expect("abbreviation table");

    let updated = run_add_sentence(vec![
        docs,
        Value::String("Abbreviations".into()),
        abbreviations,
    ])
    .expect("sentences");
    let table = object(run_token_details(updated).expect("details"));
    assert_eq!(
        numeric_column(&table, "SentenceNumber"),
        vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn token_details_rejects_malformed_sentence_numbers() {
    let docs = object(run_tokenized(vec![Value::String("One. Two.".into())]).expect("tokenized"));
    let mut malformed = docs.clone();
    malformed.replace_property_unbounded(
        SENTENCE_NUMBERS_PROPERTY.to_string(),
        Value::Cell(
            CellArray::new(
                vec![Value::Tensor(Tensor::new(vec![1.0], vec![1, 1]).unwrap())],
                1,
                1,
            )
            .unwrap(),
        ),
    );
    let err = run_token_details(Value::Object(malformed)).expect_err("expected error");
    assert!(err.to_string().contains("SentenceNumbers entry"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_sentence_details_preserves_existing_numbers_unless_discarding() {
    let docs = object(run_tokenized(vec![Value::String("One. Two.".into())]).expect("tokenized"));
    let mut stale = docs.clone();
    stale.replace_property_unbounded(
        SENTENCE_NUMBERS_PROPERTY.to_string(),
        Value::Cell(
            CellArray::new(
                vec![Value::Tensor(
                    Tensor::new(vec![7.0, 7.0, 7.0, 7.0], vec![1, 4]).unwrap(),
                )],
                1,
                1,
            )
            .unwrap(),
        ),
    );

    let preserved = run_add_sentence(vec![Value::Object(stale.clone())]).expect("preserve");
    let table = object(run_token_details(preserved).expect("details"));
    assert_eq!(
        numeric_column(&table, "SentenceNumber"),
        vec![7.0, 7.0, 7.0, 7.0]
    );

    let recomputed = run_add_sentence(vec![
        Value::Object(stale),
        Value::String("DiscardKnownValues".into()),
        Value::Bool(true),
    ])
    .expect("recompute");
    let table = object(run_token_details(recomputed).expect("details"));
    assert_eq!(
        numeric_column(&table, "SentenceNumber"),
        vec![1.0, 1.0, 2.0, 2.0]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn token_details_returns_default_unicode_table() {
    let docs = run_tokenized(vec![Value::StringArray(
        StringArray::new(
            vec![
                "alpha 123 https://example.com".to_string(),
                "beta, @user".to_string(),
            ],
            vec![2, 1],
        )
        .unwrap(),
    )])
    .expect("tokenized");
    let table = object(run_token_details(docs).expect("details"));

    assert_eq!(
        table_variable_names_from_object(&table).expect("names"),
        vec!["Token", "DocumentNumber", "LineNumber", "Type", "Language"]
    );
    assert_eq!(
        string_column(&table, "Token"),
        vec!["alpha", "123", "https://example.com", "beta", ",", "@user"]
    );
    assert_eq!(
        numeric_column(&table, "DocumentNumber"),
        vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0]
    );
    assert_eq!(
        numeric_column(&table, "LineNumber"),
        vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    );
    assert_eq!(
        string_column(&table, "Type"),
        vec![
            "letters",
            "digits",
            "web-address",
            "letters",
            "punctuation",
            "at-mention"
        ]
    );
    assert_eq!(
        string_column(&table, "Language"),
        vec!["en", "en", "en", "en", "en", "en"]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn token_details_uses_custom_token_type_details() {
    let custom_tokens = table_from_columns(
        vec!["Token".into(), "Type".into()],
        vec![
            Value::StringArray(
                StringArray::new(vec!["Na+".into(), "H2O".into()], vec![2, 1]).unwrap(),
            ),
            Value::StringArray(
                StringArray::new(vec!["ion".into(), "formula".into()], vec![2, 1]).unwrap(),
            ),
        ],
    )
    .expect("custom token table");
    let docs = run_tokenized(vec![
        Value::String("Na+ in H2O".to_string().into()),
        Value::String("CustomTokens".to_string().into()),
        custom_tokens,
    ])
    .expect("tokenized");
    let table = object(run_token_details(docs).expect("details"));

    assert_eq!(string_column(&table, "Token"), vec!["Na+", "in", "H2O"]);
    assert_eq!(
        string_column(&table, "Type"),
        vec!["ion", "letters", "formula"]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn pretokenized_documents_have_minimal_details_until_type_details_are_added() {
    let docs = run_tokenized(vec![
        Value::StringArray(
            StringArray::new(vec!["A".into(), "42".into(), "#tag".into()], vec![1, 3]).unwrap(),
        ),
        Value::String("TokenizeMethod".into()),
        Value::String("none".into()),
    ])
    .expect("tokenized");

    let table = object(run_token_details(docs.clone()).expect("details"));
    assert_eq!(
        table_variable_names_from_object(&table).expect("names"),
        vec!["Token", "DocumentNumber"]
    );
    assert_eq!(string_column(&table, "Token"), vec!["A", "42", "#tag"]);

    let updated = run_add_type(vec![docs]).expect("add types");
    let table = object(run_token_details(updated).expect("details"));
    assert_eq!(
        table_variable_names_from_object(&table).expect("names"),
        vec!["Token", "DocumentNumber", "Type"]
    );
    assert_eq!(
        string_column(&table, "Type"),
        vec!["letters", "digits", "hashtag"]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_type_details_recomputes_when_discard_known_values_is_true() {
    let docs = object(
        run_tokenized(vec![
            Value::StringArray(
                StringArray::new(vec!["one".into(), "two".into()], vec![1, 2]).unwrap(),
            ),
            Value::String("TokenizeMethod".into()),
            Value::String("none".into()),
        ])
        .expect("tokenized"),
    );
    let mut stale = docs.clone();
    stale.replace_property_unbounded(
        TYPE_DETAILS_PROPERTY.to_string(),
        Value::Cell(
            CellArray::new(
                vec![Value::StringArray(
                    StringArray::new(vec!["other".into(), "other".into()], vec![1, 2]).unwrap(),
                )],
                1,
                1,
            )
            .unwrap(),
        ),
    );

    let preserved = run_add_type(vec![Value::Object(stale.clone())]).expect("preserve");
    let table = object(run_token_details(preserved).expect("details"));
    assert_eq!(string_column(&table, "Type"), vec!["other", "other"]);

    let recomputed = run_add_type(vec![
        Value::Object(stale),
        Value::String("DiscardKnownValues".into()),
        Value::LogicalArray(LogicalArray::new(vec![1], vec![1, 1]).unwrap()),
    ])
    .expect("recompute");
    let table = object(run_token_details(recomputed).expect("details"));
    assert_eq!(string_column(&table, "Type"), vec!["letters", "letters"]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_type_details_uses_bounded_hashtag_and_mention_rules() {
    let docs = run_tokenized(vec![
        Value::StringArray(
            StringArray::new(
                vec![
                    "#".into(),
                    "@".into(),
                    "#tag".into(),
                    "#1".into(),
                    "@name_1".into(),
                    "@abcdefghijklmnop".into(),
                ],
                vec![1, 6],
            )
            .unwrap(),
        ),
        Value::String("TokenizeMethod".into()),
        Value::String("none".into()),
    ])
    .expect("tokenized");
    let updated = run_add_type(vec![docs]).expect("add types");
    let table = object(run_token_details(updated).expect("details"));
    assert_eq!(
        string_column(&table, "Type"),
        vec![
            "punctuation",
            "punctuation",
            "hashtag",
            "other",
            "at-mention",
            "other"
        ]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_type_details_uses_configured_top_level_domains() {
    let docs = run_tokenized(vec![
        Value::StringArray(
            StringArray::new(
                vec![
                    "example.zz".into(),
                    "example.com".into(),
                    "https://site.zz/path".into(),
                ],
                vec![1, 3],
            )
            .unwrap(),
        ),
        Value::String("TokenizeMethod".into()),
        Value::String("none".into()),
    ])
    .expect("tokenized");
    let updated = run_add_type(vec![
        docs,
        Value::String("TopLevelDomains".into()),
        Value::String("zz".into()),
    ])
    .expect("add types");
    let table = object(run_token_details(updated).expect("details"));
    assert_eq!(
        string_column(&table, "Type"),
        vec!["web-address", "other", "web-address"]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_type_details_preserves_existing_types_unless_discarding() {
    let docs = object(
        run_tokenized(vec![
            Value::StringArray(StringArray::new(vec!["example.zz".into()], vec![1, 1]).unwrap()),
            Value::String("TokenizeMethod".into()),
            Value::String("none".into()),
        ])
        .expect("tokenized"),
    );
    let mut typed = docs.clone();
    typed.replace_property_unbounded(
        TYPE_DETAILS_PROPERTY.to_string(),
        Value::Cell(
            CellArray::new(
                vec![Value::StringArray(
                    StringArray::new(vec!["other".into()], vec![1, 1]).unwrap(),
                )],
                1,
                1,
            )
            .unwrap(),
        ),
    );

    let preserved = run_add_type(vec![
        Value::Object(typed.clone()),
        Value::String("TopLevelDomains".into()),
        Value::String("zz".into()),
    ])
    .expect("preserve existing type details");
    let table = object(run_token_details(preserved).expect("details"));
    assert_eq!(string_column(&table, "Type"), vec!["other"]);

    let recomputed = run_add_type(vec![
        Value::Object(typed),
        Value::String("TopLevelDomains".into()),
        Value::String("zz".into()),
        Value::String("DiscardKnownValues".into()),
        Value::Bool(true),
    ])
    .expect("recompute type details");
    let table = object(run_token_details(recomputed).expect("details"));
    assert_eq!(string_column(&table, "Type"), vec!["web-address"]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_type_details_fills_unknown_existing_type_details() {
    let docs = object(
        run_tokenized(vec![
            Value::StringArray(
                StringArray::new(
                    vec!["known".into(), "example.zz".into(), "missing".into()],
                    vec![1, 3],
                )
                .unwrap(),
            ),
            Value::String("TokenizeMethod".into()),
            Value::String("none".into()),
        ])
        .expect("tokenized"),
    );
    let mut typed = docs.clone();
    typed.replace_property_unbounded(
        TYPE_DETAILS_PROPERTY.to_string(),
        Value::Cell(
            CellArray::new(
                vec![Value::StringArray(
                    StringArray::new(
                        vec!["letters".into(), "unknown".into(), "".into()],
                        vec![1, 3],
                    )
                    .unwrap(),
                )],
                1,
                1,
            )
            .unwrap(),
        ),
    );

    let updated = run_add_type(vec![
        Value::Object(typed),
        Value::String("TopLevelDomains".into()),
        Value::String("zz".into()),
    ])
    .expect("fill unknown type details");
    let table = object(run_token_details(updated).expect("details"));
    assert_eq!(
        string_column(&table, "Type"),
        vec!["letters", "web-address", "letters"]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn token_details_rejects_non_document_input() {
    let err = run_token_details(Value::String("not docs".into())).expect_err("expected error");
    assert!(err.to_string().contains("tokenizedDocument"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn add_type_details_rejects_unknown_option() {
    let docs = run_tokenized(vec![Value::String("alpha".into())]).expect("tokenized");
    let err = run_add_type(vec![
        docs,
        Value::String("Unknown".into()),
        Value::Bool(true),
    ])
    .expect_err("expected error");
    assert!(err.to_string().contains("unsupported option"));
}
