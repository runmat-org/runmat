use super::*;
use runmat_value::{CellArray, ObjectInstance, Tensor};

use crate::builtins::strings::text_analytics::documents::documents_from_object;

fn run(args: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(normalize_words_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}

fn tokenized_document(documents: Vec<Vec<&str>>, language: &str) -> Value {
    let mut object = ObjectInstance::new(TOKENIZED_DOCUMENT_CLASS.to_string());
    let cells = documents
        .iter()
        .map(|doc| {
            StringArray::new(
                doc.iter().map(|token| (*token).to_string()).collect(),
                vec![1, doc.len()],
            )
            .map(Value::StringArray)
            .unwrap()
        })
        .collect::<Vec<_>>();
    object.replace_property_unbounded(
        "Documents".to_string(),
        Value::Cell(CellArray::new(cells, documents.len(), 1).unwrap()),
    );
    object.replace_property_unbounded(
        "Shape".to_string(),
        Value::Tensor(Tensor::new(vec![documents.len() as f64, 1.0], vec![1, 2]).unwrap()),
    );
    object.replace_property_unbounded(
        "TokenizeMethod".to_string(),
        Value::String("unicode".to_string().into()),
    );
    object.replace_property_unbounded(
        "Language".to_string(),
        Value::String(language.to_string().into()),
    );
    Value::Object(object)
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn stems_english_string_array_and_preserves_shape() {
    let input = StringArray::new(
        vec![
            "strongly".to_string(),
            "worded".to_string(),
            "collections".to_string(),
            "words".to_string(),
        ],
        vec![2, 2],
    )
    .unwrap();
    let out = run(vec![Value::StringArray(input)]).expect("normalize");
    let Value::StringArray(array) = out else {
        panic!("expected string array");
    };
    assert_eq!(array.shape, vec![2, 2]);
    assert_eq!(array.data(), vec!["strongli", "word", "collect", "word"]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn lemmatizes_english_char_vector() {
    let out = run(vec![
        Value::CharArray(CharArray::new_row("running")),
        Value::String("Style".to_string().into()),
        Value::String("lemma".to_string().into()),
    ])
    .expect("normalize");
    assert_eq!(out, Value::CharArray(CharArray::new_row("run")));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn stems_german_word_array() {
    let input =
        StringArray::new(vec!["Morgen".to_string(), "guter".to_string()], vec![2, 1]).unwrap();
    let out = run(vec![
        Value::StringArray(input),
        Value::CharArray(CharArray::new_row("Language")),
        Value::CharArray(CharArray::new_row("de")),
    ])
    .expect("normalize");
    let Value::StringArray(array) = out else {
        panic!("expected string array");
    };
    assert_eq!(array.data(), vec!["morg", "gut"]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn repads_multi_row_char_array_after_normalization() {
    let input =
        CharArray::from_unicode_scalars("runningworded ".chars().collect(), 2, "running".len())
            .unwrap();
    let out = run(vec![Value::CharArray(input)]).expect("normalize");
    let Value::CharArray(array) = out else {
        panic!("expected char array");
    };
    assert_eq!(array.rows, 2);
    assert_eq!(array.cols, 4);
    assert_eq!(
        runmat_value::decode_utf16_code_units(array.data()).unwrap(),
        "run word".to_string()
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn preserves_cell_element_types() {
    let cell = CellArray::new(
        vec![
            Value::CharArray(CharArray::new_row("running")),
            Value::String("children".to_string().into()),
        ],
        1,
        2,
    )
    .unwrap();
    let out = run(vec![
        Value::Cell(cell),
        Value::String("Style".to_string().into()),
        Value::String("lemma".to_string().into()),
    ])
    .expect("normalize");
    let Value::Cell(cell) = out else {
        panic!("expected cell");
    };
    assert_eq!(cell.shape, vec![1, 2]);
    assert_eq!(cell.data()[0], Value::CharArray(CharArray::new_row("run")));
    assert_eq!(cell.data()[1], Value::String("child".to_string().into()));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn preserves_missing_strings() {
    let input = StringArray::new(vec!["<missing>".to_string()], vec![1, 1]).unwrap();
    let out = run(vec![Value::StringArray(input)]).expect("normalize");
    assert!(matches!(out, Value::StringArray(array) if array.data() == vec!["<missing>"]));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn normalizes_tokenized_documents_and_preserves_complex_tokens() {
    let out = run(vec![tokenized_document(
        vec![vec!["a", "strongly", "worded", ".", "https://example.com"]],
        "en",
    )])
    .expect("normalize documents");
    let Value::Object(object) = out else {
        panic!("expected tokenizedDocument object");
    };
    assert_eq!(
        documents_from_object(&object, "test").unwrap(),
        vec![vec!["a", "strongli", "word", ".", "https://example.com",]]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn rejects_language_override_for_tokenized_documents() {
    let err = run(vec![
        tokenized_document(vec![vec!["word"]], "en"),
        Value::String("Language".to_string().into()),
        Value::String("de".to_string().into()),
    ])
    .expect_err("expected Language option rejection");
    assert!(err.to_string().contains("document Language metadata"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn rejects_unsupported_language_for_standalone_words() {
    let err = run(vec![
        Value::String("word".to_string().into()),
        Value::String("Language".to_string().into()),
        Value::String("ja".to_string().into()),
    ])
    .expect_err("expected unsupported language");
    assert!(err.to_string().contains("tokenizedDocument"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn rejects_german_lemma_for_standalone_words() {
    let err = run(vec![
        Value::String("wort".to_string().into()),
        Value::String("Language".to_string().into()),
        Value::String("de".to_string().into()),
        Value::String("Style".to_string().into()),
        Value::String("lemma".to_string().into()),
    ])
    .expect_err("expected unsupported German lemma");
    assert!(err.to_string().contains("English only"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn wraps_non_text_option_errors_with_normalize_identifier() {
    let err = run(vec![
        Value::String("word".to_string().into()),
        Value::Num(1.0),
        Value::String("stem".to_string().into()),
    ])
    .expect_err("expected option name error");
    assert!(err.to_string().contains("normalizeWords"));
    assert_eq!(err.identifier(), Some("RunMat:normalizeWords:InvalidInput"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn rejects_multi_word_elements() {
    let err = run(vec![Value::String("two words".to_string().into())])
        .expect_err("expected single word error");
    assert!(err.to_string().contains("single word"));
}
