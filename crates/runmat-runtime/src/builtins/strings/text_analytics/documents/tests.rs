use super::*;
use crate::builtins::table::table_from_columns;
use runmat_value::{IntegerStorage, NumericStorage};

fn poisoned_integer_scalar(storage: IntegerStorage) -> Value {
    let tensor = Tensor::new_integer(storage, vec![1, 1]).expect("integer tensor");
    Value::Tensor(tensor)
}

fn poisoned_integer_vector(storage: IntegerStorage, shape: Vec<usize>) -> Tensor {
    Tensor::new_integer(storage, shape).expect("integer tensor")
}

fn run_tokenized(args: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(tokenized_document_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}

fn run_bag(args: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(bag_of_words_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}

fn run_remove_short(value: Value, len: Value) -> BuiltinResult<Value> {
    futures::executor::block_on(remove_short_words_builtin(None, value, len))
}

fn run_remove_long(value: Value, len: Value) -> BuiltinResult<Value> {
    futures::executor::block_on(remove_long_words_builtin(None, value, len))
}

fn run_remove_words(args: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(remove_words_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}

fn run_remove_stop(args: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(remove_stop_words_builtin(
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

fn string_array_property(object: &ObjectInstance, name: &str) -> Vec<String> {
    let Some(Value::StringArray(array)) = object.properties().get(name) else {
        panic!("expected string array property {name}");
    };
    array
        .data()
        .iter()
        .map(|text| text.as_str().expect("nonmissing test text").to_owned())
        .collect()
}

fn tensor_property(object: &ObjectInstance, name: &str) -> Tensor {
    let Some(Value::Tensor(tensor)) = object.properties().get(name) else {
        panic!("expected tensor property {name}");
    };
    tensor.clone()
}

fn documents_property(object: &ObjectInstance) -> Vec<Vec<String>> {
    documents_from_object(object, "test").expect("documents property")
}

fn type_details_property(object: &ObjectInstance) -> Vec<Vec<String>> {
    let Some(Value::Cell(cell)) = object.properties().get("TypeDetails") else {
        panic!("expected TypeDetails property");
    };
    cell.data()
        .iter()
        .map(|value| {
            let Value::StringArray(array) = value else {
                panic!("expected TypeDetails string array");
            };
            array
                .data()
                .iter()
                .map(|text| text.as_str().expect("nonmissing test text").to_owned())
                .collect()
        })
        .collect()
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn tokenized_document_tokenizes_string_array_and_vocabulary() {
    let input = StringArray::new(
        vec![
            "an example of a short sentence".to_string(),
            "a second short sentence".to_string(),
        ],
        vec![2, 1],
    )
    .unwrap();
    let doc = object(run_tokenized(vec![Value::StringArray(input)]).expect("tokenized"));
    assert!(doc.class_name().is(TOKENIZED_DOCUMENT_CLASS));
    assert_eq!(doc.properties().get("NumDocuments"), Some(&Value::Num(2.0)));
    assert_eq!(
        string_array_property(&doc, "Vocabulary"),
        vec!["an", "example", "of", "a", "short", "sentence", "second"]
    );
    let lengths = tensor_property(&doc, "DocumentLengths");
    assert_eq!(lengths.materialize_f64(), vec![6.0, 4.0]);
    let shape = tensor_property(&doc, "Shape");
    assert_eq!(shape.materialize_f64(), vec![2.0, 1.0]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn tokenized_document_none_accepts_pretokenized_words() {
    let input = StringArray::new(
        vec![
            "For".to_string(),
            "more".to_string(),
            "information".to_string(),
        ],
        vec![1, 3],
    )
    .unwrap();
    let doc = object(
        run_tokenized(vec![
            Value::StringArray(input),
            Value::String("TokenizeMethod".to_string().into()),
            Value::String("none".to_string().into()),
        ])
        .expect("tokenized"),
    );
    assert_eq!(
        string_array_property(&doc, "Vocabulary"),
        vec!["For", "more", "information"]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn tokenized_document_no_input_is_scalar_empty_document() {
    let doc = object(run_tokenized(Vec::new()).expect("tokenized"));
    assert_eq!(doc.properties().get("NumDocuments"), Some(&Value::Num(1.0)));
    assert_eq!(
        string_array_property(&doc, "Vocabulary"),
        Vec::<String>::new()
    );
    let lengths = tensor_property(&doc, "DocumentLengths");
    assert_eq!(lengths.shape(), [1, 1]);
    assert_eq!(lengths.materialize_f64(), vec![0.0]);
    let shape = tensor_property(&doc, "Shape");
    assert_eq!(shape.materialize_f64(), vec![1.0, 1.0]);

    let bag = object(run_bag(vec![Value::Object(doc)]).expect("bag"));
    assert_eq!(bag.properties().get("NumDocuments"), Some(&Value::Num(1.0)));
    assert_eq!(bag.properties().get("NumWords"), Some(&Value::Num(0.0)));
    let counts = tensor_property(&bag, "Counts");
    assert_eq!(counts.shape(), [1, 0]);
    assert!(counts.materialize_f64().is_empty());
}

#[test]
fn tokenized_document_shape_metadata_requires_exact_platform_dimensions() {
    let mut document = object(
        run_tokenized(vec![Value::StringArray(
            StringArray::new(vec!["first".into(), "second".into()], vec![2, 1]).unwrap(),
        )])
        .expect("tokenized"),
    );

    crate::builtins::common::test_support::remove_object_property_unbounded(&mut document, "Shape");
    document.replace_property_unbounded(
        "NumDocuments".to_string(),
        Value::Int(runmat_value::IntValue::U16(2)),
    );
    assert_eq!(
        document_shape_from_object(&document, "test").unwrap(),
        vec![2, 1]
    );

    document.replace_property_unbounded("NumDocuments".to_string(), Value::Num(1.5));
    assert!(document_shape_from_object(&document, "test").is_err());

    document.replace_property_unbounded(
        "Shape".to_string(),
        Value::Tensor(Tensor::new(vec![1.5, 1.0], vec![1, 2]).unwrap()),
    );
    assert!(document_shape_from_object(&document, "test").is_err());

    document.replace_property_unbounded(
        "Shape".to_string(),
        Value::Tensor(Tensor::new(vec![usize::MAX as f64 + 1.0, 1.0], vec![1, 2]).unwrap()),
    );
    assert!(document_shape_from_object(&document, "test").is_err());
}

#[test]
fn tokenized_document_shape_reads_native_single_storage() {
    let mut document = object(run_tokenized(Vec::new()).expect("tokenized"));
    document.replace_property_unbounded(
        "Shape".to_string(),
        Value::Tensor(
            Tensor::from_numeric_storage(NumericStorage::F32(vec![1.0, 1.0]), vec![1, 2])
                .expect("single shape"),
        ),
    );
    assert_eq!(
        document_shape_from_object(&document, "test").unwrap(),
        vec![1, 1]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn tokenized_document_detects_complex_tokens_by_default() {
    let doc = object(
        run_tokenized(vec![Value::String(
            "Analyze #MATLAB :-) at help@example.com or https://www.mathworks.com/help/"
                .to_string()
                .into(),
        )])
        .expect("tokenized"),
    );
    let vocabulary = string_array_property(&doc, "Vocabulary");
    assert!(vocabulary.contains(&"#MATLAB".to_string()));
    assert!(vocabulary.contains(&":-)".to_string()));
    assert!(vocabulary.contains(&"help@example.com".to_string()));
    assert!(vocabulary.contains(&"https://www.mathworks.com/help/".to_string()));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn tokenized_document_preserves_trailing_punctuation_after_url_token() {
    let doc = object(
        run_tokenized(vec![Value::String(
            "Visit https://example.com.".to_string().into(),
        )])
        .expect("tokenized"),
    );
    let vocabulary = string_array_property(&doc, "Vocabulary");
    assert!(vocabulary.contains(&"https://example.com".to_string()));
    assert!(vocabulary.contains(&".".to_string()));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn tokenized_document_preserves_explicit_urls_with_uncommon_default_tlds() {
    let doc = object(
        run_tokenized(vec![Value::String(
            "Visit HTTPS://example.software and www.example.community."
                .to_string()
                .into(),
        )])
        .expect("tokenized"),
    );
    assert_eq!(
        documents_property(&doc),
        vec![vec![
            "Visit",
            "HTTPS://example.software",
            "and",
            "www.example.community",
            "."
        ]]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn tokenized_document_detects_bare_domains_with_configured_tlds() {
    let tlds = StringArray::new(vec!["zz".into(), "dev".into()], vec![1, 2]).unwrap();
    let doc = object(
        run_tokenized(vec![
            Value::String(
                "See example.zz, docs.example.dev/path and example.com"
                    .to_string()
                    .into(),
            ),
            Value::String("TopLevelDomains".to_string().into()),
            Value::StringArray(tlds),
        ])
        .expect("tokenized"),
    );
    assert_eq!(
        documents_property(&doc),
        vec![vec![
            "See",
            "example.zz",
            ",",
            "docs.example.dev/path",
            "and",
            "example",
            ".",
            "com"
        ]]
    );
    assert_eq!(
        string_array_property(&doc, "TopLevelDomains"),
        vec!["zz", "dev"]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn tokenized_document_respects_detect_patterns_subset() {
    let patterns =
        StringArray::new(vec!["hashtag".into(), "email-address".into()], vec![1, 2]).unwrap();
    let doc = object(
        run_tokenized(vec![
            Value::String(
                "Mail a@example.com #MATLAB at https://example.com :-D"
                    .to_string()
                    .into(),
            ),
            Value::String("DetectPatterns".to_string().into()),
            Value::StringArray(patterns),
        ])
        .expect("tokenized"),
    );
    assert_eq!(
        documents_property(&doc),
        vec![vec![
            "Mail",
            "a@example.com",
            "#MATLAB",
            "at",
            "https",
            ":",
            "/",
            "/",
            "example",
            ".",
            "com",
            ":",
            "-",
            "D"
        ]]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn tokenized_document_supports_custom_tokens_and_longest_conflict() {
    let custom = StringArray::new(vec!["C++".into(), "C++17".into()], vec![1, 2]).unwrap();
    let doc = object(
        run_tokenized(vec![
            Value::String("Use C++17 and C++.".to_string().into()),
            Value::String("CustomTokens".to_string().into()),
            Value::StringArray(custom),
        ])
        .expect("tokenized"),
    );
    assert_eq!(
        documents_property(&doc),
        vec![vec!["Use", "C++17", "and", "C++", "."]]
    );
    assert_eq!(
        type_details_property(&doc),
        vec![vec![
            "letters",
            "custom",
            "letters",
            "custom",
            "punctuation"
        ]]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn tokenized_document_supports_custom_token_table_types() {
    let table = table_from_columns(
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
    .expect("custom table");
    let doc = object(
        run_tokenized(vec![
            Value::String("Na+ in H2O".to_string().into()),
            Value::String("CustomTokens".to_string().into()),
            table,
        ])
        .expect("tokenized"),
    );
    assert_eq!(documents_property(&doc), vec![vec!["Na+", "in", "H2O"]]);
    assert_eq!(
        type_details_property(&doc),
        vec![vec!["ion", "letters", "formula"]]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn tokenized_document_supports_regex_table_and_regex_precedence() {
    let custom = StringArray::new(vec!["abc123".into()], vec![1, 1]).unwrap();
    let regex_table = table_from_columns(
        vec!["Pattern".into(), "Type".into()],
        vec![
            Value::StringArray(
                StringArray::new(vec![r"[a-z]+\d+".into(), r"abc\d+".into()], vec![2, 1]).unwrap(),
            ),
            Value::StringArray(
                StringArray::new(vec!["alnum".into(), "code".into()], vec![2, 1]).unwrap(),
            ),
        ],
    )
    .expect("regex table");
    let doc = object(
        run_tokenized(vec![
            Value::String("abc123 xyz9".to_string().into()),
            Value::String("CustomTokens".to_string().into()),
            Value::StringArray(custom),
            Value::String("RegularExpressions".to_string().into()),
            regex_table,
        ])
        .expect("tokenized"),
    );
    assert_eq!(documents_property(&doc), vec![vec!["abc123", "xyz9"]]);
    assert_eq!(type_details_property(&doc), vec![vec!["code", "alnum"]]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn tokenized_document_supports_non_table_custom_and_regex_vectors() {
    let custom = CellArray::new(
        vec![
            Value::String("R&D".to_string().into()),
            Value::String("C#".to_string().into()),
        ],
        1,
        2,
    )
    .unwrap();
    let regexes = StringArray::new(vec![r"\d{4}-\d{2}-\d{2}".into()], vec![1, 1]).unwrap();
    let doc = object(
        run_tokenized(vec![
            Value::String("R&D shipped C# on 2026-07-17.".to_string().into()),
            Value::String("CustomTokens".to_string().into()),
            Value::Cell(custom),
            Value::String("RegularExpressions".to_string().into()),
            Value::StringArray(regexes),
        ])
        .expect("tokenized"),
    );

    assert_eq!(
        documents_property(&doc),
        vec![vec!["R&D", "shipped", "C#", "on", "2026-07-17", "."]]
    );
    assert_eq!(
        type_details_property(&doc),
        vec![vec![
            "custom",
            "letters",
            "custom",
            "letters",
            "custom",
            "punctuation"
        ]]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn tokenized_document_rejects_invalid_custom_and_regex_options() {
    let err = run_tokenized(vec![
        Value::String("abc".to_string().into()),
        Value::String("RegularExpressions".to_string().into()),
        Value::String("(".to_string().into()),
    ])
    .expect_err("invalid regex");
    assert!(err
        .to_string()
        .contains("invalid RegularExpressions pattern"));

    let err = run_tokenized(vec![
        Value::String("abc".to_string().into()),
        Value::String("RegularExpressions".to_string().into()),
        Value::String(".*".to_string().into()),
    ])
    .expect_err("empty regex");
    assert!(err.to_string().contains("can match empty text"));

    let table = table_from_columns(
        vec!["Type".into()],
        vec![Value::StringArray(
            StringArray::new(vec!["custom".into()], vec![1, 1]).unwrap(),
        )],
    )
    .expect("bad custom table");
    let err = run_tokenized(vec![
        Value::String("abc".to_string().into()),
        Value::String("CustomTokens".to_string().into()),
        table,
    ])
    .expect_err("missing token variable");
    assert!(err.to_string().contains("must contain a Token variable"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn bag_of_words_counts_tokenized_documents() {
    let input = StringArray::new(
        vec![
            "an example of a short sentence".to_string(),
            "a second short sentence".to_string(),
        ],
        vec![2, 1],
    )
    .unwrap();
    let docs = run_tokenized(vec![Value::StringArray(input)]).expect("tokenized");
    let bag = object(run_bag(vec![docs]).expect("bag"));
    assert!(bag.class_name().is(BAG_OF_WORDS_CLASS));
    assert_eq!(
        string_array_property(&bag, "Vocabulary"),
        vec!["an", "example", "of", "a", "short", "sentence", "second"]
    );
    let Some(Value::Tensor(counts)) = bag.properties().get("Counts") else {
        panic!("expected Counts");
    };
    assert_eq!(counts.shape(), [2, 7]);
    assert_eq!(counts.materialize_f64()[0], 1.0);
    assert_eq!(counts.materialize_f64()[1], 0.0);
    assert_eq!(counts.materialize_f64()[3 * 2], 1.0);
    assert_eq!(counts.materialize_f64()[3 * 2 + 1], 1.0);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn bag_of_words_accepts_unique_words_and_counts() {
    let words = StringArray::new(vec!["alpha".into(), "beta".into()], vec![1, 2]).unwrap();
    let counts = Tensor::new(vec![2.0, 0.0, 1.0, 3.0], vec![2, 2]).unwrap();
    let bag = object(run_bag(vec![Value::StringArray(words), Value::Tensor(counts)]).expect("bag"));
    assert_eq!(bag.properties().get("NumDocuments"), Some(&Value::Num(2.0)));
    assert_eq!(bag.properties().get("NumWords"), Some(&Value::Num(2.0)));
}

#[test]
fn bag_of_words_accepts_all_integer_count_classes_with_double_model_metadata() {
    let words =
        || StringArray::new(vec!["alpha".into(), "beta".into()], vec![1, 2]).expect("words");
    let counts = [
        IntegerStorage::I8(vec![2, 3]),
        IntegerStorage::I16(vec![2, 3]),
        IntegerStorage::I32(vec![2, 3]),
        IntegerStorage::I64(vec![2, 3]),
        IntegerStorage::U8(vec![2, 3]),
        IntegerStorage::U16(vec![2, 3]),
        IntegerStorage::U32(vec![2, 3]),
        IntegerStorage::U64(vec![2, 3]),
    ];
    for storage in counts {
        let counts = Tensor::new_integer(storage, vec![1, 2]).expect("integer counts");
        let bag = object(
            run_bag(vec![Value::StringArray(words()), Value::Tensor(counts)]).expect("integer bag"),
        );
        let actual = tensor_property(&bag, "Counts");
        assert_eq!(actual.numeric_dtype(), runmat_value::NumericDType::F64);
        assert_eq!(actual.materialize_f64(), vec![2.0, 3.0]);
    }
}

#[test]
fn bag_of_words_accepts_exact_integer_scalar_counts() {
    let words = StringArray::new(vec!["alpha".into()], vec![1, 1]).expect("words");
    let bag = object(
        run_bag(vec![
            Value::StringArray(words),
            Value::Int(runmat_value::IntValue::U64(7)),
        ])
        .expect("scalar integer count"),
    );
    let actual = tensor_property(&bag, "Counts");
    assert_eq!(actual.shape(), [1, 1]);
    assert_eq!(actual.numeric_dtype(), runmat_value::NumericDType::F64);
    assert_eq!(actual.materialize_f64(), vec![7.0]);
}

#[test]
fn bag_of_words_wide_counts_cross_only_the_documented_double_property_boundary() {
    let words = StringArray::new(vec!["wide".into()], vec![1, 1]).expect("words");
    let wide = (1_u64 << 53) + 1;
    let counts = Tensor::new_integer(IntegerStorage::U64(vec![wide]), vec![1, 1]).expect("counts");
    let bag = object(run_bag(vec![Value::StringArray(words), Value::Tensor(counts)]).expect("bag"));
    let actual = tensor_property(&bag, "Counts");
    assert_eq!(actual.numeric_dtype(), runmat_value::NumericDType::F64);
    assert_eq!(actual.materialize_f64(), vec![wide as f64]);
}

#[test]
fn bag_of_words_rejects_resident_inputs_before_provider_access() {
    let resident = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 1],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .expect("resident numeric admission fixture")
        .handle;
    let error = run_bag(vec![Value::GpuTensor(resident)]).expect_err("resident input must reject");
    assert_eq!(error.identifier(), Some("RunMat:bagOfWords:InvalidInput"));
}

#[test]
fn bag_of_words_integer_capability_covers_all_classes() {
    assert_eq!(BAG_OF_WORDS_INTEGER_CAPABILITIES.len(), 1);
    assert_eq!(
        BAG_OF_WORDS_INTEGER_CAPABILITIES[0].inputs[0].classes,
        crate::builtins::common::integer_capability::ALL_INTEGER_CLASSES
    );
}

#[test]
fn bag_of_words_accepts_native_single_and_exact_integer_counts() {
    let words = StringArray::new(vec!["alpha".into(), "beta".into()], vec![1, 2]).unwrap();
    let single = Tensor::from_numeric_storage(NumericStorage::F32(vec![2.0, 3.0]), vec![1, 2])
        .expect("single counts");
    let bag = object(
        run_bag(vec![
            Value::StringArray(words.clone()),
            Value::Tensor(single),
        ])
        .expect("single bag"),
    );
    assert_eq!(
        tensor_property(&bag, "Counts").materialize_f64(),
        vec![2.0, 3.0]
    );

    let negative = Tensor::new_integer(IntegerStorage::I64(vec![1, -1]), vec![1, 2]).unwrap();
    assert!(run_bag(vec![Value::StringArray(words), Value::Tensor(negative),]).is_err());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn bag_of_words_rejects_duplicate_unique_words() {
    let words = StringArray::new(vec!["alpha".into(), "alpha".into()], vec![1, 2]).unwrap();
    let counts = Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap();
    let err = run_bag(vec![Value::StringArray(words), Value::Tensor(counts)])
        .expect_err("expected duplicate rejection");
    assert!(err.to_string().contains("duplicate"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn bag_counts_preserve_rank_one_vocabulary_columns_and_rank_zero_rejection() {
    let words = Value::StringArray(
        StringArray::new(vec!["alpha".into(), "beta".into()], vec![1, 2]).unwrap(),
    );
    let bag = run_bag(vec![
        words.clone(),
        Value::Tensor(Tensor::new(vec![2.0, 3.0], vec![2]).unwrap()),
    ])
    .expect("rank-one counts are one document with two vocabulary columns");
    let bag_object = object(bag.clone());
    let counts = tensor_property(&bag_object, "Counts");
    assert_eq!(counts.shape(), [1, 2]);
    assert_eq!(counts.materialize_f64(), vec![2.0, 3.0]);

    let filtered = object(run_remove_short(bag, Value::Num(4.0)).unwrap());
    assert_eq!(
        string_array_property(&filtered, "Vocabulary"),
        vec!["alpha"]
    );
    assert_eq!(
        tensor_property(&filtered, "Counts").materialize_f64(),
        vec![2.0]
    );

    let error = run_bag(vec![
        words,
        Value::Tensor(Tensor::new(vec![2.0], Vec::new()).unwrap()),
    ])
    .expect_err("rank-zero counts have no vocabulary columns");
    assert!(error.message().contains("counts columns (0)"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn bag_of_words_drops_missing_unique_word_and_count_column() {
    for middle in [runmat_value::StringElement::Missing, "<missing>".into()] {
        let missing = middle.is_missing();
        let words = StringArray::from_elements_unbounded(
            vec!["alpha".into(), middle, "beta".into()],
            vec![1, 3],
        )
        .unwrap();
        let original = vec![1.0, 0.0, 9.0, 9.0, 2.0, 3.0];
        let counts = Tensor::new(original.clone(), vec![2, 3]).unwrap();
        let bag =
            object(run_bag(vec![Value::StringArray(words), Value::Tensor(counts)]).expect("bag"));
        assert_eq!(
            string_array_property(&bag, "Vocabulary"),
            if missing {
                vec!["alpha", "beta"]
            } else {
                vec!["alpha", "<missing>", "beta"]
            }
        );
        let counts = tensor_property(&bag, "Counts");
        assert_eq!(counts.shape(), [2, if missing { 2 } else { 3 }]);
        assert_eq!(
            counts.materialize_f64(),
            if missing {
                vec![1.0, 0.0, 2.0, 3.0]
            } else {
                original
            }
        );
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn bag_of_words_checks_dense_count_size_before_allocation() {
    let err =
        checked_count_len(usize::MAX, 2, "bagOfWords").expect_err("expected overflow rejection");
    assert!(err.to_string().contains("overflow"));

    let err = checked_count_len(MAX_DENSE_BAG_COUNT_CELLS + 1, 1, "bagOfWords")
        .expect_err("expected dense size rejection");
    assert!(err.to_string().contains("sparse bag storage"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn remove_short_words_filters_documents_and_bag() {
    let docs = run_tokenized(vec![Value::String(
        "an example of a short sentence".to_string().into(),
    )])
    .expect("tokenized");
    let filtered_docs =
        object(run_remove_short(docs.clone(), Value::Num(2.0)).expect("remove docs"));
    assert_eq!(
        string_array_property(&filtered_docs, "Vocabulary"),
        vec!["example", "short", "sentence"]
    );

    let bag = run_bag(vec![docs]).expect("bag");
    let filtered_bag = object(run_remove_short(bag, Value::Num(2.0)).expect("remove bag"));
    assert_eq!(
        string_array_property(&filtered_bag, "Vocabulary"),
        vec!["example", "short", "sentence"]
    );
    let Some(Value::Tensor(counts)) = filtered_bag.properties().get("Counts") else {
        panic!("expected Counts");
    };
    assert_eq!(counts.shape(), [1, 3]);
    assert_eq!(counts.materialize_f64(), vec![1.0, 1.0, 1.0]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn remove_long_words_filters_documents_and_bag() {
    let input = StringArray::new(
        vec![
            "An example of a short sentence".to_string(),
            "A second compact note".to_string(),
        ],
        vec![2, 1],
    )
    .unwrap();
    let docs = run_tokenized(vec![Value::StringArray(input)]).expect("tokenized");
    let filtered_docs =
        object(run_remove_long(docs.clone(), Value::Num(7.0)).expect("remove docs"));
    assert_eq!(
        documents_property(&filtered_docs),
        vec![vec!["An", "of", "a", "short"], vec!["A", "second", "note"]]
    );
    assert_eq!(
        string_array_property(&filtered_docs, "Vocabulary"),
        vec!["An", "of", "a", "short", "A", "second", "note"]
    );

    let bag = run_bag(vec![docs]).expect("bag");
    let filtered_bag = object(run_remove_long(bag, Value::Num(7.0)).expect("remove bag"));
    assert_eq!(
        string_array_property(&filtered_bag, "Vocabulary"),
        vec!["An", "of", "a", "short", "A", "second", "note"]
    );
    let counts = tensor_property(&filtered_bag, "Counts");
    assert_eq!(counts.shape(), [2, 7]);
    assert_eq!(
        counts.materialize_f64(),
        vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn remove_words_filters_by_word_list_indices_and_ignore_case() {
    let input = StringArray::new(
        vec![
            "Short second sentence".to_string(),
            "short example sentence".to_string(),
        ],
        vec![2, 1],
    )
    .unwrap();
    let docs = run_tokenized(vec![Value::StringArray(input)]).expect("tokenized");
    let words = StringArray::new(vec!["short".into(), "example".into()], vec![1, 2]).unwrap();
    let filtered = object(
        run_remove_words(vec![
            docs.clone(),
            Value::StringArray(words),
            Value::String("IgnoreCase".to_string().into()),
            Value::Bool(true),
        ])
        .expect("remove words"),
    );
    assert_eq!(
        documents_property(&filtered),
        vec![vec!["second", "sentence"], vec!["sentence"]]
    );

    let filtered_by_index = object(
        run_remove_words(vec![
            docs.clone(),
            Value::Tensor(Tensor::new(vec![1.0, 3.0], vec![1, 2]).unwrap()),
        ])
        .expect("remove indexed words"),
    );
    assert_eq!(
        documents_property(&filtered_by_index),
        vec![vec!["second"], vec!["short", "example"]]
    );

    let bag = run_bag(vec![docs]).expect("bag");
    let mask = LogicalArray::new(vec![0, 1, 0, 1, 0], vec![1, 5]).unwrap();
    let filtered_bag =
        object(run_remove_words(vec![bag, Value::LogicalArray(mask)]).expect("remove mask"));
    assert_eq!(
        string_array_property(&filtered_bag, "Vocabulary"),
        vec!["Short", "sentence", "example"]
    );
    let counts = tensor_property(&filtered_bag, "Counts");
    assert_eq!(counts.shape(), [2, 3]);
    assert_eq!(counts.materialize_f64(), vec![1.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn remove_words_rejects_bad_indices_and_mask_lengths() {
    let docs =
        run_tokenized(vec![Value::String("alpha beta".to_string().into())]).expect("tokenized");
    let err = run_remove_words(vec![docs.clone(), Value::Num(0.0)])
        .expect_err("expected bad numeric index");
    assert!(err.to_string().contains("positive integers"));

    let mask = LogicalArray::new(vec![1, 0, 1], vec![1, 3]).unwrap();
    let err = run_remove_words(vec![docs, Value::LogicalArray(mask)])
        .expect_err("expected mask length mismatch");
    assert!(err.to_string().contains("logical index length"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn remove_stop_words_filters_tokenized_documents_with_case_option() {
    let input = StringArray::new(
        vec![
            "an example of a short sentence".to_string(),
            "The second short sentence".to_string(),
        ],
        vec![2, 1],
    )
    .unwrap();
    let docs = run_tokenized(vec![Value::StringArray(input)]).expect("tokenized");
    let filtered = object(run_remove_stop(vec![docs]).expect("remove stop words"));
    assert_eq!(
        documents_property(&filtered),
        vec![
            vec!["example", "short", "sentence"],
            vec!["second", "short", "sentence"],
        ]
    );

    let words = StringArray::new(
        vec!["The".to_string(), "the".to_string(), "word".to_string()],
        vec![1, 3],
    )
    .unwrap();
    let docs = run_tokenized(vec![
        Value::StringArray(words),
        Value::String("TokenizeMethod".to_string().into()),
        Value::String("none".to_string().into()),
    ])
    .expect("tokenized");
    let filtered = object(
        run_remove_stop(vec![
            docs,
            Value::String("IgnoreCase".to_string().into()),
            Value::Bool(false),
        ])
        .expect("case-sensitive remove stop words"),
    );
    assert_eq!(documents_property(&filtered), vec![vec!["The", "word"]]);
}

#[test]
fn remove_stop_words_rejects_integer_and_resident_inputs_before_provider_access() {
    let resident = Value::GpuTensor(
        runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![1, 1],
                runmat_accelerate_api::NumericElementType::F64,
                runmat_accelerate_api::GpuTensorStorage::Real,
            )
            .expect("resident numeric admission fixture")
            .handle,
    );
    for invalid in [Value::Int(runmat_value::IntValue::U8(1)), resident] {
        let error = run_remove_stop(vec![invalid]).expect_err("numeric input must reject");
        assert!(!error.message().to_ascii_lowercase().contains("provider"));
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn erase_punctuation_filters_document_tokens_by_token_type() {
    let docs = object(
        run_tokenized(vec![Value::String(
            "An example: email help@example.com, visit https://example.com."
                .to_string()
                .into(),
        )])
        .expect("tokenized"),
    );
    let filtered = object(
        erase_punctuation_tokenized_document(
            docs,
            crate::builtins::common::test_support::builtin_arguments(vec![]),
        )
        .expect("erase punctuation"),
    );
    assert_eq!(
        documents_property(&filtered),
        vec![vec![
            "An",
            "example",
            "email",
            "help@example.com",
            "visit",
            "https://example.com"
        ]]
    );

    let words = StringArray::new(
        vec![
            "it's".to_string(),
            "alpha-beta".to_string(),
            "help@example.com".to_string(),
            "https://example.com".to_string(),
        ],
        vec![1, 4],
    )
    .unwrap();
    let docs = object(
        run_tokenized(vec![
            Value::StringArray(words),
            Value::String("TokenizeMethod".to_string().into()),
            Value::String("none".to_string().into()),
        ])
        .expect("tokenized"),
    );
    let filtered = object(
        erase_punctuation_tokenized_document(
            docs,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::String("TokenTypes".to_string().into()),
                Value::String("letters".to_string().into()),
            ]),
        )
        .expect("erase letters punctuation"),
    );
    assert_eq!(
        documents_property(&filtered),
        vec![vec![
            "its",
            "alphabeta",
            "help@example.com",
            "https://example.com"
        ]]
    );
}

#[test]
fn erase_punctuation_honors_and_preserves_custom_type_details() {
    let words = StringArray::new(vec!["C++".to_string(), "plain".to_string()], vec![1, 2]).unwrap();
    let mut docs = object(
        run_tokenized(vec![
            Value::StringArray(words),
            Value::String("TokenizeMethod".to_string().into()),
            Value::String("none".to_string().into()),
        ])
        .expect("tokenized"),
    );
    docs.replace_property_unbounded(
        "TypeDetails".to_string(),
        type_details_cell(&[vec!["language".to_string(), "letters".to_string()]])
            .expect("type details"),
    );
    let filtered = object(
        erase_punctuation_tokenized_document(
            docs,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::String("TokenTypes".to_string().into()),
                Value::String("language".to_string().into()),
            ]),
        )
        .expect("erase custom type"),
    );
    assert_eq!(documents_property(&filtered), vec![vec!["C", "plain"]]);
    assert_eq!(
        type_details_property(&filtered),
        vec![vec!["language", "letters"]]
    );
}

#[test]
fn erase_urls_supports_compatibility_target_tokenized_documents_and_preserves_shape() {
    let input = StringArray::new(
        vec![
            "visit https://example.com now".to_string(),
            "plain words".to_string(),
        ],
        vec![2, 1],
    )
    .unwrap();
    let docs = object(run_tokenized(vec![Value::StringArray(input)]).expect("tokenized"));
    let filtered = object(erase_urls_tokenized_document(docs).expect("erase URLs"));
    assert_eq!(
        documents_property(&filtered),
        vec![vec!["visit", "now"], vec!["plain", "words"]]
    );
    assert_eq!(
        tensor_property(&filtered, "Shape").materialize_f64(),
        vec![2.0, 1.0]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn rejects_unimplemented_japanese_tokenization() {
    let err = run_tokenized(vec![
        Value::String("東京に行きます".to_string().into()),
        Value::String("Language".to_string().into()),
        Value::String("ja".to_string().into()),
    ])
    .expect_err("expected unsupported ja");
    assert!(err.to_string().contains("MeCab"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn tokenized_document_rejects_invalid_detect_patterns() {
    let err = run_tokenized(vec![
        Value::String("email me at a@example.com".to_string().into()),
        Value::String("DetectPatterns".to_string().into()),
        Value::StringArray(
            StringArray::new(vec!["all".into(), "web-address".into()], vec![1, 2]).unwrap(),
        ),
    ])
    .expect_err("expected mixed all rejection");
    assert!(err.to_string().contains("specified alone"));

    let err = run_tokenized(vec![
        Value::String("email me at a@example.com".to_string().into()),
        Value::String("DetectPatterns".to_string().into()),
        Value::String("url".to_string().into()),
    ])
    .expect_err("expected unsupported pattern");
    assert!(err.to_string().contains("unsupported DetectPatterns"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn tokenized_document_rejects_invalid_top_level_domains() {
    let err = run_tokenized(vec![
        Value::String("visit example.com".to_string().into()),
        Value::String("TopLevelDomains".to_string().into()),
        Value::String("co.uk".to_string().into()),
    ])
    .expect_err("expected invalid tld");
    assert!(err.to_string().contains("TopLevelDomains"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn remove_short_words_requires_positive_integer_length() {
    let docs = run_tokenized(vec![Value::String("a short document".to_string().into())])
        .expect("tokenized");
    let zero =
        run_remove_short(docs.clone(), Value::Num(0.0)).expect_err("expected zero rejection");
    assert!(zero.to_string().contains("positive integer"));

    let fractional =
        run_remove_short(docs, Value::Num(1.5)).expect_err("expected fractional rejection");
    assert!(fractional.to_string().contains("positive integer"));
}

#[test]
fn text_analytics_lengths_preserve_typed_integers_and_validate_f64_bounds() {
    assert_eq!(
        parse_positive_integer(&Value::Int(runmat_value::IntValue::U16(3)), "test").unwrap(),
        3
    );
    assert_eq!(
        parse_positive_integer(
            &poisoned_integer_scalar(IntegerStorage::U64(vec![9])),
            "test"
        )
        .unwrap(),
        9
    );
    assert!(parse_bool_scalar(
        &poisoned_integer_scalar(IntegerStorage::U8(vec![1])),
        "test"
    )
    .unwrap());
    assert!(!parse_bool_scalar(
        &poisoned_integer_scalar(IntegerStorage::I16(vec![0])),
        "test"
    )
    .unwrap());
    for value in [
        Value::Int(runmat_value::IntValue::I8(-1)),
        Value::Num(1.5),
        Value::Num(usize::MAX as f64 + 1.0),
    ] {
        assert!(parse_positive_integer(&value, "test").is_err());
    }
}

#[test]
fn remove_words_indices_read_typed_integer_storage_exactly() {
    let tensor = poisoned_integer_vector(IntegerStorage::U16(vec![1, 3]), vec![1, 2]);

    assert_eq!(
        parse_remove_words_indices(&Value::Tensor(tensor)).expect("indices"),
        vec![0, 2]
    );
}

#[test]
fn remove_words_indices_do_not_collapse_adjacent_wide_uint64_values() {
    let lower = (1_u64 << 53) + 3;
    let upper = lower + 1;
    let tensor = poisoned_integer_vector(IntegerStorage::U64(vec![lower, upper]), vec![1, 2]);
    assert_eq!(
        parse_remove_words_indices(&Value::Tensor(tensor)).expect("wide indices"),
        vec![lower as usize - 1, upper as usize - 1]
    );
    assert_eq!(
        parse_remove_words_indices(&Value::Int(runmat_value::IntValue::U64(upper)))
            .expect("scalar index"),
        vec![upper as usize - 1]
    );
}

#[test]
fn bag_column_filters_read_typed_integer_storage_exactly() {
    let mut bag = ObjectInstance::new(BAG_OF_WORDS_CLASS.to_string());
    bag.replace_property_unbounded(
        "Vocabulary".to_string(),
        Value::StringArray(
            StringArray::new(vec!["keep".to_string(), "drop".to_string()], vec![1, 2]).unwrap(),
        ),
    );
    bag.replace_property_unbounded(
        "Counts".to_string(),
        Value::Tensor(poisoned_integer_vector(
            IntegerStorage::U16(vec![1, 2, 3, 4]),
            vec![2, 2],
        )),
    );
    bag.replace_property_unbounded("NumWords".to_string(), Value::Num(2.0));
    bag.replace_property_unbounded("NumDocuments".to_string(), Value::Num(2.0));

    let filtered = object(
        run_remove_words(vec![
            Value::Object(bag),
            Value::String("drop".to_string().into()),
        ])
        .expect("filtered"),
    );

    assert_eq!(string_array_property(&filtered, "Vocabulary"), vec!["keep"]);
    let counts = tensor_property(&filtered, "Counts");
    assert_eq!(counts.shape(), [2, 1]);
    assert_eq!(counts.materialize_f64(), vec![1.0, 2.0]);
}
