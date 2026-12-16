use super::*;
use runmat_value::{CellArray, IntegerStorage, Utf16CodeUnit};

#[test]
fn word_input_reads_row_major_utf16_without_cross_row_surrogates() {
    let rows = CharArray::from_code_units(
        vec![
            Utf16CodeUnit::from_raw('A' as u16),
            Utf16CodeUnit::from_raw('B' as u16),
            Utf16CodeUnit::from_raw('C' as u16),
            Utf16CodeUnit::from_raw('D' as u16),
        ],
        2,
        2,
    )
    .expect("character rows");
    let words =
        word_input_from_value(&Value::CharArray(rows), "wordEncoding").expect("row-major words");
    assert_eq!(words.words, vec!["AB".to_string(), "CD".to_string()]);

    let empty = CharArray::from_code_units(Vec::new(), 0, 3).expect("0-by-3 character array");
    let empty_words =
        word_input_from_value(&Value::CharArray(empty), "wordEncoding").expect("empty geometry");
    assert_eq!(empty_words.words, vec![String::new()]);

    let split_pair = CharArray::from_code_units(
        vec![
            Utf16CodeUnit::from_raw(0xD83D),
            Utf16CodeUnit::from_raw(0xDE42),
        ],
        2,
        1,
    )
    .expect("raw units");
    let error = word_input_from_value(&Value::CharArray(split_pair), "wordEncoding")
        .err()
        .expect("surrogates cannot join across rows");
    assert_eq!(
        error.identifier(),
        WORD_ENCODING_ERROR_INVALID_INPUT.identifier
    );
}

fn poisoned_integer_scalar(storage: IntegerStorage) -> Value {
    let tensor = Tensor::new_integer(storage, vec![1, 1]).expect("integer tensor");
    Value::Tensor(tensor)
}

fn poisoned_integer_vector(storage: IntegerStorage, cols: usize) -> Value {
    let tensor = Tensor::new_integer(storage, vec![1, cols]).expect("integer tensor");
    Value::Tensor(tensor)
}

fn tokenized_document_object(rows: Vec<Vec<&str>>) -> ObjectInstance {
    let values = rows
        .into_iter()
        .map(|row| {
            let len = row.len();
            Value::StringArray(
                StringArray::new(
                    row.into_iter().map(str::to_string).collect::<Vec<_>>(),
                    vec![1, len],
                )
                .unwrap(),
            )
        })
        .collect::<Vec<_>>();
    let rows = values.len();
    let documents = CellArray::new(values, rows, 1).unwrap();
    let mut object = ObjectInstance::new(TOKENIZED_DOCUMENT_CLASS.to_string());
    object.replace_property_unbounded("Documents".to_string(), Value::Cell(documents));
    object
}

#[test]
fn scalar_option_parsers_read_typed_integer_storage_exactly() {
    assert_eq!(
        numeric_scalar(
            &poisoned_integer_scalar(IntegerStorage::U16(vec![12])),
            "wordEncoding",
            "MaxNumWords"
        )
        .expect("numeric"),
        12.0
    );
    assert!(parse_bool_scalar(
        &poisoned_integer_scalar(IntegerStorage::U8(vec![1])),
        "wordEncoding"
    )
    .expect("bool"));
    assert!(!parse_bool_scalar(
        &poisoned_integer_scalar(IntegerStorage::I16(vec![0])),
        "wordEncoding"
    )
    .expect("bool"));
}

#[test]
fn numeric_input_reads_typed_integer_storage_exactly() {
    let input = numeric_input_from_value(
        &poisoned_integer_vector(IntegerStorage::I16(vec![2, 3]), 2),
        "ind2word",
    )
    .expect("numeric");

    assert_eq!(
        input.values,
        vec![
            NumericIndex::Integer(IntValue::I16(2)),
            NumericIndex::Integer(IntValue::I16(3))
        ]
    );
    assert_eq!(input.shape, vec![1, 2]);
}

#[tokio::test]
async fn word_encoding_builds_first_seen_and_frequency_vocabularies() {
    let documents = Value::Object(tokenized_document_object(vec![
        vec!["beta", "alpha", "beta"],
        vec!["gamma", "alpha", "beta"],
    ]));
    let first_seen = word_encoding_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![documents.clone()]),
    )
    .await
    .unwrap();
    let Value::Object(first_seen) = first_seen else {
        panic!("expected object");
    };
    let model = word_encoding_from_object(&first_seen, "test").unwrap();
    assert_eq!(model.vocabulary, vec!["beta", "alpha", "gamma"]);

    let frequency = word_encoding_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            documents,
            Value::String("Order".into()),
            Value::String("frequency".into()),
            Value::String("MaxNumWords".into()),
            Value::Num(2.0),
        ]),
    )
    .await
    .unwrap();
    let Value::Object(frequency) = frequency else {
        panic!("expected object");
    };
    let model = word_encoding_from_object(&frequency, "test").unwrap();
    assert_eq!(model.vocabulary, vec!["beta", "alpha"]);
}

#[tokio::test]
async fn word_encoding_accepts_word_arrays_and_validates_options() {
    let words = Value::StringArray(
        StringArray::new(vec!["red".into(), "blue".into(), "red".into()], vec![1, 3]).unwrap(),
    );
    let enc = word_encoding_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![words]),
    )
    .await
    .unwrap();
    let Value::Object(enc) = enc else {
        panic!("expected object");
    };
    assert_eq!(enc.properties().get("NumWords"), Some(&Value::Num(2.0)));

    let err = word_encoding_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("x".into()),
            Value::String("Order".into()),
            Value::String("frequency".into()),
        ]),
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("only supported for tokenizedDocument input"),
        "{err}"
    );
}

#[tokio::test]
async fn word_encoding_typed_maximum_is_a_gated_exact_control() {
    let documents = Value::Object(tokenized_document_object(vec![vec!["alpha", "beta"]]));
    let args = vec![
        documents,
        Value::String("MaxNumWords".into()),
        Value::Int(IntValue::U64(1)),
    ];
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = word_encoding_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args.clone()),
    )
    .await
    .expect_err("typed MaxNumWords is gated in strict mode");
    assert_eq!(
        error.identifier(),
        WORD_ENCODING_INTEGER_MAX_WORDS_EXTENSION.error_identifier
    );
    drop(_strict);

    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let value = word_encoding_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
    .expect("RunMat mode accepts typed MaxNumWords");
    let Value::Object(object) = value else {
        panic!("expected wordEncoding object");
    };
    assert_eq!(
        word_encoding_from_object(&object, "test")
            .unwrap()
            .vocabulary,
        vec!["alpha"]
    );
}

#[tokio::test]
async fn word2ind_preserves_shape_and_supports_ignore_case() {
    let enc = word_encoding_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::StringArray(
            StringArray::new(vec!["Alpha".into(), "beta".into()], vec![1, 2]).unwrap(),
        )]),
    )
    .await
    .unwrap();
    let words = Value::StringArray(
        StringArray::new(
            vec![
                "beta".into(),
                "missing".into(),
                "alpha".into(),
                "Alpha".into(),
            ],
            vec![2, 2],
        )
        .unwrap(),
    );
    let out = word2ind_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            enc,
            words,
            Value::String("IgnoreCase".into()),
            Value::Bool(true),
        ]),
    )
    .await
    .unwrap();
    let Value::Tensor(indices) = out else {
        panic!("expected tensor");
    };
    assert_eq!(indices.shape(), &[2, 2]);
    assert_eq!(indices.materialize_f64()[0], 2.0);
    assert!(indices.materialize_f64()[1].is_nan());
    assert_eq!(indices.materialize_f64()[2], 1.0);
    assert_eq!(indices.materialize_f64()[3], 1.0);
}

#[tokio::test]
async fn word2ind_rejects_integer_words_before_object_validation() {
    let error = word2ind_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("not an object".into()),
            Value::Int(IntValue::U8(1)),
        ]),
    )
    .await
    .expect_err("integer words are outside the text-only surface");
    assert!(error.message().contains("must be host text"));
}

#[tokio::test]
async fn ind2word_preserves_numeric_shape_and_rejects_bad_indices() {
    let enc = word_encoding_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::StringArray(
            StringArray::new(
                vec!["red".into(), "blue".into(), "green".into()],
                vec![1, 3],
            )
            .unwrap(),
        )]),
    )
    .await
    .unwrap();
    let out = ind2word_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            enc.clone(),
            Value::Tensor(Tensor::new(vec![1.0, 3.0], vec![1, 2]).unwrap()),
        ]),
    )
    .await
    .unwrap();
    let Value::StringArray(words) = out else {
        panic!("expected string array");
    };
    assert_eq!(words.shape, vec![1, 2]);
    assert_eq!(words.data(), vec!["red", "green"]);

    let err = ind2word_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![enc, Value::Num(4.0)]),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("exceeds vocabulary"), "{err}");
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn ind2word_preserves_rank_zero_and_rank_one_numeric_shapes() {
    let enc = futures::executor::block_on(word_encoding_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::StringArray(
            StringArray::new(vec!["red".into(), "blue".into()], vec![1, 2]).unwrap(),
        )]),
    ))
    .unwrap();

    for (indices, expected_shape, expected_words) in [
        (
            Tensor::new(vec![2.0], vec![]).unwrap(),
            Vec::new(),
            vec!["blue".to_string()],
        ),
        (
            Tensor::new(vec![1.0, 2.0], vec![2]).unwrap(),
            vec![2],
            vec!["red".to_string(), "blue".to_string()],
        ),
    ] {
        let value = futures::executor::block_on(ind2word_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                enc.clone(),
                Value::Tensor(indices),
            ]),
        ))
        .expect("ind2word low-rank input");
        let Value::StringArray(words) = value else {
            panic!("expected string array")
        };
        assert_eq!(words.shape, expected_shape);
        assert_eq!(words.data(), expected_words);
    }
}

#[test]
fn ind2word_extensions_gate_before_gather_and_integer_indices_stay_exact() {
    let enc = futures::executor::block_on(word_encoding_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::StringArray(
            StringArray::new(vec!["red".into(), "blue".into()], vec![1, 2]).unwrap(),
        )]),
    ))
    .unwrap();

    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let integer_error = futures::executor::block_on(ind2word_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                enc.clone(),
                poisoned_integer_vector(IntegerStorage::U64(vec![1]), 1),
            ]),
        ))
        .unwrap_err();
        assert_eq!(
            integer_error.identifier(),
            Some("RunMat:compatibility:Ind2wordTypedIntegerExtension")
        );
        let matrix_error = futures::executor::block_on(ind2word_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                enc.clone(),
                Value::Tensor(Tensor::new(vec![1.0, 2.0, 1.0, 2.0], vec![2, 2]).unwrap()),
            ]),
        ))
        .unwrap_err();
        assert_eq!(
            matrix_error.identifier(),
            Some("RunMat:compatibility:Ind2wordNonvectorExtension")
        );
    }

    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let wide = futures::executor::block_on(ind2word_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            enc.clone(),
            poisoned_integer_vector(IntegerStorage::U64(vec![(1_u64 << 53) + 1]), 1),
        ]),
    ))
    .unwrap_err();
    assert!(wide.message().contains("exceeds vocabulary"));

    crate::builtins::common::test_support::with_test_provider(|provider| {
        let tensor = Tensor::new(vec![1.0], vec![1, 1]).unwrap();
        let handle = crate::builtins::common::gpu_helpers::upload_tensor(provider, &tensor)
            .expect("resident indices");
        runmat_accelerate::fusion_residency::mark(&handle);
        let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = futures::executor::block_on(ind2word_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                enc.clone(),
                Value::GpuTensor(handle.clone()),
            ]),
        ))
        .unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:Ind2wordResidentExtension")
        );
        assert!(runmat_accelerate::fusion_residency::is_resident(&handle));
        handle.allocation_lease().validate_live().unwrap();
        handle.release().expect("release owned resident indices");
    });
}

#[tokio::test]
async fn is_vocabulary_word_supports_word_encoding() {
    let enc = word_encoding_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::StringArray(
            StringArray::new(vec!["RunMat".into(), "GPU".into()], vec![1, 2]).unwrap(),
        )]),
    )
    .await
    .unwrap();
    let words = Value::StringArray(
        StringArray::new(vec!["runmat".into(), "cpu".into()], vec![1, 2]).unwrap(),
    );
    let out = is_vocabulary_word_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            enc,
            words,
            Value::String("IgnoreCase".into()),
            Value::Bool(true),
        ]),
    )
    .await
    .unwrap();
    let Value::LogicalArray(mask) = out else {
        panic!("expected logical array");
    };
    assert_eq!(mask.shape, vec![1, 2]);
    assert_eq!(mask.data, vec![1, 0]);
}
