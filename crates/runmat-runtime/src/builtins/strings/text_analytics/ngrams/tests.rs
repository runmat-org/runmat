use super::*;
use crate::builtins::strings::text_analytics::documents::TOKENIZED_DOCUMENT_CLASS;
use runmat_value::{CellArray, IntegerStorage, NumericStorage};

fn run(args: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(bag_of_ngrams_builtin(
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

fn tokenized(documents: Vec<Vec<&str>>) -> Value {
    let values = documents
        .into_iter()
        .map(|doc| {
            let len = doc.len();
            Value::StringArray(
                StringArray::new(
                    doc.into_iter().map(str::to_string).collect::<Vec<_>>(),
                    vec![1, len],
                )
                .unwrap(),
            )
        })
        .collect::<Vec<_>>();
    let rows = values.len();
    let mut object = ObjectInstance::new(TOKENIZED_DOCUMENT_CLASS.to_string());
    object.replace_property_unbounded(
        "Documents".to_string(),
        Value::Cell(CellArray::new(values, rows, 1).unwrap()),
    );
    Value::Object(object)
}

#[test]
fn parse_lengths_reads_typed_integer_storage_exactly() {
    let tensor =
        Tensor::new_integer(IntegerStorage::U16(vec![1, 3]), vec![1, 2]).expect("integer tensor");

    assert_eq!(
        parse_lengths(&Value::Tensor(tensor)).expect("lengths"),
        vec![1, 3]
    );
}

#[test]
fn accepts_all_integer_count_and_length_classes_with_double_model_metadata() {
    let ngrams = || {
        StringArray::new(
            vec!["a".into(), "b".into(), "b".into(), "c".into()],
            vec![2, 2],
        )
        .expect("ngrams")
    };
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
    let lengths = [
        IntegerStorage::I8(vec![2]),
        IntegerStorage::I16(vec![2]),
        IntegerStorage::I32(vec![2]),
        IntegerStorage::I64(vec![2]),
        IntegerStorage::U8(vec![2]),
        IntegerStorage::U16(vec![2]),
        IntegerStorage::U32(vec![2]),
        IntegerStorage::U64(vec![2]),
    ];
    for (count_storage, length_storage) in counts.into_iter().zip(lengths) {
        let count_tensor = Tensor::new_integer(count_storage, vec![1, 2]).expect("integer counts");
        let length_tensor =
            Tensor::new_integer(length_storage, vec![1, 1]).expect("integer length");
        let bag = object(
            run(vec![
                Value::StringArray(ngrams()),
                Value::Tensor(count_tensor),
                Value::String("NgramLengths".into()),
                Value::Tensor(length_tensor),
            ])
            .expect("integer bag"),
        );
        let actual_counts = tensor_property(&bag, "Counts");
        assert_eq!(
            actual_counts.numeric_dtype(),
            runmat_value::NumericDType::F64
        );
        assert_eq!(actual_counts.materialize_f64(), vec![2.0, 3.0]);
        let actual_lengths = tensor_property(&bag, "NgramLengths");
        assert_eq!(
            actual_lengths.numeric_dtype(),
            runmat_value::NumericDType::F64
        );
        assert_eq!(actual_lengths.materialize_f64(), vec![2.0]);
    }
}

#[test]
fn exact_wide_counts_cross_only_the_documented_double_property_boundary() {
    let ngrams = StringArray::new(vec!["wide".into()], vec![1, 1]).expect("ngrams");
    let wide = (1_u64 << 53) + 1;
    let counts = Tensor::new_integer(IntegerStorage::U64(vec![wide]), vec![1, 1]).expect("counts");
    let bag = object(run(vec![Value::StringArray(ngrams), Value::Tensor(counts)]).expect("bag"));
    let actual = tensor_property(&bag, "Counts");
    assert_eq!(actual.numeric_dtype(), runmat_value::NumericDType::F64);
    assert_eq!(actual.materialize_f64(), vec![wide as f64]);
}

#[test]
fn rejects_resident_inputs_before_provider_access() {
    let allocation = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 1],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .expect("resident numeric admission fixture");
    let caller_alias = allocation.handle.clone();
    let error = run(vec![Value::GpuTensor(allocation.handle)])
        .expect_err("resident text-model input must reject");
    assert_eq!(error.identifier(), Some("RunMat:bagOfNgrams:InvalidInput"));
    assert_eq!(allocation.probe.retirements(), 0);
    caller_alias.allocation_lease().validate_live().unwrap();
    drop(error);
    drop(caller_alias);
    assert_eq!(allocation.probe.retirements(), 1);
}

#[test]
fn integer_capabilities_cover_counts_and_lengths() {
    assert_eq!(BAG_OF_NGRAMS_INTEGER_CAPABILITIES.len(), 2);
    assert_eq!(
        BAG_OF_NGRAMS_INTEGER_CAPABILITIES[0].inputs[0].classes,
        crate::builtins::common::integer_capability::ALL_INTEGER_CLASSES
    );
    assert_eq!(
        BAG_OF_NGRAMS_INTEGER_CAPABILITIES[1].inputs[0].classes,
        crate::builtins::common::integer_capability::ALL_INTEGER_CLASSES
    );
}

#[test]
fn parse_lengths_rejects_empty_typed_integer_storage_without_mirror() {
    let tensor = Tensor::new_integer(IntegerStorage::U16(Vec::new()), vec![0, 0]).expect("empty");

    let err = parse_lengths(&Value::Tensor(tensor)).expect_err("empty should reject");
    assert!(
        err.message()
            .contains("NgramLengths must be a positive integer scalar or vector"),
        "{}",
        err.message()
    );
}

fn string_array_property(object: &ObjectInstance, name: &str) -> StringArray {
    let Some(Value::StringArray(array)) = object.properties().get(name) else {
        panic!("expected string array property {name}");
    };
    array.clone()
}

fn tensor_property(object: &ObjectInstance, name: &str) -> Tensor {
    let Some(Value::Tensor(tensor)) = object.properties().get(name) else {
        panic!("expected tensor property {name}");
    };
    tensor.clone()
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn counts_default_bigrams_from_tokenized_documents() {
    let bag = object(
        run(vec![tokenized(vec![
            vec!["a", "b", "a"],
            vec!["a", "b", "c"],
        ])])
        .expect("bag"),
    );
    assert!(bag.class_name().is(BAG_OF_NGRAMS_CLASS));
    assert_eq!(bag.properties().get("NumDocuments"), Some(&Value::Num(2.0)));
    assert_eq!(bag.properties().get("NumNgrams"), Some(&Value::Num(3.0)));

    let ngrams = string_array_property(&bag, "Ngrams");
    assert_eq!(ngrams.shape, vec![3, 2]);
    assert_eq!(
        ngrams.data(),
        vec!["a", "b", "b", "b", "a", "c"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>()
    );
    let counts = tensor_property(&bag, "Counts");
    assert_eq!(counts.shape(), [2, 3]);
    assert_eq!(counts.materialize_f64(), vec![1.0, 1.0, 1.0, 0.0, 0.0, 1.0]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn accepts_ngram_lengths_vector() {
    let lengths = Tensor::new(vec![1.0, 3.0], vec![1, 2]).unwrap();
    let bag = object(
        run(vec![
            Value::StringArray(
                StringArray::new(vec!["a".into(), "b".into(), "c".into()], vec![1, 3]).unwrap(),
            ),
            Value::String("NgramLengths".to_string().into()),
            Value::Tensor(lengths),
        ])
        .expect("bag"),
    );
    let ngram_lengths = tensor_property(&bag, "NgramLengths");
    assert_eq!(ngram_lengths.materialize_f64(), vec![1.0, 3.0]);
    assert_eq!(bag.properties().get("NumNgrams"), Some(&Value::Num(4.0)));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn accepts_unique_ngram_matrix_and_counts() {
    let ngrams = StringArray::new(
        vec!["a".into(), "b".into(), "b".into(), "c".into()],
        vec![2, 2],
    )
    .unwrap();
    let counts = Tensor::new(vec![2.0, 0.0, 1.0, 3.0], vec![2, 2]).unwrap();
    let bag = object(run(vec![Value::StringArray(ngrams), Value::Tensor(counts)]).expect("bag"));
    assert_eq!(bag.properties().get("NumDocuments"), Some(&Value::Num(2.0)));
    assert_eq!(bag.properties().get("NumNgrams"), Some(&Value::Num(2.0)));
    assert_eq!(
        tensor_property(&bag, "NgramLengths").materialize_f64(),
        vec![2.0]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn accepts_native_single_and_rejects_negative_exact_integer_counts() {
    let ngrams = StringArray::new(
        vec!["a".into(), "b".into(), "b".into(), "c".into()],
        vec![2, 2],
    )
    .unwrap();
    let single = Tensor::from_numeric_storage(NumericStorage::F32(vec![2.0, 3.0]), vec![1, 2])
        .expect("single counts");
    let bag = object(
        run(vec![
            Value::StringArray(ngrams.clone()),
            Value::Tensor(single),
        ])
        .expect("single bag"),
    );
    assert_eq!(
        tensor_property(&bag, "Counts").materialize_f64(),
        vec![2.0, 3.0]
    );

    let negative = Tensor::new_integer(IntegerStorage::I64(vec![1, -1]), vec![1, 2]).unwrap();
    assert!(run(vec![Value::StringArray(ngrams), Value::Tensor(negative),]).is_err());

    let one_ngram = StringArray::new(vec!["a".into(), "b".into()], vec![1, 2]).unwrap();
    let rank_zero = Tensor::new(vec![1.0], Vec::new()).expect("rank-zero counts");
    let error = run(vec![
        Value::StringArray(one_ngram),
        Value::Tensor(rank_zero),
    ])
    .expect_err("rank-zero counts retain zero-column matrix geometry");
    assert!(
        error.message().contains("counts columns (0)"),
        "unexpected error: {error}"
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn infers_and_filters_unique_ngram_lengths() {
    let ngrams = StringArray::new(
        vec![
            "a".into(),
            "b".into(),
            "d".into(),
            "".into(),
            "c".into(),
            "e".into(),
        ],
        vec![3, 2],
    )
    .unwrap();
    let counts = Tensor::new(vec![2.0, 0.0, 4.0], vec![1, 3]).unwrap();
    let bag = object(
        run(vec![
            Value::StringArray(ngrams.clone()),
            Value::Tensor(counts.clone()),
        ])
        .expect("bag"),
    );
    assert_eq!(
        tensor_property(&bag, "NgramLengths").materialize_f64(),
        vec![1.0, 2.0]
    );

    let filtered = object(
        run(vec![
            Value::StringArray(ngrams),
            Value::Tensor(counts),
            Value::String("NgramLengths".to_string().into()),
            Value::Num(2.0),
        ])
        .expect("bag"),
    );
    assert_eq!(
        filtered.properties().get("NumNgrams"),
        Some(&Value::Num(2.0))
    );
    assert_eq!(
        tensor_property(&filtered, "NgramLengths").materialize_f64(),
        vec![2.0]
    );
    assert_eq!(
        tensor_property(&filtered, "Counts").materialize_f64(),
        vec![0.0, 4.0]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn accepts_cell_unique_ngram_matrix_in_column_major_order() {
    let cells = vec![
        Value::String("a".into()),
        Value::String("c".into()),
        Value::String("e".into()),
        Value::String("b".into()),
        Value::String("d".into()),
        Value::String("f".into()),
    ];
    let ngrams = CellArray::new(cells, 3, 2).unwrap();
    let counts = Tensor::new(vec![2.0, 3.0, 4.0], vec![1, 3]).unwrap();
    let bag = object(run(vec![Value::Cell(ngrams), Value::Tensor(counts)]).expect("bag"));
    let ngrams = string_array_property(&bag, "Ngrams");
    assert_eq!(
        ngrams.data(),
        vec!["a", "c", "e", "b", "d", "f"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>()
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn rejects_non_tokenized_column_word_vectors() {
    let err = run(vec![Value::StringArray(
        StringArray::new(vec!["a".into(), "b".into()], vec![2, 1]).unwrap(),
    )])
    .expect_err("expected column word vector rejection");
    assert!(
        err.to_string().contains("row word vector"),
        "unexpected error: {err}"
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn reports_bag_of_ngrams_identifier() {
    let err = run(vec![
        Value::String("a b c".to_string().into()),
        Value::String("NgramLengths".to_string().into()),
        Value::Num(0.0),
    ])
    .expect_err("expected bad length rejection");
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:bagOfNgrams:InvalidInput")
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn drops_missing_unique_ngram_and_count_column() {
    for element in [runmat_value::StringElement::Missing, "<missing>".into()] {
        let missing = element.is_missing();
        let ngrams = StringArray::from_elements_unbounded(
            vec!["a".into(), element, "b".into(), "ignored".into()],
            vec![2, 2],
        )
        .unwrap();
        let original = vec![4.0, 9.0, 5.0, 9.0];
        let counts = Tensor::new(original.clone(), vec![2, 2]).unwrap();
        let bag =
            object(run(vec![Value::StringArray(ngrams), Value::Tensor(counts)]).expect("bag"));
        let columns = if missing { 1 } else { 2 };
        assert_eq!(
            bag.properties().get("NumNgrams"),
            Some(&Value::Num(columns as f64))
        );
        let counts = tensor_property(&bag, "Counts");
        assert_eq!(counts.shape(), [2, columns]);
        assert_eq!(
            counts.materialize_f64(),
            if missing { vec![4.0, 9.0] } else { original }
        );
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn rejects_duplicate_unique_ngrams_and_bad_lengths() {
    let ngrams = StringArray::new(
        vec!["a".into(), "a".into(), "b".into(), "b".into()],
        vec![2, 2],
    )
    .unwrap();
    let counts = Tensor::new(vec![1.0, 1.0], vec![1, 2]).unwrap();
    let err = run(vec![Value::StringArray(ngrams), Value::Tensor(counts)])
        .expect_err("expected duplicate ngram rejection");
    assert!(err.to_string().contains("duplicate"));

    let err = run(vec![
        Value::String("a b c".to_string().into()),
        Value::String("NgramLengths".to_string().into()),
        Value::Num(0.0),
    ])
    .expect_err("expected bad length rejection");
    assert!(err.to_string().contains("positive integers"));
}
