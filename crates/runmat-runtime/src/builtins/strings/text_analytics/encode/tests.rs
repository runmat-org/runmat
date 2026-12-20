use super::*;
use runmat_value::{IntValue, IntegerStorage, StringArray, Tensor};

fn run_encode(args: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(encode_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}

fn sparse(value: Value) -> SparseTensor {
    match value {
        Value::SparseTensor(sparse) => sparse,
        other => panic!("expected sparse tensor, got {other:?}"),
    }
}

fn string_array(values: &[&str], rows: usize, cols: usize) -> Value {
    Value::StringArray(
        StringArray::new(
            values.iter().map(|value| (*value).to_string()).collect(),
            vec![rows, cols],
        )
        .expect("string array"),
    )
}

fn tokenized(docs: &[&[&str]]) -> Value {
    let mut data = Vec::with_capacity(docs.len());
    for doc in docs {
        let row = doc
            .iter()
            .map(|token| Value::from(*token))
            .collect::<Vec<_>>();
        data.push(Value::Cell(
            CellArray::new(row, 1, doc.len()).expect("row cell"),
        ));
    }
    let mut object = ObjectInstance::new(TOKENIZED_DOCUMENT_CLASS.to_string());
    object.replace_property_unbounded(
        "Documents".to_string(),
        Value::Cell(CellArray::new(data, docs.len(), 1).expect("documents cell")),
    );
    object.replace_property_unbounded("NumDocuments".to_string(), Value::Num(docs.len() as f64));
    Value::Object(object)
}

fn bag_of_words(vocabulary: &[&str]) -> Value {
    let mut object = ObjectInstance::new(BAG_OF_WORDS_CLASS.to_string());
    object.replace_property_unbounded(
        "Vocabulary".to_string(),
        string_array(vocabulary, 1, vocabulary.len()),
    );
    object.replace_property_unbounded(
        "Counts".to_string(),
        Value::Tensor(Tensor::zeros(vec![0, vocabulary.len()])),
    );
    object.replace_property_unbounded("NumWords".to_string(), Value::Num(vocabulary.len() as f64));
    object.replace_property_unbounded("NumDocuments".to_string(), Value::Num(0.0));
    Value::Object(object)
}

fn bag_of_ngrams(ngrams: &[&[&str]], lengths: &[usize]) -> Value {
    let rows = ngrams.len();
    let cols = ngrams.iter().map(|ngram| ngram.len()).max().unwrap_or(0);
    let mut data = Vec::with_capacity(rows * cols);
    for col in 0..cols {
        for ngram in ngrams {
            data.push(ngram.get(col).copied().unwrap_or_default().to_string());
        }
    }
    let mut object = ObjectInstance::new(BAG_OF_NGRAMS_CLASS.to_string());
    object.replace_property_unbounded(
        "Ngrams".to_string(),
        Value::StringArray(StringArray::new(data, vec![rows, cols]).expect("ngrams")),
    );
    object.replace_property_unbounded(
        "NgramLengths".to_string(),
        Value::Tensor(
            Tensor::new(
                lengths.iter().map(|length| *length as f64).collect(),
                vec![1, lengths.len()],
            )
            .expect("lengths"),
        ),
    );
    object.replace_property_unbounded(
        "Counts".to_string(),
        Value::Tensor(Tensor::zeros(vec![0, ngrams.len()])),
    );
    object.replace_property_unbounded("NumNgrams".to_string(), Value::Num(ngrams.len() as f64));
    object.replace_property_unbounded("NumDocuments".to_string(), Value::Num(0.0));
    Value::Object(object)
}

#[test]
fn encodes_tokenized_documents_against_bag_of_words_rows() {
    let bag = bag_of_words(&["alpha", "beta", "gamma"]);
    let docs = tokenized(&[&["beta", "beta", "delta"], &["alpha", "gamma"]]);

    let out = sparse(run_encode(vec![bag, docs]).expect("encode"));
    assert_eq!((out.rows, out.cols), (2, 3));
    let dense = out.to_dense().unwrap();
    assert_eq!(dense.shape(), &[2, 3]);
    assert_eq!(dense.materialize_f64(), vec![0.0, 1.0, 2.0, 0.0, 0.0, 1.0]);
}

#[test]
fn encodes_word_vector_with_documents_in_columns() {
    let bag = bag_of_words(&["alpha", "beta", "gamma"]);

    let out = sparse(
        run_encode(vec![
            bag,
            string_array(&["beta", "gamma", "beta"], 1, 3),
            Value::from("DocumentsIn"),
            Value::from("columns"),
        ])
        .expect("encode"),
    );
    assert_eq!((out.rows, out.cols), (3, 1));
    let dense = out.to_dense().unwrap();
    assert_eq!(dense.shape(), &[3, 1]);
    assert_eq!(dense.materialize_f64(), vec![0.0, 2.0, 1.0]);
}

#[test]
fn encodes_multiple_documents_in_columns() {
    let bag = bag_of_words(&["alpha", "beta", "gamma"]);
    let docs = tokenized(&[&["beta", "beta", "delta"], &["alpha", "gamma"]]);

    let out = sparse(
        run_encode(vec![
            bag,
            docs,
            Value::from("DocumentsIn"),
            Value::from("columns"),
        ])
        .expect("encode"),
    );
    assert_eq!((out.rows, out.cols), (3, 2));
    let dense = out.to_dense().unwrap();
    assert_eq!(dense.shape(), &[3, 2]);
    assert_eq!(dense.materialize_f64(), vec![0.0, 2.0, 0.0, 1.0, 0.0, 1.0]);
}

#[test]
fn returns_sparse_zeros_for_empty_bag_and_unknown_terms() {
    let empty = sparse(run_encode(vec![bag_of_words(&[]), tokenized(&[&["alpha"]])]).unwrap());
    assert_eq!((empty.rows, empty.cols), (1, 0));
    assert_eq!(empty.col_ptrs, vec![0]);
    assert!(empty.row_indices.is_empty());
    assert!(empty.materialize_f64().is_empty());

    let unknown =
        sparse(run_encode(vec![bag_of_words(&["alpha", "beta"]), Value::from("gamma")]).unwrap());
    assert_eq!((unknown.rows, unknown.cols), (1, 2));
    assert_eq!(unknown.col_ptrs, vec![0, 0, 0]);
    assert!(unknown.row_indices.is_empty());
    assert!(unknown.materialize_f64().is_empty());
}

#[test]
fn force_cell_output_wraps_sparse_result() {
    let bag = bag_of_words(&["alpha", "beta"]);
    let out = run_encode(vec![
        bag,
        Value::from("alpha"),
        Value::from("ForceCellOutput"),
        Value::Bool(true),
    ])
    .expect("encode");
    let Value::Cell(cell) = out else {
        panic!("expected cell");
    };
    assert_eq!((cell.rows, cell.cols), (1, 1));
    let Value::SparseTensor(sparse) = &cell.data()[0] else {
        panic!("expected sparse cell element");
    };
    assert_eq!((sparse.rows, sparse.cols), (1, 2));
    let dense = sparse.to_dense().unwrap();
    assert_eq!(dense.shape(), &[1, 2]);
    assert_eq!(dense.materialize_f64(), vec![1.0, 0.0]);
}

#[test]
fn encodes_bag_of_ngrams_documents() {
    let bag = bag_of_ngrams(&[&["a"], &["b"], &["a", "b"], &["b", "a"]], &[1, 2]);
    let docs = tokenized(&[&["a", "b", "a", "b"]]);

    let out = sparse(run_encode(vec![bag, docs]).expect("encode"));
    assert_eq!(out.rows, 1);
    assert_eq!(out.cols, 4);
    let dense = out.to_dense().unwrap();
    assert_eq!(dense.shape(), &[1, 4]);
    assert_eq!(dense.materialize_f64(), vec![2.0, 2.0, 2.0, 1.0]);
}

#[test]
fn rejects_malformed_bag_of_ngrams_metadata() {
    let err = run_encode(vec![bag_of_ngrams(&[&[]], &[]), tokenized(&[&["a"]])])
        .expect_err("expected empty ngram rejection");
    assert!(err.to_string().contains("empty n-gram"));

    let err = run_encode(vec![
        bag_of_ngrams(&[&["a"], &["a"]], &[1]),
        tokenized(&[&["a"]]),
    ])
    .expect_err("expected duplicate ngram rejection");
    assert!(err.to_string().contains("duplicate n-gram"));
}

#[test]
fn rejects_bad_options_and_column_word_vectors() {
    let bag = bag_of_words(&["alpha"]);
    let err = run_encode(vec![
        bag.clone(),
        Value::from("alpha"),
        Value::from("DocumentsIn"),
        Value::from("pages"),
    ])
    .expect_err("expected bad option");
    assert!(err.to_string().contains("DocumentsIn"));

    let err = run_encode(vec![bag, string_array(&["alpha", "beta"], 2, 1)])
        .expect_err("expected column rejection");
    assert!(err.to_string().contains("row word vector"));
}

#[test]
fn rejects_invalid_force_cell_output_and_odd_options() {
    let bag = bag_of_words(&["alpha"]);
    let err = run_encode(vec![
        bag.clone(),
        Value::from("alpha"),
        Value::from("ForceCellOutput"),
        Value::from("yes"),
    ])
    .expect_err("expected invalid force cell output");
    assert!(err.to_string().contains("ForceCellOutput"));

    let err = run_encode(vec![bag, Value::from("alpha"), Value::from("DocumentsIn")])
        .expect_err("expected odd options rejection");
    assert!(err.to_string().contains("name-value options"));
}

#[test]
fn integer_force_cell_output_accepts_all_classes_exactly_in_runmat_mode() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    for flag in [
        IntValue::I8(-1),
        IntValue::I16(1),
        IntValue::I32(1),
        IntValue::I64(i64::MAX),
        IntValue::U8(1),
        IntValue::U16(1),
        IntValue::U32(1),
        IntValue::U64(u64::MAX),
    ] {
        let out = run_encode(vec![
            bag_of_words(&["alpha"]),
            Value::from("alpha"),
            Value::from("ForceCellOutput"),
            Value::Int(flag),
        ])
        .unwrap();
        assert!(matches!(out, Value::Cell(_)));
    }
    let zero = Tensor::new_integer(IntegerStorage::U64(vec![0]), vec![1, 1]).unwrap();
    let out = run_encode(vec![
        bag_of_words(&["alpha"]),
        Value::from("alpha"),
        Value::from("ForceCellOutput"),
        Value::Tensor(zero),
    ])
    .unwrap();
    assert!(matches!(out, Value::SparseTensor(_)));
}

#[test]
fn integer_force_cell_output_is_gated_in_matlab_mode() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let err = run_encode(vec![
        bag_of_words(&["alpha"]),
        Value::from("alpha"),
        Value::from("ForceCellOutput"),
        Value::Int(IntValue::U64(u64::MAX)),
    ])
    .unwrap_err();
    assert_eq!(
        err.identifier(),
        Some("RunMat:compatibility:EncodeNumericForceCellOutputExtension")
    );
}

#[test]
fn resident_numeric_documents_reject_before_provider_access() {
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
    let err = run_encode(vec![bag_of_words(&["alpha"]), resident]).unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:encode:InvalidInput"));
}

#[test]
fn resident_force_cell_output_rejects_before_provider_access_in_matlab_mode() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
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
    let err = run_encode(vec![
        bag_of_words(&["alpha"]),
        Value::from("alpha"),
        Value::from("ForceCellOutput"),
        resident,
    ])
    .unwrap_err();
    assert_eq!(
        err.identifier(),
        Some("RunMat:compatibility:EncodeResidentForceCellOutputExtension")
    );
}

#[test]
fn encode_dispatch_preserves_residency_until_builtin_preflight() {
    assert_eq!(GPU_SPEC.residency, ResidencyPolicy::NewHandle);
    let allocation = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 1],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .expect("resident numeric admission fixture");
    assert!(
        crate::builtins::common::gpu_helpers::exact_provider_for_handle(&allocation.handle)
            .is_none()
    );
    let resident = Value::GpuTensor(allocation.handle);
    let prepared = futures::executor::block_on(runmat_accelerate::prepare_builtin_args(
        "encode",
        &[resident],
    ))
    .expect("dispatcher must retain resident argument");
    assert!(matches!(prepared.as_slice(), [Value::GpuTensor(_)]));
    assert_eq!(allocation.probe.retirements(), 0);
    let Value::GpuTensor(retained) = &prepared[0] else {
        unreachable!()
    };
    retained.allocation_lease().validate_live().unwrap();
    drop(prepared);
    assert_eq!(allocation.probe.retirements(), 1);
}
