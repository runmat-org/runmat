use super::*;
use runmat_builtins::BuiltinIntegerOutputClassRule;
use runmat_value::{CellArray, IntegerComplexStorage, IntegerStorage, ObjectInstance, StringArray};

fn dense_sparse(value: Value) -> Tensor {
    match value {
        Value::SparseTensor(sparse) => sparse.to_dense().expect("dense sparse"),
        other => panic!("expected sparse tensor, got {other:?}"),
    }
}

fn tensor(data: Vec<f64>, rows: usize, cols: usize) -> Value {
    Value::Tensor(Tensor::new(data, vec![rows, cols]).expect("tensor"))
}

#[tokio::test]
async fn integer_gate_all_classes_boundary_and_single_gate() {
    assert_eq!(
        COSINE_SIMILARITY_INTEGER_CAPABILITIES[0].inputs[0]
            .classes
            .len(),
        8
    );
    assert_eq!(
        COSINE_SIMILARITY_INTEGER_CAPABILITIES[0].output_class,
        BuiltinIntegerOutputClassRule::Double
    );
    let integer =
        || Value::Tensor(Tensor::new_integer(IntegerStorage::I8(vec![1, 0]), vec![1, 2]).unwrap());
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    assert!(cosine_similarity_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![integer()])
    )
    .await
    .is_err());
    assert!(cosine_similarity_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(
            Tensor::from_f32(vec![1.0, 0.0], vec![1, 2]).unwrap(),
        )])
    )
    .await
    .is_err());
    drop(_strict);

    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    for storage in [
        IntegerStorage::I8(vec![1, 0]),
        IntegerStorage::I16(vec![1, 0]),
        IntegerStorage::I32(vec![1, 0]),
        IntegerStorage::I64(vec![1, 0]),
        IntegerStorage::U8(vec![1, 0]),
        IntegerStorage::U16(vec![1, 0]),
        IntegerStorage::U32(vec![1, 0]),
        IntegerStorage::U64(vec![1, 0]),
    ] {
        let value = Value::Tensor(Tensor::new_integer(storage, vec![1, 2]).unwrap());
        assert!(matches!(
            cosine_similarity_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![value])
            )
            .await
            .unwrap(),
            Value::SparseTensor(_)
        ));
    }
    let wide = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![(1_u64 << 53) + 1, 0]), vec![1, 2]).unwrap(),
    );
    assert!(cosine_similarity_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![wide])
    )
    .await
    .is_err());
    let exact_wide = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![1_u64 << 54, 0]), vec![1, 2]).unwrap(),
    );
    assert!(cosine_similarity_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![exact_wide])
    )
    .await
    .is_ok());
    assert!(matches!(
        cosine_similarity_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Tensor(
                Tensor::from_f32(vec![1.0, 0.0], vec![1, 2]).unwrap(),
            )])
        )
        .await
        .unwrap(),
        Value::SparseTensor(_)
    ));
}

#[tokio::test]
async fn sparse_numeric_and_logical_inputs_use_their_matching_extension_gates() {
    let cases = [
        (
            Value::SparseTensor(
                SparseTensor::new_integer(
                    1,
                    2,
                    vec![0, 1, 1],
                    vec![0],
                    IntegerStorage::I8(vec![1]),
                )
                .expect("sparse integer"),
            ),
            COSINE_SIMILARITY_INTEGER_MATRIX_EXTENSION.error_identifier,
        ),
        (
            Value::SparseTensor(
                SparseTensor::new_f32(1, 2, vec![0, 1, 1], vec![0], vec![1.0])
                    .expect("sparse single"),
            ),
            COSINE_SIMILARITY_SINGLE_MATRIX_EXTENSION.error_identifier,
        ),
        (
            Value::SparseTensor(
                SparseTensor::new_logical(1, 2, vec![0, 1, 1], vec![0]).expect("sparse logical"),
            ),
            COSINE_SIMILARITY_LOGICAL_MATRIX_EXTENSION.error_identifier,
        ),
    ];
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    for (input, expected_identifier) in cases {
        let error = cosine_similarity_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![input]),
        )
        .await
        .expect_err("MATLAB mode rejects sparse extension input");
        assert_eq!(error.identifier(), expected_identifier);
    }
}

#[tokio::test]
async fn sparse_integer_storage_is_gated_exactly_before_double_computation() {
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    for storage in [
        IntegerStorage::I8(vec![1]),
        IntegerStorage::I16(vec![1]),
        IntegerStorage::I32(vec![1]),
        IntegerStorage::I64(vec![1]),
        IntegerStorage::U8(vec![1]),
        IntegerStorage::U16(vec![1]),
        IntegerStorage::U32(vec![1]),
        IntegerStorage::U64(vec![1]),
    ] {
        let sparse = SparseTensor::new_integer(1, 2, vec![0, 1, 1], vec![0], storage)
            .expect("typed sparse integer");
        assert!(matches!(
            cosine_similarity_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![
                    Value::SparseTensor(sparse)
                ])
            )
            .await
            .expect("exact sparse integer"),
            Value::SparseTensor(_)
        ));
    }

    let exact = SparseTensor::new_integer(
        1,
        2,
        vec![0, 1, 1],
        vec![0],
        IntegerStorage::U64(vec![1_u64 << 54]),
    )
    .expect("exact wide sparse integer");
    assert!(cosine_similarity_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::SparseTensor(exact)])
    )
    .await
    .is_ok());

    let lossy = SparseTensor::new_integer(
        1,
        2,
        vec![0, 1, 1],
        vec![0],
        IntegerStorage::U64(vec![(1_u64 << 53) + 1]),
    )
    .expect("lossy sparse integer");
    let error = cosine_similarity_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::SparseTensor(lossy)]),
    )
    .await
    .expect_err("lossy sparse integer must not enter the double domain");
    assert!(error.message().contains("exactly representable"));
}

#[tokio::test]
async fn sparse_logical_zero_norm_rows_preserve_nan_cosine_semantics() {
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let sparse = SparseTensor::new_logical(2, 2, vec![0, 1, 1], vec![0])
        .expect("sparse logical with a zero row");
    let out = dense_sparse(
        cosine_similarity_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::SparseTensor(
                sparse,
            )]),
        )
        .await
        .expect("sparse logical cosine"),
    );
    let values = out.materialize_f64();
    assert_eq!(values[0], 1.0);
    assert!(values[1].is_nan());
    assert!(values[2].is_nan());
    assert!(values[3].is_nan());
}

fn typed_complex_integer(real: Vec<i64>, imag: Vec<i64>) -> Value {
    let storage = IntegerComplexStorage::new(IntegerStorage::I64(real), IntegerStorage::I64(imag))
        .expect("typed complex integer storage");
    Value::ComplexTensor(
        ComplexTensor::new_integer(storage, vec![1, 2]).expect("typed complex tensor"),
    )
}

#[tokio::test]
async fn typed_complex_integer_roles_are_gated_and_return_complex_double() {
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    for args in [
        vec![typed_complex_integer(vec![1, 0], vec![1, 0])],
        vec![
            tensor(vec![1.0, 0.0], 1, 2),
            typed_complex_integer(vec![1, 0], vec![1, 0]),
        ],
    ] {
        let error = cosine_similarity_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(args),
        )
        .await
        .expect_err("MATLAB mode rejects typed complex integer matrices");
        assert_eq!(
            error.identifier(),
            COSINE_SIMILARITY_INTEGER_MATRIX_EXTENSION.error_identifier
        );
    }
    drop(_strict);

    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    for args in [
        vec![typed_complex_integer(vec![1, 0], vec![1, 0])],
        vec![
            typed_complex_integer(vec![1, 0], vec![1, 0]),
            tensor(vec![1.0, 0.0], 1, 2),
        ],
        vec![
            tensor(vec![1.0, 0.0], 1, 2),
            typed_complex_integer(vec![1, 0], vec![1, 0]),
        ],
    ] {
        assert!(matches!(
            cosine_similarity_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(args)
            )
            .await
            .unwrap(),
            Value::ComplexTensor(_)
        ));
    }

    let lossy = typed_complex_integer(vec![(1_i64 << 53) + 1, 0], vec![0, 0]);
    assert!(cosine_similarity_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![lossy])
    )
    .await
    .is_err());
}

#[tokio::test]
async fn arity_precedes_extension_gates() {
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let integer =
        || Value::Tensor(Tensor::new_integer(IntegerStorage::U8(vec![1]), vec![1, 1]).unwrap());
    let error = cosine_similarity_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            integer(),
            integer(),
            integer(),
        ]),
    )
    .await
    .expect_err("arity must be checked first");
    assert_eq!(
        error.identifier(),
        Some("RunMat:cosineSimilarity:InvalidInput")
    );
    assert!(error.message().contains("one or two"));
}

fn tokenized(docs: Vec<Vec<&str>>) -> Value {
    let rows = docs.len();
    let values = docs
        .into_iter()
        .map(|doc| {
            let len = doc.len();
            Value::StringArray(
                StringArray::new(
                    doc.into_iter().map(str::to_string).collect::<Vec<_>>(),
                    vec![1, len],
                )
                .expect("strings"),
            )
        })
        .collect::<Vec<_>>();
    let mut object = ObjectInstance::new(TOKENIZED_DOCUMENT_CLASS.to_string());
    object.replace_property_unbounded(
        "Documents".to_string(),
        Value::Cell(CellArray::new(values, rows, 1).expect("cell")),
    );
    Value::Object(object)
}

#[tokio::test]
async fn numeric_matrix_rows_return_sparse_cosines() {
    let m = tensor(vec![1.0, 0.0, 0.0, 1.0], 2, 2);
    let out = dense_sparse(
        cosine_similarity_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![m]),
        )
        .await
        .expect("cosine"),
    );
    assert_eq!(out.shape(), &[2, 2]);
    assert_eq!(out.materialize_f64(), vec![1.0, 0.0, 0.0, 1.0]);
}

#[tokio::test]
async fn native_single_and_integer_matrix_extensions_use_explicit_double_domain() {
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let inputs = [
        Value::Tensor(
            Tensor::from_f32(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]).expect("single matrix"),
        ),
        Value::Tensor(
            Tensor::new_integer(IntegerStorage::U16(vec![1, 0, 0, 1]), vec![2, 2])
                .expect("integer matrix"),
        ),
    ];
    for input in inputs {
        let out = dense_sparse(
            cosine_similarity_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![input]),
            )
            .await
            .expect("extended numeric cosine"),
        );
        assert_eq!(out.shape(), &[2, 2]);
        assert_eq!(out.materialize_f64(), vec![1.0, 0.0, 0.0, 1.0]);
    }
}

#[tokio::test]
async fn numeric_two_matrix_form_uses_rows() {
    let lhs = tensor(vec![1.0, 0.0, 0.0, 1.0], 2, 2);
    let rhs = tensor(vec![1.0, 1.0], 1, 2);
    let out = dense_sparse(
        cosine_similarity_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![lhs, rhs]),
        )
        .await
        .expect("cosine"),
    );
    let inv = 1.0 / 2.0_f64.sqrt();
    assert_eq!(out.shape(), &[2, 1]);
    let values = out.materialize_f64();
    assert!((values[0] - inv).abs() < 1e-12);
    assert!((values[1] - inv).abs() < 1e-12);
}

#[tokio::test]
async fn tokenized_documents_use_tfidf_sparse_output() {
    let docs = tokenized(vec![
        vec!["alpha", "shared"],
        vec!["beta", "shared"],
        vec!["alpha", "unique"],
    ]);
    let out = dense_sparse(
        cosine_similarity_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![docs]),
        )
        .await
        .expect("cosine"),
    );
    assert_eq!(out.shape(), &[3, 3]);
    let values = out.materialize_f64();
    assert!((values[0] - 1.0).abs() < 1e-12);
    assert!(values[1] > 0.0 && values[1] < 1.0);
    assert!(values[2] > 0.0 && values[2] < 1.0);
}

#[tokio::test]
async fn bag_query_form_uses_bag_vocabulary() {
    let words =
        StringArray::new(vec!["alpha".to_string(), "beta".to_string()], vec![1, 2]).expect("words");
    let counts = Tensor::new(vec![2.0, 0.0, 0.0, 1.0], vec![2, 2]).expect("counts");
    let mut object = ObjectInstance::new(BAG_OF_WORDS_CLASS.to_string());
    object.replace_property_unbounded("Vocabulary".to_string(), Value::StringArray(words));
    object.replace_property_unbounded("Counts".to_string(), Value::Tensor(counts));
    let bag = Value::Object(object);
    let query =
        Value::StringArray(StringArray::new(vec!["alpha".to_string()], vec![1, 1]).expect("query"));
    let out = dense_sparse(
        cosine_similarity_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![bag, query]),
        )
        .await
        .expect("cosine"),
    );
    assert_eq!(out.shape(), &[2, 1]);
    assert_eq!(out.materialize_f64(), vec![1.0, 0.0]);
}

#[tokio::test]
async fn rejects_bag_as_query_argument() {
    let words = StringArray::new(vec!["alpha".to_string()], vec![1, 1]).expect("words");
    let counts = Tensor::new(vec![1.0], vec![1, 1]).expect("counts");
    let mut object = ObjectInstance::new(BAG_OF_WORDS_CLASS.to_string());
    object.replace_property_unbounded("Vocabulary".to_string(), Value::StringArray(words));
    object.replace_property_unbounded("Counts".to_string(), Value::Tensor(counts));
    let bag = Value::Object(object);
    let err = cosine_similarity_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![bag.clone(), bag]),
    )
    .await
    .expect_err("bag query should be rejected");
    assert!(err.message().contains("query input"));
}

#[tokio::test]
async fn sparse_matrix_input_stays_sparse_output() {
    let sparse =
        SparseTensor::new(2, 2, vec![0, 1, 2], vec![0, 1], vec![3.0, 4.0]).expect("sparse");
    let out = cosine_similarity_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::SparseTensor(sparse)]),
    )
    .await
    .expect("cosine");
    match out {
        Value::SparseTensor(sparse) => {
            assert_eq!(sparse.nnz(), 2);
            assert_eq!(
                sparse.to_dense().unwrap().materialize_f64(),
                vec![1.0, 0.0, 0.0, 1.0]
            );
        }
        other => panic!("expected sparse result, got {other:?}"),
    }
}

#[tokio::test]
async fn complex_matrix_uses_hermitian_dot_and_dense_complex_output() {
    let lhs = Value::ComplexTensor(ComplexTensor::new(vec![(1.0, 1.0)], vec![1, 1]).expect("lhs"));
    let rhs = Value::ComplexTensor(ComplexTensor::new(vec![(1.0, 0.0)], vec![1, 1]).expect("rhs"));
    let out = cosine_similarity_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![lhs, rhs]),
    )
    .await
    .expect("cosine");
    let Value::ComplexTensor(out) = out else {
        panic!("expected complex tensor");
    };
    assert_eq!(out.shape(), &[1, 1]);
    let inv = 1.0 / 2.0_f64.sqrt();
    assert!((out.materialize_f64()[0].0 - inv).abs() < 1e-12);
    assert!((out.materialize_f64()[0].1 + inv).abs() < 1e-12);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn cosine_similarity_preserves_real_and_complex_rank_projections() {
    let real_scalar = Value::Tensor(Tensor::new(vec![2.0], Vec::new()).unwrap());
    let real_output = dense_sparse(
        futures::executor::block_on(cosine_similarity_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![real_scalar]),
        ))
        .expect("rank-zero real cosine similarity"),
    );
    assert_eq!(real_output.shape(), &[1, 1]);
    assert_eq!(real_output.materialize_f64(), vec![1.0]);

    let real_vector = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2]).unwrap());
    let real_output = dense_sparse(
        futures::executor::block_on(cosine_similarity_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![real_vector]),
        ))
        .expect("rank-one real cosine similarity"),
    );
    assert_eq!(real_output.shape(), &[2, 2]);

    let complex_scalar =
        Value::ComplexTensor(ComplexTensor::new(vec![(2.0, 0.0)], Vec::new()).unwrap());
    let Value::ComplexTensor(complex_output) =
        futures::executor::block_on(cosine_similarity_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![complex_scalar]),
        ))
        .expect("rank-zero complex cosine similarity")
    else {
        panic!("expected complex output");
    };
    assert_eq!(complex_output.shape(), &[0, 0]);
    assert!(complex_output.materialize_f64().is_empty());

    let complex_vector =
        Value::ComplexTensor(ComplexTensor::new(vec![(1.0, 0.0), (0.0, 1.0)], vec![2]).unwrap());
    let Value::ComplexTensor(complex_output) =
        futures::executor::block_on(cosine_similarity_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![complex_vector]),
        ))
        .expect("rank-one complex cosine similarity")
    else {
        panic!("expected complex output");
    };
    assert_eq!(complex_output.shape(), &[1, 1]);
    let value = complex_output.materialize_f64()[0];
    assert!((value.0 - 1.0).abs() < 1.0e-12);
    assert!(value.1.abs() < 1.0e-12);
}

#[tokio::test]
async fn mixed_real_complex_matrix_roles_are_both_supported() {
    let real = tensor(vec![1.0, 0.0], 1, 2);
    let complex =
        Value::ComplexTensor(ComplexTensor::new(vec![(1.0, 1.0), (0.0, 0.0)], vec![1, 2]).unwrap());
    let Value::ComplexTensor(real_complex) = cosine_similarity_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            real.clone(),
            complex.clone(),
        ]),
    )
    .await
    .expect("real then complex") else {
        panic!("expected complex output")
    };
    let Value::ComplexTensor(complex_real) = cosine_similarity_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![complex, real]),
    )
    .await
    .expect("complex then real") else {
        panic!("expected complex output")
    };
    let forward = real_complex.materialize_f64()[0];
    let reverse = complex_real.materialize_f64()[0];
    assert!((forward.0 - reverse.0).abs() < 1e-12);
    assert!((forward.1 + reverse.1).abs() < 1e-12);
}

#[tokio::test]
async fn zero_norm_rows_return_nan_as_mathematically_undefined() {
    let out = dense_sparse(
        cosine_similarity_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![tensor(
                vec![0.0, 1.0],
                2,
                1,
            )]),
        )
        .await
        .expect("zero norm behavior"),
    );
    let values = out.materialize_f64();
    assert!(values[0].is_nan());
    assert!(values[1].is_nan());
    assert!(values[2].is_nan());
    assert_eq!(values[3], 1.0);

    let zero = Value::ComplexTensor(ComplexTensor::zeros(vec![1, 2]));
    let Value::ComplexTensor(out) = cosine_similarity_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![zero]),
    )
    .await
    .expect("complex zero norm behavior") else {
        panic!("expected complex output")
    };
    assert!(out.materialize_f64()[0].0.is_nan());
    assert!(out.materialize_f64()[0].1.is_nan());
}

#[tokio::test]
async fn rejects_mismatched_matrix_columns() {
    let lhs = tensor(vec![1.0, 2.0], 1, 2);
    let rhs = tensor(vec![1.0, 2.0, 3.0], 1, 3);
    let err = cosine_similarity_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![lhs, rhs]),
    )
    .await
    .expect_err("dimension mismatch");
    assert!(err.message().contains("same number of columns"));
}

#[tokio::test]
async fn rejects_non_row_word_vector() {
    let words = Value::StringArray(
        StringArray::new(vec!["a".into(), "b".into()], vec![2, 1]).expect("words"),
    );
    let err = cosine_similarity_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![words]),
    )
    .await
    .expect_err("non-row");
    assert!(err.message().contains("row word vector"));
}

#[test]
fn char_row_to_string_helper_is_not_dead_code() {
    let array = runmat_value::CharArray::new_row("alpha beta");
    assert_eq!(
        crate::builtins::strings::common::char_row_to_string_slice(array.data(), array.cols, 0)
            .unwrap(),
        "alpha beta"
    );
}
