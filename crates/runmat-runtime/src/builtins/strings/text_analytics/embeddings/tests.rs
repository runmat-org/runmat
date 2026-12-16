use super::*;
use crate::builtins::common::test_support;
use runmat_value::IntValue;
use runmat_value::{CellArray, IntegerStorage};
use std::fs::File as StdFile;
use std::io::Write;
use tempfile::tempdir;

fn builtin_args(values: Vec<Value>) -> crate::call::BuiltinArguments {
    crate::call::BuiltinArguments::from_borrowed(&values, None).expect("test arguments")
}

fn poisoned_integer_scalar(storage: IntegerStorage) -> Value {
    let tensor = Tensor::new_integer(storage, vec![1, 1]).expect("integer tensor");
    Value::Tensor(tensor)
}

fn poisoned_integer_tensor(storage: IntegerStorage, shape: Vec<usize>) -> Tensor {
    Tensor::new_integer(storage, shape).expect("integer tensor")
}

#[test]
fn embedding_object_reader_reads_typed_integer_storage_exactly() {
    let mut object = ObjectInstance::new(WORD_EMBEDDING_CLASS.to_string());
    object.replace_property_unbounded(
        "Vocabulary".to_string(),
        Value::StringArray(
            StringArray::new(vec!["alpha".to_string(), "beta".to_string()], vec![1, 2]).unwrap(),
        ),
    );
    object.replace_property_unbounded("Dimension".to_string(), Value::Num(2.0));
    object.replace_property_unbounded(
        VECTOR_PROPERTY.to_string(),
        Value::Tensor(poisoned_integer_tensor(
            IntegerStorage::I16(vec![1, 2, 3, 4]),
            vec![2, 2],
        )),
    );

    let model = embedding_from_object(&object, "test").expect("embedding");
    assert_eq!(model.vocabulary, vec!["alpha", "beta"]);
    assert_eq!(model.dimension, 2);
    assert_eq!(model.vectors, vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn ngram_range_reads_typed_integer_storage_exactly() {
    let tensor = poisoned_integer_tensor(IntegerStorage::U16(vec![1, 3]), vec![1, 2]);

    assert_eq!(
        parse_ngram_range(&Value::Tensor(tensor)).expect("range"),
        (1, 3)
    );
}

#[test]
fn row_slice_reads_typed_integer_storage_exactly() {
    let tensor = poisoned_integer_tensor(IntegerStorage::I16(vec![1, 2, 3, 4]), vec![2, 2]);

    assert_eq!(row_slice(&tensor, 1), vec![2.0, 4.0]);
}

#[test]
fn parses_glove_text_embedding() {
    let model = parse_embedding_text("king 1 0 0\nqueen 0.8 0.2 0\n", "test").unwrap();
    assert_eq!(model.dimension, 3);
    assert_eq!(model.vocabulary, vec!["king", "queen"]);
    assert_eq!(model.vectors, vec![1.0, 0.0, 0.0, 0.8, 0.2, 0.0]);
}

#[test]
fn parses_word2vec_header_and_last_duplicate_wins() {
    let model = parse_embedding_text("3 2\nalpha 1 0\nbeta 0 1\nalpha 0.5 0.5\n", "test").unwrap();
    assert_eq!(model.dimension, 2);
    assert_eq!(model.vocabulary, vec!["beta", "alpha"]);
    assert_eq!(model.vectors, vec![0.0, 1.0, 0.5, 0.5]);
}

#[test]
fn rejects_word2vec_header_row_mismatch() {
    let err = parse_embedding_text("3 2\nalpha 1 0\nbeta 0 1\n", "test").unwrap_err();
    assert!(err.to_string().contains("header declares 3 words"), "{err}");
}

#[test]
fn rejects_inconsistent_embedding_dimensions() {
    let err = parse_embedding_text("alpha 1 0\nbeta 0 1 2\n", "test").unwrap_err();
    assert!(
        err.to_string()
            .contains("has 3 vector values but expected 2"),
        "{err}"
    );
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
    object.replace_property_unbounded("NumDocuments".to_string(), Value::Num(rows as f64));
    object.replace_property_unbounded(
        "Shape".to_string(),
        Value::Tensor(Tensor::new(vec![rows as f64, 1.0], vec![1, 2]).unwrap()),
    );
    object
}

#[tokio::test]
async fn read_word_embedding_reads_plain_text_file() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("emb.vec");
    std::fs::write(&path, "3 2\nred 1 0\nblue 0 1\ngreen 0.5 0.5\n").unwrap();
    let value = read_word_embedding_builtin(None, Value::from(path.to_string_lossy().to_string()))
        .await
        .unwrap();
    let Value::Object(object) = value else {
        panic!("expected object");
    };
    assert!(object.is_class(WORD_EMBEDDING_CLASS));
    assert_eq!(object.properties().get("Dimension"), Some(&Value::Num(2.0)));
}

#[test]
fn embedding_dimension_metadata_requires_exact_positive_platform_integers() {
    let Value::Object(mut object) = embedding_object(EmbeddingModel {
        vocabulary: vec!["alpha".into()],
        vectors: vec![1.0, 2.0],
        dimension: 2,
    })
    .expect("embedding object") else {
        panic!("expected wordEmbedding object");
    };

    object.replace_property_unbounded(
        "Dimension".to_string(),
        Value::Int(runmat_value::IntValue::U16(2)),
    );
    assert_eq!(embedding_from_object(&object, "test").unwrap().dimension, 2);

    for value in [
        Value::Num(1.5),
        Value::Num(usize::MAX as f64 + 1.0),
        Value::Int(runmat_value::IntValue::I8(-1)),
    ] {
        object.replace_property_unbounded("Dimension".to_string(), value);
        assert!(embedding_from_object(&object, "test").is_err());
    }
}

#[tokio::test]
async fn read_word_embedding_reads_zip_file() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("emb.zip");
    let file = StdFile::create(&path).unwrap();
    let mut zip = zip::ZipWriter::new(file);
    zip.start_file(
        "model.vec",
        zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated),
    )
    .unwrap();
    zip.write_all(b"2 2\nleft 1 0\nright 0 1\n").unwrap();
    zip.finish().unwrap();

    let value = read_word_embedding_builtin(None, Value::from(path.to_string_lossy().to_string()))
        .await
        .unwrap();
    let Value::Object(object) = value else {
        panic!("expected object");
    };
    assert!(object.is_class(WORD_EMBEDDING_CLASS));
    let model = embedding_from_object(&object, "test").unwrap();
    assert_eq!(model.vocabulary, vec!["left", "right"]);
}

#[tokio::test]
async fn read_word_embedding_accepts_scalar_cell_filename() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("cell-name.vec");
    std::fs::write(&path, "1 2\nonly 0.25 0.75\n").unwrap();
    let filename = Value::Cell(
        CellArray::new(
            vec![Value::CharArray(CharArray::new_row(
                &path.to_string_lossy(),
            ))],
            1,
            1,
        )
        .unwrap(),
    );

    let value = read_word_embedding_builtin(None, filename).await.unwrap();
    let Value::Object(object) = value else {
        panic!("expected object");
    };
    let model = embedding_from_object(&object, "test").unwrap();
    assert_eq!(model.vocabulary, vec!["only"]);
    assert_eq!(model.vectors, vec![0.25, 0.75]);
}

#[tokio::test]
async fn write_word_embedding_writes_word2vec_text_and_round_trips() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("roundtrip.vec");
    let emb = embedding_object(EmbeddingModel {
        vocabulary: vec!["alpha".into(), "beta".into()],
        vectors: vec![1.0, 2.5, 3.0, 4.25],
        dimension: 2,
    })
    .unwrap();
    let filename = Value::Cell(
        CellArray::new(
            vec![Value::CharArray(CharArray::new_row(
                &path.to_string_lossy(),
            ))],
            1,
            1,
        )
        .unwrap(),
    );

    {
        let _outputs = crate::output_count::push_output_count(Some(1)).unwrap();
        let error = write_word_embedding_builtin(None, emb.clone(), filename.clone())
            .await
            .unwrap_err();
        assert_eq!(
            error.identifier(),
            runmat_builtins::WRITE_WORD_EMBEDDING_ERROR_TOO_MANY_OUTPUTS.identifier
        );
        assert!(
            !path.exists(),
            "invalid output arity must not create the file"
        );
    }
    let result = write_word_embedding_builtin(None, emb, filename)
        .await
        .unwrap();
    assert_eq!(result, Value::Num(0.0));
    let contents = std::fs::read_to_string(&path).unwrap();
    assert_eq!(contents, "2 2\nalpha 1 2.5\nbeta 3 4.25\n");

    let value = read_word_embedding_builtin(
        None,
        Value::String(path.to_string_lossy().to_string().into()),
    )
    .await
    .unwrap();
    let Value::Object(object) = value else {
        panic!("expected object");
    };
    let model = embedding_from_object(&object, "test").unwrap();
    assert_eq!(model.vocabulary, vec!["alpha", "beta"]);
    assert_eq!(model.dimension, 2);
    assert_eq!(model.vectors, vec![1.0, 2.5, 3.0, 4.25]);
}

#[tokio::test]
async fn write_word_embedding_rejects_bad_inputs_and_vectors() {
    let dir = tempdir().unwrap();
    let path = Value::String(
        dir.path()
            .join("bad.vec")
            .to_string_lossy()
            .to_string()
            .into(),
    );
    let err =
        write_word_embedding_builtin(None, Value::String("not an embedding".into()), path.clone())
            .await
            .unwrap_err();
    assert!(
        err.to_string().contains("expected wordEmbedding object"),
        "{err}"
    );

    let mut object = ObjectInstance::new(WORD_EMBEDDING_CLASS.to_string());
    object.replace_property_unbounded("Dimension".to_string(), Value::Num(1.0));
    object.replace_property_unbounded(
        "Vocabulary".to_string(),
        Value::StringArray(StringArray::new(vec!["bad word".into()], vec![1, 1]).unwrap()),
    );
    object.replace_property_unbounded(
        VECTOR_PROPERTY.to_string(),
        Value::Tensor(Tensor::new(vec![f64::NAN], vec![1, 1]).unwrap()),
    );
    let err = write_word_embedding_builtin(None, Value::Object(object), path)
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("cannot contain whitespace")
            || err.to_string().contains("must be finite"),
        "{err}"
    );

    let valid = embedding_object(EmbeddingModel {
        vocabulary: vec!["ok".into()],
        vectors: vec![1.0],
        dimension: 1,
    })
    .unwrap();
    let missing_parent = Value::String(
        dir.path()
            .join("missing")
            .join("parent.vec")
            .to_string_lossy()
            .to_string()
            .into(),
    );
    let err = write_word_embedding_builtin(None, valid, missing_parent)
        .await
        .unwrap_err();
    assert!(
        err.identifier() == Some("RunMat:writeWordEmbedding:IOError"),
        "{err:?}"
    );
}

#[tokio::test]
async fn fast_text_word_embedding_returns_compact_300d_model() {
    let value = fast_text_word_embedding_builtin(None, builtin_args(vec![]))
        .await
        .unwrap();
    let Value::Object(object) = value else {
        panic!("expected wordEmbedding object");
    };
    assert!(object.is_class(WORD_EMBEDDING_CLASS));
    assert_eq!(
        object.properties().get("Dimension"),
        Some(&Value::Num(300.0))
    );

    let italy = word2vec_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Object(object.clone()),
            Value::String("Italy".into()),
        ]),
    )
    .await
    .unwrap();
    let rome = word2vec_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Object(object.clone()),
            Value::String("Rome".into()),
        ]),
    )
    .await
    .unwrap();
    let paris = word2vec_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Object(object.clone()),
            Value::String("Paris".into()),
        ]),
    )
    .await
    .unwrap();
    let (Value::Tensor(italy), Value::Tensor(rome), Value::Tensor(paris)) = (italy, rome, paris)
    else {
        panic!("expected tensors");
    };
    let query = italy
        .materialize_f64()
        .iter()
        .zip(&rome.materialize_f64())
        .zip(&paris.materialize_f64())
        .map(|((i, r), p)| i - r + p)
        .collect::<Vec<_>>();
    let nearest = vec2word_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Object(object),
            Value::Tensor(Tensor::new(query, vec![1, 300]).unwrap()),
            Value::Num(1.0),
        ]),
    )
    .await
    .unwrap();
    let Value::OutputList(outputs) = nearest else {
        panic!("expected output list");
    };
    let Value::StringArray(words) = &outputs[0] else {
        panic!("expected nearest words");
    };
    assert_eq!(words.data(), vec!["France"]);

    let err = fast_text_word_embedding_builtin(None, builtin_args(vec![Value::Num(1.0)]))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("expected no input"), "{err}");
}

#[tokio::test]
async fn train_word_embedding_trains_from_text_file() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("training.txt");
    std::fs::write(&path, "alpha beta alpha\nbeta gamma alpha\n").unwrap();
    let value = train_word_embedding_builtin(
        None,
        builtin_args(vec![
            Value::from(path.to_string_lossy().to_string()),
            Value::String("Dimension".into()),
            Value::Num(8.0),
            Value::String("Window".into()),
            Value::Num(1.0),
            Value::String("MinCount".into()),
            Value::Num(1.0),
            Value::String("NGramRange".into()),
            Value::Tensor(Tensor::new(vec![0.0, 0.0], vec![1, 2]).unwrap()),
            Value::String("Verbose".into()),
            Value::Bool(false),
        ]),
    )
    .await
    .unwrap();
    let Value::Object(object) = value else {
        panic!("expected wordEmbedding object");
    };
    assert!(object.is_class(WORD_EMBEDDING_CLASS));
    let model = embedding_from_object(&object, "test").unwrap();
    assert_eq!(model.dimension, 8);
    assert_eq!(model.vocabulary, vec!["alpha", "beta", "gamma"]);
    assert_eq!(model.vectors.len(), 24);

    let lookup = word2vec_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Object(object),
            Value::String("alpha".into()),
        ]),
    )
    .await
    .unwrap();
    let Value::Tensor(tensor) = lookup else {
        panic!("expected tensor");
    };
    assert_eq!(tensor.shape(), [1, 8]);
    assert!(tensor
        .materialize_f64()
        .iter()
        .any(|value| value.abs() > 0.0));
}

#[tokio::test]
async fn train_word_embedding_trains_from_tokenized_document_object() {
    let object = tokenized_document_object(vec![vec!["red", "blue"], vec!["red", "green"]]);

    let value = train_word_embedding_builtin(
        None,
        builtin_args(vec![
            Value::Object(object),
            Value::String("Dimension".into()),
            Value::Num(6.0),
            Value::String("MinCount".into()),
            Value::Num(1.0),
            Value::String("Model".into()),
            Value::String("cbow".into()),
            Value::String("LossFunction".into()),
            Value::String("softmax".into()),
        ]),
    )
    .await
    .unwrap();
    let Value::Object(object) = value else {
        panic!("expected wordEmbedding object");
    };
    let model = embedding_from_object(&object, "test").unwrap();
    assert_eq!(model.dimension, 6);
    assert_eq!(model.vocabulary, vec!["red", "blue", "green"]);
}

#[tokio::test]
async fn doc2sequence_pads_to_longest_and_discards_unknown_words() {
    let model = EmbeddingModel {
        vocabulary: vec!["alpha".into(), "beta".into()],
        vectors: vec![1.0, 10.0, 2.0, 20.0],
        dimension: 2,
    };
    let emb = embedding_object(model).unwrap();
    let documents = Value::Object(tokenized_document_object(vec![
        vec!["alpha", "beta"],
        vec!["missing", "beta"],
    ]));

    let result = doc2sequence_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![emb, documents]),
    )
    .await
    .unwrap();
    let Value::Cell(cell) = result else {
        panic!("expected cell array");
    };
    assert_eq!(cell.rows, 2);
    assert_eq!(cell.cols, 1);

    let Value::Tensor(first) = &cell.data()[0] else {
        panic!("expected first tensor");
    };
    assert_eq!(first.shape(), [2, 2]);
    assert_eq!(first.materialize_f64(), vec![1.0, 10.0, 2.0, 20.0]);

    let Value::Tensor(second) = &cell.data()[1] else {
        panic!("expected second tensor");
    };
    assert_eq!(second.shape(), [2, 2]);
    assert_eq!(second.materialize_f64(), vec![0.0, 0.0, 2.0, 20.0]);
}

#[tokio::test]
async fn doc2sequence_supports_unknown_nan_right_padding_and_fixed_length() {
    let model = EmbeddingModel {
        vocabulary: vec!["alpha".into(), "beta".into()],
        vectors: vec![1.0, 10.0, 2.0, 20.0],
        dimension: 2,
    };
    let emb = embedding_object(model).unwrap();
    let documents = Value::Object(tokenized_document_object(vec![
        vec!["alpha", "missing"],
        vec!["beta"],
    ]));

    let result = doc2sequence_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            emb,
            documents,
            Value::String("UnknownWord".into()),
            Value::String("nan".into()),
            Value::String("PaddingDirection".into()),
            Value::String("right".into()),
            Value::String("PaddingValue".into()),
            Value::Num(-5.0),
            Value::String("Length".into()),
            Value::Num(3.0),
        ]),
    )
    .await
    .unwrap();
    let Value::Cell(cell) = result else {
        panic!("expected cell array");
    };
    let Value::Tensor(first) = &cell.data()[0] else {
        panic!("expected first tensor");
    };
    assert_eq!(first.shape(), [2, 3]);
    assert_eq!(first.materialize_f64()[0..2], [1.0, 10.0]);
    assert!(first.materialize_f64()[2].is_nan());
    assert!(first.materialize_f64()[3].is_nan());
    assert_eq!(first.materialize_f64()[4..6], [-5.0, -5.0]);

    let Value::Tensor(second) = &cell.data()[1] else {
        panic!("expected second tensor");
    };
    assert_eq!(
        second.materialize_f64(),
        vec![2.0, 20.0, -5.0, -5.0, -5.0, -5.0]
    );
}

#[tokio::test]
async fn doc2sequence_none_padding_keeps_per_document_lengths_and_truncates_right() {
    let model = EmbeddingModel {
        vocabulary: vec!["a".into(), "b".into(), "c".into()],
        vectors: vec![1.0, 11.0, 2.0, 22.0, 3.0, 33.0],
        dimension: 2,
    };
    let emb = embedding_object(model).unwrap();
    let documents = Value::Object(tokenized_document_object(vec![
        vec!["a", "b", "c"],
        vec!["a"],
    ]));

    let result = doc2sequence_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            emb,
            documents,
            Value::String("PaddingDirection".into()),
            Value::String("none".into()),
            Value::String("Length".into()),
            Value::Num(2.0),
        ]),
    )
    .await
    .unwrap();
    let Value::Cell(cell) = result else {
        panic!("expected cell array");
    };
    let Value::Tensor(first) = &cell.data()[0] else {
        panic!("expected first tensor");
    };
    assert_eq!(first.shape(), [2, 2]);
    assert_eq!(first.materialize_f64(), vec![1.0, 11.0, 2.0, 22.0]);

    let Value::Tensor(second) = &cell.data()[1] else {
        panic!("expected second tensor");
    };
    assert_eq!(second.shape(), [2, 1]);
    assert_eq!(second.materialize_f64(), vec![1.0, 11.0]);
}

#[tokio::test]
async fn doc2sequence_supports_word_encoding_index_sequences_and_invalid_options() {
    let model = EmbeddingModel {
        vocabulary: vec!["alpha".into()],
        vectors: vec![1.0, 10.0],
        dimension: 2,
    };
    let mut documents_object =
        tokenized_document_object(vec![vec!["alpha", "missing", "beta"], vec!["beta"]]);
    documents_object.replace_property_unbounded(
        "Shape".to_string(),
        Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap()),
    );
    let documents = Value::Object(documents_object);
    let mut word_encoding = ObjectInstance::new(WORD_ENCODING_CLASS.to_string());
    word_encoding.replace_property_unbounded("NumWords".to_string(), Value::Num(2.0));
    word_encoding.replace_property_unbounded(
        "Vocabulary".to_string(),
        Value::StringArray(
            StringArray::new(vec!["alpha".into(), "beta".into()], vec![1, 2]).unwrap(),
        ),
    );
    let result = doc2sequence_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Object(word_encoding),
            documents.clone(),
            Value::String("UnknownWord".into()),
            Value::String("nan".into()),
            Value::String("PaddingDirection".into()),
            Value::String("right".into()),
            Value::String("Length".into()),
            Value::Num(4.0),
        ]),
    )
    .await
    .unwrap();
    let Value::Cell(cell) = result else {
        panic!("expected cell array");
    };
    assert_eq!(cell.shape, vec![1, 2]);
    assert_eq!(cell.rows, 1);
    assert_eq!(cell.cols, 2);
    let Value::Tensor(first) = &cell.data()[0] else {
        panic!("expected first tensor");
    };
    assert_eq!(first.shape(), [1, 4]);
    assert_eq!(first.materialize_f64()[0], 1.0);
    assert!(first.materialize_f64()[1].is_nan());
    assert_eq!(first.materialize_f64()[2..4], [2.0, 0.0]);
    let Value::Tensor(second) = &cell.data()[1] else {
        panic!("expected second tensor");
    };
    assert_eq!(second.shape(), [1, 4]);
    assert_eq!(second.materialize_f64(), vec![2.0, 0.0, 0.0, 0.0]);

    let err = doc2sequence_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(1.0),
            documents.clone(),
        ]),
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("wordEmbedding or wordEncoding object"),
        "{err}"
    );

    let err = doc2sequence_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            embedding_object(model).unwrap(),
            documents,
            Value::String("PaddingDirection".into()),
            Value::String("middle".into()),
        ]),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("PaddingDirection"), "{err}");
}

#[tokio::test]
async fn doc2sequence_word_encoding_supports_left_none_and_shortest_length() {
    let mut word_encoding = ObjectInstance::new(WORD_ENCODING_CLASS.to_string());
    word_encoding.replace_property_unbounded("NumWords".to_string(), Value::Num(3.0));
    word_encoding.replace_property_unbounded(
        "Vocabulary".to_string(),
        Value::StringArray(
            StringArray::new(
                vec!["alpha".into(), "beta".into(), "gamma".into()],
                vec![1, 3],
            )
            .unwrap(),
        ),
    );
    let documents = Value::Object(tokenized_document_object(vec![
        vec!["alpha", "beta", "gamma"],
        vec!["gamma"],
    ]));

    let left = doc2sequence_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Object(word_encoding.clone()),
            documents.clone(),
        ]),
    )
    .await
    .unwrap();
    let Value::Cell(left) = left else {
        panic!("expected cell array");
    };
    let Value::Tensor(first) = &left.data()[0] else {
        panic!("expected first tensor");
    };
    assert_eq!(first.shape(), [1, 3]);
    assert_eq!(first.materialize_f64(), vec![1.0, 2.0, 3.0]);
    let Value::Tensor(second) = &left.data()[1] else {
        panic!("expected second tensor");
    };
    assert_eq!(second.shape(), [1, 3]);
    assert_eq!(second.materialize_f64(), vec![0.0, 0.0, 3.0]);

    let none = doc2sequence_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Object(word_encoding.clone()),
            documents.clone(),
            Value::String("PaddingDirection".into()),
            Value::String("none".into()),
        ]),
    )
    .await
    .unwrap();
    let Value::Cell(none) = none else {
        panic!("expected cell array");
    };
    let Value::Tensor(second) = &none.data()[1] else {
        panic!("expected second tensor");
    };
    assert_eq!(second.shape(), [1, 1]);
    assert_eq!(second.materialize_f64(), vec![3.0]);

    let shortest = doc2sequence_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Object(word_encoding),
            documents,
            Value::String("Length".into()),
            Value::String("shortest".into()),
        ]),
    )
    .await
    .unwrap();
    let Value::Cell(shortest) = shortest else {
        panic!("expected cell array");
    };
    let Value::Tensor(first) = &shortest.data()[0] else {
        panic!("expected first tensor");
    };
    assert_eq!(first.shape(), [1, 1]);
    assert_eq!(first.materialize_f64(), vec![1.0]);
    let Value::Tensor(second) = &shortest.data()[1] else {
        panic!("expected second tensor");
    };
    assert_eq!(second.shape(), [1, 1]);
    assert_eq!(second.materialize_f64(), vec![3.0]);
}

#[tokio::test]
async fn doc2sequence_allows_nan_padding_value() {
    let model = EmbeddingModel {
        vocabulary: vec!["alpha".into()],
        vectors: vec![1.0, 10.0],
        dimension: 2,
    };
    let emb = embedding_object(model).unwrap();
    let documents = Value::Object(tokenized_document_object(vec![vec!["alpha"]]));
    let result = doc2sequence_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            emb,
            documents,
            Value::String("PaddingDirection".into()),
            Value::String("left".into()),
            Value::String("PaddingValue".into()),
            Value::Num(f64::NAN),
            Value::String("Length".into()),
            Value::Num(2.0),
        ]),
    )
    .await
    .unwrap();
    let Value::Cell(cell) = result else {
        panic!("expected cell array");
    };
    let Value::Tensor(sequence) = &cell.data()[0] else {
        panic!("expected tensor");
    };
    assert_eq!(sequence.shape(), [2, 2]);
    assert!(sequence.materialize_f64()[0].is_nan());
    assert!(sequence.materialize_f64()[1].is_nan());
    assert_eq!(sequence.materialize_f64()[2..4], [1.0, 10.0]);
}

#[tokio::test]
async fn doc2sequence_rejects_resident_controls_before_provider_access() {
    let model = EmbeddingModel {
        vocabulary: vec!["alpha".into()],
        vectors: vec![1.0, 10.0],
        dimension: 2,
    };
    let emb = embedding_object(model).unwrap();
    let documents = Value::Object(tokenized_document_object(vec![vec!["alpha"]]));
    let resident_length = Value::GpuTensor(
        runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![1, 1],
                runmat_accelerate_api::NumericElementType::F64,
                runmat_accelerate_api::GpuTensorStorage::Real,
            )
            .expect("resident numeric admission fixture")
            .handle,
    );
    let error = doc2sequence_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            emb,
            documents,
            Value::from("Length"),
            resident_length,
        ]),
    )
    .await
    .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:doc2sequence:InvalidInput"));
    assert!(error
        .message()
        .contains("gpuArray inputs are not supported"));
}

#[test]
fn doc2sequence_rejects_nested_resident_embedding_before_provider_access() {
    test_support::with_test_provider(|provider| {
        let model = EmbeddingModel {
            vocabulary: vec!["alpha".into()],
            vectors: vec![1.0, 10.0],
            dimension: 2,
        };
        let Value::Object(mut embedding) = embedding_object(model).unwrap() else {
            panic!("expected wordEmbedding object")
        };
        let vectors = provider
            .upload(&runmat_accelerate_api::HostTensorView {
                data: &[1.0, 10.0],
                shape: &[1, 2],
            })
            .expect("upload resident embedding vectors");
        embedding.replace_property_unbounded(
            VECTOR_PROPERTY.to_string(),
            Value::GpuTensor(vectors.clone()),
        );
        let documents = Value::Object(tokenized_document_object(vec![vec!["alpha"]]));
        provider.reset_telemetry();
        let _strict = crate::compatibility::push_runmat_extensions_enabled(false);

        let error = futures::executor::block_on(doc2sequence_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Object(embedding),
                documents,
            ]),
        ))
        .expect_err("nested resident vectors must reject before gather");
        assert_eq!(error.identifier(), Some("RunMat:doc2sequence:InvalidInput"));
        assert!(error
            .message()
            .contains("gpuArray inputs are not supported"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        vectors.allocation_lease().validate_live().unwrap();
        vectors.release().expect("release owned resident vectors");
    });
}

#[tokio::test]
async fn train_word_embedding_honors_min_count_and_option_validation() {
    let err = train_word_embedding_builtin(
        None,
        builtin_args(vec![
            Value::String("missing.txt".into()),
            Value::String("LossFunction".into()),
            Value::String("hs".into()),
            Value::String("NumNegativeSamples".into()),
            Value::Num(3.0),
        ]),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("NumNegativeSamples"), "{err}");

    let dir = tempdir().unwrap();
    let path = dir.path().join("training.txt");
    std::fs::write(&path, "solo once\n").unwrap();
    let err = train_word_embedding_builtin(
        None,
        builtin_args(vec![
            Value::from(path.to_string_lossy().to_string()),
            Value::String("MinCount".into()),
            Value::Num(2.0),
            Value::String("Verbose".into()),
            Value::Num(0.0),
        ]),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("no vocabulary words"), "{err}");
}

#[test]
fn train_word_embedding_native_integer_controls_are_gated_and_exact() {
    let args = crate::builtins::common::test_support::builtin_arguments(vec![
        Value::String("training.txt".into()),
        Value::String("Dimension".into()),
        Value::Int(runmat_value::IntValue::U16(32)),
    ]);
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = ensure_train_word_embedding_input_policy(&args).unwrap_err();
    assert_eq!(
        error.identifier(),
        TRAIN_INTEGER_CONTROL_EXTENSION.error_identifier
    );
    drop(_strict);

    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    ensure_train_word_embedding_input_policy(&args).unwrap();
    let (_, options) = parse_train_word_embedding_args(&args).unwrap();
    assert_eq!(options.dimension, 32);

    let range =
        Tensor::new_integer(runmat_value::IntegerStorage::U64(vec![3, 6]), vec![1, 2]).unwrap();
    assert_eq!(parse_ngram_range(&Value::Tensor(range)).unwrap(), (3, 6));
    assert!(numeric_scalar(
        &Value::Int(runmat_value::IntValue::U64(9_007_199_254_740_993)),
        "trainWordEmbedding",
        "InitialLearnRate"
    )
    .is_err());
}

#[tokio::test]
async fn word2vec_returns_rows_and_nan_for_missing_words() {
    let model = EmbeddingModel {
        vocabulary: vec!["king".into(), "queen".into()],
        vectors: vec![1.0, 0.0, 0.0, 1.0],
        dimension: 2,
    };
    let emb = embedding_object(model).unwrap();
    let words = Value::StringArray(
        StringArray::new(vec!["queen".into(), "missing".into()], vec![1, 2]).unwrap(),
    );
    let result = word2vec_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![emb, words]),
    )
    .await
    .unwrap();
    let Value::Tensor(tensor) = result else {
        panic!("expected tensor");
    };
    assert_eq!(tensor.shape(), [2, 2]);
    assert_eq!(tensor.materialize_f64()[0], 0.0);
    assert_eq!(tensor.materialize_f64()[2], 1.0);
    assert!(tensor.materialize_f64()[1].is_nan());
    assert!(tensor.materialize_f64()[3].is_nan());
}

#[tokio::test]
async fn word2vec_ignore_case_uses_first_case_match() {
    let model = EmbeddingModel {
        vocabulary: vec!["Alpha".into(), "alpha".into()],
        vectors: vec![1.0, 0.0, 0.0, 1.0],
        dimension: 2,
    };
    let emb = embedding_object(model).unwrap();
    let result = word2vec_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            emb,
            Value::String("ALPHA".into()),
            Value::String("IgnoreCase".into()),
            Value::Bool(true),
        ]),
    )
    .await
    .unwrap();
    let Value::Tensor(tensor) = result else {
        panic!("expected tensor");
    };
    assert_eq!(tensor.materialize_f64(), vec![1.0, 0.0]);
}

#[tokio::test]
async fn word2vec_rejects_integer_words_before_object_validation() {
    let error = word2vec_builtin(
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
async fn write_word_embedding_rejects_integer_filename_before_object_validation() {
    let error = write_word_embedding_builtin(
        None,
        Value::String("not an object".into()),
        Value::Int(IntValue::U8(1)),
    )
    .await
    .expect_err("integer filename is outside the text-only surface");
    assert!(error
        .message()
        .contains("filename must be a host text scalar"));
}

#[tokio::test]
async fn vec2word_returns_words_and_distances() {
    let model = EmbeddingModel {
        vocabulary: vec!["east".into(), "north".into(), "mix".into()],
        vectors: vec![1.0, 0.0, 0.0, 1.0, 0.7, 0.7],
        dimension: 2,
    };
    let emb = embedding_object(model).unwrap();
    let query = Value::Tensor(Tensor::new(vec![0.6, 0.8], vec![1, 2]).unwrap());
    let result = vec2word_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            emb,
            query,
            Value::Num(2.0),
            Value::String("Distance".into()),
            Value::String("cosine".into()),
        ]),
    )
    .await
    .unwrap();
    let Value::OutputList(outputs) = result else {
        panic!("expected output list");
    };
    let Value::StringArray(words) = &outputs[0] else {
        panic!("expected words");
    };
    assert_eq!(words.data()[0], "mix");
    assert_eq!(words.data().len(), 2);
    let Value::Tensor(dist) = &outputs[1] else {
        panic!("expected distances");
    };
    assert!(dist.materialize_f64()[0] < dist.materialize_f64()[1]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), tokio::test)]
async fn vec2word_rank_boundaries_preserve_embedding_matrix_geometry() {
    let embedding = || {
        let Value::Object(mut object) = embedding_object(EmbeddingModel {
            vocabulary: vec!["east".into()],
            vectors: vec![1.0, 0.0],
            dimension: 2,
        })
        .unwrap() else {
            panic!("embedding object")
        };
        object.replace_property_unbounded(
            VECTOR_PROPERTY.to_string(),
            Value::Tensor(Tensor::new(vec![1.0, 0.0], vec![2]).unwrap()),
        );
        Value::Object(object)
    };

    let result = vec2word_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            embedding(),
            Value::Tensor(Tensor::new(vec![1.0, 0.0], vec![2]).unwrap()),
        ]),
    )
    .await
    .expect("rank-one model storage and query are one embedding row");
    let Value::OutputList(outputs) = result else {
        panic!("nearest-word outputs")
    };
    let Value::StringArray(words) = &outputs[0] else {
        panic!("nearest words")
    };
    assert_eq!(words.data(), vec!["east"]);

    let error = vec2word_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            embedding(),
            Value::Tensor(Tensor::new(vec![1.0], Vec::new()).unwrap()),
        ]),
    )
    .await
    .expect_err("rank-zero query has no embedding columns");
    assert!(error.message().contains("must have 2 columns, got 0"));
}

#[tokio::test]
async fn vec2word_gates_typed_vectors_and_neighbor_count_independently() {
    let model = || EmbeddingModel {
        vocabulary: vec!["east".into(), "north".into()],
        vectors: vec![1.0, 0.0, 0.0, 1.0],
        dimension: 2,
    };
    let matrix =
        || Value::Tensor(Tensor::new_integer(IntegerStorage::I16(vec![1, 0]), vec![1, 2]).unwrap());

    let compatibility = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = vec2word_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            embedding_object(model()).unwrap(),
            matrix(),
        ]),
    )
    .await
    .expect_err("typed vectors must be gated");
    assert_eq!(
        error.identifier(),
        VEC2WORD_INTEGER_MATRIX_EXTENSION.error_identifier
    );
    let error = vec2word_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            embedding_object(model()).unwrap(),
            Value::Tensor(Tensor::new(vec![1.0, 0.0], vec![1, 2]).unwrap()),
            Value::Int(runmat_value::IntValue::U8(1)),
        ]),
    )
    .await
    .expect_err("typed k must be gated");
    assert_eq!(
        error.identifier(),
        VEC2WORD_INTEGER_K_EXTENSION.error_identifier
    );
    drop(compatibility);

    let extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let result = vec2word_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            embedding_object(model()).unwrap(),
            matrix(),
            Value::Int(runmat_value::IntValue::U8(1)),
        ]),
    )
    .await
    .expect("RunMat typed vec2word forms");
    assert!(matches!(result, Value::OutputList(_)));
    let wide = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![9_007_199_254_740_993, 0]),
            vec![1, 2],
        )
        .unwrap(),
    );
    let error = vec2word_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            embedding_object(model()).unwrap(),
            wide,
        ]),
    )
    .await
    .expect_err("lossy integer vector must reject");
    assert!(error.message().contains("exactly representable as double"));
    drop(extensions);
}

#[tokio::test]
async fn vec2word_rejects_wrong_vector_dimension() {
    let model = EmbeddingModel {
        vocabulary: vec!["east".into()],
        vectors: vec![1.0, 0.0],
        dimension: 2,
    };
    let emb = embedding_object(model).unwrap();
    let query = Value::Tensor(Tensor::new(vec![1.0, 0.0, 0.5], vec![1, 3]).unwrap());
    let err = vec2word_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![emb, query]),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("must have 2 columns"), "{err}");
}

#[tokio::test]
async fn vec2word_rejects_invalid_k_as_k_not_option_name() {
    let model = EmbeddingModel {
        vocabulary: vec!["east".into()],
        vectors: vec![1.0, 0.0],
        dimension: 2,
    };
    let emb = embedding_object(model).unwrap();
    let query = Value::Tensor(Tensor::new(vec![1.0, 0.0], vec![1, 2]).unwrap());
    let err = vec2word_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![emb, query, Value::Num(0.0)]),
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string().contains("expected positive integer scalar"),
        "{err}"
    );
}

#[test]
fn embedding_counts_preserve_typed_integers_and_validate_f64_bounds() {
    assert_eq!(
        parse_positive_integer(&Value::Int(runmat_value::IntValue::U16(3)), "test").unwrap(),
        3
    );
    assert_eq!(
        parse_positive_integer(
            &poisoned_integer_scalar(IntegerStorage::U64(vec![7])),
            "test"
        )
        .unwrap(),
        7
    );
    for storage in [
        IntegerStorage::I8(vec![2]),
        IntegerStorage::I16(vec![2]),
        IntegerStorage::I32(vec![2]),
        IntegerStorage::I64(vec![2]),
        IntegerStorage::U8(vec![2]),
        IntegerStorage::U16(vec![2]),
        IntegerStorage::U32(vec![2]),
        IntegerStorage::U64(vec![2]),
    ] {
        assert_eq!(
            parse_positive_integer(&poisoned_integer_scalar(storage), "test").unwrap(),
            2
        );
    }
    assert_eq!(
        parse_numeric_scalar(
            &poisoned_integer_scalar(IntegerStorage::I16(vec![-4])),
            "test",
            "PaddingValue"
        )
        .unwrap(),
        -4.0
    );
    for storage in [
        IntegerStorage::I8(vec![2]),
        IntegerStorage::I16(vec![2]),
        IntegerStorage::I32(vec![2]),
        IntegerStorage::I64(vec![2]),
        IntegerStorage::U8(vec![2]),
        IntegerStorage::U16(vec![2]),
        IntegerStorage::U32(vec![2]),
        IntegerStorage::U64(vec![2]),
    ] {
        assert_eq!(
            parse_numeric_scalar(&poisoned_integer_scalar(storage), "test", "PaddingValue")
                .unwrap(),
            2.0
        );
    }
    assert_eq!(
        numeric_scalar(
            &poisoned_integer_scalar(IntegerStorage::U16(vec![11])),
            "test",
            "GradientThreshold"
        )
        .unwrap(),
        11.0
    );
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
        assert!(parse_bool_scalar(&poisoned_integer_scalar(storage), "test").unwrap());
    }
    for value in [
        Value::Int(runmat_value::IntValue::I8(-1)),
        Value::Num(1.5),
        Value::Num(usize::MAX as f64 + 1.0),
    ] {
        assert!(parse_positive_integer(&value, "test").is_err());
    }
}
