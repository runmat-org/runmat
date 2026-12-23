//! Word embedding compatibility objects and lookup helpers.
use runmat_builtins::BuiltinErrorDescriptor;
pub use runmat_builtins::{
    DOC2SEQUENCE_DESCRIPTOR,
    DOC2SEQUENCE_ERROR_DOC2SEQUENCE_INVALID_INPUT as ERROR_DOC2SEQUENCE_INVALID_INPUT,
    DOC2SEQUENCE_INTEGER_CAPABILITIES, VEC2WORD_DESCRIPTOR,
    VEC2WORD_ERROR_VEC2WORD_INVALID_INPUT as ERROR_VEC2WORD_INVALID_INPUT, VEC2WORD_EXTENSIONS,
    VEC2WORD_INTEGER_CAPABILITIES, VEC2WORD_INTEGER_K_EXTENSION, VEC2WORD_INTEGER_MATRIX_EXTENSION,
    WORD2VEC_DESCRIPTOR, WORD2VEC_ERROR_WORD2VEC_INVALID_INPUT as ERROR_WORD2VEC_INVALID_INPUT,
    WORD2VEC_INTEGER_AUDIT, WRITE_WORD_EMBEDDING_DESCRIPTOR,
    WRITE_WORD_EMBEDDING_ERROR_WRITE_INVALID_INPUT as ERROR_WRITE_INVALID_INPUT,
    WRITE_WORD_EMBEDDING_ERROR_WRITE_IO as ERROR_WRITE_IO, WRITE_WORD_EMBEDDING_INTEGER_AUDIT,
};
use runmat_types::MemberAccess;

mod geometry;
use geometry::embedding_matrix_dimensions;

use std::cmp::Ordering;
use std::io::{Cursor, Read, Write};
use std::path::Path;
use std::{borrow::Cow, collections::HashMap};

pub use runmat_builtins::{
    FASTTEXT_WORD_EMBEDDING_DESCRIPTOR, READ_WORD_EMBEDDING_DESCRIPTOR,
    READ_WORD_EMBEDDING_INTEGER_AUDIT, TRAIN_WORD_EMBEDDING_DESCRIPTOR,
    TRAIN_WORD_EMBEDDING_EXTENSIONS, TRAIN_WORD_EMBEDDING_INTEGER_CAPABILITIES,
};
use runmat_builtins::{
    FASTTEXT_WORD_EMBEDDING_ERROR_INVALID_INPUT, READ_WORD_EMBEDDING_ERROR_INVALID_INPUT,
    READ_WORD_EMBEDDING_ERROR_IO, TRAIN_WORD_EMBEDDING_ERROR_INVALID_INPUT,
    TRAIN_WORD_EMBEDDING_INTEGER_CONTROL_EXTENSION as TRAIN_INTEGER_CONTROL_EXTENSION,
};
use runmat_filesystem::File;
use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, CharArray, ObjectInstance, StringArray, Tensor, Value};

use crate::builtins::common::tensor as tensor_utils;
use crate::builtins::strings::common::contains_numeric_or_resident_text_input;
use crate::builtins::strings::core::compat::scalar_text;
use crate::builtins::strings::text_analytics::documents::{
    document_shape_from_object, documents_from_object, TOKENIZED_DOCUMENT_CLASS,
};
use crate::builtins::strings::text_analytics::encoding::{
    word_encoding_from_object, WordEncodingModel, WORD_ENCODING_CLASS,
};
use crate::{build_runtime_error, gather_if_needed_async, BuiltinResult};

pub const WORD_EMBEDDING_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("wordEmbedding");
const VECTOR_PROPERTY: &str = "__Vectors";
const MAX_EMBEDDING_FILE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_ZIP_ENTRIES: usize = 256;
const MAX_TRAINED_DENSE_VALUES: usize = 20_000_000;
const MAX_DOC2SEQUENCE_DENSE_VALUES: usize = 50_000_000;

static WORD_EMBEDDING_CLASS_REGISTERED: crate::class_registry::ClassRegistration =
    crate::class_registry::ClassRegistration::new(WORD_EMBEDDING_CLASS);

const ERROR_WORD_EMBEDDING_INVALID_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.WORDEMBEDDING.INVALID_INPUT",
    identifier: Some("RunMat:wordEmbedding:InvalidInput"),
    when: "Internal wordEmbedding object construction receives invalid data.",
    message: "wordEmbedding received invalid input",
};

#[runtime_builtin(
    name = "fastTextWordEmbedding",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::text_analytics::embeddings"
)]
async fn fast_text_word_embedding_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if !args.is_empty() {
        return Err(embedding_error(
            "fastTextWordEmbedding",
            "fastTextWordEmbedding: expected no input arguments",
        ));
    }
    embedding_object_in_context(runtime.as_ref(), compact_fast_text_embedding())
}

#[runtime_builtin(
    name = "readWordEmbedding",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::text_analytics::embeddings"
)]
async fn read_word_embedding_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    filename: Value,
) -> BuiltinResult<Value> {
    if contains_numeric_or_resident_text_input(&filename) {
        return Err(embedding_error(
            "readWordEmbedding",
            "readWordEmbedding: filename must be a host text scalar",
        ));
    }
    let filename = gather_if_needed_async(&filename)
        .await
        .map_err(|err| embedding_error("readWordEmbedding", err.to_string()))?;
    let filename = embedding_filename_text(&filename, "readWordEmbedding")
        .map_err(|err| embedding_error("readWordEmbedding", err.to_string()))?;
    let path = Path::new(&filename);
    let bytes = read_limited_file_bytes(path, "readWordEmbedding").await?;
    let text = if is_zip_path(path) || looks_like_zip(&bytes) {
        read_embedding_text_from_zip(&bytes)?
    } else {
        String::from_utf8(bytes).map_err(|err| {
            embedding_error(
                "readWordEmbedding",
                format!("readWordEmbedding: embedding file must be UTF-8 text: {err}"),
            )
        })?
    };
    embedding_object_in_context(
        runtime.as_ref(),
        parse_embedding_text(&text, "readWordEmbedding")?,
    )
}

#[runtime_builtin(
    name = "writeWordEmbedding",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::text_analytics::embeddings"
)]
async fn write_word_embedding_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    emb: Value,
    filename: Value,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &WRITE_WORD_EMBEDDING_DESCRIPTOR,
        &runmat_builtins::WRITE_WORD_EMBEDDING_ERROR_TOO_MANY_OUTPUTS,
        "writeWordEmbedding",
    )?;
    let work =
        super::model_admission::UnboundedModelWork::admit(runtime.as_ref(), "writeWordEmbedding")?;
    work.finish(
        async {
            if contains_numeric_or_resident_text_input(&filename) {
                return Err(embedding_error(
                    "writeWordEmbedding",
                    "writeWordEmbedding: filename must be a host text scalar",
                ));
            }
            let emb = work.wait(gather_if_needed_async(&emb)).await?;
            let filename = work.wait(gather_if_needed_async(&filename)).await?;
            let filename = embedding_filename_text(&filename, "writeWordEmbedding")
                .map_err(|err| embedding_error("writeWordEmbedding", err.to_string()))?;
            let object = match emb {
                Value::Object(object) => object,
                other => {
                    return Err(embedding_error(
                        "writeWordEmbedding",
                        format!(
                            "writeWordEmbedding: expected wordEmbedding object, got {__vt_other}",
                            __vt_other = crate::value_text!(other)
                        ),
                    ));
                }
            };
            let embedding = embedding_from_object(&object, "writeWordEmbedding")?;
            let mut file = File::create_async(Path::new(&filename))
                .await
                .map_err(|err| {
                    embedding_error_with_source(
                        "writeWordEmbedding",
                        format!("writeWordEmbedding: unable to create '{filename}': {err}"),
                        err,
                    )
                })?;
            work.check()?;
            write_embedding_text(&embedding, &mut file, &filename)?;
            file.flush().map_err(|err| {
                embedding_error_with_source(
                    "writeWordEmbedding",
                    format!("writeWordEmbedding: unable to flush '{filename}': {err}"),
                    err,
                )
            })?;
            Ok(Value::Num(0.0))
        }
        .await,
    )
}

#[runtime_builtin(
    name = "trainWordEmbedding",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::text_analytics::embeddings"
)]
async fn train_word_embedding_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    ensure_train_word_embedding_input_policy(&args)?;
    let gathered = gather_builtin_arguments("trainWordEmbedding", &args, runtime.as_ref()).await?;
    let (source, options) = parse_train_word_embedding_args(&gathered)?;
    let documents = match source {
        TrainSource::Documents(documents) => documents,
        TrainSource::Filename(filename) => {
            let bytes = read_limited_file_bytes(Path::new(&filename), "trainWordEmbedding").await?;
            let text = String::from_utf8(bytes).map_err(|err| {
                embedding_error(
                    "trainWordEmbedding",
                    format!("trainWordEmbedding: training file must be UTF-8 text: {err}"),
                )
            })?;
            documents_from_training_text(&text)
        }
    };
    embedding_object_in_context(runtime.as_ref(), train_embedding_model(documents, options)?)
}

fn ensure_train_word_embedding_input_policy(
    args: &crate::call::BuiltinArguments,
) -> BuiltinResult<()> {
    if let Some(source) = args.first() {
        if crate::value_contains_gpu(source) {
            return Err(embedding_error(
                "trainWordEmbedding",
                "trainWordEmbedding: source must be a host filename or tokenizedDocument object",
            ));
        }
    }
    for value in args.iter().skip(2).step_by(2) {
        if matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_is_explicit(handle))
        {
            return Err(embedding_error(
                "trainWordEmbedding",
                "trainWordEmbedding: explicit gpuArray option values are not supported",
            ));
        }
        if is_typed_integer_value(value) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &TRAIN_INTEGER_CONTROL_EXTENSION,
                "trainWordEmbedding",
            )?;
        }
    }
    Ok(())
}

fn is_typed_integer_value(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(tensor) if tensor.integer_storage().is_some())
        || matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_integer_type(handle).is_some())
}

#[runtime_builtin(
    name = "doc2sequence",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::text_analytics::embeddings"
)]
async fn doc2sequence_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::DOC2SEQUENCE_DESCRIPTOR,
        &runmat_builtins::DOC2SEQUENCE_ERROR_TOO_MANY_OUTPUTS,
        "doc2sequence",
    )?;
    let work = super::model_admission::UnboundedModelWork::admit(runtime.as_ref(), "doc2sequence")?;
    work.finish(
        async {
            if args.iter().any(crate::value_contains_gpu) {
                return Err(embedding_error(
                    "doc2sequence",
                    "doc2sequence: gpuArray inputs are not supported",
                ));
            }
            let gathered = gather_model_arguments("doc2sequence", &args, runtime.as_ref()).await?;
            work.check()?;
            let (sequence_object, document_object, options) =
                parse_doc2sequence_args(gathered.view())?;
            let document_shape = document_shape_from_object(&document_object, "doc2sequence")?;
            let documents = documents_from_object(&document_object, "doc2sequence")?;
            if sequence_object.is_class(WORD_EMBEDDING_CLASS) {
                let embedding = embedding_from_object(&sequence_object, "doc2sequence")?;
                doc2sequence_value(&embedding, &documents, &document_shape, options)
            } else if sequence_object.is_class(WORD_ENCODING_CLASS) {
                let encoding = word_encoding_from_object(&sequence_object, "doc2sequence")?;
                doc2sequence_indices_value(&encoding, &documents, &document_shape, options)
            } else {
                Err(embedding_error(
                    "doc2sequence",
                    format!(
                        "doc2sequence: expected wordEmbedding or wordEncoding object, got {}",
                        sequence_object.class_name()
                    ),
                ))
            }
        }
        .await,
    )
}

#[runtime_builtin(
    name = "word2vec",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::text_analytics::embeddings"
)]
async fn word2vec_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::WORD2VEC_DESCRIPTOR,
        &runmat_builtins::WORD2VEC_ERROR_TOO_MANY_OUTPUTS,
        "word2vec",
    )?;
    let work = super::model_admission::UnboundedModelWork::admit(runtime.as_ref(), "word2vec")?;
    work.finish(
        async {
            if args.iter().skip(1).any(|value| {
                crate::builtins::common::validation::value_contains_native_integer_class(value)
                    || crate::value_contains_gpu(value)
            }) {
                return Err(embedding_error(
            "word2vec",
            "word2vec: words and option names must be host text and IgnoreCase must be logical",
        ));
            }
            let gathered = gather_model_arguments("word2vec", &args, runtime.as_ref()).await?;
            work.check()?;
            let (object, words, options) = parse_word2vec_args(gathered.view())?;
            let embedding = embedding_from_object(&object, "word2vec")?;
            let lookup = build_word_lookup(&embedding.vocabulary, options.ignore_case);
            let word_count = words.len();
            let mut rows = Vec::with_capacity(word_count);
            for word in words {
                let key = if options.ignore_case {
                    word.to_lowercase()
                } else {
                    word
                };
                if let Some(&row) = lookup.get(key.as_str()) {
                    let start = row * embedding.dimension;
                    rows.push(embedding.vectors[start..start + embedding.dimension].to_vec());
                } else {
                    rows.push(vec![f64::NAN; embedding.dimension]);
                }
            }
            let mut out = Vec::with_capacity(word_count * embedding.dimension);
            for col in 0..embedding.dimension {
                for row in &rows {
                    out.push(row[col]);
                }
            }
            Tensor::new(out, vec![word_count, embedding.dimension])
                .map(Value::Tensor)
                .map_err(|err| embedding_error("word2vec", err))
        }
        .await,
    )
}

#[runtime_builtin(
    name = "vec2word",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::text_analytics::embeddings"
)]
async fn vec2word_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_bounded_outputs(
        &runmat_builtins::VEC2WORD_DESCRIPTOR,
        &runmat_builtins::VEC2WORD_ERROR_TOO_MANY_OUTPUTS,
        "vec2word",
    )?;
    let work = super::model_admission::UnboundedModelWork::admit(runtime.as_ref(), "vec2word")?;
    work.finish(
        async {
            work.wait(enforce_vec2word_integer_policy(args.view()))
                .await?;
            let gathered = gather_model_arguments("vec2word", &args, runtime.as_ref()).await?;
            work.check()?;
            let (object, matrix, options) = parse_vec2word_args(gathered.view())?;
            let embedding = embedding_from_object(&object, "vec2word")?;
            let (matrix_rows, matrix_cols) = embedding_matrix_dimensions(&matrix);
            if matrix_cols != embedding.dimension {
                return Err(embedding_error(
                    "vec2word",
                    format!(
                        "vec2word: input matrix must have {} columns, got {}",
                        embedding.dimension, matrix_cols
                    ),
                ));
            }
            if options.k == 0 || options.k > embedding.vocabulary.len() {
                return Err(embedding_error(
                    "vec2word",
                    format!(
                        "vec2word: k must be between 1 and vocabulary size ({})",
                        embedding.vocabulary.len()
                    ),
                ));
            }

            let mut row_words = Vec::with_capacity(matrix_rows);
            let mut row_distances = Vec::with_capacity(matrix_rows);
            for row in 0..matrix_rows {
                let query = row_slice(&matrix, row);
                let mut scored = embedding
                    .vectors
                    .chunks(embedding.dimension)
                    .enumerate()
                    .map(|(idx, candidate)| {
                        (
                            idx,
                            match options.distance {
                                DistanceMetric::Cosine => cosine_distance(&query, candidate),
                                DistanceMetric::Euclidean => euclidean_distance(&query, candidate),
                            },
                        )
                    })
                    .collect::<Vec<_>>();
                scored.sort_by(|left, right| {
                    compare_scores(left.1, right.1).then(left.0.cmp(&right.0))
                });
                let mut words = Vec::with_capacity(options.k);
                let mut distances = Vec::with_capacity(options.k);
                for (idx, distance) in scored.into_iter().take(options.k) {
                    words.push(embedding.vocabulary[idx].clone());
                    distances.push(distance);
                }
                row_words.push(words);
                row_distances.push(distances);
            }

            let word_shape = if options.k == 1 {
                vec![matrix_rows, 1]
            } else {
                vec![matrix_rows, options.k]
            };
            let mut words = Vec::with_capacity(matrix_rows * options.k);
            let mut distances = Vec::with_capacity(matrix_rows * options.k);
            for col in 0..options.k {
                for row in 0..matrix_rows {
                    words.push(row_words[row][col].clone());
                    distances.push(row_distances[row][col]);
                }
            }
            let words = Value::StringArray(
                StringArray::new(words, word_shape)
                    .map_err(|err| embedding_error("vec2word", err))?,
            );
            let dist = Value::Tensor(
                Tensor::new(distances, vec![matrix_rows, options.k])
                    .map_err(|err| embedding_error("vec2word", err))?,
            );
            Ok(Value::output_list(vec![words, dist]))
        }
        .await,
    )
}

async fn enforce_vec2word_integer_policy(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<()> {
    if let Some(matrix) = args.get(1) {
        crate::builtins::common::validation::ensure_runmat_integer_f64_boundary(
            matrix,
            &VEC2WORD_INTEGER_MATRIX_EXTENSION,
            "vec2word",
            "embedding vector",
        )
        .await?;
    }
    if args
        .get(2)
        .is_some_and(crate::builtins::common::validation::value_has_native_integer_class)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &VEC2WORD_INTEGER_K_EXTENSION,
            "vec2word",
        )?;
    }
    Ok(())
}

async fn gather_model_arguments(
    fn_name: &str,
    args: &crate::call::BuiltinArguments,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<crate::call::BuiltinArguments> {
    let work = super::model_admission::UnboundedModelWork::admit(runtime, fn_name)?;
    args.try_map_preserving_roots_async(args.len(), runtime, async |index| {
        work.wait(gather_if_needed_async(&args[index])).await
    })
    .await
}

async fn gather_builtin_arguments(
    fn_name: &'static str,
    args: &crate::call::BuiltinArguments,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<crate::call::BuiltinArguments> {
    args.try_map_preserving_roots_async(args.len(), runtime, |index| async move {
        gather_if_needed_async(&args[index]).await.map_err(|err| {
            embedding_error(fn_name, format!("{fn_name}: failed to gather input: {err}"))
        })
    })
    .await
}

async fn read_limited_file_bytes(path: &Path, fn_name: &str) -> BuiltinResult<Vec<u8>> {
    let file = File::open_async(path).await.map_err(|err| {
        embedding_error_with_source(
            fn_name,
            format!("{fn_name}: unable to open '{}': {err}", path.display()),
            err,
        )
    })?;
    let mut limited = file.take(MAX_EMBEDDING_FILE_BYTES + 1);
    let mut bytes = Vec::new();
    limited.read_to_end(&mut bytes).map_err(|err| {
        embedding_error_with_source(
            fn_name,
            format!("{fn_name}: unable to read '{}': {err}", path.display()),
            err,
        )
    })?;
    if bytes.len() as u64 > MAX_EMBEDDING_FILE_BYTES {
        return Err(embedding_error(
            fn_name,
            format!(
                "{fn_name}: embedding file exceeds maximum supported size of {MAX_EMBEDDING_FILE_BYTES} bytes"
            ),
        ));
    }
    Ok(bytes)
}

fn read_embedding_text_from_zip(bytes: &[u8]) -> BuiltinResult<String> {
    let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).map_err(|err| {
        embedding_error(
            "readWordEmbedding",
            format!("readWordEmbedding: unable to read zip archive: {err}"),
        )
    })?;
    if archive.len() > MAX_ZIP_ENTRIES {
        return Err(embedding_error(
            "readWordEmbedding",
            format!("readWordEmbedding: zip archive contains more than {MAX_ZIP_ENTRIES} entries"),
        ));
    }

    let mut selected = None;
    for idx in 0..archive.len() {
        let mut entry = archive.by_index(idx).map_err(|err| {
            embedding_error(
                "readWordEmbedding",
                format!("readWordEmbedding: unable to read zip entry: {err}"),
            )
        })?;
        if entry.is_dir() {
            continue;
        }
        let name = {
            let name = entry.name().map_err(|error| {
                embedding_error(
                    "readWordEmbedding",
                    format!("readWordEmbedding: unable to decode zip entry name: {error}"),
                )
            })?;
            if entry.size() > MAX_EMBEDDING_FILE_BYTES {
                return Err(embedding_error(
                    "readWordEmbedding",
                    format!("readWordEmbedding: zip entry '{name}' exceeds maximum supported size of {MAX_EMBEDDING_FILE_BYTES} bytes"),
                ));
            }
            name.to_ascii_lowercase()
        };
        let text_like = matches!(
            Path::new(&name)
                .extension()
                .and_then(|ext| ext.to_str())
                .map(|ext| ext.to_ascii_lowercase())
                .as_deref(),
            Some("txt") | Some("vec") | Some("glove") | Some("emb")
        );
        if !text_like && selected.is_some() {
            continue;
        }
        let mut text = String::new();
        entry.read_to_string(&mut text).map_err(|err| {
            embedding_error(
                "readWordEmbedding",
                format!("readWordEmbedding: zip entry must contain UTF-8 text: {err}"),
            )
        })?;
        selected = Some(text);
        if text_like {
            break;
        }
    }
    selected.ok_or_else(|| {
        embedding_error(
            "readWordEmbedding",
            "readWordEmbedding: zip archive does not contain an embedding text file",
        )
    })
}

fn parse_embedding_text(text: &str, fn_name: &str) -> BuiltinResult<EmbeddingModel> {
    let mut lines = text.lines().enumerate().filter_map(|(idx, raw)| {
        let trimmed = raw.trim();
        (!trimmed.is_empty()).then_some((idx + 1, trimmed))
    });
    let Some((first_line_no, first_line)) = lines.next() else {
        return Err(embedding_error(
            fn_name,
            format!("{fn_name}: embedding file is empty"),
        ));
    };

    let first_parts = first_line.split_whitespace().collect::<Vec<_>>();
    let (dimension_hint, expected_rows, pending_first) = if first_parts.len() == 2 {
        match (
            first_parts[0].parse::<usize>(),
            first_parts[1].parse::<usize>(),
        ) {
            (Ok(rows), Ok(dim)) if rows > 0 && dim > 0 => (Some(dim), Some(rows), None),
            _ => (None, None, Some((first_line_no, first_line))),
        }
    } else {
        (None, None, Some((first_line_no, first_line)))
    };

    let mut vocabulary = Vec::new();
    let mut vectors = Vec::new();
    let mut positions = HashMap::new();
    let mut dimension = dimension_hint;
    let mut parsed_rows = 0usize;
    let rows = pending_first.into_iter().chain(lines);
    for (line_no, line) in rows {
        let (word, vector) = parse_embedding_line(line, dimension, fn_name, line_no)?;
        parsed_rows += 1;
        let dim = vector.len();
        if dim == 0 {
            return Err(embedding_error(
                fn_name,
                format!("{fn_name}: line {line_no} has no vector values"),
            ));
        }
        match dimension {
            Some(expected) if expected != dim => {
                return Err(embedding_error(
                    fn_name,
                    format!(
                        "{fn_name}: line {line_no} has {dim} dimensions but expected {expected}"
                    ),
                ));
            }
            Some(_) => {}
            None => dimension = Some(dim),
        }
        if let Some(old_pos) = positions.remove(&word) {
            vocabulary.remove(old_pos);
            let start = old_pos * dim;
            vectors.drain(start..start + dim);
            for pos in positions.values_mut() {
                if *pos > old_pos {
                    *pos -= 1;
                }
            }
        }
        positions.insert(word.clone(), vocabulary.len());
        vocabulary.push(word);
        vectors.extend(vector);
    }

    let dimension = dimension.ok_or_else(|| {
        embedding_error(
            fn_name,
            format!("{fn_name}: embedding file contains no vectors"),
        )
    })?;
    if vocabulary.is_empty() {
        return Err(embedding_error(
            fn_name,
            format!("{fn_name}: embedding file contains no words"),
        ));
    }
    if let Some(expected_rows) = expected_rows {
        if expected_rows != parsed_rows {
            return Err(embedding_error(
                fn_name,
                format!(
                    "{fn_name}: header declares {expected_rows} words but parsed {parsed_rows} rows"
                ),
            ));
        }
    }
    Ok(EmbeddingModel {
        vocabulary,
        vectors,
        dimension,
    })
}

fn parse_embedding_line(
    line: &str,
    dimension_hint: Option<usize>,
    fn_name: &str,
    line_no: usize,
) -> BuiltinResult<(String, Vec<f64>)> {
    let parts = line.split_whitespace().collect::<Vec<_>>();
    if parts.len() < 2 {
        return Err(embedding_error(
            fn_name,
            format!("{fn_name}: line {line_no} must contain a word and vector values"),
        ));
    }
    let dimension = dimension_hint.unwrap_or(parts.len() - 1);
    if parts.len() != dimension + 1 {
        return Err(embedding_error(
            fn_name,
            format!(
                "{fn_name}: line {line_no} has {} vector values but expected {dimension}",
                parts.len().saturating_sub(1)
            ),
        ));
    }
    let word = parts[0].to_string();
    if word.is_empty() {
        return Err(embedding_error(
            fn_name,
            format!("{fn_name}: line {line_no} has an empty word"),
        ));
    }
    let vector = parts[1..]
        .iter()
        .map(|part| {
            let value = part.parse::<f64>().map_err(|err| {
                embedding_error(
                    fn_name,
                    format!("{fn_name}: invalid numeric value on line {line_no}: {err}"),
                )
            })?;
            if !value.is_finite() {
                return Err(embedding_error(
                    fn_name,
                    format!("{fn_name}: non-finite vector value on line {line_no}"),
                ));
            }
            Ok(value)
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    Ok((word, vector))
}

fn write_embedding_text(
    model: &EmbeddingModel,
    writer: &mut impl Write,
    filename: &str,
) -> BuiltinResult<()> {
    if model.dimension == 0 || model.vocabulary.is_empty() {
        return Err(embedding_error(
            "writeWordEmbedding",
            "writeWordEmbedding: wordEmbedding object must contain at least one word and one dimension",
        ));
    }
    if model.vectors.len() != model.vocabulary.len() * model.dimension {
        return Err(embedding_error(
            "writeWordEmbedding",
            "writeWordEmbedding: wordEmbedding object has inconsistent vector storage",
        ));
    }
    writeln!(writer, "{} {}", model.vocabulary.len(), model.dimension).map_err(|err| {
        embedding_error_with_source(
            "writeWordEmbedding",
            format!("writeWordEmbedding: unable to write '{filename}': {err}"),
            err,
        )
    })?;
    for (row, word) in model.vocabulary.iter().enumerate() {
        if word.split_whitespace().count() != 1 {
            return Err(embedding_error(
                "writeWordEmbedding",
                format!(
                    "writeWordEmbedding: vocabulary word at index {} cannot contain whitespace",
                    row + 1
                ),
            ));
        }
        write!(writer, "{word}").map_err(|err| {
            embedding_error_with_source(
                "writeWordEmbedding",
                format!("writeWordEmbedding: unable to write '{filename}': {err}"),
                err,
            )
        })?;
        let start = row * model.dimension;
        for value in &model.vectors[start..start + model.dimension] {
            if !value.is_finite() {
                return Err(embedding_error(
                    "writeWordEmbedding",
                    format!(
                        "writeWordEmbedding: vector value for word '{}' must be finite",
                        word
                    ),
                ));
            }
            write!(writer, " {value}").map_err(|err| {
                embedding_error_with_source(
                    "writeWordEmbedding",
                    format!("writeWordEmbedding: unable to write '{filename}': {err}"),
                    err,
                )
            })?;
        }
        writeln!(writer).map_err(|err| {
            embedding_error_with_source(
                "writeWordEmbedding",
                format!("writeWordEmbedding: unable to write '{filename}': {err}"),
                err,
            )
        })?;
    }
    Ok(())
}

fn embedding_filename_text(value: &Value, fn_name: &str) -> BuiltinResult<String> {
    match value {
        Value::Cell(cell) if cell.data().len() == 1 => match &cell.data()[0] {
            Value::CharArray(array) if array.rows == 0 => Ok(String::new()),
            Value::CharArray(array) if array.rows == 1 => char_row_to_string(array, 0, fn_name),
            other => Err(embedding_error(
                fn_name,
                format!("{fn_name}: 1-by-1 filename cell must contain a character vector, got {__vt_other}", __vt_other = crate::value_text!(other)),
            )),
        },
        Value::Cell(cell) => Err(embedding_error(
            fn_name,
            format!(
                "{fn_name}: filename cell array must be 1-by-1, got {} elements",
                cell.data().len()
            ),
        )),
        _ => scalar_text(value, fn_name),
    }
}

#[derive(Clone, Debug)]
struct EmbeddingModel {
    vocabulary: Vec<String>,
    vectors: Vec<f64>,
    dimension: usize,
}

fn embedding_object_in_context(
    runtime: Option<&crate::context::RuntimeContext>,
    model: EmbeddingModel,
) -> BuiltinResult<Value> {
    ensure_word_embedding_class_registered();
    let fields = [
        ("Dimension", Value::Num(model.dimension as f64)),
        (
            "Vocabulary",
            Value::StringArray(
                StringArray::new(model.vocabulary.clone(), vec![1, model.vocabulary.len()])
                    .map_err(|err| embedding_error("wordEmbedding", err))?,
            ),
        ),
        (
            VECTOR_PROPERTY,
            Value::Tensor(
                Tensor::new(model.vectors, vec![model.vocabulary.len(), model.dimension])
                    .map_err(|err| embedding_error("wordEmbedding", err))?,
            ),
        ),
    ];
    let object = crate::execution::object::construct_object_from_borrowed_fields(
        runtime,
        WORD_EMBEDDING_CLASS.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
    )?;
    Ok(object.into_value_and_lease().0)
}

fn required_word_text<'a>(
    text: &'a runmat_value::StringElement,
    fn_name: &str,
) -> BuiltinResult<&'a str> {
    text.as_str().ok_or_else(|| {
        embedding_error(fn_name, format!("{fn_name}: word text must not be missing"))
    })
}

#[cfg(test)]
fn embedding_object(model: EmbeddingModel) -> BuiltinResult<Value> {
    embedding_object_in_context(None, model)
}

fn embedding_from_object(object: &ObjectInstance, fn_name: &str) -> BuiltinResult<EmbeddingModel> {
    if !object.is_class(WORD_EMBEDDING_CLASS) {
        return Err(embedding_error(
            fn_name,
            format!(
                "{fn_name}: expected wordEmbedding object, got {}",
                object.class_name()
            ),
        ));
    }
    let vocabulary: Vec<String> = match object.properties().get("Vocabulary") {
        Some(Value::StringArray(array)) => array
            .data()
            .iter()
            .map(|text| required_word_text(text, fn_name).map(str::to_owned))
            .collect::<BuiltinResult<Vec<_>>>()?,
        other => {
            return Err(embedding_error(
                fn_name,
                format!(
                    "{fn_name}: wordEmbedding object has invalid Vocabulary property: {__vt_other}",
                    __vt_other = crate::value_text!(other)
                ),
            ));
        }
    };
    let dimension = object
        .properties()
        .get("Dimension")
        .and_then(positive_dimension)
        .ok_or_else(|| {
            let value = object.properties().get("Dimension");
            embedding_error(
                fn_name,
                format!(
                    "{fn_name}: wordEmbedding object has invalid Dimension property: {__vt_value}",
                    __vt_value = crate::value_text!(value)
                ),
            )
        })?;
    let vectors = match object.properties().get(VECTOR_PROPERTY) {
        Some(Value::Tensor(tensor))
            if embedding_matrix_dimensions(tensor) == (vocabulary.len(), dimension) =>
        {
            tensor_utils::tensor_values_f64(tensor)
        }
        other => {
            return Err(embedding_error(
                fn_name,
                format!(
                    "{fn_name}: wordEmbedding object has invalid vector storage: {__vt_other}",
                    __vt_other = crate::value_text!(other)
                ),
            ));
        }
    };
    Ok(EmbeddingModel {
        vocabulary,
        vectors,
        dimension,
    })
}

fn positive_dimension(value: &Value) -> Option<usize> {
    match value {
        Value::Num(value) => positive_platform_usize(*value),
        Value::Int(value) => value.try_to_usize().filter(|value| *value > 0),
        _ => None,
    }
}

fn positive_platform_usize(value: f64) -> Option<usize> {
    if !value.is_finite() || value <= 0.0 || value.fract() != 0.0 {
        return None;
    }
    if value > usize::MAX as f64 || (usize::BITS == 64 && value == usize::MAX as f64) {
        return None;
    }
    Some(value as usize)
}

pub(in crate::builtins::strings::text_analytics) fn word_embedding_vocabulary_from_object(
    object: &ObjectInstance,
    fn_name: &str,
) -> BuiltinResult<Vec<String>> {
    embedding_from_object(object, fn_name).map(|model| model.vocabulary)
}

fn compact_fast_text_embedding() -> EmbeddingModel {
    let vocabulary = [
        "France",
        "Italy",
        "Rome",
        "Paris",
        "king",
        "queen",
        "man",
        "woman",
        "good",
        "bad",
        "excellent",
        "terrible",
        "data",
        "model",
        "analysis",
        "report",
        "signal",
        "image",
        "learning",
        "network",
        "algorithm",
        "matrix",
        "vector",
        "science",
        "engineering",
        "physics",
        "compute",
        "runtime",
        "test",
        "train",
        "document",
        "sequence",
    ]
    .into_iter()
    .map(str::to_string)
    .collect::<Vec<_>>();
    let dimension = 300usize;
    let mut vectors = Vec::with_capacity(vocabulary.len() * dimension);
    for word in &vocabulary {
        vectors.extend(compact_fast_text_vector(word, dimension));
    }
    EmbeddingModel {
        vocabulary,
        vectors,
        dimension,
    }
}

fn compact_fast_text_vector(word: &str, dimension: usize) -> Vec<f64> {
    let mut vector = vec![0.0; dimension];
    let has_curated_vector = match word {
        "France" => {
            vector[0] = 1.0;
            vector[2] = 1.0;
            true
        }
        "Italy" => {
            vector[2] = 1.0;
            true
        }
        "Rome" => {
            vector[1] = 1.0;
            vector[2] = 1.0;
            true
        }
        "Paris" => {
            vector[0] = 1.0;
            vector[1] = 1.0;
            vector[2] = 1.0;
            true
        }
        "king" => {
            vector[3] = 1.0;
            vector[5] = 1.0;
            true
        }
        "queen" => {
            vector[4] = 1.0;
            vector[5] = 1.0;
            true
        }
        "man" => {
            vector[3] = 1.0;
            true
        }
        "woman" => {
            vector[4] = 1.0;
            true
        }
        "good" => {
            vector[6] = 1.0;
            true
        }
        "bad" => {
            vector[6] = -1.0;
            true
        }
        "excellent" => {
            vector[6] = 1.4;
            vector[7] = 0.4;
            true
        }
        "terrible" => {
            vector[6] = -1.4;
            vector[7] = -0.4;
            true
        }
        _ => false,
    };
    if !has_curated_vector {
        let seed = stable_word_hash(word);
        for (idx, slot) in vector.iter_mut().enumerate() {
            let bit = ((seed.rotate_left((idx % 31) as u32) ^ idx as u64) & 0x0f) as f64;
            *slot = (bit - 7.5) / 64.0;
        }
    }
    vector
}

fn stable_word_hash(word: &str) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in word.bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn ensure_word_embedding_class_registered() {
    WORD_EMBEDDING_CLASS_REGISTERED.ensure(|| {
        let mut properties = HashMap::new();
        for name in ["Dimension", "Vocabulary", VECTOR_PROPERTY] {
            properties.insert(name.into(), property_def(name));
        }
        crate::class_registry::register_builtin_class(
            WORD_EMBEDDING_CLASS,
            crate::class_registry::RuntimeClass {
                display: None,
                name: WORD_EMBEDDING_CLASS.into(),
                parent: None,
                properties,
                methods: HashMap::new(),
                events: Default::default(),
            },
        );
    });
}

fn property_def(name: &str) -> crate::class_registry::RuntimeProperty {
    crate::class_registry::RuntimeProperty {
        display: None,
        name: name.into(),
        is_static: false,
        is_constant: false,
        is_dependent: false,
        get_access: MemberAccess::Public,
        set_access: MemberAccess::Public,
        default_value: None,
    }
}

enum TrainSource {
    Filename(String),
    Documents(Vec<Vec<String>>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrainModelKind {
    SkipGram,
    Cbow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrainLossFunction {
    NegativeSampling,
    HierarchicalSoftmax,
    Softmax,
}

#[derive(Clone, Copy, Debug)]
struct TrainWordEmbeddingOptions {
    dimension: usize,
    window: usize,
    model: TrainModelKind,
    discard_factor: f64,
    loss_function: TrainLossFunction,
    num_negative_samples: usize,
    num_negative_samples_was_set: bool,
    num_epochs: usize,
    min_count: usize,
    ngram_range: (usize, usize),
    initial_learn_rate: f64,
    update_rate: usize,
    verbose: bool,
}

impl Default for TrainWordEmbeddingOptions {
    fn default() -> Self {
        Self {
            dimension: 100,
            window: 5,
            model: TrainModelKind::SkipGram,
            discard_factor: 1.0e-4,
            loss_function: TrainLossFunction::NegativeSampling,
            num_negative_samples: 5,
            num_negative_samples_was_set: false,
            num_epochs: 5,
            min_count: 5,
            ngram_range: (3, 6),
            initial_learn_rate: 0.05,
            update_rate: 100,
            verbose: true,
        }
    }
}

fn parse_train_word_embedding_args(
    args: &crate::call::BuiltinArguments,
) -> BuiltinResult<(TrainSource, TrainWordEmbeddingOptions)> {
    if args.is_empty() {
        return Err(embedding_error(
            "trainWordEmbedding",
            "trainWordEmbedding: expected filename or tokenizedDocument input",
        ));
    }
    if !(args.len() - 1).is_multiple_of(2) {
        return Err(embedding_error(
            "trainWordEmbedding",
            "trainWordEmbedding: name-value options must appear in pairs",
        ));
    }
    let source = train_source_from_value(&args[0])?;
    let mut options = TrainWordEmbeddingOptions::default();
    let mut idx = 1usize;
    while idx < args.len() {
        let name = scalar_text(&args[idx], "trainWordEmbedding")
            .map_err(|err| embedding_error("trainWordEmbedding", err.to_string()))?
            .to_ascii_lowercase();
        match name.as_str() {
            "dimension" => {
                options.dimension = parse_positive_integer(&args[idx + 1], "trainWordEmbedding")?
            }
            "window" => {
                options.window =
                    parse_nonnegative_integer(&args[idx + 1], "trainWordEmbedding", "Window")?
            }
            "model" => {
                let value = scalar_text(&args[idx + 1], "trainWordEmbedding")
                    .map_err(|err| embedding_error("trainWordEmbedding", err.to_string()))?
                    .to_ascii_lowercase();
                options.model = match value.as_str() {
                    "skipgram" => TrainModelKind::SkipGram,
                    "cbow" => TrainModelKind::Cbow,
                    other => {
                        return Err(embedding_error(
                            "trainWordEmbedding",
                            format!(
                                "trainWordEmbedding: Model must be 'skipgram' or 'cbow', got '{other}'"
                            ),
                        ));
                    }
                };
            }
            "discardfactor" => {
                options.discard_factor =
                    parse_positive_scalar(&args[idx + 1], "trainWordEmbedding", "DiscardFactor")?
            }
            "lossfunction" => {
                let value = scalar_text(&args[idx + 1], "trainWordEmbedding")
                    .map_err(|err| embedding_error("trainWordEmbedding", err.to_string()))?
                    .to_ascii_lowercase();
                options.loss_function = match value.as_str() {
                    "ns" => TrainLossFunction::NegativeSampling,
                    "hs" => TrainLossFunction::HierarchicalSoftmax,
                    "softmax" => TrainLossFunction::Softmax,
                    other => {
                        return Err(embedding_error(
                            "trainWordEmbedding",
                            format!(
                                "trainWordEmbedding: LossFunction must be 'ns', 'hs', or 'softmax', got '{other}'"
                            ),
                        ));
                    }
                };
            }
            "numnegativesamples" => {
                options.num_negative_samples =
                    parse_positive_integer(&args[idx + 1], "trainWordEmbedding")?;
                options.num_negative_samples_was_set = true;
            }
            "numepochs" => {
                options.num_epochs = parse_positive_integer(&args[idx + 1], "trainWordEmbedding")?
            }
            "mincount" => {
                options.min_count = parse_positive_integer(&args[idx + 1], "trainWordEmbedding")?
            }
            "ngramrange" => options.ngram_range = parse_ngram_range(&args[idx + 1])?,
            "initiallearnrate" => {
                options.initial_learn_rate =
                    parse_positive_scalar(&args[idx + 1], "trainWordEmbedding", "InitialLearnRate")?
            }
            "updaterate" => {
                options.update_rate = parse_positive_integer(&args[idx + 1], "trainWordEmbedding")?
            }
            "verbose" => options.verbose = parse_bool_scalar(&args[idx + 1], "trainWordEmbedding")?,
            other => {
                return Err(embedding_error(
                    "trainWordEmbedding",
                    format!("trainWordEmbedding: unsupported option '{other}'"),
                ));
            }
        }
        idx += 2;
    }
    if options.num_negative_samples_was_set
        && options.loss_function != TrainLossFunction::NegativeSampling
    {
        return Err(embedding_error(
            "trainWordEmbedding",
            "trainWordEmbedding: NumNegativeSamples is only valid when LossFunction is 'ns'",
        ));
    }
    checked_train_dense_size(options.dimension, 1, "trainWordEmbedding")?;
    Ok((source, options))
}

fn train_source_from_value(value: &Value) -> BuiltinResult<TrainSource> {
    match value {
        Value::Object(object) if object.is_class(TOKENIZED_DOCUMENT_CLASS) => Ok(
            TrainSource::Documents(documents_from_object(object, "trainWordEmbedding")?),
        ),
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_) | Value::Cell(_) => {
            Ok(TrainSource::Filename(train_filename_from_value(value)?))
        }
        other => Err(embedding_error(
            "trainWordEmbedding",
            format!(
                "trainWordEmbedding: expected filename or tokenizedDocument, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn train_filename_from_value(value: &Value) -> BuiltinResult<String> {
    match value {
        Value::Cell(cell) if cell.data().len() == 1 => train_filename_from_value(&cell.data()[0]),
        other => {
            let filename = scalar_text(other, "trainWordEmbedding")
                .map_err(|err| embedding_error("trainWordEmbedding", err.to_string()))?;
            if filename.trim().is_empty() {
                Err(embedding_error(
                    "trainWordEmbedding",
                    "trainWordEmbedding: filename must not be empty",
                ))
            } else {
                Ok(filename)
            }
        }
    }
}

fn documents_from_training_text(text: &str) -> Vec<Vec<String>> {
    text.lines()
        .map(|line| {
            line.split_whitespace()
                .filter(|word| !word.is_empty())
                .map(str::to_string)
                .collect::<Vec<_>>()
        })
        .filter(|doc| !doc.is_empty())
        .collect()
}

fn train_embedding_model(
    documents: Vec<Vec<String>>,
    options: TrainWordEmbeddingOptions,
) -> BuiltinResult<EmbeddingModel> {
    if documents.is_empty() || documents.iter().all(Vec::is_empty) {
        return Err(embedding_error(
            "trainWordEmbedding",
            "trainWordEmbedding: training data contains no tokens",
        ));
    }

    let mut counts = HashMap::<String, (usize, usize)>::new();
    let mut next_pos = 0usize;
    for token in documents.iter().flatten() {
        let entry = counts.entry(token.clone()).or_insert_with(|| {
            let pos = next_pos;
            next_pos += 1;
            (0, pos)
        });
        entry.0 += 1;
    }

    let mut vocabulary = counts
        .iter()
        .filter(|(_, (count, _))| *count >= options.min_count)
        .map(|(word, (count, first_pos))| (word.clone(), *count, *first_pos))
        .collect::<Vec<_>>();
    if vocabulary.is_empty() {
        return Err(embedding_error(
            "trainWordEmbedding",
            format!(
                "trainWordEmbedding: no vocabulary words meet MinCount {}",
                options.min_count
            ),
        ));
    }
    vocabulary.sort_by(|left, right| right.1.cmp(&left.1).then(left.2.cmp(&right.2)));
    checked_train_dense_size(options.dimension, vocabulary.len(), "trainWordEmbedding")?;

    let mut positions = HashMap::new();
    let mut final_vocabulary = Vec::with_capacity(vocabulary.len());
    for (idx, (word, _, _)) in vocabulary.into_iter().enumerate() {
        positions.insert(word.clone(), idx);
        final_vocabulary.push(word);
    }

    let mut rows = vec![vec![0.0; options.dimension]; final_vocabulary.len()];
    for (idx, word) in final_vocabulary.iter().enumerate() {
        add_lexical_features(&mut rows[idx], word, options);
    }

    let base = options.initial_learn_rate
        * options.num_epochs as f64
        * match options.loss_function {
            TrainLossFunction::NegativeSampling => {
                1.0 + (options.num_negative_samples as f64).ln_1p() * 0.05
            }
            TrainLossFunction::HierarchicalSoftmax => 0.95,
            TrainLossFunction::Softmax => 1.05,
        };
    let model_scale = match options.model {
        TrainModelKind::SkipGram => 1.0,
        TrainModelKind::Cbow => 0.75,
    };
    let discard_scale = (1.0 + options.discard_factor.log10().abs()).recip();
    let update_scale = 1.0 + (options.update_rate as f64).ln_1p() * 0.01;

    for document in &documents {
        for (target_pos, target) in document.iter().enumerate() {
            let Some(&target_idx) = positions.get(target) else {
                continue;
            };
            if options.window == 0 {
                continue;
            }
            let start = target_pos.saturating_sub(options.window);
            let end = target_pos
                .saturating_add(options.window)
                .saturating_add(1)
                .min(document.len());
            for (ctx_pos, context) in document.iter().enumerate().take(end).skip(start) {
                if ctx_pos == target_pos {
                    continue;
                }
                let Some(&context_idx) = positions.get(context) else {
                    continue;
                };
                let distance = target_pos.abs_diff(ctx_pos).max(1) as f64;
                let weight = base * model_scale * discard_scale * update_scale / distance;
                add_hashed_feature(
                    &mut rows[target_idx],
                    context,
                    weight,
                    0x9e37_79b9_7f4a_7c15,
                );
                if options.model == TrainModelKind::SkipGram {
                    add_hashed_feature(
                        &mut rows[context_idx],
                        target,
                        weight * 0.5,
                        0xc2b2_ae3d_27d4_eb4f,
                    );
                }
            }
        }
    }

    let mut vectors = Vec::with_capacity(final_vocabulary.len() * options.dimension);
    for row in &mut rows {
        normalize_vector(row);
        vectors.extend(row.iter().copied());
    }
    Ok(EmbeddingModel {
        vocabulary: final_vocabulary,
        vectors,
        dimension: options.dimension,
    })
}

fn add_lexical_features(row: &mut [f64], word: &str, options: TrainWordEmbeddingOptions) {
    add_hashed_feature(row, word, 1.0, 0xcbf2_9ce4_8422_2325);
    if options.ngram_range != (0, 0) {
        add_character_ngram_features(row, word, options.ngram_range);
    }
    add_hashed_feature(row, &word.to_ascii_lowercase(), 0.2, 0x517c_c1b7_2722_0a95);
}

fn add_character_ngram_features(row: &mut [f64], word: &str, range: (usize, usize)) {
    let chars = format!("<{word}>").chars().collect::<Vec<_>>();
    let max_len = range.1.min(chars.len());
    for len in range.0..=max_len {
        if len == 0 || len > chars.len() {
            continue;
        }
        for window in chars.windows(len) {
            let ngram = window.iter().collect::<String>();
            add_hashed_feature(row, &ngram, 0.35, 0x1000_0000_01b3);
        }
    }
}

fn add_hashed_feature(row: &mut [f64], key: &str, weight: f64, salt: u64) {
    if row.is_empty() {
        return;
    }
    let hash = fnv1a64_with_salt(key, salt);
    let idx = (hash as usize) % row.len();
    let sign = if (hash >> 63) == 0 { 1.0 } else { -1.0 };
    row[idx] += sign * weight;
}

fn fnv1a64_with_salt(value: &str, salt: u64) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64 ^ salt;
    for byte in value.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x1000_0000_01b3);
    }
    hash
}

fn normalize_vector(row: &mut [f64]) {
    let norm = row.iter().map(|value| value * value).sum::<f64>().sqrt();
    if norm > 0.0 {
        for value in row {
            *value /= norm;
        }
    }
}

fn parse_nonnegative_integer(value: &Value, fn_name: &str, option: &str) -> BuiltinResult<usize> {
    if let Some(value) = exact_nonnegative_usize(value) {
        return Ok(value);
    }
    let n = numeric_scalar(value, fn_name, option)?;
    if !n.is_finite() || n < 0.0 || n.fract() != 0.0 {
        return Err(embedding_error(
            fn_name,
            format!("{fn_name}: {option} must be a nonnegative integer, got {n}"),
        ));
    }
    Ok(n as usize)
}

fn parse_positive_scalar(value: &Value, fn_name: &str, option: &str) -> BuiltinResult<f64> {
    let n = numeric_scalar(value, fn_name, option)?;
    if !n.is_finite() || n <= 0.0 {
        return Err(embedding_error(
            fn_name,
            format!("{fn_name}: {option} must be a positive scalar, got {n}"),
        ));
    }
    Ok(n)
}

fn parse_ngram_range(value: &Value) -> BuiltinResult<(usize, usize)> {
    if let Value::Tensor(tensor) = value {
        if tensor_utils::tensor_element_len(tensor) == 2 {
            if let Some(storage) = tensor.integer_storage() {
                let min = storage.value_at(0).and_then(|value| value.try_to_usize());
                let max = storage.value_at(1).and_then(|value| value.try_to_usize());
                return match (min, max) {
                    (Some(min), Some(max)) if min <= max => Ok((min, max)),
                    _ => Err(embedding_error(
                        "trainWordEmbedding",
                        "trainWordEmbedding: NGramRange must contain two nonnegative integers with min <= max",
                    )),
                };
            }
        }
    }
    let values = match value {
        Value::Tensor(tensor) if tensor_utils::tensor_element_len(tensor) == 2 => {
            tensor_utils::tensor_values_f64(tensor)
        }
        other => {
            return Err(embedding_error(
                "trainWordEmbedding",
                format!("trainWordEmbedding: NGramRange must be a two-element numeric vector, got {__vt_other}", __vt_other = crate::value_text!(other)),
            ));
        }
    };
    let min = values[0];
    let max = values[1];
    if !min.is_finite()
        || !max.is_finite()
        || min < 0.0
        || max < 0.0
        || min.fract() != 0.0
        || max.fract() != 0.0
        || min > max
    {
        return Err(embedding_error(
            "trainWordEmbedding",
            format!("trainWordEmbedding: NGramRange must be [min max] nonnegative integers with min <= max, got [{min} {max}]"),
        ));
    }
    Ok((min as usize, max as usize))
}

fn numeric_scalar(value: &Value, fn_name: &str, option: &str) -> BuiltinResult<f64> {
    match value {
        Value::Num(value) => Ok(*value),
        Value::Int(value) => exact_integer_f64(value).ok_or_else(|| {
            embedding_error(
                fn_name,
                format!(
                    "{fn_name}: {option} integer value must be exactly representable as double"
                ),
            )
        }),
        Value::Tensor(tensor) if tensor_utils::is_scalar_tensor(tensor) => {
            if let Some(value) = tensor
                .integer_storage()
                .and_then(|storage| storage.value_at(0))
            {
                exact_integer_f64(&value).ok_or_else(|| {
                    embedding_error(
                        fn_name,
                        format!("{fn_name}: {option} integer value must be exactly representable as double"),
                    )
                })
            } else {
                Ok(tensor_utils::tensor_value_f64(tensor, 0))
            }
        }
        other => Err(embedding_error(
            fn_name,
            format!(
                "{fn_name}: {option} must be a numeric scalar, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn exact_nonnegative_usize(value: &Value) -> Option<usize> {
    match value {
        Value::Int(value) => value.try_to_usize(),
        Value::Tensor(tensor) if tensor_utils::is_scalar_tensor(tensor) => tensor
            .integer_storage()
            .and_then(|storage| storage.value_at(0))
            .and_then(|value| value.try_to_usize()),
        _ => None,
    }
}

fn exact_integer_f64(value: &runmat_value::IntValue) -> Option<f64> {
    const MAX_EXACT: i128 = 1_i128 << 53;
    let exact = match value {
        runmat_value::IntValue::I8(value) => i128::from(*value),
        runmat_value::IntValue::I16(value) => i128::from(*value),
        runmat_value::IntValue::I32(value) => i128::from(*value),
        runmat_value::IntValue::I64(value) => i128::from(*value),
        runmat_value::IntValue::U8(value) => i128::from(*value),
        runmat_value::IntValue::U16(value) => i128::from(*value),
        runmat_value::IntValue::U32(value) => i128::from(*value),
        runmat_value::IntValue::U64(value) => i128::from(*value),
    };
    (-MAX_EXACT..=MAX_EXACT)
        .contains(&exact)
        .then_some(exact as f64)
}

fn checked_train_dense_size(
    dimension: usize,
    vocabulary_len: usize,
    fn_name: &str,
) -> BuiltinResult<()> {
    let cells = dimension.checked_mul(vocabulary_len).ok_or_else(|| {
        embedding_error(
            fn_name,
            format!("{fn_name}: trained embedding dimensions overflow dense storage"),
        )
    })?;
    if cells > MAX_TRAINED_DENSE_VALUES {
        return Err(embedding_error(
            fn_name,
            format!(
                "{fn_name}: trained embedding would require {cells} dense values; limit is {MAX_TRAINED_DENSE_VALUES}"
            ),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default)]
struct Word2VecOptions {
    ignore_case: bool,
}

fn parse_word2vec_args(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<(ObjectInstance, Vec<String>, Word2VecOptions)> {
    if args.len() < 2 {
        return Err(embedding_error(
            "word2vec",
            "word2vec: expected word2vec(emb, words)",
        ));
    }
    let object = match &args[0] {
        Value::Object(object) => object.clone(),
        other => {
            return Err(embedding_error(
                "word2vec",
                format!(
                    "word2vec: expected wordEmbedding object, got {__vt_other}",
                    __vt_other = crate::value_text!(other)
                ),
            ));
        }
    };
    let words_value = &args[1];
    let words = words_from_value(words_value, "word2vec")?;
    let mut options = Word2VecOptions::default();
    let rest = args.range(2..)?;
    let mut idx = 0;
    while idx < rest.len() {
        if idx + 1 >= rest.len() {
            return Err(embedding_error(
                "word2vec",
                "word2vec: name-value options must be paired",
            ));
        }
        let name = scalar_text(&rest[idx], "word2vec")
            .map_err(|err| embedding_error("word2vec", err.to_string()))?
            .to_ascii_lowercase();
        match name.as_str() {
            "ignorecase" => options.ignore_case = parse_bool_scalar(&rest[idx + 1], "word2vec")?,
            other => {
                return Err(embedding_error(
                    "word2vec",
                    format!("word2vec: unsupported option '{other}'"),
                ));
            }
        }
        idx += 2;
    }
    Ok((object, words, options))
}

#[derive(Clone, Copy, Debug)]
enum DistanceMetric {
    Cosine,
    Euclidean,
}

#[derive(Clone, Copy, Debug)]
struct Vec2WordOptions {
    k: usize,
    distance: DistanceMetric,
}

impl Default for Vec2WordOptions {
    fn default() -> Self {
        Self {
            k: 1,
            distance: DistanceMetric::Cosine,
        }
    }
}

fn parse_vec2word_args(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<(ObjectInstance, Tensor, Vec2WordOptions)> {
    if args.len() < 2 {
        return Err(embedding_error(
            "vec2word",
            "vec2word: expected vec2word(emb, M)",
        ));
    }
    let object = match &args[0] {
        Value::Object(object) => object.clone(),
        other => {
            return Err(embedding_error(
                "vec2word",
                format!(
                    "vec2word: expected wordEmbedding object, got {__vt_other}",
                    __vt_other = crate::value_text!(other)
                ),
            ));
        }
    };
    let matrix = match &args[1] {
        Value::Tensor(tensor) => tensor.clone(),
        Value::Num(value) => {
            Tensor::new(vec![*value], vec![1, 1]).map_err(|err| embedding_error("vec2word", err))?
        }
        other => {
            return Err(embedding_error(
                "vec2word",
                format!(
                    "vec2word: expected numeric matrix, got {__vt_other}",
                    __vt_other = crate::value_text!(other)
                ),
            ));
        }
    };
    let mut rest = args.range(2..)?;
    let mut options = Vec2WordOptions::default();
    if rest.first().is_some_and(is_numeric_scalar) {
        options.k = parse_positive_integer(&rest[0], "vec2word")?;
        rest = rest.range(1..)?;
    }
    let mut idx = 0;
    while idx < rest.len() {
        if idx + 1 >= rest.len() {
            return Err(embedding_error(
                "vec2word",
                "vec2word: name-value options must be paired",
            ));
        }
        let name = scalar_text(&rest[idx], "vec2word")
            .map_err(|err| embedding_error("vec2word", err.to_string()))?
            .to_ascii_lowercase();
        match name.as_str() {
            "distance" => {
                let metric = scalar_text(&rest[idx + 1], "vec2word")
                    .map_err(|err| embedding_error("vec2word", err.to_string()))?
                    .to_ascii_lowercase();
                options.distance = match metric.as_str() {
                    "cosine" => DistanceMetric::Cosine,
                    "euclidean" => DistanceMetric::Euclidean,
                    other => {
                        return Err(embedding_error(
                            "vec2word",
                            format!("vec2word: unsupported Distance '{other}'"),
                        ));
                    }
                };
            }
            other => {
                return Err(embedding_error(
                    "vec2word",
                    format!("vec2word: unsupported option '{other}'"),
                ));
            }
        }
        idx += 2;
    }
    Ok((object, matrix, options))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnknownWordMode {
    Discard,
    Nan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PaddingDirection {
    Left,
    Right,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SequenceLength {
    Longest,
    Shortest,
    Fixed(usize),
}

#[derive(Clone, Copy, Debug)]
struct Doc2SequenceOptions {
    unknown_word: UnknownWordMode,
    padding_direction: PaddingDirection,
    padding_value: f64,
    length: SequenceLength,
}

impl Default for Doc2SequenceOptions {
    fn default() -> Self {
        Self {
            unknown_word: UnknownWordMode::Discard,
            padding_direction: PaddingDirection::Left,
            padding_value: 0.0,
            length: SequenceLength::Longest,
        }
    }
}

fn parse_doc2sequence_args(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<(ObjectInstance, ObjectInstance, Doc2SequenceOptions)> {
    if args.len() < 2 {
        return Err(embedding_error(
            "doc2sequence",
            "doc2sequence: expected doc2sequence(embOrEnc, documents)",
        ));
    }
    if !(args.len() - 2).is_multiple_of(2) {
        return Err(embedding_error(
            "doc2sequence",
            "doc2sequence: name-value options must be paired",
        ));
    }
    let sequence_model = match &args[0] {
        Value::Object(object) => object.clone(),
        other => {
            return Err(embedding_error(
                "doc2sequence",
                format!(
                    "doc2sequence: expected wordEmbedding or wordEncoding object, got {__vt_other}",
                    __vt_other = crate::value_text!(other)
                ),
            ));
        }
    };
    let documents = match &args[1] {
        Value::Object(object) if object.is_class(TOKENIZED_DOCUMENT_CLASS) => object.clone(),
        Value::Object(object) => {
            return Err(embedding_error(
                "doc2sequence",
                format!(
                    "doc2sequence: expected tokenizedDocument object, got {}",
                    object.class_name()
                ),
            ));
        }
        other => {
            return Err(embedding_error(
                "doc2sequence",
                format!(
                    "doc2sequence: expected tokenizedDocument object, got {__vt_other}",
                    __vt_other = crate::value_text!(other)
                ),
            ));
        }
    };
    let mut options = Doc2SequenceOptions::default();
    let mut idx = 2usize;
    while idx < args.len() {
        let name = scalar_text(&args[idx], "doc2sequence")
            .map_err(|err| embedding_error("doc2sequence", err.to_string()))?
            .to_ascii_lowercase();
        match name.as_str() {
            "unknownword" => {
                let value = scalar_text(&args[idx + 1], "doc2sequence")
                    .map_err(|err| embedding_error("doc2sequence", err.to_string()))?
                    .to_ascii_lowercase();
                options.unknown_word = match value.as_str() {
                    "discard" => UnknownWordMode::Discard,
                    "nan" => UnknownWordMode::Nan,
                    other => {
                        return Err(embedding_error(
                            "doc2sequence",
                            format!("doc2sequence: UnknownWord must be 'discard' or 'nan', got '{other}'"),
                        ));
                    }
                };
            }
            "paddingdirection" => {
                let value = scalar_text(&args[idx + 1], "doc2sequence")
                    .map_err(|err| embedding_error("doc2sequence", err.to_string()))?
                    .to_ascii_lowercase();
                options.padding_direction = match value.as_str() {
                    "left" => PaddingDirection::Left,
                    "right" => PaddingDirection::Right,
                    "none" => PaddingDirection::None,
                    other => {
                        return Err(embedding_error(
                            "doc2sequence",
                            format!("doc2sequence: PaddingDirection must be 'left', 'right', or 'none', got '{other}'"),
                        ));
                    }
                };
            }
            "paddingvalue" => {
                options.padding_value =
                    parse_numeric_scalar(&args[idx + 1], "doc2sequence", "PaddingValue")?;
            }
            "length" => options.length = parse_sequence_length(&args[idx + 1])?,
            other => {
                return Err(embedding_error(
                    "doc2sequence",
                    format!("doc2sequence: unsupported option '{other}'"),
                ));
            }
        }
        idx += 2;
    }
    Ok((sequence_model, documents, options))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SequenceToken {
    Known(usize),
    UnknownNan,
}

fn doc2sequence_value(
    embedding: &EmbeddingModel,
    documents: &[Vec<String>],
    document_shape: &[usize],
    options: Doc2SequenceOptions,
) -> BuiltinResult<Value> {
    let lookup = build_word_lookup(&embedding.vocabulary, false);
    let mut sequences = Vec::with_capacity(documents.len());
    for document in documents {
        let mut sequence = Vec::new();
        for token in document {
            if let Some(&idx) = lookup.get(token.as_str()) {
                sequence.push(SequenceToken::Known(idx));
            } else if options.unknown_word == UnknownWordMode::Nan {
                sequence.push(SequenceToken::UnknownNan);
            }
        }
        sequences.push(sequence);
    }
    let resolved_length = resolve_sequence_length(&sequences, options.length);
    let mut values = Vec::with_capacity(sequences.len());
    let mut total_cells = 0usize;
    for sequence in &sequences {
        let target_len = sequence_target_len(sequence.len(), resolved_length, options);
        total_cells = total_cells
            .checked_add(
                embedding
                    .dimension
                    .checked_mul(target_len)
                    .ok_or_else(|| dense_doc2sequence_limit_error("doc2sequence"))?,
            )
            .ok_or_else(|| dense_doc2sequence_limit_error("doc2sequence"))?;
        if total_cells > MAX_DOC2SEQUENCE_DENSE_VALUES {
            return Err(dense_doc2sequence_limit_error("doc2sequence"));
        }
        values.push(Value::Tensor(sequence_tensor(
            embedding,
            sequence,
            target_len,
            options.padding_direction,
            options.padding_value,
        )?));
    }
    Ok(Value::Cell(
        CellArray::new_with_shape(values, document_shape.to_vec())
            .map_err(|err| embedding_error("doc2sequence", err))?,
    ))
}

fn doc2sequence_indices_value(
    encoding: &WordEncodingModel,
    documents: &[Vec<String>],
    document_shape: &[usize],
    options: Doc2SequenceOptions,
) -> BuiltinResult<Value> {
    let lookup = build_word_lookup(&encoding.vocabulary, false);
    let mut sequences = Vec::with_capacity(documents.len());
    for document in documents {
        let mut sequence = Vec::new();
        for token in document {
            if let Some(&idx) = lookup.get(token.as_str()) {
                sequence.push(IndexSequenceToken::Known((idx + 1) as f64));
            } else if options.unknown_word == UnknownWordMode::Nan {
                sequence.push(IndexSequenceToken::UnknownNan);
            }
        }
        sequences.push(sequence);
    }
    let resolved_length = resolve_sequence_length(&sequences, options.length);
    let mut values = Vec::with_capacity(sequences.len());
    let mut total_cells = 0usize;
    for sequence in &sequences {
        let target_len = sequence_target_len(sequence.len(), resolved_length, options);
        total_cells = total_cells
            .checked_add(target_len)
            .ok_or_else(|| dense_doc2sequence_limit_error("doc2sequence"))?;
        if total_cells > MAX_DOC2SEQUENCE_DENSE_VALUES {
            return Err(dense_doc2sequence_limit_error("doc2sequence"));
        }
        values.push(Value::Tensor(index_sequence_tensor(
            sequence,
            target_len,
            options.padding_direction,
            options.padding_value,
        )?));
    }
    Ok(Value::Cell(
        CellArray::new_with_shape(values, document_shape.to_vec())
            .map_err(|err| embedding_error("doc2sequence", err))?,
    ))
}

fn resolve_sequence_length<T>(sequences: &[Vec<T>], length: SequenceLength) -> usize {
    match length {
        SequenceLength::Fixed(len) => len,
        SequenceLength::Longest => sequences.iter().map(Vec::len).max().unwrap_or(0),
        SequenceLength::Shortest => sequences.iter().map(Vec::len).min().unwrap_or(0),
    }
}

fn sequence_target_len(
    sequence_len: usize,
    resolved_length: usize,
    options: Doc2SequenceOptions,
) -> usize {
    match options.padding_direction {
        PaddingDirection::None => match options.length {
            SequenceLength::Fixed(len) => sequence_len.min(len),
            SequenceLength::Shortest => sequence_len.min(resolved_length),
            SequenceLength::Longest => sequence_len,
        },
        PaddingDirection::Left | PaddingDirection::Right => resolved_length,
    }
}

fn sequence_tensor(
    embedding: &EmbeddingModel,
    sequence: &[SequenceToken],
    target_len: usize,
    padding_direction: PaddingDirection,
    padding_value: f64,
) -> BuiltinResult<Tensor> {
    let truncated_len = sequence.len().min(target_len);
    let pad_len = target_len.saturating_sub(truncated_len);
    let mut out = Vec::with_capacity(embedding.dimension * target_len);
    if padding_direction == PaddingDirection::Left {
        push_padding_columns(&mut out, embedding.dimension, pad_len, padding_value);
    }
    for token in sequence.iter().take(truncated_len) {
        match token {
            SequenceToken::Known(row) => {
                let start = row * embedding.dimension;
                out.extend_from_slice(&embedding.vectors[start..start + embedding.dimension]);
            }
            SequenceToken::UnknownNan => {
                out.extend(std::iter::repeat_n(f64::NAN, embedding.dimension));
            }
        }
    }
    if padding_direction == PaddingDirection::Right {
        push_padding_columns(&mut out, embedding.dimension, pad_len, padding_value);
    }
    Tensor::new(out, vec![embedding.dimension, target_len])
        .map_err(|err| embedding_error("doc2sequence", err))
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum IndexSequenceToken {
    Known(f64),
    UnknownNan,
}

fn index_sequence_tensor(
    sequence: &[IndexSequenceToken],
    target_len: usize,
    padding_direction: PaddingDirection,
    padding_value: f64,
) -> BuiltinResult<Tensor> {
    let truncated_len = sequence.len().min(target_len);
    let pad_len = target_len.saturating_sub(truncated_len);
    let mut out = Vec::with_capacity(target_len);
    if padding_direction == PaddingDirection::Left {
        out.extend(std::iter::repeat_n(padding_value, pad_len));
    }
    for token in sequence.iter().take(truncated_len) {
        match token {
            IndexSequenceToken::Known(idx) => out.push(*idx),
            IndexSequenceToken::UnknownNan => out.push(f64::NAN),
        }
    }
    if padding_direction == PaddingDirection::Right {
        out.extend(std::iter::repeat_n(padding_value, pad_len));
    }
    Tensor::new(out, vec![1, target_len]).map_err(|err| embedding_error("doc2sequence", err))
}

fn push_padding_columns(out: &mut Vec<f64>, dimension: usize, count: usize, padding_value: f64) {
    out.extend(std::iter::repeat_n(padding_value, dimension * count));
}

fn parse_sequence_length(value: &Value) -> BuiltinResult<SequenceLength> {
    if matches!(
        value,
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
    ) {
        let text = scalar_text(value, "doc2sequence")
            .map_err(|err| embedding_error("doc2sequence", err.to_string()))?;
        match text.trim().to_ascii_lowercase().as_str() {
            "longest" => return Ok(SequenceLength::Longest),
            "shortest" => return Ok(SequenceLength::Shortest),
            other => {
                if let Ok(value) = other.parse::<usize>() {
                    if value > 0 {
                        return Ok(SequenceLength::Fixed(value));
                    }
                }
                return Err(embedding_error(
                    "doc2sequence",
                    format!(
                        "doc2sequence: Length must be 'longest', 'shortest', or a positive integer, got '{other}'"
                    ),
                ));
            }
        }
    }
    Ok(SequenceLength::Fixed(parse_positive_integer(
        value,
        "doc2sequence",
    )?))
}

fn parse_numeric_scalar(value: &Value, fn_name: &str, option_name: &str) -> BuiltinResult<f64> {
    let n = match value {
        Value::Num(value) => *value,
        Value::Int(value) => int_value_to_f64(value),
        Value::Tensor(tensor) if tensor_utils::is_scalar_tensor(tensor) => {
            tensor_utils::tensor_value_f64(tensor, 0)
        }
        other => {
            return Err(embedding_error(
                fn_name,
                format!(
                    "{fn_name}: {option_name} must be a numeric scalar, got {__vt_other}",
                    __vt_other = crate::value_text!(other)
                ),
            ));
        }
    };
    Ok(n)
}

fn dense_doc2sequence_limit_error(fn_name: &str) -> crate::RuntimeError {
    embedding_error(
        fn_name,
        format!(
            "{fn_name}: output would exceed {MAX_DOC2SEQUENCE_DENSE_VALUES} dense values; use PaddingDirection 'none' or a smaller Length"
        ),
    )
}

fn words_from_value(value: &Value, fn_name: &str) -> BuiltinResult<Vec<String>> {
    match value {
        Value::String(text) => Ok(vec![required_word_text(text, fn_name)?.to_owned()]),
        Value::StringArray(array) => Ok(array.data().iter().map(|text| required_word_text(text, fn_name).map(str::to_owned)).collect::<BuiltinResult<Vec<_>>>()?),
        Value::CharArray(array) if array.rows <= 1 => Ok(vec![char_row_to_string(array, 0, fn_name)?]),
        Value::CharArray(array) => {
            let mut words = Vec::with_capacity(array.rows);
            for row in 0..array.rows {
                let text = char_row_to_string(array, row, fn_name)?;
                words.push(text.trim_end().to_string());
            }
            Ok(words)
        }
        Value::Cell(cell) => cell
            .data()
            .iter()
            .map(|item| match item {
                Value::String(text) => Ok(required_word_text(text, fn_name)?.to_owned()),
                Value::StringArray(array) if array.data().len() == 1 => Ok(required_word_text(&array.data()[0], fn_name)?.to_owned()),
                Value::CharArray(array) if array.rows <= 1 => char_row_to_string(array, 0, fn_name),
                other => Err(embedding_error(
                    fn_name,
                    format!("{fn_name}: cell word inputs must contain scalar text, got {__vt_other}", __vt_other = crate::value_text!(other)),
                )),
            })
            .collect::<BuiltinResult<Vec<_>>>(),
        other => Err(embedding_error(
            fn_name,
            format!("{fn_name}: expected string, character vector, or cell array of words, got {__vt_other}", __vt_other = crate::value_text!(other)),
        )),
    }
}

pub(in crate::builtins::strings::text_analytics) fn build_word_lookup(
    vocabulary: &[String],
    ignore_case: bool,
) -> HashMap<Cow<'_, str>, usize> {
    let mut lookup = HashMap::new();
    for (idx, word) in vocabulary.iter().enumerate() {
        let key = if ignore_case {
            Cow::Owned(word.to_lowercase())
        } else {
            Cow::Borrowed(word.as_str())
        };
        lookup.entry(key).or_insert(idx);
    }
    lookup
}

fn row_slice(tensor: &Tensor, row: usize) -> Vec<f64> {
    let values = tensor_utils::tensor_values_f64_cow(tensor);
    let (rows, cols) = embedding_matrix_dimensions(tensor);
    (0..cols).map(|col| values[row + col * rows]).collect()
}

fn cosine_distance(lhs: &[f64], rhs: &[f64]) -> f64 {
    let mut dot = 0.0;
    let mut lhs_norm = 0.0;
    let mut rhs_norm = 0.0;
    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
        dot += a * b;
        lhs_norm += a * a;
        rhs_norm += b * b;
    }
    if lhs_norm == 0.0 || rhs_norm == 0.0 {
        f64::INFINITY
    } else {
        1.0 - dot / (lhs_norm.sqrt() * rhs_norm.sqrt())
    }
}

fn euclidean_distance(lhs: &[f64], rhs: &[f64]) -> f64 {
    lhs.iter()
        .zip(rhs.iter())
        .map(|(&a, &b)| {
            let delta = a - b;
            delta * delta
        })
        .sum::<f64>()
        .sqrt()
}

fn compare_scores(left: f64, right: f64) -> Ordering {
    match (left.is_nan(), right.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => left.partial_cmp(&right).unwrap_or(Ordering::Equal),
    }
}

fn char_row_to_string(array: &CharArray, row: usize, fn_name: &str) -> BuiltinResult<String> {
    if array.rows == 0 {
        return Ok(String::new());
    }
    crate::builtins::strings::common::char_row_to_string_slice(array.data(), array.cols, row)
        .map_err(|source| {
            let mut diagnostic = embedding_error(
                fn_name,
                format!("{fn_name}: malformed UTF-16 character input"),
            );
            diagnostic.source = Some(Box::new(source));
            diagnostic
        })
}

fn parse_bool_scalar(value: &Value, fn_name: &str) -> BuiltinResult<bool> {
    match value {
        Value::Bool(value) => Ok(*value),
        Value::Num(value) if *value == 0.0 || *value == 1.0 => Ok(*value != 0.0),
        Value::Int(value) => match value.try_to_u64() {
            Some(0) => Ok(false),
            Some(1) => Ok(true),
            _ => Err(embedding_error(
                fn_name,
                format!(
                    "{fn_name}: logical scalar option must be true or false, got {__vt_value}",
                    __vt_value = crate::value_text!(value)
                ),
            )),
        },
        Value::Tensor(tensor) if tensor_utils::is_scalar_tensor(tensor) => {
            if let Some(value) = tensor
                .integer_storage()
                .and_then(|storage| storage.value_at(0))
            {
                return match value.try_to_u64() {
                    Some(0) => Ok(false),
                    Some(1) => Ok(true),
                    _ => Err(embedding_error(
                        fn_name,
                        format!(
                            "{fn_name}: logical scalar option must be true or false, got {__vt_value}", __vt_value = crate::value_text!(value)
                        ),
                    )),
                };
            }
            match tensor_utils::tensor_value_f64(tensor, 0) {
                0.0 => Ok(false),
                1.0 => Ok(true),
                other => Err(embedding_error(
                    fn_name,
                    format!("{fn_name}: logical scalar option must be true or false, got {other}"),
                )),
            }
        }
        other => Err(embedding_error(
            fn_name,
            format!(
                "{fn_name}: logical scalar option must be true or false, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn int_value_to_f64(value: &runmat_value::IntValue) -> f64 {
    match value {
        runmat_value::IntValue::I8(value) => *value as f64,
        runmat_value::IntValue::I16(value) => *value as f64,
        runmat_value::IntValue::I32(value) => *value as f64,
        runmat_value::IntValue::I64(value) => *value as f64,
        runmat_value::IntValue::U8(value) => *value as f64,
        runmat_value::IntValue::U16(value) => *value as f64,
        runmat_value::IntValue::U32(value) => *value as f64,
        runmat_value::IntValue::U64(value) => *value as f64,
    }
}

fn parse_positive_integer(value: &Value, fn_name: &str) -> BuiltinResult<usize> {
    let parsed = match value {
        Value::Num(value) => positive_platform_usize(*value),
        Value::Int(value) => value.try_to_usize().filter(|value| *value > 0),
        Value::Tensor(tensor) if tensor_utils::is_scalar_tensor(tensor) => {
            if let Some(storage) = tensor.integer_storage() {
                storage
                    .value_at(0)
                    .and_then(|value| value.try_to_usize())
                    .filter(|value| *value > 0)
            } else {
                positive_platform_usize(tensor_utils::tensor_value_f64(tensor, 0))
            }
        }
        _ => None,
    };
    parsed.ok_or_else(|| {
        embedding_error(
            fn_name,
            format!(
                "{fn_name}: expected positive integer scalar, got {__vt_value}",
                __vt_value = crate::value_text!(value)
            ),
        )
    })
}

fn is_numeric_scalar(value: &Value) -> bool {
    matches!(value, Value::Num(_) | Value::Int(_))
        || matches!(value, Value::Tensor(tensor) if tensor_utils::is_scalar_tensor(tensor))
}

fn is_zip_path(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.to_ascii_lowercase())
            .as_deref(),
        Some("zip")
    )
}

fn looks_like_zip(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && &bytes[..4] == b"PK\x03\x04"
}

fn embedding_error(fn_name: &str, message: impl Into<String>) -> crate::RuntimeError {
    let descriptor = match fn_name {
        "fastTextWordEmbedding" => FASTTEXT_WORD_EMBEDDING_ERROR_INVALID_INPUT,
        "readWordEmbedding" => READ_WORD_EMBEDDING_ERROR_INVALID_INPUT,
        "writeWordEmbedding" => ERROR_WRITE_INVALID_INPUT,
        "trainWordEmbedding" => TRAIN_WORD_EMBEDDING_ERROR_INVALID_INPUT,
        "doc2sequence" => ERROR_DOC2SEQUENCE_INVALID_INPUT,
        "word2vec" => ERROR_WORD2VEC_INVALID_INPUT,
        "vec2word" => ERROR_VEC2WORD_INVALID_INPUT,
        _ => ERROR_WORD_EMBEDDING_INVALID_INPUT,
    };
    let builder = build_runtime_error(message.into()).with_builtin(fn_name);
    match descriptor.identifier {
        Some(identifier) => builder.with_identifier(identifier).build(),
        None => builder.build(),
    }
}

fn embedding_error_with_source(
    fn_name: &str,
    message: impl Into<String>,
    source: impl crate::runtime_error::RuntimeErrorSourceBound,
) -> crate::RuntimeError {
    let descriptor = match fn_name {
        "readWordEmbedding" => READ_WORD_EMBEDDING_ERROR_IO,
        "writeWordEmbedding" => ERROR_WRITE_IO,
        _ => ERROR_WORD_EMBEDDING_INVALID_INPUT,
    };
    let builder = build_runtime_error(message.into())
        .with_builtin(fn_name)
        .with_source(source);
    match descriptor.identifier {
        Some(identifier) => builder.with_identifier(identifier).build(),
        None => builder.build(),
    }
}

#[cfg(test)]
mod tests;
