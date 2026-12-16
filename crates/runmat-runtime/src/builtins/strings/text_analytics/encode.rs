//! Count-matrix encoding for Text Analytics bag models.

use std::collections::{BTreeMap, HashMap, HashSet};

use runmat_builtins::{
    ENCODE_ERROR_INVALID_INPUT, ENCODE_NUMERIC_FORCE_CELL_OUTPUT_EXTENSION,
    ENCODE_RESIDENT_FORCE_CELL_OUTPUT_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, ObjectInstance, SparseTensor, Value};

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinGpuSpec, ConstantStrategy, GpuOpKind, ReductionNaN, ResidencyPolicy,
};
use crate::builtins::strings::common::{scalar_text_input, text_input_admission};
use crate::builtins::strings::text_analytics::documents::{
    documents_from_object, vocabulary_from_bag, words_from_word_vector, BAG_OF_WORDS_CLASS,
    TOKENIZED_DOCUMENT_CLASS,
};
use crate::builtins::strings::text_analytics::ngrams::{ngrams_from_bag, BAG_OF_NGRAMS_CLASS};
use crate::context::RuntimeContext;
use crate::{build_runtime_error, gather_if_needed_async, BuiltinResult};

#[runmat_macros::register_gpu_spec(
    builtin_path = "crate::builtins::strings::text_analytics::encode"
)]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "encode",
    op_kind: GpuOpKind::Custom("text-analytics-encode"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::NewHandle,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "The builtin owns resident arguments so object/text rejection and ForceCellOutput compatibility gates run before provider access; admitted scalar controls gather explicitly and count outputs remain host sparse values.",
};

fn encode_error(message: impl Into<String>) -> crate::RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin("encode");
    if let Some(identifier) = ENCODE_ERROR_INVALID_INPUT.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runtime_builtin(
    name = "encode",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::text_analytics::encode",
    context = true
)]
async fn encode_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if !args.is_empty() && super::bert::is_bert_tokenizer(&args[0]) {
        return super::bert::encode_with_tokenizer(runtime.as_ref(), &args).await;
    }
    let (bag, input, options) = parse_args(args, runtime.as_ref()).await?;
    let sparse = match bag {
        Value::Object(object) if object.is_class(BAG_OF_WORDS_CLASS) => {
            encode_words(&object, input, options.documents_in)?
        }
        Value::Object(object) if object.is_class(BAG_OF_NGRAMS_CLASS) => {
            encode_ngrams(&object, input, options.documents_in)?
        }
        Value::Object(object) => {
            return Err(encode_error(format!(
                "encode: expected bagOfWords or bagOfNgrams object, got {}",
                object.class_name()
            )))
        }
        other => {
            return Err(encode_error(format!(
                "encode: expected bagOfWords or bagOfNgrams object, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            )))
        }
    };

    let output = Value::SparseTensor(sparse);
    if options.force_cell_output {
        return CellArray::new(vec![output], 1, 1)
            .map(Value::Cell)
            .map_err(encode_error);
    }
    Ok(output)
}

#[derive(Clone, Copy)]
enum DocumentsIn {
    Rows,
    Columns,
}

struct EncodeOptions {
    documents_in: DocumentsIn,
    force_cell_output: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            documents_in: DocumentsIn::Rows,
            force_cell_output: false,
        }
    }
}

async fn parse_args(
    mut args: crate::call::BuiltinArguments,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<(Value, Value, EncodeOptions)> {
    if args.len() < 2 {
        return Err(encode_error(
            "encode: expected bag model and documents or words input",
        ));
    }
    if !(args.len() - 2).is_multiple_of(2) {
        return Err(encode_error(
            "encode: name-value options must appear in pairs",
        ));
    }
    let bag = args.pop_front().expect("validated argument prefix");
    let input = args.pop_front().expect("validated argument prefix");
    if crate::dispatcher::value_contains_gpu(&bag) {
        return Err(encode_error(
            "encode: bag model must be a host bagOfWords or bagOfNgrams object",
        ));
    }
    if crate::dispatcher::value_contains_gpu(&input) {
        return Err(encode_error(
            "encode: documents or words must be host text or tokenizedDocument values",
        ));
    }
    match &bag {
        Value::Object(object)
            if object.is_class(BAG_OF_WORDS_CLASS) || object.is_class(BAG_OF_NGRAMS_CLASS) => {}
        Value::Object(object) => {
            return Err(encode_error(format!(
                "encode: expected bagOfWords or bagOfNgrams object, got {}",
                object.class_name()
            )))
        }
        other => {
            return Err(encode_error(format!(
                "encode: expected bagOfWords or bagOfNgrams object, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            )))
        }
    }
    validate_documents_outer_type(&input)?;
    let mut options = EncodeOptions::default();
    let mut idx = 0;
    while idx < args.len() {
        let name = scalar_text_input(&args[idx], runtime, |runtime, cause| {
            text_input_admission("encode", runtime, cause)
        })?
        .ok_or_else(|| encode_error("encode: option name must be scalar text"))?;
        if name.as_str().eq_ignore_ascii_case("documentsin") {
            let value = scalar_text_input(&args[idx + 1], runtime, |runtime, cause| {
                text_input_admission("encode", runtime, cause)
            })?
            .ok_or_else(|| encode_error("encode: DocumentsIn must be scalar text"))?;
            options.documents_in = if value.as_str().eq_ignore_ascii_case("rows") {
                DocumentsIn::Rows
            } else if value.as_str().eq_ignore_ascii_case("columns") {
                DocumentsIn::Columns
            } else {
                return Err(encode_error(format!(
                    "encode: DocumentsIn must be 'rows' or 'columns', got '{}'",
                    value.as_str()
                )));
            };
        } else if name.as_str().eq_ignore_ascii_case("forcecelloutput") {
            let raw = &args[idx + 1];
            let resident = crate::dispatcher::value_contains_gpu(raw);
            if resident {
                validate_scalar_control_shape(raw)?;
                crate::compatibility::ensure_builtin_extension_enabled(
                    &ENCODE_RESIDENT_FORCE_CELL_OUTPUT_EXTENSION,
                    "encode",
                )?;
            }
            let host = if resident {
                gather_if_needed_async(raw).await.map_err(|err| {
                    encode_error(format!("encode: failed to gather ForceCellOutput: {err}"))
                })?
            } else {
                raw.clone()
            };
            let parsed = parse_bool_scalar(&host)?;
            if is_numeric_bool_value(&host) {
                crate::compatibility::ensure_builtin_extension_enabled(
                    &ENCODE_NUMERIC_FORCE_CELL_OUTPUT_EXTENSION,
                    "encode",
                )?;
            }
            options.force_cell_output = parsed;
        } else {
            return Err(encode_error(format!(
                "encode: unsupported option '{}'",
                name.as_str()
            )));
        }
        idx += 2;
    }
    Ok((bag, input, options))
}

fn validate_documents_outer_type(value: &Value) -> BuiltinResult<()> {
    match value {
        Value::Object(object) if object.is_class(TOKENIZED_DOCUMENT_CLASS) => Ok(()),
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_) | Value::Cell(_) => Ok(()),
        other => Err(encode_error(format!(
            "encode: expected tokenizedDocument or word vector, got {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
    }
}

fn validate_scalar_control_shape(value: &Value) -> BuiltinResult<()> {
    let len = match value {
        Value::GpuTensor(handle) => handle
            .shape()
            .iter()
            .try_fold(1usize, |total, dimension| total.checked_mul(*dimension))
            .unwrap_or(usize::MAX),
        Value::Tensor(tensor) => tensor.len(),
        Value::LogicalArray(array) => array.data.len(),
        _ => 1,
    };
    if len != 1 {
        return Err(encode_error(
            "encode: ForceCellOutput must be a logical scalar",
        ));
    }
    Ok(())
}

fn is_numeric_bool_value(value: &Value) -> bool {
    matches!(value, Value::Num(_) | Value::Int(_) | Value::Tensor(_))
}

fn parse_bool_scalar(value: &Value) -> BuiltinResult<bool> {
    match value {
        Value::Bool(value) => Ok(*value),
        Value::LogicalArray(array) if array.data.len() == 1 => Ok(array.data[0] != 0),
        Value::Num(value) if *value == 0.0 || *value == 1.0 => Ok(*value != 0.0),
        Value::Int(value) => Ok(!value.is_zero()),
        Value::Tensor(tensor) if tensor.len() == 1 => {
            if let Some(value) = tensor
                .integer_storage()
                .and_then(|storage| storage.value_at(0))
            {
                return Ok(!value.is_zero());
            }
            let value = crate::builtins::common::tensor::tensor_value_f64(tensor, 0);
            if value == 0.0 || value == 1.0 {
                Ok(value != 0.0)
            } else {
                Err(encode_error(
                    "encode: ForceCellOutput numeric values must be 0 or 1",
                ))
            }
        }
        other => Err(encode_error(format!(
            "encode: ForceCellOutput must be a logical scalar, got {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
    }
}

fn encode_words(
    object: &ObjectInstance,
    input: Value,
    documents_in: DocumentsIn,
) -> BuiltinResult<SparseTensor> {
    let vocabulary = vocabulary_from_bag(object, "encode").map_err(|err| {
        encode_error(format!(
            "encode: failed to read bagOfWords Vocabulary property: {err}"
        ))
    })?;
    let documents = documents_from_input(input, "bagOfWords")?;
    let positions = vocabulary
        .iter()
        .enumerate()
        .map(|(idx, word)| (word.as_str(), idx))
        .collect::<HashMap<_, _>>();
    let counts = documents
        .iter()
        .map(|document| {
            let mut row = BTreeMap::new();
            for token in document {
                if let Some(&col) = positions.get(token.as_str()) {
                    *row.entry(col).or_insert(0.0) += 1.0;
                }
            }
            row
        })
        .collect::<Vec<_>>();
    sparse_from_document_counts(counts, vocabulary.len(), documents_in)
}

fn encode_ngrams(
    object: &ObjectInstance,
    input: Value,
    documents_in: DocumentsIn,
) -> BuiltinResult<SparseTensor> {
    let ngrams = ngrams_from_bag(object, "encode").map_err(|err| {
        encode_error(format!(
            "encode: failed to read bagOfNgrams Ngrams property: {err}"
        ))
    })?;
    let lengths = unique_ngram_lengths(&ngrams);
    let documents = documents_from_input(input, "bagOfNgrams")?;
    let positions = ngrams
        .iter()
        .enumerate()
        .map(|(idx, ngram)| (ngram.as_slice(), idx))
        .collect::<HashMap<_, _>>();
    let counts = documents
        .iter()
        .map(|document| {
            let mut row = BTreeMap::new();
            for &length in &lengths {
                if length > document.len() {
                    continue;
                }
                for start in 0..=document.len() - length {
                    let key = &document[start..start + length];
                    if let Some(&col) = positions.get(key) {
                        *row.entry(col).or_insert(0.0) += 1.0;
                    }
                }
            }
            row
        })
        .collect::<Vec<_>>();
    sparse_from_document_counts(counts, ngrams.len(), documents_in)
}

fn unique_ngram_lengths(ngrams: &[Vec<String>]) -> Vec<usize> {
    let mut seen = HashSet::new();
    let mut lengths = Vec::new();
    for ngram in ngrams {
        let length = ngram.len();
        if seen.insert(length) {
            lengths.push(length);
        }
    }
    lengths
}

fn documents_from_input(input: Value, model_name: &str) -> BuiltinResult<Vec<Vec<String>>> {
    match input {
        Value::Object(object) if object.is_class(TOKENIZED_DOCUMENT_CLASS) => {
            documents_from_object(&object, "encode").map_err(|err| {
                encode_error(format!(
                    "encode: failed to read tokenizedDocument input: {err}"
                ))
            })
        }
        Value::Object(object) => Err(encode_error(format!(
            "encode: expected tokenizedDocument or word vector for {model_name}, got {}",
            object.class_name()
        ))),
        other => {
            validate_row_word_vector(&other, model_name)?;
            Ok(vec![words_from_word_vector(&other, "encode").map_err(
                |err| encode_error(format!("encode: failed to read word vector input: {err}")),
            )?])
        }
    }
}

fn validate_row_word_vector(value: &Value, model_name: &str) -> BuiltinResult<()> {
    match value {
        Value::String(_) => Ok(()),
        Value::StringArray(array) if array.rows <= 1 => Ok(()),
        Value::CharArray(array) if array.rows <= 1 => Ok(()),
        Value::Cell(cell) if cell.rows <= 1 => Ok(()),
        Value::StringArray(array) => Err(encode_error(format!(
            "encode: non-tokenized {model_name} input must be a row word vector; got string array with shape {}x{}",
            array.rows, array.cols
        ))),
        Value::CharArray(array) => Err(encode_error(format!(
            "encode: non-tokenized {model_name} input must be a row word vector; got char array with shape {}x{}",
            array.rows, array.cols
        ))),
        Value::Cell(cell) => Err(encode_error(format!(
            "encode: non-tokenized {model_name} input must be a row word vector; got cell array with shape {}x{}",
            cell.rows, cell.cols
        ))),
        other => Err(encode_error(format!(
            "encode: expected tokenizedDocument or word vector for {model_name}, got {__vt_other}", __vt_other = crate::value_text!(other)
        ))),
    }
}

fn sparse_from_document_counts(
    counts: Vec<BTreeMap<usize, f64>>,
    term_count: usize,
    documents_in: DocumentsIn,
) -> BuiltinResult<SparseTensor> {
    match documents_in {
        DocumentsIn::Rows => sparse_rows(counts, term_count),
        DocumentsIn::Columns => sparse_columns(counts, term_count),
    }
}

fn sparse_rows(
    counts: Vec<BTreeMap<usize, f64>>,
    term_count: usize,
) -> BuiltinResult<SparseTensor> {
    let rows = counts.len();
    let cols = term_count;
    let col_ptr_capacity = cols
        .checked_add(1)
        .ok_or_else(|| encode_error("encode: sparse output column count overflows"))?;
    let mut columns = vec![Vec::<(usize, f64)>::new(); cols];
    for (doc_idx, doc_counts) in counts.iter().enumerate() {
        for (&term_idx, &value) in doc_counts {
            if term_idx >= term_count {
                return Err(encode_error(
                    "encode: internal sparse term index exceeds model size",
                ));
            }
            if value != 0.0 {
                columns[term_idx].push((doc_idx, value));
            }
        }
    }
    let mut col_ptrs = Vec::with_capacity(col_ptr_capacity);
    let mut row_indices = Vec::new();
    let mut values = Vec::new();
    col_ptrs.push(0);
    for entries in columns {
        for (row, value) in entries {
            row_indices.push(row);
            values.push(value);
        }
        col_ptrs.push(values.len());
    }
    SparseTensor::new(rows, cols, col_ptrs, row_indices, values).map_err(encode_error)
}

fn sparse_columns(
    counts: Vec<BTreeMap<usize, f64>>,
    term_count: usize,
) -> BuiltinResult<SparseTensor> {
    let rows = term_count;
    let cols = counts.len();
    let col_ptr_capacity = cols
        .checked_add(1)
        .ok_or_else(|| encode_error("encode: sparse output column count overflows"))?;
    let mut col_ptrs = Vec::with_capacity(col_ptr_capacity);
    let mut row_indices = Vec::new();
    let mut values = Vec::new();
    col_ptrs.push(0);
    for doc_counts in &counts {
        for (&row, &value) in doc_counts {
            if row >= term_count {
                return Err(encode_error(
                    "encode: internal sparse term index exceeds model size",
                ));
            }
            if value != 0.0 {
                row_indices.push(row);
                values.push(value);
            }
        }
        col_ptrs.push(values.len());
    }
    SparseTensor::new(rows, cols, col_ptrs, row_indices, values).map_err(encode_error)
}

#[cfg(test)]
mod tests;
