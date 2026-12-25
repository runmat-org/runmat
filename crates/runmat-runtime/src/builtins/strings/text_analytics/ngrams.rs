//! Bag-of-n-grams compatibility object for Text Analytics workflows.
use runmat_types::MemberAccess;

use std::collections::{HashMap, HashSet};

use runmat_builtins::BAG_OF_NGRAMS_ERROR_INVALID_INPUT;
pub use runmat_builtins::{BAG_OF_NGRAMS_DESCRIPTOR, BAG_OF_NGRAMS_INTEGER_CAPABILITIES};
use runmat_macros::runtime_builtin;
use runmat_value::{
    CharArray, IntegerStorage, NumericScalar, ObjectInstance, StringArray, Tensor, Value,
};

use crate::builtins::common::tensor as tensor_utils;
use crate::builtins::strings::common::is_missing_string;
use crate::builtins::strings::core::compat::scalar_text;
use crate::builtins::strings::text_analytics::documents::{
    checked_count_len, documents_from_object, is_nonnegative_integer_count, words_from_word_vector,
    words_from_word_vector_preserving_missing, TOKENIZED_DOCUMENT_CLASS,
};
use crate::{build_runtime_error, BuiltinResult};

pub const BAG_OF_NGRAMS_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("bagOfNgrams");

static BAG_OF_NGRAMS_CLASS_REGISTERED: crate::class_registry::ClassRegistration =
    crate::class_registry::ClassRegistration::new(BAG_OF_NGRAMS_CLASS);

fn ngrams_error(message: impl Into<String>) -> crate::RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin("bagOfNgrams");
    if let Some(identifier) = BAG_OF_NGRAMS_ERROR_INVALID_INPUT.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn ensure_bag_of_ngrams_class_registered() {
    BAG_OF_NGRAMS_CLASS_REGISTERED.ensure(|| {
        let mut properties = HashMap::new();
        for name in [
            "Counts",
            "Ngrams",
            "NgramLengths",
            "Vocabulary",
            "NumNgrams",
            "NumDocuments",
        ] {
            properties.insert(name.into(), property_def(name));
        }
        crate::class_registry::register_builtin_class(
            BAG_OF_NGRAMS_CLASS,
            crate::class_registry::RuntimeClass {
                display: None,
                events: Default::default(),
                name: BAG_OF_NGRAMS_CLASS.into(),
                parent: None,
                properties,
                methods: HashMap::new(),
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

#[runtime_builtin(
    name = "bagOfNgrams",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::text_analytics::ngrams"
)]
async fn bag_of_ngrams_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if args.iter().any(|arg| matches!(arg, Value::GpuTensor(_))) {
        return Err(ngrams_error(
            "bagOfNgrams: GPU-resident inputs are not supported",
        ));
    }
    let parsed = parse_args(args)?;
    match parsed.source {
        NgramSource::Empty => {
            bag_object(runtime.as_ref(), Vec::new(), parsed.lengths, Vec::new(), 0)
        }
        NgramSource::Documents(documents) => {
            bag_from_documents(runtime.as_ref(), documents, parsed.lengths)
        }
        NgramSource::Unique {
            ngrams,
            counts,
            requested_lengths,
        } => bag_from_unique_ngrams(runtime.as_ref(), ngrams, counts, requested_lengths),
    }
}

struct ParsedArgs {
    source: NgramSource,
    lengths: Vec<usize>,
}

enum NgramSource {
    Empty,
    Documents(Vec<Vec<String>>),
    Unique {
        ngrams: Vec<Vec<runmat_value::StringElement>>,
        counts: Tensor,
        requested_lengths: Option<Vec<usize>>,
    },
}

fn parse_args(args: crate::call::BuiltinArguments) -> BuiltinResult<ParsedArgs> {
    if args.is_empty() {
        return Ok(ParsedArgs {
            source: NgramSource::Empty,
            lengths: vec![2],
        });
    }

    let first_is_option = is_option_name(&args[0], "NgramLengths");
    if first_is_option {
        let lengths = parse_options(args.view(), 0)?.unwrap_or_else(|| vec![2]);
        return Ok(ParsedArgs {
            source: NgramSource::Empty,
            lengths,
        });
    }

    if args.len() >= 2 && !is_option_name(&args[1], "NgramLengths") {
        let counts = match &args[1] {
            Value::Tensor(tensor) => tensor.clone(),
            Value::Num(value) => Tensor::new(vec![*value], vec![1, 1]).map_err(ngrams_error)?,
            Value::Int(value) => {
                Tensor::new_integer(IntegerStorage::from_scalar(value.clone()), vec![1, 1])
                    .map_err(ngrams_error)?
            }
            other => {
                return Err(ngrams_error(format!(
                    "bagOfNgrams: counts must be a numeric matrix, got {__vt_other}",
                    __vt_other = crate::value_text!(other)
                )))
            }
        };
        let lengths = parse_options(args.view(), 2)?;
        return Ok(ParsedArgs {
            lengths: lengths.clone().unwrap_or_else(|| vec![2]),
            source: NgramSource::Unique {
                ngrams: unique_ngrams_from_value(&args[0], count_matrix_dimensions(&counts).1)?,
                counts,
                requested_lengths: lengths,
            },
        });
    }

    let lengths = parse_options(args.view(), 1)?.unwrap_or_else(|| vec![2]);
    Ok(ParsedArgs {
        source: NgramSource::Documents(documents_from_value(&args[0])?),
        lengths,
    })
}

fn is_option_name(value: &Value, expected: &str) -> bool {
    scalar_text(value, "bagOfNgrams")
        .map(|text| text.eq_ignore_ascii_case(expected))
        .unwrap_or(false)
}

fn parse_options(
    args: crate::call::FunctionArgumentView<'_>,
    start: usize,
) -> BuiltinResult<Option<Vec<usize>>> {
    if start >= args.len() {
        return Ok(None);
    }
    if !(args.len() - start).is_multiple_of(2) {
        return Err(ngrams_error(
            "bagOfNgrams: name-value options must appear in pairs",
        ));
    }
    let mut lengths = None;
    let mut idx = start;
    while idx < args.len() {
        let name =
            scalar_text(&args[idx], "bagOfNgrams").map_err(|err| ngrams_error(err.to_string()))?;
        match name.to_ascii_lowercase().as_str() {
            "ngramlengths" => {
                lengths = Some(parse_lengths(&args[idx + 1])?);
            }
            other => {
                return Err(ngrams_error(format!(
                    "bagOfNgrams: unsupported option '{other}'"
                )));
            }
        }
        idx += 2;
    }
    Ok(lengths)
}

fn parse_lengths(value: &Value) -> BuiltinResult<Vec<usize>> {
    let raw = match value {
        Value::Num(n) => vec![NumericScalar::F64(*n)],
        Value::Int(value) => vec![NumericScalar::from(value.clone())],
        Value::Tensor(tensor) if tensor_utils::tensor_element_len(tensor) != 0 => (0..tensor.len())
            .map(|index| {
                tensor
                    .numeric_value_at(index)
                    .expect("tensor storage length matches shape")
            })
            .collect(),
        other => {
            return Err(ngrams_error(format!(
            "bagOfNgrams: NgramLengths must be a positive integer scalar or vector, got {__vt_other}", __vt_other = crate::value_text!(other)
        )))
        }
    };
    let mut lengths = Vec::with_capacity(raw.len());
    let mut seen = HashSet::new();
    for n in raw {
        let Some(len) = positive_length_usize(n) else {
            return Err(ngrams_error(
                "bagOfNgrams: NgramLengths must contain positive integers".to_string(),
            ));
        };
        if seen.insert(len) {
            lengths.push(len);
        }
    }
    Ok(lengths)
}

fn positive_length_usize(value: NumericScalar) -> Option<usize> {
    match value {
        NumericScalar::F64(value) => positive_length_f64(value),
        NumericScalar::F32(value) => positive_length_f64(f64::from(value)),
        value => value
            .into_int_value()?
            .try_to_usize()
            .filter(|value| *value > 0),
    }
}

fn positive_length_f64(value: f64) -> Option<usize> {
    if !value.is_finite() || value <= 0.0 || value.fract() != 0.0 {
        return None;
    }
    if value > usize::MAX as f64 || (usize::BITS == 64 && value == usize::MAX as f64) {
        return None;
    }
    Some(value as usize)
}

fn documents_from_value(value: &Value) -> BuiltinResult<Vec<Vec<String>>> {
    match value {
        Value::Object(object) if object.is_class(TOKENIZED_DOCUMENT_CLASS) => {
            documents_from_object(object, "bagOfNgrams")
        }
        Value::Object(object) => Err(ngrams_error(format!(
            "bagOfNgrams: expected tokenizedDocument object, got {}",
            object.class_name()
        ))),
        other => {
            validate_row_word_vector(other)?;
            Ok(vec![words_from_word_vector(other, "bagOfNgrams")?])
        }
    }
}

fn validate_row_word_vector(value: &Value) -> BuiltinResult<()> {
    match value {
        Value::String(_) | Value::Num(_) => Ok(()),
        Value::StringArray(array) if array.rows <= 1 => Ok(()),
        Value::CharArray(CharArray { rows, .. }) if *rows <= 1 => Ok(()),
        Value::Cell(cell) if cell.rows <= 1 => Ok(()),
        Value::StringArray(array) => Err(ngrams_error(format!(
            "bagOfNgrams: non-tokenized documents input must be a row word vector; got string array with shape {}x{}",
            array.rows, array.cols
        ))),
        Value::CharArray(CharArray { rows, cols, .. }) => Err(ngrams_error(format!(
            "bagOfNgrams: non-tokenized documents input must be a row word vector; got char array with shape {rows}x{cols}"
        ))),
        Value::Cell(cell) => Err(ngrams_error(format!(
            "bagOfNgrams: non-tokenized documents input must be a row word vector; got cell array with shape {}x{}",
            cell.rows, cell.cols
        ))),
        _ => Ok(()),
    }
}

fn bag_from_documents(
    runtime: Option<&crate::context::RuntimeContext>,
    documents: Vec<Vec<String>>,
    lengths: Vec<usize>,
) -> BuiltinResult<Value> {
    let mut ngrams = Vec::new();
    let mut positions: HashMap<Vec<String>, usize> = HashMap::new();
    let rows = documents.len();
    let mut counts = Vec::<f64>::new();

    for (doc_idx, document) in documents.iter().enumerate() {
        for &length in &lengths {
            if length > document.len() {
                continue;
            }
            for start in 0..=document.len() - length {
                let ngram = document[start..start + length].to_vec();
                let col = if let Some(col) = positions.get(&ngram) {
                    *col
                } else {
                    let col = ngrams.len();
                    positions.insert(ngram.clone(), col);
                    ngrams.push(ngram);
                    counts.resize(checked_count_len(rows, ngrams.len(), "bagOfNgrams")?, 0.0);
                    col
                };
                counts[doc_idx + col * rows] += 1.0;
            }
        }
    }

    bag_object(runtime, ngrams, lengths, counts, rows)
}

fn bag_from_unique_ngrams(
    runtime: Option<&crate::context::RuntimeContext>,
    raw_ngrams: Vec<Vec<runmat_value::StringElement>>,
    counts: Tensor,
    requested_lengths: Option<Vec<usize>>,
) -> BuiltinResult<Value> {
    let (count_rows, count_cols) = count_matrix_dimensions(&counts);
    if count_cols != raw_ngrams.len() {
        return Err(ngrams_error(format!(
            "bagOfNgrams: counts columns ({}) must match uniqueNgrams rows ({})",
            count_cols,
            raw_ngrams.len()
        )));
    }
    if (0..counts.len()).any(|index| {
        !is_nonnegative_integer_count(
            counts
                .numeric_value_at(index)
                .expect("tensor storage length matches shape"),
        )
    }) {
        return Err(ngrams_error(
            "bagOfNgrams: counts must be nonnegative integers",
        ));
    }

    let requested = requested_lengths
        .as_ref()
        .map(|lengths| lengths.iter().copied().collect::<HashSet<_>>());
    let mut seen = HashSet::new();
    let mut keep_cols = Vec::new();
    let mut ngrams = Vec::new();
    for (col, ngram) in raw_ngrams.iter().enumerate() {
        if ngram.iter().any(|word| is_missing_string(word)) {
            continue;
        }
        let ngram = ngram
            .iter()
            .filter_map(|word| word.as_str().map(str::to_owned))
            .collect::<Vec<_>>();
        if ngram.is_empty() {
            return Err(ngrams_error(
                "bagOfNgrams: each n-gram must contain at least one word",
            ));
        }
        if requested
            .as_ref()
            .is_some_and(|lengths| !lengths.contains(&ngram.len()))
        {
            continue;
        }
        if !seen.insert(ngram.clone()) {
            return Err(ngrams_error(format!(
                "bagOfNgrams: uniqueNgrams contains duplicate n-gram '{}'",
                ngram.join(" ")
            )));
        }
        keep_cols.push(col);
        ngrams.push(ngram.clone());
    }

    let mut filtered_counts = Vec::with_capacity(checked_count_len(
        count_rows,
        keep_cols.len(),
        "bagOfNgrams",
    )?);
    let values = tensor_utils::tensor_values_f64_cow(&counts);
    for col in keep_cols {
        for row in 0..count_rows {
            filtered_counts.push(values[row + col * count_rows]);
        }
    }
    let lengths = requested_lengths.unwrap_or_else(|| infer_ngram_lengths(&ngrams));
    bag_object(runtime, ngrams, lengths, filtered_counts, count_rows)
}

/// `bagOfNgrams` treats a numeric vector of counts as one document row. This
/// is the matrix projection historically carried by dense tensor metadata,
/// rather than the public vector projection used by general array APIs.
fn count_matrix_dimensions(counts: &Tensor) -> (usize, usize) {
    let shape = counts.shape();
    match shape {
        [] => (0, 0),
        [columns] => (1, *columns),
        [rows, columns, ..] => (*rows, *columns),
    }
}

fn infer_ngram_lengths(ngrams: &[Vec<String>]) -> Vec<usize> {
    let mut lengths = Vec::new();
    let mut seen = HashSet::new();
    for ngram in ngrams {
        if seen.insert(ngram.len()) {
            lengths.push(ngram.len());
        }
    }
    if lengths.is_empty() {
        lengths.push(2);
    }
    lengths
}

fn unique_ngrams_from_value(
    value: &Value,
    expected_rows: usize,
) -> BuiltinResult<Vec<Vec<runmat_value::StringElement>>> {
    match value {
        Value::StringArray(array) => {
            if array.rows != expected_rows {
                return Err(ngrams_error(format!(
                    "bagOfNgrams: uniqueNgrams rows ({}) must match counts columns ({expected_rows})",
                    array.rows
                )));
            }
            let mut out = Vec::with_capacity(array.rows);
            for row in 0..array.rows {
                let mut ngram = Vec::new();
                let mut row_has_missing = false;
                for col in 0..array.cols {
                    let word = array.data()[row + col * array.rows].clone();
                    if is_missing_string(&word) {
                        row_has_missing = true;
                        break;
                    }
                    if word.as_str().is_some_and(|word| !word.is_empty()) {
                        ngram.push(word);
                    }
                }
                if row_has_missing {
                    out.push(vec![runmat_value::StringElement::Missing]);
                } else {
                    out.push(ngram);
                }
            }
            Ok(out)
        }
        Value::Cell(cell) => {
            if cell.rows != expected_rows {
                return Err(ngrams_error(format!(
                    "bagOfNgrams: uniqueNgrams rows ({}) must match counts columns ({expected_rows})",
                    cell.rows
                )));
            }
            let mut out = Vec::with_capacity(cell.rows);
            for row in 0..cell.rows {
                let mut ngram = Vec::new();
                let mut row_has_missing = false;
                for col in 0..cell.cols {
                    let idx = row + col * cell.rows;
                    let word = match &cell.data()[idx] {
                        Value::String(text) => text.clone(),
                        Value::StringArray(array) if array.data().len() == 1 => {
                            array.data()[0].clone()
                        }
                        value => scalar_text(value, "bagOfNgrams")
                            .map(runmat_value::StringElement::text)
                            .map_err(|err| ngrams_error(err.to_string()))?,
                    };
                    if is_missing_string(&word) {
                        row_has_missing = true;
                        break;
                    }
                    if word.as_str().is_some_and(|word| !word.is_empty()) {
                        ngram.push(word);
                    }
                }
                if row_has_missing {
                    out.push(vec![runmat_value::StringElement::Missing]);
                } else {
                    out.push(ngram);
                }
            }
            Ok(out)
        }
        other => {
            let words = words_from_word_vector_preserving_missing(other, "bagOfNgrams")?;
            if expected_rows != 1 {
                return Err(ngrams_error(format!(
                    "bagOfNgrams: uniqueNgrams rows (1) must match counts columns ({expected_rows})"
                )));
            }
            Ok(vec![words
                .into_iter()
                .filter(|word| word.as_str().is_none_or(|word| !word.is_empty()))
                .collect()])
        }
    }
}

fn bag_object(
    runtime: Option<&crate::context::RuntimeContext>,
    ngrams: Vec<Vec<String>>,
    lengths: Vec<usize>,
    counts: Vec<f64>,
    rows: usize,
) -> BuiltinResult<Value> {
    ensure_bag_of_ngrams_class_registered();
    let cols = ngrams.len();
    let expected = checked_count_len(rows, cols, "bagOfNgrams")?;
    if counts.len() != expected {
        return Err(ngrams_error(format!(
            "bagOfNgrams: count storage has {} values but expected {} for a {}x{} model",
            counts.len(),
            expected,
            rows,
            cols
        )));
    }
    let max_len = ngrams.iter().map(Vec::len).max().unwrap_or(0);
    let fields = [
        ("Ngrams", Value::StringArray(ngram_array(&ngrams, max_len)?)),
        (
            "Counts",
            Value::Tensor(Tensor::new(counts, vec![rows, cols]).map_err(|err| ngrams_error(err))?),
        ),
        (
            "NgramLengths",
            Value::Tensor(
                Tensor::new(
                    lengths.iter().map(|length| *length as f64).collect(),
                    vec![1, lengths.len()],
                )
                .map_err(|err| ngrams_error(err))?,
            ),
        ),
        ("Vocabulary", Value::StringArray(vocabulary_array(&ngrams)?)),
        ("NumNgrams", Value::Num(cols as f64)),
        ("NumDocuments", Value::Num(rows as f64)),
    ];
    let object = crate::execution::object::construct_object_from_borrowed_fields(
        runtime,
        BAG_OF_NGRAMS_CLASS.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
    )?;
    Ok(object.into_value_and_lease().0)
}

pub(in crate::builtins::strings::text_analytics) fn ngrams_from_bag(
    object: &ObjectInstance,
    fn_name: &str,
) -> BuiltinResult<Vec<Vec<String>>> {
    match object.properties().get("Ngrams") {
        Some(Value::StringArray(array)) => {
            let mut ngrams = Vec::with_capacity(array.rows);
            let mut seen = HashSet::new();
            for row in 0..array.rows {
                let mut ngram = Vec::new();
                for col in 0..array.cols {
                    let word = &array.data()[row + col * array.rows];
                    if let Some(word) = word.as_str().filter(|word| !word.is_empty()) {
                        ngram.push(word.to_owned());
                    }
                }
                if ngram.is_empty() {
                    return Err(ngrams_error(format!(
                        "{fn_name}: bagOfNgrams object contains an empty n-gram"
                    )));
                }
                if !seen.insert(ngram.clone()) {
                    return Err(ngrams_error(format!(
                        "{fn_name}: bagOfNgrams object contains duplicate n-gram '{}'",
                        ngram.join(" ")
                    )));
                }
                ngrams.push(ngram);
            }
            Ok(ngrams)
        }
        Some(other) => Err(ngrams_error(format!(
            "{fn_name}: bagOfNgrams Ngrams property must be a string array, got {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
        None => Err(ngrams_error(format!(
            "{fn_name}: bagOfNgrams object missing Ngrams property"
        ))),
    }
}

fn ngram_array(ngrams: &[Vec<String>], max_len: usize) -> BuiltinResult<StringArray> {
    let rows = ngrams.len();
    let mut data = Vec::with_capacity(rows * max_len);
    for col in 0..max_len {
        for ngram in ngrams {
            data.push(ngram.get(col).cloned().unwrap_or_default());
        }
    }
    StringArray::new(data, vec![rows, max_len]).map_err(|err| ngrams_error(err))
}

fn vocabulary_array(ngrams: &[Vec<String>]) -> BuiltinResult<StringArray> {
    let mut seen = HashSet::new();
    let mut words = Vec::new();
    for word in ngrams.iter().flatten() {
        if seen.insert(word.clone()) {
            words.push(word.clone());
        }
    }
    StringArray::new(words.clone(), vec![1, words.len()]).map_err(|err| ngrams_error(err))
}

#[cfg(test)]
mod tests;
