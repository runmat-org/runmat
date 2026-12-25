//! Dependency-detail helpers for Text Analytics tokenized documents.

use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, ObjectInstance, StringArray, Tensor, Value};

use crate::builtins::common::tensor as tensor_utils;
use crate::builtins::strings::text_analytics::details::add_sentence_details_to_object;
use crate::builtins::strings::text_analytics::documents::{
    document_token_type_with_options, documents_from_object, options_from_document_object,
    replace_document_properties, text_analytics_error, tokenized_document_language,
    DocumentTokenType, TOKENIZED_DOCUMENT_CLASS,
};
use crate::builtins::strings::text_analytics::pos::{part_of_speech_for_token, PosLanguage};
use crate::{gather_if_needed_async, BuiltinResult};

pub(in crate::builtins::strings::text_analytics) const HEAD_DETAILS_PROPERTY: &str = "HeadDetails";
pub(in crate::builtins::strings::text_analytics) const DEPENDENCY_DETAILS_PROPERTY: &str =
    "DependencyDetails";

fn dependency_row_vector(tensor: &Tensor) -> bool {
    match tensor.shape() {
        [] => false,
        [_] => true,
        [rows, ..] => *rows == 1,
    }
}

#[runtime_builtin(
    name = "addDependencyDetails",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::text_analytics::dependencies",
    context = true
)]
async fn add_dependency_details_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let gathered = gather_args(args, runtime.as_ref()).await?;
    let documents = parse_args(gathered.view())?;
    let mut object = tokenized_document_object(documents)?;
    let language = PosLanguage::from_document_for(
        &tokenized_document_language(&object),
        "addDependencyDetails",
    )?;

    if !object.properties().contains_key("SentenceNumbers") {
        object = add_sentence_details_for_dependencies(runtime.as_ref(), object).await?;
    }

    let documents = documents_from_object(&object, "addDependencyDetails")?;
    let sentence_numbers = sentence_numbers_from_object(&object, "addDependencyDetails")?;
    let document_options = options_from_document_object(&object);
    let (heads, dependencies) = dependency_details_for_documents(
        &documents,
        sentence_numbers.as_deref(),
        language,
        &document_options,
    )?;
    let updates = [
        (HEAD_DETAILS_PROPERTY, heads),
        (DEPENDENCY_DETAILS_PROPERTY, dependencies),
    ];
    replace_document_properties(
        runtime.as_ref(),
        &mut object,
        updates.iter().map(|(name, value)| (*name, value)),
        "addDependencyDetails",
    )?;
    Ok(Value::Object(object))
}

async fn gather_args(
    args: crate::call::BuiltinArguments,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<crate::call::BuiltinArguments> {
    if !args.iter().any(crate::dispatcher::value_contains_gpu) {
        return Ok(args);
    }
    args.try_map_preserving_roots_async(args.len(), runtime, async |index| {
        gather_if_needed_async(&args[index]).await.map_err(|err| {
            text_analytics_error(
                "addDependencyDetails",
                format!("addDependencyDetails: failed to gather input: {err}"),
            )
        })
    })
    .await
}

fn parse_args(args: crate::call::FunctionArgumentView<'_>) -> BuiltinResult<Value> {
    if args.is_empty() {
        return Err(text_analytics_error(
            "addDependencyDetails",
            "addDependencyDetails: expected tokenizedDocument input",
        ));
    }
    if args.len() != 1 {
        return Err(text_analytics_error(
            "addDependencyDetails",
            "addDependencyDetails: name-value options are not supported",
        ));
    }
    Ok(args[0].clone())
}

fn tokenized_document_object(value: Value) -> BuiltinResult<ObjectInstance> {
    match value {
        Value::Object(object) if object.is_class(TOKENIZED_DOCUMENT_CLASS) => Ok(object),
        Value::Object(object) => Err(text_analytics_error(
            "addDependencyDetails",
            format!(
                "addDependencyDetails: expected tokenizedDocument object, got {}",
                object.class_name()
            ),
        )),
        other => Err(text_analytics_error(
            "addDependencyDetails",
            format!(
                "addDependencyDetails: expected tokenizedDocument object, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

async fn add_sentence_details_for_dependencies(
    runtime: Option<&crate::context::RuntimeContext>,
    object: ObjectInstance,
) -> BuiltinResult<ObjectInstance> {
    add_sentence_details_to_object(runtime, object, None)
}

fn dependency_details_for_documents(
    documents: &[Vec<String>],
    sentence_numbers: Option<&[Vec<f64>]>,
    language: PosLanguage,
    options: &crate::builtins::strings::text_analytics::documents::DocumentOptions,
) -> BuiltinResult<(Value, Value)> {
    let mut head_cells = Vec::with_capacity(documents.len());
    let mut dependency_cells = Vec::with_capacity(documents.len());
    if let Some(numbers) = sentence_numbers {
        validate_sentence_numbers(documents, numbers)?;
    }
    for (doc_idx, doc) in documents.iter().enumerate() {
        let default_numbers;
        let numbers = if let Some(numbers) = sentence_numbers.and_then(|all| all.get(doc_idx)) {
            numbers.as_slice()
        } else {
            default_numbers = vec![1.0; doc.len()];
            default_numbers.as_slice()
        };
        let (heads, dependencies) =
            dependency_details_for_document(doc, numbers, language, options);
        head_cells.push(Value::Tensor(
            Tensor::new(heads, vec![1, doc.len()])
                .map_err(|err| text_analytics_error("addDependencyDetails", err))?,
        ));
        dependency_cells.push(Value::StringArray(
            StringArray::new(dependencies, vec![1, doc.len()])
                .map_err(|err| text_analytics_error("addDependencyDetails", err))?,
        ));
    }
    Ok((
        Value::Cell(
            CellArray::new(head_cells, documents.len(), 1)
                .map_err(|err| text_analytics_error("addDependencyDetails", err))?,
        ),
        Value::Cell(
            CellArray::new(dependency_cells, documents.len(), 1)
                .map_err(|err| text_analytics_error("addDependencyDetails", err))?,
        ),
    ))
}

fn validate_sentence_numbers(documents: &[Vec<String>], numbers: &[Vec<f64>]) -> BuiltinResult<()> {
    if numbers.len() != documents.len() {
        return Err(text_analytics_error(
            "addDependencyDetails",
            format!(
                "addDependencyDetails: SentenceNumbers has {} documents but Documents has {}",
                numbers.len(),
                documents.len()
            ),
        ));
    }
    for (idx, (doc_numbers, doc)) in numbers.iter().zip(documents).enumerate() {
        if doc_numbers.len() != doc.len() {
            return Err(text_analytics_error(
                "addDependencyDetails",
                format!(
                    "addDependencyDetails: SentenceNumbers entry {} has {} values but document has {} tokens",
                    idx + 1,
                    doc_numbers.len(),
                    doc.len()
                ),
            ));
        }
        if doc_numbers
            .iter()
            .any(|value| !value.is_finite() || *value < 1.0 || value.fract() != 0.0)
        {
            return Err(text_analytics_error(
                "addDependencyDetails",
                format!(
                    "addDependencyDetails: SentenceNumbers entry {} contains invalid sentence numbers",
                    idx + 1
                ),
            ));
        }
    }
    Ok(())
}

fn dependency_details_for_document(
    doc: &[String],
    sentence_numbers: &[f64],
    language: PosLanguage,
    options: &crate::builtins::strings::text_analytics::documents::DocumentOptions,
) -> (Vec<f64>, Vec<String>) {
    let mut heads = vec![0.0; doc.len()];
    let mut dependencies = vec!["dep".to_string(); doc.len()];
    let mut start = 0usize;
    while start < doc.len() {
        let sentence = sentence_numbers.get(start).copied().unwrap_or(1.0);
        let mut end = start + 1;
        while end < doc.len() && sentence_numbers.get(end).copied().unwrap_or(1.0) == sentence {
            end += 1;
        }
        fill_sentence_dependencies(
            doc,
            start..end,
            language,
            options,
            &mut heads,
            &mut dependencies,
        );
        start = end;
    }
    (heads, dependencies)
}

fn fill_sentence_dependencies(
    doc: &[String],
    range: std::ops::Range<usize>,
    language: PosLanguage,
    options: &crate::builtins::strings::text_analytics::documents::DocumentOptions,
    heads: &mut [f64],
    dependencies: &mut [String],
) {
    if range.is_empty() {
        return;
    }
    let root = sentence_root(doc, range.clone(), language, options);
    for idx in range.clone() {
        if idx == root {
            heads[idx] = 0.0;
            dependencies[idx] = "root".to_string();
            continue;
        }
        let tag = part_of_speech_for_token(&doc[idx], language, options);
        let (head, dependency) = dependency_for_token(doc, range.clone(), idx, root, tag, options);
        heads[idx] = (head + 1) as f64;
        dependencies[idx] = dependency.to_string();
    }
}

fn sentence_root(
    doc: &[String],
    range: std::ops::Range<usize>,
    language: PosLanguage,
    options: &crate::builtins::strings::text_analytics::documents::DocumentOptions,
) -> usize {
    for preferred in ["verb", "auxiliary-verb"] {
        if let Some(idx) = range
            .clone()
            .find(|idx| part_of_speech_for_token(&doc[*idx], language, options) == preferred)
        {
            return idx;
        }
    }
    range
        .clone()
        .find(|idx| {
            document_token_type_with_options(&doc[*idx], options) != DocumentTokenType::Punctuation
        })
        .unwrap_or(range.start)
}

fn dependency_for_token(
    doc: &[String],
    range: std::ops::Range<usize>,
    idx: usize,
    root: usize,
    tag: &str,
    options: &crate::builtins::strings::text_analytics::documents::DocumentOptions,
) -> (usize, &'static str) {
    match tag {
        "punctuation" => (root, "punct"),
        "determiner" => (
            nearest_content_to_right(doc, idx, range.clone(), options).unwrap_or(root),
            "det",
        ),
        "adjective" => (
            nearest_content_to_right(doc, idx, range.clone(), options).unwrap_or(root),
            "amod",
        ),
        "numeral" => (
            nearest_content_to_right(doc, idx, range.clone(), options).unwrap_or(root),
            "nummod",
        ),
        "adverb" => (root, "advmod"),
        "coord-conjunction" => (
            nearest_content_to_left(doc, idx, range.clone(), options).unwrap_or(root),
            "cc",
        ),
        "subord-conjunction" => (root, "mark"),
        "adposition" | "particle" => (
            nearest_content_to_right(doc, idx, range.clone(), options).unwrap_or(root),
            "case",
        ),
        "auxiliary-verb" => (root, "aux"),
        "pronoun" | "noun" => {
            if idx < root {
                (root, "nsubj")
            } else if has_near_left_adposition(doc, idx, range, options) {
                (root, "obl")
            } else {
                (root, "obj")
            }
        }
        _ => (root, "dep"),
    }
}

fn nearest_content_to_right(
    doc: &[String],
    idx: usize,
    range: std::ops::Range<usize>,
    options: &crate::builtins::strings::text_analytics::documents::DocumentOptions,
) -> Option<usize> {
    ((idx + 1)..range.end).find(|candidate| is_content_token(&doc[*candidate], options))
}

fn nearest_content_to_left(
    doc: &[String],
    idx: usize,
    range: std::ops::Range<usize>,
    options: &crate::builtins::strings::text_analytics::documents::DocumentOptions,
) -> Option<usize> {
    (range.start..idx)
        .rev()
        .find(|candidate| is_content_token(&doc[*candidate], options))
}

fn has_near_left_adposition(
    doc: &[String],
    idx: usize,
    range: std::ops::Range<usize>,
    options: &crate::builtins::strings::text_analytics::documents::DocumentOptions,
) -> bool {
    let start = idx.saturating_sub(3).max(range.start);
    (start..idx).any(|candidate| {
        let lower = doc[candidate].to_ascii_lowercase();
        matches!(
            lower.as_str(),
            "in" | "on" | "at" | "by" | "from" | "with" | "under" | "over" | "to" | "of"
        ) && is_content_token(&doc[idx], options)
    })
}

fn is_content_token(
    token: &str,
    options: &crate::builtins::strings::text_analytics::documents::DocumentOptions,
) -> bool {
    !matches!(
        document_token_type_with_options(token, options),
        DocumentTokenType::Punctuation
            | DocumentTokenType::WebAddress
            | DocumentTokenType::EmailAddress
            | DocumentTokenType::Hashtag
            | DocumentTokenType::AtMention
            | DocumentTokenType::Emoticon
            | DocumentTokenType::Emoji
            | DocumentTokenType::Other
    )
}

pub(in crate::builtins::strings::text_analytics) fn dependency_heads_from_object(
    object: &ObjectInstance,
    fn_name: &str,
) -> BuiltinResult<Option<Vec<Vec<f64>>>> {
    let Some(value) = object.properties().get(HEAD_DETAILS_PROPERTY) else {
        return Ok(None);
    };
    let Value::Cell(cell) = value else {
        return Err(text_analytics_error(
            fn_name,
            format!("{fn_name}: tokenizedDocument object has invalid HeadDetails property"),
        ));
    };
    if cell.cols != 1 {
        return Err(text_analytics_error(
            fn_name,
            format!("{fn_name}: tokenizedDocument object has invalid HeadDetails shape"),
        ));
    }
    let mut out = Vec::with_capacity(cell.data().len());
    for item in cell.data() {
        let Value::Tensor(tensor) = item else {
            return Err(text_analytics_error(
                fn_name,
                format!("{fn_name}: tokenizedDocument object has invalid HeadDetails entry"),
            ));
        };
        if !dependency_row_vector(tensor) {
            return Err(text_analytics_error(
                fn_name,
                format!("{fn_name}: tokenizedDocument object has invalid HeadDetails entry shape"),
            ));
        }
        out.push(tensor_utils::tensor_values_f64(tensor));
    }
    Ok(Some(out))
}

pub(in crate::builtins::strings::text_analytics) fn dependency_details_from_object(
    object: &ObjectInstance,
    fn_name: &str,
) -> BuiltinResult<Option<Vec<Vec<runmat_value::StringElement>>>> {
    let Some(value) = object.properties().get(DEPENDENCY_DETAILS_PROPERTY) else {
        return Ok(None);
    };
    let Value::Cell(cell) = value else {
        return Err(text_analytics_error(
            fn_name,
            format!("{fn_name}: tokenizedDocument object has invalid DependencyDetails property"),
        ));
    };
    if cell.cols != 1 {
        return Err(text_analytics_error(
            fn_name,
            format!("{fn_name}: tokenizedDocument object has invalid DependencyDetails shape"),
        ));
    }
    let mut out = Vec::with_capacity(cell.data().len());
    for item in cell.data() {
        let Value::StringArray(array) = item else {
            return Err(text_analytics_error(
                fn_name,
                format!("{fn_name}: tokenizedDocument object has invalid DependencyDetails entry"),
            ));
        };
        if array.rows != 1 {
            return Err(text_analytics_error(
                fn_name,
                format!(
                    "{fn_name}: tokenizedDocument object has invalid DependencyDetails entry shape"
                ),
            ));
        }
        out.push(array.data().to_vec());
    }
    Ok(Some(out))
}

fn sentence_numbers_from_object(
    object: &ObjectInstance,
    fn_name: &str,
) -> BuiltinResult<Option<Vec<Vec<f64>>>> {
    let Some(value) = object.properties().get("SentenceNumbers") else {
        return Ok(None);
    };
    let Value::Cell(cell) = value else {
        return Err(text_analytics_error(
            fn_name,
            format!("{fn_name}: tokenizedDocument object has invalid SentenceNumbers property"),
        ));
    };
    if cell.cols != 1 {
        return Err(text_analytics_error(
            fn_name,
            format!("{fn_name}: tokenizedDocument object has invalid SentenceNumbers shape"),
        ));
    }
    let mut out = Vec::with_capacity(cell.data().len());
    for item in cell.data() {
        let Value::Tensor(tensor) = item else {
            return Err(text_analytics_error(
                fn_name,
                format!("{fn_name}: tokenizedDocument object has invalid SentenceNumbers entry"),
            ));
        };
        if !dependency_row_vector(tensor) {
            return Err(text_analytics_error(
                fn_name,
                format!(
                    "{fn_name}: tokenizedDocument object has invalid SentenceNumbers entry shape"
                ),
            ));
        }
        out.push(tensor_utils::tensor_values_f64(tensor));
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests;
