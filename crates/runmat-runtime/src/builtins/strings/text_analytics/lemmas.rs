//! Lemma detail helpers for Text Analytics tokenized documents.

use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, ObjectInstance, StringArray, Value};

use crate::builtins::strings::common::{scalar_text_input, text_input_admission};
use crate::builtins::strings::text_analytics::documents::{
    document_token_type_with_options, documents_from_object, options_from_document_object,
    replace_document_properties, text_analytics_error, tokenized_document_language,
    DocumentTokenType, TOKENIZED_DOCUMENT_CLASS,
};
use crate::builtins::strings::text_analytics::normalize::english_lemma;
use crate::{gather_if_needed_async, BuiltinResult};

pub(in crate::builtins::strings::text_analytics) const LEMMA_DETAILS_PROPERTY: &str =
    "LemmaDetails";

#[runtime_builtin(
    name = "addLemmaDetails",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::text_analytics::lemmas",
    context = true
)]
async fn add_lemma_details_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let gathered = gather_args(args, runtime.as_ref()).await?;
    let (documents, options) = parse_args(runtime.as_ref(), gathered.view())?;
    let mut object = tokenized_document_object(documents)?;
    let documents = documents_from_object(&object, "addLemmaDetails")?;
    let stored = lemma_details_from_object(&object, "addLemmaDetails")?;
    let language = LemmaLanguage::from_document(&tokenized_document_language(&object))?;
    let document_options = options_from_document_object(&object);
    let lemmas = if options.discard_known_values {
        lemma_details_cell(&documents, language, &document_options)?
    } else {
        lemma_details_cell_preserving_known(
            &documents,
            stored.as_deref(),
            language,
            &document_options,
        )?
    };
    let updates = [(LEMMA_DETAILS_PROPERTY, lemmas)];
    replace_document_properties(
        runtime.as_ref(),
        &mut object,
        updates.iter().map(|(name, value)| (*name, value)),
        "addLemmaDetails",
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
                "addLemmaDetails",
                format!("addLemmaDetails: failed to gather input: {err}"),
            )
        })
    })
    .await
}

#[derive(Clone, Copy, Debug, Default)]
struct AddLemmaOptions {
    discard_known_values: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LemmaLanguage {
    English,
    Japanese,
    Korean,
}

impl LemmaLanguage {
    fn from_document(language: &str) -> BuiltinResult<Self> {
        match language.trim().to_ascii_lowercase().as_str() {
            "en" => Ok(Self::English),
            "ja" => Ok(Self::Japanese),
            "ko" => Ok(Self::Korean),
            "de" => Err(text_analytics_error(
                "addLemmaDetails",
                "addLemmaDetails: German lemmatization is not supported by MATLAB addLemmaDetails; use normalizeWords with Style='lemma' for RunMat's German identity fallback",
            )),
            other => Err(text_analytics_error(
                "addLemmaDetails",
                format!("addLemmaDetails: unsupported document language '{other}'"),
            )),
        }
    }
}

fn parse_args(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<(Value, AddLemmaOptions)> {
    if args.is_empty() {
        return Err(text_analytics_error(
            "addLemmaDetails",
            "addLemmaDetails: expected tokenizedDocument input",
        ));
    }
    if !(args.len() - 1).is_multiple_of(2) {
        return Err(text_analytics_error(
            "addLemmaDetails",
            "addLemmaDetails: name-value options must appear in pairs",
        ));
    }
    let mut options = AddLemmaOptions::default();
    let mut idx = 1usize;
    while idx < args.len() {
        let name = scalar_text_input(&args[idx], runtime, |runtime, cause| {
            text_input_admission("addLemmaDetails", runtime, cause)
        })?
        .ok_or_else(|| {
            text_analytics_error("addLemmaDetails", "addLemmaDetails: expected text option")
        })?;
        if name.as_str().eq_ignore_ascii_case("DiscardKnownValues") {
            options.discard_known_values = logical_scalar(&args[idx + 1])?;
        } else {
            return Err(text_analytics_error(
                "addLemmaDetails",
                format!("addLemmaDetails: unsupported option '{}'", name.as_str()),
            ));
        }
        idx += 2;
    }
    Ok((args[0].clone(), options))
}

fn tokenized_document_object(value: Value) -> BuiltinResult<ObjectInstance> {
    match value {
        Value::Object(object) if object.is_class(TOKENIZED_DOCUMENT_CLASS) => Ok(object),
        Value::Object(object) => Err(text_analytics_error(
            "addLemmaDetails",
            format!(
                "addLemmaDetails: expected tokenizedDocument object, got {}",
                object.class_name()
            ),
        )),
        other => Err(text_analytics_error(
            "addLemmaDetails",
            format!(
                "addLemmaDetails: expected tokenizedDocument object, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn lemma_details_cell(
    documents: &[Vec<String>],
    language: LemmaLanguage,
    options: &crate::builtins::strings::text_analytics::documents::DocumentOptions,
) -> BuiltinResult<Value> {
    let values = documents
        .iter()
        .map(|doc| {
            let lemmas = doc
                .iter()
                .map(|token| lemma_for_token(token, language, options))
                .collect::<Vec<_>>();
            StringArray::new(lemmas, vec![1, doc.len()])
                .map(Value::StringArray)
                .map_err(|err| text_analytics_error("addLemmaDetails", err))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    Ok(Value::Cell(
        CellArray::new(values, documents.len(), 1)
            .map_err(|err| text_analytics_error("addLemmaDetails", err))?,
    ))
}

fn lemma_details_cell_preserving_known(
    documents: &[Vec<String>],
    stored: Option<&[Vec<runmat_value::StringElement>]>,
    language: LemmaLanguage,
    options: &crate::builtins::strings::text_analytics::documents::DocumentOptions,
) -> BuiltinResult<Value> {
    let values = documents
        .iter()
        .enumerate()
        .map(|(doc_idx, doc)| {
            let lemmas = doc
                .iter()
                .enumerate()
                .map(|(token_idx, token)| {
                    stored
                        .and_then(|lemmas| lemmas.get(doc_idx))
                        .and_then(|lemmas| lemmas.get(token_idx))
                        .and_then(|lemma| lemma.as_str())
                        .filter(|lemma| is_known_lemma(lemma))
                        .map(str::to_owned)
                        .unwrap_or_else(|| lemma_for_token(token, language, options))
                })
                .collect::<Vec<_>>();
            StringArray::new(lemmas, vec![1, doc.len()])
                .map(Value::StringArray)
                .map_err(|err| text_analytics_error("addLemmaDetails", err))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    Ok(Value::Cell(
        CellArray::new(values, documents.len(), 1)
            .map_err(|err| text_analytics_error("addLemmaDetails", err))?,
    ))
}

fn lemma_for_token(
    token: &str,
    language: LemmaLanguage,
    options: &crate::builtins::strings::text_analytics::documents::DocumentOptions,
) -> String {
    let token_type = document_token_type_with_options(token, options);
    if !matches!(token_type, DocumentTokenType::Letters) {
        return token.to_string();
    }
    match language {
        LemmaLanguage::English => english_lemma(&token.to_ascii_lowercase()),
        LemmaLanguage::Japanese | LemmaLanguage::Korean => token.to_string(),
    }
}

fn is_known_lemma(value: &str) -> bool {
    let trimmed = value.trim();
    !trimmed.is_empty()
}

pub(in crate::builtins::strings::text_analytics) fn lemma_details_from_object(
    object: &ObjectInstance,
    fn_name: &str,
) -> BuiltinResult<Option<Vec<Vec<runmat_value::StringElement>>>> {
    let Some(value) = object.properties().get(LEMMA_DETAILS_PROPERTY) else {
        return Ok(None);
    };
    let Value::Cell(cell) = value else {
        return Err(text_analytics_error(
            fn_name,
            format!("{fn_name}: tokenizedDocument object has invalid LemmaDetails property"),
        ));
    };
    if cell.cols != 1 {
        return Err(text_analytics_error(
            fn_name,
            format!("{fn_name}: tokenizedDocument object has invalid LemmaDetails shape"),
        ));
    }
    let mut out = Vec::with_capacity(cell.data().len());
    for item in cell.data() {
        let Value::StringArray(array) = item else {
            return Err(text_analytics_error(
                fn_name,
                format!("{fn_name}: tokenizedDocument object has invalid LemmaDetails entry"),
            ));
        };
        if array.rows != 1 {
            return Err(text_analytics_error(
                fn_name,
                format!("{fn_name}: tokenizedDocument object has invalid LemmaDetails entry shape"),
            ));
        }
        out.push(array.data().to_vec());
    }
    Ok(Some(out))
}

fn logical_scalar(value: &Value) -> BuiltinResult<bool> {
    match value {
        Value::Bool(value) => Ok(*value),
        Value::LogicalArray(array) if array.data.len() == 1 => Ok(array.data[0] != 0),
        other => Err(text_analytics_error(
            "addLemmaDetails",
            format!(
                "addLemmaDetails: logical scalar option must be a logical true or false, got {__vt_other}", __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

#[cfg(test)]
mod tests;
