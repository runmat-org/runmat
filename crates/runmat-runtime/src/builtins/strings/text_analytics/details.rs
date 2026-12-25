//! Token-detail table helpers for Text Analytics tokenized documents.

use std::collections::{HashMap, HashSet};

use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, ObjectInstance, StringArray, Tensor, Value};

use crate::builtins::common::tensor as tensor_utils;
use crate::builtins::strings::common::{scalar_text_input, text_input_admission};
use crate::builtins::strings::text_analytics::dependencies::{
    dependency_details_from_object, dependency_heads_from_object,
};
use crate::builtins::strings::text_analytics::documents::{
    document_token_type_with_options, documents_from_object, options_from_document_object,
    parse_top_level_domains, replace_document_properties, text_analytics_error,
    tokenized_document_language, top_level_domains_value, words_from_word_vector,
    TOKENIZED_DOCUMENT_CLASS,
};
use crate::builtins::strings::text_analytics::entities::entity_details_from_object;
use crate::builtins::strings::text_analytics::lemmas::lemma_details_from_object;
use crate::builtins::strings::text_analytics::pos::part_of_speech_details_from_object;
use crate::builtins::strings::text_analytics::stopwords::{
    stop_words_for_language, StopWordsLanguage,
};
use crate::builtins::table::{categorical_labels, table_from_columns, table_variables};
use crate::{gather_if_needed_async, BuiltinResult};

const TYPE_DETAILS_PROPERTY: &str = "TypeDetails";
const SENTENCE_NUMBERS_PROPERTY: &str = "SentenceNumbers";

#[runtime_builtin(
    name = "tokenDetails",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::text_analytics::details"
)]
pub(in crate::builtins::strings::text_analytics) async fn token_details_builtin(
    documents: Value,
) -> BuiltinResult<Value> {
    if direct_numeric_or_resident_input(&documents) {
        return Err(text_analytics_error(
            "tokenDetails",
            "tokenDetails: expected a tokenizedDocument object",
        ));
    }
    let documents = gather_if_needed_async(&documents)
        .await
        .map_err(|err| text_analytics_error("tokenDetails", format!("tokenDetails: {err}")))?;
    let object = tokenized_document_object(documents, "tokenDetails")?;
    token_details_table(&object)
}

fn direct_numeric_or_resident_input(value: &Value) -> bool {
    matches!(
        value,
        Value::Num(_)
            | Value::Int(_)
            | Value::Tensor(_)
            | Value::Complex(_, _)
            | Value::ComplexTensor(_)
            | Value::LogicalArray(_)
            | Value::Bool(_)
            | Value::SparseTensor(_)
            | Value::GpuTensor(_)
    )
}

#[runtime_builtin(
    name = "addTypeDetails",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::text_analytics::details",
    context = true
)]
async fn add_type_details_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let gathered = gather_args(&args, runtime.as_ref(), "addTypeDetails").await?;
    let (documents, options) = parse_add_type_details_args(runtime.as_ref(), gathered.view())?;
    let mut object = tokenized_document_object(documents, "addTypeDetails")?;
    let mut document_options = options_from_document_object(&object);
    if let Some(top_level_domains) = options.top_level_domains {
        document_options.top_level_domains = top_level_domains;
        document_options.top_level_domains_custom = true;
        let domains =
            top_level_domains_value(&document_options.top_level_domains, "addTypeDetails")?;
        let custom = Value::Bool(true);
        let updates = [
            ("TopLevelDomains", domains),
            ("TopLevelDomainsCustom", custom),
        ];
        replace_document_properties(
            runtime.as_ref(),
            &mut object,
            updates.iter().map(|(name, value)| (*name, value)),
            "addTypeDetails",
        )?;
    }
    let documents = documents_from_object(&object, "addTypeDetails")?;
    let type_details = if options.discard_known_values {
        type_details_cell(&documents, &document_options)?
    } else {
        let stored_types = type_details_from_object(&object, "addTypeDetails")?;
        type_details_cell_preserving_known(&documents, stored_types.as_deref(), &document_options)?
    };
    let updates = [(TYPE_DETAILS_PROPERTY, type_details)];
    replace_document_properties(
        runtime.as_ref(),
        &mut object,
        updates.iter().map(|(name, value)| (*name, value)),
        "addTypeDetails",
    )?;
    Ok(Value::Object(object))
}

#[runtime_builtin(
    name = "addSentenceDetails",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::text_analytics::details",
    context = true
)]
pub(in crate::builtins::strings::text_analytics) async fn add_sentence_details_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let gathered = gather_args(&args, runtime.as_ref(), "addSentenceDetails").await?;
    let (documents, options) = parse_add_sentence_details_args(runtime.as_ref(), gathered.view())?;
    let object = tokenized_document_object(documents, "addSentenceDetails")?;
    apply_sentence_details(runtime.as_ref(), object, &options).map(Value::Object)
}

pub(in crate::builtins::strings::text_analytics) fn add_sentence_details_to_object(
    runtime: Option<&crate::context::RuntimeContext>,
    object: ObjectInstance,
    abbreviations: Option<&Value>,
) -> BuiltinResult<ObjectInstance> {
    let mut options = AddSentenceDetailsOptions::default();
    if let Some(abbreviations) = abbreviations {
        options.abbreviations = parse_abbreviations(abbreviations)?;
    }
    apply_sentence_details(runtime, object, &options)
}

fn apply_sentence_details(
    runtime: Option<&crate::context::RuntimeContext>,
    mut object: ObjectInstance,
    options: &AddSentenceDetailsOptions,
) -> BuiltinResult<ObjectInstance> {
    let documents = documents_from_object(&object, "addSentenceDetails")?;
    let sentence_numbers = if options.discard_known_values {
        sentence_numbers_cell(&documents, options)?
    } else {
        let stored = sentence_numbers_from_object(&object, "addSentenceDetails")?;
        sentence_numbers_cell_preserving_known(&documents, stored.as_deref(), options)?
    };
    let updates = [(SENTENCE_NUMBERS_PROPERTY, sentence_numbers)];
    replace_document_properties(
        runtime,
        &mut object,
        updates.iter().map(|(name, value)| (*name, value)),
        "addSentenceDetails",
    )?;
    Ok(object)
}

async fn gather_args(
    args: &crate::call::BuiltinArguments,
    runtime: Option<&crate::context::RuntimeContext>,
    fn_name: &str,
) -> BuiltinResult<crate::call::BuiltinArguments> {
    args.try_map_preserving_roots_async(args.len(), runtime, async |index| {
        gather_if_needed_async(&args[index]).await.map_err(|err| {
            text_analytics_error(fn_name, format!("{fn_name}: failed to gather input: {err}"))
        })
    })
    .await
}

#[derive(Clone, Debug)]
struct AddSentenceDetailsOptions {
    discard_known_values: bool,
    abbreviations: HashMap<String, AbbreviationUsage>,
    starters: HashSet<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AbbreviationUsage {
    Regular,
    Inner,
    Reference,
    Unit,
}

impl Default for AddSentenceDetailsOptions {
    fn default() -> Self {
        Self {
            discard_known_values: false,
            abbreviations: default_abbreviations(),
            starters: default_sentence_starters(),
        }
    }
}

#[derive(Clone, Debug)]
struct AddTypeDetailsOptions {
    discard_known_values: bool,
    top_level_domains: Option<Vec<String>>,
}

fn parse_add_sentence_details_args(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<(Value, AddSentenceDetailsOptions)> {
    if args.is_empty() {
        return Err(text_analytics_error(
            "addSentenceDetails",
            "addSentenceDetails: expected tokenizedDocument input",
        ));
    }
    if !(args.len() - 1).is_multiple_of(2) {
        return Err(text_analytics_error(
            "addSentenceDetails",
            "addSentenceDetails: name-value options must appear in pairs",
        ));
    }
    let mut options = AddSentenceDetailsOptions::default();
    let mut idx = 1usize;
    while idx < args.len() {
        let name = scalar_text_input(&args[idx], runtime, |runtime, cause| {
            text_input_admission("addSentenceDetails", runtime, cause)
        })?
        .ok_or_else(|| {
            text_analytics_error(
                "addSentenceDetails",
                "addSentenceDetails: expected text option",
            )
        })?;
        if name.as_str().eq_ignore_ascii_case("DiscardKnownValues") {
            options.discard_known_values = logical_scalar(&args[idx + 1], "addSentenceDetails")?;
        } else if name.as_str().eq_ignore_ascii_case("Abbreviations") {
            options.abbreviations = parse_abbreviations(&args[idx + 1])?;
        } else if name.as_str().eq_ignore_ascii_case("Starters") {
            options.starters = parse_sentence_starters(&args[idx + 1])?;
        } else {
            return Err(text_analytics_error(
                "addSentenceDetails",
                format!("addSentenceDetails: unsupported option '{}'", name.as_str()),
            ));
        }
        idx += 2;
    }
    Ok((args[0].clone(), options))
}

fn parse_add_type_details_args(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<(Value, AddTypeDetailsOptions)> {
    if args.is_empty() {
        return Err(text_analytics_error(
            "addTypeDetails",
            "addTypeDetails: expected tokenizedDocument input",
        ));
    }
    if !(args.len() - 1).is_multiple_of(2) {
        return Err(text_analytics_error(
            "addTypeDetails",
            "addTypeDetails: name-value options must appear in pairs",
        ));
    }
    let mut options = AddTypeDetailsOptions {
        discard_known_values: false,
        top_level_domains: None,
    };
    let mut idx = 1usize;
    while idx < args.len() {
        let name = scalar_text_input(&args[idx], runtime, |runtime, cause| {
            text_input_admission("addTypeDetails", runtime, cause)
        })?
        .ok_or_else(|| {
            text_analytics_error("addTypeDetails", "addTypeDetails: expected text option")
        })?;
        if name.as_str().eq_ignore_ascii_case("DiscardKnownValues") {
            options.discard_known_values = logical_scalar(&args[idx + 1], "addTypeDetails")?;
        } else if name.as_str().eq_ignore_ascii_case("TopLevelDomains") {
            options.top_level_domains =
                Some(parse_top_level_domains(&args[idx + 1], "addTypeDetails")?);
        } else {
            return Err(text_analytics_error(
                "addTypeDetails",
                format!("addTypeDetails: unsupported option '{}'", name.as_str()),
            ));
        }
        idx += 2;
    }
    Ok((args[0].clone(), options))
}

fn tokenized_document_object(value: Value, fn_name: &str) -> BuiltinResult<ObjectInstance> {
    match value {
        Value::Object(object) if object.is_class(TOKENIZED_DOCUMENT_CLASS) => Ok(object),
        Value::Object(object) => Err(text_analytics_error(
            fn_name,
            format!(
                "{fn_name}: expected tokenizedDocument object, got {}",
                object.class_name()
            ),
        )),
        other => Err(text_analytics_error(
            fn_name,
            format!(
                "{fn_name}: expected tokenizedDocument object, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn token_details_table(object: &ObjectInstance) -> BuiltinResult<Value> {
    let documents = documents_from_object(object, "tokenDetails")?;
    let stored_types = type_details_from_object(object, "tokenDetails")?;
    let stored_sentence_numbers = sentence_numbers_from_object(object, "tokenDetails")?;
    let stored_lemmas = lemma_details_from_object(object, "tokenDetails")?;
    let stored_pos = part_of_speech_details_from_object(object, "tokenDetails")?;
    let stored_entities = entity_details_from_object(object, "tokenDetails")?;
    let stored_heads = dependency_heads_from_object(object, "tokenDetails")?;
    let stored_dependencies = dependency_details_from_object(object, "tokenDetails")?;
    validate_sentence_number_shapes(&documents, stored_sentence_numbers.as_deref())?;
    validate_text_detail_shapes(&documents, stored_lemmas.as_deref(), "LemmaDetails")?;
    validate_text_detail_shapes(&documents, stored_pos.as_deref(), "PartOfSpeechDetails")?;
    validate_text_detail_shapes(&documents, stored_entities.as_deref(), "EntityDetails")?;
    validate_head_detail_shapes(&documents, stored_heads.as_deref())?;
    validate_text_detail_shapes(
        &documents,
        stored_dependencies.as_deref(),
        "DependencyDetails",
    )?;
    let include_default_details = has_default_token_details(object);
    let include_type = include_default_details || stored_types.is_some();
    let include_sentence = stored_sentence_numbers.is_some();
    let include_line_language = include_default_details;
    let include_language = include_line_language
        || stored_lemmas.is_some()
        || stored_pos.is_some()
        || stored_entities.is_some()
        || stored_heads.is_some()
        || stored_dependencies.is_some();
    let include_pos = stored_pos.is_some();
    let include_entity = stored_entities.is_some();
    let include_lemma = stored_lemmas.is_some();
    let include_head = stored_heads.is_some();
    let include_dependency = stored_dependencies.is_some();
    let total = documents.iter().map(Vec::len).sum::<usize>();
    let document_options = options_from_document_object(object);

    let mut tokens = Vec::with_capacity(total);
    let mut document_numbers = Vec::with_capacity(total);
    let mut sentence_numbers = Vec::with_capacity(total);
    let mut line_numbers = Vec::with_capacity(total);
    let mut token_types = Vec::with_capacity(total);
    let mut languages = Vec::with_capacity(total);
    let mut part_of_speech = Vec::with_capacity(total);
    let mut entities = Vec::with_capacity(total);
    let mut lemmas = Vec::with_capacity(total);
    let mut heads = Vec::with_capacity(total);
    let mut dependencies = Vec::with_capacity(total);
    let language = tokenized_document_language(object);

    for (doc_idx, doc) in documents.iter().enumerate() {
        for (token_idx, token) in doc.iter().enumerate() {
            tokens.push(token.clone());
            document_numbers.push((doc_idx + 1) as f64);
            if include_sentence {
                sentence_numbers.push(
                    stored_sentence_numbers
                        .as_ref()
                        .and_then(|numbers| numbers.get(doc_idx))
                        .and_then(|numbers| numbers.get(token_idx))
                        .copied()
                        .unwrap_or(1.0),
                );
            }
            if include_line_language {
                line_numbers.push(1.0);
            }
            if include_language {
                languages.push(language.clone());
            }
            if include_type {
                let token_type = stored_types
                    .as_ref()
                    .and_then(|types| types.get(doc_idx))
                    .and_then(|types| types.get(token_idx))
                    .and_then(|value| value.as_str())
                    .map(str::to_owned)
                    .unwrap_or_else(|| {
                        document_token_type_with_options(token, &document_options)
                            .as_str()
                            .to_string()
                    });
                token_types.push(token_type);
            }
            if include_lemma {
                lemmas.push(
                    stored_lemmas
                        .as_ref()
                        .and_then(|lemmas| lemmas.get(doc_idx))
                        .and_then(|lemmas| lemmas.get(token_idx))
                        .and_then(|value| value.as_str())
                        .map(str::to_owned)
                        .unwrap_or_else(|| token.clone()),
                );
            }
            if include_pos {
                part_of_speech.push(
                    stored_pos
                        .as_ref()
                        .and_then(|pos| pos.get(doc_idx))
                        .and_then(|pos| pos.get(token_idx))
                        .and_then(|value| value.as_str())
                        .map(str::to_owned)
                        .unwrap_or_else(|| "other".to_string()),
                );
            }
            if include_entity {
                entities.push(
                    stored_entities
                        .as_ref()
                        .and_then(|entities| entities.get(doc_idx))
                        .and_then(|entities| entities.get(token_idx))
                        .and_then(|text| *text)
                        .map(str::to_owned)
                        .unwrap_or_else(|| "non-entity".to_string()),
                );
            }
            if include_head {
                heads.push(
                    stored_heads
                        .as_ref()
                        .and_then(|heads| heads.get(doc_idx))
                        .and_then(|heads| heads.get(token_idx))
                        .copied()
                        .unwrap_or(0.0),
                );
            }
            if include_dependency {
                dependencies.push(
                    stored_dependencies
                        .as_ref()
                        .and_then(|dependencies| dependencies.get(doc_idx))
                        .and_then(|dependencies| dependencies.get(token_idx))
                        .and_then(|value| value.as_str())
                        .map(str::to_owned)
                        .unwrap_or_else(|| "dep".to_string()),
                );
            }
        }
    }

    let mut names = vec!["Token".to_string(), "DocumentNumber".to_string()];
    let mut columns = vec![
        Value::StringArray(
            StringArray::new(tokens, vec![total, 1])
                .map_err(|err| text_analytics_error("tokenDetails", err))?,
        ),
        Value::Tensor(
            Tensor::new(document_numbers, vec![total, 1])
                .map_err(|err| text_analytics_error("tokenDetails", err))?,
        ),
    ];
    if include_sentence {
        names.push("SentenceNumber".to_string());
        columns.push(Value::Tensor(
            Tensor::new(sentence_numbers, vec![total, 1])
                .map_err(|err| text_analytics_error("tokenDetails", err))?,
        ));
    }
    if include_line_language {
        names.push("LineNumber".to_string());
        columns.push(Value::Tensor(
            Tensor::new(line_numbers, vec![total, 1])
                .map_err(|err| text_analytics_error("tokenDetails", err))?,
        ));
    }
    if include_type {
        names.push("Type".to_string());
        columns.push(Value::StringArray(
            StringArray::new(token_types, vec![total, 1])
                .map_err(|err| text_analytics_error("tokenDetails", err))?,
        ));
    }
    if include_language {
        names.push("Language".to_string());
        columns.push(Value::StringArray(
            StringArray::new(languages, vec![total, 1])
                .map_err(|err| text_analytics_error("tokenDetails", err))?,
        ));
    }
    if include_pos {
        names.push("PartOfSpeech".to_string());
        columns.push(Value::StringArray(
            StringArray::new(part_of_speech, vec![total, 1])
                .map_err(|err| text_analytics_error("tokenDetails", err))?,
        ));
    }
    if include_entity {
        names.push("Entity".to_string());
        columns.push(Value::StringArray(
            StringArray::new(entities, vec![total, 1])
                .map_err(|err| text_analytics_error("tokenDetails", err))?,
        ));
    }
    if include_lemma {
        names.push("Lemma".to_string());
        columns.push(Value::StringArray(
            StringArray::new(lemmas, vec![total, 1])
                .map_err(|err| text_analytics_error("tokenDetails", err))?,
        ));
    }
    if include_head {
        names.push("Head".to_string());
        columns.push(Value::Tensor(
            Tensor::new(heads, vec![total, 1])
                .map_err(|err| text_analytics_error("tokenDetails", err))?,
        ));
    }
    if include_dependency {
        names.push("Dependency".to_string());
        columns.push(Value::StringArray(
            StringArray::new(dependencies, vec![total, 1])
                .map_err(|err| text_analytics_error("tokenDetails", err))?,
        ));
    }
    table_from_columns(names, columns)
}

fn has_default_token_details(object: &ObjectInstance) -> bool {
    !matches!(
        object.properties().get("TokenizeMethod"),
        Some(Value::String(value)) if value.as_str().is_some_and(|value| value.eq_ignore_ascii_case("none"))
    )
}

fn type_details_cell(
    documents: &[Vec<String>],
    options: &crate::builtins::strings::text_analytics::documents::DocumentOptions,
) -> BuiltinResult<Value> {
    let values = documents
        .iter()
        .map(|doc| {
            let types = doc
                .iter()
                .map(|token| {
                    document_token_type_with_options(token, options)
                        .as_str()
                        .to_string()
                })
                .collect::<Vec<_>>();
            StringArray::new(types, vec![1, doc.len()])
                .map(Value::StringArray)
                .map_err(|err| text_analytics_error("addTypeDetails", err))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    Ok(Value::Cell(
        CellArray::new(values, documents.len(), 1)
            .map_err(|err| text_analytics_error("addTypeDetails", err))?,
    ))
}

fn type_details_cell_preserving_known(
    documents: &[Vec<String>],
    stored: Option<&[Vec<runmat_value::StringElement>]>,
    options: &crate::builtins::strings::text_analytics::documents::DocumentOptions,
) -> BuiltinResult<Value> {
    let values = documents
        .iter()
        .enumerate()
        .map(|(doc_idx, doc)| {
            let types = doc
                .iter()
                .enumerate()
                .map(|(token_idx, token)| {
                    stored
                        .and_then(|types| types.get(doc_idx))
                        .and_then(|types| types.get(token_idx))
                        .and_then(|value| value.as_str())
                        .filter(|stored_type| is_known_type_detail(stored_type))
                        .map(str::to_owned)
                        .unwrap_or_else(|| {
                            document_token_type_with_options(token, options)
                                .as_str()
                                .to_string()
                        })
                })
                .collect::<Vec<_>>();
            StringArray::new(types, vec![1, doc.len()])
                .map(Value::StringArray)
                .map_err(|err| text_analytics_error("addTypeDetails", err))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    Ok(Value::Cell(
        CellArray::new(values, documents.len(), 1)
            .map_err(|err| text_analytics_error("addTypeDetails", err))?,
    ))
}

fn is_known_type_detail(value: &str) -> bool {
    let normalized = value.trim().to_ascii_lowercase();
    !normalized.is_empty() && normalized != "unknown"
}

fn sentence_numbers_cell(
    documents: &[Vec<String>],
    options: &AddSentenceDetailsOptions,
) -> BuiltinResult<Value> {
    let values = documents
        .iter()
        .map(|doc| {
            let numbers = sentence_numbers_for_doc(doc, options);
            Tensor::new(numbers, vec![1, doc.len()])
                .map(Value::Tensor)
                .map_err(|err| text_analytics_error("addSentenceDetails", err))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    Ok(Value::Cell(
        CellArray::new(values, documents.len(), 1)
            .map_err(|err| text_analytics_error("addSentenceDetails", err))?,
    ))
}

fn sentence_numbers_cell_preserving_known(
    documents: &[Vec<String>],
    stored: Option<&[Vec<f64>]>,
    options: &AddSentenceDetailsOptions,
) -> BuiltinResult<Value> {
    let values = documents
        .iter()
        .enumerate()
        .map(|(doc_idx, doc)| {
            let computed = sentence_numbers_for_doc(doc, options);
            let numbers = if let Some(existing) = stored.and_then(|values| values.get(doc_idx)) {
                if existing.len() == doc.len()
                    && existing
                        .iter()
                        .all(|value| value.is_finite() && *value >= 1.0 && value.fract() == 0.0)
                {
                    existing.clone()
                } else {
                    computed
                }
            } else {
                computed
            };
            Tensor::new(numbers, vec![1, doc.len()])
                .map(Value::Tensor)
                .map_err(|err| text_analytics_error("addSentenceDetails", err))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    Ok(Value::Cell(
        CellArray::new(values, documents.len(), 1)
            .map_err(|err| text_analytics_error("addSentenceDetails", err))?,
    ))
}

fn sentence_numbers_for_doc(tokens: &[String], options: &AddSentenceDetailsOptions) -> Vec<f64> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut current = 1.0;
    for idx in 0..tokens.len() {
        out.push(current);
        if is_sentence_terminator_at(tokens, idx, options) {
            current += 1.0;
        }
    }
    out
}

fn is_sentence_terminator_at(
    tokens: &[String],
    idx: usize,
    options: &AddSentenceDetailsOptions,
) -> bool {
    let token = tokens[idx].trim();
    if !matches!(token, "." | "!" | "?" | "。" | "！" | "？") {
        return false;
    }
    if token != "." {
        return true;
    }
    let Some(previous) = previous_word(tokens, idx) else {
        return true;
    };
    if is_single_letter_abbreviation(previous)
        && next_word(tokens, idx).is_some_and(is_single_letter_abbreviation)
    {
        return false;
    }
    let previous_key = normalize_abbreviation(previous);
    let usage = options
        .abbreviations
        .get(&previous_key)
        .copied()
        .or_else(|| is_single_letter_abbreviation(previous).then_some(AbbreviationUsage::Regular));
    let Some(usage) = usage else {
        return true;
    };
    match usage {
        AbbreviationUsage::Inner => false,
        AbbreviationUsage::Regular => next_word_is_sentence_starter(tokens, idx, options),
        AbbreviationUsage::Reference => !next_word(tokens, idx).is_some_and(is_numeric_token),
        AbbreviationUsage::Unit => {
            if previous_word_before(tokens, idx, previous).is_some_and(is_numeric_token) {
                next_word_is_sentence_starter(tokens, idx, options)
            } else {
                true
            }
        }
    }
}

fn previous_word(tokens: &[String], idx: usize) -> Option<&str> {
    tokens[..idx]
        .iter()
        .rev()
        .find(|token| token.chars().any(char::is_alphanumeric))
        .map(String::as_str)
}

fn previous_word_before<'a>(tokens: &'a [String], idx: usize, previous: &str) -> Option<&'a str> {
    let mut seen_previous = false;
    for token in tokens[..idx].iter().rev() {
        if !token.chars().any(char::is_alphanumeric) {
            continue;
        }
        if !seen_previous && token == previous {
            seen_previous = true;
            continue;
        }
        if seen_previous {
            return Some(token);
        }
    }
    None
}

fn next_word(tokens: &[String], idx: usize) -> Option<&str> {
    tokens[idx + 1..]
        .iter()
        .find(|token| token.chars().any(char::is_alphanumeric))
        .map(String::as_str)
}

fn next_word_is_sentence_starter(
    tokens: &[String],
    idx: usize,
    options: &AddSentenceDetailsOptions,
) -> bool {
    let Some(word) = next_word(tokens, idx) else {
        return true;
    };
    word.chars().next().is_some_and(char::is_uppercase)
        && options.starters.contains(&word.to_ascii_lowercase())
}

fn is_numeric_token(token: &str) -> bool {
    token.chars().any(char::is_numeric)
        && token
            .chars()
            .all(|ch| ch.is_numeric() || matches!(ch, '.' | ',' | '_' | '+' | '-'))
}

fn is_single_letter_abbreviation(token: &str) -> bool {
    token.chars().count() == 1 && token.chars().all(char::is_alphabetic)
}

fn parse_abbreviations(value: &Value) -> BuiltinResult<HashMap<String, AbbreviationUsage>> {
    if let Value::Object(object) = value {
        let variables = table_variables(object).map_err(|err| {
            text_analytics_error(
                "addSentenceDetails",
                format!("addSentenceDetails: invalid Abbreviations table: {err}"),
            )
        })?;
        let abbreviations = variables.fields.get("Abbreviation").ok_or_else(|| {
            text_analytics_error(
                "addSentenceDetails",
                "addSentenceDetails: Abbreviations table must contain an Abbreviation variable",
            )
        })?;
        let usages = variables.fields.get("Usage").ok_or_else(|| {
            text_analytics_error(
                "addSentenceDetails",
                "addSentenceDetails: Abbreviations table must contain a Usage variable",
            )
        })?;
        let abbreviations = words_or_categorical_labels(abbreviations)?;
        let usages = words_or_categorical_labels(usages)?;
        if abbreviations.len() != usages.len() {
            return Err(text_analytics_error(
                "addSentenceDetails",
                "addSentenceDetails: Abbreviations and Usage variables must have the same length",
            ));
        }
        let mut out = HashMap::new();
        for (abbreviation, usage) in abbreviations.into_iter().zip(usages) {
            out.insert(
                normalize_abbreviation(&abbreviation),
                parse_abbreviation_usage(&usage)?,
            );
        }
        return Ok(out);
    }

    let mut out = HashMap::new();
    for abbreviation in words_from_word_vector(value, "addSentenceDetails")? {
        out.insert(
            normalize_abbreviation(&abbreviation),
            AbbreviationUsage::Regular,
        );
    }
    Ok(out)
}

fn parse_sentence_starters(value: &Value) -> BuiltinResult<HashSet<String>> {
    Ok(words_or_categorical_labels(value)?
        .into_iter()
        .map(|word| word.trim().to_ascii_lowercase())
        .filter(|word| !word.is_empty())
        .collect())
}

fn words_or_categorical_labels(value: &Value) -> BuiltinResult<Vec<String>> {
    if matches!(value, Value::Object(_)) {
        if let Ok(labels) = categorical_labels(value) {
            return Ok(labels
                .into_iter()
                .filter_map(|label| label.into_text().map(|text| text.as_str().to_owned()))
                .collect());
        }
    }
    words_from_word_vector(value, "addSentenceDetails")
}

fn parse_abbreviation_usage(value: &str) -> BuiltinResult<AbbreviationUsage> {
    match value.trim().to_ascii_lowercase().as_str() {
        "regular" => Ok(AbbreviationUsage::Regular),
        "inner" => Ok(AbbreviationUsage::Inner),
        "reference" => Ok(AbbreviationUsage::Reference),
        "unit" => Ok(AbbreviationUsage::Unit),
        other => Err(text_analytics_error(
            "addSentenceDetails",
            format!("addSentenceDetails: unsupported abbreviation Usage '{other}'"),
        )),
    }
}

fn normalize_abbreviation(value: &str) -> String {
    value.trim().trim_end_matches('.').to_ascii_lowercase()
}

fn default_abbreviations() -> HashMap<String, AbbreviationUsage> {
    [
        ("mr", AbbreviationUsage::Inner),
        ("mrs", AbbreviationUsage::Inner),
        ("ms", AbbreviationUsage::Inner),
        ("dr", AbbreviationUsage::Inner),
        ("prof", AbbreviationUsage::Inner),
        ("sr", AbbreviationUsage::Inner),
        ("jr", AbbreviationUsage::Inner),
        ("st", AbbreviationUsage::Inner),
        ("vs", AbbreviationUsage::Regular),
        ("etc", AbbreviationUsage::Regular),
        ("appt", AbbreviationUsage::Regular),
        ("fig", AbbreviationUsage::Reference),
        ("eq", AbbreviationUsage::Reference),
        ("sec", AbbreviationUsage::Reference),
        ("cm", AbbreviationUsage::Unit),
        ("mm", AbbreviationUsage::Unit),
        ("in", AbbreviationUsage::Unit),
        ("ft", AbbreviationUsage::Unit),
    ]
    .into_iter()
    .map(|(abbr, usage)| (abbr.to_string(), usage))
    .collect()
}

fn default_sentence_starters() -> HashSet<String> {
    let mut starters = stop_words_for_language(StopWordsLanguage::English)
        .iter()
        .map(|word| (*word).to_string())
        .collect::<HashSet<_>>();
    starters.extend(
        [
            "another",
            "here",
            "let",
            "try",
            "today",
            "tomorrow",
            "yesterday",
        ]
        .into_iter()
        .map(str::to_string),
    );
    starters
}

fn validate_sentence_number_shapes(
    documents: &[Vec<String>],
    stored: Option<&[Vec<f64>]>,
) -> BuiltinResult<()> {
    let Some(stored) = stored else {
        return Ok(());
    };
    if stored.len() != documents.len() {
        return Err(text_analytics_error(
            "tokenDetails",
            format!(
                "tokenDetails: SentenceNumbers has {} documents but Documents has {}",
                stored.len(),
                documents.len()
            ),
        ));
    }
    for (idx, (numbers, doc)) in stored.iter().zip(documents).enumerate() {
        if numbers.len() != doc.len() {
            return Err(text_analytics_error(
                "tokenDetails",
                format!(
                    "tokenDetails: SentenceNumbers entry {} has {} values but document has {} tokens",
                    idx + 1,
                    numbers.len(),
                    doc.len()
                ),
            ));
        }
        if numbers
            .iter()
            .any(|value| !value.is_finite() || *value < 1.0 || value.fract() != 0.0)
        {
            return Err(text_analytics_error(
                "tokenDetails",
                format!(
                    "tokenDetails: SentenceNumbers entry {} contains invalid sentence numbers",
                    idx + 1
                ),
            ));
        }
    }
    Ok(())
}

fn validate_text_detail_shapes<T>(
    documents: &[Vec<String>],
    stored: Option<&[Vec<T>]>,
    property: &str,
) -> BuiltinResult<()> {
    let Some(stored) = stored else {
        return Ok(());
    };
    if stored.len() != documents.len() {
        return Err(text_analytics_error(
            "tokenDetails",
            format!(
                "tokenDetails: {property} has {} documents but Documents has {}",
                stored.len(),
                documents.len()
            ),
        ));
    }
    for (idx, (values, doc)) in stored.iter().zip(documents).enumerate() {
        if values.len() != doc.len() {
            return Err(text_analytics_error(
                "tokenDetails",
                format!(
                    "tokenDetails: {property} entry {} has {} values but document has {} tokens",
                    idx + 1,
                    values.len(),
                    doc.len()
                ),
            ));
        }
    }
    Ok(())
}

fn validate_head_detail_shapes(
    documents: &[Vec<String>],
    stored: Option<&[Vec<f64>]>,
) -> BuiltinResult<()> {
    let Some(stored) = stored else {
        return Ok(());
    };
    if stored.len() != documents.len() {
        return Err(text_analytics_error(
            "tokenDetails",
            format!(
                "tokenDetails: HeadDetails has {} documents but Documents has {}",
                stored.len(),
                documents.len()
            ),
        ));
    }
    for (idx, (values, doc)) in stored.iter().zip(documents).enumerate() {
        if values.len() != doc.len() {
            return Err(text_analytics_error(
                "tokenDetails",
                format!(
                    "tokenDetails: HeadDetails entry {} has {} values but document has {} tokens",
                    idx + 1,
                    values.len(),
                    doc.len()
                ),
            ));
        }
        if values.iter().any(|value| {
            !value.is_finite() || *value < 0.0 || value.fract() != 0.0 || *value > doc.len() as f64
        }) {
            return Err(text_analytics_error(
                "tokenDetails",
                format!(
                    "tokenDetails: HeadDetails entry {} contains invalid head indices",
                    idx + 1
                ),
            ));
        }
    }
    Ok(())
}

fn type_details_from_object(
    object: &ObjectInstance,
    fn_name: &str,
) -> BuiltinResult<Option<Vec<Vec<runmat_value::StringElement>>>> {
    let Some(value) = object.properties().get(TYPE_DETAILS_PROPERTY) else {
        return Ok(None);
    };
    let Value::Cell(cell) = value else {
        return Err(text_analytics_error(
            fn_name,
            format!("{fn_name}: tokenizedDocument object has invalid TypeDetails property"),
        ));
    };
    let mut out = Vec::with_capacity(cell.data().len());
    for item in cell.data() {
        let Value::StringArray(array) = item else {
            return Err(text_analytics_error(
                fn_name,
                format!("{fn_name}: tokenizedDocument object has invalid TypeDetails entry"),
            ));
        };
        out.push(array.data().to_vec());
    }
    Ok(Some(out))
}

fn sentence_numbers_from_object(
    object: &ObjectInstance,
    fn_name: &str,
) -> BuiltinResult<Option<Vec<Vec<f64>>>> {
    let Some(value) = object.properties().get(SENTENCE_NUMBERS_PROPERTY) else {
        return Ok(None);
    };
    let Value::Cell(cell) = value else {
        return Err(text_analytics_error(
            fn_name,
            format!("{fn_name}: tokenizedDocument object has invalid SentenceNumbers property"),
        ));
    };
    let mut out = Vec::with_capacity(cell.data().len());
    for item in cell.data() {
        let Value::Tensor(tensor) = item else {
            return Err(text_analytics_error(
                fn_name,
                format!("{fn_name}: tokenizedDocument object has invalid SentenceNumbers entry"),
            ));
        };
        out.push(tensor_utils::tensor_values_f64(tensor));
    }
    Ok(Some(out))
}

fn logical_scalar(value: &Value, fn_name: &str) -> BuiltinResult<bool> {
    match value {
        Value::Bool(value) => Ok(*value),
        Value::LogicalArray(array) if array.data.len() == 1 => Ok(array.data[0] != 0),
        other => Err(text_analytics_error(
            fn_name,
            format!(
                "{fn_name}: logical scalar option must be a logical true or false, got {__vt_other}", __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

#[cfg(test)]
mod tests;
