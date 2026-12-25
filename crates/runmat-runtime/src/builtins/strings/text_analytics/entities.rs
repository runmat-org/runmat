//! Entity detail helpers for Text Analytics tokenized documents.

use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, ObjectInstance, StringArray, Value};

use crate::builtins::strings::common::{scalar_text_input, text_input_admission};
use crate::builtins::strings::text_analytics::documents::{
    document_token_type_with_options, documents_from_object, options_from_document_object,
    remove_document_properties, replace_document_properties, replace_tokenized_document_documents,
    text_analytics_error, tokenized_document_language, DocumentTokenType, TOKENIZED_DOCUMENT_CLASS,
};
use crate::builtins::strings::text_analytics::pos::{
    add_pos_details_without_retokenizing, part_of_speech_details_from_object, POS_DETAILS_PROPERTY,
};
use crate::{gather_if_needed_async, BuiltinResult};

pub(in crate::builtins::strings::text_analytics) const ENTITY_DETAILS_PROPERTY: &str =
    "EntityDetails";

#[runtime_builtin(
    name = "addEntityDetails",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::text_analytics::entities",
    context = true
)]
async fn add_entity_details_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let gathered = gather_args(args, runtime.as_ref()).await?;
    let (documents, options) = parse_args(runtime.as_ref(), gathered.view())?;
    let mut object = tokenized_document_object(documents)?;
    let language = EntityLanguage::from_document(&tokenized_document_language(&object))?;

    if options.retokenize_method == RetokenizeMethod::Entity {
        let documents = documents_from_object(&object, "addEntityDetails")?;
        let retokenized = documents
            .iter()
            .map(|doc| retokenize_for_entities(doc, language))
            .collect::<Vec<_>>();
        if retokenized != documents {
            replace_tokenized_document_documents(
                runtime.as_ref(),
                &mut object,
                retokenized,
                "addEntityDetails",
            )?;
            clear_token_aligned_details(runtime.as_ref(), &mut object)?;
        }
    }

    if !object.properties().contains_key(POS_DETAILS_PROPERTY)
        || !object.properties().contains_key("SentenceNumbers")
    {
        object = add_part_of_speech_details_for_entities(runtime.as_ref(), object).await?;
    }

    let documents = documents_from_object(&object, "addEntityDetails")?;
    let stored = if options.discard_known_values {
        None
    } else {
        entity_details_from_object(&object, "addEntityDetails")?
    };
    let document_options = options_from_document_object(&object);
    let entity_tags = entity_details_for_documents(
        &documents,
        stored.as_deref(),
        language,
        &document_options,
        options.discard_known_values,
    )?;
    let updates = [(ENTITY_DETAILS_PROPERTY, entity_tags)];
    replace_document_properties(
        runtime.as_ref(),
        &mut object,
        updates.iter().map(|(name, value)| (*name, value)),
        "addEntityDetails",
    )?;
    mark_entity_pos_as_proper_nouns(runtime.as_ref(), &mut object)?;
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
                "addEntityDetails",
                format!("addEntityDetails: failed to gather input: {err}"),
            )
        })
    })
    .await
}

#[derive(Clone, Debug)]
struct AddEntityOptions {
    discard_known_values: bool,
    retokenize_method: RetokenizeMethod,
}

impl Default for AddEntityOptions {
    fn default() -> Self {
        Self {
            discard_known_values: false,
            retokenize_method: RetokenizeMethod::Entity,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RetokenizeMethod {
    Entity,
    None,
}

impl RetokenizeMethod {
    fn parse(value: &str) -> BuiltinResult<Self> {
        let value = value.trim();
        if value.eq_ignore_ascii_case("entity") {
            Ok(Self::Entity)
        } else if value.eq_ignore_ascii_case("none") {
            Ok(Self::None)
        } else {
            Err(text_analytics_error(
                "addEntityDetails",
                format!("addEntityDetails: unsupported RetokenizeMethod '{value}'"),
            ))
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntityLanguage {
    English,
    Japanese,
    German,
    Korean,
}

impl EntityLanguage {
    fn from_document(language: &str) -> BuiltinResult<Self> {
        match language.trim().to_ascii_lowercase().as_str() {
            "en" => Ok(Self::English),
            "ja" => Ok(Self::Japanese),
            "de" => Ok(Self::German),
            "ko" => Ok(Self::Korean),
            other => Err(text_analytics_error(
                "addEntityDetails",
                format!("addEntityDetails: unsupported document language '{other}'"),
            )),
        }
    }
}

fn parse_args(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<(Value, AddEntityOptions)> {
    if args.is_empty() {
        return Err(text_analytics_error(
            "addEntityDetails",
            "addEntityDetails: expected tokenizedDocument input",
        ));
    }
    if !(args.len() - 1).is_multiple_of(2) {
        return Err(text_analytics_error(
            "addEntityDetails",
            "addEntityDetails: name-value options must appear in pairs",
        ));
    }
    let mut options = AddEntityOptions::default();
    let mut idx = 1usize;
    while idx < args.len() {
        let name = scalar_text_input(&args[idx], runtime, |runtime, cause| {
            text_input_admission("addEntityDetails", runtime, cause)
        })?
        .ok_or_else(|| {
            text_analytics_error("addEntityDetails", "addEntityDetails: expected text option")
        })?;
        if name.as_str().eq_ignore_ascii_case("DiscardKnownValues") {
            options.discard_known_values = logical_scalar(&args[idx + 1])?;
        } else if name.as_str().eq_ignore_ascii_case("RetokenizeMethod") {
            let value = scalar_text_input(&args[idx + 1], runtime, |runtime, cause| {
                text_input_admission("addEntityDetails", runtime, cause)
            })?
            .ok_or_else(|| {
                text_analytics_error("addEntityDetails", "addEntityDetails: expected text method")
            })?;
            options.retokenize_method = RetokenizeMethod::parse(value.as_str())?;
        } else if name.as_str().eq_ignore_ascii_case("Model") {
            parse_model_option(runtime, &args[idx + 1])?;
        } else {
            return Err(text_analytics_error(
                "addEntityDetails",
                format!("addEntityDetails: unsupported option '{}'", name.as_str()),
            ));
        }
        idx += 2;
    }
    Ok((args[0].clone(), options))
}

fn parse_model_option(
    runtime: Option<&crate::context::RuntimeContext>,
    value: &Value,
) -> BuiltinResult<()> {
    if scalar_text_input(value, runtime, |runtime, cause| {
        text_input_admission("addEntityDetails", runtime, cause)
    })?
    .is_some_and(|model| model.as_str().eq_ignore_ascii_case("auto"))
    {
        return Ok(());
    }
    Err(text_analytics_error(
        "addEntityDetails",
        "addEntityDetails: only Model value 'auto' is supported; custom entity models remain tracked",
    ))
}

fn tokenized_document_object(value: Value) -> BuiltinResult<ObjectInstance> {
    match value {
        Value::Object(object) if object.is_class(TOKENIZED_DOCUMENT_CLASS) => Ok(object),
        Value::Object(object) => Err(text_analytics_error(
            "addEntityDetails",
            format!(
                "addEntityDetails: expected tokenizedDocument object, got {}",
                object.class_name()
            ),
        )),
        other => Err(text_analytics_error(
            "addEntityDetails",
            format!(
                "addEntityDetails: expected tokenizedDocument object, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn clear_token_aligned_details(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &mut ObjectInstance,
) -> BuiltinResult<()> {
    remove_document_properties(
        runtime,
        object,
        [
            "TypeDetails",
            "SentenceNumbers",
            "LemmaDetails",
            POS_DETAILS_PROPERTY,
            ENTITY_DETAILS_PROPERTY,
            "HeadDetails",
            "DependencyDetails",
        ],
        "addEntityDetails",
    )
}

async fn add_part_of_speech_details_for_entities(
    runtime: Option<&crate::context::RuntimeContext>,
    object: ObjectInstance,
) -> BuiltinResult<ObjectInstance> {
    add_pos_details_without_retokenizing(runtime, object).await
}

fn entity_details_for_documents(
    documents: &[Vec<String>],
    stored: Option<&[Vec<Option<&str>>]>,
    language: EntityLanguage,
    options: &crate::builtins::strings::text_analytics::documents::DocumentOptions,
    discard_known_values: bool,
) -> BuiltinResult<Value> {
    let values = documents
        .iter()
        .enumerate()
        .map(|(doc_idx, doc)| {
            let tags = doc
                .iter()
                .enumerate()
                .map(|(token_idx, token)| {
                    if !discard_known_values {
                        if let Some(tag) = stored
                            .and_then(|values| values.get(doc_idx))
                            .and_then(|values| values.get(token_idx))
                            .and_then(|value| *value)
                            .filter(|tag| is_known_entity(tag))
                        {
                            return (*tag).to_owned();
                        }
                    }
                    entity_for_token(token, language, options).to_string()
                })
                .collect::<Vec<_>>();
            StringArray::new(tags, vec![1, doc.len()])
                .map(Value::StringArray)
                .map_err(|err| text_analytics_error("addEntityDetails", err))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    Ok(Value::Cell(
        CellArray::new(values, documents.len(), 1)
            .map_err(|err| text_analytics_error("addEntityDetails", err))?,
    ))
}

fn entity_for_token(
    token: &str,
    language: EntityLanguage,
    options: &crate::builtins::strings::text_analytics::documents::DocumentOptions,
) -> &'static str {
    if token.split_whitespace().count() > 1 {
        return match language {
            EntityLanguage::English => english_entity(token),
            EntityLanguage::German => german_entity(token),
            EntityLanguage::Japanese | EntityLanguage::Korean => asian_entity(token),
        };
    }
    match document_token_type_with_options(token, options) {
        DocumentTokenType::Punctuation | DocumentTokenType::Digits => "non-entity",
        DocumentTokenType::WebAddress
        | DocumentTokenType::EmailAddress
        | DocumentTokenType::Hashtag
        | DocumentTokenType::AtMention
        | DocumentTokenType::Emoticon
        | DocumentTokenType::Emoji
        | DocumentTokenType::Other => "non-entity",
        DocumentTokenType::Letters => match language {
            EntityLanguage::English => english_entity(token),
            EntityLanguage::German => german_entity(token),
            EntityLanguage::Japanese | EntityLanguage::Korean => asian_entity(token),
        },
    }
}

fn english_entity(token: &str) -> &'static str {
    let compact = compact_entity_token(token);
    let lower = compact.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "mary"
            | "john"
            | "jane"
            | "michael"
            | "sarah"
            | "david"
            | "robert"
            | "linda"
            | "elizabeth"
            | "william"
            | "james"
    ) {
        return "person";
    }
    if matches!(
        lower.as_str(),
        "mathworks"
            | "openai"
            | "microsoft"
            | "google"
            | "apple"
            | "amazon"
            | "runmat"
            | "volkswagen"
    ) {
        return "organization";
    }
    if matches!(
        lower.as_str(),
        "natick"
            | "massachusetts"
            | "boston"
            | "california"
            | "london"
            | "paris"
            | "tokyo"
            | "seoul"
            | "berlin"
            | "munich"
            | "newyork"
            | "sanfrancisco"
            | "unitedstates"
            | "usa"
            | "u.s.a."
    ) {
        return "location";
    }
    if token.chars().next().is_some_and(char::is_uppercase) {
        "other"
    } else {
        "non-entity"
    }
}

fn german_entity(token: &str) -> &'static str {
    let compact = compact_entity_token(token);
    let lower = compact.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "hans" | "anna" | "maria" | "peter" | "johann" | "max" | "sophie"
    ) {
        return "person";
    }
    if matches!(
        lower.as_str(),
        "volkswagen" | "sap" | "siemens" | "bmw" | "mercedes" | "mathworks" | "runmat"
    ) {
        return "organization";
    }
    if matches!(
        lower.as_str(),
        "berlin" | "münchen" | "munich" | "hamburg" | "wolfsburg" | "deutschland" | "germany"
    ) {
        return "location";
    }
    if token.chars().next().is_some_and(char::is_uppercase) {
        "other"
    } else {
        "non-entity"
    }
}

fn asian_entity(token: &str) -> &'static str {
    let lower = token.to_ascii_lowercase();
    if matches!(lower.as_str(), "tokyo" | "seoul" | "japan" | "korea") {
        "location"
    } else {
        "non-entity"
    }
}

fn compact_entity_token(token: &str) -> String {
    token
        .chars()
        .filter(|ch| ch.is_alphanumeric() || *ch == '.')
        .collect()
}

fn retokenize_for_entities(tokens: &[String], language: EntityLanguage) -> Vec<String> {
    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx < tokens.len() {
        if let Some((merged, consumed)) = multiword_entity_at(tokens, idx, language) {
            out.push(merged);
            idx += consumed;
        } else {
            out.push(tokens[idx].clone());
            idx += 1;
        }
    }
    out
}

fn multiword_entity_at(
    tokens: &[String],
    idx: usize,
    language: EntityLanguage,
) -> Option<(String, usize)> {
    let token = tokens.get(idx)?;
    let mut parts = vec![token.clone()];
    let mut cursor = idx + 1;
    while let Some(next) = tokens.get(cursor) {
        if next == "." || next == "," || next == "-" {
            break;
        }
        if !looks_like_entity_word(next, language) {
            break;
        }
        parts.push(next.clone());
        cursor += 1;
    }
    if parts.len() < 2 || !looks_like_entity_word(token, language) {
        return None;
    }
    let merged = parts.join(" ");
    let tag = match language {
        EntityLanguage::English => english_entity(&merged),
        EntityLanguage::German => german_entity(&merged),
        EntityLanguage::Japanese | EntityLanguage::Korean => asian_entity(&merged),
    };
    if tag == "non-entity" {
        None
    } else {
        Some((merged, cursor - idx))
    }
}

fn looks_like_entity_word(token: &str, language: EntityLanguage) -> bool {
    if !token.chars().next().is_some_and(char::is_uppercase) {
        return false;
    }
    match language {
        EntityLanguage::English => english_entity(token) != "non-entity",
        EntityLanguage::German => german_entity(token) != "non-entity",
        EntityLanguage::Japanese | EntityLanguage::Korean => false,
    }
}

fn mark_entity_pos_as_proper_nouns(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &mut ObjectInstance,
) -> BuiltinResult<()> {
    let Some(entities) = entity_details_from_object(object, "addEntityDetails")? else {
        return Ok(());
    };
    let Some(mut pos) = part_of_speech_details_from_object(object, "addEntityDetails")? else {
        return Ok(());
    };
    for (doc_idx, entity_doc) in entities.iter().enumerate() {
        if let Some(pos_doc) = pos.get_mut(doc_idx) {
            for (token_idx, entity) in entity_doc.iter().enumerate() {
                if entity.is_some_and(|entity| entity != "non-entity") {
                    if let Some(pos_tag) = pos_doc.get_mut(token_idx) {
                        *pos_tag = "proper-noun".into();
                    }
                }
            }
        }
    }
    let values = pos
        .iter()
        .map(|doc| {
            StringArray::from_elements_unbounded(doc.clone(), vec![1, doc.len()])
                .map(Value::StringArray)
                .map_err(|err| text_analytics_error("addEntityDetails", err))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let value = Value::Cell(
        CellArray::new(values, pos.len(), 1)
            .map_err(|err| text_analytics_error("addEntityDetails", err))?,
    );
    let updates = [(POS_DETAILS_PROPERTY, value)];
    replace_document_properties(
        runtime,
        object,
        updates.iter().map(|(name, value)| (*name, value)),
        "addEntityDetails",
    )
}

fn is_known_entity(value: &str) -> bool {
    let trimmed = value.trim();
    !trimmed.is_empty() && trimmed != "unknown"
}

pub(in crate::builtins::strings::text_analytics) fn entity_details_from_object<'a>(
    object: &'a ObjectInstance,
    fn_name: &str,
) -> BuiltinResult<Option<Vec<Vec<Option<&'a str>>>>> {
    let Some(value) = object.properties().get(ENTITY_DETAILS_PROPERTY) else {
        return Ok(None);
    };
    let Value::Cell(cell) = value else {
        return Err(text_analytics_error(
            fn_name,
            format!("{fn_name}: tokenizedDocument object has invalid EntityDetails property"),
        ));
    };
    if cell.cols != 1 {
        return Err(text_analytics_error(
            fn_name,
            format!("{fn_name}: tokenizedDocument object has invalid EntityDetails shape"),
        ));
    }
    let mut out = Vec::with_capacity(cell.data().len());
    for item in cell.data() {
        let Value::StringArray(array) = item else {
            return Err(text_analytics_error(
                fn_name,
                format!("{fn_name}: tokenizedDocument object has invalid EntityDetails entry"),
            ));
        };
        if array.rows != 1 {
            return Err(text_analytics_error(
                fn_name,
                format!(
                    "{fn_name}: tokenizedDocument object has invalid EntityDetails entry shape"
                ),
            ));
        }
        out.push(array.data().iter().map(|text| text.as_str()).collect());
    }
    Ok(Some(out))
}

fn logical_scalar(value: &Value) -> BuiltinResult<bool> {
    match value {
        Value::Bool(value) => Ok(*value),
        Value::LogicalArray(array) if array.data.len() == 1 => Ok(array.data[0] != 0),
        other => Err(text_analytics_error(
            "addEntityDetails",
            format!(
                "addEntityDetails: logical scalar option must be a logical true or false, got {__vt_other}", __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

#[cfg(test)]
mod tests;
