//! Sentiment scoring helpers for Text Analytics compatibility objects.

use runmat_value::NumericScalar;
use std::collections::{HashMap, HashSet};

use once_cell::sync::Lazy;
use runmat_macros::runtime_builtin;
use runmat_value::{ObjectInstance, StringArray, Tensor, Value};

use crate::builtins::common::tensor as tensor_utils;
use crate::builtins::strings::common::{scalar_text_input, text_input_admission};
use crate::builtins::strings::text_analytics::documents::{
    document_token_type, documents_from_object, text_analytics_error, tokenized_document_language,
    words_from_word_vector, TOKENIZED_DOCUMENT_CLASS,
};
use crate::builtins::table::{table_variables_ref, TABLE_CLASS};
use crate::{gather_if_needed_async, BuiltinResult};

pub(crate) mod ratio;

const VADER: &str = "vaderSentimentScores";
const RATIO: &str = "ratioSentimentScores";

const BOOSTER_AMOUNT: f64 = 0.293;
const CAPS_AMOUNT: f64 = 0.733;
const NEGATION_SCALAR: f64 = -0.74;
const NORMALIZATION_ALPHA: f64 = 15.0;

#[runtime_builtin(
    name = "vaderSentimentScores",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::text_analytics::sentiment",
    context = true
)]
async fn vader_sentiment_scores_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let (documents_object, options) = parse_args(runtime.as_ref(), args).await?;
    if !tokenized_document_language(&documents_object)
        .trim()
        .eq_ignore_ascii_case("en")
    {
        return Err(sentiment_error(
            "vaderSentimentScores: only English tokenizedDocument inputs are supported",
        ));
    }
    let documents = documents_from_object(&documents_object, "vaderSentimentScores")?;
    let scores = score_documents(&documents, &options)?;
    scores.into_value()
}

async fn parse_args(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<(ObjectInstance, SentimentOptions)> {
    if args.is_empty() {
        return Err(sentiment_error(
            "vaderSentimentScores: expected tokenizedDocument input",
        ));
    }
    if !(args.len() - 1).is_multiple_of(2) {
        return Err(sentiment_error(
            "vaderSentimentScores: name-value options must appear in pairs",
        ));
    }
    let mut args = args.into_iter();
    let documents = match args.next().expect("validated document argument") {
        Value::Object(object) if object.is_class(TOKENIZED_DOCUMENT_CLASS) => object,
        Value::Object(object) => {
            return Err(sentiment_error(format!(
                "vaderSentimentScores: expected tokenizedDocument object, got {}",
                object.class_name()
            )));
        }
        other => {
            return Err(sentiment_error(format!(
                "vaderSentimentScores: expected tokenizedDocument object, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            )));
        }
    };

    let mut options = SentimentOptions::default();
    while let Some(name_value) = args.next() {
        let option_value = args.next().expect("validated name-value pairs");
        let name = scalar_text_input(&name_value, runtime, |runtime, cause| {
            text_input_admission("vaderSentimentScores", runtime, cause)
        })?
        .ok_or_else(|| sentiment_error("vaderSentimentScores: expected text option"))?;
        if name.as_str().eq_ignore_ascii_case("sentimentlexicon") {
            options.lexicon = sentiment_lexicon_from_table(&option_value).await?;
        } else if name.as_str().eq_ignore_ascii_case("boosters") {
            options.boosters = modifier_ngrams_from_value(&option_value, "Boosters")?;
        } else if name.as_str().eq_ignore_ascii_case("dampeners") {
            options.dampeners = modifier_ngrams_from_value(&option_value, "Dampeners")?;
        } else if name.as_str().eq_ignore_ascii_case("negations") {
            let negations: HashSet<String> =
                words_from_word_vector(&option_value, "vaderSentimentScores")?
                    .into_iter()
                    .map(|word| word.trim().to_ascii_lowercase())
                    .filter(|word| !word.is_empty())
                    .collect();
            if negations.is_empty() {
                return Err(sentiment_error(
                    "vaderSentimentScores: Negations must contain at least one word",
                ));
            }
            options.negations = negations;
        } else {
            return Err(sentiment_error(format!(
                "vaderSentimentScores: unsupported option '{}'",
                name.as_str()
            )));
        }
    }
    Ok((documents, options))
}

#[derive(Clone, Debug)]
struct SentimentOptions {
    lexicon: HashMap<String, f64>,
    boosters: Vec<Vec<String>>,
    dampeners: Vec<Vec<String>>,
    negations: HashSet<String>,
}

impl Default for SentimentOptions {
    fn default() -> Self {
        Self {
            lexicon: DEFAULT_LEXICON.clone(),
            boosters: DEFAULT_BOOSTERS.iter().map(|item| phrase(item)).collect(),
            dampeners: DEFAULT_DAMPENERS.iter().map(|item| phrase(item)).collect(),
            negations: DEFAULT_NEGATIONS
                .iter()
                .map(|word| (*word).to_string())
                .collect(),
        }
    }
}

#[derive(Clone, Debug)]
struct SentimentOutputs {
    compound: Vec<f64>,
    positive: Vec<f64>,
    negative: Vec<f64>,
    neutral: Vec<f64>,
}

impl SentimentOutputs {
    fn into_value(self) -> BuiltinResult<Value> {
        let shape = vec![self.compound.len(), 1];
        let compound = tensor_value(self.compound, shape.clone())?;
        if let Some(out_count) = crate::output_count::current_output_count() {
            if out_count == 0 {
                return Ok(Value::output_list(Vec::new()));
            }
            if out_count == 1 {
                return Ok(Value::output_list(vec![compound]));
            }
            return Ok(crate::output_count::output_list_with_padding(
                out_count,
                vec![
                    compound,
                    tensor_value(self.positive, shape.clone())?,
                    tensor_value(self.negative, shape.clone())?,
                    tensor_value(self.neutral, shape)?,
                ],
            ));
        }
        Ok(compound)
    }
}

fn score_documents(
    documents: &[Vec<String>],
    options: &SentimentOptions,
) -> BuiltinResult<SentimentOutputs> {
    let mut compound = Vec::with_capacity(documents.len());
    let mut positive = Vec::with_capacity(documents.len());
    let mut negative = Vec::with_capacity(documents.len());
    let mut neutral = Vec::with_capacity(documents.len());
    for document in documents {
        let score = score_document(document, options);
        compound.push(score.compound);
        positive.push(score.positive);
        negative.push(score.negative);
        neutral.push(score.neutral);
    }
    Ok(SentimentOutputs {
        compound,
        positive,
        negative,
        neutral,
    })
}

#[derive(Clone, Copy, Debug)]
struct DocumentScore {
    compound: f64,
    positive: f64,
    negative: f64,
    neutral: f64,
}

fn score_document(tokens: &[String], options: &SentimentOptions) -> DocumentScore {
    let lower_tokens = tokens
        .iter()
        .map(|token| token.to_ascii_lowercase())
        .collect::<Vec<_>>();
    let has_caps_emphasis = tokens.iter().any(|token| is_all_caps_word(token))
        && tokens.iter().any(|token| is_mixed_or_lower_word(token));

    let mut valences = Vec::with_capacity(tokens.len());
    let mut neutral_count = 0.0f64;
    for (idx, token) in tokens.iter().enumerate() {
        let Some(lexeme) = sentiment_lexeme(token, &lower_tokens[idx], options) else {
            if is_neutral_counted_token(token) {
                neutral_count += 1.0;
            }
            valences.push(0.0);
            continue;
        };
        let mut valence = *options.lexicon.get(lexeme).unwrap_or(&0.0);
        if valence != 0.0 {
            valence = apply_modifiers(valence, idx, &lower_tokens, options);
            if has_caps_emphasis && is_all_caps_word(token) {
                valence += if valence >= 0.0 {
                    CAPS_AMOUNT
                } else {
                    -CAPS_AMOUNT
                };
            }
        } else {
            neutral_count += 1.0;
        }
        valences.push(valence);
    }

    let mut sum = valences.iter().sum::<f64>();
    sum += punctuation_emphasis(tokens, sum);
    let compound = normalize_score(sum);
    let positive_sum = valences.iter().filter(|value| **value > 0.0).sum::<f64>();
    let negative_sum = valences
        .iter()
        .filter(|value| **value < 0.0)
        .map(|value| value.abs())
        .sum::<f64>();
    let total = positive_sum + negative_sum + neutral_count;
    let (positive, negative, neutral) = if total > 0.0 {
        (
            positive_sum / total,
            negative_sum / total,
            neutral_count / total,
        )
    } else {
        (0.0, 0.0, 0.0)
    };
    DocumentScore {
        compound,
        positive,
        negative,
        neutral,
    }
}

fn sentiment_lexeme<'a>(
    token: &'a str,
    lower_token: &'a str,
    options: &'a SentimentOptions,
) -> Option<&'a str> {
    if options.lexicon.contains_key(lower_token) {
        return Some(lower_token);
    }
    let stripped =
        lower_token.trim_matches(|ch: char| !ch.is_alphanumeric() && ch != '\'' && ch != '-');
    if stripped != lower_token && options.lexicon.contains_key(stripped) {
        return Some(stripped);
    }
    if token.chars().count() == 1 {
        return None;
    }
    None
}

fn apply_modifiers(
    mut valence: f64,
    idx: usize,
    lower_tokens: &[String],
    options: &SentimentOptions,
) -> f64 {
    for distance in 1..=3 {
        if idx < distance {
            continue;
        }
        let prev = &lower_tokens[idx - distance];
        let decay = 0.95f64.powi((distance - 1) as i32);
        if is_single_word_modifier(prev, &options.boosters) {
            valence += signed_modifier(valence, BOOSTER_AMOUNT * decay);
        }
        if is_single_word_modifier(prev, &options.dampeners) {
            valence -= signed_modifier(valence, BOOSTER_AMOUNT * decay);
        }
        if options.negations.contains(prev) || prev.ends_with("n't") {
            valence *= NEGATION_SCALAR;
        }
    }
    if let Some(amount) = phrase_modifier_ending_at(idx, lower_tokens, &options.boosters) {
        valence += signed_modifier(valence, amount);
    }
    if let Some(amount) = phrase_modifier_ending_at(idx, lower_tokens, &options.dampeners) {
        valence -= signed_modifier(valence, amount);
    }
    valence
}

fn signed_modifier(valence: f64, amount: f64) -> f64 {
    if valence < 0.0 {
        -amount
    } else {
        amount
    }
}

fn phrase_modifier_ending_at(
    idx: usize,
    lower_tokens: &[String],
    phrases: &[Vec<String>],
) -> Option<f64> {
    let mut best_len = 0usize;
    for phrase in phrases {
        if phrase.len() <= 1 || phrase.len() > idx || phrase.len() <= best_len {
            continue;
        }
        let start = idx - phrase.len();
        if lower_tokens[start..idx]
            .iter()
            .map(String::as_str)
            .eq(phrase.iter().map(String::as_str))
        {
            best_len = phrase.len();
        }
    }
    (best_len > 0).then_some(BOOSTER_AMOUNT * best_len as f64)
}

fn is_single_word_modifier(word: &str, phrases: &[Vec<String>]) -> bool {
    phrases
        .iter()
        .any(|phrase| phrase.len() == 1 && phrase[0] == word)
}

fn punctuation_emphasis(tokens: &[String], sum: f64) -> f64 {
    if sum == 0.0 {
        return 0.0;
    }
    let exclamations = tokens
        .iter()
        .map(|token| token.chars().filter(|ch| *ch == '!').count())
        .sum::<usize>()
        .min(4) as f64;
    let question_marks = tokens
        .iter()
        .map(|token| token.chars().filter(|ch| *ch == '?').count())
        .sum::<usize>();
    let mut emphasis = exclamations * 0.292;
    emphasis += match question_marks {
        0 | 1 => 0.0,
        2 | 3 => question_marks as f64 * 0.18,
        _ => 0.96,
    };
    if sum < 0.0 {
        -emphasis
    } else {
        emphasis
    }
}

fn normalize_score(sum: f64) -> f64 {
    if sum == 0.0 {
        0.0
    } else {
        sum / (sum.mul_add(sum, NORMALIZATION_ALPHA)).sqrt()
    }
}

fn is_neutral_counted_token(token: &str) -> bool {
    matches!(
        document_token_type(token),
        crate::builtins::strings::text_analytics::documents::DocumentTokenType::Letters
            | crate::builtins::strings::text_analytics::documents::DocumentTokenType::Digits
            | crate::builtins::strings::text_analytics::documents::DocumentTokenType::Hashtag
            | crate::builtins::strings::text_analytics::documents::DocumentTokenType::AtMention
            | crate::builtins::strings::text_analytics::documents::DocumentTokenType::Other
    )
}

fn is_all_caps_word(token: &str) -> bool {
    let mut saw_alpha = false;
    let mut saw_lower = false;
    for ch in token.chars().filter(|ch| ch.is_alphabetic()) {
        saw_alpha = true;
        if ch.is_lowercase() {
            saw_lower = true;
            break;
        }
    }
    saw_alpha && !saw_lower
}

fn is_mixed_or_lower_word(token: &str) -> bool {
    token
        .chars()
        .any(|ch| ch.is_alphabetic() && ch.is_lowercase())
}

fn sentiment_lexicon_columns<'a>(
    value: &'a Value,
    function: &str,
) -> BuiltinResult<(&'a ObjectInstance, &'a Value, &'a Value)> {
    let error = |message: String| text_analytics_error(function, format!("{function}: {message}"));
    let object = match value {
        Value::Object(object) if object.is_class(TABLE_CLASS) => object,
        _ => return Err(error("SentimentLexicon must be a table".into())),
    };
    let variables = table_variables_ref(object)
        .map_err(|err| error(err.to_string()))?
        .ok_or_else(|| error("SentimentLexicon missing Token column".into()))?;
    let token_column = variables
        .fields
        .get("Token")
        .ok_or_else(|| error("SentimentLexicon missing Token column".into()))?;
    let score_column = variables
        .fields
        .get("SentimentScore")
        .ok_or_else(|| error("SentimentLexicon missing SentimentScore column".into()))?;
    Ok((object, token_column, score_column))
}

async fn sentiment_lexicon_from_table(value: &Value) -> BuiltinResult<HashMap<String, f64>> {
    let (_, token_column, score_column) = sentiment_lexicon_columns(value, VADER)?;
    let error = |message: String| sentiment_error(format!("{VADER}: {message}"));
    let tokens = words_from_word_vector(token_column, VADER)?;
    // Gather only the selected score column. A generic gather of the table would
    // duplicate its token/metadata forest before we even know which column is used.
    let gathered_scores = if crate::dispatcher::value_contains_gpu(score_column) {
        Some(
            gather_if_needed_async(score_column)
                .await
                .map_err(|err| error(format!("failed to gather SentimentScore: {err}")))?,
        )
    } else {
        None
    };
    let scores = gathered_scores.as_ref().unwrap_or(score_column);
    let scores = numeric_vector(scores, "SentimentScore")?;
    if tokens.len() != scores.len() {
        return Err(error(
            "SentimentLexicon Token and SentimentScore columns must have equal height".into(),
        ));
    }
    let mut lexicon = HashMap::with_capacity(tokens.len());
    for (token, score) in tokens.into_iter().zip(scores) {
        let token = token.trim().to_owned();
        let lowercase = token.to_ascii_lowercase();
        if token.is_empty() || token != lowercase {
            return Err(error(
                "SentimentLexicon tokens must be nonempty lowercase strings".into(),
            ));
        }
        if !(-4.0..=4.0).contains(&score) {
            return Err(error(
                "SentimentScore values must be finite scalars in [-4, 4]".into(),
            ));
        }
        if !score.is_finite() {
            return Err(error("SentimentScore values must be finite".into()));
        }
        lexicon.insert(token, score);
    }
    Ok(lexicon)
}

fn real_numeric_scalar(value: &Value) -> Option<f64> {
    match value {
        Value::Num(score) => Some(*score),
        Value::Int(score) => Some(score.to_f64()),
        Value::Tensor(tensor) if tensor_utils::is_scalar_tensor(tensor) => tensor
            .numeric_value_at(0)
            .map(NumericScalar::materialize_f64),
        _ => None,
    }
}

fn numeric_vector(value: &Value, column_name: &str) -> BuiltinResult<Vec<f64>> {
    match value {
        Value::Num(value) => Ok(vec![*value]),
        Value::Int(value) => numeric_scalar_value(NumericScalar::from(value.clone()), column_name)
            .map(|value| vec![value]),
        Value::Tensor(tensor) => (0..tensor.len())
            .map(|index| {
                numeric_scalar_value(
                    tensor
                        .numeric_value_at(index)
                        .expect("numeric tensor index remains in bounds"),
                    column_name,
                )
            })
            .collect(),
        Value::Cell(cell) => cell
            .data()
            .iter()
            .map(|item| numeric_scalar(item, column_name))
            .collect(),
        other => Err(sentiment_error(format!(
            "vaderSentimentScores: {column_name} must be numeric, got {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
    }
}

fn numeric_scalar(value: &Value, column_name: &str) -> BuiltinResult<f64> {
    match value {
        Value::Num(value) => Ok(*value),
        Value::Int(value) => numeric_scalar_value(NumericScalar::from(value.clone()), column_name),
        Value::Tensor(tensor) if tensor_utils::is_scalar_tensor(tensor) => numeric_scalar_value(
            tensor
                .numeric_value_at(0)
                .expect("scalar numeric tensor contains one value"),
            column_name,
        ),
        other => Err(sentiment_error(format!(
            "vaderSentimentScores: {column_name} entries must be numeric scalars, got {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
    }
}

fn numeric_scalar_value(value: NumericScalar, column_name: &str) -> BuiltinResult<f64> {
    let integer = match value {
        NumericScalar::F64(value) => return Ok(value),
        NumericScalar::F32(value) => return Ok(f64::from(value)),
        NumericScalar::I8(value) => i128::from(value),
        NumericScalar::I16(value) => i128::from(value),
        NumericScalar::I32(value) => i128::from(value),
        NumericScalar::I64(value) => i128::from(value),
        NumericScalar::U8(value) => i128::from(value),
        NumericScalar::U16(value) => i128::from(value),
        NumericScalar::U32(value) => i128::from(value),
        NumericScalar::U64(value) => i128::from(value),
    };
    if !(-4..=4).contains(&integer) {
        return Err(sentiment_error(format!(
            "vaderSentimentScores: {column_name} integer values must be in [-4, 4]"
        )));
    }
    Ok(integer as f64)
}

fn modifier_ngrams_from_value(value: &Value, option_name: &str) -> BuiltinResult<Vec<Vec<String>>> {
    let mut phrases = match value {
        Value::String(_) | Value::CharArray(_) | Value::Cell(_) => {
            words_from_word_vector(value, "vaderSentimentScores")?
                .into_iter()
                .map(|word| vec![word])
                .collect()
        }
        Value::StringArray(array) => phrases_from_string_array(array),
        other => {
            return Err(sentiment_error(format!(
                "vaderSentimentScores: {option_name} must be a string array, character array, or cell array, got {__vt_other}", __vt_other = crate::value_text!(other)
            )));
        }
    };
    for phrase in &mut phrases {
        for token in phrase.iter_mut() {
            *token = token.trim().to_ascii_lowercase();
        }
        phrase.retain(|token| !token.is_empty());
    }
    phrases.retain(|phrase| !phrase.is_empty());
    if phrases.is_empty() {
        return Err(sentiment_error(format!(
            "vaderSentimentScores: {option_name} must contain at least one word or n-gram"
        )));
    }
    Ok(phrases)
}

fn phrases_from_string_array(array: &StringArray) -> Vec<Vec<String>> {
    if array.data().is_empty() {
        return Vec::new();
    }
    if array.rows <= 1 || array.cols <= 1 {
        return array
            .data()
            .iter()
            .filter_map(|word| word.as_str().map(|word| vec![word.to_owned()]))
            .collect();
    }
    let mut phrases = Vec::with_capacity(array.rows);
    for row in 0..array.rows {
        let mut phrase = Vec::new();
        for col in 0..array.cols {
            let idx = row + col * array.rows;
            if let Some(token) = array.data().get(idx) {
                if let Some(token) = token.as_str() {
                    phrase.push(token.to_owned());
                }
            }
        }
        phrases.push(phrase);
    }
    phrases
}

fn phrase(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|word| word.to_ascii_lowercase())
        .collect()
}

fn tensor_value(data: Vec<f64>, shape: Vec<usize>) -> BuiltinResult<Value> {
    Tensor::new(data, shape)
        .map(Value::Tensor)
        .map_err(|err| sentiment_error(format!("vaderSentimentScores: {err}")))
}

fn sentiment_error(message: impl Into<String>) -> crate::RuntimeError {
    text_analytics_error("vaderSentimentScores", message)
}

static DEFAULT_LEXICON: Lazy<HashMap<String, f64>> = Lazy::new(|| {
    [
        ("abandon", -1.9),
        ("abandoned", -2.0),
        ("abuse", -3.2),
        ("accused", -1.6),
        ("amazing", 2.8),
        ("awesome", 3.1),
        ("awful", -2.9),
        ("bad", -2.5),
        ("best", 3.2),
        ("better", 2.0),
        ("boring", -1.3),
        ("creative", 2.0),
        ("delicious", 2.7),
        ("disappointing", -2.4),
        ("efficiency", 1.8),
        ("excellent", 3.0),
        ("fail", -2.5),
        ("failed", -2.4),
        ("failure", -2.3),
        ("fantastic", 3.2),
        ("good", 1.9),
        ("great", 3.1),
        ("growth", 1.7),
        ("happy", 2.7),
        ("hate", -2.7),
        ("horrible", -2.9),
        ("improved", 2.1),
        ("innovative", 2.2),
        ("joy", 2.5),
        ("like", 1.5),
        ("love", 3.2),
        ("misleading", -2.1),
        ("negative", -1.4),
        ("poor", -2.1),
        ("positive", 1.8),
        ("risk", -1.5),
        ("sad", -2.1),
        ("strong", 1.6),
        ("strengthen", 2.1),
        ("terrible", -3.0),
        ("weak", -1.8),
        ("worst", -3.1),
        ("wrong", -2.1),
    ]
    .into_iter()
    .map(|(token, score)| (token.to_string(), score))
    .collect()
});

static DEFAULT_BOOSTERS: &[&str] = &[
    "absolutely",
    "amazingly",
    "awfully",
    "completely",
    "considerably",
    "decidedly",
    "deeply",
    "especially",
    "exceptionally",
    "extremely",
    "highly",
    "incredibly",
    "majorly",
    "really",
    "remarkably",
    "so",
    "substantially",
    "thoroughly",
    "totally",
    "utterly",
    "very",
];

static DEFAULT_DAMPENERS: &[&str] = &[
    "almost",
    "barely",
    "hardly",
    "kind of",
    "kinda",
    "less",
    "little",
    "marginally",
    "partly",
    "scarcely",
    "slightly",
    "somewhat",
    "sort of",
];

static DEFAULT_NEGATIONS: &[&str] = &[
    "aint", "aren't", "cannot", "can't", "couldn't", "didn't", "doesn't", "don't", "hardly",
    "isn't", "lack", "lacks", "neither", "never", "no", "none", "nor", "not", "nothing", "nowhere",
    "rarely", "scarcely", "wasn't", "weren't", "without", "won't", "wouldn't",
];

#[cfg(test)]
mod tests;
