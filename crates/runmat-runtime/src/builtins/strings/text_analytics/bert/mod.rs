//! `bertTokenizer` and its methods (`encode`, `decode`, `encodeTokens`,
//! `subwordTokenize`, `wordTokenize`), and the pretrained model files that
//! `runmat models install bert` installs.
//!
//! References: https://www.mathworks.com/help/textanalytics/ref/berttokenizer.html
//! and the method pages linked from it.

pub mod pretrained;
pub(crate) mod tokenizer;
pub(crate) mod weights;

#[cfg(test)]
mod tests;

use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, ObjectInstance, StringArray, Tensor, Value};

use crate::builtins::common::tensor::{tensor_values_f64, value_to_tensor};
use crate::builtins::deep_learning::model::bert::{BertOptions, ClassifierHead};
use crate::builtins::strings::core::compat::scalar_text;
use crate::builtins::strings::text_analytics::documents::{
    documents_from_object, TOKENIZED_DOCUMENT_CLASS,
};
use crate::class_registry::model_class::{ModelClass, ModelDisplay};
use crate::context::RuntimeContext;
use crate::{build_runtime_error, gather_if_needed_async, BuiltinResult, RuntimeError};

use pretrained::{BertModel, InstalledBert};
use tokenizer::{Encoded, SpecialTokens, Tokenizer};

pub const BERT_TOKENIZER_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("bertTokenizer");

static CLASS: ModelClass = ModelClass {
    class: BERT_TOKENIZER_CLASS,
    hidden: &[],
    settable: false,
    methods: &[
        "encode",
        "decode",
        "encodeTokens",
        "subwordTokenize",
        "wordTokenize",
    ],
    display: ModelDisplay::Properties,
};

const VOCABULARY_FIELD: &str = "__Vocabulary";

fn error(function: &str, kind: &str, message: impl Into<String>) -> RuntimeError {
    build_runtime_error(format!("{function}: {}", message.into()))
        .with_builtin(function)
        .with_identifier(format!("RunMat:{function}:{kind}"))
        .build()
}

async fn gathered(args: &crate::call::BuiltinArguments) -> BuiltinResult<Vec<Value>> {
    let mut values = Vec::with_capacity(args.len());
    for index in 0..args.len() {
        values.push(gather_if_needed_async(&args[index]).await?);
    }
    Ok(values)
}

/// Text elements of a string array, character vector or cell array of
/// character vectors, with the array's size.
fn texts(value: &Value, function: &str) -> BuiltinResult<(Vec<String>, Vec<usize>)> {
    let invalid = || {
        error(
            function,
            "InvalidInput",
            "text must be a string array, character vector, or cell array of character vectors",
        )
    };
    match value {
        Value::String(_) | Value::CharArray(_) => Ok((
            vec![scalar_text(value, function).map_err(|_| invalid())?],
            vec![1, 1],
        )),
        Value::StringArray(array) => {
            let mut out = Vec::with_capacity(array.data().len());
            for element in array.data() {
                out.push(element.as_str().ok_or_else(invalid)?.to_string());
            }
            Ok((out, array.shape().to_vec()))
        }
        Value::Cell(cell) => {
            let mut out = Vec::with_capacity(cell.data().len());
            for element in cell.data() {
                out.push(scalar_text(element, function).map_err(|_| invalid())?);
            }
            Ok((out, cell.shape().to_vec()))
        }
        _ => Err(invalid()),
    }
}

fn flag(value: &Value, function: &str, name: &str) -> BuiltinResult<bool> {
    let tensor = value_to_tensor(value)
        .map_err(|_| error(function, "InvalidInput", format!("{name} must be 1 or 0")))?;
    match tensor_values_f64(&tensor).as_slice() {
        [v] if *v == 0.0 || *v == 1.0 => Ok(*v == 1.0),
        _ => Err(error(
            function,
            "InvalidInput",
            format!("{name} must be 1 (true) or 0 (false)"),
        )),
    }
}

/// Split trailing name-value pairs from positional inputs. Positional
/// inputs are the leading values up to the first scalar text that names an
/// allowed option.
/// Positional inputs and the (canonical name, value) option pairs after them.
type SplitInputs<'a> = (&'a [Value], Vec<(&'static str, &'a Value)>);

fn split_options<'a>(
    values: &'a [Value],
    allowed: &[&str],
    function: &str,
) -> BuiltinResult<SplitInputs<'a>> {
    let names: Vec<&'static str> = ALL_OPTIONS.to_vec();
    let is_name = |value: &Value| {
        matches!(value, Value::String(_) | Value::CharArray(_))
            && scalar_text(value, function)
                .is_ok_and(|text| allowed.iter().any(|name| name.eq_ignore_ascii_case(&text)))
    };
    let split = (0..values.len())
        .find(|&index| index > 0 && is_name(&values[index]))
        .unwrap_or(values.len());
    let (positional, rest) = values.split_at(split);
    if !rest.len().is_multiple_of(2) {
        return Err(error(
            function,
            "InvalidInput",
            "name-value arguments must come in pairs",
        ));
    }
    let mut options = Vec::new();
    for pair in rest.chunks_exact(2) {
        let text = scalar_text(&pair[0], function)?;
        let Some(name) = names
            .iter()
            .copied()
            .find(|name| name.eq_ignore_ascii_case(&text) && allowed.contains(name))
        else {
            return Err(error(
                function,
                "InvalidInput",
                format!("unknown name-value argument \"{text}\""),
            ));
        };
        options.push((name, &pair[1]));
    }
    Ok((positional, options))
}

const ALL_OPTIONS: [&str; 8] = [
    "IgnoreCase",
    "StripAccents",
    "ContextSize",
    "PaddingToken",
    "StartToken",
    "UnknownToken",
    "SeparatorToken",
    "AddSpecialTokens",
];

// ---------------------------------------------------------------- objects

fn tokenizer_object(
    runtime: Option<&RuntimeContext>,
    tokenizer: &Tokenizer,
) -> BuiltinResult<Value> {
    let text = |value: &str| Value::string(value.to_string());
    let code = |value: usize| Value::Num(value as f64);
    let vocabulary = Value::StringArray(
        StringArray::new(
            tokenizer.vocabulary.clone(),
            vec![tokenizer.vocabulary.len(), 1],
        )
        .map_err(|err| error("bertTokenizer", "InvalidInput", err))?,
    );
    let fields = [
        ("IgnoreCase", Value::Bool(tokenizer.ignore_case)),
        ("StripAccents", Value::Bool(tokenizer.strip_accents)),
        ("PaddingToken", text(&tokenizer.special.padding)),
        ("PaddingCode", code(tokenizer.padding_code())),
        ("StartToken", text(&tokenizer.special.start)),
        ("StartCode", code(tokenizer.start_code())),
        ("UnknownToken", text(&tokenizer.special.unknown)),
        ("UnknownCode", code(tokenizer.unknown_code())),
        ("SeparatorToken", text(&tokenizer.special.separator)),
        ("SeparatorCode", code(tokenizer.separator_code())),
        ("ContextSize", code(tokenizer.context_size)),
        ("NumTokens", code(tokenizer.vocabulary.len())),
        (VOCABULARY_FIELD, vocabulary),
    ];
    let borrowed: Vec<(&str, &Value)> = fields.iter().map(|(name, value)| (*name, value)).collect();
    CLASS.construct(runtime, &borrowed)
}

pub(crate) fn is_bert_tokenizer(value: &Value) -> bool {
    matches!(value, Value::Object(object) if object.is_class(BERT_TOKENIZER_CLASS))
}

fn tokenizer_from_object(object: &ObjectInstance, function: &str) -> BuiltinResult<Tokenizer> {
    let bad = || {
        error(
            function,
            "InvalidInput",
            "the bertTokenizer object is damaged",
        )
    };
    let property = |name: &str| object.properties().get(name).ok_or_else(bad);
    let vocabulary = match property(VOCABULARY_FIELD)? {
        Value::StringArray(array) => array
            .data()
            .iter()
            .map(|element| element.as_str().map(str::to_string).ok_or_else(bad))
            .collect::<BuiltinResult<Vec<_>>>()?,
        _ => return Err(bad()),
    };
    let text = |name: &str| scalar_text(property(name)?, function).map_err(|_| bad());
    let special = SpecialTokens {
        padding: text("PaddingToken")?,
        start: text("StartToken")?,
        unknown: text("UnknownToken")?,
        separator: text("SeparatorToken")?,
    };
    let context = match property("ContextSize")? {
        Value::Num(value) if *value >= 1.0 && value.fract() == 0.0 => *value as usize,
        _ => return Err(bad()),
    };
    Tokenizer::new(
        vocabulary,
        flag(property("IgnoreCase")?, function, "IgnoreCase")?,
        flag(property("StripAccents")?, function, "StripAccents")?,
        context,
        special,
    )
    .map_err(|_| bad())
}

fn tokenizer_argument(values: &[Value], function: &str) -> BuiltinResult<Tokenizer> {
    match values.first() {
        Some(Value::Object(object)) if object.is_class(BERT_TOKENIZER_CLASS) => {
            tokenizer_from_object(object, function)
        }
        _ => Err(error(
            function,
            "InvalidInput",
            "the first input must be a bertTokenizer object",
        )),
    }
}

// --------------------------------------------------------------- outputs

fn row(values: impl IntoIterator<Item = f64>, function: &str) -> BuiltinResult<Value> {
    let data: Vec<f64> = values.into_iter().collect();
    let n = data.len();
    Tensor::new(data, vec![1, n])
        .map(Value::Tensor)
        .map_err(|err| error(function, "InvalidInput", err))
}

fn string_row(values: Vec<String>, function: &str) -> BuiltinResult<Value> {
    let n = values.len();
    StringArray::new(values, vec![1, n])
        .map(Value::StringArray)
        .map_err(|err| error(function, "InvalidInput", err))
}

fn cell(values: Vec<Value>, shape: Vec<usize>, function: &str) -> BuiltinResult<Value> {
    CellArray::new_with_shape(values, shape)
        .map(Value::Cell)
        .map_err(|err| error(function, "InvalidInput", err))
}

fn requested_outputs(runtime: Option<&RuntimeContext>) -> usize {
    crate::output_count::current_output_count_in(runtime).unwrap_or(1)
}

/// Code and segment cells (and, for `encodeTokens`, the word-index output)
/// for a list of encoded sequences.
fn encoded_outputs(
    encoded: Vec<Encoded>,
    shape: Vec<usize>,
    with_index: bool,
    outputs: usize,
    function: &str,
) -> BuiltinResult<Value> {
    let count = encoded.len();
    let mut codes = Vec::with_capacity(count);
    let mut segments = Vec::with_capacity(count);
    let mut indices = Vec::with_capacity(count);
    for sequence in encoded {
        codes.push(row(sequence.codes.iter().map(|c| *c as f64), function)?);
        segments.push(row(sequence.segments.iter().map(|s| *s as f64), function)?);
        indices.push(row(
            sequence
                .words
                .iter()
                .map(|word| word.map_or(f64::NAN, |w| w as f64)),
            function,
        )?);
    }
    let codes = cell(codes, shape.clone(), function)?;
    if outputs <= 1 {
        return Ok(codes);
    }
    let segments = cell(segments, shape.clone(), function)?;
    if outputs == 2 || !with_index {
        return Ok(Value::output_list(vec![codes, segments]));
    }
    let index = if count == 1 {
        indices.pop().expect("one sequence")
    } else {
        cell(indices, shape, function)?
    };
    Ok(Value::output_list(vec![codes, segments, index]))
}

fn add_special_tokens(options: &[(&str, &Value)], function: &str) -> BuiltinResult<bool> {
    let mut add = true;
    for (name, value) in options {
        if *name == "AddSpecialTokens" {
            add = flag(value, function, "AddSpecialTokens")?;
        }
    }
    Ok(add)
}

/// Text inputs of `encode` and `subwordTokenize`: one or two text arrays of
/// the same size.
/// Each text with its optional second segment, and the input shape.
type TextPairs = (Vec<(String, Option<String>)>, Vec<usize>);

fn text_pairs(positional: &[Value], function: &str) -> BuiltinResult<TextPairs> {
    match positional {
        [_, first] => {
            let (texts, shape) = texts(first, function)?;
            Ok((texts.into_iter().map(|t| (t, None)).collect(), shape))
        }
        [_, first, second] => {
            let (a, shape) = texts(first, function)?;
            let (b, _) = texts(second, function)?;
            if a.len() != b.len() {
                return Err(error(
                    function,
                    "InvalidInput",
                    "the two text inputs must have the same size",
                ));
            }
            Ok((a.into_iter().zip(b.into_iter().map(Some)).collect(), shape))
        }
        _ => Err(error(
            function,
            "InvalidInput",
            "expected a tokenizer and one or two text inputs",
        )),
    }
}

// --------------------------------------------------------------- builtins

#[runtime_builtin(
    name = "bertTokenizer",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::text_analytics::bert"
)]
async fn bert_tokenizer_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const F: &str = "bertTokenizer";
    let values = gathered(&args).await?;
    let (positional, options) = split_options(&values, &ALL_OPTIONS[..7], F)?;
    let [vocabulary] = positional else {
        return Err(error(
            F,
            "InvalidInput",
            "expected a vocabulary and name-value arguments",
        ));
    };
    let (vocabulary, _) = texts(vocabulary, F)?;
    let mut ignore_case = true;
    let mut strip_accents = true;
    let mut context = 512usize;
    let mut special = SpecialTokens::default();
    for (name, value) in options {
        match name {
            "IgnoreCase" => ignore_case = flag(value, F, name)?,
            "StripAccents" => strip_accents = flag(value, F, name)?,
            "ContextSize" => {
                let tensor = value_to_tensor(value).map_err(|_| {
                    error(F, "InvalidInput", "ContextSize must be a positive integer")
                })?;
                context = match tensor_values_f64(&tensor).as_slice() {
                    [v] if *v >= 1.0 && v.fract() == 0.0 && v.is_finite() => *v as usize,
                    _ => {
                        return Err(error(
                            F,
                            "InvalidInput",
                            "ContextSize must be a positive integer",
                        ))
                    }
                };
            }
            token => {
                let text = scalar_text(value, F).map_err(|_| {
                    error(
                        F,
                        "InvalidInput",
                        format!("{token} must be a string scalar"),
                    )
                })?;
                match token {
                    "PaddingToken" => special.padding = text,
                    "StartToken" => special.start = text,
                    "UnknownToken" => special.unknown = text,
                    _ => special.separator = text,
                }
            }
        }
    }
    let tokenizer = Tokenizer::new(vocabulary, ignore_case, strip_accents, context, special)
        .map_err(|err| error(F, "InvalidVocabulary", err))?;
    tokenizer_object(runtime.as_ref(), &tokenizer)
}

/// `[tokenCodes,segments] = encode(tokenizer,str[,str2],AddSpecialTokens=tf)`,
/// reached from the shared `encode` builtin when its first input is a
/// bertTokenizer.
pub(crate) async fn encode_with_tokenizer(
    runtime: Option<&RuntimeContext>,
    args: &crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const F: &str = "encode";
    let values = gathered(args).await?;
    let tokenizer = tokenizer_argument(&values, F)?;
    let (positional, options) = split_options(&values, &["AddSpecialTokens"], F)?;
    let add = add_special_tokens(&options, F)?;
    let (pairs, shape) = text_pairs(positional, F)?;
    let encoded = pairs
        .iter()
        .map(|(a, b)| tokenizer.encode_text(a, b.as_deref(), add))
        .collect();
    encoded_outputs(encoded, shape, false, requested_outputs(runtime), F)
}

#[runtime_builtin(
    name = "subwordTokenize",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::text_analytics::bert"
)]
async fn subword_tokenize_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    const F: &str = "subwordTokenize";
    let values = gathered(&args).await?;
    let tokenizer = tokenizer_argument(&values, F)?;
    let (positional, options) = split_options(&values, &["AddSpecialTokens"], F)?;
    let add = add_special_tokens(&options, F)?;
    let (pairs, shape) = text_pairs(positional, F)?;
    let mut out = Vec::with_capacity(pairs.len());
    for (a, b) in &pairs {
        let encoded = tokenizer.encode_text(a, b.as_deref(), add);
        let tokens = encoded
            .codes
            .iter()
            .map(|code| tokenizer.token(*code).unwrap_or_default().to_string())
            .collect();
        out.push(string_row(tokens, F)?);
    }
    cell(out, shape, F)
}

#[runtime_builtin(
    name = "wordTokenize",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::text_analytics::bert"
)]
async fn word_tokenize_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    const F: &str = "wordTokenize";
    let values = gathered(&args).await?;
    let tokenizer = tokenizer_argument(&values, F)?;
    let [_, text] = values.as_slice() else {
        return Err(error(F, "InvalidInput", "expected a tokenizer and text"));
    };
    let (texts, shape) = texts(text, F)?;
    let mut out = Vec::with_capacity(texts.len());
    for text in &texts {
        out.push(string_row(tokenizer.words(text), F)?);
    }
    cell(out, shape, F)
}

/// Word sequences of an `encodeTokens` input: each tokenizedDocument is one
/// sequence; a string array or cell array of character vectors is one
/// sequence of words.
fn token_sequences(value: &Value, function: &str) -> BuiltinResult<(Vec<Vec<String>>, Vec<usize>)> {
    match value {
        Value::Object(object) if object.is_class(TOKENIZED_DOCUMENT_CLASS) => {
            let documents = documents_from_object(object, function)?;
            let n = documents.len();
            Ok((documents, vec![n, 1]))
        }
        _ => {
            let (words, _) = texts(value, function)?;
            Ok((vec![words], vec![1, 1]))
        }
    }
}

#[runtime_builtin(
    name = "encodeTokens",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::text_analytics::bert"
)]
async fn encode_tokens_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const F: &str = "encodeTokens";
    let values = gathered(&args).await?;
    let tokenizer = tokenizer_argument(&values, F)?;
    let (positional, options) = split_options(&values, &["AddSpecialTokens"], F)?;
    let add = add_special_tokens(&options, F)?;
    let (first, shape) = match positional {
        [_, first] | [_, first, _] => token_sequences(first, F)?,
        _ => {
            return Err(error(
                F,
                "InvalidInput",
                "expected a tokenizer and one or two token inputs",
            ))
        }
    };
    let second = match positional {
        [_, _, second] => {
            let (second, _) = token_sequences(second, F)?;
            if second.len() != first.len() {
                return Err(error(
                    F,
                    "InvalidInput",
                    "the two token inputs must have the same number of documents",
                ));
            }
            Some(second)
        }
        _ => None,
    };
    let encoded = first
        .iter()
        .enumerate()
        .map(|(index, words)| {
            tokenizer.encode_words(words, second.as_ref().map(|s| s[index].as_slice()), add)
        })
        .collect();
    encoded_outputs(encoded, shape, true, requested_outputs(runtime.as_ref()), F)
}

#[runtime_builtin(
    name = "decode",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::text_analytics::bert"
)]
async fn decode_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    const F: &str = "decode";
    let values = gathered(&args).await?;
    let tokenizer = tokenizer_argument(&values, F)?;
    let [_, codes] = values.as_slice() else {
        return Err(error(
            F,
            "InvalidInput",
            "expected a tokenizer and token codes",
        ));
    };
    let decode_one = |value: &Value| -> BuiltinResult<String> {
        let tensor = value_to_tensor(value).map_err(|_| {
            error(
                F,
                "InvalidInput",
                "token codes must be a vector of positive integers",
            )
        })?;
        if tensor.shape().iter().filter(|extent| **extent != 1).count() > 1 {
            return Err(error(F, "InvalidInput", "token codes must be a vector"));
        }
        let mut list = Vec::new();
        for code in tensor_values_f64(&tensor) {
            if !(code >= 1.0 && code.fract() == 0.0 && code.is_finite()) {
                return Err(error(
                    F,
                    "InvalidInput",
                    "token codes must be positive integers",
                ));
            }
            list.push(code as usize);
        }
        tokenizer.decode(&list).map_err(|code| {
            error(
                F,
                "InvalidInput",
                format!(
                    "token code {code} exceeds the vocabulary size {}",
                    tokenizer.vocabulary.len()
                ),
            )
        })
    };
    // A code vector decodes to a 1-by-1 string array, the same value the
    // `string` builtin returns, so it displays as `str = "..."`.
    let (decoded, shape) = match codes {
        Value::Cell(cells) => (
            cells
                .data()
                .iter()
                .map(decode_one)
                .collect::<BuiltinResult<Vec<_>>>()?,
            cells.shape().to_vec(),
        ),
        other => (vec![decode_one(other)?], vec![1, 1]),
    };
    StringArray::new(decoded, shape)
        .map(Value::StringArray)
        .map_err(|err| error(F, "InvalidInput", err))
}

// ------------------------------------------------------------------ network

/// The BERT dlnetwork for an admitted install, with its weights in the
/// layers.
fn network_from_installed(
    model: &BertModel,
    installed: &InstalledBert,
    options: &crate::builtins::deep_learning::model::bert::BertOptions,
) -> BuiltinResult<Value> {
    use crate::builtins::deep_learning::model::bert::{network, BertShape};
    let shape = BertShape {
        layers: model.layers,
        hidden: model.hidden,
        heads: model.heads,
        intermediate: model.intermediate,
        vocabulary: model.vocabulary,
        max_positions: installed.max_positions,
        segment_types: installed.segment_types,
    };
    network(&shape, options, &mut |key| {
        installed
            .arrays
            .get(key)
            .map(|array| array.values(&installed.weights))
            .unwrap_or_default()
    })
}

/// Read and admit an installed model from its folder.
fn read_installed(model: &BertModel) -> BuiltinResult<InstalledBert> {
    const F: &str = "bert";
    let dir = pretrained::bert_model_dir(&pretrained::model_root(), model);
    let read = |name: &str| {
        runmat_filesystem::read(dir.join(name)).map_err(|_| {
            error(
                F,
                "ModelNotInstalled",
                format!(
                    "the BERT model \"{}\" is not installed in {}. Install it with `runmat models install bert --model {}`.",
                    model.name,
                    dir.display(),
                    model.name
                ),
            )
        })
    };
    let config = read(pretrained::CONFIG_FILE)?;
    let vocabulary = read(pretrained::VOCABULARY_FILE)?;
    let weights = read(pretrained::WEIGHTS_FILE)?;
    pretrained::admit_bert_files(model, &config, &vocabulary, weights).map_err(|detail| {
        error(
            F,
            "InvalidModel",
            format!(
                "the installed BERT model \"{}\" is not usable: {detail}. Reinstall it with `runmat models install bert --model {} --force`.",
                model.name, model.name
            ),
        )
    })
}

/// Name-value arguments of `bert`.
struct BertArguments {
    model: String,
    /// `NumClasses` when `Head` is "document-classifier".
    classifier: Option<usize>,
    dropout: f64,
    attention_dropout: f64,
}

fn bert_arguments(values: &[Value]) -> BuiltinResult<BertArguments> {
    use crate::builtins::deep_learning::model::bert::DEFAULT_DROPOUT;
    const F: &str = "bert";
    if !values.len().is_multiple_of(2) {
        return Err(error(
            F,
            "InvalidInput",
            "name-value arguments must come in pairs",
        ));
    }
    let mut out = BertArguments {
        model: "base".to_string(),
        classifier: None,
        dropout: DEFAULT_DROPOUT,
        attention_dropout: DEFAULT_DROPOUT,
    };
    let mut classifier = false;
    let mut classes = 2usize;
    let text = |value: &Value, name: &str| {
        scalar_text(value, F)
            .map_err(|_| error(F, "InvalidInput", format!("{name} must be a string scalar")))
    };
    let number = |value: &Value, name: &str| -> BuiltinResult<f64> {
        match value_to_tensor(value).map(|tensor| tensor_values_f64(&tensor)) {
            Ok(values) if values.len() == 1 => Ok(values[0]),
            _ => Err(error(
                F,
                "InvalidInput",
                format!("{name} must be a numeric scalar"),
            )),
        }
    };
    let probability = |value: &Value, name: &str| -> BuiltinResult<f64> {
        let p = number(value, name)?;
        if !(0.0..1.0).contains(&p) {
            return Err(error(
                F,
                "InvalidInput",
                format!("{name} must be a scalar in the range [0, 1); found {p}"),
            ));
        }
        Ok(p)
    };
    for pair in values.chunks_exact(2) {
        let option = scalar_text(&pair[0], F)
            .map_err(|_| error(F, "InvalidInput", "expected Name=Value options"))?;
        match option.to_ascii_lowercase().as_str() {
            "model" => out.model = text(&pair[1], "Model")?.to_ascii_lowercase(),
            "head" => {
                let head = text(&pair[1], "Head")?.to_ascii_lowercase();
                classifier = match head.as_str() {
                    "none" => false,
                    "document-classifier" => true,
                    _ => {
                        return Err(error(
                            F,
                            "InvalidInput",
                            format!(
                                "Head must be \"none\" or \"document-classifier\"; found \"{head}\""
                            ),
                        ))
                    }
                };
            }
            "numclasses" => {
                let n = number(&pair[1], "NumClasses")?;
                if n.fract() != 0.0 || n < 1.0 || !n.is_finite() {
                    return Err(error(
                        F,
                        "InvalidInput",
                        format!("NumClasses must be a positive integer; found {n}"),
                    ));
                }
                classes = n as usize;
            }
            "dropoutprobability" => out.dropout = probability(&pair[1], "DropoutProbability")?,
            "attentiondropoutprobability" => {
                out.attention_dropout = probability(&pair[1], "AttentionDropoutProbability")?
            }
            _ => {
                return Err(error(
                    F,
                    "InvalidInput",
                    format!("unknown name-value argument \"{option}\""),
                ))
            }
        }
    }
    out.classifier = classifier.then_some(classes);
    Ok(out)
}

/// Glorot-uniform initial weights of the classifier's fully connected layer
/// (NumClasses-by-hidden), drawn from the session random stream as
/// `fullyConnectedLayer`'s default initializer is.
async fn classifier_weights(
    runtime: Option<&RuntimeContext>,
    classes: usize,
    hidden: usize,
) -> BuiltinResult<Vec<f64>> {
    use crate::builtins::common::random::{acquire_turn, generate_uniform};
    let mut turn = acquire_turn(runtime, "bert").await?;
    let bound = (6.0 / (classes + hidden) as f64).sqrt();
    Ok(generate_uniform(&mut turn, classes * hidden, "bert")?
        .into_iter()
        .map(|unit| bound * (2.0 * unit - 1.0))
        .collect())
}

/// `[net, tokenizer] = bert` and `bert(Name=Value)`.
#[runtime_builtin(
    name = "bert",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::text_analytics::bert"
)]
async fn bert_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const F: &str = "bert";
    let outputs = requested_outputs(runtime.as_ref());
    if outputs > 2 {
        return Err(error(
            F,
            "InvalidInput",
            "bert returns at most a network and tokenizer",
        ));
    }
    let values = gathered(&args).await?;
    let arguments = bert_arguments(&values)?;
    let name = arguments.model.clone();
    let lookup = if name == "multilingual-cased" {
        "multilingual"
    } else {
        name.as_str()
    };
    let model = pretrained::bert_model(lookup).ok_or_else(|| {
        error(
            F,
            "InvalidModel",
            format!(
                "Model must be \"base\", \"tiny\", \"mini\", \"small\", \"large\" or \"multilingual-cased\"; found \"{name}\""
            ),
        )
    })?;
    let installed = read_installed(model)?;
    let classifier = match arguments.classifier {
        Some(classes) => Some(ClassifierHead {
            classes,
            weights: classifier_weights(runtime.as_ref(), classes, model.hidden).await?,
        }),
        None => None,
    };
    let options = BertOptions {
        dropout: arguments.dropout,
        attention_dropout: arguments.attention_dropout,
        classifier,
    };
    let net = network_from_installed(model, &installed, &options)?;
    if outputs <= 1 {
        return Ok(net);
    }
    let tokenizer = tokenizer_object(runtime.as_ref(), &installed.tokenizer)?;
    Ok(Value::output_list(vec![net, tokenizer]))
}
