//! MATLAB-compatible standalone `normalizeWords` helper.

use runmat_builtins::NORMALIZE_WORDS_ERROR_INVALID_INPUT;
use runmat_macros::runtime_builtin;
use runmat_value::{CharArray, StringArray, Value};

use crate::builtins::strings::common::text_input_admission;
use crate::builtins::strings::common::{
    char_row_to_string_slice, contains_numeric_or_resident_text_input, scalar_text_input,
};
use crate::builtins::strings::text_analytics::documents::{
    tokenized_document_language, transform_tokenized_document, DocumentTokenType,
    TOKENIZED_DOCUMENT_CLASS,
};
use crate::{build_runtime_error, gather_if_needed_async, make_cell_with_shape, BuiltinResult};

fn normalize_error(message: impl Into<String>) -> crate::RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin("normalizeWords");
    if let Some(identifier) = NORMALIZE_WORDS_ERROR_INVALID_INPUT.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runtime_builtin(
    name = "normalizeWords",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::text_analytics::normalize",
    context = true
)]
async fn normalize_words_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if args.iter().any(contains_numeric_or_resident_text_input) {
        return Err(normalize_error(
            "normalizeWords: inputs and option values must be text or tokenizedDocument objects",
        ));
    }
    let (words, options) = parse_args(runtime.as_ref(), args).await?;
    normalize_words_value(runtime.as_ref(), words, options)
}

async fn parse_args(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<(Value, NormalizeOptions)> {
    if args.is_empty() {
        return Err(normalize_error(
            "normalizeWords: expected words input and optional name-value pairs",
        ));
    }
    if !(args.len() - 1).is_multiple_of(2) {
        return Err(normalize_error(
            "normalizeWords: name-value options must appear in pairs",
        ));
    }

    let words = gather_if_needed_async(&args[0]).await.map_err(|err| {
        normalize_error(format!(
            "normalizeWords: failed to gather words input: {err}"
        ))
    })?;
    let mut options = NormalizeOptions::default();
    let mut idx = 1;
    while idx < args.len() {
        let name = gather_if_needed_async(&args[idx]).await.map_err(|err| {
            normalize_error(format!(
                "normalizeWords: failed to gather option name: {err}"
            ))
        })?;
        let value = gather_if_needed_async(&args[idx + 1])
            .await
            .map_err(|err| {
                normalize_error(format!(
                    "normalizeWords: failed to gather option value: {err}"
                ))
            })?;
        let name = scalar_text_input(&name, runtime, |runtime, cause| {
            text_input_admission("normalizeWords", runtime, cause)
        })?
        .ok_or_else(|| normalize_error("normalizeWords: expected text option"))?;
        if name.as_str().eq_ignore_ascii_case("language") {
            let value = scalar_text_input(&value, runtime, |runtime, cause| {
                text_input_admission("normalizeWords", runtime, cause)
            })?
            .ok_or_else(|| normalize_error("normalizeWords: expected text language"))?;
            options.language = Language::parse(value.as_str())?;
            options.language_explicit = true;
        } else if name.as_str().eq_ignore_ascii_case("style") {
            let value = scalar_text_input(&value, runtime, |runtime, cause| {
                text_input_admission("normalizeWords", runtime, cause)
            })?
            .ok_or_else(|| normalize_error("normalizeWords: expected text style"))?;
            options.style = Style::parse(value.as_str())?;
        } else {
            return Err(normalize_error(format!(
                "normalizeWords: unsupported option '{}'",
                name.as_str()
            )));
        }
        idx += 2;
    }
    Ok((words, options))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NormalizeOptions {
    language: Language,
    language_explicit: bool,
    style: Style,
}

impl Default for NormalizeOptions {
    fn default() -> Self {
        Self {
            language: Language::English,
            language_explicit: false,
            style: Style::Stem,
        }
    }
}

impl NormalizeOptions {
    fn validate_standalone(self) -> BuiltinResult<()> {
        if self.style == Style::Lemma && self.language == Language::German {
            return Err(normalize_error(
                "normalizeWords: Style 'lemma' for standalone words supports English only; use tokenizedDocument for Japanese or Korean lemmatization",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Language {
    English,
    German,
}

impl Language {
    fn parse(value: &str) -> BuiltinResult<Self> {
        if value.eq_ignore_ascii_case("en") {
            Ok(Self::English)
        } else if value.eq_ignore_ascii_case("de") {
            Ok(Self::German)
        } else if value.eq_ignore_ascii_case("ja") || value.eq_ignore_ascii_case("ko") {
            Err(normalize_error(
                "normalizeWords: standalone word input supports Language 'en' or 'de'; use tokenizedDocument for Japanese or Korean",
            ))
        } else {
            Err(normalize_error(format!(
                "normalizeWords: Language must be 'en' or 'de', got '{value}'"
            )))
        }
    }

    fn parse_document_language(value: &str) -> BuiltinResult<Self> {
        if value.eq_ignore_ascii_case("en") {
            Ok(Self::English)
        } else if value.eq_ignore_ascii_case("de") {
            Ok(Self::German)
        } else if value.eq_ignore_ascii_case("ja") || value.eq_ignore_ascii_case("ko") {
            Err(normalize_error(
                "normalizeWords: Japanese and Korean tokenizedDocument normalization requires MeCab-compatible token details and remains tracked",
            ))
        } else {
            Err(normalize_error(format!(
                "normalizeWords: unsupported tokenizedDocument language '{value}'"
            )))
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Style {
    Stem,
    Lemma,
}

impl Style {
    fn parse(value: &str) -> BuiltinResult<Self> {
        if value.eq_ignore_ascii_case("stem") {
            Ok(Self::Stem)
        } else if value.eq_ignore_ascii_case("lemma") {
            Ok(Self::Lemma)
        } else {
            Err(normalize_error(format!(
                "normalizeWords: Style must be 'stem' or 'lemma', got '{value}'"
            )))
        }
    }
}

fn normalize_words_value(
    runtime: Option<&crate::context::RuntimeContext>,
    value: Value,
    options: NormalizeOptions,
) -> BuiltinResult<Value> {
    match value {
        Value::String(text) => {
            options.validate_standalone()?;
            Ok(Value::string(normalize_element(&text, options)?))
        }
        Value::StringArray(array) => {
            options.validate_standalone()?;
            let data = array
                .data()
                .iter()
                .map(|text| normalize_element(text, options))
                .collect::<BuiltinResult<Vec<_>>>()?;
            StringArray::from_elements_unbounded(data, array.shape().to_vec())
                .map(Value::StringArray)
                .map_err(|err| normalize_error(format!("normalizeWords: {err}")))
        }
        Value::CharArray(array) => {
            options.validate_standalone()?;
            let rows = (0..array.rows)
                .map(|row| {
                    let text = char_row_to_string_slice(array.data(), array.cols, row)
                        .map_err(|err| normalize_error(format!("normalizeWords: {err}")))?;
                    normalize_word_or_missing(
                        &text,
                        options,
                    )
                })
                .collect::<BuiltinResult<Vec<_>>>()?;
            char_rows(rows)
        }
        Value::Cell(cell) => {
            options.validate_standalone()?;
            let shape = cell.shape().to_vec();
            let data = cell
                .data()
                .iter()
                .map(|item| normalize_cell_item(item, options))
                .collect::<BuiltinResult<Vec<_>>>()?;
            make_cell_with_shape(data, shape).map_err(|err| normalize_error(err.to_string()))
        }
        Value::Object(object) if object.is_class(TOKENIZED_DOCUMENT_CLASS) => {
            normalize_tokenized_document(runtime, &object, options)
        }
        Value::Object(object) => Err(normalize_error(format!(
            "normalizeWords: expected tokenizedDocument object, got {}",
            object.class_name()
        ))),
        other => Err(normalize_error(format!(
            "normalizeWords: expected string scalar/array, character vector/array, or cell text input, got {__vt_other}", __vt_other = crate::value_text!(other)
        ))),
    }
}

fn normalize_tokenized_document(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &runmat_value::ObjectInstance,
    mut options: NormalizeOptions,
) -> BuiltinResult<Value> {
    if options.language_explicit {
        return Err(normalize_error(
            "normalizeWords: tokenizedDocument input uses document Language metadata; the Language option is only supported for standalone words",
        ));
    }
    options.language = Language::parse_document_language(&tokenized_document_language(object))?;
    transform_tokenized_document(runtime, object, "normalizeWords", |token, token_type| {
        if matches!(
            token_type,
            DocumentTokenType::Letters | DocumentTokenType::Other
        ) {
            Ok(Some(normalize_word(token, options)))
        } else {
            Ok(Some(token.to_string()))
        }
    })
}

fn normalize_cell_item(value: &Value, options: NormalizeOptions) -> BuiltinResult<Value> {
    match value {
        Value::String(text) => Ok(Value::string(normalize_element(text, options)?)),
        Value::StringArray(array) if array.data().len() == 1 => Ok(Value::StringArray(
            StringArray::from_elements_unbounded(
                vec![normalize_element(&array.data()[0], options)?],
                array.shape().to_vec(),
            )
            .map_err(|err| normalize_error(format!("normalizeWords: {err}")))?,
        )),
        Value::CharArray(array) if array.rows <= 1 => {
            let text = if array.rows == 0 {
                String::new()
            } else {
                char_row_to_string_slice(array.data(), array.cols, 0)
                    .map_err(|err| normalize_error(format!("normalizeWords: {err}")))?
            };
            Ok(Value::CharArray(CharArray::new_row(&normalize_word_or_missing(
                &text, options,
            )?)))
        }
        other => Err(normalize_error(format!(
            "normalizeWords: cell elements must be string scalars or character vectors, got {__vt_other}", __vt_other = crate::value_text!(other)
        ))),
    }
}

fn normalize_word_or_missing(text: &str, options: NormalizeOptions) -> BuiltinResult<String> {
    let trimmed = text.trim();
    if trimmed.split_whitespace().nth(1).is_some() {
        return Err(normalize_error(format!(
            "normalizeWords: each input element must contain a single word, got '{trimmed}'"
        )));
    }
    Ok(normalize_word(trimmed, options))
}

fn normalize_word(word: &str, options: NormalizeOptions) -> String {
    if !word.chars().any(|ch| ch.is_alphabetic()) {
        return word.to_string();
    }
    match (options.language, options.style) {
        (Language::English, Style::Stem) => porter_stem(&word.to_ascii_lowercase()),
        (Language::English, Style::Lemma) => english_lemma(&word.to_ascii_lowercase()),
        (Language::German, Style::Stem) => german_stem(&word.to_lowercase()),
        (Language::German, Style::Lemma) => word.to_string(),
    }
}

fn char_rows(rows: Vec<String>) -> BuiltinResult<Value> {
    let row_count = rows.len();
    let cols = rows
        .iter()
        .map(|row| row.encode_utf16().count())
        .max()
        .unwrap_or(0);
    let mut data = Vec::with_capacity(row_count * cols);
    for row in rows {
        let mut units = row.encode_utf16().collect::<Vec<_>>();
        units.resize(cols, b' ' as u16);
        data.extend(units.into_iter().map(runmat_value::Utf16CodeUnit::from_raw));
    }
    CharArray::from_code_units(data, row_count, cols)
        .map(Value::CharArray)
        .map_err(|err| normalize_error(format!("normalizeWords: {err}")))
}

pub(in crate::builtins::strings::text_analytics) fn english_lemma(word: &str) -> String {
    match word {
        "am" | "are" | "is" | "was" | "were" | "be" | "been" | "being" => "be".to_string(),
        "has" | "had" | "having" => "have".to_string(),
        "does" | "did" | "done" | "doing" => "do".to_string(),
        "ran" => "run".to_string(),
        "children" => "child".to_string(),
        "men" => "man".to_string(),
        "women" => "woman".to_string(),
        "mice" => "mouse".to_string(),
        "geese" => "goose".to_string(),
        "teeth" => "tooth".to_string(),
        "feet" => "foot".to_string(),
        "better" | "best" => "good".to_string(),
        "worse" | "worst" => "bad".to_string(),
        _ => english_lemma_rules(word),
    }
}

fn english_lemma_rules(word: &str) -> String {
    if word.len() <= 3 {
        return word.to_string();
    }
    if let Some(base) = word.strip_suffix("ies") {
        if base.len() > 1 {
            return format!("{base}y");
        }
    }
    if let Some(base) = word.strip_suffix("ves") {
        if base.len() > 1 {
            return format!("{base}f");
        }
    }
    if let Some(base) = word.strip_suffix("ing") {
        if base.len() >= 3 {
            return undouble_final_consonant(base);
        }
    }
    if let Some(base) = word.strip_suffix("ed") {
        if base.len() >= 3 {
            return undouble_final_consonant(base);
        }
    }
    if let Some(base) = word.strip_suffix("es") {
        if base.len() >= 3 {
            return base.to_string();
        }
    }
    if let Some(base) = word.strip_suffix('s') {
        if base.len() >= 3 && !base.ends_with('s') {
            return base.to_string();
        }
    }
    word.to_string()
}

fn undouble_final_consonant(text: &str) -> String {
    let mut chars = text.chars().collect::<Vec<_>>();
    if chars.len() >= 2 {
        let last = chars[chars.len() - 1];
        let prev = chars[chars.len() - 2];
        if last == prev && is_consonant_char(last) && !matches!(last, 's' | 'z' | 'l') {
            chars.pop();
        }
    }
    chars.into_iter().collect()
}

fn german_stem(word: &str) -> String {
    let mut stem = word
        .replace('ä', "a")
        .replace('ö', "o")
        .replace('ü', "u")
        .replace('ß', "ss");
    if stem.len() <= 3 {
        return stem;
    }
    for suffix in [
        "heiten", "keit", "lich", "isch", "ern", "em", "er", "en", "es", "e", "s",
    ] {
        if stem.ends_with(suffix) && stem.len() > suffix.len() + 2 {
            let keep = stem.len() - suffix.len();
            stem.truncate(keep);
            break;
        }
    }
    stem
}

fn porter_stem(word: &str) -> String {
    if word.len() <= 2 {
        return word.to_string();
    }
    let mut stem = word.to_string();
    porter_step_1a(&mut stem);
    porter_step_1b(&mut stem);
    porter_step_1c(&mut stem);
    porter_step_2(&mut stem);
    porter_step_3(&mut stem);
    porter_step_4(&mut stem);
    porter_step_5(&mut stem);
    stem
}

fn porter_step_1a(stem: &mut String) {
    if replace_suffix(stem, "sses", "ss") {
        return;
    }
    if replace_suffix(stem, "ies", "i") || stem.ends_with("ss") {
        return;
    }
    if stem.ends_with('s') {
        stem.pop();
    }
}

fn porter_step_1b(stem: &mut String) {
    if stem.ends_with("eed") {
        let base = &stem[..stem.len() - 3];
        if measure(base) > 0 {
            stem.truncate(stem.len() - 1);
        }
        return;
    }
    let mut changed = false;
    if stem.ends_with("ed") {
        let base = &stem[..stem.len() - 2];
        if contains_vowel(base) {
            stem.truncate(stem.len() - 2);
            changed = true;
        }
    } else if stem.ends_with("ing") {
        let base = &stem[..stem.len() - 3];
        if contains_vowel(base) {
            stem.truncate(stem.len() - 3);
            changed = true;
        }
    }
    if changed {
        if stem.ends_with("at") || stem.ends_with("bl") || stem.ends_with("iz") {
            stem.push('e');
        } else if ends_double_consonant(stem)
            && !matches!(stem.chars().last(), Some('l' | 's' | 'z'))
        {
            stem.pop();
        } else if measure(stem) == 1 && cvc(stem) {
            stem.push('e');
        }
    }
}

fn porter_step_1c(stem: &mut String) {
    if stem.ends_with('y') {
        let base = &stem[..stem.len() - 1];
        if contains_vowel(base) {
            stem.pop();
            stem.push('i');
        }
    }
}

fn porter_step_2(stem: &mut String) {
    for (suffix, replacement) in [
        ("ational", "ate"),
        ("tional", "tion"),
        ("enci", "ence"),
        ("anci", "ance"),
        ("izer", "ize"),
        ("abli", "able"),
        ("alli", "al"),
        ("entli", "ent"),
        ("eli", "e"),
        ("ousli", "ous"),
        ("ization", "ize"),
        ("ation", "ate"),
        ("ator", "ate"),
        ("alism", "al"),
        ("iveness", "ive"),
        ("fulness", "ful"),
        ("ousness", "ous"),
        ("aliti", "al"),
        ("iviti", "ive"),
        ("biliti", "ble"),
        ("logi", "log"),
    ] {
        if replace_suffix_if_measure(stem, suffix, replacement, 0) {
            return;
        }
    }
}

fn porter_step_3(stem: &mut String) {
    for (suffix, replacement) in [
        ("icate", "ic"),
        ("ative", ""),
        ("alize", "al"),
        ("iciti", "ic"),
        ("ical", "ic"),
        ("ful", ""),
        ("ness", ""),
    ] {
        if replace_suffix_if_measure(stem, suffix, replacement, 0) {
            return;
        }
    }
}

fn porter_step_4(stem: &mut String) {
    for suffix in [
        "ement", "ance", "ence", "able", "ible", "ment", "ant", "ent", "ism", "ate", "iti", "ous",
        "ive", "ize", "al", "er", "ic",
    ] {
        if stem.ends_with(suffix) {
            let base = &stem[..stem.len() - suffix.len()];
            if measure(base) > 1 {
                stem.truncate(base.len());
            }
            return;
        }
    }
    if stem.ends_with("ion") {
        let base = &stem[..stem.len() - 3];
        if measure(base) > 1 && matches!(base.chars().last(), Some('s' | 't')) {
            stem.truncate(base.len());
        }
    }
}

fn porter_step_5(stem: &mut String) {
    if stem.ends_with('e') {
        let base = &stem[..stem.len() - 1];
        let m = measure(base);
        if m > 1 || (m == 1 && !cvc(base)) {
            stem.truncate(base.len());
        }
    }
    if measure(stem) > 1 && stem.ends_with("ll") {
        stem.pop();
    }
}

fn replace_suffix(stem: &mut String, suffix: &str, replacement: &str) -> bool {
    if stem.ends_with(suffix) {
        let base_len = stem.len() - suffix.len();
        stem.truncate(base_len);
        stem.push_str(replacement);
        true
    } else {
        false
    }
}

fn replace_suffix_if_measure(
    stem: &mut String,
    suffix: &str,
    replacement: &str,
    min_measure: usize,
) -> bool {
    if stem.ends_with(suffix) {
        let base = &stem[..stem.len() - suffix.len()];
        if measure(base) > min_measure {
            let base_len = base.len();
            stem.truncate(base_len);
            stem.push_str(replacement);
        }
        true
    } else {
        false
    }
}

fn measure(word: &str) -> usize {
    let chars = word.chars().collect::<Vec<_>>();
    let mut count = 0;
    let mut prev_vowel = false;
    for idx in 0..chars.len() {
        let vowel = is_vowel(&chars, idx);
        if !vowel && prev_vowel {
            count += 1;
        }
        prev_vowel = vowel;
    }
    count
}

fn contains_vowel(word: &str) -> bool {
    let chars = word.chars().collect::<Vec<_>>();
    (0..chars.len()).any(|idx| is_vowel(&chars, idx))
}

fn is_vowel(chars: &[char], idx: usize) -> bool {
    match chars[idx] {
        'a' | 'e' | 'i' | 'o' | 'u' => true,
        'y' => idx > 0 && !is_vowel(chars, idx - 1),
        _ => false,
    }
}

fn is_consonant_char(ch: char) -> bool {
    ch.is_ascii_alphabetic() && !matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u')
}

fn ends_double_consonant(word: &str) -> bool {
    let chars = word.chars().collect::<Vec<_>>();
    chars.len() >= 2
        && chars[chars.len() - 1] == chars[chars.len() - 2]
        && is_consonant_char(chars[chars.len() - 1])
}

fn cvc(word: &str) -> bool {
    let chars = word.chars().collect::<Vec<_>>();
    if chars.len() < 3 {
        return false;
    }
    let len = chars.len();
    !is_vowel(&chars, len - 1)
        && is_vowel(&chars, len - 2)
        && !is_vowel(&chars, len - 3)
        && !matches!(chars[len - 1], 'w' | 'x' | 'y')
}

fn normalize_element(
    text: &runmat_value::StringElement,
    options: NormalizeOptions,
) -> BuiltinResult<runmat_value::StringElement> {
    match text.as_str() {
        Some(text) => {
            normalize_word_or_missing(text, options).map(runmat_value::StringElement::text)
        }
        None => Ok(runmat_value::StringElement::Missing),
    }
}

#[cfg(test)]
mod tests;
