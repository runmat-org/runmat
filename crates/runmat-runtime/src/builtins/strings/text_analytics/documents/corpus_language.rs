//! Classify one corpus against the four languages supported by the public API.

use std::borrow::Cow;

use once_cell::sync::Lazy;
use runmat_macros::runtime_builtin;
use runmat_value::{CharArray, Value};
use whatlang::{Detector, Lang};

use crate::builtins::strings::common::{scalar_text_input, text_input_admission};
use crate::context::{host_allocation::require_unbounded_workspace, RuntimeContext};
use crate::{BuiltinResult, RuntimeError};

const BUILTIN: &str = "corpusLanguage";
static DETECTOR: Lazy<Detector> =
    Lazy::new(|| Detector::with_allowlist(vec![Lang::Eng, Lang::Deu, Lang::Jpn, Lang::Kor]));

#[runtime_builtin(
    name = "corpusLanguage",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::text_analytics::documents::corpus_language",
    context = true
)]
async fn corpus_language_builtin(
    runtime: Option<RuntimeContext>,
    input: Value,
) -> BuiltinResult<Value> {
    let runtime = runtime.as_ref();
    require_unbounded_workspace(
        runtime,
        BUILTIN,
        "corpus classification needs an unrestricted host workspace",
    )?;
    check_cancellation(runtime)?;
    let corpus = corpus_text(runtime, &input).await?;
    let detected = DETECTOR.detect_lang(&corpus);
    check_cancellation(runtime)?;
    let code = match detected {
        Some(Lang::Eng) => "en",
        Some(Lang::Deu) => "de",
        Some(Lang::Jpn) => "ja",
        Some(Lang::Kor) => "ko",
        _ => return Err(invalid("the corpus does not identify a supported language")),
    };
    Ok(Value::CharArray(CharArray::new_row(code)))
}

fn check_cancellation(runtime: Option<&RuntimeContext>) -> BuiltinResult<()> {
    if runtime.is_some_and(RuntimeContext::is_cancelled) {
        return Err(crate::execution::ExecutionServiceError::Cancelled
            .into_runtime_error_in_context(runtime));
    }
    Ok(())
}

async fn corpus_text<'a>(
    runtime: Option<&RuntimeContext>,
    input: &'a Value,
) -> BuiltinResult<Cow<'a, str>> {
    let mut cooperation = runtime.map(RuntimeContext::cpu_cooperation);
    match input {
        Value::String(text) => Ok(Cow::Borrowed(text.as_str().unwrap_or_default())),
        Value::StringArray(values) => {
            let mut corpus = String::new();
            for text in values.data().iter().filter_map(|value| value.as_str()) {
                append_segment(&mut corpus, text)?;
                if let Some(cooperation) = &mut cooperation {
                    cooperation
                        .checkpoint(text.len().max(1) as u64)
                        .await
                        .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
                }
            }
            Ok(Cow::Owned(corpus))
        }
        Value::CharArray(_) => Ok(Cow::Owned(character_vector(runtime, input)?)),
        Value::Cell(values) => {
            let mut corpus = String::new();
            for value in values.iter_column_major() {
                let text = character_vector(runtime, value)?;
                append_segment(&mut corpus, &text)?;
                if let Some(cooperation) = &mut cooperation {
                    cooperation
                        .checkpoint(text.len().max(1) as u64)
                        .await
                        .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
                }
            }
            Ok(Cow::Owned(corpus))
        }
        _ => Err(invalid(
            "expected a string array, character vector or cell array of character vectors",
        )),
    }
}

fn character_vector(runtime: Option<&RuntimeContext>, value: &Value) -> BuiltinResult<String> {
    if !matches!(value, Value::CharArray(_)) {
        return Err(invalid("cell entries must be character vectors"));
    }
    let text = scalar_text_input(value, runtime, |context, cause| {
        text_input_admission(BUILTIN, context, cause)
    })?
    .ok_or_else(|| invalid("expected a character vector"))?;
    Ok(text.as_str().to_owned())
}

fn append_segment(corpus: &mut String, text: &str) -> BuiltinResult<()> {
    if text.is_empty() {
        return Ok(());
    }
    let separator = usize::from(!corpus.is_empty());
    let bytes = text
        .len()
        .checked_add(separator)
        .ok_or_else(|| invalid("corpus text is too large"))?;
    corpus
        .try_reserve(bytes)
        .map_err(|_| invalid("corpus text is too large"))?;
    if separator != 0 {
        corpus.push('\n');
    }
    corpus.push_str(text);
    Ok(())
}

fn invalid(message: &str) -> RuntimeError {
    crate::build_runtime_error(format!("{BUILTIN}: {message}"))
        .with_builtin(BUILTIN)
        .with_identifier("RunMat:corpusLanguage:InvalidInput")
        .build()
}

#[cfg(test)]
mod tests;
