//! Ratio classification uses lexical scores without VADER's sentence modifiers.
use super::*;
use crate::context::host_allocation::{host_allocation_runtime_error, CapturedHostAllocation};
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use std::{future::Future, task::Poll};

#[runtime_builtin(
    name = "ratioSentimentScores",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::text_analytics::sentiment::ratio",
    context = true
)]
pub(super) async fn ratio_sentiment_scores_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref();
    let requested = crate::output_count::current_output_count_in(runtime);
    if requested.is_some_and(|count| count > 3) {
        return Err(error("request at most three outputs"));
    }
    if args.is_empty() || args.len().is_multiple_of(2) {
        return Err(error(
            "expected tokenized documents followed by name-value pairs",
        ));
    }
    let allocation = |cause| {
        host_allocation_runtime_error(
            runtime,
            "RunMat:ratioSentimentScores:HostAllocation",
            "ratioSentimentScores: the scoring workspace changed",
            cause,
        )
    };
    let authority = runtime
        .map(CapturedHostAllocation::capture)
        .transpose()
        .map_err(allocation)?;
    let check = || -> BuiltinResult<()> {
        if let Some((runtime, authority)) = runtime.zip(authority.as_ref()) {
            authority.check(runtime).map_err(allocation)?;
        }
        Ok(())
    };
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        RATIO,
        "sentiment scoring needs an unrestricted host workspace",
    )?;
    check()?;
    let document = match &args[0] {
        Value::Object(object) if object.is_class(TOKENIZED_DOCUMENT_CLASS) => object,
        _ => return Err(error("expected a tokenizedDocument array")),
    };
    let mut custom_lexicon = None;
    let mut threshold = None;
    for index in (1..args.len()).step_by(2) {
        let option = scalar_text_input(&args[index], runtime, |context, cause| {
            text_input_admission(RATIO, context, cause)
        })?
        .ok_or_else(|| error("option name must be scalar text"))?;
        let value = &args[index + 1];
        if option.as_str().eq_ignore_ascii_case("SentimentLexicon") && custom_lexicon.is_none() {
            let mut read = std::pin::pin!(async {
                let read = sentiment_lexicon_from_table(value, LexiconUse::Ratio);
                match runtime {
                    Some(runtime) => runtime.scope(read).await,
                    None => read.await,
                }
            });
            custom_lexicon = Some(
                std::future::poll_fn(|cx| {
                    if let Err(error) = check() {
                        return Poll::Ready(Err(error));
                    }
                    read.as_mut().poll(cx).map(|result| check().and(result))
                })
                .await?,
            );
        } else if option.as_str().eq_ignore_ascii_case("Threshold") && threshold.is_none() {
            threshold = Some(
                real_numeric_scalar(value)
                    .filter(|value| *value >= 0.0)
                    .ok_or_else(|| error("Threshold must be a nonnegative real scalar"))?,
            );
        } else {
            return Err(error(format!(
                "unknown or repeated option '{}'",
                option.as_str()
            )));
        }
    }
    let lexicon = custom_lexicon.as_ref().unwrap_or_else(|| &RATIO_LEXICON);
    let threshold = threshold.unwrap_or(1.0);
    let documents = documents_from_object(document, RATIO)?;
    let rows = documents.len();
    let mut signed = Vec::with_capacity(rows);
    let mut positives = (requested.unwrap_or(1) >= 2).then(|| Vec::with_capacity(rows));
    let mut negatives = (requested.unwrap_or(1) >= 3).then(|| Vec::with_capacity(rows));
    let mut cooperation = runtime.map(RuntimeContext::cpu_cooperation);
    for document in documents {
        let mut positive = 0.0;
        let mut negative: f64 = 0.0;
        for tokens in document.chunks(256) {
            for token in tokens {
                let normalized = token.to_lowercase();
                let score = lexicon.get(&normalized).copied().unwrap_or(0.0);
                if score > 0.0 {
                    positive += score;
                } else {
                    negative += score;
                }
            }
            if let Some(cooperation) = &mut cooperation {
                cooperation
                    .checkpoint(tokens.len() as u64)
                    .await
                    .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
            }
            check()?;
        }
        let negative_magnitude = negative.abs();
        signed.push(if positive / negative_magnitude > threshold {
            1.0
        } else if negative_magnitude / positive > threshold {
            -1.0
        } else {
            0.0
        });
        if let Some(positives) = &mut positives {
            positives.push(positive);
        }
        if let Some(negatives) = &mut negatives {
            negatives.push(negative);
        }
    }
    let column = |data| {
        Tensor::new(data, vec![rows, 1])
            .map(Value::Tensor)
            .map_err(error)
    };
    let output = match requested {
        None => column(signed)?,
        Some(0) => Value::output_list(Vec::new()),
        Some(_) => {
            let mut outputs = vec![column(signed)?];
            if let Some(positives) = positives {
                outputs.push(column(positives)?);
            }
            if let Some(negatives) = negatives {
                outputs.push(column(negatives)?);
            }
            Value::output_list(outputs)
        }
    };
    check()?;
    let output = RootedValue::in_optional_context(output, runtime)?;
    check()?;
    Ok(output)
}

fn error(message: impl std::fmt::Display) -> crate::RuntimeError {
    text_analytics_error(RATIO, format!("{RATIO}: {message}"))
}

static RATIO_LEXICON: Lazy<HashMap<String, f64>> = Lazy::new(|| {
    include_str!("assets/vader_lexicon.txt")
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| {
            let mut columns = line.split('\t');
            let token = columns.next().expect("pinned VADER token");
            let score = columns
                .next()
                .expect("pinned VADER score")
                .parse()
                .expect("numeric pinned VADER score");
            (token.to_lowercase(), score)
        })
        .collect()
});
