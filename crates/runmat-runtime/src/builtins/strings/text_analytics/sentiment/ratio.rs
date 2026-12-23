//! Ratio classification uses lexical scores without VADER's sentence modifiers.
use super::*;
use crate::builtins::strings::common::{transform_borrowed_scalar_case, TextCase};
use crate::builtins::strings::text_analytics::documents::{document_storage, DocumentWords};
use crate::context::host_allocation::{
    host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError, HostAllocationPlan,
    HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::execution::{CpuCooperationBudget, RootedValue};
use std::{future::Future, task::Poll};

mod lexicon;
mod output;
use lexicon::CustomLexicon;
use output::ScoreColumns;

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
    if !runmat_builtins::RATIO_SENTIMENT_SCORES_DESCRIPTOR.accepts_input_count(args.len()) {
        return Err(error(
            "expected tokenized documents followed by name-value pairs",
        ));
    }
    let scope = ScoringScope::new(runtime)?;
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    let document = match &args[0] {
        Value::Object(object) if object.is_class(TOKENIZED_DOCUMENT_CLASS) => object,
        _ => return Err(error("expected a tokenizedDocument array")),
    };
    let mut lexicon_columns = None;
    let mut threshold = None;
    for index in (1..args.len()).step_by(2) {
        let option = scalar_text_input(&args[index], runtime, |context, cause| {
            text_input_admission(RATIO, context, cause)
        })?
        .ok_or_else(|| error("option name must be scalar text"))?;
        let value = &args[index + 1];
        if option.as_str().eq_ignore_ascii_case("SentimentLexicon") && lexicon_columns.is_none() {
            lexicon_columns = Some(sentiment_lexicon_columns(value, RATIO)?);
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
    let gathered_scores = if let Some((_, _, scores @ Value::GpuTensor(_))) = lexicon_columns {
        Some(
            scope
                .guard(crate::dispatcher::gather_if_needed_in_context_async(
                    scores, runtime,
                ))
                .await?,
        )
    } else {
        None
    };
    let custom = if let Some((table, tokens, scores)) = lexicon_columns {
        Some(
            CustomLexicon::build(
                &scope,
                &mut budget,
                crate::builtins::table::table_height(table)
                    .map_err(|cause| error(cause.to_string()))?,
                tokens,
                gathered_scores.as_ref().unwrap_or(scores),
            )
            .await?,
        )
    } else {
        None
    };
    let threshold = threshold.unwrap_or(1.0);
    let documents = document_storage(document, RATIO)?;
    let mut output = ScoreColumns::new(&scope, requested, documents.len())?;
    for (row, document) in documents.iter().enumerate() {
        let document = DocumentWords::new(document, RATIO)?;
        let mut positive = 0.0;
        let mut negative: f64 = 0.0;
        for start in (0..document.len()).step_by(256) {
            let end = start.saturating_add(256).min(document.len());
            for index in start..end {
                let Some(token) = document.word(index, runtime, RATIO)? else {
                    continue;
                };
                let score = if already_lowercase(token.as_str()) {
                    lexicon::score(custom.as_ref(), token.as_str(), &scope)?
                } else {
                    let normalized = transform_borrowed_scalar_case(
                        runtime,
                        token.as_str(),
                        TextCase::Lower,
                        |context, cause| text_input_admission(RATIO, context, cause),
                    )?;
                    lexicon::score(custom.as_ref(), normalized.as_str(), &scope)?
                };
                if score > 0.0 {
                    positive += score;
                } else {
                    negative += score;
                }
            }
            scope.advance(&mut budget, end - start).await?;
        }
        if document.len() == 0 {
            scope.advance(&mut budget, 1).await?;
        }
        let negative_magnitude = negative.abs();
        let sign = if positive / negative_magnitude > threshold {
            1.0
        } else if negative_magnitude / positive > threshold {
            -1.0
        } else {
            0.0
        };
        output.set(row, [sign, positive, negative]);
    }
    drop(custom);
    drop(gathered_scores);
    scope.root(output.finish(&scope)?)
}

fn already_lowercase(token: &str) -> bool {
    // Greek final sigma is context-sensitive, but every uppercase sigma changes.
    token.chars().all(|ch| {
        let mut lower = ch.to_lowercase();
        lower.next() == Some(ch) && lower.next().is_none()
    })
}

fn error(message: impl std::fmt::Display) -> crate::RuntimeError {
    text_analytics_error(RATIO, format!("{RATIO}: {message}"))
}

struct ScoringScope<'a> {
    runtime: Option<&'a RuntimeContext>,
    authority: Option<CapturedHostAllocation>,
}

impl<'a> ScoringScope<'a> {
    fn new(runtime: Option<&'a RuntimeContext>) -> BuiltinResult<Self> {
        let authority = runtime
            .map(CapturedHostAllocation::capture)
            .transpose()
            .map_err(|cause| Self::allocation(runtime, cause))?;
        Ok(Self { runtime, authority })
    }

    fn allocation(
        runtime: Option<&RuntimeContext>,
        cause: HostAllocationError,
    ) -> crate::RuntimeError {
        host_allocation_runtime_error(
            runtime,
            "RunMat:ratioSentimentScores:HostAllocation",
            "ratioSentimentScores: scoring workspace admission failed",
            cause,
        )
    }

    fn allocation_error(&self, cause: impl Into<HostAllocationError>) -> crate::RuntimeError {
        Self::allocation(self.runtime, cause.into())
    }

    fn check(&self) -> BuiltinResult<()> {
        if let Some((runtime, authority)) = self.runtime.zip(self.authority.as_ref()) {
            authority
                .check(runtime)
                .map_err(|cause| self.allocation_error(cause))?;
        }
        Ok(())
    }

    fn admit(&self, plan: HostAllocationPlan) -> BuiltinResult<Option<HostAllocationReceipt>> {
        if let Some((runtime, authority)) = self.runtime.zip(self.authority.as_ref()) {
            authority
                .admit(runtime, plan)
                .map_err(|cause| self.allocation_error(cause))
        } else {
            Ok(None)
        }
    }

    async fn advance(
        &self,
        budget: &mut Option<CpuCooperationBudget>,
        work: usize,
    ) -> BuiltinResult<()> {
        if let Some(budget) = budget {
            budget
                .checkpoint(work as u64)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(self.runtime))?;
        }
        self.check()
    }

    async fn guard<T>(&self, future: impl Future<Output = BuiltinResult<T>>) -> BuiltinResult<T> {
        let mut future = std::pin::pin!(future);
        std::future::poll_fn(|cx| {
            if let Err(error) = self.check() {
                return Poll::Ready(Err(error));
            }
            future
                .as_mut()
                .poll(cx)
                .map(|result| self.check().and(result))
        })
        .await
    }

    fn root(&self, value: Value) -> BuiltinResult<RootedValue> {
        self.check()?;
        let value = if let Some((runtime, authority)) = self.runtime.zip(self.authority.as_ref()) {
            RootedValue::in_captured_context(value, runtime, authority)?
        } else {
            RootedValue::in_optional_context(value, self.runtime)?
        };
        self.check()?;
        Ok(value)
    }
}
