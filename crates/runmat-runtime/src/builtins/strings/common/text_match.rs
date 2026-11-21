//! Borrowed text inputs and a shared non-overlapping match stream.

use crate::builtins::common::shape::effective_rank;
use crate::builtins::strings::core::compat::{pattern_regex, pattern_source, PatternSource};
use crate::context::host_allocation::{
    host_allocation_runtime_error, require_unbounded_workspace, HostAllocationError,
    HostAllocationPolicy, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::execution::CpuCooperationBudget;
use crate::{BuiltinResult, GpuGatherRetry, RuntimeError};
use regex::{Regex, RegexBuilder};
use runmat_value::Value;

use super::{scalar_text_input, TextInput};

mod folded;

const SCALAR: &[usize] = &[1, 1];

pub(crate) fn as_scalar_text<'a>(
    name: &'static str,
    value: &'a Value,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<Option<TextInput<'a>>> {
    match value {
        Value::String(_) => {}
        Value::StringArray(array) if array.data().len() == 1 => {}
        Value::CharArray(array) if array.rows <= 1 && effective_rank(array.shape()) <= 2 => {}
        _ => {
            return Err(invalid(
                name,
                "expected a string scalar or character vector",
            ))
        }
    }
    scalar_text_input(value, runtime, |active, source| {
        allocation(name, Some(active), source)
    })
}

pub(crate) struct TextArray<'a> {
    name: &'static str,
    value: &'a Value,
    pub(crate) shape: &'a [usize],
    pub(crate) len: usize,
}

impl<'a> TextArray<'a> {
    pub(crate) fn new(name: &'static str, value: &'a Value) -> BuiltinResult<Self> {
        let (shape, len) = match value {
            Value::String(_) => (SCALAR, 1),
            Value::CharArray(chars) if chars.rows <= 1 && effective_rank(chars.shape()) <= 2 => {
                (SCALAR, 1)
            }
            Value::StringArray(array) => (array.shape(), array.data().len()),
            Value::Cell(array) => (array.shape(), array.data().len()),
            _ => {
                return Err(invalid(
                    name,
                    "expected a string array, character vector, or cell array of character vectors",
                ))
            }
        };
        Ok(Self {
            name,
            value,
            shape,
            len,
        })
    }

    pub(crate) fn at(
        &self,
        index: usize,
        runtime: Option<&RuntimeContext>,
    ) -> BuiltinResult<Option<TextInput<'a>>> {
        match self.value {
            Value::StringArray(array) => Ok(array.data()[index].as_str().map(TextInput::Borrowed)),
            Value::Cell(array) => {
                let value = array
                    .get_column_major(index)
                    .ok_or_else(|| invalid(self.name, "invalid cell storage"))?;
                if !matches!(value, Value::CharArray(_)) {
                    return Err(invalid(
                        self.name,
                        "every cell must contain a character vector",
                    ));
                }
                as_scalar_text(self.name, value, runtime)
            }
            value => as_scalar_text(self.name, value, runtime),
        }
    }
}

pub(crate) enum Matcher<'a> {
    Literal(Option<TextInput<'a>>),
    FoldedLiteral(folded::Pattern),
    Regex(Option<Regex>),
}

impl<'a> Matcher<'a> {
    pub(crate) async fn new(
        name: &'static str,
        pattern: &'a Value,
        ignore_case: bool,
        runtime: Option<&RuntimeContext>,
    ) -> BuiltinResult<Self> {
        let source = match pattern {
            Value::Object(object) if object.is_class(runmat_types::standard::PATTERN) => Some(
                pattern_source(object).ok_or_else(|| invalid(name, "invalid pattern object"))?,
            ),
            _ => None,
        };
        let managed_fold = ignore_case
            && HostAllocationReceipt::policy(runtime)
                .map_err(|source| allocation(name, runtime, source))?
                == HostAllocationPolicy::Managed;
        if let Some(PatternSource::Literal(text)) = source {
            if !ignore_case || managed_fold {
                return Self::literal(name, Some(TextInput::Borrowed(text)), managed_fold, runtime)
                    .await;
            }
        }
        let regular_pattern = source.is_some()
            || matches!(pattern, Value::ObjectArray(array) if array.class_name().is(runmat_types::standard::PATTERN));
        let text = if regular_pattern {
            None
        } else {
            Some(TextArray::new(name, pattern)?)
        };
        if let Some(text) = &text {
            if text.len == 1 && (!ignore_case || managed_fold) {
                return Self::literal(name, text.at(0, runtime)?, managed_fold, runtime).await;
            }
            if text.len == 0 {
                return Ok(Self::Literal(None));
            }
        }
        require_unbounded_workspace(
            runtime,
            name,
            "pattern compilation requires an unbounded regex workspace",
        )?;
        let mut expression = String::new();
        let mut any = false;
        let mut append = |fragment: &str| {
            if any {
                expression.push('|');
            }
            any = true;
            expression.push_str("(?:");
            expression.push_str(fragment);
            expression.push(')');
        };
        if let Some(text) = &text {
            for index in 0..text.len {
                if let Some(text) = text.at(index, runtime)? {
                    append(&regex::escape(text.as_str()));
                }
            }
        } else if let Value::ObjectArray(array) = pattern {
            for value in array.data() {
                append(&pattern_regex(value, name)?);
            }
        } else {
            append(&pattern_regex(pattern, name)?);
        }
        if !any {
            return Ok(Self::Regex(None));
        }
        let regex = RegexBuilder::new(&expression)
            .case_insensitive(ignore_case)
            .build()
            .map_err(|source| {
                crate::build_runtime_error(format!("{name}: invalid search pattern"))
                    .with_builtin(name)
                    .with_identifier(format!("RunMat:{name}:InvalidArgument"))
                    .with_source(source)
                    .build()
            })?;
        Ok(Self::Regex(Some(regex)))
    }

    async fn literal(
        name: &'static str,
        pattern: Option<TextInput<'a>>,
        managed_fold: bool,
        runtime: Option<&RuntimeContext>,
    ) -> BuiltinResult<Self> {
        match pattern {
            Some(pattern) if managed_fold && !pattern.as_str().is_empty() => {
                let runtime = runtime.ok_or_else(|| {
                    allocation(name, runtime, HostAllocationError::StaleAuthority)
                })?;
                folded::Pattern::prepare(name, pattern.as_str(), runtime)
                    .await
                    .map(Self::FoldedLiteral)
            }
            pattern => Ok(Self::Literal(pattern)),
        }
    }

    /// Visit non-overlapping matches in text order. Spans are UTF-8 byte ranges.
    pub(crate) async fn visit(
        &self,
        name: &'static str,
        subject: &str,
        budget: &mut Option<CpuCooperationBudget>,
        runtime: Option<&RuntimeContext>,
        mut matched: impl FnMut(std::ops::Range<usize>) -> BuiltinResult<()>,
    ) -> BuiltinResult<()> {
        match self {
            Self::Literal(Some(pattern)) => {
                let pattern = pattern.as_str();
                let mut resume = 0;
                for (index, (offset, _)) in subject.char_indices().enumerate() {
                    if index.is_multiple_of(256) {
                        checkpoint(budget, runtime, 256).await?;
                    }
                    if offset >= resume && subject[offset..].starts_with(pattern) {
                        resume = offset + pattern.len();
                        matched(offset..resume)?;
                    }
                }
                if pattern.is_empty() {
                    matched(subject.len()..subject.len())?;
                }
            }
            Self::FoldedLiteral(pattern) => {
                pattern
                    .visit(name, subject, budget, runtime, matched)
                    .await?
            }
            Self::Regex(Some(regex)) => {
                require_unbounded_workspace(
                    runtime,
                    name,
                    "regex matching requires an unbounded workspace",
                )?;
                for (index, span) in regex.find_iter(subject).enumerate() {
                    if index.is_multiple_of(256) {
                        checkpoint(budget, runtime, 256).await?;
                        require_unbounded_workspace(
                            runtime,
                            name,
                            "regex matching requires an unbounded workspace",
                        )?;
                    }
                    matched(span.range())?;
                }
            }
            Self::Literal(None) | Self::Regex(None) => {}
        }
        Ok(())
    }
}

pub(crate) async fn checkpoint(
    budget: &mut Option<CpuCooperationBudget>,
    runtime: Option<&RuntimeContext>,
    work: u64,
) -> BuiltinResult<()> {
    if let Some(budget) = budget {
        budget
            .checkpoint(work)
            .await
            .map_err(|source| source.into_runtime_error_in_context(runtime))?;
    }
    Ok(())
}

pub(crate) fn invalid(name: &'static str, message: &str) -> RuntimeError {
    crate::build_runtime_error(format!("{name}: {message}"))
        .with_builtin(name)
        .with_identifier(format!("RunMat:{name}:InvalidArgument"))
        .with_gpu_gather_retry(GpuGatherRetry::Never)
        .build()
}

pub(crate) fn allocation(
    name: &'static str,
    runtime: Option<&RuntimeContext>,
    cause: HostAllocationError,
) -> RuntimeError {
    host_allocation_runtime_error(
        runtime,
        &format!("RunMat:{name}:AllocationFailed"),
        format!("{name}: could not allocate text or results"),
        cause,
    )
}
