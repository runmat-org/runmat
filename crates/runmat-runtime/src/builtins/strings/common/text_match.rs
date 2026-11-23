//! Borrowed text inputs and a shared non-overlapping match stream.

use crate::builtins::common::shape::effective_rank;
use crate::builtins::strings::core::compat::{
    pattern_regex_funded, pattern_source, pattern_text_bytes, PatternSource,
};
use crate::context::host_allocation::{
    host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError, HostAllocationPlan,
    HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::execution::CpuCooperationBudget;
use crate::{BuiltinResult, GpuGatherRetry, RuntimeError};
use runmat_value::Value;

use super::{
    admitted_regex::{AdmittedRegex, RegexAdmission},
    text_input::scalar_text_input_with_owner,
    TextInput,
};

mod alternatives;
mod folded;

const SCALAR: &[usize] = &[1, 1];

fn as_scalar_text<'a>(
    name: &'static str,
    value: &'a Value,
    runtime: Option<&RuntimeContext>,
    owner: Option<&CapturedHostAllocation>,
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
    scalar_text_input_with_owner(value, runtime, owner, |active, source| {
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

    pub(crate) fn at_selected(
        &self,
        index: usize,
        work: &Work<'_>,
    ) -> BuiltinResult<Option<TextInput<'a>>> {
        work.check()?;
        let text = self.at_with_owner(index, work.runtime, work.owner.as_ref())?;
        work.check()?;
        Ok(text)
    }

    fn at_with_owner(
        &self,
        index: usize,
        runtime: Option<&RuntimeContext>,
        owner: Option<&CapturedHostAllocation>,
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
                as_scalar_text(self.name, value, runtime, owner)
            }
            value => as_scalar_text(self.name, value, runtime, owner),
        }
    }
}

#[allow(clippy::large_enum_variant)]
pub(crate) enum Matcher<'a> {
    Literal(Option<TextInput<'a>>),
    FoldedLiteral(folded::Pattern),
    Alternatives(alternatives::Choices<'a>),
    Regex(Option<AdmittedRegex>),
}

impl<'a> Matcher<'a> {
    pub(crate) async fn new(
        pattern: &'a Value,
        ignore_case: bool,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Self> {
        work.check()?;
        let name = work.name;
        let source = match pattern {
            Value::Object(object) if object.is_class(runmat_types::standard::PATTERN) => Some(
                pattern_source(object).ok_or_else(|| invalid(name, "invalid pattern object"))?,
            ),
            _ => None,
        };
        let managed = work.is_managed();
        let managed_fold = ignore_case && managed;
        if let Some(PatternSource::Literal(text)) = source {
            if !ignore_case || managed_fold {
                return Self::literal(Some(TextInput::Borrowed(text)), managed_fold, work).await;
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
                return Self::literal(text.at_selected(0, work)?, managed_fold, work).await;
            }
            if text.len == 0 {
                return Ok(Self::Literal(None));
            }
        }
        if matches!(pattern, Value::ObjectArray(array) if regular_pattern && array.data().is_empty())
        {
            return Ok(Self::Literal(None));
        }
        if managed {
            if let Some(choices) =
                alternatives::prepare(pattern, source, text.as_ref(), ignore_case, work).await?
            {
                return Ok(Self::Alternatives(choices));
            }
        }
        // Admit the shared regex owner's scratch peak before building the
        // expression text; the estimate counts each source once.
        let mut estimate = 0usize;
        if let Some(text) = &text {
            for index in 0..text.len {
                if let Some(text) = text.at_selected(index, work)? {
                    estimate = estimate.saturating_add(2 * text.as_str().len() + 6);
                }
                work.checkpoint(1).await?;
            }
        } else if let Value::ObjectArray(array) = pattern {
            for value in array.data() {
                estimate = estimate.saturating_add(pattern_text_bytes(value) + 6);
            }
        } else {
            estimate = pattern_text_bytes(pattern) + 6;
        }
        let admission = work.begin_regex(estimate)?;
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
                if let Some(text) = text.at_selected(index, work)? {
                    append(&regex::escape(text.as_str()));
                }
                work.checkpoint(1).await?;
            }
        } else if let Value::ObjectArray(array) = pattern {
            for value in array.data() {
                append(&pattern_regex_funded(value, name, ignore_case)?);
                work.checkpoint(1).await?;
            }
        } else {
            append(&pattern_regex_funded(pattern, name, ignore_case)?);
        }
        if !any {
            work.check()?;
            return Ok(Self::Regex(None));
        }
        work.check()?;
        let regex = admission.compile(&expression, ignore_case, |source| {
            crate::build_runtime_error(format!("{name}: invalid search pattern"))
                .with_builtin(name)
                .with_identifier(format!("RunMat:{name}:InvalidArgument"))
                .with_source(source)
                .build()
        })?;
        work.check()?;
        Ok(Self::Regex(Some(regex)))
    }

    async fn literal(
        pattern: Option<TextInput<'a>>,
        managed_fold: bool,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Self> {
        match pattern {
            Some(pattern) if managed_fold && !pattern.as_str().is_empty() => {
                folded::Pattern::prepare(pattern.as_str(), true, work)
                    .await
                    .map(Self::FoldedLiteral)
            }
            pattern => Ok(Self::Literal(pattern)),
        }
    }

    /// Visit non-overlapping matches in text order. Spans are UTF-8 byte ranges.
    pub(crate) async fn visit(
        &mut self,
        subject: &str,
        work: &mut Work<'_>,
        mut matched: impl FnMut(std::ops::Range<usize>) -> BuiltinResult<()>,
    ) -> BuiltinResult<()> {
        work.check()?;
        match self {
            Self::Literal(Some(pattern)) => {
                let pattern = pattern.as_str();
                let mut resume = 0;
                let mut steps = Steps::default();
                for (offset, _) in subject.char_indices() {
                    steps.step(work).await?;
                    if offset >= resume
                        && alternatives::literal_prefix(
                            &subject[offset..],
                            pattern,
                            false,
                            &mut steps,
                            work,
                        )
                        .await?
                        .is_some()
                    {
                        resume = offset + pattern.len();
                        matched(offset..resume)?;
                    }
                }
                if pattern.is_empty() {
                    matched(subject.len()..subject.len())?;
                }
                steps.flush(work).await?;
            }
            Self::FoldedLiteral(pattern) => pattern.visit(subject, work, matched).await?,
            Self::Alternatives(pattern) => pattern.visit(subject, work, matched).await?,
            Self::Regex(Some(regex)) => {
                for (index, span) in regex.regex().find_iter(subject).enumerate() {
                    if index.is_multiple_of(256) {
                        work.checkpoint(256).await?;
                    }
                    matched(span.range())?;
                }
            }
            Self::Literal(None) | Self::Regex(None) => {}
        }
        work.check()
    }
}

/// Capture one host allocation and cancellation generation before text or
/// pattern preparation. That same owner funds retained results after yields.
pub(crate) struct Work<'a> {
    name: &'static str,
    runtime: Option<&'a RuntimeContext>,
    owner: Option<CapturedHostAllocation>,
    budget: Option<CpuCooperationBudget>,
}

impl<'a> Work<'a> {
    pub(crate) fn new(
        name: &'static str,
        runtime: Option<&'a RuntimeContext>,
    ) -> BuiltinResult<Self> {
        let owner = runtime
            .map(CapturedHostAllocation::capture)
            .transpose()
            .map_err(|cause| allocation(name, runtime, cause))?;
        let result = Self {
            name,
            runtime,
            owner,
            budget: runtime.map(RuntimeContext::cpu_cooperation),
        };
        result.check()?;
        Ok(result)
    }

    fn is_managed(&self) -> bool {
        self.owner
            .as_ref()
            .is_some_and(CapturedHostAllocation::is_managed)
    }

    pub(crate) fn scalar_text<'value>(
        &self,
        value: &'value Value,
    ) -> BuiltinResult<Option<TextInput<'value>>> {
        self.check()?;
        let result = as_scalar_text(self.name, value, self.runtime, self.owner.as_ref())?;
        self.check()?;
        Ok(result)
    }

    pub(crate) fn check(&self) -> BuiltinResult<()> {
        if let (Some(owner), Some(runtime)) = (&self.owner, self.runtime) {
            owner
                .check(runtime)
                .map_err(|cause| self.allocation(cause))?;
        }
        Ok(())
    }

    pub(crate) fn admit(
        &self,
        plan: HostAllocationPlan,
    ) -> BuiltinResult<Option<HostAllocationReceipt>> {
        match (&self.owner, self.runtime) {
            (Some(owner), Some(runtime)) => owner
                .admit(runtime, plan)
                .map_err(|cause| self.allocation(cause)),
            _ => Ok(None),
        }
    }

    pub(crate) fn captured_host_allocation(
        &self,
    ) -> BuiltinResult<Option<&CapturedHostAllocation>> {
        self.check()?;
        Ok(self.owner.as_ref())
    }

    pub(crate) async fn checkpoint(&mut self, units: u64) -> BuiltinResult<()> {
        self.check()?;
        checkpoint(&mut self.budget, self.runtime, units).await?;
        self.check()
    }

    /// Admit the shared regex owner's scratch peak through this call's
    /// original allocation owner. An unbounded workspace admits nothing.
    fn begin_regex(
        &self,
        source_bytes: usize,
    ) -> BuiltinResult<RegexAdmission<impl RegexAdmit + 'a, impl RegexAllocation + 'a>> {
        self.check()?;
        let (name, runtime, owner) = (self.name, self.runtime, self.owner.clone());
        RegexAdmission::begin(
            source_bytes,
            self.is_managed(),
            move |plan| match (&owner, runtime) {
                (Some(owner), Some(active)) => owner
                    .admit(active, plan)
                    .map_err(|cause| allocation(name, runtime, cause)),
                _ => Ok(None),
            },
            move |cause| allocation(name, runtime, cause),
        )
    }

    fn allocation(&self, cause: HostAllocationError) -> RuntimeError {
        allocation(self.name, self.runtime, cause)
    }
}

/// Admission and error mapping for the shared regex owner.
trait RegexAdmit: FnMut(HostAllocationPlan) -> BuiltinResult<Option<HostAllocationReceipt>> {}
impl<T: FnMut(HostAllocationPlan) -> BuiltinResult<Option<HostAllocationReceipt>>> RegexAdmit
    for T
{
}
trait RegexAllocation: Fn(HostAllocationError) -> RuntimeError {}
impl<T: Fn(HostAllocationError) -> RuntimeError> RegexAllocation for T {}

#[derive(Default)]
struct Steps(u64);

impl Steps {
    async fn step(&mut self, work: &mut Work<'_>) -> BuiltinResult<()> {
        self.charge(work, 1).await
    }

    async fn charge(&mut self, work: &mut Work<'_>, units: u64) -> BuiltinResult<()> {
        self.0 += units;
        if self.0 >= 256 {
            self.flush(work).await?;
        }
        Ok(())
    }

    async fn flush(&mut self, work: &mut Work<'_>) -> BuiltinResult<()> {
        if self.0 == 0 {
            return Ok(());
        }
        work.checkpoint(std::mem::take(&mut self.0)).await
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
