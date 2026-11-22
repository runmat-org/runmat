use super::super::*;
use super::aggregate_output::{Admission, Array, Quote};
use super::text::TextCopy;
use crate::context::host_allocation::{HostAllocationPolicy, HostAllocationReceipt};
use crate::context::RuntimeContext;
use crate::execution::value_codec::object_output::ObjectText;
use runmat_async::RuntimeErrorOwner;
use runmat_execution::value::{
    ExceptionFailureOrigin, ExceptionGpuGatherRetry, ExceptionRuntimeMetadata, ExceptionValue,
};
use runmat_value::{ExceptionStack, MExceptionParts, UnboundedExceptionCausesBuilder, Utf8Text};

const MANAGED_CAUSES_UNAVAILABLE: &str =
    "managed exception cause reconstruction requires an admitted cause-list owner";

enum Stage {
    Identifier,
    Message,
    Stack(usize),
    Builtin,
    Task,
    Frame(usize),
    CallStack(usize),
    Phase,
    Complete,
}

pub(in crate::execution::value_codec::decode::machine) enum ExceptionTask<'a> {
    Public(PublicExceptionTask<'a>),
    Diagnostic(OrdinaryExceptionTask<'a>),
}

impl<'a> ExceptionTask<'a> {
    pub(super) fn new(
        source: &'a ExceptionValue,
        path: ControlPath<'a>,
        frame_sources: Option<
            &'a dyn crate::execution::value_codec::decode::InlineFrameSourceAuthority,
        >,
        runtime: Option<&'a RuntimeContext>,
    ) -> Result<Self, ValueCodecError> {
        if !source.causes.is_empty()
            && HostAllocationReceipt::policy(runtime)
                .map_err(|error| ValueCodecError::allocation(&path, error))?
                != HostAllocationPolicy::Unbounded
        {
            return Err(ValueCodecError::unsupported(
                &path,
                MANAGED_CAUSES_UNAVAILABLE,
            ));
        }
        let mut quote = Quote::default();
        quote.text(&source.identifier, &path)?;
        quote.text(&source.message, &path)?;
        for frame in &source.stack {
            quote.text(frame, &path)?;
        }
        quote.array::<Utf8Text>(source.stack.len(), &path)?;
        quote.add(MException::requested_header_bytes(), 1, &path)?;
        let admission = Admission::new(quote, runtime, &path)?;
        if !admission.is_managed() {
            return Ok(Self::Diagnostic(OrdinaryExceptionTask::new(
                source,
                path,
                frame_sources,
            )?));
        }
        if !source.causes.is_empty() {
            return Err(ValueCodecError::unsupported(
                &path,
                MANAGED_CAUSES_UNAVAILABLE,
            ));
        }
        // INTERIM physical-owner frontier: RuntimeErrorOwner is an opaque
        // Arc/Rc and its mutable String/Vec diagnostics have no preallocation
        // factory. A public exception header is not a certificate for them.
        if source.runtime.is_some() {
            return Err(ValueCodecError::unsupported(
                &path,
                "managed exception diagnostic reconstruction requires an admitted diagnostic owner",
            ));
        }
        let stack = admission.array(source.stack.len(), &path)?;
        Ok(Self::Public(PublicExceptionTask {
            source,
            copy: None,
            identifier: None,
            message: None,
            stack: Some(stack),
            stage: 0,
            path,
            admission,
        }))
    }

    pub(super) fn advance(
        &mut self,
        work: usize,
    ) -> Result<(usize, Option<Value>), ValueCodecError> {
        match self {
            Self::Public(task) => task.advance(work),
            Self::Diagnostic(task) => task.advance(work),
        }
    }
    pub(super) fn path(&self) -> &ControlPath<'a> {
        match self {
            Self::Public(task) => &task.path,
            Self::Diagnostic(task) => task.path(),
        }
    }

    pub(super) fn awaiting_cause(&self) -> bool {
        matches!(self, Self::Diagnostic(task) if task.awaiting_cause)
    }

    pub(super) fn accept_cause(&mut self, child: Value) -> Result<(), ValueCodecError> {
        let Self::Diagnostic(task) = self else {
            return Err(ValueCodecError::invalid(
                self.path(),
                "unexpected exception cause result",
            ));
        };
        let Value::MException(child) = child else {
            return Err(ValueCodecError::invalid(
                task.path(),
                "decoded cause is not an exception",
            ));
        };
        task.causes
            .as_mut()
            .ok_or_else(|| ValueCodecError::invalid(&task.path, "unexpected exception cause"))?
            .try_push(child)
            .map_err(|error| cause_error(&task.path, error))?;
        task.awaiting_cause = false;
        Ok(())
    }

    pub(super) fn schedule_cause(
        &mut self,
    ) -> Result<Option<(&'a ExceptionValue, ControlPath<'a>)>, ValueCodecError> {
        let Self::Diagnostic(task) = self else {
            return Ok(None);
        };
        let index = task.next_cause;
        let Some(child) = task.source.causes.get(index) else {
            return Ok(None);
        };
        let path = task.path.extended(format_args!(".causes[{index}]"))?;
        task.next_cause += 1;
        task.awaiting_cause = true;
        Ok(Some((child, path)))
    }
}

pub(in crate::execution::value_codec::decode::machine) struct PublicExceptionTask<'a> {
    source: &'a ExceptionValue,
    copy: Option<ObjectText<'a>>,
    identifier: Option<Utf8Text>,
    message: Option<Utf8Text>,
    stack: Option<Array<Utf8Text>>,
    stage: usize,
    path: ControlPath<'a>,
    admission: Admission<'a>,
}
impl PublicExceptionTask<'_> {
    fn advance(&mut self, work: usize) -> Result<(usize, Option<Value>), ValueCodecError> {
        self.admission.checkpoint(&self.path)?;
        if !self.source.causes.is_empty() {
            return Err(ValueCodecError::unsupported(
                &self.path,
                MANAGED_CAUSES_UNAVAILABLE,
            ));
        }
        let source = match self.stage {
            0 => Some(self.source.identifier.as_str()),
            1 => Some(self.source.message.as_str()),
            index => self.source.stack.get(index - 2).map(String::as_str),
        };
        if let Some(source) = source {
            if self.copy.is_none() {
                self.copy = Some(self.admission.text(source, &self.path)?);
            }
            let copy = self.copy.as_mut().expect("active exception field");
            let completed = copy.advance(work);
            if copy.is_complete() {
                let text = self.copy.take().expect("active exception field").finish();
                match self.stage {
                    0 => self.identifier = Some(text),
                    1 => self.message = Some(text),
                    _ => self
                        .stack
                        .as_mut()
                        .expect("exception stack destination")
                        .push(text),
                }
                self.stage += 1;
            }
            return Ok((completed, None));
        }
        let stack = self
            .stack
            .take()
            .expect("exception stack destination")
            .finish();
        let stack = ExceptionStack::try_from_exact_storage(stack)
            .expect("managed stack has its original exact backing");
        let fields = MExceptionParts {
            identifier: self.identifier.take().expect("decoded identifier"),
            message: self.message.take().expect("decoded message"),
            stack,
            causes: Default::default(),
            original: None,
        };
        let value = self.admission.construct(&self.path, |permit| {
            let exception = MException::try_from_owned_fields_with_exact_header(
                fields,
                permit.expect("managed public exception"),
            )
            .map_err(|e| ValueCodecError::allocation(&self.path, e.into()))?;
            Ok(Value::MException(exception))
        })?;
        Ok((1, Some(value)))
    }
}

pub(in crate::execution::value_codec::decode::machine) struct OrdinaryExceptionTask<'a> {
    source: &'a ExceptionValue,
    stage: Stage,
    copy: Option<TextCopy<'a>>,
    identifier: Option<String>,
    message: Option<String>,
    stack: Vec<String>,
    builtin: Option<String>,
    task_id: Option<String>,
    frames: Vec<crate::CallFrame>,
    call_stack: Vec<String>,
    phase: Option<String>,
    causes: Option<UnboundedExceptionCausesBuilder>,
    next_cause: usize,
    awaiting_cause: bool,
    path: ControlPath<'a>,
    frame_sources:
        Option<&'a dyn crate::execution::value_codec::decode::InlineFrameSourceAuthority>,
}

impl<'a> OrdinaryExceptionTask<'a> {
    pub(super) fn new(
        source: &'a ExceptionValue,
        path: ControlPath<'a>,
        frame_sources: Option<
            &'a dyn crate::execution::value_codec::decode::InlineFrameSourceAuthority,
        >,
    ) -> Result<Self, ValueCodecError> {
        let causes = if source.causes.is_empty() {
            None
        } else {
            Some(
                UnboundedExceptionCausesBuilder::with_capacity(source.causes.len())
                    .map_err(|error| cause_error(&path, error))?,
            )
        };
        Ok(Self {
            source,
            stage: Stage::Identifier,
            copy: None,
            identifier: None,
            message: None,
            stack: Vec::with_capacity(source.stack.len()),
            builtin: None,
            task_id: None,
            frames: Vec::with_capacity(source.runtime.as_ref().map_or(0, |m| m.call_frames.len())),
            call_stack: Vec::with_capacity(
                source.runtime.as_ref().map_or(0, |m| m.call_stack.len()),
            ),
            phase: None,
            causes,
            next_cause: 0,
            awaiting_cause: false,
            path,
            frame_sources,
        })
    }

    pub(super) fn advance(
        &mut self,
        maximum_work: usize,
    ) -> Result<(usize, Option<Value>), ValueCodecError> {
        loop {
            let source = match self.current_source() {
                Some(source) => source,
                None if matches!(self.stage, Stage::Complete) => {
                    return Ok((1, Some(self.finish()?)));
                }
                None => {
                    self.skip_absent_stage();
                    continue;
                }
            };
            let copy = self.copy.get_or_insert_with(|| TextCopy::new(source));
            let completed = copy.advance(maximum_work);
            if copy.is_complete() {
                let text = self.copy.take().expect("active exception text").finish();
                self.accept(text)?;
            }
            return Ok((completed, None));
        }
    }

    fn metadata(&self) -> Option<&'a ExceptionRuntimeMetadata> {
        self.source.runtime.as_ref()
    }

    fn current_source(&self) -> Option<&'a str> {
        match self.stage {
            Stage::Identifier => Some(&self.source.identifier),
            Stage::Message => Some(&self.source.message),
            Stage::Stack(index) => self.source.stack.get(index).map(String::as_str),
            Stage::Builtin => self.metadata()?.builtin.as_deref(),
            Stage::Task => self.metadata()?.task_id.as_deref(),
            Stage::Frame(index) => self
                .metadata()?
                .call_frames
                .get(index)
                .map(|frame| frame.function.as_str()),
            Stage::CallStack(index) => self.metadata()?.call_stack.get(index).map(String::as_str),
            Stage::Phase => self.metadata()?.phase.as_deref(),
            Stage::Complete => None,
        }
    }

    fn skip_absent_stage(&mut self) {
        self.stage = match self.stage {
            Stage::Stack(_) => Stage::Builtin,
            Stage::Builtin => Stage::Task,
            Stage::Task => Stage::Frame(0),
            Stage::Frame(_) => Stage::CallStack(0),
            Stage::CallStack(_) => Stage::Phase,
            Stage::Phase => Stage::Complete,
            Stage::Identifier | Stage::Message | Stage::Complete => Stage::Complete,
        };
    }

    fn accept(&mut self, text: String) -> Result<(), ValueCodecError> {
        self.stage = match self.stage {
            Stage::Identifier => {
                self.identifier = Some(text);
                Stage::Message
            }
            Stage::Message => {
                self.message = Some(text);
                Stage::Stack(0)
            }
            Stage::Stack(index) => {
                self.stack.push(text);
                Stage::Stack(index + 1)
            }
            Stage::Builtin => {
                self.builtin = Some(text);
                Stage::Task
            }
            Stage::Task => {
                self.task_id = Some(text);
                Stage::Frame(0)
            }
            Stage::Frame(index) => {
                let metadata = self.metadata().expect("frame metadata");
                let frame = &metadata.call_frames[index];
                let (source_id, source_owner, selected_diagnostic) = match (
                    frame.program_source_id(),
                    self.frame_sources,
                ) {
                    (Some(ordinal), Some(sources)) => {
                        let (source, owner, diagnostic) =
                            sources.frame_source(ordinal).ok_or_else(|| {
                                ValueCodecError::invalid(
                                    &self.path,
                                    "exception frame source is absent from selected graph units",
                                )
                            })?;
                        (Some(source.0), Some(owner), diagnostic)
                    }
                    _ => (None, None, None),
                };
                self.frames.push(crate::CallFrame {
                    function: text,
                    source_id,
                    span: local_span(frame.span, &self.path)?,
                    source_owner,
                    diagnostic_source: match &frame.source {
                        runmat_execution::value::ExceptionFrameSource::Detached(presentation) => {
                            match (presentation.line, presentation.column) {
                                (Some(line), Some(column)) => {
                                    Some(crate::CallFrameDiagnosticSource::detached(
                                        std::sync::Arc::from(presentation.display_name.as_str()),
                                        line,
                                        column,
                                    ))
                                }
                                (None, None) => {
                                    Some(crate::CallFrameDiagnosticSource::detached_unknown(
                                        std::sync::Arc::from(presentation.display_name.as_str()),
                                    ))
                                }
                                _ => {
                                    return Err(ValueCodecError::invalid(
                                        &self.path,
                                        "detached diagnostic coordinates must be present together",
                                    ))
                                }
                            }
                        }
                        runmat_execution::value::ExceptionFrameSource::Admitted(_) => {
                            selected_diagnostic
                        }
                        runmat_execution::value::ExceptionFrameSource::Unknown => None,
                    },
                });
                Stage::Frame(index + 1)
            }
            Stage::CallStack(index) => {
                self.call_stack.push(text);
                Stage::CallStack(index + 1)
            }
            Stage::Phase => {
                self.phase = Some(text);
                Stage::Complete
            }
            Stage::Complete => Stage::Complete,
        };
        Ok(())
    }

    fn finish(&mut self) -> Result<Value, ValueCodecError> {
        let identifier = self.identifier.take().expect("decoded identifier");
        let message = self.message.take().expect("decoded message");
        let stack = std::mem::take(&mut self.stack);
        let causes = self
            .causes
            .take()
            .map_or_else(Default::default, UnboundedExceptionCausesBuilder::finish);
        let exception = if let Some(metadata) = self.metadata() {
            let mut error = crate::RuntimeError::new(message.clone());
            error.identifier = Some(identifier.clone());
            error.span = local_span(metadata.span, &self.path)?.map(Into::into);
            error.context = crate::ErrorContext {
                builtin: self.builtin.take(),
                task_id: self.task_id.take(),
                call_frames: std::mem::take(&mut self.frames),
                call_frames_elided: local(metadata.call_frames_elided, &self.path)?,
                call_stack: std::mem::take(&mut self.call_stack),
                phase: self.phase.take(),
            };
            error.gpu_gather_retry = match metadata.gpu_gather_retry {
                ExceptionGpuGatherRetry::Legacy => crate::GpuGatherRetry::Legacy,
                ExceptionGpuGatherRetry::Never => crate::GpuGatherRetry::Never,
                ExceptionGpuGatherRetry::Requested => crate::GpuGatherRetry::Requested,
            };
            error.failure_origin = match metadata.failure_origin {
                ExceptionFailureOrigin::Unclassified => {
                    runmat_async::RuntimeFailureOrigin::Unclassified
                }
                ExceptionFailureOrigin::LanguageEvaluation => {
                    runmat_async::RuntimeFailureOrigin::LanguageEvaluation
                }
                ExceptionFailureOrigin::ExecutionControlCancellation => {
                    runmat_async::RuntimeFailureOrigin::ExecutionControlCancellation
                }
            };
            // The value and its error carry the same cause owner so a
            // decoded exception can rethrow without rebuilding the tree.
            let original = RuntimeErrorOwner::new(causes.retain_in_error(error));
            MException::from_runtime_error(identifier, message, stack, original)
        } else {
            MException::from_parts_unbounded(MExceptionParts {
                identifier: identifier.into(),
                message: message.into(),
                stack: MException::stack_from_unbounded(stack),
                causes,
                original: None,
            })
        };
        Ok(Value::MException(exception))
    }

    pub(super) fn path(&self) -> &ControlPath<'a> {
        &self.path
    }
}

fn cause_error(path: &str, source: runmat_value::ExceptionCauseError) -> ValueCodecError {
    match source {
        runmat_value::ExceptionCauseError::Limit => {
            ValueCodecError::invalid(path, source.to_string())
        }
        runmat_value::ExceptionCauseError::Allocation => ValueCodecError::allocation(
            path,
            crate::context::host_allocation::HostAllocationError::Numeric(
                runmat_value::ExactHostNumericAllocationError::AllocationFailed,
            ),
        ),
    }
}

fn local(value: u64, path: &str) -> Result<usize, ValueCodecError> {
    usize::try_from(value)
        .map_err(|_| ValueCodecError::invalid(path, "exception metadata exceeds local width"))
}

fn local_span(
    value: Option<(u64, u64)>,
    path: &str,
) -> Result<Option<(usize, usize)>, ValueCodecError> {
    value
        .map(|(start, length)| Ok((local(start, path)?, local(length, path)?)))
        .transpose()
}
