//! Selected language ingress and truthful status/info projection.
use super::*;
use crate::call::BuiltinArguments;
use crate::context::host_allocation::CapturedHostAllocation;
use crate::execution::RootedValue;
use runmat_value::{CharArray, Utf8Text, Value};

/// These are report prerequisites, not MATLAB's source-modified PartialData.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProfilerReportPrerequisites {
    pub incomplete_call_routes: bool,
    pub unidentified_invocations: usize,
    pub unidentified_scripts: usize,
    pub script_function_table_unavailable: usize,
    pub unidentified_direct_parent_calls: usize,
    pub unidentified_direct_child_calls: usize,
    pub function_names_unavailable: bool,
    pub known_function_fields: ProfilerKnownFunctionTableEvidence,
    /// Known row fields do not establish the complete MATLAB field schema.
    pub function_table_schema_unqualified: bool,
    pub matlab_line_counts_unqualified: bool,
    pub clock_precision_unavailable: bool,
    pub clock_speed_unavailable: bool,
    pub collection_fault: Option<ProfilerFault>,
    pub collection_truncated_by: Option<ProfilerTruncatedBy>,
    pub control_stopped_invocations: usize,
}
impl std::fmt::Display for ProfilerReportPrerequisites {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "profile report prerequisites are unavailable: {self:?}"
        )
    }
}
impl std::error::Error for ProfilerReportPrerequisites {}

/// Exact retained observations; unsupported MATLAB fields remain absent.
pub struct ProfilerInfoProjection {
    snapshot: ProfilerSnapshot,
}
impl ProfilerInfoProjection {
    pub fn snapshot(&self) -> &ProfilerSnapshot {
        &self.snapshot
    }
    pub fn prerequisites(&self) -> ProfilerReportPrerequisites {
        self.snapshot.report_prerequisites()
    }
}
impl ProfilerSnapshot {
    pub fn report_prerequisites(&self) -> ProfilerReportPrerequisites {
        let status = self.status;
        let known_function_fields = self.known_function_table_evidence();
        let (unidentified_direct_parent_calls, unidentified_direct_child_calls) = self
            .functions()
            .iter()
            .fold((0, 0), |(parents, children), function| {
                (
                    parents + function.unidentified_direct_parent_calls,
                    children + function.unidentified_direct_child_calls,
                )
            });
        ProfilerReportPrerequisites {
            incomplete_call_routes: !self.complete_call_coverage(),
            unidentified_invocations: self
                .invocations()
                .iter()
                .filter(|entry| entry.function.is_none() && entry.script_definition().is_none())
                .count(),
            unidentified_scripts: status.unidentified_scripts,
            unidentified_direct_parent_calls,
            unidentified_direct_child_calls,
            script_function_table_unavailable: self
                .invocations()
                .iter()
                .filter(|entry| entry.script_definition().is_some() && entry.function.is_none())
                .count(),
            function_names_unavailable: known_function_fields.missing_function_names != 0,
            known_function_fields,
            function_table_schema_unqualified: true,
            matlab_line_counts_unqualified: !self.matlab_line_counts_qualified(),
            clock_precision_unavailable: self.clock_precision().is_none(),
            clock_speed_unavailable: self.clock_speed_hz().is_none(),
            collection_fault: status.fault,
            collection_truncated_by: status.truncated_by,
            control_stopped_invocations: status.control_stopped,
        }
    }
}
#[allow(clippy::large_enum_variant)]
pub enum ProfilerLanguageProjection {
    Changed,
    Status(RootedValue),
    Info(ProfilerInfoProjection),
    /// `profile('info')` with no collected statistics.
    EmptyInfo(ProfilerOptions),
    /// `profile viewer`: collection stopped; the caller presents this report.
    Viewer(Box<ProfilerLanguageProjection>),
}

impl ProfilerLanguageProjection {
    /// A completed transition publishes nothing; status and info publish
    /// their structures. Info builds the full R2026a report from the stopped
    /// snapshot.
    pub async fn into_language_value(
        self,
        runtime: &RuntimeContext,
    ) -> Result<Option<RootedValue>, crate::RuntimeError> {
        match self {
            Self::Changed => Ok(None),
            Self::Status(value) => Ok(Some(value)),
            Self::EmptyInfo(options) => {
                let captured = CapturedHostAllocation::capture(runtime)
                    .map_err(|cause| allocation(runtime, cause))?;
                super::full_report::empty_info_report(
                    runtime,
                    &captured,
                    options.history,
                    options.timer,
                )
                .map(Some)
            }
            Self::Viewer(report) => {
                runtime.present_profiler_viewer(*report).await?;
                Ok(None)
            }
            Self::Info(info) => {
                let captured = CapturedHostAllocation::capture(runtime)
                    .map_err(|cause| allocation(runtime, cause))?;
                info.snapshot
                    .project_full_info_captured(runtime, &captured)
                    .await
                    .map(Some)
            }
        }
    }
}
pub(super) fn invalid(message: impl std::fmt::Display) -> crate::RuntimeError {
    crate::build_runtime_error(format!("profile: {message}"))
        .with_builtin("profile")
        .with_identifier("RunMat:Profiler:UnsupportedForm")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
pub(super) fn allocation(
    runtime: &RuntimeContext,
    cause: HostAllocationError,
) -> crate::RuntimeError {
    super::super::host_allocation::host_allocation_runtime_error(
        Some(runtime),
        "RunMat:Profiler:ProjectionAllocation",
        "profile projection admission failed",
        cause,
    )
}
fn invalid_string(message: String) -> crate::RuntimeError {
    invalid(message)
}
pub(super) fn character_parts_captured(
    runtime: &RuntimeContext,
    captured: &super::super::host_allocation::CapturedHostAllocation,
    parts: &[&str],
) -> Result<Value, crate::RuntimeError> {
    captured
        .check(runtime)
        .map_err(|cause| allocation(runtime, cause))?;
    if captured.control_owner().is_none() {
        if let [text] = parts {
            let value = Value::CharArray(CharArray::new_row(text));
            captured
                .check(runtime)
                .map_err(|cause| allocation(runtime, cause))?;
            return Ok(value);
        }
        let bytes = parts
            .iter()
            .try_fold(0usize, |total, text| total.checked_add(text.len()))
            .ok_or_else(|| invalid("character byte length overflows"))?;
        let mut text = String::with_capacity(bytes);
        for part in parts {
            text.push_str(part);
        }
        let value = Value::CharArray(CharArray::new_row(&text));
        captured
            .check(runtime)
            .map_err(|cause| allocation(runtime, cause))?;
        return Ok(value);
    }
    let count = parts
        .iter()
        .try_fold(0usize, |total, text| {
            total.checked_add(text.encode_utf16().count())
        })
        .ok_or_else(|| invalid("character length overflows"))?;
    crate::builtins::common::character_output::build_captured(
        runtime,
        captured,
        2,
        count,
        0,
        |axis| Ok(if axis == 0 { 1 } else { count }),
        |units, _, receipt| {
            for (index, (unit, value)) in units
                .iter_mut()
                .zip(parts.iter().flat_map(|text| text.encode_utf16()))
                .enumerate()
            {
                if index.is_multiple_of(crate::builtins::common::character_output::CHECKPOINT_CHUNK)
                {
                    receipt
                        .checkpoint(runtime)
                        .map_err(|cause| allocation(runtime, cause))?;
                }
                *unit = runmat_value::Utf16CodeUnit::from_raw(value);
            }
            Ok(())
        },
        crate::builtins::common::character_output::CharacterBuildErrors {
            admission: allocation,
            invalid: invalid_string,
        },
    )
    .map(Value::CharArray)
}
impl ProfilerControlStatus {
    /// The documented five status fields in reference order. DetailLevel is the
    /// fixed requested level, not certification of native/MEX observation.
    pub fn project_language_status(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<RootedValue, crate::RuntimeError> {
        let captured = super::super::host_allocation::CapturedHostAllocation::capture(runtime)
            .map_err(|cause| allocation(runtime, cause))?;
        self.project_language_status_captured(runtime, &captured)
    }

    pub(super) fn project_language_status_captured(
        &self,
        runtime: &RuntimeContext,
        captured: &super::super::host_allocation::CapturedHostAllocation,
    ) -> Result<RootedValue, crate::RuntimeError> {
        captured
            .check(runtime)
            .map_err(|cause| allocation(runtime, cause))?;
        if self.options.history_size as u128 > (1u128 << 53) {
            return Err(invalid("HistorySize has no exact double projection"));
        }
        let fields = [
            (
                "ProfilerStatus",
                character_parts_captured(
                    runtime,
                    captured,
                    &[if self.collector.is_some_and(|status| status.running) {
                        "on"
                    } else {
                        "off"
                    }],
                )?,
            ),
            (
                "DetailLevel",
                character_parts_captured(runtime, captured, &["mmex"])?,
            ),
            (
                "Timer",
                character_parts_captured(
                    runtime,
                    captured,
                    &[match self.options.timer {
                        RuntimeObservationClockMode::Performance => "performance",
                        RuntimeObservationClockMode::Processor => "processor",
                        RuntimeObservationClockMode::Real => "real",
                        RuntimeObservationClockMode::Cpu => "cpu",
                    }],
                )?,
            ),
            (
                "HistoryTracking",
                character_parts_captured(
                    runtime,
                    captured,
                    &[match self.options.history {
                        ProfilerHistoryMode::None => "off",
                        ProfilerHistoryMode::Sequence => "on",
                        ProfilerHistoryMode::Timestamp => "timestamp",
                    }],
                )?,
            ),
            ("HistorySize", Value::Num(self.options.history_size as f64)),
        ];
        // Fields contain only native character/numeric owners, no GC handles.
        captured
            .check(runtime)
            .map_err(|cause| allocation(runtime, cause))?;
        let result = crate::execution::structure::construct_struct_from_fields_in_captured_context(
            runtime,
            captured,
            fields.iter().map(|(name, value)| (*name, value)),
        )?;
        captured
            .check(runtime)
            .map_err(|cause| allocation(runtime, cause))?;
        Ok(result)
    }
}
impl RuntimeContext {
    /// The language adapter consumes an explicitly installed session ceiling,
    /// never caller-supplied capacity numbers or an ambient default policy.
    pub async fn dispatch_selected_profile_arguments(
        &self,
        args: BuiltinArguments,
        requested_outputs: usize,
    ) -> Result<ProfilerLanguageProjection, crate::RuntimeError> {
        self.dispatch_profile_with_budget(args, requested_outputs, self.profiler_control_budget())
            .await
    }

    /// Selected language arguments stay rooted through dispatch.
    /// Controls require zero outputs, status/info one; implicit display is open.
    pub async fn dispatch_profile_arguments(
        &self,
        args: BuiltinArguments,
        requested_outputs: usize,
        budget: ProfilerControlBudget,
    ) -> Result<ProfilerLanguageProjection, crate::RuntimeError> {
        self.dispatch_profile_with_budget(args, requested_outputs, Some(budget))
            .await
    }

    async fn dispatch_profile_with_budget(
        &self,
        args: BuiltinArguments,
        requested_outputs: usize,
        budget: Option<ProfilerControlBudget>,
    ) -> Result<ProfilerLanguageProjection, crate::RuntimeError> {
        let captured =
            CapturedHostAllocation::capture(self).map_err(|cause| allocation(self, cause))?;
        let check = || {
            captured
                .check(self)
                .map_err(|cause| allocation(self, cause))
        };
        let owner = captured.control_owner();
        let mut tokens: HostControlVec<Utf8Text> =
            HostControlVec::with_capacity(args.len(), owner.as_ref())
                .map_err(|cause| allocation(self, cause))?;
        let mut cooperation = self.cpu_cooperation();
        for value in args.iter() {
            let turn = cooperation.checkpoint(1).await;
            check()?;
            turn.map_err(|cause| cause.into_runtime_error_in_context(Some(self)))?;
            let history_size = tokens
                .last()
                .is_some_and(|token| token.as_str() == "-historysize");
            let token = if history_size
                && matches!(value, Value::Num(_) | Value::Int(_) | Value::Tensor(_))
            {
                let size =
                    crate::builtins::common::tensor::parse_dimension(value, "profile history size")
                        .map_err(invalid)?;
                let size = u64::try_from(size)
                    .map_err(|_| invalid("history size exceeds supported integer range"))?;
                crate::call::argument_text::convert_captured(
                    &Value::Int(runmat_value::IntValue::U64(size)),
                    self,
                    &captured,
                )?
            } else {
                if !matches!(
                    value,
                    Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
                ) {
                    return Err(invalid(
                        "options must be text, except a numeric history size",
                    ));
                }
                if let Value::StringArray(array) = value {
                    array.validate_layout().map_err(invalid)?;
                }
                crate::call::argument_text::convert_captured(value, self, &captured)?
            };
            tokens
                .try_push(token)
                .map_err(|_| invalid("argument backing exceeded its admitted size"))?;
        }
        if tokens.len() == 1 && tokens[0].as_str() == "viewer" {
            if requested_outputs != 0 {
                return Err(invalid("profile viewer returns no outputs"));
            }
            return Ok(ProfilerLanguageProjection::Viewer(Box::new(
                self.apply_profile_request_captured(
                    ProfilerControlRequest::current_report(),
                    budget,
                    &captured,
                )
                .await?,
            )));
        }
        let request = ProfilerControlRequest::parse_tokens(tokens.iter().map(|text| text.as_str()))
            .map_err(|cause| invalid(format_args!("{cause:?}")))?;
        let returns_value = matches!(
            request.action,
            Some(ProfilerAction::Info | ProfilerAction::Status)
        );
        if requested_outputs > usize::from(returns_value) {
            return Err(invalid(
                "only profile('info') and profile('status') return an output",
            ));
        }
        self.apply_profile_request_captured(request, budget, &captured)
            .await
    }

    /// Bare profsave uses the same selected Info transaction without creating
    /// a second language invocation or reselecting allocation authority.
    pub(super) async fn dispatch_current_profiler_report_captured(
        &self,
        captured: &CapturedHostAllocation,
    ) -> Result<ProfilerLanguageProjection, crate::RuntimeError> {
        self.apply_profile_request_captured(
            ProfilerControlRequest::current_report(),
            self.profiler_control_budget(),
            captured,
        )
        .await
    }

    async fn apply_profile_request_captured(
        &self,
        request: ProfilerControlRequest,
        budget: Option<ProfilerControlBudget>,
        captured: &CapturedHostAllocation,
    ) -> Result<ProfilerLanguageProjection, crate::RuntimeError> {
        let check = || {
            captured
                .check(self)
                .map_err(|cause| allocation(self, cause))
        };
        check()?;
        if request.action == Some(ProfilerAction::Info)
            && self.profiler_collector_status().is_none()
        {
            return Ok(ProfilerLanguageProjection::EmptyInfo(
                self.profiler_control_status().options,
            ));
        }
        if request.action == Some(ProfilerAction::Status) {
            return self
                .profiler_control_status()
                .project_language_status_captured(self, captured)
                .map(ProfilerLanguageProjection::Status);
        }
        let budget = match budget {
            Some(budget) => Some(budget),
            None => self
                .use_native_profiler_control_defaults(captured)
                .map_err(collection_error)?,
        };
        let budget = budget.ok_or_else(|| {
            crate::build_runtime_error("profile requires a selected session control budget")
                .with_builtin("profile")
                .with_identifier("RunMat:Profiler:ControlUnavailable")
                .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                .build()
        })?;
        if self
            .profiler_collector_status()
            .is_some_and(|status| status.active != 0)
            && request.action != Some(ProfilerAction::Status)
            && !(self.profiler_control_budget().is_some()
                && matches!(
                    request.action,
                    Some(
                        ProfilerAction::On
                            | ProfilerAction::Off
                            | ProfilerAction::Info
                            | ProfilerAction::Clear
                    )
                ))
        {
            return Err(invalid(
                "language controls within live profiler frames are unqualified",
            ));
        }
        let result = self
            .control_profiler_with_capture(request, budget, Some(captured))
            .await;
        check()?;
        let result = result.map_err(collection_error)?;
        match result {
            ProfilerControlResult::Changed => Ok(ProfilerLanguageProjection::Changed),
            ProfilerControlResult::Status(status) => status
                .project_language_status_captured(self, captured)
                .map(ProfilerLanguageProjection::Status),
            ProfilerControlResult::Info(snapshot) => {
                check()?;
                Ok(ProfilerLanguageProjection::Info(ProfilerInfoProjection {
                    snapshot,
                }))
            }
        }
    }
}
