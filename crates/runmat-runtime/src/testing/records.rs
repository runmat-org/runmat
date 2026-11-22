//! Project real sequenced test events to the language's diagnostic values.

mod exception;
mod filter;
mod stack;

pub(crate) use filter::{admits_diagnostic_record_array, select, RecordSelection};

use std::collections::BTreeMap;

use runmat_test::event::{TestEvent, TestEventPayload};
use runmat_test::lifecycle::{ExecutionPhase, QualificationKind};
use runmat_test::result::Diagnostic;
use runmat_types::standard::{
    UNIT_TEST_DIAGNOSTIC_RESULT, UNIT_TEST_EXCEPTION_RECORD, UNIT_TEST_FILE_ARTIFACT,
    UNIT_TEST_LOGGED_RECORD, UNIT_TEST_QUALIFICATION_RECORD, UNIT_TEST_SCOPE, UNIT_TEST_VERBOSITY,
};
use runmat_value::{BuiltinObjectArrayFamily, Value};

use crate::context::host_allocation::{
    HostAllocationError, HostAllocationPolicy, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::execution::object_array::{Class, ObjectArrayConstruction};
use crate::execution::{RootedValue, RootedValues};
use crate::runtime_error::RuntimeErrorOwner;
use crate::{BuiltinResult, RuntimeError};

use super::runner_text::{
    ensure_scope_class, ensure_verbosity_class, DiagnosticRecordingSettings, TestVerbosity,
};

#[derive(Clone, Copy)]
enum RecordedEvent {
    Qualification {
        kind: QualificationKind,
        passed: bool,
    },
    Logged(TestVerbosity),
    Exception,
}

impl RecordedEvent {
    fn describe(self) -> (runmat_types::StaticClassIdentity, &'static str) {
        match self {
            Self::Qualification { kind, passed } => (
                UNIT_TEST_QUALIFICATION_RECORD,
                if passed {
                    kind.passing_event()
                } else {
                    match kind {
                        QualificationKind::VerificationFailed => "VerificationFailed",
                        QualificationKind::AssumptionFailed => "AssumptionFailed",
                        QualificationKind::AssertionFailed => "AssertionFailed",
                        QualificationKind::FatalAssertionFailed => "FatalAssertionFailed",
                    }
                },
            ),
            Self::Logged(_) => (UNIT_TEST_LOGGED_RECORD, "DiagnosticLogged"),
            Self::Exception => (UNIT_TEST_EXCEPTION_RECORD, "ExceptionThrown"),
        }
    }
}

fn event_to_record(
    event: &TestEvent,
    settings: DiagnosticRecordingSettings,
) -> Option<(RecordedEvent, &Diagnostic)> {
    match &event.payload {
        TestEventPayload::Qualification {
            kind, diagnostic, ..
        } => Some((
            RecordedEvent::Qualification {
                kind: *kind,
                passed: false,
            },
            diagnostic,
        )),
        TestEventPayload::Diagnostic { diagnostic, .. } => {
            if let Some(level) = TestVerbosity::logged_level(diagnostic) {
                (level <= settings.logging).then_some((RecordedEvent::Logged(level), diagnostic))
            } else if diagnostic.identifier == "runmat:test:UncaughtError" {
                Some((RecordedEvent::Exception, diagnostic))
            } else if settings.include_passing {
                QualificationKind::passing_kind(&diagnostic.identifier).map(|kind| {
                    (
                        RecordedEvent::Qualification { kind, passed: true },
                        diagnostic,
                    )
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

/// `events` must be the exact slice for one case in its execution order.
/// Console verbosity does not change the default recorder's filtering.
pub fn recorded_test_details_in_context(
    runtime: &RuntimeContext,
    location: &str,
    events: &[TestEvent],
    exceptions: &BTreeMap<u64, RuntimeErrorOwner>,
    settings: DiagnosticRecordingSettings,
    artifacts: Option<&super::LocalTestArtifacts>,
) -> BuiltinResult<RootedValue> {
    recorded_test_details_from_events(
        runtime,
        location,
        events.iter(),
        exceptions,
        settings,
        artifacts,
    )
}

/// Consume the exact sequenced records for one attempt. Class events may
/// belong to the original class activation even after a sibling starts.
#[doc(hidden)]
pub fn recorded_test_details_from_events<'a>(
    runtime: &RuntimeContext,
    location: &str,
    events: impl Iterator<Item = &'a TestEvent> + Clone,
    exceptions: &BTreeMap<u64, RuntimeErrorOwner>,
    settings: DiagnosticRecordingSettings,
    artifacts: Option<&super::LocalTestArtifacts>,
) -> BuiltinResult<RootedValue> {
    crate::context::with_original_scope(Some(runtime), || {
        super::ensure_testing_classes();
        ensure_scope_class();
        ensure_verbosity_class();
        let mut selected = events.filter_map(|event| {
            let (kind, diagnostic) = event_to_record(event, settings)?;
            Some((event.sequence, kind, diagnostic))
        });
        let values =
            RootedValues::try_initialize_in_context(selected.clone().count(), runtime, |_| {
                let (sequence, kind, diagnostic) = selected
                    .next()
                    .expect("record count from the same selected events");
                record_value(
                    runtime,
                    location,
                    kind,
                    diagnostic,
                    exceptions.get(&sequence),
                    settings.detail,
                    artifacts,
                )
                .map(|value| value.with_owned(|value| value))
            })?;
        let records = if values.len() == 1 {
            RootedValue::in_context(values[0].clone(), runtime)?
        } else {
            let family = BuiltinObjectArrayFamily::DiagnosticRecord;
            let class = family
                .common_class(values.iter().map(Some))
                .ok_or_else(|| {
                    projection("diagnostic array contains a value of an unexpected class".into())
                })?;
            let mut output = ObjectArrayConstruction::new(
                Some(runtime),
                Class::BuiltinFamily(family, class),
                values.len(),
                &[1, values.len()],
                std::iter::empty(),
                false,
            )?;
            for value in values.iter() {
                output.push(value.clone())?;
            }
            output.finish()?
        };
        crate::execution::construct_struct_from_fields_in_context(
            runtime,
            std::iter::once(("DiagnosticRecord", records.value())),
        )
    })
}

fn record_value(
    runtime: &RuntimeContext,
    location: &str,
    kind: RecordedEvent,
    diagnostic: &Diagnostic,
    captured_exception: Option<&RuntimeErrorOwner>,
    detail: TestVerbosity,
    artifacts: Option<&super::LocalTestArtifacts>,
) -> BuiltinResult<RootedValue> {
    let (class, event) = kind.describe();
    let scope = match diagnostic.phase {
        ExecutionPhase::ClassSetup | ExecutionPhase::ClassTeardown => "TestClass",
        ExecutionPhase::RunSetup
        | ExecutionPhase::RunTeardown
        | ExecutionPhase::SuiteSetup
        | ExecutionPhase::SuiteTeardown => "SharedTestFixture",
        _ => "TestMethod",
    };
    let scope = crate::object::resolve::enumeration_value_in(
        Some(runtime),
        &UNIT_TEST_SCOPE.owned(),
        scope,
    )?;
    let report = match kind {
        RecordedEvent::Qualification { .. } => {
            let (framework, user) = diagnostic.qualification_messages();
            full_report(runtime, framework, user, diagnostic, detail)?
        }
        _ => full_report(runtime, &diagnostic.message, None, diagnostic, detail)?,
    };
    let stack = match kind {
        RecordedEvent::Exception => stack::from_exception(runtime, captured_exception)?,
        _ => stack::from_source(runtime, diagnostic.source.as_ref())?,
    };
    let fields = [
        ("Event", char_value(runtime, event)?),
        ("EventScope", scope.value().clone()),
        ("EventLocation", char_value(runtime, location)?),
        ("Report", report.clone()),
        ("Stack", stack.value().clone()),
    ];
    let receipts = artifacts.and_then(|owner| owner.receipts(diagnostic.local_artifact_receipt()?));
    match kind {
        RecordedEvent::Qualification { .. } => {
            let (framework, user) = diagnostic.qualification_messages();
            let diagnosed = diagnostic_result(runtime, char_value(runtime, framework)?, &[])?;
            let empty = empty_diagnostic_results(runtime)?;
            let additional = additional_diagnostic_results(runtime, diagnostic, artifacts)?;
            let user_result = user
                .map(|user| {
                    let receipts = receipts.as_deref().unwrap_or_default();
                    diagnostic_result(
                        runtime,
                        artifact_diagnostic_text(runtime, user, receipts)?,
                        receipts,
                    )
                })
                .transpose()?;
            let results = [
                (
                    "TestDiagnosticResults",
                    user_result.as_ref().unwrap_or(&empty).value(),
                ),
                ("FrameworkDiagnosticResults", diagnosed.value()),
                ("AdditionalDiagnosticResults", additional.value()),
            ];
            super::object_from_fields_in_context(
                runtime,
                class.display_name(),
                fields.iter().map(|(k, v)| (*k, v)).chain(results),
            )
        }
        RecordedEvent::Logged(level) => {
            let receipts = receipts.as_deref().unwrap_or_default();
            let text = if !receipts.is_empty() {
                artifact_diagnostic_text(runtime, &diagnostic.message, receipts)?
            } else if matches!(detail, TestVerbosity::None | TestVerbosity::Verbose) {
                char_value(runtime, &diagnostic.message)?
            } else {
                report
            };
            let detail = diagnostic_result(runtime, text, receipts)?;
            let timestamp = crate::builtins::datetime::datetime_from_observed_epoch_millis(
                runtime,
                diagnostic.log_epoch_millis(),
            )?;
            let level = crate::object::resolve::enumeration_value_in(
                Some(runtime),
                &UNIT_TEST_VERBOSITY.owned(),
                level.member(),
            )?;
            super::object_from_fields_in_context(
                runtime,
                class.display_name(),
                fields.iter().map(|(k, v)| (*k, v)).chain([
                    ("LoggedDiagnosticResult", detail.value()),
                    ("Verbosity", level.value()),
                    ("Timestamp", timestamp.value()),
                ]),
            )
        }
        RecordedEvent::Exception => {
            let value = RootedValue::in_context(
                exception::value(runtime, captured_exception, diagnostic)?,
                runtime,
            )?;
            let additional = additional_diagnostic_results(runtime, diagnostic, artifacts)?;
            super::object_from_fields_in_context(
                runtime,
                class.display_name(),
                fields.iter().map(|(k, v)| (*k, v)).chain([
                    ("Exception", value.value()),
                    ("AdditionalDiagnosticResults", additional.value()),
                ]),
            )
        }
    }
}

fn full_report(
    runtime: &RuntimeContext,
    framework: &str,
    user: Option<&str>,
    diagnostic: &Diagnostic,
    detail: TestVerbosity,
) -> BuiltinResult<Value> {
    if detail == TestVerbosity::None {
        return char_value(runtime, "");
    }
    if detail == TestVerbosity::Terse {
        return char_value(runtime, framework);
    }
    if detail == TestVerbosity::Concise
        || (detail == TestVerbosity::Detailed && diagnostic.failure_diagnostics().next().is_none())
    {
        return match user {
            Some(user) => char_parts(runtime, &[framework, "\n", user]),
            None => char_value(runtime, framework),
        };
    }
    let mut parts = vec![framework];
    if let Some(user) = user {
        parts.extend(["\n", user]);
    }
    for additional in diagnostic.failure_diagnostics() {
        parts.extend(["\n", additional]);
    }
    if detail == TestVerbosity::Verbose {
        for property in diagnostic.additional_visible_details() {
            if !matches!(
                property.label.as_str(),
                "FrameworkDiagnostic" | "ObservedEpochMillis" | "Verbosity"
            ) {
                parts.extend(["\n", property.label.as_str(), ": ", property.value.as_str()]);
            }
        }
    }
    char_parts(runtime, &parts)
}

fn additional_diagnostic_results(
    runtime: &RuntimeContext,
    diagnostic: &Diagnostic,
    artifacts: Option<&super::LocalTestArtifacts>,
) -> BuiltinResult<RootedValue> {
    let mut messages = diagnostic.failure_diagnostics();
    let count = diagnostic.failure_diagnostics().count();
    let results = RootedValues::try_initialize_in_context(count, runtime, |index| {
        let text = messages.next().expect("count from the same diagnostic");
        let receipts = artifacts
            .and_then(|owner| owner.receipts(diagnostic.additional_artifact_receipt(index)?));
        let receipts = receipts.as_deref().unwrap_or_default();
        diagnostic_result(
            runtime,
            artifact_diagnostic_text(runtime, text, receipts)?,
            receipts,
        )
        .map(|value| value.with_owned(|value| value))
    })?;
    super::object_array_or_scalar_in_context(runtime, UNIT_TEST_DIAGNOSTIC_RESULT, results)
}

fn diagnostic_result(
    runtime: &RuntimeContext,
    diagnostic_text: Value,
    receipts: &[super::LocalTestArtifactReceipt],
) -> BuiltinResult<RootedValue> {
    let artifacts = artifacts_value(runtime, receipts)?;
    super::object_from_fields_in_context(
        runtime,
        UNIT_TEST_DIAGNOSTIC_RESULT.display_name(),
        [
            ("DiagnosticText", &diagnostic_text),
            ("Artifacts", artifacts.value()),
        ]
        .into_iter(),
    )
}

pub(super) fn artifacts_value(
    runtime: &RuntimeContext,
    receipts: &[super::LocalTestArtifactReceipt],
) -> BuiltinResult<RootedValue> {
    let receipts = RootedValues::try_initialize_in_context(receipts.len(), runtime, |index| {
        file_artifact_value(runtime, &receipts[index]).map(|value| value.with_owned(|value| value))
    })?;
    super::object_array_or_scalar_in_context(runtime, UNIT_TEST_FILE_ARTIFACT, receipts)
}

fn file_artifact_value(
    runtime: &RuntimeContext,
    receipt: &super::LocalTestArtifactReceipt,
) -> BuiltinResult<RootedValue> {
    // The absolute logical path was selected before publication and comes
    // from the run's retained local receipt, never from a test event string.
    let path = &receipt.path;
    let text = |source: Option<&std::ffi::OsStr>| {
        let source = source.and_then(std::ffi::OsStr::to_str).ok_or_else(|| {
            projection("published test artifact path cannot be represented as text".into())
        })?;
        crate::call::argument_text::copy_str(source, Some(runtime))
            .map(|text| Value::String(text.into()))
    };
    let fields = [
        ("Name", text(path.file_name())?),
        (
            "Location",
            text(path.parent().map(std::path::Path::as_os_str))?,
        ),
        ("FullPath", text(Some(path.as_os_str()))?),
    ];
    let object = super::object_from_fields_in_context(
        runtime,
        UNIT_TEST_FILE_ARTIFACT.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
    )?;
    let root = runmat_gc::gc_allocate_rooted(object.value().clone()).map_err(|source| {
        crate::build_runtime_error("could not allocate a test artifact receiver")
            .with_identifier("RunMat:Testing:ArtifactReceiverAllocation")
            .with_source(source)
            .build()
    })?;
    RootedValue::in_context(
        Value::HandleObject(runmat_value::HandleRef {
            class_name: UNIT_TEST_FILE_ARTIFACT.into(),
            target: root.handle(),
            valid: true,
        }),
        runtime,
    )
}

fn empty_diagnostic_results(runtime: &RuntimeContext) -> BuiltinResult<RootedValue> {
    super::object_array_or_scalar_in_context(
        runtime,
        UNIT_TEST_DIAGNOSTIC_RESULT,
        RootedValues::try_initialize_in_context(0, runtime, |_| -> BuiltinResult<Value> {
            unreachable!("empty diagnostic result row")
        })?,
    )
}

pub(super) fn char_value(runtime: &RuntimeContext, text: &str) -> BuiltinResult<Value> {
    char_parts(runtime, &[text])
}

pub(super) fn artifact_diagnostic_text(
    runtime: &RuntimeContext,
    message: &str,
    receipts: &[super::LocalTestArtifactReceipt],
) -> BuiltinResult<Value> {
    if receipts.is_empty() {
        return char_value(runtime, message);
    }
    let mut parts = vec![message];
    for receipt in receipts {
        let path = receipt.path.to_str().ok_or_else(|| {
            projection("published test artifact path cannot be represented as text".into())
        })?;
        parts.extend(["\n", path]);
    }
    char_parts(runtime, &parts)
}

fn char_parts(runtime: &RuntimeContext, parts: &[&str]) -> BuiltinResult<Value> {
    use crate::builtins::common::character_output::{self, CharacterBuildErrors};
    if HostAllocationReceipt::policy(Some(runtime)).map_err(|source| allocation(runtime, source))?
        == HostAllocationPolicy::Unbounded
    {
        let array = match parts {
            [part] => runmat_value::CharArray::new_row(part),
            _ => runmat_value::CharArray::new_row(&parts.concat()),
        };
        return Ok(Value::CharArray(array));
    }
    let units = || parts.iter().flat_map(|part| part.encode_utf16());
    let count = parts.iter().try_fold(0usize, |count, part| {
        count
            .checked_add(part.encode_utf16().count())
            .ok_or_else(|| allocation(runtime, HostAllocationError::Overflow))
    })?;
    character_output::build(
        runtime,
        2,
        count,
        0,
        |axis| Ok(if axis == 0 { 1 } else { count }),
        |slots, _, receipt| {
            for (index, (slot, unit)) in slots.iter_mut().zip(units()).enumerate() {
                if index.is_multiple_of(character_output::CHECKPOINT_CHUNK) {
                    receipt
                        .checkpoint(runtime)
                        .map_err(|err| allocation(runtime, err))?;
                }
                *slot = runmat_value::Utf16CodeUnit::from_raw(unit);
            }
            Ok(())
        },
        CharacterBuildErrors {
            admission: allocation,
            invalid: projection,
        },
    )
    .map(Value::CharArray)
}

fn allocation(runtime: &RuntimeContext, source: HostAllocationError) -> RuntimeError {
    crate::context::host_allocation::host_allocation_runtime_error(
        Some(runtime),
        "RunMat:Testing:Allocation",
        "diagnostic record allocation failed",
        source,
    )
}

fn projection(message: String) -> RuntimeError {
    crate::runtime_error::semantic_error("Testing:Projection", message)
}
