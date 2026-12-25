//! Selected Figure diagnostic evaluation shared by test recording owners.

use runmat_types::standard::UNIT_TEST_FIGURE_DIAGNOSTIC as FIGURE_DIAGNOSTIC;
use runmat_value::Value;
#[cfg(feature = "plot-core")]
use runmat_value::{GraphicsReceiverKind, GraphicsReceiverRef};

#[cfg(feature = "plot-core")]
use crate::builtins::plotting::figure_persistence::DiagnosticFigureFormat;
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::{BuiltinResult, RuntimeError};

#[cfg(feature = "plot-core")]
const FORMATS: [DiagnosticFigureFormat; 2] =
    [DiagnosticFigureFormat::Fig, DiagnosticFigureFormat::Png];
#[cfg(feature = "plot-core")]
const PREFIX: &str = "Figure_";

#[doc(hidden)]
#[derive(Clone, Debug)]
#[cfg(feature = "plot-core")]
pub struct FigureDiagnostic {
    diagnostic: RootedValue,
    receiver: GraphicsReceiverRef,
    formats: Vec<DiagnosticFigureFormat>,
    prefix: String,
}

// A headless runtime cannot retain a Figure diagnostic. Keep the existing
// callback protocol typed without inventing a headless Figure receiver.
#[doc(hidden)]
#[derive(Clone, Debug)]
#[cfg(not(feature = "plot-core"))]
pub enum FigureDiagnostic {}

#[doc(hidden)]
pub struct LocalDiagnostic {
    pub message: String,
    pub artifact_receipt: Option<String>,
    // A direct diagnose caller can inspect the local failure. Test events
    // still receive only the portable summary and the opaque receipt.
    #[cfg(feature = "plot-core")]
    failure: Option<RuntimeError>,
}

impl LocalDiagnostic {
    /// A callback's text diagnostic has no artifact or local publication result.
    pub fn from_text(message: String) -> Self {
        Self {
            message,
            artifact_receipt: None,
            #[cfg(feature = "plot-core")]
            failure: None,
        }
    }
}

#[cfg(feature = "plot-core")]
pub(crate) fn construct(
    runtime: &RuntimeContext,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let _scope = runtime.enter();
    let Some(input) = args.first() else {
        return Err(invalid("FigureDiagnostic requires a Figure").build());
    };
    let options = args.view().range(1..).map_err(|source| {
        invalid("failed to read FigureDiagnostic options")
            .with_source(source)
            .build()
    })?;
    if !runmat_builtins::FIGURE_DIAGNOSTIC_DESCRIPTOR.accepts_input_count(args.len()) {
        return Err(
            invalid("expected a Figure and optional Formats and Prefix name-value pairs").build(),
        );
    }
    let mut formats = None;
    let mut prefix = None;
    for pair in options.chunks_exact(2) {
        let name = text(pair.get(0).expect("complete name-value pair"), runtime)?;
        let value = pair.get(1).expect("complete name-value pair");
        if name.as_str().eq_ignore_ascii_case("Formats") && formats.is_none() {
            formats = Some(parse_formats(runtime, value)?);
        } else if name.as_str().eq_ignore_ascii_case("Prefix") && prefix.is_none() {
            prefix = Some(text(value, runtime)?);
        } else {
            return Err(invalid("specify Formats and Prefix at most once").build());
        }
    }
    let prefix = prefix.as_ref().map_or(PREFIX, |prefix| prefix.as_str());
    if !super::artifacts::valid_figure_prefix(prefix) {
        return Err(invalid("FigureDiagnostic Prefix must fit a local filename component").build());
    }
    let figure = retain_figure(runtime, input)?;
    let artifacts = super::records::artifacts_value(runtime, &[])?;
    let formats = formats.as_deref().unwrap_or(&FORMATS);
    let formats = formats
        .iter()
        .map(|format| format.standard_extension().to_owned())
        .collect::<Vec<_>>();
    let fields = [
        ("Figure", figure.value().clone()),
        ("Formats", super::objects::string_row(runtime, &formats)?),
        ("Prefix", super::records::char_value(runtime, prefix)?),
        ("DiagnosticText", super::records::char_value(runtime, "")?),
        ("Artifacts", artifacts.value().clone()),
    ];
    super::ensure_testing_classes();
    let object = super::object_from_fields_in_context(
        runtime,
        FIGURE_DIAGNOSTIC.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
    )?;
    let root = runmat_gc::gc_allocate_rooted(object.value().clone()).map_err(|source| {
        invalid("could not allocate the FigureDiagnostic handle")
            .with_source(source)
            .build()
    })?;
    RootedValue::in_context(
        Value::HandleObject(runmat_value::HandleRef {
            class_name: FIGURE_DIAGNOSTIC.into(),
            target: root.handle(),
            valid: true,
        }),
        runtime,
    )
}

#[cfg(feature = "plot-core")]
pub(crate) async fn diagnose(runtime: &RuntimeContext, value: &Value) -> BuiltinResult<()> {
    let request = FigureDiagnostic::from_value(runtime, value)?
        .ok_or_else(|| invalid("diagnose requires a FigureDiagnostic handle").build())?;
    let artifacts = match super::context::selected_test_artifacts(runtime) {
        Some(artifacts) => artifacts,
        None => super::LocalTestArtifacts::capture_interactive(runtime)?,
    };
    let outcome = request.evaluate(runtime, Some(&artifacts)).await;
    if let Some(failure) = outcome.failure {
        return Err(
            invalid(&format!("{} {}", outcome.message, failure.message()))
                .with_source(failure)
                .build(),
        );
    }
    Ok(())
}

#[cfg(feature = "plot-core")]
fn retain_figure(runtime: &RuntimeContext, input: &Value) -> BuiltinResult<RootedValue> {
    use crate::builtins::plotting::state::{
        figure_graphics_receiver, graphics_receiver_object, graphics_receiver_valid, FigureHandle,
    };
    let missing = || invalid("FigureDiagnostic requires a live Figure").build();
    if matches!(input, Value::HandleObject(_)) {
        let receiver = typed_figure(input).ok_or_else(missing)?;
        if !graphics_receiver_valid(&receiver) {
            return Err(missing());
        }
        return RootedValue::in_context(input.clone(), runtime);
    }
    // Ordinary figure() still emits a numeric coordinate in RunMat. It may
    // identify a live Figure only at construction; retain its actual lease.
    let coordinate = crate::builtins::plotting::op_common::handles::numeric_handle_scalar(input)
        .filter(|number| number.fract() == 0.0 && (1.0..=f64::from(u32::MAX)).contains(number))
        .ok_or_else(missing)?;
    let receiver = figure_graphics_receiver(FigureHandle::from(coordinate as u32))
        .map_err(|source| {
            invalid("could not retain the supplied Figure")
                .with_source(source)
                .build()
        })?
        .ok_or_else(missing)?;
    let figure = graphics_receiver_object(receiver)
        .map_err(|source| {
            invalid("could not retain the supplied Figure")
                .with_source(source)
                .build()
        })?
        .ok_or_else(missing)?;
    RootedValue::in_context(figure, runtime)
}

#[cfg(feature = "plot-core")]
fn typed_figure(value: &Value) -> Option<GraphicsReceiverRef> {
    let Value::HandleObject(figure) = value else {
        return None;
    };
    if figure.class_name != runmat_types::standard::FIGURE {
        return None;
    }
    crate::object::handle_validity::graphics_handle_lease(figure)
        .filter(|receiver| matches!(receiver.kind(), GraphicsReceiverKind::Figure { .. }))
}

#[cfg(feature = "plot-core")]
impl FigureDiagnostic {
    /// Read a framework FigureDiagnostic without exposing or rebuilding its
    /// receiver as a number. No GC borrow is retained over evaluation.
    pub(super) fn from_value(
        runtime: &RuntimeContext,
        value: &Value,
    ) -> BuiltinResult<Option<Self>> {
        let Value::HandleObject(handle) = value else {
            return Ok(None);
        };
        if handle.class_name != FIGURE_DIAGNOSTIC {
            return Ok(None);
        }
        let fields = runmat_gc::gc_with_value(&handle.target, |target| {
            let Value::Object(object) = target else {
                return None;
            };
            if !object.is_class(FIGURE_DIAGNOSTIC) || object.selected_class().is_some() {
                return None;
            }
            Some([
                object.property("Figure")?.clone(),
                object.property("Formats")?.clone(),
                object.property("Prefix")?.clone(),
            ])
        })
        .map_err(|source| {
            invalid("could not read the FigureDiagnostic receiver")
                .with_source(source)
                .build()
        })?
        .ok_or_else(|| invalid("invalid FigureDiagnostic receiver").build())?;
        let _roots = crate::execution::RootedValueLease::for_values_in_context(&fields, runtime)?;
        let [figure, formats, prefix] = &fields;
        let receiver = typed_figure(figure)
            .ok_or_else(|| invalid("FigureDiagnostic requires a selected Figure").build())?;
        let formats = parse_formats(runtime, formats)?;
        let prefix = text(prefix, runtime)?;
        let diagnostic = RootedValue::in_context(value.clone(), runtime)?;
        Ok(Some(Self {
            diagnostic,
            receiver,
            formats,
            prefix: prefix.as_str().to_owned(),
        }))
    }

    pub async fn evaluate(
        &self,
        runtime: &RuntimeContext,
        artifacts: Option<&super::LocalTestArtifacts>,
    ) -> LocalDiagnostic {
        // A qualification can suspend in the VM while this diagnostic
        // snapshots and encodes a Figure. Admit the exact rooted request
        // before constructing its exporter future and, while the selected
        // driver is active, poll it outside the suspended test's stack.
        let request = self.clone();
        let artifacts = artifacts.cloned();
        let selected = runtime.clone();
        match crate::context::run_selected_callback_continuation_with(runtime, move || async move {
            Ok(request
                .evaluate_selected(&selected, artifacts.as_ref())
                .await)
        })
        .await
        {
            Ok(result) => result,
            Err(failure) => LocalDiagnostic {
                message: "Figure diagnostic did not save an artifact.".into(),
                artifact_receipt: None,
                failure: Some(failure),
            },
        }
    }

    async fn evaluate_selected(
        &self,
        runtime: &RuntimeContext,
        artifacts: Option<&super::LocalTestArtifacts>,
    ) -> LocalDiagnostic {
        let Value::HandleObject(target) = self.diagnostic.value() else {
            unreachable!("retained diagnostic handle");
        };
        let valid =
            crate::context::with_original_scope(Some(runtime), || crate::is_handle_valid(target));
        if !valid {
            return LocalDiagnostic {
                message: "Figure diagnostic receiver has retired.".into(),
                artifact_receipt: None,
                failure: Some(invalid("the Figure diagnostic handle is no longer live").build()),
            };
        }
        if let Some(artifacts) = artifacts {
            let publication = artifacts
                .publish_figure(runtime, &self.receiver, &self.formats, &self.prefix)
                .await;
            let (mut message, artifact_receipt, publication_failure) =
                artifacts.retain_publication(publication);
            let current = artifact_receipt
                .as_deref()
                .and_then(|receipt| artifacts.receipts(receipt));
            let projection_failure = self
                .store_last_result(runtime, &message, current.as_deref().unwrap_or_default())
                .err();
            if projection_failure.is_some() {
                message.push_str(" The diagnostic handle could not be updated.");
            }
            LocalDiagnostic {
                message,
                artifact_receipt,
                failure: publication_failure.or(projection_failure),
            }
        } else {
            LocalDiagnostic {
                message: "The selected test run has no artifact destination.".into(),
                artifact_receipt: None,
                failure: Some(invalid("the test run has no artifact destination").build()),
            }
        }
    }

    /// Publish the latest evaluation on the original handle, independently
    /// of the immutable receipts attached to already recorded test events.
    fn store_last_result(
        &self,
        runtime: &RuntimeContext,
        message: &str,
        receipts: &[super::LocalTestArtifactReceipt],
    ) -> BuiltinResult<()> {
        let _scope = runtime.enter();
        let Value::HandleObject(target) = self.diagnostic.value() else {
            unreachable!("typed diagnostic");
        };
        let invalid_handle = || invalid("FigureDiagnostic receiver has retired").build();
        let snapshot = runmat_gc::gc_with_value(&target.target, |value| {
            let Value::Object(object) = value else {
                return None;
            };
            object.is_class(FIGURE_DIAGNOSTIC).then(|| object.clone())
        })
        .map_err(|source| {
            invalid("could not read the diagnostic handle")
                .with_source(source)
                .build()
        })?
        .ok_or_else(invalid_handle)?;
        let artifacts = super::records::artifacts_value(runtime, receipts)?;
        let text = super::records::artifact_diagnostic_text(runtime, message, receipts)?;
        let updates = [("DiagnosticText", &text), ("Artifacts", artifacts.value())];
        let mut successor = snapshot.clone();
        crate::execution::object::replacement::replace_properties(
            Some(runtime),
            &mut successor,
            updates.into_iter(),
            |message, source| {
                crate::context::host_allocation::host_allocation_runtime_error(
                    Some(runtime),
                    "RunMat:Testing:ArtifactReceiverAllocation",
                    message,
                    source,
                )
            },
            |message| invalid(&message).build(),
        )?;
        let successor = RootedValue::in_context(Value::Object(successor), runtime)?;
        let mut stored = runmat_gc::gc_write_value(&target.target).map_err(|source| {
            invalid("could not update the diagnostic handle")
                .with_source(source)
                .build()
        })?;
        let Value::Object(current) = &*stored else {
            return Err(invalid_handle());
        };
        if stored.is_retired() || !current.shares_generation_with(&snapshot) {
            return Err(invalid_handle());
        }
        runmat_gc::gc_record_handle_write(&target.target, successor.value());
        let previous = std::mem::replace(&mut *stored, successor.value().clone());
        drop(stored);
        drop(previous);
        Ok(())
    }
}

#[cfg(not(feature = "plot-core"))]
pub(crate) fn construct(
    _: &RuntimeContext,
    _: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    Err(graphics_unavailable())
}

#[cfg(not(feature = "plot-core"))]
pub(crate) async fn diagnose(_: &RuntimeContext, _: &Value) -> BuiltinResult<()> {
    Err(graphics_unavailable())
}

#[cfg(not(feature = "plot-core"))]
impl FigureDiagnostic {
    pub(super) fn from_value(_: &RuntimeContext, value: &Value) -> BuiltinResult<Option<Self>> {
        match value {
            Value::HandleObject(handle) if handle.class_name == FIGURE_DIAGNOSTIC => {
                Err(graphics_unavailable())
            }
            Value::ObjectArray(array) if array.class_name().is(FIGURE_DIAGNOSTIC) => {
                Err(graphics_unavailable())
            }
            _ => Ok(None),
        }
    }

    pub async fn evaluate(
        &self,
        _: &RuntimeContext,
        _: Option<&super::LocalTestArtifacts>,
    ) -> LocalDiagnostic {
        match *self {}
    }
}

#[cfg(not(feature = "plot-core"))]
pub(super) fn graphics_unavailable() -> RuntimeError {
    crate::build_runtime_error("FigureDiagnostic requires the plot-core runtime feature")
        .with_identifier("RunMat:Testing:FigureDiagnosticUnavailable")
        .with_builtin(FIGURE_DIAGNOSTIC.display_name())
        .build()
}

#[cfg(feature = "plot-core")]
fn text(value: &Value, runtime: &RuntimeContext) -> BuiltinResult<runmat_value::Utf8Text> {
    match value {
        Value::String(_) | Value::StringArray(_) => {
            crate::call::argument_text::convert(value, Some(runtime))
        }
        Value::CharArray(chars) if chars.rows == 0 && chars.data().is_empty() => Ok("".into()),
        Value::CharArray(_) => crate::call::argument_text::convert(value, Some(runtime)),
        _ => Err(invalid("expected a string scalar or character vector").build()),
    }
}

#[cfg(feature = "plot-core")]
fn parse_formats(
    runtime: &RuntimeContext,
    formats: &Value,
) -> BuiltinResult<Vec<DiagnosticFigureFormat>> {
    let mut selected_formats = Vec::new();
    match formats {
        Value::StringArray(values) if values.data().len() <= 2 && text_vector(values.shape()) => {
            for value in values.data() {
                let format = value
                    .as_str()
                    .ok_or_else(|| invalid("missing diagnostic format").build())?;
                selected_formats.push(parse_format(format)?);
            }
        }
        Value::Cell(values) if values.data().len() <= 2 && text_vector(values.shape()) => {
            for value in values.data() {
                if !matches!(value, Value::CharArray(chars) if chars.rows == 1) {
                    return Err(invalid("diagnostic formats must be character vectors").build());
                }
                selected_formats.push(parse_format(
                    crate::call::argument_text::convert(value, Some(runtime))?.as_str(),
                )?);
            }
        }
        Value::String(_) | Value::CharArray(_) => selected_formats.push(parse_format(
            crate::call::argument_text::convert(formats, Some(runtime))?.as_str(),
        )?),
        _ => return Err(invalid("expected a diagnostic format or one vector of formats").build()),
    }
    if selected_formats.is_empty()
        || selected_formats.len() == 2 && selected_formats[0] == selected_formats[1]
    {
        return Err(invalid("expected one or two distinct diagnostic formats").build());
    }
    Ok(selected_formats)
}

#[cfg(feature = "plot-core")]
fn text_vector(shape: &[usize]) -> bool {
    shape.len() == 2 && (shape[0] == 1 || shape[1] == 1)
}

#[cfg(feature = "plot-core")]
fn parse_format(value: &str) -> Result<DiagnosticFigureFormat, RuntimeError> {
    match value {
        "fig" => Ok(DiagnosticFigureFormat::Fig),
        "png" => Ok(DiagnosticFigureFormat::Png),
        _ => Err(invalid("diagnostic formats must be fig or png").build()),
    }
}

#[cfg(feature = "plot-core")]
fn invalid(message: &str) -> crate::runtime_error::RuntimeErrorBuilder {
    crate::build_runtime_error(message)
        .with_identifier("RunMat:Testing:InvalidFigureDiagnostic")
        .with_builtin(FIGURE_DIAGNOSTIC.display_name())
}
