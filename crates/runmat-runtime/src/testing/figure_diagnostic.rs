//! Selected Figure diagnostic evaluation shared by test recording owners.

use runmat_value::{GraphicsReceiverKind, GraphicsReceiverRef, Value};

use crate::builtins::plotting::figure_persistence::DiagnosticFigureFormat;
use crate::context::RuntimeContext;
use crate::{BuiltinResult, RuntimeError};

const FIGURE_DIAGNOSTIC: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("matlab.unittest.diagnostics.FigureDiagnostic");

#[derive(Clone, Debug)]
pub(super) struct FigureDiagnostic {
    receiver: GraphicsReceiverRef,
    formats: Vec<DiagnosticFigureFormat>,
    prefix: String,
}

pub(crate) struct LocalDiagnostic {
    pub(crate) message: String,
    pub(crate) artifact_receipt: Option<String>,
}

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
        let [Value::HandleObject(figure), formats, prefix] = &fields else {
            return Err(invalid("FigureDiagnostic requires a typed Figure").build());
        };
        if figure.class_name != runmat_types::standard::FIGURE {
            return Err(invalid("FigureDiagnostic requires a Figure").build());
        }
        let receiver = crate::object::handle_validity::graphics_handle_lease(figure)
            .filter(|receiver| matches!(receiver.kind(), GraphicsReceiverKind::Figure { .. }))
            .ok_or_else(|| invalid("FigureDiagnostic requires a selected Figure").build())?;
        let mut selected_formats = Vec::new();
        match formats {
            Value::StringArray(values)
                if values.data().len() <= 2 && text_vector(values.shape()) =>
            {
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
            _ => {
                return Err(
                    invalid("expected a diagnostic format or one vector of formats").build(),
                )
            }
        }
        if selected_formats.is_empty()
            || selected_formats.len() == 2 && selected_formats[0] == selected_formats[1]
        {
            return Err(invalid("expected one or two distinct diagnostic formats").build());
        }
        let prefix = crate::call::argument_text::convert(prefix, Some(runtime))?;
        Ok(Some(Self {
            receiver,
            formats: selected_formats,
            prefix: prefix.as_str().to_owned(),
        }))
    }

    pub(super) async fn evaluate(
        &self,
        runtime: &RuntimeContext,
        artifacts: Option<&super::LocalTestArtifacts>,
    ) -> LocalDiagnostic {
        if let Some(artifacts) = artifacts {
            let publication = artifacts
                .publish_figure(runtime, &self.receiver, &self.formats, &self.prefix)
                .await;
            let (message, artifact_receipt) = artifacts.retain_publication(publication);
            LocalDiagnostic {
                message,
                artifact_receipt,
            }
        } else {
            LocalDiagnostic {
                message: "The selected test run has no artifact destination.".into(),
                artifact_receipt: None,
            }
        }
    }
}

fn text_vector(shape: &[usize]) -> bool {
    shape.len() == 2 && (shape[0] == 1 || shape[1] == 1)
}

fn parse_format(value: &str) -> Result<DiagnosticFigureFormat, RuntimeError> {
    match value {
        "fig" => Ok(DiagnosticFigureFormat::Fig),
        "png" => Ok(DiagnosticFigureFormat::Png),
        _ => Err(invalid("diagnostic formats must be fig or png").build()),
    }
}

fn invalid(message: &str) -> crate::runtime_error::RuntimeErrorBuilder {
    crate::build_runtime_error(message)
        .with_identifier("RunMat:Testing:InvalidFigureDiagnostic")
        .with_builtin(FIGURE_DIAGNOSTIC.display_name())
}
