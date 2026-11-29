//! Bounded text output for structure files.
//!
//! `writestruct` writes its document through the selected provider's staged
//! replacement, the same owner `writecell` and `dlmwrite` use: serialized text
//! collects in a buffer of at most [`FLUSH_BYTES`] plus one element, and each
//! full buffer goes to the stage before serialization continues. The document
//! is never held whole, so the call runs in a finite-memory session, and the
//! destination is replaced only when the stage publishes.

use std::fmt;

use runmat_builtins::{XmlDiagnosticKind, XmlOperation};
use runmat_filesystem::FsStagedOutput;

use super::cooperation::XmlCooperation;
use super::source::XmlFsPath;
use crate::context::RuntimeContext;
use crate::execution::staged_file::{self, StagedFileError, StagedWriteMessages};
use crate::{BuiltinResult, RuntimeError};

/// Serialized text held before it is handed to the stage.
pub(super) const FLUSH_BYTES: usize = 64 * 1024;

/// One staged replacement of a structure file on the captured provider.
pub(super) struct StructFileStage<'a> {
    runtime: Option<&'a RuntimeContext>,
    operation: XmlOperation,
    destination: &'a XmlFsPath,
    stage: Box<dyn FsStagedOutput>,
}

impl<'a> StructFileStage<'a> {
    /// Begin a staged replacement, or `None` when the provider cannot stage.
    pub(super) async fn begin(
        runtime: Option<&'a RuntimeContext>,
        operation: XmlOperation,
        destination: &'a XmlFsPath,
        cooperation: &mut XmlCooperation,
    ) -> BuiltinResult<Option<Self>> {
        let staged = staged_file::begin_stage(
            cooperation,
            || destination.check_current(),
            || destination.begin_staged_replace(),
            "selected filesystem provider cannot stage a structure-file replacement",
        )
        .await;
        match staged {
            Ok(stage) => Ok(Some(Self {
                runtime,
                operation,
                destination,
                stage,
            })),
            Err(StagedFileError::Io(source))
                if source.kind() == std::io::ErrorKind::Unsupported =>
            {
                Ok(None)
            }
            Err(error) => Err(map_stage_error(operation, error)),
        }
    }

    pub(super) async fn write(
        &mut self,
        cooperation: &mut XmlCooperation,
        bytes: &[u8],
    ) -> BuiltinResult<()> {
        let destination = self.destination;
        staged_file::write_stage_bytes(
            self.runtime,
            cooperation,
            self.operation.name(),
            || destination.check_current(),
            self.stage.as_mut(),
            bytes,
            StagedWriteMessages {
                no_progress: "staged structure-file write made no progress",
                excess_progress: "staged structure-file write reported excess progress",
            },
        )
        .await
        .map_err(|error| map_stage_error(self.operation, error))?;
        Ok(())
    }

    pub(super) async fn finish(self, cooperation: &mut XmlCooperation) -> BuiltinResult<()> {
        let destination = self.destination;
        staged_file::finish_stage(
            self.runtime,
            cooperation,
            self.operation.name(),
            || destination.check_current(),
            self.stage,
        )
        .await
        .map_err(|error| map_stage_error(self.operation, error))
    }
}

fn map_stage_error(operation: XmlOperation, error: StagedFileError) -> RuntimeError {
    match error {
        StagedFileError::Control(error) => error,
        StagedFileError::PublicationInterrupted(error, disposition) => {
            staged_file::interruption_error(error, disposition)
        }
        StagedFileError::Publication(source) => {
            let name = operation.name();
            crate::build_runtime_error(format!(
                "{name}: staged publication failed or its effect could not be confirmed"
            ))
            .with_identifier(operation.identifier(XmlDiagnosticKind::Io))
            .with_builtin(name)
            .with_source(source)
            .build()
        }
        StagedFileError::Io(source) => super::xml_io_error(operation, source),
    }
}

/// Serializer output: a plain string, or a bounded buffer over a stage.
pub(super) struct XmlSink<'s, 'a> {
    text: String,
    stage: Option<&'s mut StructFileStage<'a>>,
}

impl<'s, 'a> XmlSink<'s, 'a> {
    pub(super) fn buffer() -> Self {
        Self {
            text: String::new(),
            stage: None,
        }
    }

    pub(super) fn staged(stage: &'s mut StructFileStage<'a>) -> Self {
        Self {
            text: String::new(),
            stage: Some(stage),
        }
    }

    pub(super) fn push(&mut self, ch: char) {
        self.text.push(ch);
    }

    pub(super) fn push_str(&mut self, text: &str) {
        self.text.push_str(text);
    }

    /// Hand the buffer to the stage once it holds [`FLUSH_BYTES`].
    pub(super) async fn flush_full(
        &mut self,
        cooperation: &mut XmlCooperation,
    ) -> BuiltinResult<()> {
        if self.text.len() >= FLUSH_BYTES {
            self.flush(cooperation).await?;
        }
        Ok(())
    }

    async fn flush(&mut self, cooperation: &mut XmlCooperation) -> BuiltinResult<()> {
        if let Some(stage) = self.stage.as_mut() {
            if !self.text.is_empty() {
                stage.write(cooperation, self.text.as_bytes()).await?;
                self.text.clear();
            }
        }
        Ok(())
    }

    /// Write any buffered text to the stage; a plain buffer returns its text.
    pub(super) async fn finish(
        mut self,
        cooperation: &mut XmlCooperation,
    ) -> BuiltinResult<String> {
        self.flush(cooperation).await?;
        Ok(self.text)
    }

    pub(super) fn into_string(self) -> String {
        debug_assert!(self.stage.is_none());
        self.text
    }
}

impl fmt::Write for XmlSink<'_, '_> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.text.push_str(text);
        Ok(())
    }
}

/// JSON text from the structure-file encoder goes through the same sink.
pub(super) struct JsonText<'o, 's, 'a, 'c> {
    pub(super) out: &'o mut XmlSink<'s, 'a>,
    pub(super) cooperation: &'c mut XmlCooperation,
}

impl crate::builtins::io::json::jsonencode::StructureFileSink for JsonText<'_, '_, '_, '_> {
    async fn write_text(&mut self, text: &str) -> BuiltinResult<()> {
        self.out.push_str(text);
        self.out.flush_full(self.cooperation).await
    }
}
