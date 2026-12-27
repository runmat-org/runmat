//! Downloads the stored objects of a finished run and joins a result that was stored in pieces.
use std::io::Write;

use anyhow::{Context, Result};
use runmat_execution::value::{ElementType, InlineValue, ValuePayload};
use runmat_execution_artifact::encryption::{EncryptionPurpose, RunKeyMaterial};
use runmat_execution_artifact::{
    distinct_megabytes, large_result_value_bytes, ProgramExecutionObject,
    ProgramExecutionObjectLocation, ProgramExecutionOutputs, ProgramExecutionResponse,
};
use runmat_server_client::execution::ExecutionClient;
use serde::Serialize;

/// Read the decrypted result of a run.
pub(super) fn decode(plaintext: &[u8]) -> Result<ProgramExecutionOutputs> {
    ProgramExecutionOutputs::decode_terminal(plaintext).map_err(|error| {
        if ProgramExecutionOutputs::is_newer_form(plaintext) {
            anyhow::anyhow!(
                "A newer version of RunMat saved this result. Update RunMat to open it."
            )
        } else {
            anyhow::Error::new(error).context("remote result payload failed integrity validation")
        }
    })
}

/// Where the objects of one run are read from, and with which key.
pub(super) struct RunObjects<'a> {
    pub client: &'a ExecutionClient,
    pub project_id: &'a str,
    pub run_id: &'a str,
    pub endpoint_fingerprint: &'a str,
    pub key: &'a RunKeyMaterial,
}

impl RunObjects<'_> {
    pub async fn download(
        &self,
        location: &ProgramExecutionObjectLocation,
    ) -> Result<ProgramExecutionObject> {
        let ciphertext = self
            .client
            .download_artifact(
                self.project_id,
                &location.artifact_id,
                self.endpoint_fingerprint,
            )
            .await?;
        let object = ProgramExecutionObject {
            reference: location.reference.clone(),
            bytes: super::crypto::open_run_object(
                self.key,
                self.run_id,
                EncryptionPurpose::Result,
                &ciphertext,
            )?,
        };
        object
            .validate()
            .context("remote result object failed integrity validation")?;
        Ok(object)
    }

    /// The outputs with every value in place, and the bytes of the values if they had been
    /// stored in pieces. Other outputs come back unchanged.
    pub async fn join(
        &self,
        mut outputs: ProgramExecutionOutputs,
    ) -> Result<(ProgramExecutionOutputs, Option<u64>)> {
        if !outputs.response.is_large_result() {
            return Ok((outputs, None));
        }
        let mut pieces = Vec::with_capacity(outputs.objects.len());
        let mut value_bytes = 0;
        for location in &outputs.objects {
            let piece = self.download(location).await?;
            if pieces.is_empty() {
                value_bytes = large_result_value_bytes(&piece)?;
                let stored = outputs
                    .objects
                    .iter()
                    .map(|object| object.reference.encoded_length)
                    .sum();
                check_memory(value_bytes, stored, available_memory(), self.run_id)?;
            }
            pieces.push(piece);
        }
        outputs.response = outputs
            .response
            .restore_large_result(pieces)
            .context("remote result failed integrity validation")?;
        outputs.objects.clear();
        Ok((outputs, Some(value_bytes)))
    }
}

/// The memory that a result may take. Some systems count memory they can free at once as used, so
/// half of all memory is always allowed.
fn available_memory() -> Option<u64> {
    let mut system = sysinfo::System::new();
    system.refresh_memory();
    let bytes = system.available_memory().max(system.total_memory() / 2);
    Some(bytes).filter(|bytes| *bytes > 0)
}

/// Joining needs the stored pieces and the values at the same time.
fn check_memory(value_bytes: u64, stored: u64, available: Option<u64>, run_id: &str) -> Result<()> {
    let needed = value_bytes.saturating_add(stored);
    if let Some(available) = available.filter(|available| *available < needed) {
        let (needed, available) = distinct_megabytes(needed, available);
        anyhow::bail!(
            "The result of the run is {:.1} MB. Reading it needs about {needed} MB of memory, and this computer can give it {available} MB. The result stays stored for now: free some memory and read run {run_id} again.",
            megabytes(value_bytes),
        );
    }
    Ok(())
}

fn megabytes(bytes: u64) -> f64 {
    bytes as f64 / 1e6
}

/// The result of a run as `--json` prints it. Written directly to the output, because a tree of
/// JSON values would take many times the memory of a large result.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ResultJson<'a, R: Serialize> {
    #[serde(flatten)]
    pub run: R,
    pub result: &'a ProgramExecutionResponse,
    pub result_object_count: usize,
    pub console: &'a Option<Box<runmat_execution::console::ConsoleTranscript>>,
    pub console_scopes: &'a [runmat_execution_artifact::ProgramExecutionConsoleScope],
    pub console_budget: Option<runmat_execution_artifact::ProgramExecutionConsoleBudget>,
    pub delegated_console_root: Option<runmat_execution::console::ConsoleSourceIdentity>,
}

impl<'a, R: Serialize> ResultJson<'a, R> {
    pub fn new(run: R, outputs: &'a ProgramExecutionOutputs) -> Self {
        Self {
            run,
            result: &outputs.response,
            result_object_count: outputs.objects.len(),
            console: &outputs.console,
            console_scopes: &outputs.console_scopes,
            console_budget: outputs.console_budget,
            delegated_console_root: outputs.delegated_console_root,
        }
    }

    pub fn print(&self) -> Result<()> {
        let mut stdout = std::io::BufWriter::new(std::io::stdout().lock());
        serde_json::to_writer(&mut stdout, self)?;
        writeln!(stdout)?;
        Ok(stdout.flush()?)
    }
}

/// One line for a result that is too long to print.
pub(super) fn summary(response: &ProgramExecutionResponse, value_bytes: u64, all: &str) -> String {
    let values = match response {
        ProgramExecutionResponse::Success { outputs } => {
            outputs.iter().map(describe).collect::<Vec<_>>().join(", ")
        }
        _ => "no values".into(),
    };
    format!(
        "Result: {values} ({:.1} MB). `{all}` prints all values.",
        megabytes(value_bytes)
    )
}

fn describe(value: &ValuePayload) -> String {
    let ValuePayload::Inline(value) = value else {
        return "value".into();
    };
    let sized = |shape: &[u64], class: &str| {
        let shape = shape.iter().map(u64::to_string).collect::<Vec<_>>();
        format!("{} {class}", shape.join("x"))
    };
    match value.as_ref() {
        InlineValue::Dense(value) => sized(&value.shape, class(value.element_type)),
        InlineValue::Sparse(value) => format!(
            "{}x{} sparse {}",
            value.rows,
            value.columns,
            class(value.element_type)
        ),
        InlineValue::Char { shape, .. } => sized(shape, "char"),
        InlineValue::StringArray { shape, .. } => sized(shape, "string"),
        InlineValue::Cell { shape, .. } => sized(shape, "cell"),
        InlineValue::Struct(_) => "1x1 struct".into(),
        InlineValue::String(_) => "1x1 string".into(),
        _ => "value".into(),
    }
}

fn class(element: ElementType) -> &'static str {
    match element {
        ElementType::Logical => "logical",
        ElementType::F32 => "single",
        ElementType::F64 => "double",
        ElementType::ComplexF32 => "complex single",
        ElementType::ComplexF64 => "complex double",
        ElementType::I8 => "int8",
        ElementType::I16 => "int16",
        ElementType::I32 => "int32",
        ElementType::I64 => "int64",
        ElementType::U8 => "uint8",
        ElementType::U16 => "uint16",
        ElementType::U32 => "uint32",
        ElementType::U64 => "uint64",
        ElementType::ComplexI8 => "complex int8",
        ElementType::ComplexI16 => "complex int16",
        ElementType::ComplexI32 => "complex int32",
        ElementType::ComplexI64 => "complex int64",
        ElementType::ComplexU8 => "complex uint8",
        ElementType::ComplexU16 => "complex uint16",
        ElementType::ComplexU32 => "complex uint32",
        ElementType::ComplexU64 => "complex uint64",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_execution::value::DenseValue;

    #[test]
    fn a_large_result_is_described_in_one_line() {
        let response = ProgramExecutionResponse::Success {
            outputs: vec![ValuePayload::Inline(Box::new(InlineValue::Dense(
                DenseValue {
                    element_type: ElementType::F64,
                    shape: vec![1000, 1000],
                    little_endian_data: vec![0; 8_000_000],
                },
            )))],
        };
        assert_eq!(
            summary(&response, 8_000_016, "runmat job attach run_1 --json"),
            "Result: 1000x1000 double (8.0 MB). `runmat job attach run_1 --json` prints all values."
        );
    }

    #[test]
    fn a_result_that_does_not_fit_in_memory_is_refused_with_its_size() {
        assert!(check_memory(100_000_000, 150_000_000, Some(250_000_000), "run_1").is_ok());
        assert!(check_memory(100_000_000, 150_000_000, None, "run_1").is_ok());
        let error = check_memory(2_000_000_000, 1_900_000_000, Some(3_000_000_000), "run_1")
            .unwrap_err()
            .to_string();
        assert!(
            error.starts_with("The result of the run is 2000.0 MB. Reading it needs about 3900.0 MB of memory, and this computer can give it 3000.0 MB."),
            "{error}"
        );
    }

    #[test]
    fn a_result_of_a_newer_version_asks_for_an_update() {
        let outputs = ProgramExecutionOutputs::new(
            ProgramExecutionResponse::Success { outputs: vec![] },
            vec![],
        )
        .unwrap();
        let mut envelope = serde_json::to_value(&outputs).unwrap();
        assert!(decode(envelope.to_string().as_bytes()).is_ok());
        envelope["schema_version"] = 11.into();
        envelope["new_field"] = 1.into();
        assert_eq!(
            format!("{:#}", decode(envelope.to_string().as_bytes()).unwrap_err()),
            "A newer version of RunMat saved this result. Update RunMat to open it."
        );
        assert!(decode(b"damaged")
            .unwrap_err()
            .to_string()
            .starts_with("remote result payload failed"));
    }

    #[test]
    fn printed_json_keeps_its_fields() {
        let outputs = ProgramExecutionOutputs::new(
            ProgramExecutionResponse::Success { outputs: vec![] },
            vec![],
        )
        .unwrap();
        let run = serde_json::json!({"run": {"id": "run_1"}});
        assert_eq!(
            serde_json::to_value(ResultJson::new(&run, &outputs)).unwrap(),
            serde_json::json!({
                "run": {"id": "run_1"},
                "result": outputs.response,
                "resultObjectCount": 0,
                "console": null,
                "consoleScopes": [],
                "consoleBudget": null,
                "delegatedConsoleRoot": null,
            })
        );
    }
}
