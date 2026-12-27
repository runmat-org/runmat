use runmat_execution::value::{InlineValue, ValuePayload};

use super::*;

/// The largest object the control plane accepts in one request.
const MAXIMUM_STORED_BYTES: usize = 16 * 1024 * 1024;

/// The result of a run as its sender reads it, and everything that the server received.
struct Delivered {
    response: ProgramExecutionResponse,
    large: bool,
    sent: Vec<Vec<u8>>,
}

/// Run a function on the main program and read its result as the sender does.
async fn result_of(run_id: &str, body: &str) -> Delivered {
    let _gc = runmat_gc::gc_test_guard();
    let source = format!("function y = answer(); {body} end\n");
    let (program, _, bytes) = crate::remote::pool_tests::executable_bundle_of(&source).await;
    let bundle =
        runmat_execution_artifact::archive::read_bundle(bytes.as_slice(), ArchiveLimits::default())
            .unwrap();
    let callable = Some(program.callable);
    let (control, run_key) =
        drive_encrypted_request(run_id, bundle, None, callable, RunEnd::default()).await;
    let state = control.state.lock().unwrap();
    let (target, result) = state.transitions.last().unwrap();
    assert_eq!(*target, DriverRunTarget::Succeeded);
    // The fake server numbers the stored objects from one.
    let read = |artifact_id: &str| {
        let index = artifact_id.strip_prefix("stored-").unwrap();
        let ciphertext = &state.stored[index.parse::<usize>().unwrap() - 1].ciphertext;
        assert!(ciphertext.len() <= MAXIMUM_STORED_BYTES);
        open_object(&run_key, ciphertext, run_id, EncryptionPurpose::Result).unwrap()
    };
    let outputs =
        ProgramExecutionOutputs::decode_terminal(&read(result.as_ref().unwrap())).unwrap();
    let large = outputs.response.is_large_result();
    let pieces: Vec<_> = outputs
        .objects
        .iter()
        .map(|location| ProgramExecutionObject {
            reference: location.reference.clone(),
            bytes: read(&location.artifact_id),
        })
        .collect();
    let response = if large {
        outputs.response.restore_large_result(pieces).unwrap()
    } else {
        outputs.response
    };
    Delivered {
        response,
        large,
        sent: state.sent.clone(),
    }
}

/// Whether `bytes` hold `text` as UTF-8, as UTF-16, or as a list of numbers in JSON.
fn holds(bytes: &[u8], text: &str) -> bool {
    let wide = text.encode_utf16().flat_map(u16::to_le_bytes).collect();
    let units = text.encode_utf16().map(|unit| unit.to_string());
    let list = units.collect::<Vec<_>>().join(",").into_bytes();
    [text.as_bytes().to_vec(), wide, list]
        .iter()
        .any(|form| bytes.windows(form.len()).any(|window| window == form))
}

fn counting_matrix(value: &ValuePayload, elements: usize) {
    let ValuePayload::Inline(value) = value else {
        panic!("the value is not in place");
    };
    let InlineValue::Dense(value) = value.as_ref() else {
        panic!("the value is not a matrix");
    };
    assert_eq!(value.little_endian_data.len(), 8 * elements);
    for (index, bytes) in value.little_endian_data.chunks_exact(8).enumerate() {
        let number = f64::from_le_bytes(bytes.try_into().unwrap());
        assert_eq!(number, (index + 1) as f64 / 7.0);
    }
}

#[tokio::test]
async fn a_function_returns_a_matrix_of_8_mb() {
    let delivered = result_of("run-8-mb", "y = reshape((1:1e6)/7, 1000, 1000);").await;
    assert!(delivered.large);
    let ProgramExecutionResponse::Success { outputs } = delivered.response else {
        panic!("the run has no values");
    };
    counting_matrix(&outputs[0], 1_000_000);
}

#[tokio::test]
async fn a_function_returns_a_cell_with_a_large_matrix() {
    let delivered = result_of("run-cell", "y = {(1:3e5)/7, 'text'};").await;
    assert!(delivered.large);
    let ProgramExecutionResponse::Success { outputs } = delivered.response else {
        panic!("the run has no values");
    };
    let ValuePayload::Inline(cell) = &outputs[0] else {
        panic!("the value is not in place");
    };
    let InlineValue::Cell { values, .. } = cell.as_ref() else {
        panic!("the value is not a cell");
    };
    counting_matrix(&values[0], 300_000);
}

#[tokio::test]
async fn the_server_sees_neither_values_nor_names_of_a_result() {
    let (name, value) = ("confidential_name", "confidential value 7319");
    for (run_id, count) in [("run-small-secret", 10), ("run-large-secret", 300_000)] {
        let body =
            format!("{name} = '{value}'; y = struct('{name}', {name}, 'rest', (1:{count})/7);");
        let delivered = result_of(run_id, &body).await;
        assert_eq!(delivered.large, count == 300_000);
        // The search finds both in the result that the sender reads.
        let plain = serde_json::to_vec(&delivered.response).unwrap();
        assert!(holds(&plain, name) && holds(&plain, value));
        assert!(!delivered.sent.is_empty());
        for sent in &delivered.sent {
            assert!(!holds(sent, name), "{run_id} sent the name");
            assert!(!holds(sent, value), "{run_id} sent the value");
        }
        if delivered.large {
            // Values are compressed before they are encrypted.
            let bytes = delivered.sent.iter().map(Vec::len).sum::<usize>();
            assert!(bytes < plain.len(), "{bytes} of {} bytes", plain.len());
        }
    }
}
