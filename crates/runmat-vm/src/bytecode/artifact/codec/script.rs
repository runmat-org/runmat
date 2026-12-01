use super::*;

const SCRIPT_V2_PREAMBLE: &[u8] = b"runmat-interpreter-script-v2\n";

pub fn encode_interpreter_script_v2(
    bytecode: &Bytecode,
) -> Result<Vec<u8>, InterpreterPayloadError> {
    if bytecode.artifact_revision >= InstructionWireRevision::OrderedInputs {
        return Err(invalid(
            InterpreterPayloadForm::ScriptV2,
            "ordered inputs require the enclosing compiler product",
        ));
    }
    bytecode
        .artifact_revision
        .validate_bytecode(bytecode)
        .map_err(|message| invalid(InterpreterPayloadForm::ScriptV2, message))?;
    bytecode
        .validate_portable_source_origins()
        .map_err(|message| invalid(InterpreterPayloadForm::ScriptV2, message))?;
    bytecode
        .validate_catch_scope_metadata()
        .map_err(|message| invalid(InterpreterPayloadForm::ScriptV2, message))?;
    crate::bytecode::validate_sequence_register_flow(&bytecode.instructions)
        .map_err(|message| invalid(InterpreterPayloadForm::ScriptV2, message))?;
    crate::bytecode::validate_stack_geometry(&bytecode.instructions, bytecode.stack_geometry)
        .map_err(|message| invalid(InterpreterPayloadForm::ScriptV2, message))?;
    bytecode
        .statement_pc_ranges()
        .map_err(|error| invalid(InterpreterPayloadForm::ScriptV2, error.to_string()))?;
    #[cfg(feature = "native-accel")]
    bytecode
        .validate_fusion_stage_projection()
        .map_err(|message| invalid(InterpreterPayloadForm::ScriptV2, message))?;
    encode_payload(
        InterpreterPayloadForm::ScriptV2,
        SCRIPT_V2_PREAMBLE,
        &[("bytecode", bytecode.artifact_revision.bytecode_schema())],
        bytecode,
    )
}

pub fn decode_interpreter_script_v2(bytes: &[u8]) -> Result<Bytecode, InterpreterPayloadError> {
    let decoded = decode_envelope(
        bytes,
        InterpreterPayloadForm::ScriptV2,
        SCRIPT_V2_PREAMBLE,
        &[(
            "bytecode",
            InterpreterRevisionField::Bytecode,
            BYTECODE_SCHEMA_VERSION,
        )],
    );
    let (body, revision) = match decoded {
        Ok(body) => (body, InstructionWireRevision::default()),
        Err(
            error @ InterpreterPayloadError::UnsupportedRevision {
                field: InterpreterRevisionField::Bytecode,
                actual,
                ..
            },
        ) => {
            let revision = InstructionWireRevision::from_bytecode(actual)
                .filter(|revision| *revision < InstructionWireRevision::OrderedInputs)
                .ok_or(error)?;
            let body = decode_envelope(
                bytes,
                InterpreterPayloadForm::ScriptV2,
                SCRIPT_V2_PREAMBLE,
                &[("bytecode", InterpreterRevisionField::Bytecode, actual)],
            )?;
            (body, revision)
        }
        Err(error) => return Err(error),
    };
    let mut bytecode: Bytecode = decode_canonical_body(body, InterpreterPayloadForm::ScriptV2)?;
    revision
        .validate_bytecode(&bytecode)
        .map_err(|message| invalid(InterpreterPayloadForm::ScriptV2, message))?;
    bytecode.artifact_revision = revision;
    bytecode.function_registry.artifact_revision = revision;
    bytecode
        .validate_portable_source_origins()
        .map_err(|message| invalid(InterpreterPayloadForm::ScriptV2, message))?;
    bytecode
        .validate_catch_scope_metadata()
        .map_err(|message| invalid(InterpreterPayloadForm::ScriptV2, message))?;
    crate::bytecode::validate_sequence_register_flow(&bytecode.instructions)
        .map_err(|message| invalid(InterpreterPayloadForm::ScriptV2, message))?;
    crate::bytecode::validate_stack_geometry(&bytecode.instructions, bytecode.stack_geometry)
        .map_err(|message| invalid(InterpreterPayloadForm::ScriptV2, message))?;
    bytecode
        .statement_pc_ranges()
        .map_err(|error| invalid(InterpreterPayloadForm::ScriptV2, error.to_string()))?;
    #[cfg(feature = "native-accel")]
    bytecode
        .validate_fusion_stage_projection()
        .map_err(|message| invalid(InterpreterPayloadForm::ScriptV2, message))?;
    // A decoded artifact never transports a process-local selected descriptor.
    // Rebuild it only after the canonical stream/projection validators pass.
    #[cfg(feature = "native-accel")]
    let _ = bytecode.sealed_selected_image_regions();
    Ok(bytecode)
}
