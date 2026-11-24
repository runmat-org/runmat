use super::envelope::{decode_canonical_body, decode_envelope, encode_payload};
use super::error::invalid;
use super::{InterpreterPayloadError, InterpreterPayloadForm, InterpreterRevisionField};
use crate::bytecode::{
    Bytecode, FunctionRegistry, InstructionWireRevision, BYTECODE_SCHEMA_VERSION,
    FUNCTION_REGISTRY_SCHEMA_VERSION,
};

const SCRIPT_V2_PREAMBLE: &[u8] = b"runmat-interpreter-script-v2\n";
const PROGRAM_V2_PREAMBLE: &[u8] = b"runmat-interpreter-program-v2\n";

pub fn encode_interpreter_script_v2(
    bytecode: &Bytecode,
) -> Result<Vec<u8>, InterpreterPayloadError> {
    if bytecode.artifact_revision == InstructionWireRevision::OrderedInputs {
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
                .filter(|revision| *revision != InstructionWireRevision::OrderedInputs)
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

pub fn encode_interpreter_program_v2(
    registry: &FunctionRegistry,
) -> Result<Vec<u8>, InterpreterPayloadError> {
    if registry.artifact_revision == InstructionWireRevision::OrderedInputs {
        return Err(invalid(
            InterpreterPayloadForm::ProgramV2,
            "ordered inputs require the enclosing compiler product",
        ));
    }
    registry
        .artifact_revision
        .validate_registry(registry)
        .map_err(|message| invalid(InterpreterPayloadForm::ProgramV2, message))?;
    registry
        .validate_portable_source_origins()
        .map_err(|message| invalid(InterpreterPayloadForm::ProgramV2, message))?;
    for function in registry.functions.values() {
        function
            .validate_catch_scope_metadata()
            .map_err(|message| invalid(InterpreterPayloadForm::ProgramV2, message))?;
        crate::bytecode::validate_sequence_register_flow(&function.instructions)
            .map_err(|message| invalid(InterpreterPayloadForm::ProgramV2, message))?;
        function
            .statement_pc_ranges()
            .map_err(|error| invalid(InterpreterPayloadForm::ProgramV2, error.to_string()))?;
        #[cfg(feature = "native-accel")]
        function
            .validate_fusion_stage_projection()
            .map_err(|message| invalid(InterpreterPayloadForm::ProgramV2, message))?;
    }
    #[cfg(feature = "native-accel")]
    registry
        .validate_fusion_scaffolds_for_artifact()
        .map_err(|message| invalid(InterpreterPayloadForm::ProgramV2, message))?;
    encode_payload(
        InterpreterPayloadForm::ProgramV2,
        PROGRAM_V2_PREAMBLE,
        &[
            ("bytecode", registry.artifact_revision.bytecode_schema()),
            (
                "function_registry",
                registry.artifact_revision.function_registry_schema(),
            ),
        ],
        registry,
    )
}

pub fn decode_interpreter_program_v2(
    bytes: &[u8],
) -> Result<FunctionRegistry, InterpreterPayloadError> {
    let decoded = decode_envelope(
        bytes,
        InterpreterPayloadForm::ProgramV2,
        PROGRAM_V2_PREAMBLE,
        &[
            (
                "bytecode",
                InterpreterRevisionField::Bytecode,
                BYTECODE_SCHEMA_VERSION,
            ),
            (
                "function_registry",
                InterpreterRevisionField::FunctionRegistry,
                FUNCTION_REGISTRY_SCHEMA_VERSION,
            ),
        ],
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
                .filter(|revision| *revision != InstructionWireRevision::OrderedInputs)
                .ok_or(error)?;
            let body = decode_envelope(
                bytes,
                InterpreterPayloadForm::ProgramV2,
                PROGRAM_V2_PREAMBLE,
                &[
                    ("bytecode", InterpreterRevisionField::Bytecode, actual),
                    (
                        "function_registry",
                        InterpreterRevisionField::FunctionRegistry,
                        revision.function_registry_schema(),
                    ),
                ],
            )?;
            (body, revision)
        }
        Err(error) => return Err(error),
    };
    let mut registry: FunctionRegistry =
        decode_canonical_body(body, InterpreterPayloadForm::ProgramV2)?;
    revision
        .validate_registry(&registry)
        .map_err(|message| invalid(InterpreterPayloadForm::ProgramV2, message))?;
    registry.artifact_revision = revision;
    registry
        .validate_portable_source_origins()
        .map_err(|message| invalid(InterpreterPayloadForm::ProgramV2, message))?;
    for function in registry.functions.values() {
        function
            .validate_catch_scope_metadata()
            .map_err(|message| invalid(InterpreterPayloadForm::ProgramV2, message))?;
        crate::bytecode::validate_sequence_register_flow(&function.instructions)
            .map_err(|message| invalid(InterpreterPayloadForm::ProgramV2, message))?;
        function
            .statement_pc_ranges()
            .map_err(|error| invalid(InterpreterPayloadForm::ProgramV2, error.to_string()))?;
        #[cfg(feature = "native-accel")]
        function
            .validate_fusion_stage_projection()
            .map_err(|message| invalid(InterpreterPayloadForm::ProgramV2, message))?;
    }
    #[cfg(feature = "native-accel")]
    registry
        .validate_fusion_scaffolds_for_artifact()
        .map_err(|message| invalid(InterpreterPayloadForm::ProgramV2, message))?;
    #[cfg(feature = "native-accel")]
    registry.finalize_selected_image_views();
    Ok(registry)
}
