use super::envelope::{decode_canonical_body, decode_envelope, encode_payload};
use super::error::invalid;
use super::{InterpreterPayloadError, InterpreterPayloadForm, InterpreterRevisionField};
use crate::bytecode::{
    Bytecode, FunctionRegistry, InstructionWireRevision, BYTECODE_SCHEMA_VERSION,
    FUNCTION_REGISTRY_SCHEMA_VERSION,
};

const PROGRAM_V2_PREAMBLE: &[u8] = b"runmat-interpreter-program-v2\n";

pub fn encode_interpreter_program_v2(
    registry: &FunctionRegistry,
) -> Result<Vec<u8>, InterpreterPayloadError> {
    encode_program_v2(registry, false)
}

/// Encode the function registry captured from an executable unit for native
/// execution. The unit's admitted component revisions select the wire: a unit
/// with ignored `~` inputs (the ordered-input tuple) keeps its checked input
/// declarations, and every other unit encodes exactly as a standalone program.
pub fn encode_executable_program_capture(
    registry: &FunctionRegistry,
    revisions: &runmat_execution::ExecutableComponentRevisions,
) -> Result<Vec<u8>, InterpreterPayloadError> {
    let revision = admitted_capture_revision(revisions)?;
    if registry.artifact_revision != revision {
        return Err(invalid(
            InterpreterPayloadForm::ProgramV2,
            "captured program differs from its executable unit's instruction wire",
        ));
    }
    encode_program_v2(registry, revision >= InstructionWireRevision::OrderedInputs)
}

/// Decode a program captured by [`encode_executable_program_capture`] against
/// the same executable unit's component revisions.
pub fn decode_executable_program_capture(
    bytes: &[u8],
    revisions: &runmat_execution::ExecutableComponentRevisions,
) -> Result<FunctionRegistry, InterpreterPayloadError> {
    let revision = admitted_capture_revision(revisions)?;
    let registry = decode_program_v2(bytes, revision >= InstructionWireRevision::OrderedInputs)?;
    if registry.artifact_revision != revision {
        return Err(invalid(
            InterpreterPayloadForm::ProgramV2,
            "captured program differs from its executable unit's instruction wire",
        ));
    }
    Ok(registry)
}

fn admitted_capture_revision(
    revisions: &runmat_execution::ExecutableComponentRevisions,
) -> Result<InstructionWireRevision, InterpreterPayloadError> {
    InstructionWireRevision::from_executable_revisions(revisions).ok_or_else(|| {
        invalid(
            InterpreterPayloadForm::ProgramV2,
            "executable unit has no admitted instruction wire for its program capture",
        )
    })
}

fn encode_program_v2(
    registry: &FunctionRegistry,
    admit_ordered: bool,
) -> Result<Vec<u8>, InterpreterPayloadError> {
    if !admit_ordered && registry.artifact_revision >= InstructionWireRevision::OrderedInputs {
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
    decode_program_v2(bytes, false)
}

fn decode_program_v2(
    bytes: &[u8],
    admit_ordered: bool,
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
                .filter(|revision| {
                    admit_ordered || *revision < InstructionWireRevision::OrderedInputs
                })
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

mod script;
pub use script::{decode_interpreter_script_v2, encode_interpreter_script_v2};
