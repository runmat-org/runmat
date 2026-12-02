use super::super::envelope;
use super::*;

#[test]
fn portable_artifacts_reject_session_source_references_on_encode_and_import() {
    use crate::BytecodeSourceRef;
    let runtime = runmat_runtime::context::RuntimeContext::new(std::rc::Rc::new(
        runmat_runtime::execution::RuntimeExecutionService::new(),
    ));
    let lease = runmat_runtime::source_context::lease_source_context_in_context(
        &runtime,
        "forged.m",
        None,
        "answer = 1;",
    )
    .expect("source owner");

    let mut bytecode = Bytecode::with_instructions(vec![Instr::Return], 0);
    bytecode.source_id = Some(BytecodeSourceRef::Runtime(lease.source_ref()));
    assert!(encode_interpreter_script_v2(&bytecode).is_err());
    let mut forged_bytecode = Bytecode::with_instructions(vec![Instr::Return], 0);
    forged_bytecode.source_id = Some(BytecodeSourceRef::Program(runmat_types::ProgramSourceId(0)));
    let mut forged_value = serde_json::to_value(forged_bytecode).expect("portable template");
    forged_value["source_id"] = serde_json::json!({"domain": "runtime", "id": usize::MAX - 1});
    let forged = envelope::encode_payload(
        InterpreterPayloadForm::ScriptV2,
        SCRIPT_V2_PREAMBLE,
        &[("bytecode", BYTECODE_SCHEMA_VERSION)],
        &forged_value,
    )
    .expect("canonical forged transport");
    assert!(decode_interpreter_script_v2(&forged).is_err());

    let mut registry = FunctionRegistry::new(HashMap::from([(
        FunctionId(1),
        FunctionBytecode {
            function: FunctionId(1),
            source_id: Some(BytecodeSourceRef::Program(runmat_types::ProgramSourceId(0))),
            ..Default::default()
        },
    )]));
    let mut forged_value = serde_json::to_value(&registry).expect("portable template");
    registry
        .functions
        .get_mut(&FunctionId(1))
        .expect("one function")
        .source_id = Some(BytecodeSourceRef::Runtime(lease.source_ref()));
    assert!(encode_interpreter_program_v2(&registry).is_err());
    let function = forged_value["functions"]
        .as_object_mut()
        .expect("registry functions")
        .values_mut()
        .next()
        .expect("one function");
    function["source_id"] = serde_json::json!({"domain": "runtime", "id": usize::MAX - 1});
    let forged = envelope::encode_payload(
        InterpreterPayloadForm::ProgramV2,
        b"runmat-interpreter-program-v2\n",
        &[
            ("bytecode", BYTECODE_SCHEMA_VERSION),
            ("function_registry", FUNCTION_REGISTRY_SCHEMA_VERSION),
        ],
        &forged_value,
    )
    .expect("canonical forged registry transport");
    assert!(decode_interpreter_program_v2(&forged).is_err());
}

#[test]
fn frozen_stale_and_legacy_payloads_are_rejected() {
    let script =
        include_bytes!("../../../../tests/fixtures/interpreter-script-bytecode-6.artifact");
    assert!(matches!(
        decode_interpreter_script_v2(script),
        Err(InterpreterPayloadError::UnsupportedRevision {
            field: InterpreterRevisionField::Bytecode,
            actual: 6,
            expected: BYTECODE_SCHEMA_VERSION,
        })
    ));
    let program =
        include_bytes!("../../../../tests/fixtures/interpreter-program-registry-4.artifact");
    assert!(matches!(
        decode_interpreter_program_v2(program),
        Err(InterpreterPayloadError::UnsupportedRevision {
            field: InterpreterRevisionField::Bytecode,
            actual: 7,
            expected: BYTECODE_SCHEMA_VERSION,
        })
    ));
    let legacy = include_bytes!("../../../../tests/fixtures/interpreter-program-legacy-raw.json");
    assert!(matches!(
        decode_interpreter_program_v2(legacy),
        Err(InterpreterPayloadError::LegacyPayload {
            expected: InterpreterPayloadForm::ProgramV2,
        })
    ));
    let legacy_script =
        include_bytes!("../../../../tests/fixtures/interpreter-script-legacy-raw.json");
    assert!(matches!(
        decode_interpreter_script_v2(legacy_script),
        Err(InterpreterPayloadError::LegacyPayload {
            expected: InterpreterPayloadForm::ScriptV2,
        })
    ));
}

#[test]
fn revisions_are_rejected_before_the_body_is_deserialized() {
    // The display-facts-only revision cannot impersonate a new automatic
    // statement even if a caller manufactures instruction metadata directly.
    let auto = Bytecode::with_instructions(
        vec![
            Instr::PublishAutomaticStatement {
                ans_slot: 0,
                display: true,
            },
            Instr::Return,
        ],
        1,
    );
    let previous = crate::InstructionWireRevision::from_pair(28, 20).unwrap();
    assert!(previous.validate_bytecode(&auto).is_err());
    for (bytecode, registry) in [(28, 25), (30, 22), (31, 23), (32, 24), (33, 26), (34, 25)] {
        assert!(crate::InstructionWireRevision::from_pair(bytecode, registry).is_none());
        let payload = format!(
            "runmat-interpreter-program-v2\nbytecode={bytecode}\nfunction_registry={registry}\n\nnot-json\n"
        );
        assert!(matches!(
            decode_interpreter_program_v2(payload.as_bytes()),
            Err(InterpreterPayloadError::UnsupportedRevision { .. })
        ));
    }
    assert_eq!(
        crate::InstructionWireRevision::from_pair(33, 25),
        Some(crate::InstructionWireRevision::AutomaticStatement)
    );
    assert_eq!(
        crate::InstructionWireRevision::from_pair(34, 26),
        Some(crate::InstructionWireRevision::DirectSuperclasses)
    );

    let stale = b"runmat-interpreter-script-v2\nbytecode=6\n\nnot-json\n";
    assert!(matches!(
        decode_interpreter_script_v2(stale),
        Err(InterpreterPayloadError::UnsupportedRevision {
            field: InterpreterRevisionField::Bytecode,
            actual: 6,
            expected: BYTECODE_SCHEMA_VERSION,
        })
    ));

    let stale_over_limit = b"runmat-interpreter-script-v2\nbytecode=6\n\nchanged-schema-body\n";
    assert!(matches!(
        decode_envelope_bounded(
            stale_over_limit,
            InterpreterPayloadForm::ScriptV2,
            SCRIPT_V2_PREAMBLE,
            &[(
                "bytecode",
                InterpreterRevisionField::Bytecode,
                BYTECODE_SCHEMA_VERSION,
            )],
            8,
        ),
        Err(InterpreterPayloadError::UnsupportedRevision {
            field: InterpreterRevisionField::Bytecode,
            actual: 6,
            expected: BYTECODE_SCHEMA_VERSION,
        })
    ));
}

#[test]
fn noncanonical_current_body_is_rejected() {
    let payload = format!("runmat-interpreter-script-v2\nbytecode={BYTECODE_SCHEMA_VERSION}\n\n{{ \"instructions\": [\"Return\"], \"var_count\": 0 }}\n");
    assert!(matches!(
        decode_interpreter_script_v2(payload.as_bytes()),
        Err(InterpreterPayloadError::InvalidEnvelope {
            form: InterpreterPayloadForm::ScriptV2,
            ..
        })
    ));
}
