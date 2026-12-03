use super::super::envelope;
use super::class_fixture::{earlier_fixture, visibility};
use super::*;

#[test]
fn earlier_revision_class_artifacts_decode_with_unknown_visibility_and_reencode_unchanged() {
    let (earlier, earlier_value, earlier_bytes) = earlier_fixture();
    assert!(earlier_value["instructions"][0]["RegisterClass"]
        .get("display")
        .is_none());
    assert!(
        earlier_value["instructions"][0]["RegisterClass"]["properties"][0]
            .get("is_hidden")
            .is_none()
    );
    let decoded = decode_interpreter_script_v2(&earlier_bytes).unwrap();
    assert_eq!(
        decoded.artifact_revision,
        crate::InstructionWireRevision::Legacy
    );
    assert_eq!(visibility(&decoded), None);
    assert_eq!(
        encode_interpreter_script_v2(&decoded).unwrap(),
        earlier_bytes
    );
    let registry = FunctionRegistry::new(HashMap::from([(
        FunctionId(0),
        FunctionBytecode {
            instructions: earlier.instructions.clone(),
            ..Default::default()
        },
    )]));
    let legacy_registry = envelope::encode_payload(
        InterpreterPayloadForm::ProgramV2,
        PROGRAM_V2_PREAMBLE,
        &[("bytecode", 27), ("function_registry", 19)],
        &registry,
    )
    .unwrap();
    let decoded_registry = decode_interpreter_program_v2(&legacy_registry).unwrap();
    assert_eq!(
        decoded_registry.artifact_revision,
        crate::InstructionWireRevision::Legacy
    );
    assert_eq!(
        encode_interpreter_program_v2(&decoded_registry).unwrap(),
        legacy_registry
    );
    for pair in [(27, 20), (28, 19), (26, 18)] {
        let mixed = envelope::encode_payload(
            InterpreterPayloadForm::ProgramV2,
            PROGRAM_V2_PREAMBLE,
            &[("bytecode", pair.0), ("function_registry", pair.1)],
            &registry,
        )
        .unwrap();
        assert!(decode_interpreter_program_v2(&mixed).is_err());
    }
}

#[test]
fn earlier_revisions_reject_fields_that_postdate_them() {
    let (earlier, _, _) = earlier_fixture();
    for field in 0..4 {
        let mut changed = earlier.clone();
        let Instr::RegisterClass {
            display,
            properties,
            methods,
            ..
        } = &mut changed.instructions[0]
        else {
            unreachable!()
        };
        match field {
            0 => {
                *display = Some(runmat_types::DisplayAttributeFacts {
                    is_hidden: None,
                    is_abstract: None,
                })
            }
            1 => properties[0].is_hidden = Some(false),
            2 => properties[0].is_abstract = Some(false),
            _ => methods.push(crate::bytecode::instr::BytecodeClassMethod {
                display: Some(runmat_types::DisplayAttributeFacts {
                    is_hidden: Some(false),
                    is_abstract: Some(false),
                }),
                name: "method".into(),
                function_name: "ClassDisplayWireFixture.method".into(),
                role: runmat_types::ClassMethodRole::Ordinary,
                is_static: false,
                is_abstract: false,
                is_sealed: false,
                access: runmat_types::MemberAccess::Public,
            }),
        }
        let legacy = envelope::encode_payload(
            InterpreterPayloadForm::ScriptV2,
            SCRIPT_V2_PREAMBLE,
            &[("bytecode", 27)],
            &changed,
        )
        .unwrap();
        assert!(decode_interpreter_script_v2(&legacy).is_err());
        changed.artifact_revision = crate::InstructionWireRevision::Legacy;
        assert!(encode_interpreter_script_v2(&changed).is_err());
        let body = FunctionBytecode {
            instructions: changed.instructions,
            ..Default::default()
        };
        let mut registry = FunctionRegistry::new(HashMap::from([(FunctionId(0), body.clone())]));
        let legacy = envelope::encode_payload(
            InterpreterPayloadForm::ProgramV2,
            PROGRAM_V2_PREAMBLE,
            &[("bytecode", 27), ("function_registry", 19)],
            &registry,
        )
        .unwrap();
        assert!(decode_interpreter_program_v2(&legacy).is_err());
        registry.artifact_revision = crate::InstructionWireRevision::Legacy;
        assert!(encode_interpreter_program_v2(&registry).is_err());
        for bound in [false, true] {
            let mut nested = Bytecode::with_instructions(vec![Instr::Return], 0);
            if bound {
                nested.bound_functions.insert(FunctionId(0), body.clone());
            } else {
                nested.function_registry = registry.clone();
            }
            let legacy = envelope::encode_payload(
                InterpreterPayloadForm::ScriptV2,
                SCRIPT_V2_PREAMBLE,
                &[("bytecode", 27)],
                &nested,
            )
            .unwrap();
            assert!(decode_interpreter_script_v2(&legacy).is_err());
            nested.artifact_revision = crate::InstructionWireRevision::Legacy;
            assert!(encode_interpreter_script_v2(&nested).is_err());
        }
    }
}

#[test]
fn same_class_spelling_and_noncanonical_fields_never_imply_visibility() {
    let (earlier, earlier_value, earlier_bytes) = earlier_fixture();
    // Same class spelling, including a current registry publication, is not
    // evidence that an earlier executable's absent visibility is false.
    runmat_runtime::class_registry::register_class(runmat_runtime::class_registry::RuntimeClass {
        display: None,
        name: "ClassDisplayWireFixture".into(),
        parent: None,
        properties: HashMap::new(),
        methods: HashMap::new(),
        events: HashMap::new(),
    });
    assert_eq!(
        visibility(&decode_interpreter_script_v2(&earlier_bytes).unwrap()),
        None
    );
    let previous_revision = envelope::encode_payload(
        InterpreterPayloadForm::ScriptV2,
        SCRIPT_V2_PREAMBLE,
        &[("bytecode", 26)],
        &earlier_value,
    )
    .unwrap();
    assert!(matches!(
        decode_interpreter_script_v2(&previous_revision),
        Err(InterpreterPayloadError::UnsupportedRevision {
            field: InterpreterRevisionField::Bytecode,
            ..
        })
    ));
    let mut explicit_abstract_null = earlier_value.clone();
    explicit_abstract_null["instructions"][0]["RegisterClass"]["properties"][0]["is_abstract"] =
        serde_json::Value::Null;
    let noncanonical = envelope::encode_payload(
        InterpreterPayloadForm::ScriptV2,
        SCRIPT_V2_PREAMBLE,
        &[("bytecode", BYTECODE_SCHEMA_VERSION)],
        &explicit_abstract_null,
    )
    .unwrap();
    assert!(decode_interpreter_script_v2(&noncanonical).is_err());
    for invalid in [
        serde_json::Value::Null,
        serde_json::json!({"is_hidden":null}),
        serde_json::json!({"is_hidden":false,"unrecognized":true}),
    ] {
        let mut value = serde_json::to_value(&earlier).unwrap();
        value["instructions"][0]["RegisterClass"]["display"] = invalid.clone();
        let noncanonical = envelope::encode_payload(
            InterpreterPayloadForm::ScriptV2,
            SCRIPT_V2_PREAMBLE,
            &[("bytecode", BYTECODE_SCHEMA_VERSION)],
            &value,
        )
        .unwrap();
        assert!(decode_interpreter_script_v2(&noncanonical).is_err());
        assert!(serde_json::from_value::<crate::bytecode::instr::BytecodeClassMethod>(serde_json::json!({
            "display":invalid, "name":"method", "function_name":"ClassDisplayWireFixture.method",
            "role":"Ordinary", "is_static":false, "is_abstract":false, "is_sealed":false, "access":"Public"
        })).is_err());
    }
    let mut explicit_null = earlier_value;
    explicit_null["instructions"][0]["RegisterClass"]["properties"][0]["is_hidden"] =
        serde_json::Value::Null;
    let noncanonical = envelope::encode_payload(
        InterpreterPayloadForm::ScriptV2,
        SCRIPT_V2_PREAMBLE,
        &[("bytecode", BYTECODE_SCHEMA_VERSION)],
        &explicit_null,
    )
    .unwrap();
    assert!(decode_interpreter_script_v2(&noncanonical).is_err());
}
