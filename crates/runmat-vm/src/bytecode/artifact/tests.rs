use super::envelope::decode_envelope_bounded;
use super::*;
use crate::bytecode::{
    Bytecode, FunctionRegistry, BYTECODE_SCHEMA_VERSION, FUNCTION_REGISTRY_SCHEMA_VERSION,
};
use crate::{FunctionBytecode, Instr};
use runmat_hir::FunctionId;
use std::collections::{HashMap, HashSet};

const SCRIPT_V2_PREAMBLE: &[u8] = b"runmat-interpreter-script-v2\n";
const PROGRAM_V2_PREAMBLE: &[u8] = b"runmat-interpreter-program-v2\n";

#[test]
fn staged_parent_lists_round_trip_only_under_their_exact_pair() {
    use crate::bytecode::instr::BytecodeDirectSuperclasses;
    use crate::InstructionWireRevision;

    let parents = ["ZParent".into(), "AParent".into()];
    let declaration = Instr::RegisterClass {
        display: None,
        name: "Combined".into(),
        super_class: None,
        direct_superclasses: Some(BytecodeDirectSuperclasses {
            names: parents.to_vec(),
            handle_compatible: Some(true),
        }),
        is_sealed: false,
        is_abstract: false,
        properties: Vec::new(),
        methods: Vec::new(),
        events: Vec::new(),
        enumerations: Vec::new(),
    };
    let mut script = Bytecode::with_instructions(vec![declaration.clone(), Instr::Return], 0);
    assert!(encode_interpreter_script_v2(&script).is_err());
    script.artifact_revision = InstructionWireRevision::DirectSuperclasses;
    let bytes = encode_interpreter_script_v2(&script).unwrap();
    let decoded = decode_interpreter_script_v2(&bytes).unwrap();
    assert_eq!(
        decoded.artifact_revision,
        InstructionWireRevision::DirectSuperclasses
    );
    assert_eq!(
        decoded.instructions[0].class_parents().unwrap(),
        (parents.as_slice(), Some(true))
    );
    assert_eq!(encode_interpreter_script_v2(&decoded).unwrap(), bytes);

    let mut registry = FunctionRegistry::new(HashMap::from([(
        FunctionId(1),
        FunctionBytecode {
            function: FunctionId(1),
            instructions: vec![declaration, Instr::Return],
            ..FunctionBytecode::default()
        },
    )]));
    assert!(encode_interpreter_program_v2(&registry).is_err());
    registry.artifact_revision = InstructionWireRevision::DirectSuperclasses;
    let bytes = encode_interpreter_program_v2(&registry).unwrap();
    let decoded = decode_interpreter_program_v2(&bytes).unwrap();
    assert_eq!(
        decoded.artifact_revision,
        InstructionWireRevision::DirectSuperclasses
    );
    assert_eq!(
        decoded.functions[&FunctionId(1)].instructions[0]
            .class_parents()
            .unwrap()
            .0,
        parents.as_slice()
    );
    assert_eq!(encode_interpreter_program_v2(&decoded).unwrap(), bytes);

    if let Instr::RegisterClass { super_class, .. } = &mut script.instructions[0] {
        *super_class = Some("Legacy".into());
    }
    assert!(encode_interpreter_script_v2(&script).is_err());
}

#[test]
fn optional_class_visibility_round_trips_and_same_revision_absence_stays_unknown() {
    assert_eq!(
        crate::InstructionWireRevision::default().bytecode_schema(),
        BYTECODE_SCHEMA_VERSION
    );
    assert_eq!(
        crate::InstructionWireRevision::default().function_registry_schema(),
        FUNCTION_REGISTRY_SCHEMA_VERSION
    );
    let script = |hidden| {
        Bytecode::with_instructions(
            vec![
                Instr::RegisterClass {
                    display: None,
                    name: "ClassDisplayWireFixture".into(),
                    super_class: None,
                    direct_superclasses: None,
                    is_sealed: false,
                    is_abstract: false,
                    properties: vec![crate::bytecode::instr::BytecodeClassProperty {
                        name: "Value".into(),
                        is_hidden: hidden,
                        is_abstract: None,
                        is_static: false,
                        is_constant: false,
                        is_dependent: false,
                        default_literal: None,
                        get_access: runmat_types::MemberAccess::Public,
                        set_access: runmat_types::MemberAccess::Public,
                    }],
                    methods: vec![],
                    events: vec![],
                    enumerations: vec![],
                },
                Instr::Return,
            ],
            0,
        )
    };
    let visibility = |code: &Bytecode| match &code.instructions[0] {
        Instr::RegisterClass { properties, .. } => properties[0].is_hidden,
        _ => panic!("class instruction"),
    };
    let public = script(Some(false));
    let attribute_cases = [
        None,
        Some(runmat_types::DisplayAttributeFacts {
            is_hidden: Some(false),
            is_abstract: Some(false),
        }),
        Some(runmat_types::DisplayAttributeFacts {
            is_hidden: Some(true),
            is_abstract: Some(true),
        }),
        Some(runmat_types::DisplayAttributeFacts {
            is_hidden: None,
            is_abstract: None,
        }),
    ];
    for expected in attribute_cases {
        let mut code = script(None);
        let Instr::RegisterClass {
            display,
            methods,
            is_abstract,
            ..
        } = &mut code.instructions[0]
        else {
            unreachable!()
        };
        *display = expected;
        *is_abstract = expected
            .and_then(|facts| facts.is_abstract)
            .unwrap_or(false);
        methods.push(crate::bytecode::instr::BytecodeClassMethod {
            display: expected,
            name: "method".into(),
            function_name: "ClassDisplayWireFixture.method".into(),
            role: runmat_types::ClassMethodRole::Ordinary,
            is_static: false,
            is_abstract: *is_abstract,
            is_sealed: false,
            access: runmat_types::MemberAccess::Public,
        });
        let bytes = encode_interpreter_script_v2(&code).unwrap();
        if expected.is_some() {
            let mut absent = code.clone();
            let Instr::RegisterClass {
                display, methods, ..
            } = &mut absent.instructions[0]
            else {
                unreachable!()
            };
            *display = None;
            methods[0].display = None;
            assert_ne!(bytes, encode_interpreter_script_v2(&absent).unwrap());
            assert_ne!(
                crate::bytecode::program::local_bytecode_semantic_fingerprint(&code).unwrap(),
                crate::bytecode::program::local_bytecode_semantic_fingerprint(&absent).unwrap()
            );
        }
        let decoded = decode_interpreter_script_v2(&bytes).unwrap();
        let Instr::RegisterClass {
            display, methods, ..
        } = &decoded.instructions[0]
        else {
            unreachable!()
        };
        assert_eq!(*display, expected);
        assert_eq!(methods[0].display, expected);
        assert_eq!(encode_interpreter_script_v2(&decoded).unwrap(), bytes);
        let registry = FunctionRegistry::new(HashMap::from([(
            FunctionId(0),
            FunctionBytecode {
                instructions: code.instructions,
                ..Default::default()
            },
        )]));
        let bytes = encode_interpreter_program_v2(&registry).unwrap();
        let decoded = decode_interpreter_program_v2(&bytes).unwrap();
        let Instr::RegisterClass {
            display, methods, ..
        } = &decoded.functions[&FunctionId(0)].instructions[0]
        else {
            unreachable!()
        };
        assert_eq!(*display, expected);
        assert_eq!(methods[0].display, expected);
        assert_eq!(encode_interpreter_program_v2(&decoded).unwrap(), bytes);
    }
    // Abstract is independently optional. Earlier same-revision receipts
    // cannot acquire a concrete-property default from the current reader.
    for expected in [None, Some(false), Some(true)] {
        let mut code = script(None);
        let Instr::RegisterClass { properties, .. } = &mut code.instructions[0] else {
            unreachable!()
        };
        properties[0].is_abstract = expected;
        let bytes = encode_interpreter_script_v2(&code).unwrap();
        let decoded = decode_interpreter_script_v2(&bytes).unwrap();
        let Instr::RegisterClass { properties, .. } = &decoded.instructions[0] else {
            unreachable!()
        };
        assert_eq!(properties[0].is_abstract, expected);
        assert_eq!(encode_interpreter_script_v2(&decoded).unwrap(), bytes);
        let registry = FunctionRegistry::new(HashMap::from([(
            FunctionId(0),
            FunctionBytecode {
                instructions: code.instructions,
                ..Default::default()
            },
        )]));
        let bytes = encode_interpreter_program_v2(&registry).unwrap();
        let decoded = decode_interpreter_program_v2(&bytes).unwrap();
        let Instr::RegisterClass { properties, .. } =
            &decoded.functions[&FunctionId(0)].instructions[0]
        else {
            unreachable!()
        };
        assert_eq!(properties[0].is_abstract, expected);
        assert_eq!(encode_interpreter_program_v2(&decoded).unwrap(), bytes);
    }
    let hidden = script(Some(true));
    let public_bytes = encode_interpreter_script_v2(&public).unwrap();
    let hidden_bytes = encode_interpreter_script_v2(&hidden).unwrap();
    assert_ne!(public_bytes, hidden_bytes);
    assert_eq!(
        visibility(&decode_interpreter_script_v2(&public_bytes).unwrap()),
        Some(false)
    );
    assert_eq!(
        visibility(&decode_interpreter_script_v2(&hidden_bytes).unwrap()),
        Some(true)
    );
    assert_ne!(
        crate::bytecode::program::local_bytecode_semantic_fingerprint(&public).unwrap(),
        crate::bytecode::program::local_bytecode_semantic_fingerprint(&hidden).unwrap(),
    );
    // Function-registry artifacts carry the same canonical class instructions.
    for expected in [Some(false), Some(true), None] {
        let code = script(expected);
        let registry = FunctionRegistry::new(HashMap::from([(
            FunctionId(0),
            FunctionBytecode {
                instructions: code.instructions,
                ..FunctionBytecode::default()
            },
        )]));
        let encoded = encode_interpreter_program_v2(&registry).unwrap();
        let decoded = decode_interpreter_program_v2(&encoded).unwrap();
        let Instr::RegisterClass { properties, .. } =
            &decoded.functions[&FunctionId(0)].instructions[0]
        else {
            panic!("class instruction")
        };
        assert_eq!(properties[0].is_hidden, expected);
        assert_eq!(encode_interpreter_program_v2(&decoded).unwrap(), encoded);
    }

    // Revision 27 is the exact legacy omission-only format. Revision 28 also
    // permits omission, but its accepted version must not downgrade on emit.
    let earlier = script(None);
    let earlier_value = serde_json::to_value(&earlier).unwrap();
    assert!(earlier_value["instructions"][0]["RegisterClass"]
        .get("display")
        .is_none());
    assert!(
        earlier_value["instructions"][0]["RegisterClass"]["properties"][0]
            .get("is_hidden")
            .is_none()
    );
    let earlier_bytes = super::envelope::encode_payload(
        InterpreterPayloadForm::ScriptV2,
        SCRIPT_V2_PREAMBLE,
        &[("bytecode", 27)],
        &earlier_value,
    )
    .unwrap();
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
    let legacy_registry = super::envelope::encode_payload(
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
        let mixed = super::envelope::encode_payload(
            InterpreterPayloadForm::ProgramV2,
            PROGRAM_V2_PREAMBLE,
            &[("bytecode", pair.0), ("function_registry", pair.1)],
            &registry,
        )
        .unwrap();
        assert!(decode_interpreter_program_v2(&mixed).is_err());
    }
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
        let legacy = super::envelope::encode_payload(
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
        let legacy = super::envelope::encode_payload(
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
            let legacy = super::envelope::encode_payload(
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
    let previous_revision = super::envelope::encode_payload(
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
    let noncanonical = super::envelope::encode_payload(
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
        let noncanonical = super::envelope::encode_payload(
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
    let noncanonical = super::envelope::encode_payload(
        InterpreterPayloadForm::ScriptV2,
        SCRIPT_V2_PREAMBLE,
        &[("bytecode", BYTECODE_SCHEMA_VERSION)],
        &explicit_null,
    )
    .unwrap();
    assert!(decode_interpreter_script_v2(&noncanonical).is_err());
}

#[cfg(feature = "native-accel")]
#[path = "tests/stage.rs"]
mod stage;

#[test]
fn struct_assignment_opcode_round_trips_and_pre_creation_artifacts_reject() {
    let bytecode =
        Bytecode::with_instructions(vec![Instr::LoadVarForStructAssignment(0), Instr::Return], 1);
    let encoded = encode_interpreter_script_v2(&bytecode).unwrap();
    let decoded = decode_interpreter_script_v2(&encoded).unwrap();
    assert!(matches!(
        decoded.instructions[0],
        Instr::LoadVarForStructAssignment(0)
    ));
    // Preserve the historical bytes: this was the current producer before schema 8.
    let historical = include_bytes!("../../../tests/fixtures/interpreter-program-current.artifact");
    assert!(matches!(
        decode_interpreter_program_v2(historical),
        Err(InterpreterPayloadError::UnsupportedRevision {
            field: InterpreterRevisionField::Bytecode,
            actual: 7,
            expected: BYTECODE_SCHEMA_VERSION,
        })
    ));
    // Statement-PC projection now travels with the bytecode's canonical
    // resume-point authority; an older envelope cannot silently omit it.
    let previous = b"runmat-interpreter-script-v2\nbytecode=14\n\n{}\n";
    assert!(matches!(
        decode_interpreter_script_v2(previous),
        Err(InterpreterPayloadError::UnsupportedRevision {
            field: InterpreterRevisionField::Bytecode,
            actual: 14,
            expected: BYTECODE_SCHEMA_VERSION,
        })
    ));
    // Bytecode 17 has no root-creation field on prepared sequence targets.
    // Reject its envelope before deserializing even a well-formed payload.
    let stale_sequence = super::envelope::encode_payload(
        InterpreterPayloadForm::ScriptV2,
        SCRIPT_V2_PREAMBLE,
        &[("bytecode", 17)],
        &serde_json::to_value(Bytecode::with_instructions(vec![Instr::Return], 0)).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        decode_interpreter_script_v2(&stale_sequence),
        Err(InterpreterPayloadError::UnsupportedRevision {
            field: InterpreterRevisionField::Bytecode,
            actual: 17,
            expected: BYTECODE_SCHEMA_VERSION,
        })
    ));
    let stale_registry = format!("runmat-interpreter-program-v2\nbytecode={BYTECODE_SCHEMA_VERSION}\nfunction_registry=4\n\n{{}}\n");
    assert!(matches!(
        decode_interpreter_program_v2(stale_registry.as_bytes()),
        Err(InterpreterPayloadError::UnsupportedRevision {
            field: InterpreterRevisionField::FunctionRegistry,
            actual: 4,
            expected: FUNCTION_REGISTRY_SCHEMA_VERSION,
        })
    ));
    let future = format!(
        "runmat-interpreter-script-v2\nbytecode={}\n\n{{}}\n",
        crate::InstructionWireRevision::AuthoredArguments.bytecode_schema() + 1
    );
    assert!(matches!(
        decode_interpreter_script_v2(future.as_bytes()),
        Err(InterpreterPayloadError::UnsupportedRevision {
            field: InterpreterRevisionField::Bytecode,
            ..
        })
    ));
}

#[test]
fn expanded_builtin_output_slot_round_trips_under_current_schema() {
    let instruction =
        Instr::CallBuiltinExpandMultiOutputUsingOutputSlot("feval".into(), Vec::new(), 0);
    let bytecode = Bytecode::with_instructions(vec![instruction, Instr::Return], 1);
    let encoded = encode_interpreter_script_v2(&bytecode).unwrap();
    let decoded = decode_interpreter_script_v2(&encoded).unwrap();
    assert!(matches!(
        &decoded.instructions[0],
        Instr::CallBuiltinExpandMultiOutputUsingOutputSlot(name, specs, 0)
            if name == "feval" && specs.is_empty()
    ));
}

#[test]
fn authored_call_roles_round_trip_without_marking_contextual_indexing_or_user_calls() {
    use crate::bytecode::instr::{AuthoredFreeCallOutputs, AuthoredFreeCallTarget};
    use crate::InstructionWireRevision;
    let compile = |source| {
        let ast = runmat_parser::parse(source).unwrap();
        let hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty()).unwrap();
        let mir = runmat_mir::lowering::lower_assembly(&hir.assembly).unwrap();
        crate::bytecode::compile(&hir.assembly, &mir, hir.assembly.entrypoints[0].id).unwrap()
    };
    let source = r#"
named = run(plan, Skip={"a"});
positional = run(plan, "Skip", {"a"});
dotted = plan.run(Skip={"a"});
dotted_positional = plan.run("Skip", {"a"});
stored = plan.run(end);
"#;
    let code = compile(source);
    assert_eq!(
        code.artifact_revision,
        InstructionWireRevision::AuthoredArguments
    );
    assert_eq!(
        InstructionWireRevision::from_pair(35, 27),
        Some(code.artifact_revision)
    );
    assert!(InstructionWireRevision::from_pair(35, 26).is_none());
    let encoded = encode_interpreter_script_v2(&code).unwrap();
    let decoded = decode_interpreter_script_v2(&encoded).unwrap();
    let layouts = decoded
        .instructions
        .iter()
        .filter_map(|instruction| match instruction {
            Instr::CallAuthoredFree {
                target: AuthoredFreeCallTarget::WorkspaceRun,
                layout,
                outputs: AuthoredFreeCallOutputs::Fixed(1),
                ..
            } => Some(layout.named_pair_starts()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(layouts, [&[1][..], &[][..]]);
    let dotted = decoded
        .instructions
        .iter()
        .filter_map(|instruction| match instruction {
            Instr::ReadSubscriptPath { steps, .. } => match steps.as_slice() {
                [crate::bytecode::BytecodeSubscriptStep::DottedInvoke {
                    authored_arguments: Some(layout),
                    ..
                }] => Some(layout.named_pair_starts()),
                _ => None,
            },
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(dotted, [&[0][..], &[][..]]);
    assert_eq!(
        compile("out = plan.run(Skip={\"a\"});").artifact_revision,
        InstructionWireRevision::AuthoredArguments,
    );
    assert_eq!(
        compile("out = plan.run(end);").artifact_revision,
        InstructionWireRevision::default(),
    );
    assert_eq!(encode_interpreter_script_v2(&decoded).unwrap(), encoded);
    assert_eq!(
        compile("out = run(1);\nfunction out = run(x)\nout = x;\nend").artifact_revision,
        InstructionWireRevision::default(),
    );

    let older_envelope = |revision: u16, body: &serde_json::Value| {
        super::envelope::encode_payload(
            InterpreterPayloadForm::ScriptV2,
            SCRIPT_V2_PREAMBLE,
            &[("bytecode", revision)],
            body,
        )
        .unwrap()
    };
    let mut body = serde_json::to_value(decoded).unwrap();
    assert!(decode_interpreter_script_v2(&older_envelope(34, &body)).is_err());
    let first_call = body["instructions"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find_map(|instruction| instruction.get_mut("CallAuthoredFree"))
        .unwrap();
    first_call["layout"]["named_pair_starts"] = serde_json::json!([2]);
    assert!(decode_interpreter_script_v2(&older_envelope(35, &body)).is_err());

    let mut dotted_only = serde_json::to_value(compile("out = plan.run(Skip={\"a\"});")).unwrap();
    assert!(decode_interpreter_script_v2(&older_envelope(34, &dotted_only)).is_err());
    let step = dotted_only["instructions"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find_map(|instruction| instruction.get_mut("ReadSubscriptPath"))
        .unwrap();
    step["steps"][0]["DottedInvoke"]["authored_arguments"]["named_pair_starts"] =
        serde_json::json!([1]);
    assert!(decode_interpreter_script_v2(&older_envelope(35, &dotted_only)).is_err());
}

#[test]
fn sequence_root_creation_instruction_round_trips_with_current_revision() {
    let compile_round_trip = |source| {
        let ast = runmat_parser::parse(source).unwrap();
        let hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty()).unwrap();
        let mir = runmat_mir::lowering::lower_assembly(&hir.assembly).unwrap();
        let bytecode =
            crate::bytecode::compile(&hir.assembly, &mir, hir.assembly.entrypoints[0].id).unwrap();
        decode_interpreter_script_v2(&encode_interpreter_script_v2(&bytecode).unwrap()).unwrap()
    };
    let direct = compile_round_trip("c{2} = 9;");
    assert!(direct
        .instructions
        .iter()
        .any(|instruction| matches!(instruction, Instr::LoadVarForCellAssignment(0))));

    let old_direct = super::envelope::encode_payload(
        InterpreterPayloadForm::ScriptV2,
        SCRIPT_V2_PREAMBLE,
        &[("bytecode", 18)],
        &serde_json::to_value(&direct).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        decode_interpreter_script_v2(&old_direct),
        Err(InterpreterPayloadError::UnsupportedRevision {
            field: InterpreterRevisionField::Bytecode,
            actual: 18,
            expected: BYTECODE_SCHEMA_VERSION,
        })
    ));

    let decoded = compile_round_trip("[c{2}, y] = deal(9, 4);");
    assert!(matches!(
        decoded
            .instructions
            .iter()
            .find(|instruction| matches!(instruction, Instr::BeginSequenceOutputTarget { .. })),
        Some(Instr::BeginSequenceOutputTarget {
            root_slot: 0,
            root_creation: runmat_mir::SequenceRootCreation::EmptyCell,
        })
    ));
}

#[test]
fn current_script_and_program_envelopes_round_trip() {
    let bytecode = Bytecode::with_instructions(vec![Instr::Return], 0);
    let encoded_script = encode_interpreter_script_v2(&bytecode).unwrap();
    assert_eq!(
        decode_interpreter_script_v2(&encoded_script)
            .unwrap()
            .instructions
            .len(),
        1
    );
    let registry = FunctionRegistry::default();
    let encoded_program = encode_interpreter_program_v2(&registry).unwrap();
    let decoded = decode_interpreter_program_v2(&encoded_program).unwrap();
    assert!(decoded.functions.is_empty());
}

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
    let forged = super::envelope::encode_payload(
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
    let forged = super::envelope::encode_payload(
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
    let script = include_bytes!("../../../tests/fixtures/interpreter-script-bytecode-6.artifact");
    assert!(matches!(
        decode_interpreter_script_v2(script),
        Err(InterpreterPayloadError::UnsupportedRevision {
            field: InterpreterRevisionField::Bytecode,
            actual: 6,
            expected: BYTECODE_SCHEMA_VERSION,
        })
    ));
    let program = include_bytes!("../../../tests/fixtures/interpreter-program-registry-4.artifact");
    assert!(matches!(
        decode_interpreter_program_v2(program),
        Err(InterpreterPayloadError::UnsupportedRevision {
            field: InterpreterRevisionField::Bytecode,
            actual: 7,
            expected: BYTECODE_SCHEMA_VERSION,
        })
    ));
    let legacy = include_bytes!("../../../tests/fixtures/interpreter-program-legacy-raw.json");
    assert!(matches!(
        decode_interpreter_program_v2(legacy),
        Err(InterpreterPayloadError::LegacyPayload {
            expected: InterpreterPayloadForm::ProgramV2,
        })
    ));
    let legacy_script =
        include_bytes!("../../../tests/fixtures/interpreter-script-legacy-raw.json");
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

#[path = "tests/incoming_workspace.rs"]
mod incoming_workspace;

#[path = "tests/map_order.rs"]
mod map_order;
