use super::super::envelope;
use super::*;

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
    let historical =
        include_bytes!("../../../../tests/fixtures/interpreter-program-current.artifact");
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
    let stale_sequence = envelope::encode_payload(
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
        // `plan` is a variable here, so `plan.run(...)` is a dotted
        // invocation; an unknown `plan` would name a package function.
        compile("plan = 1;\nout = plan.run(Skip={\"a\"});").artifact_revision,
        InstructionWireRevision::AuthoredArguments,
    );
    assert_eq!(
        compile("plan = 1;\nout = plan.run(end);").artifact_revision,
        InstructionWireRevision::default(),
    );
    assert_eq!(encode_interpreter_script_v2(&decoded).unwrap(), encoded);
    assert_eq!(
        compile("out = run(1);\nfunction out = run(x)\nout = x;\nend").artifact_revision,
        InstructionWireRevision::default(),
    );

    let older_envelope = |revision: u16, body: &serde_json::Value| {
        envelope::encode_payload(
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

    // As above, `plan` must be a variable for `plan.run(...)` to be a dotted
    // invocation that carries authored arguments.
    let mut dotted_only =
        serde_json::to_value(compile("plan = 1;\nout = plan.run(Skip={\"a\"});")).unwrap();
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
