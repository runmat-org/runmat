use crate::{Bytecode, Instr};

fn compile_source(source: &str) -> Bytecode {
    compile_source_and_mir(source).0
}

fn compile_source_and_mir(
    source: &str,
) -> (Bytecode, runmat_mir::MirAssembly, runmat_hir::FunctionId) {
    let hir = lower_source(source);
    let mir = runmat_mir::lowering::lower_assembly(&hir).expect("lower MIR");
    let entrypoint = &hir.entrypoints[0];
    let bytecode = super::compile(&hir, &mir, entrypoint.id).expect("compile statement");
    (bytecode, mir, entrypoint.target)
}

fn lower_source(source: &str) -> runmat_hir::HirAssembly {
    let ast = runmat_parser::parse(source).expect("parse statement");
    runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty())
        .expect("lower statement")
        .assembly
}

/// MATLAB R2026a: a call statement runs with nargout = 0, displayed or
/// suppressed; ans takes the first output the callee assigned.
/// https://www.mathworks.com/help/matlab/ref/nargout.html (Tips),
/// https://www.mathworks.com/help/matlab/ref/ans.html
#[test]
fn zero_output_call_statement_does_not_discard_a_nonexistent_value() {
    for source in [
        "disp(7);",
        "sin(0);",
        "noop(7); function noop(x); end",
        "external(7);",
        "f = @sin; f(0);",
        "args = {7}; disp(args{:});",
        "args = {7}; noop(args{:}); function noop(x); end",
        "args = {7}; external(args{:});",
    ] {
        let bytecode = compile_source(source);
        assert!(
            bytecode.instructions.iter().any(|instruction| matches!(
                instruction,
                Instr::CallBuiltinMulti(_, _, 0)
                    | Instr::CallAutomaticStatement {
                        requested_outputs: 0,
                        ..
                    }
                    | Instr::CallSemanticFunctionMulti(_, _, 0)
                    | Instr::CallFevalMulti(_, 0)
                    | Instr::CallFevalExpandMultiOutput(_, 0)
                    | Instr::CallBuiltinExpandMultiOutput(_, _, 0)
                    | Instr::CallSemanticFunctionExpandMultiOutput(_, _, 0)
                    | Instr::CallFunctionExpandMultiOutput { out_count: 0, .. }
                    | Instr::CallWorkspaceFirstExpandMultiOutput { out_count: 0, .. }
                    | Instr::CallFunctionMulti { out_count: 0, .. }
                    | Instr::ReadSubscriptPath {
                        context: runmat_types::ObjectIndexingContext::AutomaticStatement,
                        ..
                    }
                    | Instr::ReadSubscriptPath {
                        selection: runmat_types::SequenceUse::Discard,
                        context: runmat_types::ObjectIndexingContext::Statement,
                        to_sequence_register: false,
                        ..
                    }
            )),
            "expected a zero-output call: {source}; {:?}",
            bytecode.instructions
        );
        assert!(
            !bytecode
                .instructions
                .iter()
                .any(|instruction| matches!(instruction, Instr::Pop)),
            "zero-output call has no value to discard: {source}; {:?}",
            bytecode.instructions
        );
    }
}

/// MATLAB R2026a: a call statement runs with nargout = 0, displayed or
/// suppressed; ans takes the first output the callee assigned.
/// https://www.mathworks.com/help/matlab/ref/nargout.html (Tips),
/// https://www.mathworks.com/help/matlab/ref/ans.html
/// A value expression statement discards its stack value after ans takes it;
/// a call statement has no stack value and publishes its optional first
/// output to ans instead.
#[test]
fn value_producing_expression_statement_still_discards_its_value() {
    let bytecode = compile_source("7;");
    assert!(
        bytecode
            .instructions
            .iter()
            .any(|instruction| matches!(instruction, Instr::Pop)),
        "value-producing statement must discard its result: {:?}",
        bytecode.instructions
    );
    let bytecode = compile_source("sin(0)");
    assert!(
        bytecode.instructions.windows(2).any(|pair| matches!(
            pair,
            [
                Instr::CallAutomaticStatement {
                    requested_outputs: 0,
                    ..
                },
                Instr::PublishAutomaticStatement { display: true, .. }
            ]
        )),
        "call statement runs at nargout 0 and publishes ans: {:?}",
        bytecode.instructions
    );
    assert!(
        !bytecode
            .instructions
            .iter()
            .any(|instruction| matches!(instruction, Instr::Pop)),
        "call statement has no stack value to discard: {:?}",
        bytecode.instructions
    );
}

#[test]
fn resolved_builtin_statement_use_is_not_output_arity_or_a_spelling_match() {
    use runmat_hir::DirectBuiltinResultUse::{Assignment, Statement};
    let figure = "figure";
    for (source, expected, output_count, echoes) in [
        ("figure()", Statement { suppressed: false }, 0, false),
        ("figure();", Statement { suppressed: true }, 0, false),
        (
            "target = figure()",
            Assignment { suppressed: false },
            1,
            true,
        ),
        (
            "target = figure();",
            Assignment { suppressed: true },
            1,
            false,
        ),
    ] {
        let hir = lower_source(source);
        let entrypoint = &hir.entrypoints[0];
        let function = &hir.functions[entrypoint.target.0];
        assert!(!hir.statement_result_bindings.contains_key(&function.id));
        assert_eq!(
            function.body.statements[0].direct_builtin_result_use(figure),
            Some(expected),
            "{source}"
        );
        let mir = runmat_mir::lowering::lower_assembly(&hir).expect("lower MIR");
        let bytecode = super::compile(&hir, &mir, entrypoint.id).expect("compile statement");
        assert!(bytecode.instructions.iter().any(|instruction| matches!(
            instruction,
            Instr::CallBuiltinMulti(name, 0, count) if name == "figure" && *count == output_count
        )));
        assert_eq!(
            bytecode.instructions.iter().any(|instruction| matches!(
                instruction,
                Instr::EmitStackTop { .. } | Instr::EmitVar { .. }
            )),
            echoes,
            "{source}"
        );
    }

    for source in [
        "target = isempty(figure());",
        "target(1) = figure();",
        "target = feval('figure');",
        "target = figure(); function result = figure(); result = 1; end",
    ] {
        let hir = lower_source(source);
        let function = &hir.functions[hir.entrypoints[0].target.0];
        assert!(
            function
                .body
                .statements
                .iter()
                .all(|statement| statement.direct_builtin_result_use(figure).is_none()),
            "{source}"
        );
    }
}

/// MATLAB R2026a: a call statement runs with nargout = 0, displayed or
/// suppressed; ans takes the first output the callee assigned.
/// https://www.mathworks.com/help/matlab/ref/nargout.html (Tips),
/// https://www.mathworks.com/help/matlab/ref/ans.html
#[test]
fn automatic_function_statement_preserves_explicit_and_lexical_output_use() {
    let statement = compile_source("e = MException('Fixture:Raised', 'message'); throw(e)");
    assert!(statement.instructions.windows(2).any(|pair| matches!(
        pair,
        [
            Instr::CallAutomaticStatement { identity: runmat_types::CallableIdentity::DynamicName(name), .. },
            Instr::PublishAutomaticStatement { .. }
        ] if name.0 == "throw"
    )));
    let encoded = crate::encode_interpreter_script_v2(&statement).expect("encode statement pair");
    let decoded = crate::decode_interpreter_script_v2(&encoded).expect("decode statement pair");
    assert_eq!(decoded.instructions, statement.instructions);

    // A matching dynamic name is valid for a zero-output statement. A
    // one-output automatic call must select an eligible method instead.
    for (callable, requested, valid) in [("sin", 0, true), ("sin", 1, false), ("throw", 0, false)] {
        let mut instructions = statement.instructions.clone();
        let (name, workspace_name, outputs) = instructions
            .iter_mut()
            .find_map(|instruction| match instruction {
                Instr::CallAutomaticStatement {
                    identity: runmat_types::CallableIdentity::DynamicName(name),
                    workspace_name,
                    requested_outputs,
                    ..
                } => Some((name, workspace_name, requested_outputs)),
                _ => None,
            })
            .expect("dynamic automatic statement");
        name.0 = callable.into();
        *workspace_name = Some("sin".into());
        *outputs = requested;
        if valid {
            crate::bytecode::validate_sequence_register_flow(&instructions).unwrap();
            continue;
        }
        assert!(
            crate::bytecode::validate_sequence_register_flow(&instructions)
                .expect_err("invalid automatic callable identity")
                .contains("invalid callable identity")
        );
    }

    let rethrow = compile_source("e = MException('Fixture:Raised', 'message'); rethrow(e)");
    assert!(rethrow.instructions.iter().any(|instruction| matches!(
        instruction,
        Instr::CallBuiltinMulti(name, 1, 0) if name == "rethrow"
    )));

    // A lexical function shadows the catalogued method and is itself a named
    // statement call at nargout 0.
    let lexical = compile_source("throw(41)\nfunction out = throw(x)\nout = x + 1;\nend");
    assert!(lexical.instructions.windows(2).any(|pair| matches!(
        pair,
        [
            Instr::CallAutomaticStatement {
                identity: runmat_types::CallableIdentity::BoundFunction(_),
                requested_outputs: 0,
                ..
            },
            Instr::PublishAutomaticStatement { display: true, .. }
        ]
    )));

    let source = "e = MException('Fixture:Raised', 'message'); out = throw(e);";
    let bytecode = compile_source(source);
    assert!(
        !bytecode.instructions.iter().any(|instruction| matches!(
            instruction,
            Instr::CallAutomaticStatement { .. } | Instr::PublishAutomaticStatement { .. }
        )),
        "{source}"
    );
}

#[test]
fn local_vault_call_carries_source_intent_without_a_value_echo() {
    use runmat_hir::{BuiltinId, HirCallableRef, HirExprKind, HirStmtKind};
    use runmat_mir::LocalScriptSecretUse;

    // Stand in for a resolved builtin without registering getSecret. All
    // source suppression/assignment facts were generated by ordinary HIR.
    fn mark_direct_call(expression: &mut runmat_hir::HirExpr) {
        let HirExprKind::Call(call) = &mut expression.kind else {
            panic!("fixture must have a concrete call");
        };
        assert!(matches!(&call.callee, HirCallableRef::Builtin(id) if id.0 == "figure"));
        call.callee = HirCallableRef::Builtin(BuiltinId(runmat_mir::SCRIPT_SECRET_BUILTIN.into()));
    }

    for (source, expected) in [
        ("figure('fixture-name')", LocalScriptSecretUse::MaskedProbe),
        ("figure('fixture-name');", LocalScriptSecretUse::SilentProbe),
        (
            "x = figure('fixture-name');",
            LocalScriptSecretUse::ReadWithoutEcho,
        ),
        (
            "x = figure('fixture-name')",
            LocalScriptSecretUse::ReadWithMaskedEcho,
        ),
    ] {
        let mut hir = lower_source(source);
        let entrypoint = &hir.entrypoints[0];
        let statement = &mut hir.functions[entrypoint.target.0].body.statements[0];
        match &mut statement.kind {
            HirStmtKind::ExprStmt(expr, _) | HirStmtKind::Assign(_, expr, _) => {
                mark_direct_call(expr)
            }
            _ => panic!("fixture must be a direct statement or assignment"),
        }
        let mir = runmat_mir::lowering::lower_assembly(&hir).expect("lower MIR");
        let bytecode = super::compile(&hir, &mir, entrypoint.id).expect("compile statement");
        assert_eq!(
            bytecode
                .instructions
                .iter()
                .filter_map(|instruction| match instruction {
                    Instr::CallLocalScriptSecret(mode) => Some(*mode),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            [expected],
        );
        assert!(!bytecode.instructions.iter().any(|instruction| matches!(
            instruction,
            Instr::EmitStackTop { .. } | Instr::EmitVar { .. }
        )));
        assert_eq!(
            bytecode
                .instructions
                .iter()
                .any(|instruction| matches!(instruction, Instr::StoreVar(_))),
            expected.requested_outputs() == 1,
        );
        assert_eq!(
            bytecode
                .instructions
                .iter()
                .filter(|instruction| matches!(instruction, Instr::EmitLocalScriptSecretMask))
                .count(),
            usize::from(expected == LocalScriptSecretUse::ReadWithMaskedEcho),
        );
        assert!(bytecode
            .artifact_revision
            .validate_bytecode(&bytecode)
            .is_ok());
    }

    let mut hir = lower_source("x = figure('fixture-name')\ndisp(x);");
    let entrypoint = &hir.entrypoints[0];
    let HirStmtKind::Assign(_, expression, _) =
        &mut hir.functions[entrypoint.target.0].body.statements[0].kind
    else {
        panic!("fixture must start with a simple assignment");
    };
    mark_direct_call(expression);
    let mir = runmat_mir::lowering::lower_assembly(&hir).expect("lower MIR");
    let bytecode = super::compile(&hir, &mir, entrypoint.id).expect("compile statement");
    let triple = bytecode
        .instructions
        .windows(3)
        .position(|instructions| {
            matches!(
                instructions,
                [
                    Instr::CallLocalScriptSecret(LocalScriptSecretUse::ReadWithMaskedEcho),
                    Instr::StoreVar(_),
                    Instr::EmitLocalScriptSecretMask
                ]
            )
        })
        .expect("mask must follow the ordinary store, with no value display in between");
    assert!(bytecode.instructions[triple + 3..]
        .iter()
        .any(|instruction| matches!(
            instruction,
            Instr::CallBuiltinMulti(name, 1, 0) if name == "disp"
        )));

    // A vault call that is a direct argument of a suppressed assignment
    // (`n = strlength(getSecret(name));`) reads without echo. The unsuppressed
    // form compiles as an ordinary call, as in MATLAB: it displays only the
    // outer call's result, never the secret.
    for (source, admitted) in [
        ("x = isempty(figure('fixture-name'));", true),
        ("x = isempty(figure('fixture-name'))", false),
    ] {
        let mut hir = lower_source(source);
        let entrypoint = &hir.entrypoints[0];
        let HirStmtKind::Assign(_, expression, _) =
            &mut hir.functions[entrypoint.target.0].body.statements[0].kind
        else {
            panic!("fixture must be a simple assignment");
        };
        let HirExprKind::Call(outer) = &mut expression.kind else {
            panic!("fixture must have outer call");
        };
        mark_direct_call(&mut outer.args[0]);
        let mir = runmat_mir::lowering::lower_assembly(&hir).expect("lower MIR");
        let compiled = super::compile(&hir, &mir, entrypoint.id);
        if admitted {
            let bytecode = compiled.expect("suppressed nested vault read compiles");
            assert!(bytecode.instructions.iter().any(|instruction| matches!(
                instruction,
                Instr::CallLocalScriptSecret(LocalScriptSecretUse::ReadWithoutEcho)
            )));
        } else {
            let bytecode = compiled.expect("unsuppressed nested vault read compiles");
            assert!(
                !bytecode
                    .instructions
                    .iter()
                    .any(|instruction| matches!(instruction, Instr::CallLocalScriptSecret(_))),
                "{source}"
            );
        }
    }
}

#[test]
fn unsuppressed_expression_emits_at_its_own_mir_output_site() {
    let (bytecode, mir, function) = compile_source_and_mir("7");
    let ranges = bytecode
        .statement_pc_ranges()
        .expect("statement PC projection");
    let body = mir.bodies.get(&function).expect("selected MIR body");
    assert_eq!(
        ranges.len(),
        body.blocks
            .iter()
            .map(|block| block.statements.len())
            .sum::<usize>()
    );
    let mut outputs = 0;
    for range in &ranges {
        assert_eq!(range.statement.function.0 as usize, function.0);
        let block = body
            .blocks
            .iter()
            .find(|block| block.id.0 == range.statement.block as usize)
            .expect("owning MIR block");
        let statement = block
            .statements
            .get(range.statement.position as usize)
            .expect("owning MIR statement");
        let instructions = &bytecode.instructions[range.start..range.end];
        if matches!(
            statement.kind,
            runmat_mir::MirStmtKind::StatementOutput(runmat_mir::MirStatementOutput {
                source: runmat_mir::MirStatementOutputSource::Expression,
                ..
            })
        ) {
            outputs += 1;
            assert!(matches!(
                instructions,
                [Instr::EmitStackTop { .. }, Instr::Pop]
            ));
        } else {
            assert!(!instructions
                .iter()
                .any(|instruction| matches!(instruction, Instr::EmitStackTop { .. } | Instr::Pop)));
        }
    }
    assert_eq!(outputs, 1, "one expression-output site owns both effects");
}

/// A nested function called as a statement shares its parent's variables
/// (MATLAB R2026a, "Nested Functions": variables in the parent function are
/// shared with the nested function). The statement form carries the same
/// capture slots as the ordinary call.
/// https://www.mathworks.com/help/releases/R2026a/matlab/matlab_prog/nested-functions.html
#[test]
fn nested_function_statement_call_carries_capture_slots() {
    let bytecode = compile_source(
        "r = parent(2);\nfunction out = parent(x)\nshared = x;\nbump(1);\nout = shared;\nfunction y = bump(delta)\nshared = shared + delta;\ny = shared;\nend\nend",
    );
    let instructions = bytecode
        .instructions
        .iter()
        .chain(
            bytecode
                .function_registry
                .functions
                .values()
                .flat_map(|function| function.instructions.iter()),
        )
        .chain(
            bytecode
                .bound_functions
                .values()
                .flat_map(|function| function.instructions.iter()),
        );
    let statements: Vec<_> = instructions
        .filter_map(|instruction| match instruction {
            Instr::CallAutomaticStatement {
                identity: runmat_types::CallableIdentity::BoundFunction(_),
                capture_slots,
                ..
            } => Some(capture_slots.clone()),
            _ => None,
        })
        .collect();
    assert!(
        statements
            .iter()
            .any(|slots| slots.as_ref().is_some_and(|slots| slots.len() == 1)),
        "nested statement call lacks its shared capture slot: {statements:?}"
    );

    // A function without shared variables passes no capture slots.
    let local = compile_source("noop(7); function noop(x); end");
    assert!(
        local.instructions.iter().all(|instruction| !matches!(
            instruction,
            Instr::CallAutomaticStatement {
                capture_slots: Some(slots),
                ..
            } if !slots.is_empty()
        )),
        "{:?}",
        local.instructions
    );
}

/// A program that reads a secret carries the secret's name and nothing else:
/// the stored value never reaches the bytecode or its wire form.
#[test]
fn compiled_secret_programs_carry_the_name_and_never_the_value() {
    const VALUE: &str = "wire-canary-value-7Q";
    let vault = runmat_runtime::context::MemorySecretVault::new();
    runmat_runtime::context::RuntimeSecretVault::relay(&vault)
        .expect("memory store relays")
        .request(runmat_runtime::context::SecretVaultRequest::Write {
            name: runmat_runtime::context::SecretName::parse("Team/Api").unwrap(),
            value: runmat_runtime::context::SecretValue::new(VALUE.into()).unwrap(),
            overwrite: false,
        })
        .unwrap();
    for source in [
        "x = getSecret('Team/Api')\ndisp(strlength(x));",
        "getSecret('Team/Api');\nparfor i = 1:2\n  y = getSecret('Team/Api');\nend",
    ] {
        let bytecode = compile_source(source);
        let wire = serde_json::to_string(&bytecode).expect("bytecode wire form");
        assert!(
            wire.contains("Team/Api"),
            "the name is the only secret input"
        );
        assert!(
            !wire.contains(VALUE),
            "the value must not enter the bytecode"
        );
        assert!(bytecode
            .artifact_revision
            .validate_bytecode(&bytecode)
            .is_ok());
    }
}
