use runmat_hir::{
    lower, AssignmentCreationPolicy, BindingRole, BindingStorage, CallKind, CommandArgument,
    FunctionKind, HirCallableRef, HirExprKind, HirPlace, HirStmtKind, IndexComponent, IndexKind,
    IndexResultContext, IndexingSemantics, LoweringContext, MemberAccess, OutputTarget,
    PlaceMutationKind, RequestedOutputCount, SourceUnitKind, WorkspaceVisibility,
};
use std::collections::HashMap;

fn lower_result(src: &str) -> runmat_hir::LoweringResult {
    let ast = runmat_parser::parse(src).unwrap();
    lower(&ast, &LoweringContext::empty()).unwrap()
}

fn lower_semantic(src: &str) -> runmat_hir::HirAssembly {
    lower_result(src).assembly
}

/// A name that is neither a binding nor a function known at compile time
/// lowers to a bare dynamic call that resolves when the statement runs
/// (MATLAB resolves it then, against the path and current folder). It never
/// becomes an external workspace binding.
fn assert_runtime_name_lookup(result: &runmat_hir::LoweringResult, name: &str) {
    assert!(
        !result
            .assembly
            .bindings
            .iter()
            .any(|binding| binding.name.0 == name
                && matches!(binding.role, BindingRole::ExternalWorkspace)),
        "{name} must not become an external workspace binding"
    );
    assert!(
        result.hir_index.calls.iter().any(|call| {
            matches!(call.kind, CallKind::Dynamic)
                && call.name.0.len() == 1
                && call.name.0[0].0 == name
        }),
        "{name} must lower to a run-time name lookup"
    );
}

#[test]
fn implicit_ans_has_one_current_scope_binding_only_after_value_expression() {
    let assembly = lower_semantic("1 + 1\nans + 1\nans = 7;\n");
    let bindings: Vec<_> = assembly
        .bindings
        .iter()
        .filter(|b| b.name.0 == "ans")
        .collect();
    assert_eq!(bindings.len(), 1);
    assert_eq!(bindings[0].role, BindingRole::ImplicitAns);
    assert_eq!(
        assembly
            .statement_result_bindings
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec![bindings[0].id]
    );
    assert_eq!(
        bindings[0].workspace_visibility,
        WorkspaceVisibility::ImplicitAns
    );
    // A suppressed value expression (`1 + 1;`) sets ans like a displayed one.
    for source in ["disp(7)\n", "answer = 42;\nanswer\n"] {
        assert!(
            !lower_semantic(source)
                .bindings
                .iter()
                .any(|b| b.name.0 == "ans"),
            "{source}"
        );
    }
    // With no earlier value expression, `ans` is an ordinary unbound name:
    // MATLAB looks it up when the statement runs.
    let ast = runmat_parser::parse("ans + 1\n").unwrap();
    let result = lower(&ast, &LoweringContext::empty()).unwrap();
    assert_runtime_name_lookup(&result, "ans");
    for incoming in [false, true] {
        let variables = if incoming {
            HashMap::from([("ans".to_owned(), 3)])
        } else {
            HashMap::new()
        };
        let source = if incoming {
            "ans + 1\n"
        } else {
            "ans = 7;\nans + 1\n"
        };
        let ast = runmat_parser::parse(source).unwrap();
        let assembly = lower(&ast, &LoweringContext::new(&variables))
            .unwrap()
            .assembly;
        let (&owner, &result) = assembly.statement_result_bindings.iter().next().unwrap();
        let binding = assembly
            .bindings
            .iter()
            .find(|binding| binding.id == result)
            .unwrap();
        assert_eq!(binding.owner, runmat_hir::BindingOwner::Function(owner));
        assert_eq!(
            binding.role,
            if incoming {
                BindingRole::IncomingWorkspace
            } else {
                BindingRole::Local
            }
        );
        assert_eq!(
            assembly
                .bindings
                .iter()
                .filter(|binding| binding.name.0 == "ans")
                .count(),
            1
        );
        let restored: runmat_hir::HirAssembly =
            serde_json::from_slice(&serde_json::to_vec(&assembly).unwrap()).unwrap();
        assert_eq!(
            restored.statement_result_bindings,
            assembly.statement_result_bindings
        );
    }
}

#[test]
fn parallel_regions_receive_stable_function_local_identities() {
    let assembly = lower_semantic("parfor (i = 1:10, 4); y = i; end; spmd (2, 8); z = 1; end");
    let function = assembly
        .functions
        .iter()
        .find(|function| matches!(function.kind, FunctionKind::SyntheticEntrypoint))
        .unwrap();
    assert!(matches!(
        &function.body.statements[0].kind,
        HirStmtKind::ParFor {
            region,
            maximum_workers: Some(_),
            ..
        } if region.0.function == runmat_types::ProgramFunctionId(0) && region.0.ordinal == 0
    ));
    assert!(matches!(
        &function.body.statements[1].kind,
        HirStmtKind::Spmd {
            region,
            header: runmat_hir::parallel::SpmdHeader::Two(_, _),
            ..
        } if region.0.function == runmat_types::ProgramFunctionId(0) && region.0.ordinal == 1
    ));
}

#[test]
fn script_lowers_to_module_entrypoint_and_workspace_bindings() {
    let assembly = lower_semantic("x = 1; y = x + 2;");

    assert_eq!(assembly.modules.len(), 1);
    assert!(matches!(
        assembly.modules[0].source_unit,
        SourceUnitKind::ScriptFile
    ));
    let entry_function = assembly.modules[0].synthetic_entry_function.unwrap();
    assert_eq!(assembly.entrypoints[0].target, entry_function);

    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry_function)
        .unwrap();
    assert!(matches!(function.kind, FunctionKind::SyntheticEntrypoint));
    assert_eq!(function.body.statements.len(), 2);
    assert!(assembly.bindings.iter().any(|binding| {
        binding.name.0 == "x"
            && matches!(binding.workspace_visibility, WorkspaceVisibility::TopLevel)
    }));
}

#[test]
fn imaginary_suffix_lowers_as_literal_even_when_unit_is_bound() {
    let assembly = lower_semantic("i = 7; j = 9; a = 1i; b = 2j; c = i;");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let statements = &assembly.functions[entry.0].body.statements;
    for (index, expected) in [(2, "1"), (3, "2")] {
        let HirStmtKind::Assign(_, expr, _) = &statements[index].kind else {
            panic!("imaginary assignment");
        };
        assert!(matches!(&expr.kind, HirExprKind::ImaginaryNumber(value) if value == expected));
    }
    let HirStmtKind::Assign(_, expr, _) = &statements[4].kind else {
        panic!("bare unit assignment");
    };
    assert!(matches!(&expr.kind, HirExprKind::Binding(_)));
}

#[test]
fn top_level_function_lowers_to_module_owned_function_with_bindings() {
    let assembly = lower_semantic("function y = f(x); y = x; end");

    assert!(assembly.modules[0].synthetic_entry_function.is_none());
    assert_eq!(assembly.modules[0].top_level_functions.len(), 1);
    let function_id = assembly.modules[0].top_level_functions[0];
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == function_id)
        .unwrap();

    assert_eq!(function.name.0, "f");
    assert_eq!(function.params.len(), 1);
    assert_eq!(function.outputs.len(), 1);
    assert_eq!(function.abi.fixed_inputs, function.params);
    assert_eq!(function.abi.fixed_outputs, function.outputs);
    assert!(function.abi.implicit_nargin.is_some());
    assert!(function.abi.implicit_nargout.is_some());
    assert!(assembly
        .bindings
        .iter()
        .any(|binding| binding.id == function.params[0]
            && matches!(binding.role, BindingRole::Parameter)));
}

#[test]
fn function_modifiers_lower_to_semantic_hir() {
    let assembly = lower_semantic("isolated async function y = f(x); y = x; end");
    let function = &assembly.functions[0];

    assert!(function.modifiers.isolated);
    assert!(function.modifiers.is_async);
}

#[test]
fn isolated_function_cannot_capture_outer_binding() {
    let ast = runmat_parser::parse(
        "function y = outer(x); isolated function z = inner(); z = x; end; y = 1; end",
    )
    .unwrap();
    let err = lower(&ast, &LoweringContext::empty()).unwrap_err();

    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:IsolatedLexicalCaptureUnsupported")
    );
}

#[test]
fn mixed_script_arguments_block_default_kind_lowers() {
    let ast = runmat_parser::parse(
        r#"
        function y = typed(x)
            arguments
                x (1,1) double
            end
            y = x * 2;
        end
        r = typed(3);
        "#,
    )
    .unwrap();

    lower(&ast, &LoweringContext::empty()).expect("default arguments block kind lowers");
}

#[test]
fn arguments_block_unsupported_trailing_syntax_has_stable_identifier() {
    let ast = runmat_parser::parse(
        r#"
        function y = typed(x)
            arguments
                x (1,1) double < 10
            end
            y = x;
        end
        "#,
    )
    .unwrap();
    let err = lower(&ast, &LoweringContext::empty()).unwrap_err();

    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:FunctionArgumentValidationUnsupported")
    );
}

#[test]
fn arguments_block_advanced_kind_lowers() {
    let ast = runmat_parser::parse(
        r#"
        function y = typed(x, varargin)
            arguments (Repeating)
                varargin double
            end
            y = x;
        end
        "#,
    )
    .unwrap();
    lower(&ast, &LoweringContext::empty()).expect("valid arguments block");
}

#[test]
fn arguments_block_name_value_declaration_lowers() {
    let ast = runmat_parser::parse(
        r#"
        function y = typed(opts)
            arguments
                opts.Name (1,1) double = 1
            end
            y = opts.Name;
        end
        "#,
    )
    .unwrap();
    lower(&ast, &LoweringContext::empty()).expect("valid arguments block");
}

#[test]
fn class_cannot_inherit_from_itself_identifier_contract() {
    let ast = runmat_parser::parse("classdef A < A; end").unwrap();
    let err = lower(&ast, &LoweringContext::empty()).unwrap_err();

    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:ClassSelfInheritanceInvalid")
    );
}

#[test]
fn class_duplicate_property_identifier_contract() {
    let source = r#"
classdef A
    properties
        x
        x
    end
end
"#;
    let ast = runmat_parser::parse(source).unwrap();
    let err = lower(&ast, &LoweringContext::empty()).unwrap_err();
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:ClassMemberDuplicate")
    );
}

#[test]
fn class_property_method_name_conflict_identifier_contract() {
    let source = r#"
classdef A
    properties
        x
    end
    methods
        function y = x(obj)
            y = 1;
        end
    end
end
"#;
    let ast = runmat_parser::parse(source).unwrap();
    let err = lower(&ast, &LoweringContext::empty()).unwrap_err();
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:ClassMemberNameConflict")
    );
}

#[test]
fn shared_input_output_name_reuses_one_binding() {
    let assembly = lower_semantic("function x = bump(x); x = x + 1; end");
    let function = &assembly.functions[0];

    assert_eq!(function.params, function.outputs);
    assert_eq!(function.abi.fixed_inputs, function.abi.fixed_outputs);
}

#[test]
fn imports_attach_to_module_and_preserve_source_statement() {
    let assembly = lower_semantic("import pkg.*; x = 1;");

    assert_eq!(assembly.modules[0].imports.len(), 1);
    assert_eq!(assembly.modules[0].imports[0].path.0[0].0, "pkg");
    assert!(assembly.modules[0].imports[0].wildcard);

    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();
    assert!(matches!(
        function.body.statements[0].kind,
        HirStmtKind::Import(_)
    ));
}

#[test]
fn local_function_call_resolves_to_function_id() {
    let assembly = lower_semantic("x = f(1); function y = f(a); y = a; end");
    let function_id = assembly.modules[0].top_level_functions[0];
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let entry_function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();

    let HirStmtKind::Assign(_, expr, _) = &entry_function.body.statements[0].kind else {
        panic!("expected assignment");
    };
    let HirExprKind::Call(call) = &expr.kind else {
        panic!("expected call expression");
    };
    assert!(matches!(call.callee, HirCallableRef::Function(id) if id == function_id));
}

#[test]
fn name_value_call_arguments_lower_to_name_value_pairs() {
    let assembly =
        lower_semantic(r#"x = f(1, Mode="fast", Count=2); function y = f(varargin); y = 0; end"#);
    let function_id = assembly.modules[0].top_level_functions[0];
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let entry_function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();

    let HirStmtKind::Assign(_, expr, _) = &entry_function.body.statements[0].kind else {
        panic!("expected assignment");
    };
    let HirExprKind::Call(call) = &expr.kind else {
        panic!("expected call expression");
    };
    assert!(matches!(call.callee, HirCallableRef::Function(id) if id == function_id));
    assert_eq!(call.args.len(), 5);
    assert!(call.authored_arguments.is_none());
    assert!(matches!(call.args[0].kind, HirExprKind::Number(ref value) if value == "1"));
    assert!(matches!(call.args[1].kind, HirExprKind::String(ref value) if value.0 == "Mode"));
    assert!(matches!(call.args[2].kind, HirExprKind::String(ref value) if value.0 == "\"fast\""));
    assert!(matches!(call.args[3].kind, HirExprKind::String(ref value) if value.0 == "Count"));
    assert!(matches!(call.args[4].kind, HirExprKind::Number(ref value) if value == "2"));
}

#[test]
fn plan_run_candidates_keep_authored_pairs_before_argument_expansion() {
    let assembly = lower_semantic(
        r#"p = struct(); C = {"task"}; a = run(p, C{:}, Skip={'a'});
           b = p.run(C{:}, Skip={'a'}); c = run(p, "Skip", {'a'});
           d = p.run("Skip", {'a'});"#,
    );
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let statements = &assembly.functions[entry.0].body.statements;
    for (index, expected) in [(2, &[2][..]), (3, &[1][..]), (4, &[][..]), (5, &[][..])] {
        let HirStmtKind::Assign(_, expr, _) = &statements[index].kind else {
            panic!("expected assignment");
        };
        let (layout, count) = match &expr.kind {
            HirExprKind::Call(call) => {
                assert!(matches!(&call.callee, HirCallableRef::Builtin(id) if id.0 == "run"));
                (&call.authored_arguments, call.args.len())
            }
            HirExprKind::SubscriptChain(chain) => match &chain.steps[..] {
                [runmat_hir::HirSubscriptStep::DottedInvoke {
                    member,
                    arguments,
                    authored_arguments,
                    ..
                }] => {
                    assert_eq!(member.0, "run");
                    (authored_arguments, arguments.len())
                }
                _ => panic!("expected one dotted invoke"),
            },
            _ => panic!("expected Plan.run candidate"),
        };
        let layout = layout.as_ref().expect("freshly authored arguments");
        layout.validate(count).unwrap();
        assert_eq!(layout.named_pair_starts(), expected);
    }
}

#[test]
fn name_value_binding_call_lowers_to_dynamic_dispatch_not_indexing() {
    let assembly = lower_semantic("h = @sin; y = h(Name=1);");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let entry_function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();

    let HirStmtKind::Assign(_, expr, _) = &entry_function.body.statements[1].kind else {
        panic!("expected assignment");
    };
    let HirExprKind::Call(call) = &expr.kind else {
        panic!("name-value binding call should dispatch dynamically, not lower as indexing");
    };
    assert!(matches!(call.callee, HirCallableRef::DynamicExpr(_)));
    assert_eq!(call.args.len(), 2);
    assert!(matches!(call.args[0].kind, HirExprKind::String(ref value) if value.0 == "Name"));
    assert!(matches!(call.args[1].kind, HirExprKind::Number(ref value) if value == "1"));
}

#[test]
fn name_value_brace_value_lowers_as_single_value_not_argument_expansion() {
    let assembly =
        lower_semantic(r#"C = {7}; x = f(Name=C{:}); function y = f(varargin); y = 0; end"#);
    let function_id = assembly.modules[0].top_level_functions[0];
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let entry_function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();

    let HirStmtKind::Assign(_, expr, _) = &entry_function.body.statements[1].kind else {
        panic!("expected assignment");
    };
    let HirExprKind::Call(call) = &expr.kind else {
        panic!("expected call expression");
    };
    assert!(matches!(call.callee, HirCallableRef::Function(id) if id == function_id));
    assert_eq!(call.args.len(), 2);
    assert!(matches!(call.args[0].kind, HirExprKind::String(ref value) if value.0 == "Name"));
    let HirExprKind::Index(_, indexing) = &call.args[1].kind else {
        panic!("expected brace-index value expression");
    };
    assert!(matches!(indexing.kind, IndexKind::Brace));
    assert!(matches!(
        indexing.result_context,
        IndexResultContext::ReadCommaList
    ));
}

#[test]
fn unbound_builtin_identifier_lowers_to_zero_arg_builtin_call() {
    let assembly = lower_semantic("x = rand;");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let entry_function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();

    let HirStmtKind::Assign(_, expr, _) = &entry_function.body.statements[0].kind else {
        panic!("expected assignment");
    };
    let HirExprKind::Call(call) = &expr.kind else {
        panic!("expected bare builtin identifier to become a call");
    };
    assert!(matches!(&call.callee, HirCallableRef::Builtin(id) if id.0 == "rand"));
    assert!(call.args.is_empty());
    assert_eq!(call.requested_outputs, RequestedOutputCount::One);
}

#[test]
fn local_binding_shadows_bare_builtin_identifier() {
    for source in [
        "rand = 7; x = rand;",
        "true = 1; x = true;",
        "false = 0; x = false;",
    ] {
        let assembly = lower_semantic(source);
        let entry = assembly.modules[0].synthetic_entry_function.unwrap();
        let entry_function = assembly
            .functions
            .iter()
            .find(|function| function.id == entry)
            .unwrap();

        let HirStmtKind::Assign(_, expr, _) = &entry_function.body.statements[1].kind else {
            panic!("expected assignment");
        };
        assert!(
            matches!(expr.kind, HirExprKind::Binding(_)),
            "local binding must keep precedence over builtin fallback for {source}"
        );
    }
}

#[test]
fn bare_builtin_identifier_statement_preserves_requested_output_count() {
    let assembly = lower_semantic("rand;");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let entry_function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();

    let HirStmtKind::ExprStmt(expr, suppressed) = &entry_function.body.statements[0].kind else {
        panic!("expected expression statement");
    };
    assert!(*suppressed);
    let HirExprKind::Call(call) = &expr.kind else {
        panic!("expected bare builtin identifier to become a call");
    };
    assert!(matches!(&call.callee, HirCallableRef::Builtin(id) if id.0 == "rand"));
    assert!(
        call.bare_identifier,
        "bare builtin identifier calls should retain source syntax"
    );
    // The bare form requests what `rand;` with parentheses requests; MIR
    // decides whether the statement runs at nargout 0.
    let explicit = lower_semantic("rand();");
    let explicit_entry = explicit.modules[0].synthetic_entry_function.unwrap();
    let explicit_function = explicit
        .functions
        .iter()
        .find(|function| function.id == explicit_entry)
        .unwrap();
    let HirStmtKind::ExprStmt(explicit_expr, _) = &explicit_function.body.statements[0].kind else {
        panic!("expected expression statement");
    };
    let HirExprKind::Call(explicit_call) = &explicit_expr.kind else {
        panic!("expected a call");
    };
    assert_eq!(call.requested_outputs, explicit_call.requested_outputs);
}

#[test]
fn catalog_no_auto_output_is_unobserved_only_for_standalone_calls() {
    let assembly = lower_semantic(
        "tic\ntoc\nfprintf('x')\nwarning('x')\nplot(1)\nrand\nelapsed = toc;\nline = plot(1);\nnested = toc(tic);",
    );
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();
    let calls = function
        .body
        .statements
        .iter()
        .filter_map(|statement| {
            let expr = match &statement.kind {
                HirStmtKind::ExprStmt(expr, _) | HirStmtKind::Assign(_, expr, _) => expr,
                _ => return None,
            };
            let HirExprKind::Call(call) = &expr.kind else {
                return None;
            };
            let HirCallableRef::Builtin(id) = &call.callee else {
                return None;
            };
            Some((id.0.as_str(), call.requested_outputs))
        })
        .collect::<Vec<_>>();
    assert_eq!(
        calls,
        vec![
            ("tic", RequestedOutputCount::Zero),
            ("toc", RequestedOutputCount::Zero),
            ("fprintf", RequestedOutputCount::Zero),
            ("warning", RequestedOutputCount::Zero),
            ("plot", RequestedOutputCount::Zero),
            ("rand", RequestedOutputCount::One),
            ("toc", RequestedOutputCount::One),
            ("plot", RequestedOutputCount::One),
            ("toc", RequestedOutputCount::One),
        ]
    );
    let outer = function
        .body
        .statements
        .iter()
        .find_map(|statement| {
            let HirStmtKind::Assign(_, expr, _) = &statement.kind else {
                return None;
            };
            let HirExprKind::Call(call) = &expr.kind else {
                return None;
            };
            (call.args.len() == 1 && matches!(&call.args[0].kind, HirExprKind::Call(_)))
                .then_some(call)
        })
        .expect("nested toc assignment");
    let HirExprKind::Call(inner) = &outer.args[0].kind else {
        panic!("inner tic call")
    };
    assert_eq!(inner.requested_outputs, RequestedOutputCount::One);

    let shadowed = lower_semantic("toc\nfunction y = toc(); y = 9; end");
    let entry = shadowed.modules[0].synthetic_entry_function.unwrap();
    let function = shadowed
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();
    let HirStmtKind::ExprStmt(expr, false) = &function.body.statements[0].kind else {
        panic!("shadowed toc statement")
    };
    let HirExprKind::Call(call) = &expr.kind else {
        panic!("shadowed toc call")
    };
    assert!(matches!(call.callee, HirCallableRef::Function(_)));
    assert_eq!(call.requested_outputs, RequestedOutputCount::One);
}

#[test]
fn constructor_resolution_precedes_catalogued_statement_output_policy() {
    for (source, name) in [
        ("toc\nclassdef toc\nend", "toc"),
        ("plot(1)\nclassdef plot\nend", "plot"),
        ("gcf\nclassdef gcf\nend", "gcf"),
    ] {
        let result = lower_result(source);
        let call = result
            .hir_index
            .calls
            .iter()
            .find(|call| call.name.display_name().as_deref() == Some(name))
            .expect("constructor call");
        assert!(matches!(call.kind, CallKind::Constructor(_)), "{source}");
        assert_eq!(
            call.requested_outputs,
            RequestedOutputCount::One,
            "{source}"
        );
    }

    let source = "import pkg.plot\nplot(1)\nclassdef ShadowPlot\nend";
    let ast = runmat_parser::parse(source).expect("parse imported constructor");
    let aliases = HashMap::from([("pkg.plot".to_string(), "ShadowPlot".to_string())]);
    let result = lower(
        &ast,
        &LoweringContext::empty().with_project_symbol_aliases(&aliases),
    )
    .expect("lower imported constructor");
    let call = result
        .hir_index
        .calls
        .iter()
        .find(|call| call.name.display_name().as_deref() == Some("plot"))
        .expect("imported constructor call");
    assert!(matches!(call.kind, CallKind::Constructor(_)));
    assert_eq!(call.requested_outputs, RequestedOutputCount::One);
}

#[test]
fn bare_builtin_identifier_after_external_visibility_uses_workspace_first_call() {
    let assembly = lower_semantic("run(\"setup.m\"); x = rand;");
    let expr = assembly
        .functions
        .iter()
        .flat_map(|function| function.body.statements.iter())
        .find_map(|stmt| match &stmt.kind {
            HirStmtKind::Assign(_, expr, _) => Some(expr),
            _ => None,
        })
        .expect("expected assignment after run");
    let HirExprKind::Call(call) = &expr.kind else {
        panic!("expected bare builtin identifier to become a call");
    };
    assert!(matches!(&call.callee, HirCallableRef::Builtin(id) if id.0 == "rand"));
    assert!(
        call.bare_identifier,
        "bare builtin identifier calls should retain source syntax"
    );
    assert_eq!(
        call.workspace_first_name
            .as_ref()
            .map(|name| name.0.as_str()),
        Some("rand")
    );
}

#[test]
fn current_workspace_eval_exposes_later_reads_without_exposing_evalin_base() {
    for source in [
        "eval('h = 4;'); x = h;",
        "text = evalc('h = 4;'); x = h;",
        "[first, second] = eval('h = 4; [2, 3]'); x = h;",
    ] {
        let assembly = lower_semantic(source);
        assert!(
            assembly.bindings.iter().any(|binding| {
                binding.name.0 == "h" && matches!(binding.role, BindingRole::ExternalWorkspace)
            }),
            "{source}"
        );
    }

    let ast =
        runmat_parser::parse("function x = read_local(); evalin('base', 'h = 4;'); x = h; end")
            .unwrap();
    let result = lower(&ast, &LoweringContext::empty()).unwrap();
    assert_runtime_name_lookup(&result, "h");
}

#[test]
fn shadowed_eval_does_not_expose_external_bindings() {
    let ast = runmat_parser::parse("eval = @sin; eval('h = 4;'); x = h;").unwrap();
    let result = lower(&ast, &LoweringContext::empty()).unwrap();
    assert_runtime_name_lookup(&result, "h");
}

#[test]
fn shadowed_workspace_loading_identifier_does_not_expose_external_bindings() {
    let ast = runmat_parser::parse("load = 7; load; x = missing_name;").unwrap();
    let result = lower(&ast, &LoweringContext::empty()).unwrap();
    assert_runtime_name_lookup(&result, "missing_name");
}

#[test]
fn user_function_named_workspace_loader_does_not_expose_external_bindings() {
    let ast =
        runmat_parser::parse("run(); x = missing_name; function run(); marker = 1; end").unwrap();
    let result = lower(&ast, &LoweringContext::empty()).unwrap();
    assert_runtime_name_lookup(&result, "missing_name");
}

#[test]
fn recursive_function_call_resolves_to_self_function_id() {
    let assembly = lower_semantic("function y = fact(n); y = fact(n - 1); end");
    let function_id = assembly.modules[0].top_level_functions[0];
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == function_id)
        .unwrap();

    let HirStmtKind::Assign(_, expr, _) = &function.body.statements[0].kind else {
        panic!("expected recursive assignment");
    };
    let HirExprKind::Call(call) = &expr.kind else {
        panic!("expected recursive call expression");
    };
    assert!(matches!(call.callee, HirCallableRef::Function(id) if id == function_id));
}

#[test]
fn scoped_private_function_alias_resolves_only_for_owner_scope() {
    let mut ast = runmat_parser::parse(
        r#"
        leak = helper(1);
        function y = entry(x)
            a = helper(x);
            h = @helper;
            b = h(x);
            y = a + b;
        end
        function y = helper(x)
            y = x + 1;
        end
        "#,
    )
    .unwrap();
    for stmt in &mut ast.body {
        if let runmat_parser::Stmt::Function { name, .. } = stmt {
            if name == "entry" {
                *name = "pkg.entry".to_string();
            } else if name == "helper" {
                *name = "pkg.__private__.helper".to_string();
            }
        }
    }
    let mut owners = HashMap::new();
    owners.insert("pkg.__private__.helper".to_string(), "pkg".to_string());
    let mut pkg_aliases = HashMap::new();
    pkg_aliases.insert("helper".to_string(), "pkg.__private__.helper".to_string());
    let mut aliases = HashMap::new();
    aliases.insert("pkg".to_string(), pkg_aliases);
    let result = lower(
        &ast,
        &LoweringContext::empty().with_private_functions(&owners, &aliases),
    )
    .unwrap();

    let private_function_id = result
        .assembly
        .functions
        .iter()
        .find(|function| function.name.0 == "pkg.__private__.helper")
        .map(|function| function.id)
        .expect("private helper function");
    let entry = result
        .assembly
        .functions
        .iter()
        .find(|function| function.name.0 == "pkg.entry")
        .expect("entry function");

    assert!(
        result.hir_index.calls.iter().any(|call| {
            call.name.0[0].0 == "helper"
                && matches!(call.kind, CallKind::Dynamic)
                && matches!(call.callee, HirCallableRef::Unresolved(_))
        }),
        "root scope should not resolve the package private helper"
    );
    assert!(
        result.hir_index.calls.iter().any(|call| {
            matches!(call.kind, CallKind::DirectFunction(id) if id == private_function_id)
        }),
        "owner scope should resolve direct helper calls to the package private helper"
    );

    let HirStmtKind::Assign(_, handle_expr, _) = &entry.body.statements[1].kind else {
        panic!("expected handle assignment");
    };
    assert!(
        matches!(
            &handle_expr.kind,
            HirExprKind::FunctionHandle(runmat_hir::FunctionHandleTarget::Function(id))
                if *id == private_function_id
        ),
        "owner scope should resolve @helper to the package private helper"
    );
}

#[test]
fn scoped_private_function_alias_resolves_for_class_folder_owner_scope() {
    let mut ast = runmat_parser::parse(
        r#"
        leak = helper(1);
        function y = entry(x)
            a = helper(x);
            h = @helper;
            b = h(x);
            y = a + b;
        end
        function y = helper(x)
            y = x + 1;
        end
        "#,
    )
    .unwrap();
    for stmt in &mut ast.body {
        if let runmat_parser::Stmt::Function { name, .. } = stmt {
            if name == "entry" {
                *name = "C.entry".to_string();
            } else if name == "helper" {
                *name = "C.__private__.helper".to_string();
            }
        }
    }
    let mut owners = HashMap::new();
    owners.insert("C.__private__.helper".to_string(), "C".to_string());
    let mut class_aliases = HashMap::new();
    class_aliases.insert("helper".to_string(), "C.__private__.helper".to_string());
    let mut aliases = HashMap::new();
    aliases.insert("C".to_string(), class_aliases);
    let result = lower(
        &ast,
        &LoweringContext::empty().with_private_functions(&owners, &aliases),
    )
    .unwrap();

    let private_function_id = result
        .assembly
        .functions
        .iter()
        .find(|function| function.name.0 == "C.__private__.helper")
        .map(|function| function.id)
        .expect("private helper function");
    let entry = result
        .assembly
        .functions
        .iter()
        .find(|function| function.name.0 == "C.entry")
        .expect("entry function");

    assert!(
        result.hir_index.calls.iter().any(|call| {
            call.name.0[0].0 == "helper"
                && matches!(call.kind, CallKind::Dynamic)
                && matches!(call.callee, HirCallableRef::Unresolved(_))
        }),
        "root scope should not resolve the class-folder private helper"
    );
    assert!(
        result.hir_index.calls.iter().any(|call| {
            matches!(call.kind, CallKind::DirectFunction(id) if id == private_function_id)
        }),
        "class owner scope should resolve direct helper calls to the class-folder private helper"
    );

    let HirStmtKind::Assign(_, handle_expr, _) = &entry.body.statements[1].kind else {
        panic!("expected handle assignment");
    };
    assert!(
        matches!(
            &handle_expr.kind,
            HirExprKind::FunctionHandle(runmat_hir::FunctionHandleTarget::Function(id))
                if *id == private_function_id
        ),
        "class owner scope should resolve @helper to the class-folder private helper"
    );
}

#[test]
fn nested_function_records_capture_of_parent_binding() {
    let assembly = lower_semantic(
        "function y = outer(a); acc = 0; function bump(x); acc = acc + x; end; bump(a); y = acc; end",
    );
    let outer = assembly
        .functions
        .iter()
        .find(|function| function.name.0 == "outer")
        .unwrap();
    let bump = assembly
        .functions
        .iter()
        .find(|function| function.name.0 == "bump")
        .unwrap();
    let acc = assembly
        .bindings
        .iter()
        .find(|binding| binding.name.0 == "acc")
        .unwrap();

    assert_eq!(bump.parent, Some(outer.id));
    assert!(bump
        .captures
        .iter()
        .any(|capture| capture.binding == acc.id && capture.from_function == outer.id));
}

#[test]
fn nested_same_name_function_does_not_replace_top_level_output_arity() {
    let assembly = lower_semantic(
        r#"
        function y = foo(x)
            y = x + 1;
        end

        function y = outer(x)
            function foo()
            end
            foo()
            y = x;
        end

        foo(2)
        "#,
    );
    let top_level_foo = assembly
        .functions
        .iter()
        .find(|function| function.name.0 == "foo" && function.parent.is_none())
        .unwrap();
    let outer = assembly
        .functions
        .iter()
        .find(|function| function.name.0 == "outer")
        .unwrap();
    let nested_foo = assembly
        .functions
        .iter()
        .find(|function| function.name.0 == "foo" && function.parent == Some(outer.id))
        .unwrap();

    let HirStmtKind::ExprStmt(nested_expr, false) = &outer.body.statements[0].kind else {
        panic!("expected unsuppressed nested call expression");
    };
    let HirExprKind::Call(nested_call) = &nested_expr.kind else {
        panic!("expected nested function call");
    };
    assert!(matches!(
        nested_call.callee,
        HirCallableRef::Function(id) if id == nested_foo.id
    ));
    assert_eq!(nested_call.requested_outputs, RequestedOutputCount::Zero);

    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let entry_function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();
    let HirStmtKind::ExprStmt(entry_expr, false) = &entry_function.body.statements[0].kind else {
        panic!("expected unsuppressed top-level call expression");
    };
    let HirExprKind::Call(entry_call) = &entry_expr.kind else {
        panic!("expected top-level function call");
    };
    assert!(matches!(
        entry_call.callee,
        HirCallableRef::Function(id) if id == top_level_foo.id
    ));
    assert_eq!(entry_call.requested_outputs, RequestedOutputCount::One);
}

#[test]
fn anonymous_function_lowers_to_real_function_with_capture() {
    let assembly = lower_semantic("function f = outer(a); f = @(x) x + a; end");
    let outer = assembly
        .functions
        .iter()
        .find(|function| function.name.0 == "outer")
        .unwrap();
    let anon = assembly
        .functions
        .iter()
        .find(|function| matches!(function.kind, FunctionKind::Anonymous))
        .unwrap();
    let a = assembly
        .bindings
        .iter()
        .find(|binding| binding.name.0 == "a")
        .unwrap();

    assert_eq!(anon.parent, Some(outer.id));
    assert!(anon
        .captures
        .iter()
        .any(|capture| capture.binding == a.id && capture.from_function == outer.id));
}

#[test]
fn class_method_lowers_to_function_referenced_by_class() {
    let assembly = lower_semantic(
        "classdef C\n properties\n p\n end\n methods\n function y = f(obj, x); y = x; end\n end\n end",
    );

    assert_eq!(assembly.classes.len(), 1);
    let class = &assembly.classes[0];
    assert_eq!(class.declaration.name.0[0].0, "C");
    assert_eq!(class.declaration.properties[0].name.0, "p");
    assert_eq!(class.declaration.methods.len(), 1);
    let method_function = assembly
        .functions
        .iter()
        .find(|function| function.id == class.declaration.methods[0].function)
        .unwrap();
    assert_eq!(method_function.enclosing_class, Some(class.declaration.id));
    assert!(matches!(
        method_function.kind,
        FunctionKind::ClassMethod {
            is_static: false,
            role: runmat_types::ClassMethodRole::Ordinary
        }
    ));
}

#[test]
fn class_constructor_call_is_tagged_as_constructor_call_kind() {
    let result = lower_result(
        "classdef C\n methods\n  function obj = C(x)\n   obj.x = x;\n  end\n end\nend\nv = C(3);",
    );
    let kinds = result
        .hir_index
        .calls
        .iter()
        .map(|call| {
            format!(
                "{:?}:{}",
                call.kind,
                call.name.display_name().unwrap_or_default()
            )
        })
        .collect::<Vec<_>>();
    assert!(
        result
            .hir_index
            .calls
            .iter()
            .any(|call| matches!(call.kind, CallKind::Constructor(_))),
        "expected constructor call kind, got {:?}",
        kinds
    );
}

#[test]
fn class_inheritance_links_super_class_id() {
    let assembly = lower_semantic("classdef A\nend\nclassdef B < A\nend\nx = 1;");
    let class_a = assembly
        .classes
        .iter()
        .find(|class| class.declaration.name.0[0].0 == "A")
        .expect("class A");
    let class_b = assembly
        .classes
        .iter()
        .find(|class| class.declaration.name.0[0].0 == "B")
        .expect("class B");
    assert_eq!(
        class_b.declaration.inheritance.resolved_super_class,
        Some(class_a.declaration.id)
    );
}

#[test]
fn transitive_handle_inheritance_marks_handle_kind() {
    let assembly = lower_semantic(
        "classdef A < handle\nend\nclassdef B < A\nend\nclassdef C < B\nend\nx = 1;",
    );
    let class_b = assembly
        .classes
        .iter()
        .find(|class| class.declaration.name.0[0].0 == "B")
        .expect("class B");
    let class_c = assembly
        .classes
        .iter()
        .find(|class| class.declaration.name.0[0].0 == "C")
        .expect("class C");
    assert!(matches!(
        class_b.declaration.kind,
        runmat_hir::ClassKind::Handle
    ));
    assert!(matches!(
        class_c.declaration.kind,
        runmat_hir::ClassKind::Handle
    ));
}

#[test]
fn dynamicprops_superclass_marks_handle_kind() {
    let assembly = lower_semantic("classdef DynPoint < dynamicprops\nend\nx = 1;");
    let class = assembly
        .classes
        .iter()
        .find(|class| class.declaration.name.0[0].0 == "DynPoint")
        .expect("DynPoint class");
    assert!(matches!(
        class.declaration.kind,
        runmat_hir::ClassKind::Handle
    ));
    assert_eq!(class.declaration.inheritance.resolved_super_class, None);
    assert_eq!(
        class.declaration.inheritance.builtin_super_class.as_deref(),
        Some("dynamicprops")
    );
}

#[test]
fn struct_aggregate_literal_lowers_with_field_order_and_duplicates() {
    let assembly = lower_semantic("s = struct{a = 1, a = 2, b = 3};");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .expect("entry function");

    let HirStmtKind::Assign(_, expr, _) = &function.body.statements[0].kind else {
        panic!("expected assignment");
    };
    let HirExprKind::StructLiteral(fields) = &expr.kind else {
        panic!("expected struct literal");
    };
    assert_eq!(fields.len(), 3);
    assert_eq!(fields[0].0 .0, "a");
    assert_eq!(fields[1].0 .0, "a");
    assert_eq!(fields[2].0 .0, "b");
}

#[test]
fn object_aggregate_literal_lowers_to_typed_object_literal() {
    let assembly = lower_semantic("p = ?Point{x = 1, y = 2};");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .expect("entry function");

    let HirStmtKind::Assign(_, expr, _) = &function.body.statements[0].kind else {
        panic!("expected assignment");
    };
    let HirExprKind::ObjectLiteral { class_name, fields } = &expr.kind else {
        panic!("expected object literal");
    };
    assert_eq!(
        class_name
            .0
            .iter()
            .map(|segment| segment.0.as_str())
            .collect::<Vec<_>>(),
        vec!["Point"]
    );
    assert_eq!(fields.len(), 2);
    assert_eq!(fields[0].0 .0, "x");
    assert_eq!(fields[1].0 .0, "y");
}

#[test]
fn class_attributes_lower_to_semantic_metadata() {
    let assembly = lower_semantic(
        "classdef C\n properties(Constant, Hidden, Access=private)\n p\n end\n methods(Static, Access=private, Sealed)\n function y = f(x); y = x; end\n end\n end",
    );
    let class = &assembly.classes[0];

    let prop_attrs = &class.declaration.properties[0].attributes;
    assert!(prop_attrs.is_constant);
    assert!(prop_attrs.is_hidden);
    assert!(matches!(prop_attrs.access, MemberAccess::Private));
    assert!(matches!(prop_attrs.get_access, MemberAccess::Private));
    assert!(matches!(prop_attrs.set_access, MemberAccess::Private));

    let method = &class.declaration.methods[0];
    assert!(method.is_static);
    assert!(matches!(method.attributes.access, MemberAccess::Private));
    assert!(method.attributes.is_sealed);
    let display = class.declaration.display_declaration();
    assert!(std::ptr::eq(display.name(), &class.declaration.name));
    let property = display.declared_properties().next().unwrap();
    assert!(std::ptr::eq(property.attributes(), prop_attrs));
    assert!(!property.has_public_nonhidden_get());
    assert!(property
        .declared_attributes()
        .unwrap()
        .iter()
        .any(|attr| attr.name.eq_ignore_ascii_case("Hidden")));

    let ordered = lower_semantic(
        "classdef DisplayOrder\n properties\n Zed = 3\n Alpha = 1\n end\n properties(Hidden)\n HiddenValue = 7\n end\n properties(GetAccess=private)\n Secret = 9\n end\n properties(SetAccess=private)\n ReadOnly = 5\n end\n end",
    );
    let display = ordered.classes[0].declaration.display_declaration();
    let properties = display.declared_properties();
    assert_eq!(
        properties
            .clone()
            .map(|property| property.name().0.as_str())
            .collect::<Vec<_>>(),
        ["Zed", "Alpha", "HiddenValue", "Secret", "ReadOnly"]
    );
    assert_eq!(
        properties
            .filter(|property| property.has_public_nonhidden_get())
            .map(|property| property.name().0.as_str())
            .collect::<Vec<_>>(),
        ["Zed", "Alpha", "ReadOnly"]
    );
    for (attribute, hidden) in [
        ("Hidden=false", false),
        ("~Hidden", false),
        ("Hidden=true", true),
        ("Hidden", true),
    ] {
        let assembly = lower_semantic(&format!(
            "classdef ({attribute}) LiteralVisibility\n properties({attribute})\n Value\n end\n methods({attribute})\n function out = method(obj)\n out = obj;\n end\n end\n end"
        ));
        let declaration = &assembly.classes[0].declaration;
        assert_eq!(declaration.properties[0].attributes.is_hidden, hidden);
        assert_eq!(declaration.methods[0].attributes.is_hidden, hidden);
        assert_eq!(
            declaration.display_declaration().declared_hidden(),
            Some(hidden)
        );
        assert_eq!(
            declaration
                .display_declaration()
                .declared_properties()
                .next()
                .unwrap()
                .declared_abstract(),
            Some(false)
        );
        assert_eq!(
            declaration
                .display_declaration()
                .declared_properties()
                .next()
                .unwrap()
                .has_public_nonhidden_get(),
            !hidden
        );
    }

    // Normalized declarations can retain real attributes without an original
    // authored list. Preserve those facts, while explicit literals above and
    // below take precedence over presence-only execution normalization.
    let mut normalized = class.declaration.clone();
    normalized.declared_attributes.clear();
    normalized.is_abstract = true;
    normalized.properties[0].declared_attributes.clear();
    normalized.properties[0].attributes.is_hidden = true;
    normalized.methods[0].declared_attributes.clear();
    normalized.methods[0].attributes.is_hidden = true;
    normalized.methods[0].attributes.is_abstract = true;
    assert_eq!(
        normalized.display_declaration().declared_abstract(),
        Some(true)
    );
    assert_eq!(
        normalized.properties[0]
            .display_declaration()
            .declared_hidden(),
        Some(true)
    );
    let attributes = normalized.methods[0].display_attributes();
    assert_eq!(attributes.is_hidden, Some(true));
    assert_eq!(attributes.is_abstract, Some(true));

    let explicit = lower_semantic(
        "classdef (Abstract=false) ConcreteDisplay\n methods(Abstract=false)\n function out = method(obj)\n out = obj;\n end\n end\n end",
    );
    let declaration = &explicit.classes[0].declaration;
    assert_eq!(
        declaration.display_declaration().declared_abstract(),
        Some(false)
    );
    assert_eq!(
        declaration.methods[0].display_attributes().is_abstract,
        Some(false)
    );
    let mut unresolved = declaration.clone();
    unresolved.declared_attributes[0].value = Some("logical(0)".into());
    unresolved.methods[0].declared_attributes[0].value = Some("logical(0)".into());
    assert_eq!(unresolved.display_declaration().declared_abstract(), None);
    assert_eq!(unresolved.methods[0].display_attributes().is_abstract, None);
}

#[test]
fn varargin_varargout_populate_function_abi() {
    let assembly = lower_semantic("function varargout = f(x, varargin); varargout = varargin; end");
    let function = &assembly.functions[0];

    assert_eq!(function.abi.fixed_inputs.len(), 2);
    assert_eq!(function.params, function.abi.fixed_inputs);
    assert_eq!(function.abi.varargin, Some(function.abi.fixed_inputs[1]));
    assert_eq!(function.abi.fixed_outputs.len(), 1);
    assert_eq!(function.abi.varargout, Some(function.abi.fixed_outputs[0]));
    assert_eq!(
        serde_json::to_string(&function.abi).unwrap(),
        format!(
            "{{\"fixed_inputs\":[{},{}],\"varargin\":{},\"fixed_outputs\":[{}],\"varargout\":{},\"implicit_nargin\":{},\"implicit_nargout\":{}}}",
            function.params[0].0,
            function.params[1].0,
            function.params[1].0,
            function.outputs[0].0,
            function.outputs[0].0,
            function.abi.implicit_nargin.unwrap().0,
            function.abi.implicit_nargout.unwrap().0,
        )
    );
}

#[test]
fn multi_output_assignment_records_requested_outputs_and_discard() {
    let assembly = lower_semantic("x = 1; [~, idx] = max(x);");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();

    let HirStmtKind::MultiAssign(targets, expr, _) = &function.body.statements[1].kind else {
        panic!("expected multi-assignment");
    };
    assert!(matches!(
        targets.requested_outputs,
        RequestedOutputCount::Exactly(2)
    ));
    assert!(matches!(targets.targets[0], OutputTarget::Discard));
    assert!(matches!(targets.targets[1], OutputTarget::Place(_)));
    let HirExprKind::Call(call) = &expr.kind else {
        panic!("expected call");
    };
    assert!(matches!(
        call.requested_outputs,
        RequestedOutputCount::Exactly(2)
    ));
}

#[test]
fn indexed_assignment_requests_one_rhs_function_output() {
    let result = lower_result(
        r#"
function [first, second] = pair()
  first = 7;
  second = 8;
end
A = zeros(1, 2);
A(1:2) = pair();
"#,
    );

    let pair = result
        .hir_index
        .calls
        .iter()
        .find(|call| call.name.display_name().as_deref() == Some("pair"))
        .expect("indexed assignment RHS call");
    assert_eq!(pair.requested_outputs, RequestedOutputCount::One);
}

#[test]
fn ordinary_builtin_args_do_not_infer_outputs_from_last_call_argument() {
    let result = lower_result(
        r#"
function [a,b] = pair(x)
  a = x;
  b = x + 1;
end
r = max(pair(3));
"#,
    );

    assert!(
        result.hir_index.calls.iter().any(|call| {
            call.name.0[0].0 == "pair"
                && matches!(call.requested_outputs, RequestedOutputCount::One)
        }),
        "calls: {:?}",
        result
            .hir_index
            .calls
            .iter()
            .map(|call| (call.name.display_name(), call.requested_outputs))
            .collect::<Vec<_>>()
    );
}

#[test]
fn variadic_builtin_cat_does_not_infer_outputs_from_last_call_argument() {
    let result = lower_result(
        r#"
function varargout = g()
  varargout = {1, [2,3]};
end
r = cat(g());
"#,
    );

    assert!(
        result.hir_index.calls.iter().any(|call| {
            call.name.0[0].0 == "g" && matches!(call.requested_outputs, RequestedOutputCount::One)
        }),
        "calls: {:?}",
        result
            .hir_index
            .calls
            .iter()
            .map(|call| (call.name.display_name(), call.requested_outputs))
            .collect::<Vec<_>>()
    );
}

#[test]
fn lowering_emits_only_fixed_requested_output_counts() {
    fn is_fixed(outputs: &RequestedOutputCount) -> bool {
        matches!(
            outputs,
            RequestedOutputCount::Zero
                | RequestedOutputCount::One
                | RequestedOutputCount::Exactly(_)
        )
    }

    fn walk_expr(expr: &runmat_hir::HirExpr) {
        match &expr.kind {
            HirExprKind::Call(call) => {
                assert!(
                    is_fixed(&call.requested_outputs),
                    "unexpected non-fixed requested outputs in lowered call: {:?}",
                    call.requested_outputs
                );
                for arg in &call.args {
                    walk_expr(arg);
                }
                if let HirCallableRef::DynamicExpr(callee) = &call.callee {
                    walk_expr(callee);
                }
            }
            HirExprKind::CommandCall(_) => {}
            HirExprKind::Unary(_, inner)
            | HirExprKind::Spawn(inner)
            | HirExprKind::Await(inner) => walk_expr(inner),
            HirExprKind::Binary(left, _, right)
            | HirExprKind::MemberDynamic {
                base: left,
                member: right,
                ..
            } => {
                walk_expr(left);
                walk_expr(right);
            }
            HirExprKind::Range(start, step, end) => {
                walk_expr(start);
                if let Some(step) = step {
                    walk_expr(step);
                }
                walk_expr(end);
            }
            HirExprKind::Tensor(rows) | HirExprKind::Cell(rows) => {
                for row in rows {
                    for value in row {
                        walk_expr(value);
                    }
                }
            }
            HirExprKind::StructLiteral(fields) => {
                for (_, value) in fields {
                    walk_expr(value);
                }
            }
            HirExprKind::ObjectLiteral { fields, .. } => {
                for (_, value) in fields {
                    walk_expr(value);
                }
            }
            HirExprKind::Index(base, indexing) => {
                walk_expr(base);
                for component in &indexing.components {
                    if let IndexComponent::Expr(value) | IndexComponent::Logical(value) = component
                    {
                        walk_expr(value);
                    }
                }
            }
            HirExprKind::SubscriptChain(chain) => {
                walk_expr(&chain.root);
                for step in &chain.steps {
                    match step {
                        runmat_hir::HirSubscriptStep::Index(indexing) => {
                            for component in &indexing.components {
                                if let IndexComponent::Expr(value)
                                | IndexComponent::Logical(value) = component
                                {
                                    walk_expr(value);
                                }
                            }
                        }
                        runmat_hir::HirSubscriptStep::DottedInvoke { arguments, .. } => {
                            for argument in arguments {
                                if let runmat_hir::HirDottedInvokeArgument::Value(value) = argument
                                {
                                    walk_expr(value);
                                }
                            }
                        }
                        runmat_hir::HirSubscriptStep::DynamicMember(member) => walk_expr(member),
                        runmat_hir::HirSubscriptStep::Member(_) => {}
                    }
                }
            }
            HirExprKind::Member { base, .. } => walk_expr(base),
            HirExprKind::FunctionHandle(_)
            | HirExprKind::AnonymousFunction(_)
            | HirExprKind::WorkspaceFirstStaticProperty { .. }
            | HirExprKind::MetaClass(_)
            | HirExprKind::Number(_)
            | HirExprKind::ImaginaryNumber(_)
            | HirExprKind::IntegerLiteral(_)
            | HirExprKind::String(_)
            | HirExprKind::Constant(_)
            | HirExprKind::Binding(_)
            | HirExprKind::Colon
            | HirExprKind::End => {}
        }
    }

    fn walk_place(place: &HirPlace) {
        match place {
            HirPlace::Binding(_) => {}
            HirPlace::Member(base, _) => walk_expr(base),
            HirPlace::MemberDynamic(base, member) => {
                walk_expr(base);
                walk_expr(member);
            }
            HirPlace::Index(base, indexing) | HirPlace::IndexCell(base, indexing) => {
                walk_expr(base);
                for component in &indexing.components {
                    if let IndexComponent::Expr(value) | IndexComponent::Logical(value) = component
                    {
                        walk_expr(value);
                    }
                }
            }
        }
    }

    fn walk_stmt(stmt: &runmat_hir::HirStmt) {
        match &stmt.kind {
            HirStmtKind::ExprStmt(expr, _) => walk_expr(expr),
            HirStmtKind::Assign(place, value, _) => {
                walk_place(place);
                walk_expr(value);
            }
            HirStmtKind::MultiAssign(targets, value, _) => {
                for target in &targets.targets {
                    if let OutputTarget::Place(place) = target {
                        walk_place(place);
                    }
                }
                walk_expr(value);
            }
            HirStmtKind::SequenceAssign { target, value, .. } => {
                match target {
                    runmat_hir::HirSequenceTarget::Member { base, .. } => walk_expr(base),
                    runmat_hir::HirSequenceTarget::DynamicMember { base, member } => {
                        walk_expr(base);
                        walk_expr(member);
                    }
                    runmat_hir::HirSequenceTarget::CellContents { base, indexing } => {
                        walk_expr(base);
                        for component in &indexing.components {
                            if let IndexComponent::Expr(value) | IndexComponent::Logical(value) =
                                component
                            {
                                walk_expr(value);
                            }
                        }
                    }
                }
                walk_expr(value);
            }
            HirStmtKind::If {
                cond,
                then_body,
                elseif_blocks,
                else_body,
            } => {
                walk_expr(cond);
                for stmt in &then_body.statements {
                    walk_stmt(stmt);
                }
                for (cond, block) in elseif_blocks {
                    walk_expr(cond);
                    for stmt in &block.statements {
                        walk_stmt(stmt);
                    }
                }
                if let Some(block) = else_body {
                    for stmt in &block.statements {
                        walk_stmt(stmt);
                    }
                }
            }
            HirStmtKind::While { cond, body } => {
                walk_expr(cond);
                for stmt in &body.statements {
                    walk_stmt(stmt);
                }
            }
            HirStmtKind::For { range, body, .. } => {
                walk_expr(range);
                for stmt in &body.statements {
                    walk_stmt(stmt);
                }
            }
            HirStmtKind::ParFor {
                range,
                maximum_workers,
                body,
                ..
            } => {
                walk_expr(range);
                if let Some(workers) = maximum_workers {
                    walk_expr(workers);
                }
                for stmt in &body.statements {
                    walk_stmt(stmt);
                }
            }
            HirStmtKind::Spmd { header, body, .. } => {
                match header {
                    runmat_hir::parallel::SpmdHeader::Default => {}
                    runmat_hir::parallel::SpmdHeader::One(value) => walk_expr(value),
                    runmat_hir::parallel::SpmdHeader::Two(first, second) => {
                        walk_expr(first);
                        walk_expr(second);
                    }
                    runmat_hir::parallel::SpmdHeader::Three(first, second, third) => {
                        walk_expr(first);
                        walk_expr(second);
                        walk_expr(third);
                    }
                }
                for stmt in &body.statements {
                    walk_stmt(stmt);
                }
            }
            HirStmtKind::Switch {
                expr,
                cases,
                otherwise,
            } => {
                walk_expr(expr);
                for (case_expr, block) in cases {
                    walk_expr(case_expr);
                    for stmt in &block.statements {
                        walk_stmt(stmt);
                    }
                }
                if let Some(block) = otherwise {
                    for stmt in &block.statements {
                        walk_stmt(stmt);
                    }
                }
            }
            HirStmtKind::TryCatch {
                try_body,
                catch_body,
                ..
            } => {
                for stmt in &try_body.statements {
                    walk_stmt(stmt);
                }
                for stmt in &catch_body.statements {
                    walk_stmt(stmt);
                }
            }
            HirStmtKind::Global(_)
            | HirStmtKind::Persistent(_)
            | HirStmtKind::Break
            | HirStmtKind::Continue
            | HirStmtKind::Return
            | HirStmtKind::Import(_) => {}
        }
    }

    let assembly = lower_semantic(
        r#"
x = 1;
[~, idx] = max(x);
y = feval(@sin, x);
obj = 1;
z = obj.method(x);
function [a,b] = f(v)
  a = v;
  b = v + 1;
end
function y = g(h)
  y = h(1);
end
"#,
    );
    for function in &assembly.functions {
        for stmt in &function.body.statements {
            walk_stmt(stmt);
        }
    }
}

#[test]
fn global_and_persistent_declarations_set_binding_storage() {
    let assembly = lower_semantic("global g; persistent p; g = 1; p = 2;");

    let global = assembly
        .bindings
        .iter()
        .find(|binding| binding.name.0 == "g")
        .unwrap();
    let persistent = assembly
        .bindings
        .iter()
        .find(|binding| binding.name.0 == "p")
        .unwrap();

    assert!(matches!(global.storage, BindingStorage::Global));
    assert!(matches!(persistent.storage, BindingStorage::Persistent));
}

#[test]
fn command_syntax_lowers_to_semantic_command_call() {
    let assembly = lower_semantic("disp hello");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();

    let HirStmtKind::ExprStmt(expr, _) = &function.body.statements[0].kind else {
        panic!("expected expression statement");
    };
    let HirExprKind::CommandCall(call) = &expr.kind else {
        panic!("expected semantic command call");
    };
    match &call.command {
        HirCallableRef::Builtin(id) => assert_eq!(id.0, "disp"),
        HirCallableRef::Unresolved(name) => assert_eq!(name.0[0].0, "disp"),
        other => panic!("unexpected command callee: {other:?}"),
    }
    assert!(matches!(call.args[0], CommandArgument::Word(ref word) if word.0 == "hello"));
}

#[test]
fn brace_index_in_call_argument_records_expansion_context() {
    let assembly = lower_semantic("function y = f(varargin); y = g(varargin{:}); end");
    let function = &assembly.functions[0];
    let HirStmtKind::Assign(_, expr, _) = &function.body.statements[0].kind else {
        panic!("expected assignment");
    };
    let HirExprKind::Call(call) = &expr.kind else {
        panic!("expected call");
    };
    let HirExprKind::Index(_, indexing) = &call.args[0].kind else {
        panic!("expected brace index argument");
    };

    assert!(matches!(indexing.kind, IndexKind::Brace));
    assert!(matches!(
        indexing.result_context,
        IndexResultContext::FunctionArgumentExpansion
    ));
}

#[test]
fn brace_index_expression_records_comma_list_read_context() {
    let assembly = lower_semantic("C = {1}; x = C{:};");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();
    let HirStmtKind::MultiAssign(targets, expr, _) = &function.body.statements[1].kind else {
        panic!("expected a single output from the brace expression");
    };
    assert_eq!(targets.requested_outputs, RequestedOutputCount::Exactly(1));
    assert!(matches!(
        targets.targets.as_slice(),
        [OutputTarget::Place(HirPlace::Binding(_))]
    ));
    let HirExprKind::Index(_, indexing) = &expr.kind else {
        panic!("expected brace index expression");
    };

    assert!(matches!(indexing.kind, IndexKind::Brace));
    assert!(matches!(
        indexing.result_context,
        IndexResultContext::ReadCommaList
    ));
}

#[test]
fn binding_call_with_expansion_retains_receiver_selected_subscript() {
    let assembly = lower_semantic("h = @sin; C = {0}; y = h(C{:});");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();
    let HirStmtKind::Assign(_, expr, _) = &function.body.statements[2].kind else {
        panic!("expected assignment");
    };
    let HirExprKind::SubscriptChain(chain) = &expr.kind else {
        panic!("expected receiver-selected subscript expression");
    };
    assert!(matches!(&chain.root.kind, HirExprKind::Binding(_)));
    assert_eq!(chain.steps.len(), 1);
    let runmat_hir::HirSubscriptStep::Index(indexing) = &chain.steps[0] else {
        panic!("expected parentheses application");
    };
    assert!(matches!(indexing.kind, IndexKind::Paren));
    let IndexComponent::Expr(argument) = &indexing.components[0] else {
        panic!("expected brace-index expansion argument");
    };
    let HirExprKind::Index(_, expansion) = &argument.kind else {
        panic!("expected brace-index expansion argument");
    };
    assert!(matches!(expansion.kind, IndexKind::Brace));
    assert!(matches!(
        expansion.result_context,
        IndexResultContext::FunctionArgumentExpansion
    ));
    #[derive(Debug)]
    enum MemberForm {
        Plain,
        Dynamic,
        Indexed,
        Chain,
    }
    for (source, form) in [
        ("A=1; S=1; y=A(S.idx);", MemberForm::Plain),
        ("A=1; S=1; y=(A+0)(S.idx);", MemberForm::Plain),
        ("A=1; S=1; name='idx'; y=A(S.(name));", MemberForm::Dynamic),
        ("A=1; S=1; y=A(S(1:2).idx);", MemberForm::Indexed),
        ("A=1; S=1; y=A((S+0)(1:2).idx);", MemberForm::Chain),
    ] {
        let assembly = lower_semantic(source);
        let entry = assembly.modules[0].synthetic_entry_function.unwrap();
        let function = assembly
            .functions
            .iter()
            .find(|function| function.id == entry)
            .unwrap();
        let HirStmtKind::Assign(_, expression, _) = &function.body.statements.last().unwrap().kind
        else {
            panic!("expected assignment")
        };
        let HirExprKind::SubscriptChain(chain) = &expression.kind else {
            panic!("expected receiver-selected parentheses for {form:?}")
        };
        let [runmat_hir::HirSubscriptStep::Index(indexing)] = chain.steps.as_slice() else {
            panic!("expected one parentheses step")
        };
        let [IndexComponent::Expr(argument)] = indexing.components.as_slice() else {
            panic!("expected one expanding argument")
        };
        assert!(argument.expands_call_argument_sequence());
        let assert_range_index = |indexing: &IndexingSemantics| {
            assert_eq!(indexing.kind, IndexKind::Paren);
            assert_eq!(indexing.result_context, IndexResultContext::ReadSingle);
            let [IndexComponent::Expr(range)] = indexing.components.as_slice() else {
                panic!("expected one range selector for {source}");
            };
            let HirExprKind::Range(start, None, end) = &range.kind else {
                panic!("expected the original unit-step range for {source}");
            };
            assert!(matches!(&start.kind, HirExprKind::Number(value) if value == "1"));
            assert!(matches!(&end.kind, HirExprKind::Number(value) if value == "2"));
        };
        match (&form, &argument.kind) {
            (
                MemberForm::Plain,
                HirExprKind::Member {
                    base,
                    member,
                    sequence_use,
                },
            ) => {
                assert!(matches!(base.kind, HirExprKind::Binding(_)));
                assert_eq!(member.0, "idx");
                assert_eq!(*sequence_use, runmat_types::SequenceUse::ExpandAll);
            }
            (
                MemberForm::Dynamic,
                HirExprKind::MemberDynamic {
                    base,
                    member,
                    sequence_use,
                },
            ) => {
                assert!(matches!(base.kind, HirExprKind::Binding(_)));
                assert!(matches!(member.kind, HirExprKind::Binding(_)));
                assert_eq!(*sequence_use, runmat_types::SequenceUse::ExpandAll);
            }
            (
                MemberForm::Indexed,
                HirExprKind::Member {
                    base,
                    member,
                    sequence_use,
                },
            ) => {
                assert_eq!(member.0, "idx");
                assert_eq!(*sequence_use, runmat_types::SequenceUse::ExpandAll);
                let HirExprKind::Index(receiver, indexing) = &base.kind else {
                    panic!("expected indexed member receiver for {source}");
                };
                assert!(matches!(receiver.kind, HirExprKind::Binding(_)));
                assert_range_index(indexing);
            }
            (MemberForm::Chain, HirExprKind::SubscriptChain(chain)) => {
                let [runmat_hir::HirSubscriptStep::Index(indexing), runmat_hir::HirSubscriptStep::Member(member)] =
                    chain.steps.as_slice()
                else {
                    panic!("expected ordered index/member chain for {source}");
                };
                assert_range_index(indexing);
                assert_eq!(member.0, "idx");
                assert_eq!(chain.sequence_use, runmat_types::SequenceUse::ExpandAll);
            }
            _ => panic!(
                "unexpected {form:?} expansion for {source}: {:#?}",
                argument.kind
            ),
        }
        let mut scalar = argument.clone();
        match &mut scalar.kind {
            HirExprKind::Member { sequence_use, .. }
            | HirExprKind::MemberDynamic { sequence_use, .. } => {
                *sequence_use = runmat_types::SequenceUse::RequireSingle
            }
            HirExprKind::SubscriptChain(chain) => {
                chain.sequence_use = runmat_types::SequenceUse::RequireSingle
            }
            _ => unreachable!("fixture is a member CSL form"),
        }
        assert!(
            !scalar.expands_call_argument_sequence(),
            "ordinary value context is not a CSL expansion"
        );
    }
}

#[test]
fn binding_parens_with_multi_output_keep_receiver_selected_index_or_call() {
    let assembly = lower_semantic("h = @sin; [a, b] = h(1); A = [29, 30]; [c, d] = A(2);");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();
    for statement in [&function.body.statements[1], &function.body.statements[3]] {
        let HirStmtKind::MultiAssign(targets, expr, _) = &statement.kind else {
            panic!("expected multi-assign");
        };
        let HirExprKind::SubscriptChain(chain) = &expr.kind else {
            panic!("bound parentheses must retain receiver-selected indexing or invocation");
        };
        assert_eq!(targets.targets.len(), 2);
        assert!(matches!(&chain.root.kind, HirExprKind::Binding(_)));
        assert_eq!(
            chain.sequence_use,
            runmat_types::SequenceUse::SelectPrefix { count: 2 }
        );
        assert_eq!(
            chain.context,
            runmat_types::ObjectIndexingContext::Expression
        );
        assert!(matches!(
            chain.steps.as_slice(),
            [runmat_hir::HirSubscriptStep::Index(IndexingSemantics {
                kind: IndexKind::Paren,
                result_context: IndexResultContext::ReadSingle,
                ..
            })]
        ));
    }
}

#[test]
fn expr_stmt_output_policy_controls_binding_call_lowering_shape() {
    let assembly = lower_semantic("h = @sin; h(1)\nh(1);");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();

    // A call statement through a variable runs at nargout = 0 whether
    // displayed or suppressed: both forms are the same statement subscript
    // chain, which the executor invokes (a callable) or indexes (a value).
    for (index, suppressed) in [(1, false), (2, true)] {
        let HirStmtKind::ExprStmt(expr, flag) = &function.body.statements[index].kind else {
            panic!("expected expression statement");
        };
        assert_eq!(*flag, suppressed);
        let HirExprKind::SubscriptChain(chain) = &expr.kind else {
            panic!("bound parentheses must retain the actual receiver route");
        };
        assert!(matches!(&chain.root.kind, HirExprKind::Binding(_)));
        assert_eq!(chain.sequence_use, runmat_types::SequenceUse::RequireSingle);
        assert_eq!(
            chain.context,
            runmat_types::ObjectIndexingContext::Statement
        );
    }
}

#[test]
fn await_and_spawn_lower_to_explicit_semantic_forms() {
    let assembly = lower_semantic("f = fetch(); t = spawn(f); y = await(t);");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();

    let HirStmtKind::Assign(_, spawn_expr, _) = &function.body.statements[1].kind else {
        panic!("expected spawn assignment");
    };
    assert!(matches!(spawn_expr.kind, HirExprKind::Spawn(_)));

    let HirStmtKind::Assign(_, await_expr, _) = &function.body.statements[2].kind else {
        panic!("expected await assignment");
    };
    assert!(matches!(await_expr.kind, HirExprKind::Await(_)));
}

#[test]
fn await_requires_async_function_or_top_level_script() {
    let ast = runmat_parser::parse("function y = f(t); y = await(t); end").unwrap();
    let err = lower(&ast, &LoweringContext::empty()).unwrap_err();
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:AwaitContextInvalid")
    );

    let assembly = lower_semantic("async function y = f(t); y = await(t); end");
    let function = &assembly.functions[0];
    let HirStmtKind::Assign(_, await_expr, _) = &function.body.statements[0].kind else {
        panic!("expected await assignment");
    };
    assert!(matches!(await_expr.kind, HirExprKind::Await(_)));
}

#[test]
fn lowering_policy_can_disable_top_level_await() {
    let ast = runmat_parser::parse("y = await(1);").unwrap();
    let err = lower(
        &ast,
        &LoweringContext::empty().with_top_level_await_enabled(false),
    )
    .unwrap_err();
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:AwaitContextInvalid")
    );

    let ast = runmat_parser::parse("x = 1;").unwrap();
    let result = lower(
        &ast,
        &LoweringContext::empty().with_top_level_await_enabled(false),
    )
    .expect("lowering should still succeed");
    assert!(
        !result.assembly.entrypoints[0].policy.top_level_await,
        "entrypoint policy should reflect top-level await host policy"
    );
}

#[test]
fn strict_mode_disables_runmat_extension_calls() {
    let ast = runmat_parser::parse("t = spawn(f());").unwrap();
    let err = lower(
        &ast,
        &LoweringContext::empty().with_runmat_extensions_enabled(false),
    )
    .unwrap_err();
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:SpawnExtensionDisabled")
    );

    let ast = runmat_parser::parse("y = await(1);").unwrap();
    let err = lower(
        &ast,
        &LoweringContext::empty().with_runmat_extensions_enabled(false),
    )
    .unwrap_err();
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:AwaitExtensionDisabled")
    );
}

#[test]
fn unresolved_bare_name_lowers_to_a_run_time_name_lookup() {
    let ast = runmat_parser::parse("y = x + 1;").unwrap();
    let result = lower(&ast, &LoweringContext::empty()).unwrap();
    assert_runtime_name_lookup(&result, "x");
}

#[test]
fn tensor_literal_preserves_syntactic_rows_for_realized_shape_validation() {
    let assembly = lower_semantic("x = [1 2; 3];");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();
    let HirStmtKind::Assign(_, value, _) = &function.body.statements[0].kind else {
        panic!("expected tensor assignment");
    };
    let HirExprKind::Tensor(rows) = &value.kind else {
        panic!("expected tensor literal");
    };
    assert_eq!(rows.iter().map(Vec::len).collect::<Vec<_>>(), vec![2, 1]);
}

#[test]
fn cell_literal_preserves_syntactic_rows_for_realized_shape_validation() {
    let assembly = lower_semantic("x = {1, 2; 3};");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();
    let HirStmtKind::Assign(_, value, _) = &function.body.statements[0].kind else {
        panic!("expected cell assignment");
    };
    let HirExprKind::Cell(rows) = &value.kind else {
        panic!("expected cell literal");
    };
    assert_eq!(rows.iter().map(Vec::len).collect::<Vec<_>>(), vec![2, 1]);
}

#[test]
fn spawn_rejects_anonymous_function_with_lexical_capture() {
    let ast = runmat_parser::parse("function y = f(x); y = spawn(@() x); end").unwrap();
    let err = lower(&ast, &LoweringContext::empty()).unwrap_err();
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:SpawnLexicalCaptureUnsupported")
    );
}

#[test]
fn index_records_bindings_functions_imports_and_calls() {
    let result = lower_result("import pkg.*; x = f(1); function y = f(a); y = a; end");
    let function_id = result.assembly.modules[0].top_level_functions[0];

    assert!(result
        .hir_index
        .imports
        .iter()
        .any(|import| import.import.path.0[0].0 == "pkg" && import.import.wildcard));
    assert!(result
        .hir_index
        .bindings
        .iter()
        .any(|binding| binding.name.0 == "x"));
    assert!(result
        .hir_index
        .functions
        .iter()
        .any(|function| function.name.0 == "f" && function.function == function_id));
    assert!(result.hir_index.calls.iter().any(|call| {
        matches!(call.kind, CallKind::DirectFunction(id) if id == function_id)
            && matches!(call.requested_outputs, RequestedOutputCount::One)
    }));
}

#[test]
fn index_records_unresolved_calls_explicitly() {
    let result = lower_result("x = definitely_missing(1);");

    assert!(result.hir_index.calls.iter().any(|call| {
        call.name.0[0].0 == "definitely_missing"
            && matches!(call.callee, HirCallableRef::Unresolved(_))
            && matches!(call.kind, CallKind::Dynamic)
    }));
}

#[test]
fn indexed_assignment_to_undefined_root_records_creation_policy() {
    let result = lower_result("x(3) = 10;");
    let mutation = result
        .hir_index
        .mutations
        .iter()
        .find(|mutation| matches!(mutation.place, HirPlace::Index(_, _)))
        .unwrap();

    assert!(matches!(mutation.kind, PlaceMutationKind::IndexedAssign));
    assert!(matches!(
        mutation.creation_policy,
        AssignmentCreationPolicy::CreateArrayByIndex
    ));
    let HirPlace::Index(base, indexing) = &mutation.place else {
        panic!("expected indexed place");
    };
    assert!(matches!(base.kind, HirExprKind::Binding(_)));
    assert!(matches!(
        indexing.result_context,
        IndexResultContext::AssignmentTarget
    ));
}

#[test]
fn assignment_indexing_preserves_colon_and_end_components() {
    let result = lower_result("A(:, end) = 0;");
    let mutation = result
        .hir_index
        .mutations
        .iter()
        .find(|mutation| matches!(mutation.place, HirPlace::Index(_, _)))
        .unwrap();

    let HirPlace::Index(_, indexing) = &mutation.place else {
        panic!("expected indexed place");
    };
    assert!(matches!(indexing.components[0], IndexComponent::Colon));
    assert!(matches!(indexing.components[1], IndexComponent::End { .. }));
}

#[test]
fn empty_array_index_assignment_records_deletion_target() {
    let result = lower_result("A(2) = [];");
    let mutation = result
        .hir_index
        .mutations
        .iter()
        .find(|mutation| matches!(mutation.place, HirPlace::Index(_, _)))
        .unwrap();

    assert!(matches!(mutation.kind, PlaceMutationKind::Delete));
    assert!(matches!(
        mutation.creation_policy,
        AssignmentCreationPolicy::ExistingOnly
    ));
    let HirPlace::Index(_, indexing) = &mutation.place else {
        panic!("expected indexed place");
    };
    assert!(matches!(
        indexing.result_context,
        IndexResultContext::DeletionTarget
    ));
}

#[test]
fn empty_array_indexed_member_assignment_records_deletion_target() {
    let result = lower_result("s.a = {1, 2, 3}; s.a(2) = [];");
    let mutation = result
        .hir_index
        .mutations
        .iter()
        .find(|mutation| {
            matches!(mutation.kind, PlaceMutationKind::Delete)
                && matches!(mutation.place, HirPlace::Index(_, _))
        })
        .expect("expected indexed delete mutation");

    assert!(matches!(mutation.kind, PlaceMutationKind::Delete));
    assert!(matches!(
        mutation.creation_policy,
        AssignmentCreationPolicy::ExistingOnly
    ));
    let HirPlace::Index(base, indexing) = &mutation.place else {
        panic!("expected indexed place");
    };
    assert!(matches!(&base.kind, HirExprKind::Member { .. }));
    assert!(matches!(
        indexing.result_context,
        IndexResultContext::DeletionTarget
    ));
}

#[test]
fn empty_array_indexed_cell_content_assignment_records_deletion_target() {
    let result = lower_result("c = {{1, 2, 3}}; c{1}(2) = [];");
    let mutation = result
        .hir_index
        .mutations
        .iter()
        .find(|mutation| {
            matches!(mutation.kind, PlaceMutationKind::Delete)
                && matches!(mutation.place, HirPlace::Index(_, _))
        })
        .expect("expected indexed delete mutation");

    assert!(matches!(mutation.kind, PlaceMutationKind::Delete));
    assert!(matches!(
        mutation.creation_policy,
        AssignmentCreationPolicy::ExistingOnly
    ));
    let HirPlace::Index(base, indexing) = &mutation.place else {
        panic!("expected indexed place");
    };
    assert!(matches!(
        &base.kind,
        HirExprKind::Index(
            _,
            IndexingSemantics {
                kind: IndexKind::Brace,
                ..
            }
        )
    ));
    assert!(matches!(
        indexing.result_context,
        IndexResultContext::DeletionTarget
    ));
}

#[test]
fn empty_array_indexed_dynamic_member_assignment_records_deletion_target() {
    let result = lower_result("s.a = {1, 2, 3}; f = 'a'; s.(f)(2) = [];");
    let mutation = result
        .hir_index
        .mutations
        .iter()
        .find(|mutation| {
            matches!(mutation.kind, PlaceMutationKind::Delete)
                && matches!(mutation.place, HirPlace::Index(_, _))
        })
        .expect("expected indexed delete mutation");

    assert!(matches!(mutation.kind, PlaceMutationKind::Delete));
    assert!(matches!(
        mutation.creation_policy,
        AssignmentCreationPolicy::ExistingOnly
    ));
    let HirPlace::Index(base, indexing) = &mutation.place else {
        panic!("expected indexed place");
    };
    assert!(matches!(&base.kind, HirExprKind::MemberDynamic { .. }));
    assert!(matches!(
        indexing.result_context,
        IndexResultContext::DeletionTarget
    ));
}

#[test]
fn empty_array_member_assignment_is_not_marked_as_delete() {
    let result = lower_result("s = struct('x', {1, 2}); s(2).x = [];");
    let mutation = result
        .hir_index
        .mutations
        .iter()
        .find(|mutation| matches!(mutation.place, HirPlace::Member(_, _)))
        .expect("expected member mutation");

    assert!(matches!(mutation.kind, PlaceMutationKind::MemberAssign));
    assert!(matches!(
        mutation.creation_policy,
        AssignmentCreationPolicy::CreateStructFieldPath
    ));
    let HirPlace::Member(base, _) = &mutation.place else {
        panic!("expected member place");
    };
    let HirExprKind::Index(_, indexing) = &base.kind else {
        panic!("expected indexed member base");
    };
    assert!(matches!(
        indexing.result_context,
        IndexResultContext::AssignmentTarget
    ));
}

#[test]
fn empty_array_cell_content_assignment_is_not_marked_as_delete() {
    let result = lower_result("c = {1}; c{1} = [];");
    let mutation = result
        .hir_index
        .mutations
        .iter()
        .find(|mutation| matches!(mutation.place, HirPlace::IndexCell(_, _)))
        .expect("expected cell content mutation");

    assert!(matches!(mutation.kind, PlaceMutationKind::CellAssign));
    assert!(matches!(
        mutation.creation_policy,
        AssignmentCreationPolicy::CreateArrayByIndex
    ));
    let HirPlace::IndexCell(_, indexing) = &mutation.place else {
        panic!("expected cell content place");
    };
    assert!(matches!(
        indexing.result_context,
        IndexResultContext::AssignmentTarget
    ));
}

#[test]
fn struct_field_path_assignment_records_member_creation_policy() {
    let result = lower_result("s.a.b = 1;");
    let mutation = result
        .hir_index
        .mutations
        .iter()
        .find(|mutation| matches!(mutation.place, HirPlace::Member(_, _)))
        .unwrap();

    assert!(matches!(mutation.kind, PlaceMutationKind::MemberAssign));
    assert!(matches!(
        mutation.creation_policy,
        AssignmentCreationPolicy::CreateStructFieldPath
    ));
}

#[test]
fn member_assignment_indexed_base_uses_assignment_target_context() {
    let result = lower_result("s = struct('x', {1, 2}); s(2).x = 9;");
    let mutation = result
        .hir_index
        .mutations
        .iter()
        .find(|mutation| matches!(mutation.place, HirPlace::Member(_, _)))
        .expect("expected member mutation");

    let HirPlace::Member(base, _) = &mutation.place else {
        panic!("expected member place");
    };
    let HirExprKind::Index(_, indexing) = &base.kind else {
        panic!("expected indexed assignment base");
    };
    assert!(matches!(
        indexing.result_context,
        IndexResultContext::AssignmentTarget
    ));
}

#[test]
fn dynamic_member_assignment_indexed_base_uses_assignment_target_context() {
    let result = lower_result("s = struct('x', {1, 2}); f = 'x'; s(2).(f) = 9;");
    let mutation = result
        .hir_index
        .mutations
        .iter()
        .find(|mutation| matches!(mutation.place, HirPlace::MemberDynamic(_, _)))
        .expect("expected dynamic member mutation");

    let HirPlace::MemberDynamic(base, _) = &mutation.place else {
        panic!("expected dynamic member place");
    };
    let HirExprKind::Index(_, indexing) = &base.kind else {
        panic!("expected indexed assignment base");
    };
    assert!(matches!(
        indexing.result_context,
        IndexResultContext::AssignmentTarget
    ));
}

#[test]
fn dynamic_member_assignment_cell_indexed_base_uses_assignment_target_context() {
    let result = lower_result("c = {struct('x', 1)}; f = 'x'; c{1}.(f) = 9;");
    let mutation = result
        .hir_index
        .mutations
        .iter()
        .find(|mutation| matches!(mutation.place, HirPlace::MemberDynamic(_, _)))
        .expect("expected dynamic member mutation");

    let HirPlace::MemberDynamic(base, _) = &mutation.place else {
        panic!("expected dynamic member place");
    };
    let HirExprKind::Index(_, indexing) = &base.kind else {
        panic!("expected indexed assignment base");
    };
    assert!(matches!(indexing.kind, IndexKind::Brace));
    assert!(matches!(
        indexing.result_context,
        IndexResultContext::AssignmentTarget
    ));
}

#[test]
fn dynamic_member_expression_lowers_to_member_dynamic_expr() {
    let assembly = lower_semantic("s = struct('x', 1); f = 'x'; y = s.(f);");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();
    let stmt = function
        .body
        .statements
        .iter()
        .rev()
        .find(|stmt| matches!(stmt.kind, HirStmtKind::Assign(_, _, _)))
        .expect("expected assignment statement");

    let HirStmtKind::Assign(_, value, _) = &stmt.kind else {
        panic!("expected assignment statement");
    };
    assert!(matches!(value.kind, HirExprKind::MemberDynamic { .. }));
}

#[test]
fn indexed_dynamic_member_expression_lowers_to_indexcell_over_member_dynamic_expr() {
    let assembly = lower_semantic("s = struct('x', {1, 2, 3}); f = 'x'; y = s.(f){2};");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();
    let HirStmtKind::MultiAssign(targets, value, _) = &function.body.statements[2].kind else {
        panic!("expected a single output from the brace expression");
    };
    assert_eq!(targets.requested_outputs, RequestedOutputCount::Exactly(1));
    assert!(matches!(
        targets.targets.as_slice(),
        [OutputTarget::Place(HirPlace::Binding(_))]
    ));
    let HirExprKind::SubscriptChain(chain) = &value.kind else {
        panic!("expected a typed subscript chain");
    };
    assert_eq!(chain.steps.len(), 2);
    assert!(matches!(
        chain.steps.as_slice(),
        [
            runmat_hir::HirSubscriptStep::DynamicMember(_),
            runmat_hir::HirSubscriptStep::Index(indexing)
        ] if matches!(indexing.kind, IndexKind::Brace)
    ));
}

#[test]
fn subscript_chain_preserves_call_result_root_and_ordered_suffix() {
    let assembly = lower_semantic("y = makeObj().a(i).b;");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();
    let HirStmtKind::Assign(_, value, _) = &function.body.statements[0].kind else {
        panic!("expected assignment");
    };
    let HirExprKind::SubscriptChain(chain) = &value.kind else {
        panic!("expected a typed subscript chain");
    };
    assert!(matches!(chain.root.kind, HirExprKind::Call(_)));
    assert!(matches!(
        chain.steps.as_slice(),
        [
            runmat_hir::HirSubscriptStep::DottedInvoke { member: first, .. },
            runmat_hir::HirSubscriptStep::Member(last)
        ] if first.0 == "a" && last.0 == "b"
    ));
    assert_eq!(
        chain.context,
        runmat_types::ObjectIndexingContext::Expression
    );
}

#[test]
fn instance_method_syntax_remains_in_root_overload_path() {
    let assembly = lower_semantic("obj = 1; arg = 2; i = 1; y = obj.method(arg).field(i);");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();
    let HirStmtKind::Assign(_, value, _) = &function.body.statements[3].kind else {
        panic!("expected assignment");
    };
    let HirExprKind::SubscriptChain(chain) = &value.kind else {
        panic!("expected a typed subscript chain");
    };
    assert!(matches!(chain.root.kind, HirExprKind::Binding(_)));
    assert!(matches!(
        chain.steps.as_slice(),
        [
            runmat_hir::HirSubscriptStep::DottedInvoke { member: method, .. },
            runmat_hir::HirSubscriptStep::DottedInvoke { member: field, .. }
        ] if method.0 == "method" && field.0 == "field"
    ));
}

#[test]
fn static_class_call_is_a_true_subscript_chain_boundary() {
    let ast = runmat_parser::parse("i = 1; y = C.make().field(i);").unwrap();
    let mut project_symbols = std::collections::HashSet::new();
    project_symbols.insert("C.make".to_string());
    let context = LoweringContext::empty().with_known_project_symbols(&project_symbols);
    let assembly = lower(&ast, &context).unwrap().assembly;
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();
    let HirStmtKind::Assign(_, value, _) = &function.body.statements[1].kind else {
        panic!("expected assignment");
    };
    let HirExprKind::SubscriptChain(chain) = &value.kind else {
        panic!("expected a typed subscript chain");
    };
    assert!(matches!(chain.root.kind, HirExprKind::Call(_)));
    assert!(matches!(
        chain.steps.as_slice(),
        [runmat_hir::HirSubscriptStep::DottedInvoke { member: field, .. }]
            if field.0 == "field"
    ));
}

#[test]
fn external_workspace_object_dotted_call_is_not_misclassified_as_static() {
    let ast = runmat_parser::parse("y = obj.method(1).field;").unwrap();
    let variables = HashMap::from([("obj".to_string(), 0)]);
    let context = LoweringContext::new(&variables);
    let assembly = lower(&ast, &context).unwrap().assembly;
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();
    let HirStmtKind::Assign(_, value, _) = &function.body.statements[0].kind else {
        panic!("expected assignment");
    };
    let HirExprKind::SubscriptChain(chain) = &value.kind else {
        panic!("expected workspace object path");
    };
    assert!(matches!(chain.root.kind, HirExprKind::Binding(_)));
    assert!(matches!(
        chain.steps.as_slice(),
        [
            runmat_hir::HirSubscriptStep::DottedInvoke { member: method, .. },
            runmat_hir::HirSubscriptStep::Member(field)
        ] if method.0 == "method" && field.0 == "field"
    ));
}

#[test]
fn discarded_subscript_chain_has_statement_context_independent_of_output_arity() {
    let assembly = lower_semantic("obj = 1; obj.a(i).b");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();
    let HirStmtKind::ExprStmt(value, false) = &function.body.statements[1].kind else {
        panic!("expected unsuppressed expression statement");
    };
    let HirExprKind::SubscriptChain(chain) = &value.kind else {
        panic!("expected a typed subscript chain");
    };
    assert_eq!(
        chain.context,
        runmat_types::ObjectIndexingContext::Statement
    );
}

#[test]
fn single_contextual_end_binding_uses_typed_index_path() {
    let assembly = lower_semantic("obj = 1; y = obj(end);");
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();
    let HirStmtKind::Assign(_, value, _) = &function.body.statements[1].kind else {
        panic!("expected assignment");
    };
    let HirExprKind::Index(base, indexing) = &value.kind else {
        panic!("expected contextual binding indexing to use the typed index path");
    };
    assert!(matches!(&base.kind, HirExprKind::Binding(_)));
    assert_eq!(indexing.kind, IndexKind::Paren);
    assert_eq!(indexing.result_context, IndexResultContext::ReadSingle);
    assert!(matches!(
        indexing.components.as_slice(),
        [IndexComponent::Expr(end)] if matches!(&end.kind, HirExprKind::End)
    ));
}

#[test]
fn subscript_chain_terminal_syntax_controls_sequence_use() {
    let assembly = lower_semantic(
        "obj = 1; x = f(obj.method()); y = f(obj.a.b); z = plus(obj.a{1}, 2); [a,b] = obj.method();",
    );
    let entry = assembly.modules[0].synthetic_entry_function.unwrap();
    let function = assembly
        .functions
        .iter()
        .find(|function| function.id == entry)
        .unwrap();
    let mut uses = Vec::new();
    for statement in &function.body.statements {
        match &statement.kind {
            HirStmtKind::Assign(_, value, _) => {
                if let HirExprKind::Call(call) = &value.kind {
                    if let Some(arg) = call.args.first() {
                        if let HirExprKind::SubscriptChain(chain) = &arg.kind {
                            uses.push(chain.sequence_use);
                        }
                    }
                }
            }
            HirStmtKind::MultiAssign(_, value, _) => {
                if let HirExprKind::SubscriptChain(chain) = &value.kind {
                    uses.push(chain.sequence_use);
                }
            }
            _ => {}
        }
    }
    assert_eq!(
        uses,
        vec![
            runmat_types::SequenceUse::RequireSingle,
            runmat_types::SequenceUse::ExpandAll,
            runmat_types::SequenceUse::SelectPrefix { count: 2 },
        ]
    );
}

#[test]
fn imported_class_static_builtin_call_resolves_to_the_qualified_builtin() {
    for source in [
        "import matlab.buildtool.tasks.MexTask\ng = MexTask.forEachFile(\"x.c\", \"out\");",
        "import matlab.buildtool.tasks.*\ng = MexTask.forEachFile(\"x.c\", \"out\");",
        "try\nimport matlab.buildtool.tasks.MexTask\ng = MexTask.forEachFile(\"x.c\", \"out\");\ncatch\nend",
        "function g = makeTask\nif false\nimport matlab.buildtool.tasks.MexTask\nend\ng = MexTask.forEachFile(\"x.c\", \"out\");\nend",
        "function plan = buildfile\nimport matlab.buildtool.tasks.MexTask\nplan = buildplan;\nplan(\"mex\") = MexTask.forEachFile([\"x.c\" \"y.c\"], \"out\");\nend",
    ] {
        let result = lower_result(source);
        let builtin = result.hir_index.calls.iter().find_map(|call| match &call.kind {
            CallKind::Builtin(id) => Some(id.0.to_ascii_lowercase()),
            _ => None,
        });
        assert!(
            result.hir_index.calls.iter().any(|call| matches!(
                &call.kind,
                CallKind::Builtin(id)
                    if id.0.eq_ignore_ascii_case("matlab.buildtool.tasks.MexTask.forEachFile")
            )),
            "{source}: {builtin:?} {:?}",
            result
                .hir_index
                .calls
                .iter()
                .map(|call| (&call.name, &call.kind))
                .collect::<Vec<_>>()
        );
    }
}
