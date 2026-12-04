use runmat_hir::{
    lower, HirAssembly, HirCallableRef, HirExprKind, HirPlace, HirStmtKind, IndexKind,
    LoweringContext,
};
use runmat_parser::parse;

fn entry_body(src: &str) -> (HirAssembly, Vec<runmat_hir::HirStmt>) {
    let ast = parse(src).expect("parse");
    let assembly = lower(&ast, &LoweringContext::empty())
        .expect("lower")
        .assembly;
    let entry = assembly.entrypoints[0].target;
    let body = assembly.functions[entry.0].body.statements.clone();
    (assembly, body)
}

#[test]
fn ident_call_with_range_is_builtin_call_when_no_shadowing() {
    let (_, body) = entry_body("x = sin(0:5);");
    assert_eq!(body.len(), 1);
    match &body[0].kind {
        HirStmtKind::Assign(_, expr, _) => match &expr.kind {
            HirExprKind::Call(call) => {
                assert!(
                    matches!(
                        &call.callee,
                        HirCallableRef::Builtin(id) if id.0 == "sin"
                    ) || matches!(
                        &call.callee,
                        HirCallableRef::Unresolved(name) if name.0.len() == 1 && name.0[0].0 == "sin"
                    )
                );
                assert_eq!(call.args.len(), 1);
                assert!(matches!(call.args[0].kind, HirExprKind::Range(_, _, _)));
            }
            other => panic!("expected builtin call, got {other:?}"),
        },
        other => panic!("expected Assign, got {other:?}"),
    }
}

#[test]
fn variable_shadowing_turns_ident_call_into_index() {
    let (assembly, body) = entry_body("single = 3; y = single(1);");
    let single = assembly
        .bindings
        .iter()
        .find(|binding| binding.name.0 == "single")
        .unwrap()
        .id;
    assert_eq!(body.len(), 2);
    match &body[1].kind {
        HirStmtKind::Assign(_, expr, _) => match &expr.kind {
            HirExprKind::Index(base, indexing) => {
                assert!(matches!(base.kind, HirExprKind::Binding(id) if id == single));
                assert_eq!(indexing.kind, IndexKind::Paren);
                assert_eq!(indexing.components.len(), 1);
            }
            other => panic!("expected Index due to shadowing, got {other:?}"),
        },
        other => panic!("expected Assign, got {other:?}"),
    }
}

#[test]
fn array_indexing_remains_index() {
    let (assembly, body) = entry_body("A = rand(2,2); z = A(1,2);");
    let a = assembly
        .bindings
        .iter()
        .find(|binding| binding.name.0 == "A")
        .unwrap()
        .id;
    assert_eq!(body.len(), 2);
    match &body[1].kind {
        HirStmtKind::Assign(HirPlace::Binding(_), expr, _) => match &expr.kind {
            HirExprKind::Index(base, indexing) => {
                assert!(matches!(base.kind, HirExprKind::Binding(id) if id == a));
                assert_eq!(indexing.components.len(), 2);
            }
            other => panic!("expected Index for A(1,2), got {other:?}"),
        },
        other => panic!("expected Assign, got {other:?}"),
    }
}

#[test]
fn selected_bare_constructor_uses_dynamic_call_without_shadowing_local_bindings() {
    // A selected bare constructor that is not a registered builtin, so only the
    // selection makes the bare name a call (uigridlayout is now registered).
    let names = [runmat_builtins::BuiltinCatalogIdentity {
        name: "selected_bare_probe",
    }];
    let selected = LoweringContext::empty().with_selected_bare_calls(&names);
    let ast = parse("g = selected_bare_probe; h = selected_bare_probe();").unwrap();
    // Without the selection the bare name is still a call: an unbound name is
    // looked up when the statement runs, as in MATLAB.
    let unselected = lower(&ast, &LoweringContext::empty()).unwrap();
    assert!(unselected.hir_index.calls.iter().any(|call| {
        matches!(call.kind, runmat_hir::CallKind::Dynamic)
            && call.name.0.len() == 1
            && call.name.0[0].0 == "selected_bare_probe"
    }));
    let assembly = lower(&ast, &selected).unwrap().assembly;
    let body = &assembly.functions[assembly.entrypoints[0].target.0]
        .body
        .statements;
    assert_eq!(body.len(), 2);
    for (index, statement) in body.iter().enumerate() {
        let HirStmtKind::Assign(_, expression, _) = &statement.kind else {
            panic!("expected an assignment");
        };
        let HirExprKind::Call(call) = &expression.kind else {
            panic!("expected a contextual call");
        };
        assert!(matches!(&call.callee, HirCallableRef::Unresolved(name)
            if name.0.len() == 1 && name.0[0].0 == "selected_bare_probe"));
        assert!(call.args.is_empty());
        assert_eq!(call.bare_identifier, index == 0);
    }

    let variable = parse("selected_bare_probe = 7; g = selected_bare_probe;").unwrap();
    let assembly = lower(&variable, &selected).unwrap().assembly;
    let body = &assembly.functions[assembly.entrypoints[0].target.0]
        .body
        .statements;
    assert!(
        matches!(&body[1].kind, HirStmtKind::Assign(_, expression, _)
        if matches!(&expression.kind, HirExprKind::Binding(_)))
    );

    let local =
        parse("g = selected_bare_probe;\nfunction g = selected_bare_probe()\ng = 7;\nend").unwrap();
    let assembly = lower(&local, &selected).unwrap().assembly;
    let body = &assembly.functions[assembly.entrypoints[0].target.0]
        .body
        .statements;
    assert!(
        matches!(&body[0].kind, HirStmtKind::Assign(_, expression, _)
        if matches!(&expression.kind, HirExprKind::Call(call)
            if matches!(&call.callee, HirCallableRef::Function(_))))
    );
}

#[test]
fn unbound_dotted_builtin_name_is_a_zero_argument_call() {
    let ast = parse("t = matlab.buildtool.Task;").unwrap();
    let assembly = lower(&ast, &LoweringContext::empty()).unwrap().assembly;
    let body = &assembly.functions[assembly.entrypoints[0].target.0]
        .body
        .statements;
    let HirStmtKind::Assign(_, value, _) = &body[0].kind else {
        panic!("expected an assignment, got {:?}", body[0].kind);
    };
    assert!(
        matches!(&value.kind, HirExprKind::Call(call) if call.args.is_empty()),
        "{:?}",
        value.kind
    );
}
