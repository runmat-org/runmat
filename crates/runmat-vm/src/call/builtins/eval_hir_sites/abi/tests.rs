use super::*;

fn lower(source: &str, bindings: &HashMap<String, usize>) -> (HirAssembly, crate::Bytecode) {
    let ast = runmat_parser::parse(source).unwrap();
    let hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::new(bindings)).unwrap();
    let mir = runmat_mir::lowering::lower_assembly(&hir.assembly).unwrap();
    let bytecode = crate::compile(&hir.assembly, &mir, hir.assembly.entrypoints[0].id).unwrap();
    (hir.assembly, bytecode)
}

#[test]
fn assigned_capture_preserves_the_exact_anonymous_forwarding_abi() {
    let source = "eval('shadowed_source = @() 29; shadowed_array = [29, 30];'); pinned = @() shadowed_source(); pinned_complex = @() 1 + shadowed_source(); pinned_array = @() shadowed_array(2);";
    let (original, original_code) = lower(source, &HashMap::new());
    let assigned = HashMap::from([
        ("shadowed_source".to_owned(), 0),
        ("shadowed_array".to_owned(), 1),
    ]);
    let (selected, selected_code) = lower(source, &assigned);
    for function in original
        .functions
        .iter()
        .filter(|function| function.kind == FunctionKind::Anonymous)
    {
        let original_body = original_code
            .function_registry
            .get_current(function.id)
            .unwrap();
        let selected_body = selected_code
            .function_registry
            .get_current(function.id)
            .unwrap();
        let abi = ClosureIssuanceAbi::capture(&original, original_body, function.id).unwrap();
        assert!(abi.canonical_output_forwarding);
        let plan = abi
            .capture_plan(&selected, selected_body, &assigned)
            .expect("assigned workspace capture retains its compiler-owned output forwarding pair");
        assert_eq!(plan.len(), 1);
        assert!(
            matches!(&plan[0], SelectedClosureCapture::AssignedWorkspace { name, slot } if assigned.get(name) == Some(slot))
        );
        // Matching presence/count alone is not sufficient: both the original
        // and the selected destination must remain owned by this exact ABI.
        let mut changed = selected.clone();
        changed
            .functions
            .iter_mut()
            .find(|candidate| candidate.id == function.id)
            .unwrap()
            .abi
            .implicit_nargout = None;
        assert!(abi
            .capture_plan(&changed, selected_body, &assigned)
            .is_err());
        let mut changed = selected.clone();
        let changed_function = changed
            .functions
            .iter_mut()
            .find(|candidate| candidate.id == function.id)
            .unwrap();
        let count_binding = changed_function.abi.implicit_nargout.unwrap();
        // The body is `if nargout == 0, <call>; else [varargout{1:nargout}]
        // = <call>; end` (statement calls run at nargout 0, MATLAB R2026a,
        // https://www.mathworks.com/help/matlab/ref/nargout.html Tips).
        let runmat_hir::HirStmtKind::If {
            else_body: Some(forwarding),
            ..
        } = &mut changed_function.body.statements[0].kind
        else {
            panic!("canonical nargout branch")
        };
        let runmat_hir::HirStmtKind::SequenceAssign { target, .. } =
            &mut forwarding.statements[0].kind
        else {
            panic!("canonical forwarding body")
        };
        let runmat_hir::HirSequenceTarget::CellContents { base, .. } = target else {
            panic!("canonical destination")
        };
        base.kind = runmat_hir::HirExprKind::Binding(count_binding);
        assert!(abi
            .capture_plan(&changed, selected_body, &assigned)
            .is_err());
        assert!(abi
            .capture_plan(&selected, selected_body, &HashMap::new())
            .is_err());
    }

    // Replanning can both retain a script local and add an eval assignment.
    let source = "v = [10 21]; eval('w=11;'); h = @(i) v(i) + w;";
    let (original, original_code) = lower(source, &HashMap::new());
    let assigned = HashMap::from([("v".to_owned(), 0), ("w".to_owned(), 1)]);
    let (selected, selected_code) = lower(source, &assigned);
    let id = original
        .functions
        .iter()
        .find(|f| f.kind == FunctionKind::Anonymous)
        .unwrap()
        .id;
    let abi = ClosureIssuanceAbi::capture(
        &original,
        original_code.function_registry.get_current(id).unwrap(),
        id,
    )
    .unwrap();
    let body = selected_code.function_registry.get_current(id).unwrap();
    let plan = abi.capture_plan(&selected, body, &assigned).unwrap();
    assert_eq!(plan.len(), 2);
    assert!(plan
        .iter()
        .any(|c| matches!(c, SelectedClosureCapture::Original(0))));
    assert!(plan.iter().any(
        |c| matches!(c, SelectedClosureCapture::AssignedWorkspace { name, slot: 1 } if name == "w")
    ));
    let (seeded, seeded_code) = lower(source, &HashMap::from([("old".to_owned(), 0)]));
    let seeded_abi = ClosureIssuanceAbi::capture(
        &seeded,
        seeded_code.function_registry.get_current(id).unwrap(),
        id,
    )
    .unwrap();
    assert!(seeded_abi.incoming_parent_names.contains("old"));
    assert_eq!(
        seeded_abi
            .capture_plan(&selected, body, &assigned)
            .unwrap()
            .len(),
        2
    );
    let mut still_live = assigned.clone();
    still_live.insert("old".to_owned(), 2);
    assert!(seeded_abi
        .capture_plan(&selected, body, &still_live)
        .is_err());
    // An earlier statement can publish ans and a global before eval
    // creates a new capture. Neither should turn into a lexical input.
    let with_results =
        "global shared; shared=8; abs(12); eval('late=7;'); z=late; eval('w=11;'); h=@()w+1;";
    let (before, code) = lower(with_results, &HashMap::new());
    let closure = before
        .functions
        .iter()
        .find(|f| f.kind == FunctionKind::Anonymous)
        .unwrap()
        .id;
    let previous = ClosureIssuanceAbi::capture(
        &before,
        code.function_registry.get_current(closure).unwrap(),
        closure,
    )
    .unwrap();
    let mut seeds = HashMap::from([
        ("shared".to_owned(), 0),
        ("ans".to_owned(), 1),
        ("w".to_owned(), 2),
        ("late".to_owned(), 3),
    ]);
    previous.preserve_parent_declarations(&mut seeds);
    assert_eq!(
        seeds,
        HashMap::from([("w".to_owned(), 2), ("late".to_owned(), 3)])
    );
    let (after, code) = lower(with_results, &seeds);
    let captures = previous
        .capture_plan(
            &after,
            code.function_registry.get_current(closure).unwrap(),
            &seeds,
        )
        .unwrap();
    assert!(
        matches!(captures.as_slice(), [SelectedClosureCapture::AssignedWorkspace { name, slot: 2 }] if name == "w")
    );

    let mut changed = selected;
    changed
        .bindings
        .iter_mut()
        .find(|b| b.name.0 == "v")
        .unwrap()
        .declared_span = Span { start: 50, end: 51 };
    assert_eq!(
        abi.capture_plan(&changed, body, &assigned).unwrap_err(),
        "parent declaration changed"
    );
}
