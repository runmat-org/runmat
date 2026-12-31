use runmat_hir::{
    lower, CallSyntax, CallableFallbackPolicy, CallableIdentity, EnvironmentEffect,
    LoweringContext, OperatorKind, RequestedOutputCount,
};
use runmat_mir::{
    analysis::{analyze_assembly, AnalysisStore, AssignmentFact},
    lowering::lower_assembly,
    AsyncBehaviorFact, MirAggregateElement, MirAggregateKind, MirBody, MirCallArg, MirCallee,
    MirConstant, MirExpansionSource, MirIndexComponent, MirIndexPlan, MirLocalKind, MirOperand,
    MirOutputTarget, MirPlace, MirRvalue, MirStmt, MirStmtKind, MirTerminatorKind,
};
use runmat_types::{
    CertaintyFact, DimensionFact, DynamicReason, ExecutionFact, FunctionId, FunctionInputLayout,
    FunctionInputLayoutError, FunctionInputTarget, NumericClass, NumericDomain, NumericFact,
    ProgramFunctionId, ProgramPointId, RegionValueId, ShapeFact, ValueFact, ValueKindFact,
};
use std::collections::HashMap;

fn lower_mir(src: &str) -> runmat_mir::MirAssembly {
    let ast = runmat_parser::parse(src).unwrap();
    let hir = lower(&ast, &LoweringContext::empty()).unwrap();
    lower_assembly(&hir.assembly).unwrap()
}

#[test]
fn await_prefix_retains_an_earlier_comma_list_as_a_sequence_not_scalar() {
    let assembly = lower_mir("async function y=f(t,c)\ny=consume(c{:},await(t));\nend");
    let body = assembly
        .bodies
        .values()
        .find(|body| {
            body.blocks
                .iter()
                .any(|block| matches!(block.terminator.kind, MirTerminatorKind::Await { .. }))
        })
        .unwrap();
    body.validate_expression_regions().unwrap();
    let captured = body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| match statement.kind {
            MirStmtKind::CaptureSequence { destination, .. } => Some(destination),
            _ => None,
        })
        .expect("prefix captures the sequence before suspension");
    let call = body.blocks.iter().flat_map(|block| &block.statements).find_map(|statement|
        match &statement.kind { MirStmtKind::Assign { value: MirRvalue::Call(call), .. } if call.args.iter().any(|argument|
            matches!(argument, MirCallArg::CapturedSequence(sequence) if *sequence == captured)) => Some(call), _ => None })
        .expect("resumed call consumes the exact captured sequence");
    assert!(
        matches!(call.args.first(), Some(MirCallArg::CapturedSequence(sequence)) if *sequence == captured)
    );
}

#[test]
fn expanding_fixed_target_prepares_before_nested_rhs_and_retains_one_source_owner() {
    for source in [
        "A=[1,2]; C={1}; A(C{:})=outer(inner());",
        "s(1).field=outer(inner());",
        "s(1,2).branch.field=outer(inner());",
        "cells{1}.field=outer(inner());",
        "async function y=f(t,s)\ns(await(t)).field=outer(inner()); y=s;\nend",
        "async function y=f(t,s)\ns(1).(await(t))=outer(inner()); y=s;\nend",
        "async function y=f(t)\nA=[1,2]; C={1}; A(C{:})=outer(await(t)); y=A;\nend",
        "async function y=f(t,A,C)\nA(C{:})=await(t); y=A;\nend",
        "async function y=f(t,A,C)\nA(C{:},await(t))=outer(inner()); y=A;\nend",
        "async function y=f(t,A,C)\nA(end+await(t)).x(C{:})=outer(inner()); y=A;\nend",
        "async function y=f(t,C)\nfactory().x(C{:},await(t))=outer(inner()); y=1;\nend",
    ] {
        let assembly = lower_mir(source);
        let body = assembly
            .bodies
            .values()
            .find(|body| {
                body.blocks.iter().any(|block| {
                    block.statements.iter().any(|statement| {
                        matches!(statement.kind, MirStmtKind::PrepareFixedAssignment(_))
                    })
                })
            })
            .expect("canonical preparation");
        body.validate_expression_regions().unwrap();
        // Await continuation blocks need not follow their predecessors in
        // storage order. These straight-line fixtures must prove ordering on
        // the actual normal CFG path, including every suspension/resume edge.
        let mut statements = Vec::new();
        let mut block = body.blocks.first().unwrap();
        let mut visited = std::collections::HashSet::new();
        loop {
            assert!(visited.insert(block.id), "fixture unexpectedly loops");
            statements.extend(&block.statements);
            let next = match &block.terminator.kind {
                MirTerminatorKind::Goto(next) | MirTerminatorKind::Await { resume: next, .. } => {
                    *next
                }
                MirTerminatorKind::Return(_) => break,
                other => panic!("fixture unexpectedly branches: {other:?}"),
            };
            block = body.blocks.iter().find(|block| block.id == next).unwrap();
        }
        let prepare = statements
            .iter()
            .position(|statement| matches!(statement.kind, MirStmtKind::PrepareFixedAssignment(_)))
            .unwrap();
        let consume = statements
            .iter()
            .position(|statement| matches!(statement.kind, MirStmtKind::PreparedAssign { .. }))
            .unwrap();
        assert!(prepare < consume);
        let phases = statements[..consume]
            .iter()
            .filter_map(|statement| match &statement.kind {
                MirStmtKind::PrepareFixedAssignment(phase) => Some(phase),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert!(matches!(
            phases.first().unwrap().phase,
            runmat_mir::MirFixedPreparationPhase::CaptureReceiver
        ));
        assert!(matches!(
            phases.last().unwrap().phase,
            runmat_mir::MirFixedPreparationPhase::FinishStep { .. }
        ));
        let mut state = None;
        let scalar_receipts = phases
            .iter()
            .filter_map(|phase| match phase.output() {
                Some(runmat_mir::MirFixedSelectorDestination::Scalar(local)) => Some(local),
                _ => None,
            })
            .collect();
        for phase in &phases {
            state = Some(
                runmat_mir::MirFixedPreparationState::advance(state, phase, &scalar_receipts)
                    .unwrap(),
            );
        }
        assert!(state.as_ref().unwrap().is_ready());
        if source.contains("await") {
            assert!(body
                .blocks
                .iter()
                .any(|block| matches!(block.terminator.kind, MirTerminatorKind::Await { .. })));
        }
        // A nested synchronous RHS may stay in the consumed rvalue; an Await
        // prefix instead lives in the intervening CFG. Both must start only
        // after the complete destination is ready, not merely receiver capture.
        let ready = statements[..consume]
            .iter()
            .rposition(|statement| matches!(statement.kind, MirStmtKind::PrepareFixedAssignment(_)))
            .unwrap();
        assert!(ready < consume);
        let rhs_start = source
            .find("outer(")
            .or_else(|| source.find("=await(t)").map(|offset| offset + 1))
            .expect("fixture RHS start");
        for statement in &statements[..=ready] {
            statement.visit_expression_regions(|region| {
                for step in region.steps() {
                    let span = match step {
                        runmat_mir::MirExpressionStep::Let { span, .. }
                        | runmat_mir::MirExpressionStep::CaptureSequence { span, .. } => span,
                    };
                    assert!(
                        span.start < rhs_start,
                        "RHS expression work ran before target preparation finished"
                    );
                }
            });
        }
        assert!(matches!(
            statements[consume].kind,
            MirStmtKind::PreparedAssign { .. }
        ));

        let mut wrong_source = body.clone();
        for statement in wrong_source
            .blocks
            .iter_mut()
            .flat_map(|block| &mut block.statements)
        {
            if let MirStmtKind::PreparedAssign { preparation, .. } = &mut statement.kind {
                preparation.source_statement.0 += 1;
            }
        }
        assert!(wrong_source
            .validate_expression_regions()
            .unwrap_err()
            .contains("source contracts disagree"));

        let mut missing_consumer = body.clone();
        for block in &mut missing_consumer.blocks {
            block
                .statements
                .retain(|statement| !matches!(statement.kind, MirStmtKind::PreparedAssign { .. }));
        }
        assert!(missing_consumer
            .validate_expression_regions()
            .unwrap_err()
            .contains("source contracts disagree"));

        let mut missing_finish = body.clone();
        let last = phases.last().unwrap();
        for block in &mut missing_finish.blocks {
            block.statements.retain(|statement| {
                !matches!(&statement.kind,
                MirStmtKind::PrepareFixedAssignment(phase) if phase == *last)
            });
        }
        assert!(missing_finish.validate_expression_regions().is_err());

        let mut unavailable_capture = body.clone();
        let mut changed = false;
        for statement in unavailable_capture
            .blocks
            .iter_mut()
            .flat_map(|block| &mut block.statements)
        {
            if let MirStmtKind::PrepareFixedAssignment(runmat_mir::MirFixedPreparation {
                phase: runmat_mir::MirFixedPreparationPhase::EvaluateSelector { region, .. },
                ..
            }) = &mut statement.kind
            {
                if let MirCallArg::CapturedSequence(sequence) = &mut region.argument {
                    sequence.0 = usize::MAX;
                    changed = true;
                    break;
                }
            }
        }
        if changed {
            assert!(unavailable_capture.validate_expression_regions().is_err());
        }
        for phase in &phases {
            let Some(receiver) = phase.assignment.mutation.place.root_local() else {
                continue;
            };
            if matches!(
                phase.phase,
                runmat_mir::MirFixedPreparationPhase::EvaluateSelector { .. }
            ) {
                let mut hostile = (*phase).clone();
                if let runmat_mir::MirFixedPreparationPhase::EvaluateSelector {
                    destination, ..
                } = &mut hostile.phase
                {
                    *destination = runmat_mir::MirFixedSelectorDestination::Scalar(receiver);
                }
                assert!(hostile.validate().is_err());
                let mut hostile = (*phase).clone();
                if let runmat_mir::MirFixedPreparationPhase::EvaluateSelector { region, .. } =
                    &mut hostile.phase
                {
                    if let Some(runmat_mir::MirExpressionStep::Let { local, .. }) = region
                        .steps
                        .iter_mut()
                        .find(|step| matches!(step, runmat_mir::MirExpressionStep::Let { .. }))
                    {
                        *local = receiver;
                        assert!(hostile.validate().is_err());
                    }
                }
                break;
            }
        }
    }
    // The guarded result has two mutually exclusive publishers. Evaluating a
    // future-producing call also exports a prefix temporary on only one path.
    for source in [
        "async function y=f(t,flag,A,C)\nA(C{:},flag && await(t))=outer(); y=A;\nend",
        "async function y=f(t,flag,A,C)\nA(C{:},flag || await(make_future()))=outer(); y=A;\nend",
    ] {
        let mir = lower_mir(source);
        let body = mir
            .bodies
            .values()
            .find(|body| {
                body.blocks
                    .iter()
                    .any(|block| matches!(block.terminator.kind, MirTerminatorKind::Await { .. }))
            })
            .unwrap();
        body.validate_expression_regions().unwrap();
        let mut publishers = std::collections::BTreeMap::new();
        for statement in body.blocks.iter().flat_map(|block| &block.statements) {
            if let MirStmtKind::PrepareFixedAssignment(phase) = &statement.kind {
                if let Some(runmat_mir::MirFixedSelectorDestination::Scalar(local)) = phase.output()
                {
                    *publishers.entry(local).or_insert(0) += 1;
                }
            }
        }
        assert!(publishers.values().any(|count| *count == 2));
        if source.contains("make_future") {
            let branch_only = body
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .find_map(|statement| {
                    let MirStmtKind::PrepareFixedAssignment(phase) = &statement.kind else {
                        return None;
                    };
                    let Some(runmat_mir::MirFixedSelectorDestination::Scalar(local)) =
                        phase.output()
                    else {
                        return None;
                    };
                    (publishers[&local] == 1
                        && phase.steps().iter().any(|step| {
                            matches!(
                                step,
                                runmat_mir::MirExpressionStep::Let {
                                    value: MirRvalue::Call(_),
                                    ..
                                }
                            )
                        }))
                    .then_some(local)
                })
                .expect("future call has a branch-only phase receipt");
            let guarded = *publishers.iter().find(|(_, count)| **count == 2).unwrap().0;
            let mut hostile = body.clone();
            let mut changed = false;
            for statement in hostile
                .blocks
                .iter_mut()
                .flat_map(|block| &mut block.statements)
            {
                let MirStmtKind::PrepareFixedAssignment(phase) = &mut statement.kind else {
                    continue;
                };
                let mut reads_guard = false;
                phase.visit_external_operands(|operand| {
                    reads_guard |= *operand == MirOperand::Local(guarded)
                });
                if reads_guard {
                    if let runmat_mir::MirFixedPreparationPhase::EvaluateSelector {
                        region, ..
                    } = &mut phase.phase
                    {
                        region.argument = MirCallArg::Single(MirOperand::Local(branch_only));
                        changed = true;
                        break;
                    }
                }
            }
            assert!(changed);
            assert!(hostile
                .validate_expression_regions()
                .unwrap_err()
                .contains("unavailable"));
        }
        let local = *publishers.keys().next().unwrap();
        let mut hostile = body.clone();
        let mut forged = body
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find(|statement| matches!(statement.kind, MirStmtKind::PrepareFixedAssignment(_)))
            .expect("fixture has a real preparation statement")
            .clone();
        forged.kind = MirStmtKind::Assign {
            place: MirPlace::Local(local),
            value: MirRvalue::Use(MirOperand::Constant(MirConstant::Bool(false))),
        };
        hostile.blocks[0].statements.insert(0, forged);
        assert!(hostile.validate_expression_regions().is_err());
    }
    let delayed = lower_mir("A=[1,2]; C={1}; A(end,C{:})=9;");
    let body = delayed.bodies.values().next().unwrap();
    body.validate_expression_regions().unwrap();
    let mut forged = body.clone();
    let phase = forged
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.statements)
        .find_map(|statement| match &mut statement.kind {
            MirStmtKind::PrepareFixedAssignment(preparation) => match &mut preparation.phase {
                runmat_mir::MirFixedPreparationPhase::EvaluateSelector {
                    component: Some(0),
                    region,
                    ..
                } => Some(region),
                _ => None,
            },
            _ => None,
        })
        .expect("delayed end phase");
    phase.steps.clear();
    phase.argument = MirCallArg::Single(MirOperand::Constant(MirConstant::Number("1".into())));
    assert!(forged.validate_expression_regions().is_err());
    lower_mir("A=[1,2]; C={1}; A(1:end,C{:})=9;");
    // Preserve source order for calculations with side effects or mutable inputs.
    for source in [
        "A=[1,2]; C={1}; A(min(1,end),C{:})=9;",
        "A=[1,2]; C={1}; A(end,1,C{:})=9;",
        "A=[1,2]; C={1}; A([1,end],C{:})=[];",
    ] {
        let ast = runmat_parser::parse(source).expect("mixed selector syntax parses");
        let hir =
            lower(&ast, &LoweringContext::empty()).expect("typed target reaches MIR lowering");
        let error = lower_assembly(&hir.assembly)
            .expect_err("same-list outer End and CSL must not acquire guessed slot semantics");
        assert_eq!(
            error.message,
            "contextual end cannot share an index list with variable-width argument expansion",
            "unexpected refusal for {source}",
        );
    }
}

#[test]
fn imaginary_suffix_is_a_complex_mir_constant_and_fact() {
    let mir = lower_mir("i = 7; z = 1e3i;");
    let body = mir.bodies.values().next().unwrap();
    let local = body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| match &statement.kind {
            MirStmtKind::Assign {
                place: MirPlace::Local(local),
                value: MirRvalue::Use(MirOperand::Constant(MirConstant::ImaginaryNumber(value))),
            } if value == "1e3" => Some(*local),
            _ => None,
        })
        .expect("imaginary constant assignment");
    let store = analyze_assembly(&mir);
    assert_eq!(
        &final_local_fact(body, &store, local).kind,
        &ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Complex,
        })
    );
}

fn analyze_single_body(src: &str) -> (MirBody, AnalysisStore) {
    let mir = lower_mir(src);
    let body = mir.bodies.values().next().unwrap().clone();
    let store = analyze_assembly(&mir);
    (body, store)
}

fn first_local_of_kind(body: &MirBody, kind: MirLocalKind) -> runmat_mir::MirLocalId {
    body.locals
        .iter()
        .find(|local| local.kind == kind)
        .unwrap()
        .id
}

fn output_fact<'a>(body: &MirBody, store: &'a AnalysisStore) -> &'a ValueFact {
    let output = first_local_of_kind(body, MirLocalKind::Output);
    final_local_fact(body, store, output)
}

fn region_value(body: &MirBody, local: runmat_mir::MirLocalId) -> RegionValueId {
    RegionValueId {
        function: ProgramFunctionId(u32::try_from(body.function.0).expect("portable function id")),
        local: u32::try_from(local.0).expect("portable local id"),
    }
}

fn local_observations<'a>(
    body: &MirBody,
    store: &'a AnalysisStore,
    local: runmat_mir::MirLocalId,
) -> impl Iterator<Item = &'a runmat_mir::analysis::ProgramLocalFact> {
    let value = region_value(body, local);
    store
        .program_points
        .iter()
        .filter(move |point| point.point.function == value.function)
        .filter_map(move |point| point.local(value))
}

fn final_local_fact<'a>(
    body: &MirBody,
    store: &'a AnalysisStore,
    local: runmat_mir::MirLocalId,
) -> &'a ValueFact {
    local_observations(body, store, local)
        .filter_map(|observation| observation.fact.as_ref())
        .last()
        .expect("local has an analyzed value fact")
}

fn first_call(body: &MirBody) -> &runmat_mir::MirCall {
    body.blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .find_map(|stmt| match &stmt.kind {
            MirStmtKind::Assign {
                value: MirRvalue::Call(call),
                ..
            }
            | MirStmtKind::MultiAssign {
                value: MirRvalue::Call(call),
                ..
            }
            | MirStmtKind::Expr(MirRvalue::Call(call)) => Some(call),
            _ => None,
        })
        .expect("expected at least one lowered call")
}

#[test]
fn function_remap_moves_local_program_identity_without_collapsing_external_identity() {
    let ast = runmat_parser::parse("function y = caller(x)\ny = published(x);\nend").unwrap();
    let bound = HashMap::from([("published".to_string(), runmat_hir::FunctionId(0))]);
    let hir = lower(&ast, &LoweringContext::empty().with_bound_functions(&bound)).unwrap();
    let mut mir = lower_assembly(&hir.assembly).unwrap();
    let remap = HashMap::from([(runmat_hir::FunctionId(0), runmat_hir::FunctionId(9))]);
    runmat_mir::remap_function_ids(&mut mir, &remap).unwrap();

    assert!(mir.bodies.contains_key(&runmat_hir::FunctionId(9)));
    assert!(mir.functions.contains_key(&runmat_hir::FunctionId(9)));
    let call = first_call(&mir.bodies[&runmat_hir::FunctionId(9)]);
    assert!(matches!(
        call.callee,
        MirCallee::Static(CallableIdentity::ExternalFunction {
            function: runmat_hir::FunctionId(0),
            ..
        })
    ));
    let analysis = analyze_assembly(&mir);
    assert!(analysis.function(ProgramFunctionId(9)).is_some());
    assert!(analysis.function(ProgramFunctionId(0)).is_none());
}

#[test]
fn function_remap_moves_dotted_semantic_fallback_identity() {
    let ast = runmat_parser::parse(
        "obj = 2; y = obj.bump(3);\nfunction out = bump(receiver, value)\n out = receiver + value;\nend",
    )
    .expect("parse");
    let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
    let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
    let bump = mir
        .functions
        .iter()
        .find_map(|(id, metadata)| (metadata.name.0 == "bump").then_some(*id))
        .expect("bump identity");
    let moved = runmat_hir::FunctionId(bump.0 + 100);
    runmat_mir::remap_function_ids(&mut mir, &HashMap::from([(bump, moved)]))
        .expect("remap all references");
    assert!(mir
        .bodies
        .values()
        .flat_map(|body| &body.blocks)
        .flat_map(|block| { block.statements.iter() })
        .any(|statement| matches!(
            &statement.kind,
            runmat_mir::MirStmtKind::Assign {
                value: MirRvalue::SubscriptChain(chain), ..
            } if chain.steps.iter().any(|step| matches!(
                step,
                runmat_mir::MirSubscriptStep::DottedInvoke {
                    semantic_fallback: Some(identity), ..
                } if matches!(identity.as_ref(), CallableIdentity::BoundFunction(id) if *id == moved)
            ))
        )));
}

fn first_indexing(body: &MirBody) -> &runmat_mir::MirIndexing {
    body.blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .find_map(|stmt| match &stmt.kind {
            MirStmtKind::CaptureSequence {
                source: MirExpansionSource::CellContents { indexing, .. },
                ..
            } => Some(indexing),
            MirStmtKind::Assign { value, .. }
            | MirStmtKind::MultiAssign { value, .. }
            | MirStmtKind::PreparedAssign { value, .. }
            | MirStmtKind::SequenceAssign { value, .. }
            | MirStmtKind::Expr(value) => match value {
                MirRvalue::Index { indexing, .. } => Some(indexing),
                MirRvalue::SubscriptChain(chain) => {
                    chain.steps.iter().find_map(|step| match step {
                        runmat_mir::MirSubscriptStep::Index(indexing) => Some(indexing),
                        _ => None,
                    })
                }
                _ => None,
            },
            MirStmtKind::CaptureSequence {
                source: MirExpansionSource::SubscriptChain(chain),
                ..
            } => match chain.steps.as_slice() {
                [runmat_mir::MirSubscriptStep::Index(indexing)] => Some(indexing),
                _ => None,
            },
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected an index expression in {body:?}"))
}

#[test]
fn call_arg_spans_preserve_plain_call_argument_text() {
    let source = "alpha = 1; y = f(alpha, alpha + 1);";
    let mir = lower_mir(source);
    let body = mir.bodies.values().next().unwrap();
    let call = first_call(body);

    assert_eq!(call.arg_spans.len(), 2);
    assert_eq!(
        &source[call.arg_spans[0].start..call.arg_spans[0].end],
        "alpha"
    );
    assert_eq!(
        &source[call.arg_spans[1].start..call.arg_spans[1].end],
        "alpha + 1"
    );
}

#[test]
fn callable_indexing_retains_original_selector_spans() {
    let source = "h = @probe; alpha = 1; y = h(alpha, alpha + 1);";
    let mir = lower_mir(source);
    let indexing = first_indexing(mir.bodies.values().next().unwrap());
    let spans = indexing
        .argument_spans
        .as_ref()
        .expect("source selector provenance");
    let text = spans
        .iter()
        .map(|span| &source[span.start..span.end])
        .collect::<Vec<_>>();
    assert_eq!(text, ["alpha", "alpha + 1"]);
    assert_eq!(spans.len(), indexing.components.len());
}

#[test]
fn call_arg_spans_exclude_feval_handle_argument() {
    let source = "alpha = 1; y = feval(@f, alpha, alpha + 1);";
    let mir = lower_mir(source);
    let body = mir.bodies.values().next().unwrap();
    let call = first_call(body);

    assert_eq!(call.arg_spans.len(), 2);
    assert_eq!(
        &source[call.arg_spans[0].start..call.arg_spans[0].end],
        "alpha"
    );
    assert_eq!(
        &source[call.arg_spans[1].start..call.arg_spans[1].end],
        "alpha + 1"
    );
}

fn patch_entrypoint_call_requested_outputs(
    source: &str,
    requested_outputs: RequestedOutputCount,
) -> runmat_hir::LoweringResult {
    let ast = runmat_parser::parse(source).expect("parse");
    let mut hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
    let entry_target = hir.assembly.entrypoints[0].target;
    let function = hir
        .assembly
        .functions
        .iter_mut()
        .find(|function| function.id == entry_target)
        .expect("entrypoint target function");

    let mut patched = false;
    for stmt in &mut function.body.statements {
        match &mut stmt.kind {
            runmat_hir::HirStmtKind::Assign(_, expr, _)
            | runmat_hir::HirStmtKind::ExprStmt(expr, _)
            | runmat_hir::HirStmtKind::MultiAssign(_, expr, _) => {
                if let runmat_hir::HirExprKind::Call(call) = &mut expr.kind {
                    call.requested_outputs = requested_outputs;
                    patched = true;
                    break;
                }
            }
            _ => {}
        }
    }
    assert!(patched, "expected entrypoint to contain a call expression");
    hir
}

fn patch_entrypoint_multi_assign_requested_outputs(
    source: &str,
    target_requested_outputs: RequestedOutputCount,
    call_requested_outputs: RequestedOutputCount,
) -> runmat_hir::LoweringResult {
    let ast = runmat_parser::parse(source).expect("parse");
    let mut hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
    let entry_target = hir.assembly.entrypoints[0].target;
    let function = hir
        .assembly
        .functions
        .iter_mut()
        .find(|function| function.id == entry_target)
        .expect("entrypoint target function");
    let mut patched = false;
    for stmt in &mut function.body.statements {
        let runmat_hir::HirStmtKind::MultiAssign(targets, expr, _) = &mut stmt.kind else {
            continue;
        };
        targets.requested_outputs = target_requested_outputs;
        if let runmat_hir::HirExprKind::Call(call) = &mut expr.kind {
            call.requested_outputs = call_requested_outputs;
            patched = true;
            break;
        }
    }
    assert!(
        patched,
        "expected entrypoint to contain a multi-assign call"
    );
    hir
}

#[test]
fn simple_function_lowers_to_single_block_with_binding_locals() {
    let mir = lower_mir("function y = f(x); y = x + 1; end");
    let body = mir.bodies.values().next().unwrap();

    assert_eq!(body.blocks.len(), 1);
    assert_eq!(body.locals.len(), 4);
    assert_eq!(body.blocks[0].statements.len(), 1);
    assert!(matches!(
        body.blocks[0].statements[0].kind,
        MirStmtKind::Assign {
            value: MirRvalue::Binary(_, _, _),
            ..
        }
    ));
    assert!(matches!(
        body.blocks[0].terminator.kind,
        MirTerminatorKind::Return(ref outputs) if outputs.len() == 1
    ));
}

#[test]
fn method_syntax_lowers_with_object_dispatch_fallback_policy() {
    let mir = lower_mir("obj = 1; obj.method(1);");
    let body = mir.bodies.values().next().expect("body");
    let chain = body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| match &statement.kind {
            MirStmtKind::Expr(MirRvalue::SubscriptChain(chain)) => Some(chain),
            _ => None,
        })
        .expect("method syntax lowers to an ordered subscript path");
    let call = chain.steps.last().expect("terminal dotted invocation");
    assert!(matches!(
        call,
        runmat_mir::MirSubscriptStep::DottedInvoke { .. }
    ));
    assert_eq!(call.call_syntax(), Some(CallSyntax::DottedInvoke));
    assert_eq!(
        call.fallback_policy(),
        Some(CallableFallbackPolicy::ObjectDispatch)
    );
}

#[test]
fn unresolved_plain_call_lowers_with_runtime_name_resolution_fallback_policy() {
    let mir = lower_mir("y = unresolved_fn(1);");
    let body = mir.bodies.values().next().expect("body");
    let call = first_call(body);
    assert!(matches!(
        call.callee,
        MirCallee::Static(CallableIdentity::DynamicName(_))
    ));
    assert_eq!(
        call.fallback_policy,
        CallableFallbackPolicy::RuntimeNameResolution
    );
}

#[test]
fn unresolved_qualified_call_lowers_with_external_boundary_fallback_policy() {
    let mir = lower_mir("y = pkg.remote_inc(1);");
    let body = mir.bodies.values().next().expect("body");
    let call = first_call(body);
    assert!(matches!(
        call.callee,
        MirCallee::Static(CallableIdentity::ExternalName(_))
    ));
    assert_eq!(
        call.fallback_policy,
        CallableFallbackPolicy::ExternalBoundary
    );
    assert!(matches!(call.syntax, CallSyntax::Plain));
}

#[test]
fn unresolved_nested_qualified_call_lowers_with_external_boundary_fallback_policy() {
    let mir = lower_mir("y = pkg.sub.remote(1);");
    let body = mir.bodies.values().next().expect("body");
    let call = first_call(body);
    assert!(matches!(
        call.callee,
        MirCallee::Static(CallableIdentity::ExternalName(_))
    ));
    assert_eq!(
        call.fallback_policy,
        CallableFallbackPolicy::ExternalBoundary
    );
    assert!(matches!(call.syntax, CallSyntax::Plain));
}

#[test]
fn scoped_private_function_alias_lowers_to_bound_function_identity() {
    let mut ast = runmat_parser::parse(
        r#"
        function y = entry(x)
            y = helper(x);
        end
        function y = helper(x)
            y = x + 1;
        end
        "#,
    )
    .expect("parse");
    for stmt in &mut ast.body {
        if let runmat_parser::Stmt::Function { name, .. } = stmt {
            if name == "entry" {
                *name = "C.entry".to_string();
            } else if name == "helper" {
                *name = "C.__private__.helper".to_string();
            }
        }
    }
    let mut owners = std::collections::HashMap::new();
    owners.insert("C.__private__.helper".to_string(), "C".to_string());
    let mut class_aliases = std::collections::HashMap::new();
    class_aliases.insert("helper".to_string(), "C.__private__.helper".to_string());
    let mut aliases = std::collections::HashMap::new();
    aliases.insert("C".to_string(), class_aliases);
    let hir = lower(
        &ast,
        &LoweringContext::empty().with_private_functions(&owners, &aliases),
    )
    .expect("lower HIR");
    let private_id = hir
        .assembly
        .functions
        .iter()
        .find(|function| function.name.0 == "C.__private__.helper")
        .map(|function| function.id)
        .expect("private function");
    let entry_id = hir
        .assembly
        .functions
        .iter()
        .find(|function| function.name.0 == "C.entry")
        .map(|function| function.id)
        .expect("entry function");
    let mir = lower_assembly(&hir.assembly).expect("lower MIR");
    let entry_body = mir.bodies.get(&entry_id).expect("entry MIR body");
    let call = first_call(entry_body);

    assert!(matches!(
        call.callee,
        MirCallee::Static(CallableIdentity::BoundFunction(id)) if id == private_id
    ));
}

#[test]
fn recursive_function_call_lowers_to_bound_function_identity() {
    let mir = lower_mir("function y = fact(n); y = fact(n - 1); end");
    let body = mir.bodies.values().next().expect("body");
    let call = first_call(body);

    assert!(matches!(
        call.callee,
        MirCallee::Static(CallableIdentity::BoundFunction(id)) if id == body.function
    ));
    assert_eq!(call.syntax, CallSyntax::Plain);
    assert_eq!(call.fallback_policy, CallableFallbackPolicy::None);
}

#[test]
fn lower_assembly_accepts_zero_requested_outputs() {
    let hir = patch_entrypoint_call_requested_outputs("y = sqrt(9);", RequestedOutputCount::Zero);
    let mir = lower_assembly(&hir.assembly).expect("lower should succeed");
    let body = mir.bodies.values().next().expect("body");
    let call = first_call(body);
    assert_eq!(call.requested_outputs, RequestedOutputCount::Zero);
}

#[test]
fn lower_assembly_accepts_explicit_multi_requested_outputs() {
    let hir =
        patch_entrypoint_call_requested_outputs("y = sqrt(9);", RequestedOutputCount::Exactly(3));
    let mir = lower_assembly(&hir.assembly).expect("lower should succeed");
    let body = mir.bodies.values().next().expect("body");
    let call = first_call(body);
    assert_eq!(call.requested_outputs, RequestedOutputCount::Exactly(3));
}

#[test]
fn lower_assembly_rejects_multi_assign_target_count_mismatch() {
    let hir = patch_entrypoint_multi_assign_requested_outputs(
        "x = 1; [~, idx] = max(x);",
        RequestedOutputCount::One,
        RequestedOutputCount::One,
    );
    let err = lower_assembly(&hir.assembly).expect_err("lower should fail");
    assert!(err.message.contains("output target count mismatch"));
}

#[test]
fn lower_assembly_rejects_multi_assign_call_target_policy_mismatch() {
    let hir = patch_entrypoint_multi_assign_requested_outputs(
        "x = 1; [~, idx] = max(x);",
        RequestedOutputCount::Exactly(2),
        RequestedOutputCount::One,
    );
    let err = lower_assembly(&hir.assembly).expect_err("lower should fail");
    assert!(err.message.contains("must match multi-assign targets"));
}

#[test]
fn dataflow_marks_parameters_and_assigned_outputs_definitely_assigned() {
    let mir = lower_mir("function y = f(x); y = x; end");
    let body = mir.bodies.values().next().unwrap();
    let store = analyze_assembly(&mir);
    let param = first_local_of_kind(body, MirLocalKind::Parameter);
    let output = first_local_of_kind(body, MirLocalKind::Output);

    assert!(local_observations(body, &store, param).any(|fact| {
        fact.assignment == AssignmentFact::DefinitelyAssigned && fact.fact.is_some()
    }));
    assert!(local_observations(body, &store, output).any(|fact| {
        fact.assignment == AssignmentFact::DefinitelyAssigned && fact.fact.is_some()
    }));
    assert!(!store
        .diagnostics
        .iter()
        .any(|diagnostic| { matches!(diagnostic.code.as_str(), "RM-MIR0001" | "RM-MIR0002") }));
}

#[test]
fn analysis_discovers_deterministic_pure_regions_with_liveness_and_consumers() {
    let source = "function z = f(x)\na = x + 1;\ndisp(a);\nb = a * 2;\nz = b + 3;\nend";
    let mir = lower_mir(source);
    let first = analyze_assembly(&mir);
    let second = analyze_assembly(&mir);

    assert_eq!(first.regions, second.regions);
    assert!(first.regions.len() >= 2);
    assert!(first
        .regions
        .windows(2)
        .all(|pair| pair[0].contract.id < pair[1].contract.id));
    for region in &first.regions {
        region.contract.validate().unwrap();
        assert!(region.contract.effects.0.is_empty());
        assert!(!region.operations.is_empty());
        assert!(region.operations.windows(2).all(|pair| pair[0] < pair[1]));
    }
    assert!(first.regions.iter().any(|region| {
        !region.contract.live_out.is_empty() && !region.future_consumers.is_empty()
    }));

    let encoded = serde_json::to_vec(&first).unwrap();
    let decoded: AnalysisStore = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(decoded.regions, first.regions);
}

#[test]
fn analysis_excludes_workspace_environment_and_mutating_place_statements_from_regions() {
    let source = "function y = f(x)\ny = x + 1;\ny(1) = 2;\nclear y;\ny = x + 3;\nend";
    let mir = lower_mir(source);
    let store = analyze_assembly(&mir);

    assert!(!store.regions.is_empty());
    for region in &store.regions {
        for operation in &region.operations {
            let body = mir
                .bodies
                .values()
                .find(|body| {
                    usize::try_from(operation.function.0)
                        .is_ok_and(|function| body.function.0 == function)
                })
                .unwrap();
            let block = body
                .blocks
                .iter()
                .find(|block| usize::try_from(operation.block).is_ok_and(|id| block.id.0 == id))
                .unwrap();
            let position = usize::try_from(operation.position).unwrap();
            assert!(matches!(
                block.statements[position].kind,
                MirStmtKind::Assign {
                    place: MirPlace::Local(_),
                    ..
                } | MirStmtKind::MultiAssign { .. }
                    | MirStmtKind::Expr(_)
            ));
        }
    }
}

#[test]
fn analysis_regions_preserve_branch_liveness_and_all_reachable_consumers() {
    let source = "function y = f(x, c)\na = x + 1;\nif c\n b = a * 2;\nelse\n b = a * 3;\nend\ny = b + 4;\nend";
    let mir = lower_mir(source);
    let store = analyze_assembly(&mir);

    let branch_input = store
        .regions
        .iter()
        .find(|region| {
            let consumer_blocks = region
                .future_consumers
                .iter()
                .map(|consumer| consumer.point.block)
                .collect::<std::collections::BTreeSet<_>>();
            !region.contract.live_out.is_empty() && consumer_blocks.len() >= 2
        })
        .expect("the value produced before the branch has consumers on both branch arms");
    assert!(branch_input
        .future_consumers
        .iter()
        .all(|consumer| branch_input.contract.live_out.contains(&consumer.value)));
    assert!(branch_input
        .future_consumers
        .windows(2)
        .all(|pair| pair[0] < pair[1]));
}

#[test]
fn analysis_regions_preserve_preexisting_loop_binding_on_zero_iteration_exit() {
    let source = "function z = f()\ny = 7;\nfor y = 1:0\nend\nz = y + 1;\nend";
    let mir = lower_mir(source);
    let body = mir.bodies.values().next().unwrap();
    let store = analyze_assembly(&mir);
    let y = body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| match &statement.kind {
            MirStmtKind::Assign {
                place: MirPlace::Local(local),
                value: MirRvalue::Use(MirOperand::Constant(MirConstant::Number(value))),
            } if value == "7" => Some(*local),
            _ => None,
        })
        .unwrap();
    let y = region_value(body, y);
    let initial_assignment_region = store
        .regions
        .iter()
        .find(|region| {
            region.operations.iter().any(|operation| {
                let block = body
                    .blocks
                    .iter()
                    .find(|block| u32::try_from(block.id.0).ok() == Some(operation.block))
                    .unwrap();
                let position = usize::try_from(operation.position).unwrap();
                matches!(
                    &block.statements[position].kind,
                    MirStmtKind::Assign {
                        place: MirPlace::Local(local),
                        value: MirRvalue::Use(MirOperand::Constant(MirConstant::Number(value))),
                    } if region_value(body, *local) == y && value == "7"
                )
            })
        })
        .unwrap();

    assert!(initial_assignment_region.contract.live_out.contains(&y));
    assert!(initial_assignment_region
        .future_consumers
        .iter()
        .any(|consumer| consumer.value == y));
}

#[test]
fn dataflow_joins_branch_assignment_as_maybe_assigned() {
    let mir = lower_mir("function y = f(c); if c; y = 1; end; end");
    let body = mir.bodies.values().next().unwrap();
    let store = analyze_assembly(&mir);
    let output = first_local_of_kind(body, MirLocalKind::Output);

    assert!(local_observations(body, &store, output)
        .any(|fact| fact.assignment == AssignmentFact::MaybeAssigned));
}

#[test]
fn analyze_assembly_populates_output_local_facts_by_semantic_id() {
    let mir = lower_mir("function y = f(c); if c; y = 1; end; end");
    let store = analyze_assembly(&mir);
    let body = mir.bodies.values().next().unwrap();
    let output_local = body
        .locals
        .iter()
        .find(|local| matches!(local.kind, MirLocalKind::Output))
        .unwrap()
        .id;

    assert!(local_observations(body, &store, output_local).any(|fact| fact.fact.is_some()));
}

#[test]
fn analyze_body_records_simple_numeric_local_and_binding_facts() {
    let (body, store) = analyze_single_body("function y = f(); y = 1; end");
    let output = first_local_of_kind(&body, MirLocalKind::Output);
    assert_eq!(
        final_local_fact(&body, &store, output).kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        })
    );
}

#[test]
fn analyze_body_records_simple_string_value_flow_fact() {
    let (body, store) = analyze_single_body("function y = f(); y = 'name'; end");
    let output = first_local_of_kind(&body, MirLocalKind::Output);
    let fact = final_local_fact(&body, &store, output);

    assert_eq!(fact.kind, ValueKindFact::Character);
    assert_eq!(
        fact.shape,
        ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(1), DimensionFact::Known(4)]
        }
    );
}

#[test]
fn analyze_body_records_function_handle_value_flow_fact() {
    let mir = lower_mir("function h = f(); h = @target; end\nfunction y = target(x); y = x; end");
    let store = analyze_assembly(&mir);
    let function_fact = store
        .program_points
        .iter()
        .flat_map(|point| &point.locals)
        .filter_map(|local| local.fact.as_ref())
        .find(|fact| matches!(fact.kind, ValueKindFact::Callable(_)))
        .unwrap();

    assert!(matches!(function_fact.kind, ValueKindFact::Callable(_)));
}

#[test]
fn analyze_body_records_tensor_and_cell_aggregate_facts() {
    let (tensor_body, tensor_store) = analyze_single_body("function y = f(); y = [1, 2]; end");
    let tensor_output = first_local_of_kind(&tensor_body, MirLocalKind::Output);
    let tensor_fact = final_local_fact(&tensor_body, &tensor_store, tensor_output);

    assert!(matches!(
        tensor_fact.kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        })
    ));
    assert_eq!(
        tensor_fact.shape,
        ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(1), DimensionFact::Known(2)]
        }
    );

    let (cell_body, cell_store) = analyze_single_body("function y = f(); y = {1, 2}; end");
    let cell_output = first_local_of_kind(&cell_body, MirLocalKind::Output);
    let cell_fact = final_local_fact(&cell_body, &cell_store, cell_output);

    assert!(matches!(cell_fact.kind, ValueKindFact::Cell(_)));
    assert_eq!(
        cell_fact.shape,
        ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(1), DimensionFact::Known(2)]
        }
    );
}

#[test]
fn analyze_body_applies_canonical_broadcast_matrix_and_range_rules() {
    let (body, store) =
        analyze_single_body("function y = f(); a = [1; 2]; b = [1, 2, 3]; y = a .* b; end");
    assert_eq!(
        output_fact(&body, &store).shape,
        ShapeFact::from(vec![Some(2), Some(3)])
    );

    let (body, store) = analyze_single_body("function y = f(); y = 1:2:7; end");
    assert_eq!(
        output_fact(&body, &store).shape,
        ShapeFact::from(vec![Some(1), Some(4)])
    );

    let (body, store) = analyze_single_body("function y = f(); y = -2:0.02:2; end");
    assert_eq!(
        output_fact(&body, &store).shape,
        ShapeFact::from(vec![Some(1), Some(201)])
    );

    let (body, store) = analyze_single_body("function y = f(s); y = 1:s:7; end");
    assert_eq!(
        output_fact(&body, &store).shape,
        ShapeFact::from(vec![Some(1), None])
    );
}

#[test]
fn analyze_body_applies_canonical_index_member_and_mutation_rules() {
    let (body, store) = analyze_single_body("function y = f(); a = [1, 2; 3, 4]; y = a(:, 1); end");
    assert_eq!(
        output_fact(&body, &store).shape,
        ShapeFact::from(vec![Some(2), Some(1)])
    );

    let (body, store) =
        analyze_single_body("function y = f(); c = {1, 2; 'x', 4}; y = c{2, 1}; end");
    assert_eq!(output_fact(&body, &store).kind, ValueKindFact::Character);

    let (body, store) = analyze_single_body("function y = f(); y = [1, 2, 3]; y(4) = 4; end");
    assert_eq!(
        output_fact(&body, &store).shape,
        ShapeFact::from(vec![Some(1), Some(4)])
    );

    let (body, store) = analyze_single_body(
        "function y = f(); s = struct{count = 1}; s.label = 'ok'; y = s.label; end",
    );
    assert_eq!(output_fact(&body, &store).kind, ValueKindFact::Character);

    let (body, store) = analyze_single_body("function y = f(); c{2} = 'created'; y = c{2}; end");
    assert_eq!(output_fact(&body, &store).kind, ValueKindFact::Character);

    let (body, store) = analyze_single_body("function y = f(); c{1,2} = 'created'; y = c; end");
    let created_cell = output_fact(&body, &store);
    assert!(matches!(created_cell.kind, ValueKindFact::Cell(_)));
    assert_eq!(created_cell.shape, ShapeFact::from(vec![Some(1), Some(2)]));

    let (body, store) = analyze_single_body("function y = f(c); c{2} = 'created'; y = c{2}; end");
    assert_eq!(output_fact(&body, &store).kind, ValueKindFact::Unknown);

    let (body, store) = analyze_single_body("function y = f(c); c{1,2} = 'created'; y = c; end");
    assert_eq!(output_fact(&body, &store).kind, ValueKindFact::Unknown);

    let (body, store) =
        analyze_single_body("function y = f(); c = 0; c{2} = 'created'; y = c{2}; end");
    assert_eq!(output_fact(&body, &store).kind, ValueKindFact::Unknown);

    let (body, store) =
        analyze_single_body("function y = f(); c = 0; c{1,2} = 'created'; y = c; end");
    assert!(!matches!(
        output_fact(&body, &store).kind,
        ValueKindFact::Cell(_)
    ));

    let (body, store) = analyze_single_body("function y = f(); s.c{2} = 'created'; y = s; end");
    assert!(!matches!(
        output_fact(&body, &store).kind,
        ValueKindFact::Cell(_)
    ));
}

#[test]
fn indexed_assignment_cannot_reuse_an_old_literal_shape_after_unknown_growth() {
    let (body, store) = analyze_single_body("function y = f(k); a = [1, 2]; a(k) = 7; y = a; end");
    let output = output_fact(&body, &store);
    assert_eq!(output.shape, ShapeFact::Unknown);
    assert!(matches!(
        output.kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        })
    ));

    let (body, store) = analyze_single_body("function y = f(); a = [1, 2]; a(2) = 7; y = a; end");
    assert_eq!(
        output_fact(&body, &store).shape,
        ShapeFact::from(vec![Some(1), Some(2)])
    );
    let (body, store) = analyze_single_body("function y = f(); a = [1, 2]; a(3) = 7; y = a; end");
    assert_eq!(
        output_fact(&body, &store).shape,
        ShapeFact::from(vec![Some(1), Some(3)])
    );
    let (body, store) = analyze_single_body("function y = f(); a = [1, 2]; a(1) = 2i; y = a; end");
    assert_eq!(
        output_fact(&body, &store).numeric().unwrap().domain,
        NumericDomain::Complex
    );
}

#[test]
fn indexed_assignment_does_not_infer_rhs_class_for_an_unknown_base() {
    let (body, store) = analyze_single_body("function y = f(); a(2) = uint8(7); y = a; end");
    assert_eq!(output_fact(&body, &store).kind, ValueKindFact::Unknown);
}

#[test]
fn subscript_chain_analysis_preserves_default_facts_and_defers_at_objects() {
    assert!(runmat_parser::parse("a = [1, 2]; y = a(1)(1);").is_err());
    for (source, expected_kind) in [
        (
            "function y = f(); a = [1, 2]; b = a(1); y = b(1); end",
            "numeric",
        ),
        (
            "function y = f(); s = struct{a = [1, 2]}; y = s.a(1); end",
            "numeric",
        ),
        (
            "function y = f(); c = {[1, 2]}; y = c{1}(1); end",
            "numeric",
        ),
    ] {
        let (body, store) = analyze_single_body(source);
        let output = output_fact(&body, &store);
        assert!(
            matches!(output.kind, ValueKindFact::Numeric(_)),
            "{expected_kind} fact was lost: {output:?}"
        );
        assert_eq!(output.shape, ShapeFact::Scalar);
        let function = store
            .functions
            .iter()
            .find(|analysis| analysis.function.0 as usize == body.function.0)
            .expect("function analysis");
        assert!(!function
            .effects
            .0
            .contains(&runmat_types::EffectKind::MaySuspend));
        assert!(!function
            .effects
            .0
            .contains(&runmat_types::EffectKind::Unknown));
    }

    let (body, store) =
        analyze_single_body("function y = f(); o = ?Point{x = [1, 2]}; y = o.x(1); end");
    let output = output_fact(&body, &store);
    assert_eq!(output.kind, ValueKindFact::Unknown);
    assert!(matches!(
        output.certainty,
        CertaintyFact::Dynamic(DynamicReason::DynamicDispatch)
    ));
    let function = store
        .functions
        .iter()
        .find(|analysis| analysis.function.0 as usize == body.function.0)
        .expect("function analysis");
    assert!(function
        .effects
        .0
        .contains(&runmat_types::EffectKind::MaySuspend));
    assert!(function
        .effects
        .0
        .contains(&runmat_types::EffectKind::Unknown));
}

#[path = "lowering/subscript_selector_parity.rs"]
mod subscript_selector_parity;

#[test]
fn analyze_body_records_binary_op_as_unknown_scalar_fact() {
    let (body, store) = analyze_single_body("function y = f(x); y = x + 1; end");
    let output = first_local_of_kind(&body, MirLocalKind::Output);
    let fact = final_local_fact(&body, &store, output);

    assert_eq!(fact.kind, ValueKindFact::Unknown);
    assert_eq!(fact.shape, ShapeFact::Unknown);
}

#[test]
fn analyze_body_joins_simple_facts_across_cfg_paths() {
    let (body, store) = analyze_single_body("function y = f(c); y = 1; if c; y = 's'; end; end");
    let output = first_local_of_kind(&body, MirLocalKind::Output);
    let fact = final_local_fact(&body, &store, output);

    assert_eq!(fact.kind, ValueKindFact::Unknown);
    assert_eq!(fact.shape, ShapeFact::Scalar);
}

#[test]
fn analyze_body_records_future_and_task_async_value_facts() {
    let mir = lower_mir(
        "function y = f(); fut = make(); task = spawn(fut); y = 1; end
async function y = make(); y = 1; end",
    );
    let store = analyze_assembly(&mir);
    let async_values: Vec<_> = store
        .program_points
        .iter()
        .flat_map(|point| &point.locals)
        .filter_map(|local| local.fact.as_ref())
        .filter_map(|fact| match &fact.kind {
            ValueKindFact::Execution(execution) => Some(execution),
            _ => None,
        })
        .collect();

    assert!(async_values
        .iter()
        .any(|fact| matches!(fact, ExecutionFact::Future { .. })));
    assert!(async_values
        .iter()
        .any(|fact| matches!(fact, ExecutionFact::Task { .. })));
}

#[test]
fn direct_spawn_of_anonymous_function_uses_function_handle_temp_operand() {
    let mir = lower_mir("function y = f(); task = spawn(@(x) x); y = 1; end");
    let store = analyze_assembly(&mir);
    let body = mir
        .bodies
        .values()
        .find(|body| {
            body.blocks
                .iter()
                .flat_map(|block| &block.statements)
                .any(|stmt| {
                    matches!(
                        stmt.kind,
                        MirStmtKind::Assign {
                            value: MirRvalue::Spawn(_),
                            ..
                        }
                    )
                })
        })
        .unwrap();

    let mut saw_handle_temp = false;
    let mut spawn_operand = None;
    for stmt in &body.blocks[0].statements {
        match &stmt.kind {
            MirStmtKind::Assign {
                place: MirPlace::Local(local),
                value:
                    MirRvalue::Use(MirOperand::FunctionHandle(CallableIdentity::AnonymousFunction(_))),
            } => saw_handle_temp = body.locals[local.0].kind == MirLocalKind::Temporary,
            MirStmtKind::Assign {
                value: MirRvalue::Spawn(operand),
                ..
            } => spawn_operand = Some(operand),
            _ => {}
        }
    }

    assert!(saw_handle_temp);
    assert!(matches!(spawn_operand, Some(MirOperand::Local(_))));

    let handle_local = body
        .locals
        .iter()
        .find_map(|local| {
            Some(local.id).filter(|_| {
                local.kind == MirLocalKind::Temporary
                    && matches!(
                        final_local_fact(body, &store, local.id).kind,
                        ValueKindFact::Callable(_)
                    )
            })
        })
        .unwrap();
    assert!(matches!(
        final_local_fact(body, &store, handle_local).kind,
        ValueKindFact::Callable(_)
    ));
    assert!(store.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RM-MIR0003"
            && diagnostic.message.contains("unknown spawn safety")
            && diagnostic.category.as_deref() == Some("spawn-safety")
    }));
}

#[test]
fn async_function_call_lowers_to_lazy_future_value() {
    let mir = lower_mir(
        "function t = caller(x); t = callee(x); end
async function y = callee(x); y = x; end",
    );
    let caller = mir
        .bodies
        .values()
        .find(|body| {
            body.blocks
                .iter()
                .flat_map(|block| &block.statements)
                .any(|stmt| {
                    matches!(
                        stmt.kind,
                        MirStmtKind::Assign {
                            value: MirRvalue::Future { .. },
                            ..
                        }
                    )
                })
        })
        .unwrap();

    assert!(caller
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|stmt| {
            matches!(
                &stmt.kind,
                MirStmtKind::Assign {
                    value: MirRvalue::Future { args, requested_outputs, syntax, .. },
                    ..
                } if args.len() == 1
                    && matches!(requested_outputs, runmat_hir::RequestedOutputCount::One)
                    && matches!(syntax, runmat_hir::CallSyntax::Plain)
            )
        }));
}

#[test]
fn remaining_semantic_expr_and_import_forms_lower_to_mir() {
    let mir = lower_mir("function y = f(x); y = x.field; end");
    let body = mir.bodies.values().next().unwrap();

    assert!(body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|stmt| {
            matches!(
                stmt.kind,
                MirStmtKind::Assign {
                    value: MirRvalue::Member { .. },
                    ..
                }
            )
        }));
}

#[test]
fn analyze_body_populates_local_facts_for_parameters() {
    let (body, store) = analyze_single_body("function y = f(x); y = x + 1; end");
    let parameter = first_local_of_kind(&body, MirLocalKind::Parameter);

    assert_eq!(
        final_local_fact(&body, &store, parameter).kind,
        ValueKindFact::Unknown
    );
}

#[test]
fn dataflow_widens_loop_assignment_as_maybe_assigned() {
    let mir = lower_mir("function y = f(c); while c; y = 1; end; end");
    let body = mir.bodies.values().next().unwrap();
    let store = analyze_assembly(&mir);
    let output = first_local_of_kind(body, MirLocalKind::Output);

    assert!(local_observations(body, &store, output)
        .any(|fact| fact.assignment == AssignmentFact::MaybeAssigned));
}

#[test]
fn diagnostics_report_unassigned_local_read() {
    let mir = lower_mir("function y = f(); z = y; y = 1; end");
    let diagnostics = analyze_assembly(&mir).diagnostics;

    assert!(diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RM-MIR0001"
            && diagnostic.category.as_deref() == Some("definite-assignment")
            && diagnostic.primary.span.start < diagnostic.primary.span.end
    }));
}

#[test]
fn diagnostics_report_maybe_assigned_local_read_after_branch() {
    let mir = lower_mir("function y = f(c); if c; y = 1; end; x = y; end");
    let diagnostics = analyze_assembly(&mir).diagnostics;

    assert!(diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-MIR0002"));
}

#[test]
fn catch_binding_is_assigned_only_on_the_catch_edge() {
    let inside = analyze_assembly(&lower_mir(
        "function y = f(); y = ''; try; error('boom'); catch e; y = e.message; end; end",
    ))
    .diagnostics;
    assert!(
        inside
            .iter()
            .all(|diagnostic| diagnostic.severity != runmat_hir::HirDiagnosticSeverity::Error),
        "{inside:#?}"
    );

    let after = analyze_assembly(&lower_mir(
        "function y = f(); try; y = 1; catch e; y = 2; end; z = e.message; end",
    ))
    .diagnostics;
    assert!(after
        .iter()
        .any(|diagnostic| matches!(diagnostic.code.as_str(), "RM-MIR0001" | "RM-MIR0002")));
}

#[test]
fn definite_assignment_uses_proven_nonempty_for_backedge_only() {
    let cases = [
        (
            "function y = f(); parfor k = 1:3; g(k) = k; end; y = g; end",
            false,
        ),
        (
            "function y = f(); parfor k = 3:1; g(k) = k; end; y = g; end",
            true,
        ),
        (
            "function y = f(n); parfor k = 1:n; g(k) = k; end; y = g; end",
            true,
        ),
        (
            "function y = f(); parfor k = 1:3; tmp = k; end; y = tmp; end",
            true,
        ),
        (
            "function y = f(); for k = 1:3; g(k) = k^2; end; y = g; end",
            false,
        ),
        (
            "function y = f(); for k = 3:1; g(k) = k^2; end; y = g; end",
            true,
        ),
        (
            "function y = f(n); for k = 1:n; g(k) = k^2; end; y = g; end",
            true,
        ),
        (
            "function y = f(c); for k = 1:3; if c; break; end; g(k) = k; end; y = g; end",
            true,
        ),
        (
            "function y = f(c); for k = 1:3; if c; continue; end; g(k) = k; end; y = g; end",
            true,
        ),
        (
            "function y = f(c); for k = 1:3; if c; g(k) = k; end; end; y = g; end",
            true,
        ),
        (
            "function y = f(); for j = 1:2; for k = 1:3; g(j,k) = j+k; end; end; y = g; end",
            false,
        ),
        (
            "function y = f(n); for j = 1:2; for k = 1:n; g(j,k) = j+k; end; end; y = g; end",
            true,
        ),
    ];
    for (source, expect_unassigned) in cases {
        let diagnostics = analyze_assembly(&lower_mir(source)).diagnostics;
        let has_unassigned = diagnostics
            .iter()
            .any(|diagnostic| matches!(diagnostic.code.as_str(), "RM-MIR0001" | "RM-MIR0002"));
        assert_eq!(
            has_unassigned, expect_unassigned,
            "{source}: {diagnostics:#?}"
        );
    }
}

#[test]
fn diagnostics_do_not_report_assigned_locals_in_short_circuit_temps() {
    let mir = lower_mir(
        "frameSkip = 4; nSteps = 10; for n = 1:nSteps; if mod(n, frameSkip) == 0 || n == nSteps; x = n; end; end",
    );
    let diagnostics = analyze_assembly(&mir).diagnostics;

    assert!(
        !diagnostics
            .iter()
            .any(|diagnostic| matches!(diagnostic.code.as_str(), "RM-MIR0001" | "RM-MIR0002")),
        "assigned locals should not produce definite-assignment diagnostics: {diagnostics:#?}"
    );
}

#[test]
fn dotted_call_argument_preparation_obeys_its_internal_definition_order() {
    let source = "function run(testCase); testCase.verifyEqual(helper() + dependency(), 42); end\nfunction value = helper(); value = 40; end\nfunction value = dependency(); value = 2; end";
    let diagnostics = analyze_assembly(&lower_mir(source)).diagnostics;

    assert!(
        !diagnostics
            .iter()
            .any(|diagnostic| matches!(diagnostic.code.as_str(), "RM-MIR0001" | "RM-MIR0002")),
        "ordered dotted-call argument temporaries are initialized before use: {diagnostics:#?}"
    );

    let unassigned = analyze_assembly(&lower_mir(
        "function run(flag); if flag; testCase = 1; end; testCase.verifyEqual(helper(), 42); end\nfunction value = helper(); value = 42; end",
    ))
    .diagnostics;
    assert!(unassigned
        .iter()
        .any(|diagnostic| matches!(diagnostic.code.as_str(), "RM-MIR0001" | "RM-MIR0002")));
}

#[test]
fn summary_records_function_outputs_and_store_entry() {
    let mir = lower_mir("function y = f(x); y = x; end");
    let body = mir.bodies.values().next().unwrap();

    assert_eq!(body.abi.fixed_inputs.len(), 1);
    assert_eq!(body.abi.fixed_outputs.len(), 1);
    assert!(body.abi.implicit_nargin.is_some());
    assert!(body.abi.implicit_nargout.is_some());
}

#[test]
fn call_abi_seeds_implicit_counts_and_empty_varargout_without_seeding_fixed_outputs() {
    let source =
        "function varargout = f(varargin); copy = varargout; count = nargin + nargout; end";
    let mir = lower_mir(source);
    let body = mir.bodies.values().next().expect("function body");
    let store = analyze_assembly(&mir);
    assert!(
        !store
            .diagnostics
            .iter()
            .any(|diagnostic| matches!(diagnostic.code.as_str(), "RM-MIR0001" | "RM-MIR0002")),
        "ABI-installed values are assigned at entry: {:#?}",
        store.diagnostics
    );
    let varargout = body.abi.varargout.expect("variadic output binding");
    let local = body
        .locals
        .iter()
        .find(|local| local.binding == Some(varargout))
        .expect("variadic output local");
    let fact = final_local_fact(body, &store, local.id);
    assert!(matches!(fact.kind, ValueKindFact::Cell(_)));
    assert_eq!(fact.shape, ShapeFact::from(vec![Some(1), Some(0)]));

    let diagnostics =
        analyze_assembly(&lower_mir("function y = f(); z = y; y = 1; end")).diagnostics;
    assert!(diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-MIR0001"));
}

#[test]
fn implicit_abi_counts_are_initialized_in_named_and_anonymous_frames() {
    for source in [
        "function y = f(x); y = nargin + nargout; end",
        "function varargout = f(x); operation = @(v) deal(v, v+1); [varargout{1:nargout}] = operation(x); end",
    ] {
        let diagnostics = analyze_assembly(&lower_mir(source)).diagnostics;
        assert!(
            !diagnostics.iter().any(|diagnostic| matches!(
                diagnostic.code.as_str(),
                "RM-MIR0001" | "RM-MIR0002"
            )),
            "{source}: {diagnostics:#?}"
        );
    }
    let diagnostics = analyze_assembly(&lower_mir(
        "function y = f(x); if x; unassigned = 1; end; y = unassigned + nargout; end",
    ))
    .diagnostics;
    assert!(diagnostics
        .iter()
        .any(|diagnostic| matches!(diagnostic.code.as_str(), "RM-MIR0001" | "RM-MIR0002")));
}

#[test]
fn summary_preserves_variadic_function_abi() {
    let mut mir = lower_mir("function varargout = f(x, varargin); varargout = varargin; end");
    let body = mir.bodies.values().next().unwrap();

    assert_eq!(body.abi.fixed_inputs.len(), 2);
    assert_eq!(body.abi.varargin, Some(body.abi.fixed_inputs[1]));
    assert_eq!(body.abi.fixed_outputs.len(), 1);
    assert_eq!(body.abi.varargout, Some(body.abi.fixed_outputs[0]));

    let x = body.abi.fixed_inputs[0];
    let pending = FunctionInputLayout::checked(
        body.function,
        vec![FunctionInputTarget::Ignore, FunctionInputTarget::Bind(x)],
        0,
        body.abi.varargin,
    )
    .unwrap();
    let projected = mir.project_ordered_function_inputs(&pending).unwrap();
    assert_eq!(projected.targets().fixed().len(), 2);
    let rest = projected
        .targets()
        .varargin()
        .expect("variadic parameter local");
    assert_eq!(body.locals[rest.0].binding, body.abi.varargin);
    assert_eq!(projected.targets().bound_positions().count(), 1);
    assert!(projected.validations().iter().all(Option::is_none));
    let function = body.function;
    let legacy_abi = serde_json::to_string(&body.abi).unwrap();
    assert_eq!(
        legacy_abi,
        format!(
            r#"{{"fixed_inputs":{},"varargin":{},"fixed_outputs":{},"varargout":{},"implicit_nargin":{},"implicit_nargout":{}}}"#,
            serde_json::to_string(&body.abi.fixed_inputs).unwrap(),
            serde_json::to_string(&body.abi.varargin).unwrap(),
            serde_json::to_string(&body.abi.fixed_outputs).unwrap(),
            serde_json::to_string(&body.abi.varargout).unwrap(),
            serde_json::to_string(&body.abi.implicit_nargin).unwrap(),
            serde_json::to_string(&body.abi.implicit_nargout).unwrap(),
        )
    );
    let body = mir.bodies.get_mut(&function).unwrap();
    body.abi.ordered_inputs = runmat_types::OrderedFunctionInputs::from_layout(&pending);
    mir.verify_retained_ordered_function_inputs().unwrap();
    assert_eq!(
        mir.retained_ordered_function_inputs(function)
            .unwrap()
            .unwrap()
            .targets()
            .varargin(),
        Some(rest)
    );
    mir.bodies
        .get_mut(&function)
        .unwrap()
        .abi
        .fixed_inputs
        .swap(0, 1);
    assert!(mir
        .verify_retained_ordered_function_inputs()
        .unwrap_err()
        .contains("varargin"));
}

#[test]
fn ordered_input_projection_keeps_mir_bindings_and_validation_at_source_ordinals() {
    use FunctionInputTarget::{Bind, Ignore};
    let mir = lower_mir(
        "function y = f(x, last)\narguments\nx (2,3) double\nlast = 1\nend\ny = x + last;\nend",
    );
    let body = mir.bodies.values().next().unwrap();
    let function = body.function;
    let [x, last] = body.abi.fixed_inputs.as_slice() else {
        panic!("two lexical parameters")
    };
    let (x, last) = (*x, *last);
    let source_targets = vec![Ignore, Bind(x), Ignore, Bind(last)];
    let ordered = |minimum| {
        FunctionInputLayout::checked(function, source_targets.clone(), minimum, None).unwrap()
    };
    let before = serde_json::to_vec(&mir).unwrap();
    let projected = mir.project_ordered_function_inputs(&ordered(2)).unwrap();
    assert!(std::ptr::eq(projected.body(), body));
    let actual = projected.targets();
    assert_eq!(actual.minimum_fixed(), 2);
    assert_eq!(actual.fixed().len(), 4);
    assert_eq!(actual.fixed()[0], Ignore);
    assert_eq!(actual.fixed()[2], Ignore);
    assert_eq!(
        body.locals
            .iter()
            .filter(|local| local.kind == MirLocalKind::Parameter)
            .count(),
        2,
    );
    let facts = [
        "ignored head",
        "required x",
        "ignored middle",
        "optional last",
    ];
    assert_eq!(
        actual
            .bound_positions()
            .map(|(ordinal, local)| { (ordinal, body.locals[local.0].binding, facts[ordinal]) })
            .collect::<Vec<_>>(),
        [(1, Some(x), "required x"), (3, Some(last), "optional last")],
    );
    let [None, Some(required), None, Some(optional)] = projected.validations() else {
        panic!("the validation indexes must retain both ignored positions");
    };
    assert_eq!(required.binding, x);
    assert!(required.default_value.is_none());
    assert_eq!(optional.binding, last);
    assert!(optional.default_value.is_some());
    assert_eq!(serde_json::to_vec(&mir).unwrap(), before);
    let decoded: runmat_mir::MirAssembly = serde_json::from_slice(&before).unwrap();
    assert_eq!(serde_json::to_vec(&decoded).unwrap(), before);
    assert!(decoded
        .retained_ordered_function_inputs(function)
        .unwrap()
        .is_none());
    decoded.verify_legacy_function_inputs().unwrap();

    assert_eq!(
        FunctionInputLayout::checked(function, source_targets.clone(), 1, None),
        Err(FunctionInputLayoutError::MinimumEndsAtIgnored),
    );
    assert_eq!(
        FunctionInputLayout::checked(function, vec![Bind(x), Ignore, Bind(x)], 0, None),
        Err(FunctionInputLayoutError::DuplicateFixedTarget),
    );
    assert_eq!(
        FunctionInputLayout::checked(function, vec![Bind(x)], 0, Some(x)),
        Err(FunctionInputLayoutError::VariadicTargetIsFixed),
    );
    assert!(mir
        .project_ordered_function_inputs(&ordered(4))
        .unwrap_err()
        .contains("minimum"));
    let other_owner =
        FunctionInputLayout::checked(FunctionId(usize::MAX), source_targets.clone(), 2, None)
            .unwrap();
    assert!(mir
        .project_ordered_function_inputs(&other_owner)
        .unwrap_err()
        .contains("body owner"));

    let mut invalid = mir.clone();
    invalid
        .functions
        .get_mut(&function)
        .unwrap()
        .argument_validations
        .swap(0, 1);
    assert!(invalid
        .project_ordered_function_inputs(&ordered(2))
        .unwrap_err()
        .contains("validation"));
    let mut retained = mir.clone();
    retained
        .bodies
        .get_mut(&function)
        .unwrap()
        .abi
        .ordered_inputs = runmat_types::OrderedFunctionInputs::from_layout(&ordered(2));
    let bytes = serde_json::to_vec(&retained).unwrap();
    assert_ne!(bytes, before);
    let retained: runmat_mir::MirAssembly = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(serde_json::to_vec(&retained).unwrap(), bytes);
    assert!(retained
        .verify_legacy_function_inputs()
        .unwrap_err()
        .contains("ordered executable"));
    retained.verify_retained_ordered_function_inputs().unwrap();
    assert_eq!(
        retained
            .retained_ordered_function_inputs(function)
            .unwrap()
            .unwrap()
            .targets(),
        actual,
    );
    let competing =
        FunctionInputLayout::checked(function, vec![Ignore, Bind(x), Bind(last), Ignore], 2, None)
            .unwrap();
    assert!(retained
        .project_ordered_function_inputs(&competing)
        .unwrap_err()
        .contains("retained declaration"));

    let abi = &retained.bodies[&function].abi;
    for invalid in [
        serde_json::Value::Null,
        serde_json::json!([[0, 2], 2]),
        serde_json::json!({"ignored":[],"minimum_fixed":2}),
        serde_json::json!({"ignored":[0,0],"minimum_fixed":2}),
        serde_json::json!({"ignored":[2,0],"minimum_fixed":2}),
        serde_json::json!({"ignored":[0,2],"minimum_fixed":2,"bindings":[0,1]}),
    ] {
        let mut encoded = serde_json::to_value(abi).unwrap();
        encoded["ordered_inputs"] = invalid;
        assert!(serde_json::from_value::<runmat_types::FunctionAbi>(encoded).is_err());
    }
    let mut wrong_minimum = retained.clone();
    wrong_minimum
        .bodies
        .get_mut(&function)
        .unwrap()
        .abi
        .ordered_inputs = runmat_types::OrderedFunctionInputs::from_layout(&ordered(4));
    assert!(wrong_minimum
        .verify_retained_ordered_function_inputs()
        .unwrap_err()
        .contains("minimum"));
    let mut wrong_ordinal = retained.clone();
    let mut encoded = serde_json::to_value(abi).unwrap();
    encoded["ordered_inputs"]["ignored"] = serde_json::json!([3, 100_000_000]);
    wrong_ordinal.bodies.get_mut(&function).unwrap().abi = serde_json::from_value(encoded).unwrap();
    assert!(wrong_ordinal
        .verify_retained_ordered_function_inputs()
        .unwrap_err()
        .contains("ordinal"));
    let mut wrong_owner = retained.clone();
    wrong_owner.bodies.get_mut(&function).unwrap().function = FunctionId(usize::MAX);
    assert!(wrong_owner
        .verify_retained_ordered_function_inputs()
        .unwrap_err()
        .contains("body owner"));

    let mut invalid = retained;
    invalid
        .bodies
        .get_mut(&function)
        .unwrap()
        .locals
        .iter_mut()
        .find(|local| local.binding == Some(x))
        .unwrap()
        .kind = MirLocalKind::Capture;
    assert!(invalid
        .verify_retained_ordered_function_inputs()
        .unwrap_err()
        .contains("parameter local"));
}

#[test]
fn summary_records_requested_output_call_facts() {
    let mir = lower_mir("function y = f(varargin); [a, b] = g(varargin{:}); y = a; end");
    let body = mir.bodies.values().next().unwrap();
    let call = first_call(body);

    assert!(matches!(
        call.requested_outputs,
        runmat_hir::RequestedOutputCount::Exactly(2)
    ));
    assert_eq!(call.args.len(), 1);
    assert_eq!(
        call.args
            .iter()
            .filter(|arg| matches!(arg, runmat_mir::MirCallArg::CapturedSequence(_)))
            .count(),
        1
    );
    assert!(matches!(call.async_behavior, AsyncBehaviorFact::MaySuspend));
}

#[test]
fn summary_records_unresolved_calls_in_call_facts() {
    let mir = lower_mir("function y = f(x); y = unresolved_target(x); end");
    let body = mir.bodies.values().next().unwrap();
    let call = first_call(body);
    assert!(matches!(
        call.callee,
        MirCallee::Dynamic(_)
            | MirCallee::Static(
                CallableIdentity::DynamicName(_) | CallableIdentity::ExternalName(_)
            )
    ));
}

#[test]
fn summary_records_spawn_operands_without_call_facts() {
    let mir = lower_mir("function y = f(g); y = spawn(g); end");
    let body = mir.bodies.values().next().unwrap();
    assert!(body
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .any(|stmt| matches!(
            stmt.kind,
            MirStmtKind::Assign {
                value: MirRvalue::Spawn(_),
                ..
            }
        )));
}

#[test]
fn analyze_assembly_rejects_spawned_future_with_mutable_lexical_capture() {
    let mir = lower_mir(
        "function y = outer(); acc = 0; async function z = bump(); acc = acc + 1; z = acc; end; fut = bump(); task = spawn(fut); y = acc; end",
    );

    let store = analyze_assembly(&mir);
    assert!(store.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RM-MIR0003" && diagnostic.category.as_deref() == Some("spawn-safety")
    }));
    assert!(store.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RM-MIR0003"
            && diagnostic.message.contains("mutates a lexical capture")
            && diagnostic.category.as_deref() == Some("spawn-safety")
    }));
}

#[test]
fn analyze_assembly_rejects_spawned_future_with_lexical_capture_read() {
    let mir = lower_mir(
        "function y = outer(); acc = 1; async function z = read_acc(); z = acc; end; fut = read_acc(); task = spawn(fut); y = acc; end",
    );

    let store = analyze_assembly(&mir);
    assert!(store.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RM-MIR0003"
            && diagnostic.message.contains("mutates a lexical capture")
            && diagnostic.category.as_deref() == Some("spawn-safety")
    }));
}

#[test]
fn spawn_safety_uses_future_target_visible_at_spawn_site() {
    let mir = lower_mir(
        "function y = outer(); cap = 1; async function z = safe(); z = 1; end; async function z = unsafe(); z = cap; end; fut = safe(); task = spawn(fut); fut = unsafe(); y = cap; end",
    );

    let store = analyze_assembly(&mir);
    assert!(mir
        .bodies
        .values()
        .flat_map(|body| body.blocks.iter())
        .flat_map(|block| block.statements.iter())
        .any(|stmt| matches!(
            stmt.kind,
            MirStmtKind::Assign {
                value: MirRvalue::Spawn(_),
                ..
            }
        )));
    assert!(!store.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RM-MIR0003" && diagnostic.category.as_deref() == Some("spawn-safety")
    }));
}

#[test]
fn spawn_safety_joins_future_targets_across_cfg_paths() {
    let mir = lower_mir(
        "function y = outer(c); cap = 1; async function z = safe(); z = 1; end; async function z = unsafe(); z = cap; end; if c; fut = safe(); else; fut = unsafe(); end; task = spawn(fut); y = cap; end",
    );

    let store = analyze_assembly(&mir);
    assert!(store.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RM-MIR0003"
            && diagnostic.message.contains("mutates a lexical capture")
            && diagnostic.category.as_deref() == Some("spawn-safety")
    }));
}

#[test]
fn analyze_assembly_rejects_spawn_after_overwriting_runtime_future_input() {
    // A parameter may carry a future with an issued runtime owner. A numeric
    // overwrite must discard that provenance rather than inherit its admission.
    let mir = lower_mir("function y = f(g); g = 1; y = spawn(g); end");

    let store = analyze_assembly(&mir);
    assert!(store.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RM-MIR0003"
            && diagnostic.message.contains("unknown spawn safety")
            && diagnostic.category.as_deref() == Some("spawn-safety")
    }));
}

#[test]
fn dataflow_marks_spawn_as_task_handle_even_when_safety_diagnostic_rejects_target() {
    let mir = lower_mir("function y = f(); task = spawn(@(x) x); y = 1; end");
    let store = analyze_assembly(&mir);

    assert!(store
        .program_points
        .iter()
        .flat_map(|point| &point.locals)
        .filter_map(|local| local.fact.as_ref())
        .any(|fact| matches!(
            fact.kind,
            ValueKindFact::Execution(ExecutionFact::Task { .. })
        )));
    assert!(store.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RM-MIR0003" && diagnostic.category.as_deref() == Some("spawn-safety")
    }));
}

#[test]
fn analyze_assembly_populates_store_products_by_function() {
    let mir = lower_mir("async function y = f(g, x); t = spawn(g); await(t); y = x; end");

    let body = mir.bodies.values().next().unwrap();
    let spawn_count = body
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter(|stmt| {
            matches!(
                stmt.kind,
                MirStmtKind::Assign {
                    value: MirRvalue::Spawn(_),
                    ..
                }
            )
        })
        .count();
    assert_eq!(spawn_count, 1);
}

#[test]
fn analyze_assembly_scopes_program_point_facts_by_function() {
    let mir = lower_mir("function y = f(x); y = x; end\nfunction z = g(a); z = a; end");

    let store = analyze_assembly(&mir);
    let expected_locals: usize = mir.bodies.values().map(|body| body.locals.len()).sum();

    assert_eq!(store.local_value_count(None), expected_locals);
    for body in mir.bodies.values() {
        for local in &body.locals {
            assert!(local_observations(body, &store, local.id).next().is_some());
        }
    }
}

#[test]
fn analyze_assembly_collects_structured_diagnostics() {
    let mir = lower_mir("function y = f(c); if c; y = 1; end; z = y; end");

    let store = analyze_assembly(&mir);

    assert!(store
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-MIR0002"
            && diagnostic.category.as_deref() == Some("definite-assignment")
            && diagnostic.help.as_deref()
                == Some("assign this local on every control-flow path before reading it")));
}

#[test]
fn zero_output_call_accepts_expanded_input_arguments() {
    let source = "function y = f(C); fprintf('%g', C{1}); y = 1; end";
    let lowered = lower_mir(source);
    let body = lowered.bodies.values().next().unwrap();
    assert!(matches!(
        first_call(body).requested_outputs,
        RequestedOutputCount::Zero
    ));
    assert!(body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|stmt| {
            matches!(
                stmt.kind,
                MirStmtKind::CaptureSequence {
                    source: MirExpansionSource::CellContents { .. },
                    ..
                }
            )
        }));
    let diagnostics = analyze_assembly(&lowered).diagnostics;
    assert!(diagnostics
        .iter()
        .all(|diagnostic| diagnostic.code != "RM-MIR0004"));

    // A direct MIR expansion has the same argument/output distinction as a
    // captured source sequence. Output count describes the call result only.
    let mut mir = lower_mir("function y = f(x); y = x; end");
    let body = mir.bodies.values_mut().next().unwrap();
    let local = first_local_of_kind(body, MirLocalKind::Parameter);
    body.blocks[0].statements[0].kind = MirStmtKind::Expr(MirRvalue::Call(runmat_mir::MirCall {
        callee: MirCallee::Static(CallableIdentity::ExternalName(runmat_hir::QualifiedName(
            vec![runmat_hir::SymbolName("sink".into())],
        ))),
        args: vec![MirCallArg::Expansion(MirExpansionSource::ReturnedOutputs(
            MirOperand::Local(local),
        ))],
        arg_spans: vec![runmat_hir::Span::default()],
        syntax: runmat_hir::CallSyntax::Plain,
        requested_outputs: runmat_hir::RequestedOutputCount::Zero,
        fallback_policy: runmat_hir::CallableFallbackPolicy::ExternalBoundary,
        workspace_first_name: None,
        statement_echo: false,
        bare_identifier: false,
        local_script_secret: None,
        authored_arguments: None,
        async_behavior: runmat_mir::AsyncBehaviorFact::MaySuspend,
        effects: runmat_builtins::BuiltinEffects::unknown(),
        workspace_effect: None,
        environment_effect: None,
        purity: runmat_builtins::BuiltinPurity::Impure,
        semantic_kind: runmat_builtins::BuiltinSemanticKind::General,
    }));

    let store = analyze_assembly(&mir);

    assert!(store
        .diagnostics
        .iter()
        .all(|diagnostic| diagnostic.code != "RM-MIR0004"));
}

#[test]
fn callable_position_keeps_captured_sequence_for_runtime_cardinality() {
    let ast = runmat_parser::parse("function y = f(C); y = feval(C{1}, 2); end").unwrap();
    let hir = lower(&ast, &LoweringContext::empty()).unwrap();
    let mir = lower_assembly(&hir.assembly).unwrap();
    let call = first_call(mir.bodies.values().next().unwrap());
    assert!(matches!(call.args[0], MirCallArg::CapturedSequence(_)));
    assert_eq!(call.args.len(), 2);
}

#[test]
fn analysis_store_diagnostics_serialize_with_store() {
    let mir = lower_mir(
        "async function y = f(c, g); if c; y = 1; end; t = spawn(g); await(t); z = y; end",
    );
    let store = analyze_assembly(&mir);

    let json = serde_json::to_string(&store).unwrap();
    let roundtrip: AnalysisStore = serde_json::from_str(&json).unwrap();

    assert!(json.contains("RM-MIR0002"));
    assert!(json.contains("definite-assignment"));
    assert_eq!(roundtrip, store);
    assert!(!roundtrip.program_points.is_empty());
}

#[test]
fn await_statement_lowers_to_await_terminator_with_resume_block() {
    let mir = lower_mir("async function y = f(g); await(g); y = 1; end");
    let body = mir.bodies.values().next().unwrap();

    let MirTerminatorKind::Await { resume, .. } = body.blocks[0].terminator.kind else {
        panic!("expected await terminator");
    };
    assert_eq!(resume, body.blocks[1].id);
    // `await(g);` resumes by assigning its result to ans (a semicolon hides
    // display only), then runs `y = 1`.
    assert!(matches!(
        body.blocks[1]
            .statements
            .last()
            .map(|statement| &statement.kind),
        Some(MirStmtKind::Assign { .. })
    ));
    assert!(matches!(
        body.blocks[1].terminator.kind,
        MirTerminatorKind::Return(_)
    ));
}

#[test]
fn await_assignment_lowers_to_result_place() {
    let mir = lower_mir("async function y = f(g); y = await(g); end");
    let body = mir.bodies.values().next().unwrap();

    let MirTerminatorKind::Await { result, resume, .. } = &body.blocks[0].terminator.kind else {
        panic!("expected await terminator");
    };
    assert!(matches!(result, Some(MirPlace::Local(_))));
    assert_eq!(*resume, body.blocks[1].id);
}

#[test]
fn nested_await_expression_lowers_to_temp_and_resume_block() {
    let mir = lower_mir("async function y = f(g); y = 1 + await(g); end");
    let body = mir.bodies.values().next().unwrap();

    let MirTerminatorKind::Await { result, resume, .. } = &body.blocks[0].terminator.kind else {
        panic!("expected await terminator");
    };
    assert!(matches!(result, Some(MirPlace::Local(_))));
    let resume_block = body
        .blocks
        .iter()
        .find(|block| block.id == *resume)
        .unwrap();
    assert!(resume_block.statements.iter().any(|stmt| matches!(
        stmt.kind,
        MirStmtKind::Assign {
            value: MirRvalue::Binary(_, _, _),
            ..
        }
    )));
}

#[test]
fn await_lowering_materializes_left_expression_siblings_before_suspension() {
    let mir = lower_mir("async function y = f(t); y = side_effect() + await(t); end");
    let body = mir.bodies.values().next().unwrap();
    let entry = body
        .blocks
        .iter()
        .find(|block| matches!(block.terminator.kind, MirTerminatorKind::Await { .. }))
        .unwrap();
    assert!(entry.statements.iter().any(|statement| matches!(
        statement.kind,
        MirStmtKind::Assign {
            value: MirRvalue::Call(_),
            ..
        }
    )));
    let call_count = body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter(|statement| {
            matches!(
                statement.kind,
                MirStmtKind::Assign {
                    value: MirRvalue::Call(_),
                    ..
                }
            )
        })
        .count();
    assert_eq!(call_count, 1);
}

#[test]
fn await_in_assignment_selector_preserves_prior_selector_order() {
    let mir = lower_mir("async function y = f(a,t); a(side_effect(), await(t)) = 1; y = a; end");
    let body = mir.bodies.values().next().unwrap();
    let entry = body
        .blocks
        .iter()
        .find(|block| matches!(block.terminator.kind, MirTerminatorKind::Await { .. }))
        .unwrap();
    assert!(entry.statements.iter().any(|statement| matches!(
        statement.kind,
        MirStmtKind::Assign {
            value: MirRvalue::Call(_),
            ..
        }
    )));
    let call_count = body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter(|statement| {
            matches!(
                statement.kind,
                MirStmtKind::Assign {
                    value: MirRvalue::Call(_),
                    ..
                }
            )
        })
        .count();
    assert_eq!(call_count, 1);
}

#[test]
fn short_circuit_rhs_await_remains_behind_its_branch() {
    for source in [
        "async function y = f(t); y = false && await(t); end",
        "async function y = f(t); y = true || await(t); end",
        "async function y = f(t); y = true && await(t); end",
        "async function y = f(t); y = false || await(t); end",
    ] {
        let mir = lower_mir(source);
        let body = mir.bodies.values().next().unwrap();
        assert!(matches!(
            body.blocks[0].terminator.kind,
            MirTerminatorKind::Branch { .. }
        ));
        assert_eq!(
            body.blocks
                .iter()
                .filter(|block| matches!(block.terminator.kind, MirTerminatorKind::Await { .. }))
                .count(),
            1
        );
    }
}

#[test]
fn later_elseif_await_is_owned_by_the_selected_else_branch() {
    let mir = lower_mir(
        "async function y = f(t); if true; y = 1; elseif await(t); y = 2; else; y = 3; end; end",
    );
    let body = mir.bodies.values().next().unwrap();
    assert!(matches!(
        body.blocks[0].terminator.kind,
        MirTerminatorKind::Branch { .. }
    ));
    assert_eq!(
        body.blocks
            .iter()
            .filter(|block| matches!(block.terminator.kind, MirTerminatorKind::Await { .. }))
            .count(),
        1
    );
}

#[test]
fn nested_short_circuit_awaits_share_one_downstream_continuation() {
    let mir = lower_mir(
        "async function y = f(a,b,t,u); y = (a && await(t)) + (b || await(u)); y = y + 1; end",
    );
    let body = mir.bodies.values().next().unwrap();
    assert_eq!(
        body.blocks
            .iter()
            .filter(|block| matches!(block.terminator.kind, MirTerminatorKind::Await { .. }))
            .count(),
        2
    );
    assert!(
        body.blocks.len() <= 12,
        "unexpected CFG growth: {} blocks",
        body.blocks.len()
    );
    let output = first_local_of_kind(body, MirLocalKind::Output);
    let output_stores = body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter(|statement| {
            matches!(
                statement.kind,
                MirStmtKind::Assign {
                    place: MirPlace::Local(local),
                    ..
                } if local == output
            )
        })
        .count();
    assert_eq!(output_stores, 2, "downstream statement was duplicated");
}

#[test]
fn while_condition_await_backedge_reenters_the_pre_await_header() {
    for source in [
        "async function y = f(t); y = 0; while await(t); y = y + 1; end; end",
        "async function y = f(t); y = 0; while y < 2 && await(t); y = y + 1; end; end",
    ] {
        let mir = lower_mir(source);
        let body = mir.bodies.values().next().unwrap();
        assert!(body
            .blocks
            .iter()
            .any(|block| matches!(block.terminator.kind, MirTerminatorKind::Await { .. })));
        let MirTerminatorKind::Goto(repeat_header) = body.blocks[0].terminator.kind else {
            panic!("{source}: statements before the loop must lead to a dedicated header")
        };
        assert!(
            body.blocks
                .iter()
                .filter(|block| matches!(
                    block.terminator.kind,
                    MirTerminatorKind::Goto(target) if target == repeat_header
                ))
                .count()
                >= 2,
            "{source}: repeat header {:?}, terminators {:?}",
            repeat_header,
            body.blocks
                .iter()
                .map(|block| (&block.id, &block.terminator.kind))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn dataflow_marks_await_assignment_output_definitely_assigned() {
    let mir = lower_mir("async function y = f(g); y = await(g); end");
    let body = mir.bodies.values().next().unwrap();
    let store = analyze_assembly(&mir);
    let output = first_local_of_kind(body, MirLocalKind::Output);

    assert!(local_observations(body, &store, output).any(|fact| {
        fact.assignment == AssignmentFact::DefinitelyAssigned && fact.fact.is_some()
    }));
}

#[test]
fn global_statement_lowers_to_workspace_effect() {
    let mir = lower_mir("function y = f(); global g; y = 1; end");
    let body = mir.bodies.values().next().unwrap();

    assert!(matches!(
        body.blocks[0].statements[0].kind,
        MirStmtKind::WorkspaceEffect {
            effect: runmat_hir::WorkspaceEffect::MutatesGlobal,
            ..
        }
    ));
    let global_local = match &body.blocks[0].statements[0].kind {
        MirStmtKind::WorkspaceEffect { bindings, .. } => bindings[0],
        _ => unreachable!(),
    };
    assert!(body.locals[global_local.0].binding.is_some());
    assert!(body.blocks[0].statements.iter().any(|stmt| matches!(
        stmt.kind,
        MirStmtKind::WorkspaceEffect {
            effect: runmat_hir::WorkspaceEffect::MutatesGlobal,
            ..
        }
    )));
}

#[test]
fn analysis_store_publishes_source_position_facts_after_each_statement() {
    let mir = lower_mir("function y = f(); y = 1; y = \"next\"; end");
    let body = mir.bodies.values().next().expect("body");
    let store = analyze_assembly(&mir);
    let output = first_local_of_kind(body, MirLocalKind::Output);
    let function = ProgramFunctionId(u32::try_from(body.function.0).expect("portable function"));
    let value = RegionValueId {
        function,
        local: u32::try_from(output.0).expect("portable local"),
    };
    let after_first = store
        .facts_at(ProgramPointId {
            function,
            block: 0,
            position: 1,
        })
        .expect("point after first assignment")
        .local(value)
        .expect("output fact after first assignment");
    let after_second = store
        .facts_at(ProgramPointId {
            function,
            block: 0,
            position: 2,
        })
        .expect("point after second assignment")
        .local(value)
        .expect("output fact after second assignment");

    assert_eq!(after_first.assignment, AssignmentFact::DefinitelyAssigned);
    assert!(matches!(
        after_first.fact.as_ref().map(|fact| &fact.kind),
        Some(ValueKindFact::Numeric(_))
    ));
    assert!(matches!(
        after_second.fact.as_ref().map(|fact| &fact.kind),
        Some(ValueKindFact::String)
    ));
}

#[test]
fn analysis_store_uses_migrated_catalog_contracts_for_call_facts() {
    let (body, store) = analyze_single_body("function y = f(); y = zeros(2, 3); end");
    let output = output_fact(&body, &store);

    assert!(matches!(
        output.kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        })
    ));
    assert_eq!(
        output.shape,
        ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(2), DimensionFact::Known(3)]
        }
    );
}

#[test]
fn analysis_store_carries_typed_integer_exp_through_the_catalog_boundary() {
    let (body, store) =
        analyze_single_body("function y = f(); x = uint16([1, 2, 3]); y = exp(x); end");
    let builtin_ids = body
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter_map(|statement| match &statement.kind {
            MirStmtKind::Assign {
                value: MirRvalue::Call(call),
                ..
            } => match &call.callee {
                MirCallee::Static(CallableIdentity::Builtin(id)) => Some(id.0.as_str()),
                _ => None,
            },
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(builtin_ids, ["uint16", "exp"]);
    let output = output_fact(&body, &store);

    assert_eq!(
        output.kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        })
    );
    assert_eq!(
        output.shape,
        ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(1), DimensionFact::Known(3)]
        }
    );
}

#[test]
fn analysis_store_carries_typed_integer_sqrt_through_the_catalog_boundary() {
    let (body, store) =
        analyze_single_body("function y = f(); x = uint16([1, 4, 9]); y = sqrt(x); end");
    let output = output_fact(&body, &store);

    assert_eq!(
        output.kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        })
    );
    assert_eq!(
        output.shape,
        ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(1), DimensionFact::Known(3)]
        }
    );
}

#[test]
fn analysis_store_preserves_every_typed_integer_conversion_identity_and_result_class() {
    for (name, class) in [
        ("int8", NumericClass::Int8),
        ("int16", NumericClass::Int16),
        ("int32", NumericClass::Int32),
        ("int64", NumericClass::Int64),
        ("uint8", NumericClass::UInt8),
        ("uint16", NumericClass::UInt16),
        ("uint32", NumericClass::UInt32),
        ("uint64", NumericClass::UInt64),
    ] {
        let source = format!("function y = f(); y = {name}([1, 2, 3]); end");
        let (body, store) = analyze_single_body(&source);
        let builtin = body
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .find_map(|statement| match &statement.kind {
                MirStmtKind::Assign {
                    value: MirRvalue::Call(call),
                    ..
                } => match &call.callee {
                    MirCallee::Static(CallableIdentity::Builtin(id)) => Some(id),
                    _ => None,
                },
                _ => None,
            })
            .expect("statically resolved integer conversion");
        assert_eq!(builtin, &runmat_types::BuiltinId(name.into()), "{name}");

        let output = output_fact(&body, &store);
        assert_eq!(
            output.kind,
            ValueKindFact::Numeric(NumericFact {
                class,
                domain: NumericDomain::Real,
            }),
            "{name}"
        );
        assert_eq!(
            output.shape,
            ShapeFact::Shaped {
                dims: vec![DimensionFact::Known(1), DimensionFact::Known(3)]
            },
            "{name}"
        );
    }
}

#[test]
fn analysis_store_preserves_typed_floating_conversion_and_like_contracts() {
    for (name, class) in [
        ("double", NumericClass::Double),
        ("single", NumericClass::Single),
    ] {
        let source = format!("function y = f(); y = {name}([1, 2, 3]); end");
        let (body, store) = analyze_single_body(&source);
        let builtin = body
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .find_map(|statement| match &statement.kind {
                MirStmtKind::Assign {
                    value: MirRvalue::Call(call),
                    ..
                } => match &call.callee {
                    MirCallee::Static(CallableIdentity::Builtin(id)) if id.0 == name => Some(id),
                    _ => None,
                },
                _ => None,
            })
            .expect("statically resolved floating conversion");
        assert_eq!(builtin, &runmat_types::BuiltinId(name.into()), "{name}");

        let output = output_fact(&body, &store);
        assert_eq!(
            output.kind,
            ValueKindFact::Numeric(NumericFact {
                class,
                domain: NumericDomain::Real,
            }),
            "{name}"
        );
        assert_eq!(
            output.shape,
            ShapeFact::Shaped {
                dims: vec![DimensionFact::Known(1), DimensionFact::Known(3)]
            },
            "{name}"
        );
    }

    let (body, store) =
        analyze_single_body("function y = f(); y = double([1, 2, 3], \"like\", single(1)); end");
    let output = output_fact(&body, &store);
    assert_eq!(
        output.kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        "the single prototype controls residency, not double's result class"
    );
    assert_eq!(
        output.shape,
        ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(1), DimensionFact::Known(3)]
        }
    );
}

#[test]
fn analysis_store_preserves_typed_numeric_component_identities_classes_and_shapes() {
    for (name, expected_class) in [
        ("conj", NumericClass::UInt16),
        ("real", NumericClass::Single),
        ("imag", NumericClass::UInt64),
    ] {
        let source = match name {
            "conj" => "function y = f(); y = conj(uint16([1, 2, 3])); end",
            "real" => "function y = f(); y = real(single([1, 2, 3])); end",
            "imag" => "function y = f(); y = imag(uint64([1, 2, 3])); end",
            _ => unreachable!(),
        };
        let (body, store) = analyze_single_body(source);
        let builtin = body
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .find_map(|statement| match &statement.kind {
                MirStmtKind::Assign {
                    value: MirRvalue::Call(call),
                    ..
                } => match &call.callee {
                    MirCallee::Static(CallableIdentity::Builtin(id)) if id.0 == name => Some(id),
                    _ => None,
                },
                _ => None,
            })
            .expect("statically resolved numeric component builtin");
        assert_eq!(builtin, &runmat_types::BuiltinId(name.into()), "{name}");

        let output = output_fact(&body, &store);
        assert_eq!(
            output.kind,
            ValueKindFact::Numeric(NumericFact {
                class: expected_class,
                domain: NumericDomain::Real,
            }),
            "{name}"
        );
        assert_eq!(
            output.shape,
            ShapeFact::Shaped {
                dims: vec![DimensionFact::Known(1), DimensionFact::Known(3)]
            },
            "{name}"
        );
    }
}

#[test]
fn analysis_store_preserves_typed_phase_angle_identity_class_domain_and_shape() {
    let (body, store) = analyze_single_body("function y = f(); y = angle(single([1, 2, 3])); end");
    let builtin = body
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .find_map(|statement| match &statement.kind {
            MirStmtKind::Assign {
                value: MirRvalue::Call(call),
                ..
            } => match &call.callee {
                MirCallee::Static(CallableIdentity::Builtin(id)) if id.0 == "angle" => Some(id),
                _ => None,
            },
            _ => None,
        })
        .expect("statically resolved angle builtin");
    assert_eq!(builtin, &runmat_types::BuiltinId("angle".into()));

    let output = output_fact(&body, &store);
    assert_eq!(
        output.kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Real,
        })
    );
    assert_eq!(
        output.shape,
        ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(1), DimensionFact::Known(3)]
        }
    );
}

#[test]
fn analysis_store_preserves_typed_signum_identity_integer_class_and_shape() {
    let (body, store) = analyze_single_body("function y = f(); y = sign(uint64([0, 1, 2])); end");
    let builtin = body
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .find_map(|statement| match &statement.kind {
            MirStmtKind::Assign {
                value: MirRvalue::Call(call),
                ..
            } => match &call.callee {
                MirCallee::Static(CallableIdentity::Builtin(id)) if id.0 == "sign" => Some(id),
                _ => None,
            },
            _ => None,
        })
        .expect("statically resolved sign builtin");
    assert_eq!(builtin, &runmat_types::BuiltinId("sign".into()));
    let output = output_fact(&body, &store);
    assert_eq!(
        output.kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::UInt64,
            domain: NumericDomain::Real,
        })
    );
    assert_eq!(
        output.shape,
        ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(1), DimensionFact::Known(3)]
        }
    );
}

#[test]
fn analysis_store_preserves_typed_expm1_identity_class_domain_and_shape() {
    let (body, store) = analyze_single_body("function y = f(); y = expm1(single([0, 1, 2])); end");
    let builtin = body
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .find_map(|statement| match &statement.kind {
            MirStmtKind::Assign {
                value: MirRvalue::Call(call),
                ..
            } => match &call.callee {
                MirCallee::Static(CallableIdentity::Builtin(id)) if id.0 == "expm1" => Some(id),
                _ => None,
            },
            _ => None,
        })
        .expect("statically resolved expm1 builtin");
    assert_eq!(builtin, &runmat_types::BuiltinId("expm1".into()));
    let output = output_fact(&body, &store);
    assert_eq!(
        output.kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Real,
        })
    );
    assert_eq!(
        output.shape,
        ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(1), DimensionFact::Known(3)]
        }
    );
}

#[test]
fn analysis_store_preserves_typed_log1p_identity_and_literal_complex_domain() {
    let (body, store) = analyze_single_body("function y = f(); y = log1p([-2, 0, 1]); end");
    let builtin = body
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .find_map(|statement| match &statement.kind {
            MirStmtKind::Assign {
                value: MirRvalue::Call(call),
                ..
            } => match &call.callee {
                MirCallee::Static(CallableIdentity::Builtin(id)) if id.0 == "log1p" => Some(id),
                _ => None,
            },
            _ => None,
        })
        .expect("statically resolved log1p builtin");
    assert_eq!(builtin, &runmat_types::BuiltinId("log1p".into()));
    let output = output_fact(&body, &store);
    assert_eq!(
        output.kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Complex,
        })
    );
    assert_eq!(
        output.shape,
        ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(1), DimensionFact::Known(3)]
        }
    );
}

#[test]
fn analysis_store_preserves_logarithm_identities_classes_shapes_and_literal_domains() {
    for name in ["log", "log10"] {
        let source = format!("function y = f(); y = {name}([-1, 1]); end");
        let (body, store) = analyze_single_body(&source);
        let builtin = body
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .find_map(|statement| match &statement.kind {
                MirStmtKind::Assign {
                    value: MirRvalue::Call(call),
                    ..
                } => match &call.callee {
                    MirCallee::Static(CallableIdentity::Builtin(id)) if id.0 == name => Some(id),
                    _ => None,
                },
                _ => None,
            })
            .unwrap_or_else(|| panic!("statically resolved {name} builtin"));
        assert_eq!(builtin, &runmat_types::BuiltinId(name.into()));
        let output = output_fact(&body, &store);
        assert_eq!(
            output.kind,
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Complex,
            }),
            "{name}"
        );
        assert_eq!(
            output.shape,
            ShapeFact::Shaped {
                dims: vec![DimensionFact::Known(1), DimensionFact::Known(2)]
            },
            "{name}"
        );
    }
}

#[test]
fn analysis_store_preserves_log2_requested_output_contract() {
    let (body, store) =
        analyze_single_body("function [f,e] = dissect(); [f,e] = log2(single([1,-3])); end");
    let call = body
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .find_map(|statement| match &statement.kind {
            MirStmtKind::MultiAssign {
                value: MirRvalue::Call(call),
                ..
            } if matches!(
                &call.callee,
                MirCallee::Static(CallableIdentity::Builtin(id)) if id.0 == "log2"
            ) =>
            {
                Some(call)
            }
            _ => None,
        })
        .expect("statically resolved log2 multi-output call");
    assert_eq!(
        call.requested_outputs,
        runmat_hir::RequestedOutputCount::Exactly(2)
    );
    assert_eq!(body.abi.fixed_outputs.len(), 2);
    for output in &body.abi.fixed_outputs {
        let local = body
            .locals
            .iter()
            .find(|local| local.binding == Some(*output))
            .expect("output binding local")
            .id;
        let fact = final_local_fact(&body, &store, local);
        assert_eq!(
            fact.kind,
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Single,
                domain: NumericDomain::Real,
            })
        );
        assert_eq!(
            fact.shape,
            ShapeFact::Shaped {
                dims: vec![DimensionFact::Known(1), DimensionFact::Known(2)]
            }
        );
    }
}

#[test]
fn indexed_assignment_mir_preserves_single_rhs_output_request() {
    let mir = lower_mir(
        r#"
function [first, second] = pair()
  first = 7;
  second = 8;
end
A = zeros(1, 2);
A(1:2) = pair();
"#,
    );
    let entrypoint = mir.entrypoints[0];
    let body = mir.bodies.get(&entrypoint).expect("entrypoint MIR body");
    let pair = body
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .find_map(|statement| match &statement.kind {
            MirStmtKind::Assign {
                place: MirPlace::Index(_, _),
                value: MirRvalue::Call(call),
                ..
            } => Some(call),
            _ => None,
        })
        .expect("indexed assignment RHS call");
    assert_eq!(pair.requested_outputs, RequestedOutputCount::One);
}

#[test]
fn analysis_store_preserves_numeric_limit_identity_and_literal_class() {
    for (name, class_name, expected_class) in [
        ("intmin", "uint64", NumericClass::UInt64),
        ("intmax", "int16", NumericClass::Int16),
        ("realmin", "single", NumericClass::Single),
        ("realmax", "single", NumericClass::Single),
        ("flintmax", "double", NumericClass::Double),
    ] {
        let source = format!("function y = f(); y = {name}('{class_name}'); end");
        let (body, store) = analyze_single_body(&source);
        let call = first_call(&body);
        assert!(matches!(
            &call.callee,
            MirCallee::Static(CallableIdentity::Builtin(id)) if id.0 == name
        ));
        let output = output_fact(&body, &store);
        assert_eq!(
            output.kind,
            ValueKindFact::Numeric(NumericFact {
                class: expected_class,
                domain: NumericDomain::Real,
            }),
            "{name}"
        );
        assert_eq!(output.shape, ShapeFact::Scalar, "{name}");
    }
}

#[test]
fn analysis_store_keeps_log1p_shape_but_not_a_false_domain_proof() {
    let (body, store) = analyze_single_body("function y = f(); y = log1p(single([0, 1, 2])); end");
    let output = output_fact(&body, &store);
    assert_eq!(output.kind, ValueKindFact::Unknown);
    assert_eq!(
        output.shape,
        ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(1), DimensionFact::Known(3)]
        }
    );
    assert_eq!(
        output.certainty,
        CertaintyFact::Dynamic(DynamicReason::RuntimeValue)
    );
}

#[test]
fn analysis_store_attaches_catalog_contract_diagnostics_to_source() {
    let mir = lower_mir("function y = f(); y = zeros(2, \"bogus\"); end");
    let store = analyze_assembly(&mir);
    let diagnostic = store
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.code == "RM-CATALOG-ZEROS-CLASS")
        .expect("catalog diagnostic");

    assert_eq!(diagnostic.category.as_deref(), Some("call-contract"));
    assert!(diagnostic.primary.span.end > diagnostic.primary.span.start);
}

#[test]
fn analysis_store_propagates_direct_user_function_summaries() {
    let mir = lower_mir("function y = f(); y = g(); end function z = g(); z = 7; end");
    let store = analyze_assembly(&mir);

    assert_eq!(store.functions.len(), 2);
    assert!(
        store.functions.iter().all(|function| {
            matches!(
                function.outputs.first().map(|fact| &fact.kind),
                Some(ValueKindFact::Numeric(_))
            )
        }),
        "{:#?}",
        store.functions
    );
}

#[test]
fn analysis_store_propagates_observed_arguments_into_nested_function_contracts() {
    let mir = lower_mir("function y = f(); y = g(3); function z = g(x); z = x; end; end");
    let store = analyze_assembly(&mir);
    let nested = mir
        .functions
        .iter()
        .find(|(_, metadata)| metadata.parent.is_some())
        .map(|(function, _)| ProgramFunctionId(u32::try_from(function.0).unwrap()))
        .expect("nested function");
    let nested = store.function(nested).expect("nested function analysis");

    assert!(matches!(
        nested.callable.parameters.first().map(|fact| &fact.kind),
        Some(ValueKindFact::Numeric(_))
    ));
    assert!(matches!(
        nested.outputs.first().map(|fact| &fact.kind),
        Some(ValueKindFact::Numeric(_))
    ));
}

#[test]
fn analysis_store_propagates_lexical_capture_facts_into_nested_summaries() {
    let mir = lower_mir(
        "function y = outer(); cap = 1; y = inner(); function z = inner(); z = cap; end; end",
    );
    let store = analyze_assembly(&mir);
    let nested = mir
        .functions
        .iter()
        .find(|(_, metadata)| metadata.parent.is_some())
        .map(|(function, _)| ProgramFunctionId(u32::try_from(function.0).unwrap()))
        .expect("nested function");
    let nested = store.function(nested).expect("nested function analysis");

    assert!(matches!(
        nested.callable.captures.first().map(|fact| &fact.kind),
        Some(ValueKindFact::Numeric(_))
    ));
    assert!(matches!(
        nested.outputs.first().map(|fact| &fact.kind),
        Some(ValueKindFact::Numeric(_))
    ));
}

#[test]
fn analysis_store_converges_recursive_function_summaries() {
    let mir = lower_mir("function y = f(n); if n; y = f(n - 1); else; y = 1; end; end");
    let store = analyze_assembly(&mir);
    let function = store.functions.first().expect("recursive summary");

    assert!(matches!(
        function.outputs.first().map(|fact| &fact.kind),
        Some(ValueKindFact::Numeric(_))
    ));
    assert_eq!(
        function.convergence,
        runmat_mir::analysis::FunctionConvergence::Exact
    );
}

#[test]
fn analysis_store_propagates_async_output_through_await() {
    let mir =
        lower_mir("async function z = g(); z = 1; end async function y = f(); y = await(g()); end");
    let store = analyze_assembly(&mir);

    assert!(store.functions.iter().all(|function| {
        matches!(
            function.outputs.first().map(|fact| &fact.kind),
            Some(ValueKindFact::Numeric(_))
        )
    }));
}

#[test]
fn analysis_store_preserves_class_property_and_method_products() {
    let mir = lower_mir(
        "classdef C; properties; p = 1; end; methods; function y = f(obj); y = obj.p; end; end; end",
    );
    let store = analyze_assembly(&mir);
    let class = store.classes.first().expect("class analysis");

    assert_eq!(store.classes.len(), 1);
    assert_eq!(class.properties.len(), 1);
    assert!(class.properties[0].has_default);
    assert_eq!(class.methods.len(), 1);
    let owner = mir
        .functions
        .values()
        .find_map(|metadata| metadata.class_method_owner.as_ref())
        .expect("typed class method owner");
    assert_eq!(owner.declaring_class.display_name(), "C");
    assert_eq!(owner.method.display_name(), "f");
    assert!(!owner.is_static);
}

#[test]
fn analysis_store_marks_parallel_region_program_points_with_capability() {
    let mir = lower_mir("parfor i = 1:3; y = i; end;");
    let store = analyze_assembly(&mir);

    assert!(store.program_points.iter().any(|point| point
        .capabilities
        .0
        .contains(&runmat_types::CapabilityRequirement::ParallelRuntime)));
}

#[test]
fn analysis_store_seeds_parameter_facts_from_arguments_blocks() {
    let mir = lower_mir(
        r#"
        function y = typed(x)
            arguments
                x (2,3) double
            end
            y = x;
        end
        "#,
    );
    let store = analyze_assembly(&mir);
    let function = store.functions.first().expect("function summary");
    let parameter = function
        .callable
        .parameters
        .first()
        .expect("parameter fact");

    assert!(matches!(
        parameter.kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        })
    ));
    assert_eq!(
        parameter.shape,
        ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(2), DimensionFact::Known(3)]
        }
    );
}

#[test]
fn analysis_store_diagnoses_proven_arguments_block_mismatch_at_call_site() {
    let mir = lower_mir(
        r#"
        function y = f()
            y = typed("bad");
        end
        function z = typed(x)
            arguments
                x (1,1) double
            end
            z = x;
        end
        "#,
    );
    let store = analyze_assembly(&mir);

    assert!(store.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RM-MIR0012"
            && diagnostic.category.as_deref() == Some("argument-validation")
            && diagnostic.primary.span.end > diagnostic.primary.span.start
    }));

    let source = r#"
        function y = f()
            a = typed("ignored", 7, "ignored");
            y = a + typed(0, "wrong_slot", 0);
        end
        function z = typed(x)
            arguments
                x (1,1) double
            end
            z = x;
        end
        "#;
    let mut ordered = lower_mir(source);
    let callee = ordered
        .bodies
        .values_mut()
        .find(|body| ordered.functions[&body.function].name.0 == "typed")
        .unwrap();
    let layout = FunctionInputLayout::checked(
        callee.function,
        vec![
            FunctionInputTarget::Ignore,
            FunctionInputTarget::Bind(callee.abi.fixed_inputs[0]),
            FunctionInputTarget::Ignore,
        ],
        2,
        None,
    )
    .unwrap();
    callee.abi.ordered_inputs = runmat_types::OrderedFunctionInputs::from_layout(&layout);
    ordered.verify_retained_ordered_function_inputs().unwrap();
    let store = analyze_assembly(&ordered);
    let diagnostics: Vec<_> = store
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.code == "RM-MIR0012")
        .collect();
    assert_eq!(diagnostics.len(), 1, "{diagnostics:?}");
    let primary = &diagnostics[0].primary;
    assert_eq!(
        &source[primary.span.start..primary.span.end],
        "\"wrong_slot\""
    );
    assert!(primary.label.as_deref().unwrap().starts_with("argument 2 "));
}

#[test]
fn analysis_store_serialization_is_deterministic_and_round_trips() {
    let mir = lower_mir("function y = f(x); if x; y = zeros(2, 2); else; y = 1; end; end");
    let store = analyze_assembly(&mir);
    let first = serde_json::to_string(&store).expect("serialize analysis store");
    let second = serde_json::to_string(&store).expect("serialize analysis store again");
    let decoded: AnalysisStore = serde_json::from_str(&first).expect("deserialize analysis store");

    assert_eq!(first, second);
    assert_eq!(decoded, store);
    assert!(!store.program_points.is_empty());
    assert!(!store.dependencies.is_empty());
}

#[test]
fn analyze_assembly_preserves_workspace_effect_markers_and_call_facts() {
    let mir = lower_mir("function y = f(); global g; y = unresolved_target(g); end");

    let body = mir.bodies.values().next().unwrap();

    assert!(body.blocks[0].statements.iter().any(|stmt| matches!(
        stmt.kind,
        MirStmtKind::WorkspaceEffect {
            effect: runmat_hir::WorkspaceEffect::MutatesGlobal,
            ..
        }
    )));
    let call = first_call(body);
    assert!(matches!(
        call.callee,
        MirCallee::Dynamic(_)
            | MirCallee::Static(
                CallableIdentity::DynamicName(_) | CallableIdentity::ExternalName(_)
            )
    ));
}

#[test]
fn persistent_statement_lowers_to_summary_workspace_effect() {
    let mir = lower_mir("function y = f(); persistent p; y = 1; end");
    let body = mir.bodies.values().next().unwrap();

    assert!(body.blocks[0].statements.iter().any(|stmt| matches!(
        stmt.kind,
        MirStmtKind::WorkspaceEffect {
            effect: runmat_hir::WorkspaceEffect::MutatesPersistent,
            ..
        }
    )));
    let persistent_local = match &body.blocks[0].statements[0].kind {
        MirStmtKind::WorkspaceEffect { bindings, .. } => bindings[0],
        _ => unreachable!(),
    };
    assert!(body.locals[persistent_local.0].binding.is_some());
}

#[test]
fn source_workspace_and_environment_calls_lower_to_effect_markers() {
    let mir = lower_mir("function y = f(); eval('x = 1'); addpath('/tmp'); y = 1; end");
    let body = mir.bodies.values().next().unwrap();

    assert!(body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|stmt| {
            matches!(
                stmt.kind,
                MirStmtKind::WorkspaceEffect {
                    effect: runmat_hir::WorkspaceEffect::DynamicEval,
                    ..
                }
            )
        }));
    assert!(body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|stmt| {
            matches!(
                stmt.kind,
                MirStmtKind::EnvironmentEffect(runmat_hir::EnvironmentEffect::PathMutation)
            )
        }));
}

#[test]
fn summary_records_explicit_environment_effects() {
    let mir = lower_mir("function y = f(x); y = x; end");
    let mut body = mir.bodies.values().next().unwrap().clone();
    let span = body.blocks[0].statements[0].span;
    body.blocks[0].statements.insert(
        0,
        MirStmt {
            kind: MirStmtKind::EnvironmentEffect(EnvironmentEffect::FunctionCacheInvalidation),
            span,
        },
    );
    assert!(matches!(
        body.blocks[0].statements[0].kind,
        MirStmtKind::EnvironmentEffect(EnvironmentEffect::FunctionCacheInvalidation)
    ));
    assert!(!body.blocks[0]
        .statements
        .iter()
        .any(|stmt| matches!(stmt.kind, MirStmtKind::WorkspaceEffect { .. })));
}

#[test]
fn direct_function_call_preserves_callee_and_requested_outputs() {
    let mir = lower_mir("function y = g(x); y = f(x); end\nfunction z = f(a); z = a; end");
    let stmt = mir
        .bodies
        .values()
        .flat_map(|body| &body.blocks[0].statements)
        .find(|stmt| {
            matches!(
                stmt.kind,
                MirStmtKind::Assign {
                    value: MirRvalue::Call(_),
                    ..
                }
            )
        })
        .unwrap();
    let MirStmtKind::Assign {
        value: MirRvalue::Call(call),
        ..
    } = &stmt.kind
    else {
        panic!("expected call assignment");
    };

    assert!(matches!(
        call.callee,
        MirCallee::Static(CallableIdentity::BoundFunction(_))
    ));
    assert!(matches!(
        call.requested_outputs,
        runmat_hir::RequestedOutputCount::One
    ));
}

#[test]
fn feval_lowers_to_dynamic_mir_callee() {
    let mir = lower_mir("f = @sin; y = feval(f, 0);");
    let body = mir.bodies.values().next().unwrap();
    let call = body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|stmt| match &stmt.kind {
            MirStmtKind::Assign {
                value: MirRvalue::Call(call),
                ..
            } => Some(call),
            _ => None,
        })
        .expect("expected feval call");

    assert!(matches!(
        call.callee,
        MirCallee::Dynamic(MirOperand::Local(_))
    ));
    assert_eq!(call.args.len(), 1);
}

#[test]
fn feval_after_external_workspace_effect_keeps_static_workspace_first_fallback() {
    let mir = lower_mir("run('setup.m'); f = @sin; y = feval(f, 0);");
    let call = mir
        .bodies
        .values()
        .flat_map(|body| body.blocks.iter())
        .flat_map(|block| &block.statements)
        .find_map(|stmt| match &stmt.kind {
            MirStmtKind::Assign {
                value: MirRvalue::Call(call),
                ..
            } if call
                .workspace_first_name
                .as_ref()
                .is_some_and(|name| name.0 == "feval") =>
            {
                Some(call)
            }
            _ => None,
        })
        .expect("workspace-first feval call");
    assert!(matches!(
        &call.callee,
        MirCallee::Static(CallableIdentity::Builtin(id)) if id.0 == "feval"
    ));
    assert_eq!(call.args.len(), 2, "feval's target remains an argument");
}

#[test]
fn unverified_qualified_function_handle_preserves_dynamic_identity_operand() {
    assert!(runmat_builtins::builtin_id_by_name("UnpublishedFixtureNamespace.callback").is_none());
    let mir = lower_mir("h = @UnpublishedFixtureNamespace.callback; y = feval(h);");
    let body = mir.bodies.values().next().expect("body");
    assert!(
        body.blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|stmt| matches!(
                &stmt.kind,
                MirStmtKind::Assign {
                    value:
                        MirRvalue::Use(MirOperand::FunctionHandle(
                            CallableIdentity::DynamicName(name)
                        )),
                    ..
                } if name.0 == "UnpublishedFixtureNamespace.callback"
            )),
        "{body:#?}"
    );
}

#[test]
fn mir_call_records_explicit_async_behavior() {
    let mir = lower_mir("function y = f(x); y = unknown_call(x); end");
    let body = mir.bodies.values().next().unwrap();

    assert!(body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|stmt| matches!(
            &stmt.kind,
            MirStmtKind::Assign {
                value: MirRvalue::Call(call),
                ..
            } if matches!(call.async_behavior, runmat_mir::AsyncBehaviorFact::MaySuspend)
        )));
}

#[test]
fn command_call_lowers_to_zero_output_with_the_commands_text_carrier() {
    for (statement, literal) in [
        ("format long", "'long'"),
        ("showtype rev", "'rev'"),
        ("showtype 'a b'", "'a b'"),
        ("libfunctionsview filters", "'filters'"),
        ("libfunctionsview 'filters'", "'filters'"),
    ] {
        let mir = lower_mir(&format!("function y = f()\n{statement}\ny = 1\nend"));
        let body = mir.bodies.values().next().unwrap();
        let Some(call) = body.blocks[0]
            .statements
            .iter()
            .find_map(|stmt| match &stmt.kind {
                MirStmtKind::Expr(MirRvalue::Call(call)) => Some(call),
                _ => None,
            })
        else {
            panic!("expected command call expression for {statement}");
        };

        assert_eq!(call.requested_outputs, RequestedOutputCount::Zero);
        assert_eq!(call.syntax, CallSyntax::Command);
        assert!(
            matches!(
                call.args.as_slice(),
                [MirCallArg::Single(MirOperand::Constant(MirConstant::String(value)))]
                    if value.0 == literal
            ),
            "{statement} must pass {literal}"
        );
    }
}

fn assert_aggregate_preparation(body: &MirBody, expected_kind: MirAggregateKind) {
    let [snapshot, calculation, aggregate] = body.blocks[0].statements.as_slice() else {
        panic!("expected ordered snapshot, calculation and publication: {body:#?}");
    };
    let MirStmtKind::Assign {
        place: MirPlace::Local(saved),
        value: MirRvalue::Use(MirOperand::Local(input)),
    } = &snapshot.kind
    else {
        panic!("snapshot: {snapshot:?}")
    };
    assert_eq!(*input, first_local_of_kind(body, MirLocalKind::Parameter));
    let MirStmtKind::Assign {
        place: MirPlace::Local(computed),
        value:
            MirRvalue::Binary(
                MirOperand::Local(source),
                OperatorKind::Add,
                MirOperand::Constant(MirConstant::Number(one)),
            ),
    } = &calculation.kind
    else {
        panic!("calculation: {calculation:?}")
    };
    assert_eq!(source, input);
    assert_eq!(one, "1");
    let MirStmtKind::Assign {
        place: MirPlace::Local(output),
        value:
            MirRvalue::Aggregate {
                kind,
                row_lengths,
                elements,
            },
    } = &aggregate.kind
    else {
        panic!("aggregate: {aggregate:?}")
    };
    assert_eq!(*kind, expected_kind);
    assert_eq!(*output, first_local_of_kind(body, MirLocalKind::Output));
    assert_eq!(row_lengths, &[2]);
    assert_eq!(
        elements,
        &[
            MirAggregateElement::Single(MirOperand::Local(*saved)),
            MirAggregateElement::Single(MirOperand::Local(*computed)),
        ]
    );
}

#[test]
fn tensor_literal_lowers_to_mir_aggregate() {
    let mir = lower_mir("function y = make_tensor(x); y = [x, x + 1]; end");
    let body = mir.bodies.values().next().unwrap();
    assert_aggregate_preparation(body, MirAggregateKind::Tensor);
}

#[test]
fn cell_literal_lowers_to_mir_aggregate() {
    let mir = lower_mir("function y = make_cell(x); y = {x, x + 1}; end");
    let body = mir.bodies.values().next().unwrap();

    assert_aggregate_preparation(body, MirAggregateKind::Cell);
}

#[test]
fn struct_aggregate_literal_lowers_to_mir_struct_literal() {
    let mir = lower_mir("s = struct{a = 1, a = 2};");
    let body = mir.bodies.values().next().expect("body");
    let value = body
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .find_map(|stmt| match &stmt.kind {
            MirStmtKind::Assign { value, .. } => Some(value),
            _ => None,
        })
        .expect("assignment");
    let MirRvalue::StructLiteral { fields } = value else {
        panic!("expected MIR struct literal");
    };
    assert_eq!(fields.len(), 2);
    assert_eq!(fields[0].0 .0, "a");
    assert_eq!(fields[1].0 .0, "a");
}

#[test]
fn object_aggregate_literal_lowers_to_mir_object_literal() {
    let mir = lower_mir("p = ?Point{x = 1, y = 2};");
    let body = mir.bodies.values().next().expect("body");
    let value = body
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .find_map(|stmt| match &stmt.kind {
            MirStmtKind::Assign { value, .. } => Some(value),
            _ => None,
        })
        .expect("assignment");
    let MirRvalue::ObjectLiteral { class_name, fields } = value else {
        panic!("expected MIR object literal");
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
fn complex_call_arguments_lower_through_temporary_locals() {
    let mir = lower_mir("function y = g(x); y = f(x + 1); end\nfunction z = f(a); z = a; end");
    let body = mir
        .bodies
        .values()
        .find(|body| body.blocks[0].statements.len() == 2)
        .unwrap();

    assert!(body
        .locals
        .iter()
        .any(|local| matches!(local.kind, MirLocalKind::Temporary) && local.binding.is_none()));
    assert!(matches!(
        body.blocks[0].statements[0].kind,
        MirStmtKind::Assign {
            place: MirPlace::Local(_),
            value: MirRvalue::Binary(_, _, _),
        }
    ));

    let MirStmtKind::Assign {
        value: MirRvalue::Call(call),
        ..
    } = &body.blocks[0].statements[1].kind
    else {
        panic!("expected call assignment after temp");
    };
    assert!(matches!(
        call.args[0],
        MirCallArg::Single(MirOperand::Local(_))
    ));
}

#[test]
fn function_argument_expansion_lowers_to_expansion_call_arg() {
    let mir = lower_mir("function y = f(varargin); y = g(varargin{:}); end");
    let body = mir.bodies.values().next().unwrap();

    let stmt = body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find(|stmt| {
            matches!(
                stmt.kind,
                MirStmtKind::Assign {
                    value: MirRvalue::Call(_),
                    ..
                }
            )
        })
        .unwrap();
    let MirStmtKind::Assign {
        value: MirRvalue::Call(call),
        ..
    } = &stmt.kind
    else {
        panic!("expected call assignment");
    };

    assert_eq!(call.args.len(), 1);
    assert!(matches!(call.args[0], MirCallArg::CapturedSequence(_)));
    assert!(body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|stmt| {
            matches!(
                stmt.kind,
                MirStmtKind::CaptureSequence {
                    source: MirExpansionSource::CellContents { .. },
                    ..
                }
            )
        }));
}

#[test]
fn function_argument_expansion_lowers_end_offset_selectors() {
    let mir = lower_mir("function y = f(C); y = g(C{end-1}, C{end+1}); end");
    let body = mir.bodies.values().next().unwrap();
    let call = first_call(body);

    assert_eq!(call.args.len(), 2);
    assert!(call
        .args
        .iter()
        .all(|argument| matches!(argument, MirCallArg::CapturedSequence(_))));
    let operators = body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|stmt| match &stmt.kind {
            MirStmtKind::CaptureSequence {
                source: MirExpansionSource::CellContents { indexing, .. },
                ..
            } => match indexing.components.as_slice() {
                [MirIndexComponent::ContextualExpr(region)] => {
                    region.steps().iter().find_map(|step| match step {
                        runmat_mir::MirExpressionStep::Let {
                            value: MirRvalue::Binary(_, operator, _),
                            ..
                        } => Some(*operator),
                        _ => None,
                    })
                }
                _ => None,
            },
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        operators,
        vec![
            runmat_hir::OperatorKind::Subtract,
            runmat_hir::OperatorKind::Add,
        ]
    );
}

#[test]
fn nested_binary_operands_lower_through_temporary_locals() {
    let mir = lower_mir("function y = calc(a, b, c); y = (a + b) * c; end");
    let body = mir.bodies.values().next().unwrap();

    assert_eq!(body.blocks[0].statements.len(), 2);
    assert!(matches!(
        body.blocks[0].statements[0].kind,
        MirStmtKind::Assign {
            place: MirPlace::Local(_),
            value: MirRvalue::Binary(_, _, _),
        }
    ));
    assert!(matches!(
        body.blocks[0].statements[1].kind,
        MirStmtKind::Assign {
            value: MirRvalue::Binary(MirOperand::Local(_), _, _),
            ..
        }
    ));
}

#[test]
fn multi_assign_preserves_discard_targets_and_requested_outputs() {
    let mir = lower_mir("function idx = pick(x); [~, idx] = max(x); end");
    let body = mir.bodies.values().next().unwrap();

    let MirStmtKind::MultiAssign {
        targets,
        value: MirRvalue::Call(call),
    } = &body.blocks[0].statements[0].kind
    else {
        panic!("expected multi-output call assignment");
    };

    assert_eq!(targets.targets.len(), 2);
    assert!(matches!(
        targets.requested_outputs,
        runmat_hir::RequestedOutputCount::Exactly(2)
    ));
    assert!(matches!(targets.targets[0], MirOutputTarget::Discard));
    assert!(matches!(targets.targets[1], MirOutputTarget::Place(_)));
    assert!(matches!(
        call.requested_outputs,
        runmat_hir::RequestedOutputCount::Exactly(2)
    ));
}

#[test]
fn indexed_assignment_lowers_to_index_place() {
    let mir = lower_mir("function y = write_index(x); x(1) = 2; y = x; end");
    let body = mir.bodies.values().next().unwrap();

    assert!(matches!(
        body.blocks[0].statements[0].kind,
        MirStmtKind::PlaceMutation(ref mutation)
            if mutation.kind == runmat_hir::PlaceMutationKind::IndexedAssign
                && mutation.creation_policy == runmat_hir::AssignmentCreationPolicy::CreateArrayByIndex
    ));
    assert!(matches!(
        body.blocks[0].statements[1].kind,
        MirStmtKind::Assign {
            place: MirPlace::Index(_, _),
            ..
        }
    ));
}

#[test]
fn indexed_empty_assignment_lowers_to_delete_mutation() {
    let mir = lower_mir("function y = delete_index(x); x(1) = []; y = x; end");
    let body = mir.bodies.values().next().unwrap();

    assert!(matches!(
        body.blocks[0].statements[0].kind,
        MirStmtKind::PlaceMutation(ref mutation)
            if mutation.kind == runmat_hir::PlaceMutationKind::Delete
                && mutation.creation_policy == runmat_hir::AssignmentCreationPolicy::ExistingOnly
    ));
}

#[test]
fn index_components_lower_to_mir_operands() {
    let mir = lower_mir("function y = read_index(a, i); y = a(i + 1); end");
    let body = mir.bodies.values().next().unwrap();

    let [snapshot, calculation, indexing] = body.blocks[0].statements.as_slice() else {
        panic!("expected ordered base snapshot, selector and index: {body:#?}");
    };
    let MirStmtKind::Assign {
        place: MirPlace::Local(saved),
        value: MirRvalue::Use(MirOperand::Local(input)),
    } = &snapshot.kind
    else {
        panic!("base snapshot: {snapshot:?}")
    };
    assert_eq!(*input, first_local_of_kind(body, MirLocalKind::Parameter));
    let MirStmtKind::Assign {
        place: MirPlace::Local(selector),
        value:
            MirRvalue::Binary(
                MirOperand::Local(_),
                OperatorKind::Add,
                MirOperand::Constant(MirConstant::Number(one)),
            ),
    } = &calculation.kind
    else {
        panic!("selector: {calculation:?}")
    };
    assert_eq!(one, "1");
    let MirStmtKind::Assign {
        place: MirPlace::Local(output),
        value:
            MirRvalue::Index {
                base: MirOperand::Local(base),
                indexing,
            },
    } = &indexing.kind
    else {
        panic!("index: {indexing:?}")
    };
    assert_eq!(base, saved);
    assert_eq!(*output, first_local_of_kind(body, MirLocalKind::Output));
    assert_eq!(
        indexing.components,
        vec![MirIndexComponent::Expr(MirOperand::Local(*selector))]
    );
}

#[test]
fn paren_index_plan_is_scalar_for_literal_scalar_indices() {
    let mir = lower_mir("function y = f(a); y = a(2, 1); end");
    let body = mir.bodies.values().next().expect("body");
    assert_eq!(first_indexing(body).plan, MirIndexPlan::Scalar);
}

#[test]
fn paren_index_plan_is_slice_for_general_index_operands() {
    let mir = lower_mir("function y = f(a, idx); y = a(idx); end");
    let body = mir.bodies.values().next().expect("body");
    assert_eq!(first_indexing(body).plan, MirIndexPlan::Slice);
}

#[test]
fn paren_index_plan_is_slice_for_range_or_end_selectors() {
    let mir = lower_mir("function y = f(a); y = a(1:end-1); end");
    let body = mir.bodies.values().next().expect("body");
    assert_eq!(first_indexing(body).plan, MirIndexPlan::Slice);
}

#[test]
fn brace_index_plan_is_cell() {
    let mir = lower_mir("function y = f(c); y = c{1}; end");
    let body = mir
        .bodies
        .values()
        .find(|body| {
            mir.functions
                .get(&body.function)
                .is_some_and(|info| info.name.0 == "f")
        })
        .expect("body of f");
    assert_eq!(first_indexing(body).plan, MirIndexPlan::Cell);
    assert!(!first_indexing(body).cell_expand_all);
}

#[test]
fn brace_all_colon_sets_cell_expand_all_intent() {
    let mir = lower_mir("function y = f(c); y = c{:}; end");
    let body = mir
        .bodies
        .values()
        .find(|body| {
            mir.functions
                .get(&body.function)
                .is_some_and(|info| info.name.0 == "f")
        })
        .expect("body of f");
    let indexing = first_indexing(body);
    assert_eq!(indexing.plan, MirIndexPlan::Cell);
    assert!(indexing.cell_expand_all);
}

#[test]
fn diagnostics_report_unassigned_index_operand_read() {
    let mir = lower_mir("function y = read_index(a); y = a(y); end");
    let diagnostics = analyze_assembly(&mir).diagnostics;

    assert!(diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-MIR0001"));
}

#[test]
fn member_assignment_lowers_to_member_place() {
    let mir = lower_mir("function s = write_member(s); s.value = 2; end");
    let body = mir.bodies.values().next().unwrap();

    assert!(matches!(
        body.blocks[0].statements[0].kind,
        MirStmtKind::PlaceMutation(ref mutation)
            if mutation.kind == runmat_hir::PlaceMutationKind::MemberAssign
                && mutation.creation_policy == runmat_hir::AssignmentCreationPolicy::CreateStructFieldPath
    ));
    assert!(matches!(
        body.blocks[0].statements[1].kind,
        MirStmtKind::Assign {
            place: MirPlace::Member(_, _),
            ..
        }
    ));
}

#[test]
fn dynamic_member_assignment_lowers_to_dynamic_member_place() {
    let mir = lower_mir("function s = write_member(s, name); s.(name) = 2; end");
    let body = mir.bodies.values().next().unwrap();

    assert!(matches!(
        body.blocks[0].statements[1].kind,
        MirStmtKind::Assign {
            place: MirPlace::DynamicMember(_, MirOperand::Local(_)),
            ..
        }
    ));
}

#[test]
fn indexed_member_assignment_lowers_to_index_place_over_member_base() {
    let mir = lower_mir("function s = write_member_index(s); s.a(2) = 9; end");
    let body = mir.bodies.values().next().expect("body");

    let prepared =
        indexed_member_prepared_assignment(body, runmat_hir::PlaceMutationKind::IndexedAssign);
    assert_eq!(
        prepared.mutation.creation_policy,
        runmat_hir::AssignmentCreationPolicy::CreateArrayByIndex
    );
    assert!(
        matches!(&prepared.mutation.place, MirPlace::Index(base, indexing)
        if matches!(&**base, MirPlace::Member(_, _)) && indexing.plan == MirIndexPlan::Scalar)
    );
}

#[test]
fn indexed_member_delete_lowers_to_index_place_over_member_base() {
    let mir = lower_mir("function s = delete_member_index(s); s.a = {1, 2, 3}; s.a(2) = []; end");
    let body = mir.bodies.values().next().expect("body");

    let prepared = indexed_member_prepared_assignment(body, runmat_hir::PlaceMutationKind::Delete);
    assert_eq!(
        prepared.mutation.creation_policy,
        runmat_hir::AssignmentCreationPolicy::ExistingOnly
    );
    assert!(
        matches!(&prepared.mutation.place, MirPlace::Index(base, indexing)
        if matches!(&**base, MirPlace::Member(_, _)) && indexing.plan == MirIndexPlan::Scalar)
    );
}

#[test]
fn indexed_dynamic_member_delete_lowers_to_index_place_over_dynamic_member_base() {
    let mir = lower_mir(
        "function s = delete_dynamic_member_index(s, f); s.(f) = {1, 2, 3}; s.(f)(2) = []; end",
    );
    let body = mir.bodies.values().next().expect("body");

    let prepared = indexed_member_prepared_assignment(body, runmat_hir::PlaceMutationKind::Delete);
    assert_eq!(
        prepared.mutation.creation_policy,
        runmat_hir::AssignmentCreationPolicy::ExistingOnly
    );
    assert!(
        matches!(&prepared.mutation.place, MirPlace::Index(base, indexing)
        if matches!(&**base, MirPlace::DynamicMember(_, _)) && indexing.plan == MirIndexPlan::Scalar)
    );
}

fn indexed_member_prepared_assignment(
    body: &MirBody,
    kind: runmat_hir::PlaceMutationKind,
) -> &runmat_mir::MirPreparedAssignment {
    body.validate_expression_regions().unwrap();
    let statements = body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .collect::<Vec<_>>();
    let (consumer_index, prepared) = statements
        .iter()
        .enumerate()
        .find_map(|(index, statement)| match &statement.kind {
            MirStmtKind::PreparedAssign { preparation, .. }
                if preparation.mutation.kind == kind =>
            {
                Some((index, preparation))
            }
            _ => None,
        })
        .expect("typed prepared indexed assignment consumer");
    let capture_index = statements.iter().position(|statement| matches!(&statement.kind,
        MirStmtKind::PrepareFixedAssignment(phase)
        if phase.assignment == *prepared && matches!(phase.phase, runmat_mir::MirFixedPreparationPhase::CaptureReceiver)
    )).expect("exact matching source receiver capture");
    assert!(capture_index < consumer_index);
    assert!(statements[capture_index..consumer_index].iter().any(|statement| matches!(&statement.kind,
        MirStmtKind::PrepareFixedAssignment(phase)
        if phase.assignment == *prepared && matches!(phase.phase, runmat_mir::MirFixedPreparationPhase::FinishStep { path_step } if path_step + 1 == prepared.path_len())
    )));
    prepared
}

#[test]
fn if_statement_lowers_to_branch_blocks_and_merge() {
    let mir = lower_mir("function y = choose(c, x); if c; y = x; else; y = 0; end; end");
    let body = mir.bodies.values().next().unwrap();

    assert_eq!(body.blocks.len(), 4);
    assert!(matches!(
        body.blocks[0].terminator.kind,
        MirTerminatorKind::Branch { .. }
    ));
    assert!(matches!(
        body.blocks[1].terminator.kind,
        MirTerminatorKind::Goto(_)
    ));
    assert!(matches!(
        body.blocks[2].terminator.kind,
        MirTerminatorKind::Goto(_)
    ));
    assert!(matches!(
        body.blocks[3].terminator.kind,
        MirTerminatorKind::Return(_)
    ));
}

#[test]
fn if_statement_flows_to_following_statements() {
    let mir = lower_mir("function y = choose(c); if c; y = 1; else; y = 2; end; y = y + 1; end");
    let body = mir.bodies.values().next().unwrap();

    assert_eq!(body.blocks.len(), 4);
    assert_eq!(body.blocks[3].statements.len(), 1);
    assert!(matches!(
        body.blocks[3].statements[0].kind,
        MirStmtKind::Assign { .. }
    ));
    assert!(matches!(
        body.blocks[3].terminator.kind,
        MirTerminatorKind::Return(_)
    ));
}

#[test]
fn elseif_statement_lowers_to_nested_branch_cfg() {
    let mir = lower_mir(
        "function y = choose(c, d); if c; y = 1; elseif d; y = 2; else; y = 3; end; y = y + 1; end",
    );
    let body = mir.bodies.values().next().unwrap();

    assert!(matches!(
        body.blocks[0].terminator.kind,
        MirTerminatorKind::Branch { .. }
    ));
    assert!(
        body.blocks
            .iter()
            .filter(|block| matches!(block.terminator.kind, MirTerminatorKind::Branch { .. }))
            .count()
            >= 2
    );
    assert!(body.blocks.iter().any(|block| block.statements.len() == 1
        && matches!(block.terminator.kind, MirTerminatorKind::Return(_))));
}

#[test]
fn diagnostics_report_maybe_assigned_local_read_after_elseif_without_else() {
    let mir = lower_mir("function y = choose(c, d); if c; y = 1; elseif d; y = 2; end; z = y; end");
    let diagnostics = analyze_assembly(&mir).diagnostics;

    assert!(diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-MIR0002"));
}

#[test]
fn switch_statement_lowers_to_switch_blocks_and_continuation() {
    let mir = lower_mir(
        "function y = choose(x); switch x; case 1; y = 1; otherwise; y = 2; end; y = y + 1; end",
    );
    let body = mir.bodies.values().next().unwrap();

    let MirTerminatorKind::Switch {
        cases, otherwise, ..
    } = &body.blocks[0].terminator.kind
    else {
        panic!("expected switch terminator");
    };
    assert_eq!(cases.len(), 1);
    assert!(body.blocks.iter().any(|block| block.id == *otherwise));
    assert_eq!(body.blocks[1].statements.len(), 1);
    assert!(matches!(
        body.blocks[1].terminator.kind,
        MirTerminatorKind::Return(_)
    ));
}

#[test]
fn diagnostics_report_maybe_assigned_local_read_after_switch() {
    let mir =
        lower_mir("function y = choose(x); switch x; case 1; y = 1; otherwise; end; z = y; end");
    let diagnostics = analyze_assembly(&mir).diagnostics;

    assert!(diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-MIR0002"));
}

#[test]
fn while_loop_lowers_to_branch_body_backedge_and_exit() {
    let mir = lower_mir("function y = spin(c, x); while c; y = x; end; end");
    let body = mir.bodies.values().next().unwrap();

    assert_eq!(body.blocks.len(), 3);
    assert!(matches!(
        body.blocks[0].terminator.kind,
        MirTerminatorKind::Branch { .. }
    ));
    assert!(matches!(
        body.blocks[1].terminator.kind,
        MirTerminatorKind::Goto(target) if target == body.blocks[0].id
    ));
    assert!(matches!(
        body.blocks[2].terminator.kind,
        MirTerminatorKind::Return(_)
    ));
}

#[test]
fn while_loop_exit_flows_to_following_statements() {
    let mir = lower_mir("function y = after_loop(c); while c; y = 1; end; y = y + 1; end");
    let body = mir.bodies.values().next().unwrap();

    let MirTerminatorKind::Branch { else_block, .. } = body.blocks[0].terminator.kind else {
        panic!("expected while branch");
    };
    assert_eq!(else_block, body.blocks[2].id);
    assert_eq!(body.blocks[2].statements.len(), 1);
    assert!(matches!(
        body.blocks[2].terminator.kind,
        MirTerminatorKind::Return(_)
    ));
}

#[test]
fn while_loop_with_prefix_splits_clean_header() {
    let mir = lower_mir("function y = spin(c); y = 0; while c; y = y + 1; end; end");
    let body = mir.bodies.values().next().unwrap();

    assert_eq!(body.blocks.len(), 4);
    assert!(matches!(
        body.blocks[0].terminator.kind,
        MirTerminatorKind::Goto(target) if target == body.blocks[1].id
    ));
    assert_eq!(body.blocks[0].statements.len(), 1);
    assert!(matches!(
        body.blocks[1].terminator.kind,
        MirTerminatorKind::Branch { .. }
    ));
    assert!(body.blocks[1].statements.is_empty());
    assert!(matches!(
        body.blocks[2].terminator.kind,
        MirTerminatorKind::Goto(target) if target == body.blocks[1].id
    ));
}

#[test]
fn for_loop_lowers_to_iteration_terminator_body_backedge_and_exit() {
    let mir = lower_mir("function y = sum_to(n); y = 0; for i = 1:n; y = y + i; end; end");
    let body = mir.bodies.values().next().unwrap();

    assert_eq!(body.blocks.len(), 4);
    assert!(matches!(
        body.blocks[0].terminator.kind,
        MirTerminatorKind::Goto(target) if target == body.blocks[1].id
    ));
    assert_eq!(body.blocks[0].statements.len(), 1);
    assert!(matches!(
        body.blocks[1].terminator.kind,
        MirTerminatorKind::For { .. }
    ));
    assert!(body.blocks[1].statements.is_empty());
    assert!(matches!(
        body.blocks[2].terminator.kind,
        MirTerminatorKind::Goto(target) if target == body.blocks[1].id
    ));
    assert!(matches!(
        body.blocks[3].terminator.kind,
        MirTerminatorKind::Return(_)
    ));
}

#[test]
fn for_loop_exit_flows_to_following_statements() {
    let mir =
        lower_mir("function y = after_loop(n); y = 0; for i = 1:n; y = y + i; end; y = y + 1; end");
    let body = mir.bodies.values().next().unwrap();

    let MirTerminatorKind::For { exit_block, .. } = body.blocks[1].terminator.kind else {
        panic!("expected for terminator");
    };
    assert_eq!(exit_block, body.blocks[3].id);
    assert_eq!(body.blocks[3].statements.len(), 1);
    assert!(matches!(
        body.blocks[3].terminator.kind,
        MirTerminatorKind::Return(_)
    ));
}

#[test]
fn parallel_regions_lower_to_structured_terminators_with_stable_controls() {
    let mir = lower_mir("parfor (i = 1:10, 4); y = i; end; spmd (2, 8); z = 1; end; w = 1;");
    let body = mir.bodies.values().next().unwrap();

    let parfor = body
        .blocks
        .iter()
        .find_map(|block| match &block.terminator.kind {
            MirTerminatorKind::ParFor {
                region,
                maximum_workers,
                body_block,
                exit_block,
                ..
            } => Some((*region, maximum_workers, *body_block, *exit_block)),
            _ => None,
        })
        .expect("parfor terminator");
    let spmd = body
        .blocks
        .iter()
        .find_map(|block| match &block.terminator.kind {
            MirTerminatorKind::Spmd {
                region,
                header,
                body_block,
                exit_block,
            } => Some((*region, header.as_ref(), *body_block, *exit_block)),
            _ => None,
        })
        .expect("spmd terminator");

    assert_eq!(parfor.0 .0.function, runmat_types::ProgramFunctionId(0));
    assert_eq!(parfor.0 .0.ordinal, 0);
    assert!(parfor.1.is_some());
    assert_ne!(parfor.2, parfor.3);
    assert_eq!(spmd.0 .0.function, runmat_types::ProgramFunctionId(0));
    assert_eq!(spmd.0 .0.ordinal, 1);
    assert!(matches!(
        spmd.1,
        runmat_mir::parallel::MirSpmdHeader::Two(_, _)
    ));
    assert_ne!(spmd.2, spmd.3);
    assert_eq!(body.blocks[spmd.3 .0].statements.len(), 1);
}

#[test]
fn parfor_analysis_classifies_loop_broadcast_sliced_reduction_and_private_values() {
    use runmat_types::ParallelVariableRole;

    let mir = lower_mir(
        "a = ones(1, 4); y = zeros(1, 4); total = 0; parfor (i = 1:4, 3); y(i) = a(i); total = total + i; temporary = i * 2; end;",
    );
    let store = analyze_assembly(&mir);
    assert!(
        !store
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "RM-MIR0001"),
        "parfor binding should be initialized on the body edge: {:?}",
        store.diagnostics
    );
    let contract = store
        .parallel
        .parfor_regions
        .first()
        .expect("parfor contract");
    assert_eq!(contract.maximum_workers, Some(runmat_types::LabCount(3)));
    assert!(contract
        .variables
        .iter()
        .any(|variable| matches!(variable.role, ParallelVariableRole::Loop)));
    assert!(contract
        .variables
        .iter()
        .any(|variable| matches!(variable.role, ParallelVariableRole::Broadcast)));
    assert!(contract.variables.iter().any(|variable| matches!(
        variable.role,
        ParallelVariableRole::Sliced {
            access: runmat_types::ParallelSliceAccess {
                axis: runmat_types::ParallelSliceAxis::Linear,
                offset: runmat_types::ParallelSliceOffset::None,
            },
        }
    )));
    assert!(contract.variables.iter().any(|variable| matches!(
        variable.role,
        ParallelVariableRole::Reduction {
            operator: OperatorKind::Add
        }
    )));
    assert!(contract
        .variables
        .iter()
        .any(|variable| matches!(variable.role, ParallelVariableRole::Private)));
    store.parallel.validate().expect("valid parallel manifest");
}

#[test]
fn parallel_region_contracts_preserve_indirect_callable_capabilities() {
    use runmat_types::CapabilityRequirement;

    let parfor = analyze_assembly(&lower_mir(
        "function output = onDevice(input); output = gpuArray(input); end; target = @onDevice; y = zeros(1, 2); parfor i = 1:2; y(i) = target(i); end;",
    ));
    let parfor_contract = parfor
        .parallel
        .parfor_regions
        .first()
        .expect("parfor contract");
    assert!(parfor_contract
        .capabilities
        .0
        .contains(&CapabilityRequirement::ParallelRuntime));
    assert!(parfor_contract
        .capabilities
        .0
        .contains(&CapabilityRequirement::Accelerator));

    let spmd = analyze_assembly(&lower_mir(
        "function output = onDevice(input); output = gpuArray(input); end; target = @onDevice; spmd (2); y = target(1); end;",
    ));
    let spmd_contract = spmd.parallel.spmd_regions.first().expect("SPMD contract");
    assert!(spmd_contract
        .capabilities
        .0
        .contains(&CapabilityRequirement::ParallelRuntime));
    assert!(spmd_contract
        .capabilities
        .0
        .contains(&CapabilityRequirement::Accelerator));
}

#[test]
fn parfor_analysis_distinguishes_linear_and_dimensional_slices() {
    use runmat_types::{ParallelSliceAccess, ParallelVariableRole};

    let mir = lower_mir(
        "linear = zeros(1, 4); columns = zeros(2, 4); parfor i = 1:4; linear(i) = i; columns(:, i) = i; end;",
    );
    let store = analyze_assembly(&mir);
    let contract = store
        .parallel
        .parfor_regions
        .first()
        .expect("parfor contract");
    let accesses = contract
        .variables
        .iter()
        .filter_map(|variable| match variable.role {
            ParallelVariableRole::Sliced { access } => Some(access),
            _ => None,
        })
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        accesses,
        std::collections::BTreeSet::from([
            ParallelSliceAccess::linear(),
            ParallelSliceAccess::dimension(2),
        ])
    );
    store.parallel.validate().expect("valid parallel manifest");
}

#[test]
fn parfor_analysis_preserves_affine_slice_offsets() {
    use runmat_types::{
        ParallelIndexConstant, ParallelSliceOffset, ParallelSliceOffsetOperand,
        ParallelVariableRole,
    };

    let mir = lower_mir(
        "offset = 1; constants = zeros(1, 5); broadcasts = zeros(1, 5); parfor i = 1:4; constants(i + 1) = i; broadcasts(i + offset) = i; end;",
    );
    let store = analyze_assembly(&mir);
    let contract = store
        .parallel
        .parfor_regions
        .first()
        .expect("parfor contract");
    let offsets = contract
        .variables
        .iter()
        .filter_map(|variable| match variable.role {
            ParallelVariableRole::Sliced { access } => Some(access.offset),
            _ => None,
        })
        .collect::<std::collections::BTreeSet<_>>();
    assert!(offsets.contains(&ParallelSliceOffset::Add(
        ParallelSliceOffsetOperand::Constant(ParallelIndexConstant::Unsigned(1))
    )));
    assert!(offsets.iter().any(|offset| matches!(
        offset,
        ParallelSliceOffset::Add(ParallelSliceOffsetOperand::Broadcast(_))
    )));
    store.parallel.validate().expect("valid parallel manifest");
}

#[test]
fn parfor_analysis_rejects_nested_parallel_regions() {
    let mir = lower_mir("parfor i = 1:2; parfor j = 1:2; y(i,j) = i + j; end; end;");
    let store = analyze_assembly(&mir);
    assert!(store
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-MIR0014"));
}

#[test]
fn parfor_analysis_rejects_iteration_escape_and_suspension() {
    for (source, code) in [
        ("parfor i = 1:2; break; end;", "RM-MIR0017"),
        ("parfor i = 1:2; return; end;", "RM-MIR0015"),
        (
            "async function y = f(g); parfor i = 1:2; await(g); end; y = 1; end",
            "RM-MIR0016",
        ),
    ] {
        let store = analyze_assembly(&lower_mir(source));
        assert!(
            store
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.code == code),
            "missing {code}: {:?}",
            store.diagnostics
        );
        assert!(store.parallel.parfor_regions.is_empty());
    }
}

#[test]
fn parfor_analysis_requires_safe_private_and_sliced_classification() {
    for source in ["parfor i=1:3, x(i)=i, end", "parfor i=1:3\nx(i)=i;\nend"] {
        let store = analyze_assembly(&lower_mir(source));
        assert_eq!(
            store.parallel.parfor_regions.len(),
            1,
            "{:?}",
            store.diagnostics
        );
    }
    for source in [
        "c = {-1,2}; parfor i = 1:2; c{i} = abs(c{1}); end;",
        "c = {-1,2}; parfor i = 1:2; c{i} = abs(c{i+1}); end;",
        "a = ones(1, 2); parfor i = 1:2; a(1) = i; end;",
        "y = zeros(2, 2); parfor i = 1:2; y(i, 1) = i; y(1, i) = i; end;",
        "y = zeros(1, 2); parfor i = 1:2; y(i) = y(1) + i; end;",
        "total = 0; y = zeros(1, 2); parfor i = 1:2; y(i) = total; total = total + i; end;",
        "y = zeros(1, 2); parfor i = 1:2; if i > 1; t = i; end; y(i) = t; end;",
    ] {
        let store = analyze_assembly(&lower_mir(source));
        assert!(
            store
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.code == "RM-MIR0019"),
            "missing unsafe-classification diagnostic: {:?}",
            store.diagnostics
        );
        assert!(store.parallel.parfor_regions.is_empty());
    }

    let valid = analyze_assembly(&lower_mir(
        "y = zeros(1, 2); parfor i = 1:2; if i > 1; t = i; else; t = 0; end; y(i) = t; end;",
    ));
    assert!(
        valid
            .diagnostics
            .iter()
            .all(|diagnostic| diagnostic.code != "RM-MIR0019"),
        "valid iteration-local assignment was rejected: {:?}",
        valid.diagnostics
    );
    assert_eq!(valid.parallel.parfor_regions.len(), 1);

    let valid_read_modify_write = analyze_assembly(&lower_mir(
        "y = zeros(1, 2); c = {-1,2}; parfor i = 1:2; y(i) = y(i) + 1; c{i} = abs(c{i}); end;",
    ));
    assert!(
        valid_read_modify_write
            .diagnostics
            .iter()
            .all(|diagnostic| diagnostic.code != "RM-MIR0019"),
        "consistent sliced read/write was rejected: {:?}",
        valid_read_modify_write.diagnostics
    );
    assert_eq!(valid_read_modify_write.parallel.parfor_regions.len(), 1);

    // A temporary struct read through a field access in a call argument is
    // assigned earlier in the same iteration.
    for source in [
        "parfor (i = 1:8, 0); c = struct(\"P\", \"x\"); cs(i) = strcmp(c.P, \"x\"); end;",
        "cs = false(1, 8); parfor (i = 1:8, 0); c = struct(\"P\", \"x\"); cs(i) = strcmp(c.P, \"x\"); end;",
    ] {
        let member_argument = analyze_assembly(&lower_mir(source));
        assert!(
            member_argument
                .diagnostics
                .iter()
                .all(|diagnostic| diagnostic.code != "RM-MIR0019"),
            "iteration-local struct field argument was rejected in {source}: {:?}",
            member_argument.diagnostics
        );
        assert_eq!(member_argument.parallel.parfor_regions.len(), 1);
    }
}

#[test]
fn spmd_analysis_records_admission_captures_outputs_and_legality() {
    let store = analyze_assembly(&lower_mir("x = 4; spmd (2); y = x + 1; end; after = x;"));
    let contract = store.parallel.spmd_regions.first().expect("SPMD contract");
    assert_eq!(
        contract.labs,
        runmat_types::SpmdLabRequirement::Exact {
            labs: runmat_types::LabCount(2),
        }
    );
    assert_eq!(contract.captures.len(), 1);
    assert_eq!(contract.outputs.len(), 1);
    assert!(matches!(
        contract.captures[0].role,
        runmat_types::ParallelVariableRole::Broadcast
    ));
    assert!(matches!(
        contract.outputs[0].role,
        runmat_types::ParallelVariableRole::Private
    ));
    store.parallel.validate().expect("valid SPMD manifest");

    for (assignment, count) in [
        ("v = 1;", 0),
        ("if spmdIndex() == 1; v = 1; else; v = 2; end;", 0),
        ("if spmdIndex() == 1; v = 1; end;", 1),
        ("v = v + 1;", 1),
    ] {
        let source = format!("v = 3; spmd (2); {assignment} y = v; end;");
        let facts = analyze_assembly(&lower_mir(&source));
        let region = &facts.parallel.spmd_regions[0];
        assert_eq!(region.captures.len(), count, "{source}");
        assert_eq!(region.outputs.len(), 2, "{source}");
        facts.parallel.validate().unwrap();
    }

    let nested = analyze_assembly(&lower_mir("spmd (2); spmd (2); x = 1; end; end;"));
    assert!(nested
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-MIR0020"));
    assert!(nested.parallel.spmd_regions.is_empty());
}

#[test]
fn spmd_context_calls_are_classified_as_outputs() {
    let store = analyze_assembly(&lower_mir(
        "spmd; workerIndex = spmdIndex(); workerCount = spmdSize(); labBarrier(); end;",
    ));
    let contract = store.parallel.spmd_regions.first().expect("SPMD contract");
    assert_eq!(contract.outputs.len(), 2, "{contract:?}");
}

#[test]
fn parallel_primitives_lower_to_typed_mir_and_manifest_contracts() {
    let mir = lower_mir(
        "d = distributed([1, 2]); spmd (2); labBarrier(); x = labBroadcast(1, d); labSend(x, 2, 7); ready = labProbe(); total = gplus(1); end;",
    );
    let distributed_ops = mir
        .bodies
        .values()
        .flat_map(|body| &body.blocks)
        .flat_map(|block| &block.statements)
        .filter(|statement| {
            matches!(
                statement.kind,
                runmat_mir::MirStmtKind::Assign {
                    value: runmat_mir::MirRvalue::Distributed(_),
                    ..
                }
            )
        })
        .count();
    let collective_ops = mir
        .bodies
        .values()
        .flat_map(|body| &body.blocks)
        .flat_map(|block| &block.statements)
        .filter(|statement| {
            matches!(
                statement.kind,
                runmat_mir::MirStmtKind::Assign {
                    value: runmat_mir::MirRvalue::Collective(_),
                    ..
                } | runmat_mir::MirStmtKind::Expr(runmat_mir::MirRvalue::Collective(_))
            )
        })
        .count();
    assert_eq!(distributed_ops, 1);
    assert_eq!(collective_ops, 5);

    let store = analyze_assembly(&mir);
    assert_eq!(store.parallel.distributed_values.len(), 1);
    assert!(matches!(
        store.parallel.distributed_values[0].owner,
        runmat_types::DistributedOwner::Client(runmat_types::ProgramFunctionId(0))
    ));
    assert_eq!(store.parallel.collectives.len(), 5);
    store
        .parallel
        .validate()
        .expect("typed parallel primitive manifest");
}

#[test]
fn codistributed_construction_modes_remain_typed_through_mir_and_manifest() {
    use runmat_mir::parallel::{
        MirCodistributedOverload, MirDistributedBuildValidation, MirDistributedOp,
    };
    use runmat_types::{DistributedBuildValidation, DistributedConstruction};

    let mir = lower_mir(
        "input = [1, 2]; selector = 1; worker = 1; codist = codistributor1d(); localPart = 1; dimension = 1; spmd (2); defaultValue = codistributed(input); selectedValue = codistributed(input, selector); designatedValue = codistributed(input, worker, codist); option = 'noCommunication'; builtValue = codistributed.build(localPart, codist, option); [first, last] = globalIndices(builtValue, dimension); end;",
    );
    let operations = mir
        .bodies
        .values()
        .flat_map(|body| &body.blocks)
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            runmat_mir::MirStmtKind::Assign {
                value: runmat_mir::MirRvalue::Distributed(operation),
                ..
            }
            | runmat_mir::MirStmtKind::MultiAssign {
                value: runmat_mir::MirRvalue::Distributed(operation),
                ..
            } => Some(operation),
            _ => None,
        })
        .collect::<Vec<_>>();

    assert!(operations.iter().any(|operation| matches!(
        operation,
        MirDistributedOp::Codistributed {
            overload: MirCodistributedOverload::ReplicatedInputDefault,
            coordination: Some(_),
            ..
        }
    )));
    assert!(operations.iter().any(|operation| matches!(
        operation,
        MirDistributedOp::Codistributed {
            overload: MirCodistributedOverload::CodistributorOrDesignatedWorker { .. },
            coordination: Some(_),
            ..
        }
    )));
    assert!(operations.iter().any(|operation| matches!(
        operation,
        MirDistributedOp::Codistributed {
            overload: MirCodistributedOverload::DesignatedWorkerWithCodistributor { .. },
            coordination: Some(_),
            ..
        }
    )));
    assert!(operations.iter().any(|operation| matches!(
        operation,
        MirDistributedOp::Build {
            validation: MirDistributedBuildValidation::RuntimeOption(_),
            ..
        }
    )));
    assert!(operations.iter().any(|operation| matches!(
        operation,
        MirDistributedOp::GlobalIndices {
            requested_outputs: 2,
            ..
        }
    )));

    let store = analyze_assembly(&mir);
    let constructions = store
        .parallel
        .distributed_values
        .iter()
        .map(|contract| &contract.construction)
        .collect::<Vec<_>>();
    assert!(constructions.contains(&&DistributedConstruction::ReplicatedInputDefault));
    assert!(constructions.contains(&&DistributedConstruction::CodistributorOrDesignatedWorker));
    assert!(constructions.contains(&&DistributedConstruction::DesignatedWorkerWithCodistributor));
    assert!(
        constructions.contains(&&DistributedConstruction::LocalParts {
            has_codistributor: true,
            validation: DistributedBuildValidation::RuntimeOption,
        })
    );
    assert!(store
        .parallel
        .distributed_values
        .iter()
        .all(|contract| contract.coordination.is_some()));
    store
        .parallel
        .validate()
        .expect("typed codistributed construction manifest");
}

#[test]
fn modern_spmd_primitives_keep_dynamic_operands_and_result_arity_in_mir() {
    let mir = lower_mir(
        "spmd; spmdSend(uint64(9), 1, 7); [received, source, tag] = spmdReceive(\"any\", 7); exchanged = spmdSendReceive(1, 1, uint16(5)); total = spmdPlus(uint32(2)); joined = spmdCat(uint16([1, 2]), 2, 1); reduced = spmdReduce(@plus, uint32(3)); spmdBarrier(); end;",
    );
    let operations = mir
        .bodies
        .values()
        .flat_map(|body| &body.blocks)
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            runmat_mir::MirStmtKind::Assign {
                value: runmat_mir::MirRvalue::Collective(operation),
                ..
            }
            | runmat_mir::MirStmtKind::MultiAssign {
                value: runmat_mir::MirRvalue::Collective(operation),
                ..
            }
            | runmat_mir::MirStmtKind::Expr(runmat_mir::MirRvalue::Collective(operation)) => {
                Some(operation)
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(operations.len(), 7);
    assert!(operations.iter().any(|operation| matches!(
        operation,
        runmat_mir::parallel::MirCollectiveOp::Receive {
            requested_outputs: 3,
            source: Some(_),
            tag: Some(_),
            ..
        }
    )));
    assert!(operations.iter().any(|operation| matches!(
        operation,
        runmat_mir::parallel::MirCollectiveOp::Cat {
            input: _,
            dimension: _,
            root: Some(_),
            ..
        }
    )));
    assert!(operations.iter().any(|operation| matches!(
        operation,
        runmat_mir::parallel::MirCollectiveOp::FunctionalReduce {
            reducer: runmat_mir::MirOperand::FunctionHandle(_),
            input: _,
            root: None,
            ..
        }
    )));
    assert!(operations.iter().any(|operation| matches!(
        operation,
        runmat_mir::parallel::MirCollectiveOp::SendReceive {
            destination: _,
            source: _,
            input: _,
            tag: None,
            ..
        }
    )));

    let store = analyze_assembly(&mir);
    assert_eq!(store.parallel.collectives.len(), 7);
    assert!(store.parallel.collectives.iter().any(|contract| matches!(
        contract.operation,
        runmat_types::CollectiveOperation::Receive {
            requested_outputs: 3
        }
    )));
    store.parallel.validate().expect("modern SPMD manifest");
}

#[test]
fn every_mir_construct_has_one_explicit_native_lowering_class() {
    use runmat_mir::{MirConstructKind, NativeLoweringClass};
    use std::collections::HashSet;

    // StatementOutput is a distinct construct from expression evaluation.
    assert_eq!(MirConstructKind::ALL.len(), 62);
    assert_eq!(
        MirConstructKind::ALL
            .into_iter()
            .collect::<HashSet<_>>()
            .len(),
        MirConstructKind::ALL.len()
    );
    let classes = MirConstructKind::ALL
        .into_iter()
        .map(MirConstructKind::native_lowering_class)
        .collect::<HashSet<_>>();
    assert_eq!(
        classes,
        HashSet::from([
            NativeLoweringClass::NativeOperation,
            NativeLoweringClass::RuntimeSlowPath,
            NativeLoweringClass::StructuredSuspendResume,
            NativeLoweringClass::CapabilityRejection,
            NativeLoweringClass::ProvenUnreachable,
        ])
    );
    assert_eq!(
        MirConstructKind::ParFor.native_lowering_class(),
        NativeLoweringClass::StructuredSuspendResume
    );
    assert_eq!(
        MirConstructKind::Spmd.native_lowering_class(),
        NativeLoweringClass::StructuredSuspendResume
    );
    assert_eq!(
        MirConstructKind::CollectiveAllReduce.native_lowering_class(),
        NativeLoweringClass::CapabilityRejection
    );
}

#[test]
fn try_catch_lowers_to_try_catch_blocks_and_merge() {
    let mir = lower_mir("function y = guarded(x); try; y = x; catch err; y = 0; end; end");
    let body = mir.bodies.values().next().unwrap();

    assert_eq!(body.blocks.len(), 4);
    assert!(matches!(
        body.blocks[0].terminator.kind,
        MirTerminatorKind::TryCatch { .. }
    ));
    assert!(matches!(
        body.blocks[1].terminator.kind,
        MirTerminatorKind::Goto(_)
    ));
    assert!(matches!(
        body.blocks[2].terminator.kind,
        MirTerminatorKind::Goto(_)
    ));
    assert!(matches!(
        body.blocks[3].terminator.kind,
        MirTerminatorKind::Return(_)
    ));
}

#[test]
fn try_catch_flows_to_following_statements() {
    let mir =
        lower_mir("function y = guarded(x); try; y = x; catch err; y = 0; end; y = y + 1; end");
    let body = mir.bodies.values().next().unwrap();

    assert_eq!(body.blocks.len(), 4);
    assert_eq!(body.blocks[3].statements.len(), 1);
    assert!(matches!(
        body.blocks[3].terminator.kind,
        MirTerminatorKind::Return(_)
    ));
}

#[test]
fn catch_membership_is_lexical_and_ends_before_merge() {
    let mir =
        lower_mir("function y = guarded(x); try; y = x; catch err; y = 0; end; y = y + 1; end");
    let body = mir.bodies.values().next().unwrap();
    let entry = &body.blocks[0];
    let MirTerminatorKind::TryCatch {
        try_block,
        catch_block,
        ..
    } = entry.terminator.kind
    else {
        panic!("expected try/catch");
    };
    let scope = runmat_mir::CatchScopeId(entry.id.0);
    assert!(body.catch_scopes[&try_block].is_empty());
    assert_eq!(body.catch_scopes[&catch_block], vec![scope]);
    for block in &body.blocks {
        if block.id != catch_block {
            assert!(!body.catch_scopes[&block.id].contains(&scope));
        }
    }
}

#[test]
fn nested_catch_and_loop_exit_restore_lexical_outer_scope() {
    let mir = lower_mir("function y = guarded(x); try; y = x; catch outer; while x; try; y = x; catch inner; break; end; end; y = 2; end; y = 3; end");
    let body = mir.bodies.values().next().unwrap();
    let mut outer_scope = None;
    let mut inner_scope = None;
    for block in &body.blocks {
        if let MirTerminatorKind::TryCatch { catch_block, .. } = block.terminator.kind {
            let scope = runmat_mir::CatchScopeId(block.id.0);
            if body.catch_scopes[&block.id].is_empty() {
                outer_scope = Some(scope);
                assert_eq!(body.catch_scopes[&catch_block], vec![scope]);
            } else {
                inner_scope = Some(scope);
                assert_eq!(
                    body.catch_scopes[&catch_block],
                    vec![outer_scope.unwrap(), scope]
                );
            }
        }
    }
    let outer = outer_scope.expect("outer catch");
    let inner = inner_scope.expect("inner catch");
    assert!(body
        .catch_scopes
        .values()
        .any(|scopes| scopes == &vec![outer]));
    assert!(body.catch_scopes.values().any(|scopes| scopes.is_empty()));
    assert!(body
        .catch_scopes
        .values()
        .any(|scopes| scopes == &vec![outer, inner]));
}

#[test]
fn break_in_loop_lowers_to_exit_edge() {
    let mir = lower_mir("function y = first(c); while c; break; end; y = 1; end");
    let body = mir.bodies.values().next().unwrap();

    let MirTerminatorKind::Branch { else_block, .. } = body.blocks[0].terminator.kind else {
        panic!("expected while branch");
    };
    assert!(matches!(
        body.blocks[1].terminator.kind,
        MirTerminatorKind::Goto(target) if target == else_block
    ));
}

#[test]
fn continue_in_loop_lowers_to_loop_condition_edge() {
    let mir = lower_mir("function y = again(c); while c; continue; end; y = 1; end");
    let body = mir.bodies.values().next().unwrap();

    assert!(matches!(
        body.blocks[1].terminator.kind,
        MirTerminatorKind::Goto(target) if target == body.blocks[0].id
    ));
}

#[test]
fn return_in_nested_block_lowers_to_return_terminator() {
    let mir = lower_mir("function y = done(c); if c; return; else; y = 1; end; end");
    let body = mir.bodies.values().next().unwrap();

    assert!(matches!(
        body.blocks[1].terminator.kind,
        MirTerminatorKind::Return(_)
    ));
    assert!(matches!(
        body.blocks[2].terminator.kind,
        MirTerminatorKind::Goto(_)
    ));
}

#[test]
fn ordinary_dotted_indexing_lowers_as_one_ordered_mir_path() {
    let mir = lower_mir("obj = 1; i = 1; y = obj.method(i).field{i};");
    let body = mir.bodies.values().next().unwrap();
    let chain = body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| match &statement.kind {
            MirStmtKind::MultiAssign {
                targets,
                value: MirRvalue::SubscriptChain(chain),
            } => {
                assert_eq!(targets.requested_outputs, RequestedOutputCount::Exactly(1));
                assert!(matches!(
                    targets.targets.as_slice(),
                    [MirOutputTarget::Place(_)]
                ));
                Some(chain)
            }
            _ => None,
        })
        .expect("typed MIR subscript chain");
    assert!(matches!(chain.root, MirOperand::Local(_)));
    assert!(matches!(
        chain.steps.as_slice(),
        [
            runmat_mir::MirSubscriptStep::DottedInvoke { member: method, arguments, .. },
            runmat_mir::MirSubscriptStep::Member(field),
            runmat_mir::MirSubscriptStep::Index(brace),
        ] if method.0 == "method"
            && field.0 == "field"
            && arguments.len() == 1
            && brace.kind == runmat_hir::IndexKind::Brace
    ));
    assert_eq!(
        chain.context,
        runmat_types::ObjectIndexingContext::Expression
    );
}

#[test]
fn analysis_store_wire_form_interns_program_point_facts() {
    let store = analyze_assembly(&lower_mir(
        "x = 1; y = zeros(1, 4); for k = 1:4; y(k) = x + k; z = y * 2; end; w = sum(z);",
    ));
    let bytes = store.canonical_bytes().expect("encode analysis store");
    let decoded: runmat_mir::analysis::AnalysisStore =
        serde_json::from_slice(&bytes).expect("decode analysis store");
    assert_eq!(decoded, store);
    let wire: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(decoded.canonical_bytes().unwrap(), bytes);
    let mut legacy = wire.clone();
    let mut row = Vec::new();
    let mut delta = None;
    for (index, point) in legacy["program_points"]["points"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        if let Some(changes) = point.as_object_mut().unwrap().remove("changes") {
            delta = Some(index);
            let mut updates = point["locals"].as_array().unwrap().iter();
            for (slot, marker) in row.iter_mut().zip(changes.as_str().unwrap().bytes()) {
                if marker == b'1' {
                    *slot = updates.next().unwrap().clone();
                }
            }
            assert!(updates.next().is_none());
            point["locals"] = serde_json::Value::Array(row.clone());
        } else {
            row = point["locals"].as_array().unwrap().clone();
        }
    }
    let mut malformed = wire.clone();
    let index = delta.expect("successive points should reuse local facts");
    malformed["program_points"]["points"][index]["changes"] = "invalid".into();
    assert!(serde_json::from_value::<runmat_mir::analysis::AnalysisStore>(malformed).is_err());
    legacy["revision"]["schema_version"] = 10.into();
    let mut prior: runmat_mir::analysis::AnalysisStore =
        serde_json::from_value(legacy.clone()).unwrap();
    assert!(prior.revision.validate_current().is_err());
    prior.revision.schema_version = store.revision.schema_version;
    assert_eq!(prior, store);
    for point in legacy["program_points"]["points"].as_array_mut().unwrap() {
        for local in point["locals"].as_array_mut().unwrap() {
            local[2] = match local[2].as_str().unwrap() {
                "u" => "unassigned",
                "m" => "maybe_assigned",
                "d" => "definitely_assigned",
                other => panic!("unexpected assignment tag {other}"),
            }
            .into();
        }
    }
    assert!(serde_json::to_vec(&legacy).unwrap().len() > bytes.len());
    legacy["revision"]["schema_version"] = 9.into();
    let mut previous: runmat_mir::analysis::AnalysisStore = serde_json::from_value(legacy).unwrap();
    assert!(previous.revision.validate_current().is_err());
    previous.revision.schema_version = store.revision.schema_version;
    assert_eq!(previous, store);
    let facts = wire["program_points"]["facts"].as_array().unwrap();
    let locals: usize = store.program_points.iter().map(|p| p.locals.len()).sum();
    assert!(
        !facts.is_empty() && facts.len() < locals,
        "{} facts for {locals} locals",
        facts.len()
    );
}

#[test]
fn parfor_member_argument_has_the_effects_of_the_member_read() {
    // `f(c.P)` expands `c.P` as a comma list; it reads the same property as
    // `p = c.P; f(p)` and must not make the region effect-unknown.
    let effects = |source: &str| {
        let store = analyze_assembly(&lower_mir(source));
        assert_eq!(store.parallel.parfor_regions.len(), 1, "{source}");
        store.parallel.parfor_regions[0].effects.clone()
    };
    let assigned = effects(
        "s = zeros(1, 4); parfor (i = 1:4, 2); c = getCurrentCluster(); p = c.Profile; s(i) = strcmp(p, 'Processes'); end;",
    );
    let argument = effects(
        "s = zeros(1, 4); parfor (i = 1:4, 2); c = getCurrentCluster(); s(i) = strcmp(c.Profile, 'Processes'); end;",
    );
    assert!(
        !argument.0.contains(&runmat_types::EffectKind::Unknown),
        "{argument:?}"
    );
    assert_eq!(argument, assigned);
}

#[test]
fn parfor_reduction_accepts_a_call_operand() {
    // MATLAB classifies `s` as a reduction variable whether the right operand
    // is a temporary or a function call.
    for source in [
        "s = 0; parfor i = 1:4; s = s + helper(i); end;",
        "s = 0; parfor i = 1:4; s = helper(i) + s; end;",
        "s = 1; parfor i = 1:4; s = s * helper(i, 2); end;",
        "s = 0; parfor i = 1:4; t = helper(i); s = s + t; end;",
    ] {
        let mir = lower_mir(source);
        let store = analyze_assembly(&mir);
        assert!(
            store
                .diagnostics
                .iter()
                .all(|diagnostic| diagnostic.code != "RM-MIR0019"),
            "reduction with a call operand was rejected in {source}: {:?}\n{:#?}",
            store.diagnostics,
            mir.bodies
                .values()
                .flat_map(|body| body.blocks.iter().flat_map(|block| block.statements.iter()))
                .map(|statement| &statement.kind)
                .collect::<Vec<_>>()
        );
        assert_eq!(store.parallel.parfor_regions.len(), 1, "{source}");
    }
}
