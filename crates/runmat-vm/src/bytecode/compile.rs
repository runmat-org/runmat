#[cfg(feature = "native-accel")]
use crate::accel::graph::build_accel_graph;
#[cfg(feature = "native-accel")]
use crate::accel::stack_layout::annotate_fusion_groups_with_stack_layout;
#[cfg(feature = "native-accel")]
use crate::bytecode::instr::Instr;
use crate::bytecode::program::FunctionBytecode;
use crate::bytecode::{Bytecode, FunctionRegistry};
use crate::compiler::{CompileError, Compiler};
use crate::layout::derive_layout;
use runmat_hir::{EntrypointId, FunctionId, HirAssembly};
use runmat_mir::MirAssembly;
use runmat_mir::{MirRvalue, MirStmtKind, MirTerminatorKind};
use std::collections::{HashMap, HashSet};

#[cfg(feature = "native-accel")]
#[path = "compile/function_fusion.rs"]
mod function_fusion;
#[cfg(all(test, feature = "native-accel"))]
#[path = "compile/fusion_admission_tests.rs"]
mod fusion_admission_tests;
#[cfg(feature = "native-accel")]
#[path = "compile/fusion_windows.rs"]
pub(crate) mod fusion_windows;
#[cfg(feature = "native-accel")]
#[path = "compile/semantic_fusion_candidates.rs"]
mod semantic_fusion_candidates;
#[cfg(feature = "native-accel")]
use semantic_fusion_candidates::derive_semantic_fusion_candidate_groups;

#[cfg(test)]
#[path = "compile/statement_outputs_tests.rs"]
mod statement_outputs_tests;

#[cfg(test)]
#[path = "compile/statement_pc_tests.rs"]
mod statement_pc_tests;

#[cfg(test)]
#[path = "compile/indexed_assignment_tests.rs"]
mod indexed_assignment_tests;

#[cfg(all(test, not(feature = "native-accel")))]
#[path = "compile/no_acceleration_tests.rs"]
mod no_acceleration_tests;

pub fn compile(
    hir: &HirAssembly,
    mir: &MirAssembly,
    entrypoint: EntrypointId,
) -> Result<Bytecode, CompileError> {
    let analysis = runmat_mir::analysis::analyze_assembly(mir);
    compile_with_bound_analysis(hir, mir, entrypoint, &analysis)
}

/// Compile bytecode while binding the authoritative whole-function semantic
/// requirements produced by MIR analysis into every serialized function.
pub fn compile_with_analysis(
    hir: &HirAssembly,
    mir: &MirAssembly,
    entrypoint: EntrypointId,
    analysis: &runmat_mir::analysis::AnalysisStore,
) -> Result<Bytecode, CompileError> {
    compile_with_bound_analysis(hir, mir, entrypoint, analysis)
}

fn compile_with_bound_analysis(
    hir: &HirAssembly,
    mir: &MirAssembly,
    entrypoint: EntrypointId,
    analysis: &runmat_mir::analysis::AnalysisStore,
) -> Result<Bytecode, CompileError> {
    // Retain the typed context failure before layout's broader structural
    // validation formats its diagnostic as text.
    for body in mir.bodies.values() {
        body.validate_prepared_assignment_index_contexts()
            .map_err(|error| {
                CompileError::new(error.to_string()).with_identifier(error.identifier())
            })?;
    }
    #[cfg(feature = "native-accel")]
    let stage_analysis = crate::bytecode::fusion_stage::OrderedFusionStageAnalysis::new(analysis);
    let layout = derive_layout(hir, mir)
        .map_err(|err| CompileError::new(format!("failed to derive VM layout: {err:?}")))?;
    if layout
        .entrypoints
        .get(&entrypoint)
        .and_then(|entry| mir.bodies.get(&entry.target))
        .is_some_and(|body| body.abi.ordered_inputs.is_some())
    {
        return Err(CompileError::new(
            "ordered function inputs require invocation of the selected function body",
        ));
    }
    let mut c = Compiler::new(hir, mir, layout, entrypoint)?;
    c.compile()?;
    let bound_functions = compile_semantic_functions(
        hir,
        mir,
        c.layout.as_ref().unwrap(),
        Some(entrypoint),
        analysis,
        &[],
        #[cfg(feature = "native-accel")]
        stage_analysis,
    )?;
    let mut function_registry = FunctionRegistry::new(bound_functions.clone());
    let artifact_revision = super::InstructionWireRevision::for_compiled_instructions(
        c.instructions.iter().chain(
            bound_functions
                .values()
                .flat_map(|function| &function.instructions),
        ),
    )
    .with_ordered_inputs(
        bound_functions
            .values()
            .any(|function| function.ordered_inputs.is_some()),
    );
    function_registry.artifact_revision = artifact_revision;
    #[cfg(feature = "native-accel")]
    function_registry.finalize_selected_image_views();
    let (mut var_names, initially_unassigned_slots) = c
        .layout
        .as_ref()
        .and_then(|layout| {
            let entrypoint_layout = layout.entrypoints.get(&entrypoint)?;
            let function_layout = layout.functions.get(&entrypoint_layout.target)?;
            Some((
                entrypoint_layout
                    .exports
                    .iter()
                    .map(|export| (export.slot.0, export.name.clone()))
                    .collect::<HashMap<_, _>>(),
                function_layout_initially_unassigned_slots(hir, function_layout),
            ))
        })
        .unwrap_or_default();
    if let Some(function_layout) = c.layout.as_ref().and_then(|layout| {
        let entrypoint_layout = layout.entrypoints.get(&entrypoint)?;
        layout.functions.get(&entrypoint_layout.target)
    }) {
        // A current-workspace eval may assign a name that was only read later
        // in this entrypoint. Its ExternalWorkspace slot is not an export, but
        // it must share the frame's name-to-slot map so eval commits into the
        // exact slot the later LoadVar will read. The existing unassigned set
        // keeps it invisible until an actual workspace assignment occurs.
        for (binding, slot) in &function_layout.binding_slots {
            let hir_binding = hir.bindings.get(binding.0).ok_or_else(|| {
                CompileError::new("entrypoint workspace binding has no HIR owner")
            })?;
            if !matches!(hir_binding.role, runmat_hir::BindingRole::ExternalWorkspace) {
                continue;
            }
            if let Some(previous) = var_names.insert(slot.0, hir_binding.name.0.clone()) {
                if previous != hir_binding.name.0 {
                    return Err(CompileError::new(
                        "entrypoint workspace binding collides with an export slot",
                    ));
                }
            }
        }
    }
    let entrypoint_target = hir
        .entrypoints
        .iter()
        .find(|candidate| candidate.id == entrypoint)
        .map(|candidate| candidate.target);
    #[cfg(feature = "native-accel")]
    let mut fusion_metadata = derive_semantic_fusion_metadata(mir, entrypoint_target);
    #[cfg(feature = "native-accel")]
    let instruction_windows = derive_semantic_fusion_instruction_windows(
        &c.instructions,
        &c.instr_spans,
        &fusion_metadata.mir_fusion_candidate_groups,
    );
    #[cfg(feature = "native-accel")]
    {
        fusion_metadata.instruction_window_count = instruction_windows.len();
        fusion_metadata.instruction_windows = instruction_windows.clone();
    }
    #[cfg(feature = "native-accel")]
    let (accel_graph, fusion_groups) = if fusion_metadata.mir_fusion_candidate_group_count == 0
        || instruction_windows.is_empty()
    {
        (None, Vec::new())
    } else {
        let accel_graph = build_accel_graph(&c.instructions, &c.var_types);
        // Compile-time ownership is semantic-window scaffolding only; runtime fusion plan
        // preparation performs node reconciliation against the accel graph.
        let mut fusion_groups =
            derive_semantic_fusion_groups_from_instruction_windows(&instruction_windows);
        if !fusion_groups.is_empty() {
            annotate_fusion_groups_with_stack_layout(
                &c.instructions,
                &accel_graph,
                &mut fusion_groups,
            );
            fusion_groups.retain(|group| {
                fusion_group_within_semantic_candidate_spans(
                    group,
                    &c.instr_spans,
                    &fusion_metadata.mir_fusion_candidate_groups,
                )
            });
        }
        // Preserve accel graph whenever semantic candidate/window scaffolds exist.
        // Runtime planning owns final executable-group reconciliation and may still
        // recover groups from semantic windows when compile groups are empty.
        (Some(accel_graph), fusion_groups)
    };
    let async_metadata = derive_semantic_async_metadata(mir, entrypoint_target);

    crate::bytecode::validate_sequence_register_flow(&c.instructions).map_err(CompileError::new)?;

    let source_id = entrypoint_target
        .and_then(|function_id| {
            hir.functions
                .iter()
                .find(|function| function.id == function_id)
        })
        .and_then(|function| hir.modules.get(function.module.0))
        .map(|module| crate::bytecode::BytecodeSourceRef::Program(module.source_id));

    let resume_points = entrypoint_target
        .and_then(|function| c.layout.as_ref()?.functions.get(&function))
        .map(|layout| layout.resume_points.clone())
        .unwrap_or_default();
    #[cfg(feature = "native-accel")]
    {
        fusion_metadata.stage_projection = entrypoint_target
            .and_then(|function| mir.bodies.get(&function))
            .and_then(|body| {
                stage_analysis.and_then(|selected| {
                    crate::bytecode::FusionStageProjection::project(
                        body,
                        selected,
                        crate::bytecode::FusionStageSelectionOrigin::EntrypointStream,
                        c.layout.as_ref()?.functions.get(&body.function)?,
                        crate::bytecode::fusion_stage::FusionStageStream {
                            instructions: &c.instructions,
                            catch_scopes: &c.catch_scopes,
                            resume_points: &resume_points,
                            source_id,
                            var_count: c.var_count,
                        },
                    )
                })
            })
            .map(std::sync::Arc::new);
    }

    let stack_geometry =
        crate::bytecode::derive_stack_geometry(&c.instructions).map_err(CompileError::new)?;
    let bytecode = Bytecode {
        artifact_revision,
        active_function: entrypoint_target,
        active_class_method_owner: None,
        instructions: c.instructions,
        stack_geometry,
        catch_scopes: c.catch_scopes,
        instr_spans: c.instr_spans,
        call_arg_spans: c.call_arg_spans,
        coverage_sites: Vec::new(),
        resume_points,
        source_id,
        var_count: c.var_count,
        bound_functions,
        function_registry,
        var_types: c.var_types,
        var_names,
        initially_unassigned_slots,
        layout: c.layout,
        #[cfg(feature = "native-accel")]
        function_private_layout: None,
        #[cfg(feature = "native-accel")]
        sealed_function_image: super::program::SealedFunctionImage::Unsealed,
        async_metadata,
        regions: Vec::new(),
        parfor_regions: Vec::new(),
        spmd_regions: Vec::new(),
        distributed_values: Vec::new(),
        collective_contracts: Vec::new(),
        #[cfg(feature = "native-accel")]
        accel_graph,
        #[cfg(feature = "native-accel")]
        fusion_groups,
        #[cfg(feature = "native-accel")]
        fusion_metadata,
    };
    #[cfg(feature = "native-accel")]
    let _ = bytecode.sealed_selected_image_regions();
    Ok(bytecode)
}

fn derive_semantic_async_metadata(
    mir: &MirAssembly,
    entrypoint_target: Option<FunctionId>,
) -> crate::bytecode::AsyncMetadata {
    let mut spawn_sites = Vec::new();
    let mut await_sites = Vec::new();
    let mut function_ids: Vec<_> = if let Some(function) = entrypoint_target {
        vec![function]
    } else {
        mir.bodies.keys().copied().collect()
    };
    function_ids.sort_by_key(|id| id.0);
    for function_id in function_ids {
        let Some(body) = mir.bodies.get(&function_id) else {
            continue;
        };
        for block in &body.blocks {
            for (stmt_index, stmt) in block.statements.iter().enumerate() {
                let value = match &stmt.kind {
                    MirStmtKind::PreparedAssign { value, .. }
                    | MirStmtKind::Assign { value, .. }
                    | MirStmtKind::MultiAssign { value, .. }
                    | MirStmtKind::SequenceAssign { value, .. }
                    | MirStmtKind::Expr(value) => value,
                    MirStmtKind::PrepareFixedAssignment(_)
                    | MirStmtKind::PlaceMutation(_)
                    | MirStmtKind::CaptureSequence { .. }
                    | MirStmtKind::WorkspaceEffect { .. }
                    | MirStmtKind::StatementOutput(_)
                    | MirStmtKind::EnvironmentEffect(_) => continue,
                };
                if matches!(value, MirRvalue::Spawn(_)) {
                    spawn_sites.push(crate::bytecode::SpawnSite {
                        function: body.function,
                        block: block.id,
                        stmt_index,
                    });
                }
            }
            if let MirTerminatorKind::Await { resume, .. } = &block.terminator.kind {
                await_sites.push(crate::bytecode::AwaitSite {
                    function: body.function,
                    block: block.id,
                    resume: *resume,
                });
            }
        }
    }
    crate::bytecode::AsyncMetadata {
        mir_spawn_site_count: spawn_sites.len(),
        mir_spawn_sites: spawn_sites,
        mir_await_site_count: await_sites.len(),
        mir_await_sites: await_sites,
        runtime_model: crate::bytecode::program::AsyncRuntimeModel::LazyFutureDescriptorLane,
    }
}

#[cfg(feature = "native-accel")]
fn derive_semantic_fusion_metadata(
    mir: &MirAssembly,
    entrypoint_target: Option<FunctionId>,
) -> crate::bytecode::FusionMetadata {
    let (mir_fusion_signal_count, mir_fusion_candidate_groups) =
        derive_semantic_fusion_candidate_groups(mir, entrypoint_target);
    crate::bytecode::FusionMetadata {
        mir_fusion_signal_count,
        mir_fusion_candidate_group_count: mir_fusion_candidate_groups.len(),
        mir_fusion_candidate_groups,
        instruction_window_count: 0,
        instruction_windows: Vec::new(),
        stage_projection: None,
        selected_image: Default::default(),
    }
}

#[cfg(feature = "native-accel")]
fn merge_stmt_run_span(
    block: &runmat_mir::BasicBlock,
    stmt_start: usize,
    stmt_end: usize,
) -> runmat_hir::Span {
    let mut iter = block.statements[stmt_start..stmt_end]
        .iter()
        .map(|stmt| stmt.span);
    let Some(first) = iter.next() else {
        return runmat_hir::Span::default();
    };
    iter.fold(first, runmat_hir::merge_span)
}

#[cfg(feature = "native-accel")]
fn source_span_contains(outer: runmat_hir::Span, inner: runmat_hir::Span) -> bool {
    outer.start <= inner.start && inner.end <= outer.end
}

#[cfg(all(feature = "native-accel", test))]
fn candidates_touch_accel_capable_instruction(
    instructions: &[Instr],
    instr_spans: &[runmat_hir::Span],
    candidate_groups: &[crate::bytecode::FusionCandidateGroup],
) -> bool {
    if instructions.is_empty() || instr_spans.is_empty() || candidate_groups.is_empty() {
        return false;
    }
    instructions
        .iter()
        .enumerate()
        .filter(|(index, _)| *index < instr_spans.len())
        .any(|(index, instr)| {
            let span = instr_spans[index];
            candidate_groups
                .iter()
                .any(|candidate| source_span_contains(candidate.source_span, span))
                && instr_is_accel_capable(instr)
        })
}

#[cfg(all(feature = "native-accel", test))]
fn instr_is_accel_capable(instr: &Instr) -> bool {
    instr_fusion_signal_kind(instr).is_some()
}

#[cfg(feature = "native-accel")]
fn fusion_group_within_semantic_candidate_spans(
    group: &runmat_accelerate::fusion::FusionGroup,
    instr_spans: &[runmat_hir::Span],
    candidate_groups: &[crate::bytecode::FusionCandidateGroup],
) -> bool {
    if instr_spans.is_empty()
        || group.span.start > group.span.end
        || group.span.start >= instr_spans.len()
    {
        return false;
    }
    let end = group.span.end.min(instr_spans.len().saturating_sub(1));
    let candidate_spans: Vec<_> = candidate_groups
        .iter()
        .map(|group| group.source_span)
        .collect();
    candidate_spans.iter().any(|candidate| {
        instr_spans[group.span.start..=end]
            .iter()
            .all(|span| source_span_contains(*candidate, *span))
    })
}

#[cfg(all(feature = "native-accel", test))]
fn derive_semantic_fusion_groups_from_candidates(
    instruction_windows: &[crate::bytecode::FusionInstructionWindow],
    accel_graph: &runmat_accelerate::graph::AccelGraph,
) -> Vec<runmat_accelerate::fusion::FusionGroup> {
    let mut groups = Vec::new();
    let mut assigned_nodes = HashSet::new();

    for window in instruction_windows {
        let nodes = accel_nodes_for_instruction_window(accel_graph, window, &assigned_nodes);
        if nodes.is_empty() {
            continue;
        }
        for node_id in &nodes {
            assigned_nodes.insert(*node_id);
        }
        let kind = infer_semantic_fusion_kind(window.kind);
        groups.push(runmat_accelerate::fusion::FusionGroup {
            id: groups.len(),
            kind,
            nodes,
            shape: runmat_accelerate::graph::ShapeInfo::Unknown,
            span: window.span.clone(),
            pattern: None,
            stack_layout: None,
        });
    }

    groups
}

#[cfg(all(feature = "native-accel", test))]
fn derive_semantic_fusion_groups_preserving_unmapped_windows(
    instruction_windows: &[crate::bytecode::FusionInstructionWindow],
    accel_graph: &runmat_accelerate::graph::AccelGraph,
) -> Vec<runmat_accelerate::fusion::FusionGroup> {
    let mut groups = Vec::new();
    let mut assigned_nodes = HashSet::new();

    for window in instruction_windows {
        let nodes = accel_nodes_for_instruction_window(accel_graph, window, &assigned_nodes);
        for node_id in &nodes {
            assigned_nodes.insert(*node_id);
        }
        groups.push(runmat_accelerate::fusion::FusionGroup {
            id: groups.len(),
            kind: infer_semantic_fusion_kind(window.kind),
            nodes,
            shape: runmat_accelerate::graph::ShapeInfo::Unknown,
            span: window.span.clone(),
            pattern: None,
            stack_layout: None,
        });
    }

    groups
}

#[cfg(feature = "native-accel")]
fn derive_semantic_fusion_groups_from_instruction_windows(
    instruction_windows: &[crate::bytecode::FusionInstructionWindow],
) -> Vec<runmat_accelerate::fusion::FusionGroup> {
    instruction_windows
        .iter()
        .enumerate()
        .map(|(id, window)| runmat_accelerate::fusion::FusionGroup {
            id,
            kind: infer_semantic_fusion_kind(window.kind),
            nodes: Vec::new(),
            shape: runmat_accelerate::graph::ShapeInfo::Unknown,
            span: window.span.clone(),
            pattern: None,
            stack_layout: None,
        })
        .collect()
}

#[cfg(all(feature = "native-accel", test))]
fn accel_nodes_for_instruction_window(
    accel_graph: &runmat_accelerate::graph::AccelGraph,
    window: &crate::bytecode::FusionInstructionWindow,
    assigned_nodes: &HashSet<runmat_accelerate::graph::NodeId>,
) -> Vec<runmat_accelerate::graph::NodeId> {
    let mut nodes: Vec<_> = accel_graph
        .nodes
        .iter()
        .filter(|node| {
            !assigned_nodes.contains(&node.id)
                && accel_node_matches_semantic_window_kind(node, window.kind)
                && accel_node_span_matches_instruction_window(node, window)
        })
        .map(|node| node.id)
        .collect();
    nodes.sort_unstable_by_key(|node_id| {
        accel_graph
            .node(*node_id)
            .map(|node| (node.span.start, node.span.end, node.id))
            .unwrap_or((usize::MAX, usize::MAX, *node_id))
    });
    nodes.dedup();
    nodes
}

#[cfg(all(feature = "native-accel", test))]
fn accel_node_span_matches_instruction_window(
    node: &runmat_accelerate::graph::AccelNode,
    window: &crate::bytecode::FusionInstructionWindow,
) -> bool {
    // Compile-time mapping is strict: only contained spans are assigned.
    // Broader reconciliation remains runtime-owned in fusion plan sanitization.
    node.span.start >= window.span.start && node.span.end <= window.span.end
}

#[cfg(all(feature = "native-accel", test))]
fn accel_node_has_semantic_signal(node: &runmat_accelerate::graph::AccelNode) -> bool {
    node.tags.iter().any(|tag| {
        matches!(
            tag,
            runmat_accelerate::graph::AccelGraphTag::Unary
                | runmat_accelerate::graph::AccelGraphTag::Elementwise
                | runmat_accelerate::graph::AccelGraphTag::Reduction
                | runmat_accelerate::graph::AccelGraphTag::MatMul
                | runmat_accelerate::graph::AccelGraphTag::Transpose
        )
    })
}

#[cfg(all(feature = "native-accel", test))]
fn accel_node_matches_semantic_window_kind(
    node: &runmat_accelerate::graph::AccelNode,
    kind: crate::bytecode::FusionInstructionKind,
) -> bool {
    let has_semantic_signal = accel_node_has_semantic_signal(node);
    if !has_semantic_signal {
        // If graph tags are absent, fall back to accel category compatibility
        // instead of admitting any span-matched node.
        return match kind {
            crate::bytecode::FusionInstructionKind::Elementwise => matches!(
                node.category,
                runmat_accelerate::graph::AccelOpCategory::Elementwise
                    | runmat_accelerate::graph::AccelOpCategory::Transpose
            ),
            crate::bytecode::FusionInstructionKind::Reduction => {
                matches!(
                    node.category,
                    runmat_accelerate::graph::AccelOpCategory::Reduction
                )
            }
            crate::bytecode::FusionInstructionKind::Matmul => {
                matches!(
                    node.category,
                    runmat_accelerate::graph::AccelOpCategory::MatMul
                )
            }
        };
    }
    let has_reduction = node
        .tags
        .iter()
        .any(|tag| matches!(tag, runmat_accelerate::graph::AccelGraphTag::Reduction));
    let has_matmul = node
        .tags
        .iter()
        .any(|tag| matches!(tag, runmat_accelerate::graph::AccelGraphTag::MatMul));
    match kind {
        crate::bytecode::FusionInstructionKind::Elementwise => !has_reduction && !has_matmul,
        crate::bytecode::FusionInstructionKind::Reduction => !has_matmul,
        crate::bytecode::FusionInstructionKind::Matmul => true,
    }
}

#[cfg(feature = "native-accel")]
pub(crate) fn derive_semantic_fusion_instruction_windows(
    instructions: &[Instr],
    instr_spans: &[runmat_hir::Span],
    candidate_groups: &[crate::bytecode::FusionCandidateGroup],
) -> Vec<crate::bytecode::FusionInstructionWindow> {
    if instructions.is_empty() || instr_spans.is_empty() || candidate_groups.is_empty() {
        return Vec::new();
    }

    // Sweep source starts and query the earliest candidate whose source end
    // still contains each signal. This preserves candidate-order ownership of
    // overlapping spans without rescanning the entire stream per candidate.
    let mut ends = candidate_groups
        .iter()
        .map(|candidate| candidate.source_span.end)
        .collect::<Vec<_>>();
    ends.sort_unstable();
    ends.dedup();
    let mut candidate_order = (0..candidate_groups.len()).collect::<Vec<_>>();
    candidate_order.sort_by_key(|index| (candidate_groups[*index].source_span.start, *index));
    let mut signals = instructions
        .iter()
        .enumerate()
        .take(instr_spans.len())
        .filter_map(|(pc, instruction)| {
            instr_fusion_signal_kind(instruction).map(|kind| (pc, kind))
        })
        .collect::<Vec<_>>();
    signals.sort_by_key(|(pc, _)| (instr_spans[*pc].start, *pc));
    let mut minimum_candidate = vec![usize::MAX; ends.len() + 1];
    let mut by_candidate = vec![Vec::new(); candidate_groups.len()];
    let mut next_candidate = 0;
    for (pc, kind) in signals {
        let span = instr_spans[pc];
        while next_candidate < candidate_order.len()
            && candidate_groups[candidate_order[next_candidate]]
                .source_span
                .start
                <= span.start
        {
            let id = candidate_order[next_candidate];
            let end_index = ends
                .binary_search(&candidate_groups[id].source_span.end)
                .unwrap();
            let mut bit = ends.len() - end_index;
            while bit <= ends.len() {
                minimum_candidate[bit] = minimum_candidate[bit].min(id);
                bit += bit & bit.wrapping_neg();
            }
            next_candidate += 1;
        }
        let end_index = ends.partition_point(|end| *end < span.end);
        let mut bit = ends.len() - end_index;
        let mut owner = usize::MAX;
        while bit > 0 {
            owner = owner.min(minimum_candidate[bit]);
            bit &= bit - 1;
        }
        if owner != usize::MAX {
            by_candidate[owner].push((pc, kind));
        }
    }
    let mut windows = Vec::new();
    for mut assigned in by_candidate {
        assigned.sort_by_key(|(pc, _)| *pc);
        let mut group = fusion_windows::FusionWindowGroup::default();
        for (pc, kind) in assigned {
            group.push(pc, kind, &mut windows);
        }
        group.finish(&mut windows);
    }
    windows
}

#[cfg(feature = "native-accel")]
pub(crate) fn instr_fusion_signal_kind(
    instr: &Instr,
) -> Option<crate::bytecode::FusionInstructionKind> {
    match instr {
        // Operand shapes are not available in the instruction stream. The
        // runtime graph refines scalar multiplication back to elementwise.
        Instr::Mul => Some(crate::bytecode::FusionInstructionKind::Matmul),
        Instr::Add
        | Instr::Sub
        | Instr::RightDiv
        | Instr::LeftDiv
        | Instr::Pow
        | Instr::Neg
        | Instr::UPlus
        | Instr::Transpose
        | Instr::ConjugateTranspose
        | Instr::ElemMul
        | Instr::ElemDiv
        | Instr::ElemPow
        | Instr::ElemLeftDiv
        | Instr::LessEqual
        | Instr::Less
        | Instr::Greater
        | Instr::GreaterEqual
        | Instr::Equal
        | Instr::NotEqual => Some(crate::bytecode::FusionInstructionKind::Elementwise),
        Instr::CallBuiltinMulti(name, arguments, outputs) => {
            crate::accel::fusion_declaration::call_kind(name, *arguments, *outputs)
        }
        _ => None,
    }
}

#[cfg(feature = "native-accel")]
fn infer_semantic_fusion_kind(
    kind_hint: crate::bytecode::FusionInstructionKind,
) -> runmat_accelerate::fusion::FusionKind {
    match kind_hint {
        crate::bytecode::FusionInstructionKind::Matmul => {
            runmat_accelerate::fusion::FusionKind::MatmulEpilogue
        }
        crate::bytecode::FusionInstructionKind::Reduction => {
            runmat_accelerate::fusion::FusionKind::Reduction
        }
        crate::bytecode::FusionInstructionKind::Elementwise => {
            runmat_accelerate::fusion::FusionKind::ElementwiseChain
        }
    }
}

#[cfg(feature = "native-accel")]
fn mir_call_has_fusion_signal(call: &runmat_mir::MirCall) -> bool {
    use runmat_hir::{CallableIdentity, RequestedOutputCount};
    use runmat_mir::{AsyncBehaviorFact, MirCallArg, MirCallee};

    if call.purity != runmat_builtins::BuiltinPurity::Pure
        || call.effects != runmat_builtins::BuiltinEffects::none()
        || call.workspace_effect.is_some()
        || call.environment_effect.is_some()
        || call.workspace_first_name.is_some()
        || call.async_behavior == AsyncBehaviorFact::RequiresAsyncRuntime
        || !matches!(
            call.requested_outputs,
            RequestedOutputCount::One | RequestedOutputCount::Exactly(1)
        )
        || !call
            .args
            .iter()
            .all(|arg| matches!(arg, MirCallArg::Single(_)))
    {
        return false;
    }
    let MirCallee::Static(CallableIdentity::Builtin(identity)) = &call.callee else {
        return false;
    };
    crate::accel::fusion_declaration::call_kind(&identity.0, call.args.len(), 1).is_some()
}

#[cfg(feature = "native-accel")]
fn rvalue_has_fusion_signal(value: &MirRvalue) -> bool {
    match value {
        MirRvalue::Unary(_, _) | MirRvalue::Binary(_, _, _) => true,
        MirRvalue::Call(call) => mir_call_has_fusion_signal(call),
        MirRvalue::ShortCircuit { .. } => false,
        MirRvalue::Use(_)
        | MirRvalue::Range { .. }
        | MirRvalue::Aggregate { .. }
        | MirRvalue::StructLiteral { .. }
        | MirRvalue::ObjectLiteral { .. }
        | MirRvalue::Index { .. }
        | MirRvalue::SubscriptChain(_)
        | MirRvalue::Member { .. }
        | MirRvalue::DynamicMember { .. }
        | MirRvalue::WorkspaceFirstStaticProperty { .. }
        | MirRvalue::MetaClass(_)
        | MirRvalue::Colon
        | MirRvalue::End
        | MirRvalue::Future { .. }
        | MirRvalue::ExternalFuture { .. }
        | MirRvalue::Spawn(_)
        | MirRvalue::Distributed(_)
        | MirRvalue::Collective(_) => false,
    }
}

pub fn compile_semantic_function_registry(
    hir: &HirAssembly,
    mir: &MirAssembly,
) -> Result<HashMap<FunctionId, FunctionBytecode>, CompileError> {
    let analysis = runmat_mir::analysis::analyze_assembly(mir);
    let layout = derive_layout(hir, mir)
        .map_err(|err| CompileError::new(format!("failed to derive VM layout: {err:?}")))?;
    compile_semantic_functions(
        hir,
        mir,
        &layout,
        None,
        &analysis,
        &[],
        #[cfg(feature = "native-accel")]
        crate::bytecode::fusion_stage::OrderedFusionStageAnalysis::new(&analysis),
    )
}

pub fn compile_semantic_function_registry_with_analysis(
    hir: &HirAssembly,
    mir: &MirAssembly,
    analysis: &runmat_mir::analysis::AnalysisStore,
) -> Result<HashMap<FunctionId, FunctionBytecode>, CompileError> {
    compile_frozen_test_semantic_function_registry_with_analysis(hir, mir, analysis, &[])
}

/// Selected compiler input from a frozen class activation. Neither ordinary
/// compilation nor the executable wire selects this projection.
pub struct FrozenTestSuperclassInitialization {
    pub source: runmat_types::ProgramSourceId,
    pub class: runmat_types::ClassIdentity,
    pub parent: runmat_types::ClassIdentity,
}

pub fn compile_frozen_test_semantic_function_registry_with_analysis(
    hir: &HirAssembly,
    mir: &MirAssembly,
    analysis: &runmat_mir::analysis::AnalysisStore,
    initializers: &[FrozenTestSuperclassInitialization],
) -> Result<HashMap<FunctionId, FunctionBytecode>, CompileError> {
    let layout = derive_layout(hir, mir)
        .map_err(|err| CompileError::new(format!("failed to derive VM layout: {err:?}")))?;
    compile_semantic_functions(
        hir,
        mir,
        &layout,
        None,
        analysis,
        initializers,
        #[cfg(feature = "native-accel")]
        crate::bytecode::fusion_stage::OrderedFusionStageAnalysis::new(analysis),
    )
}

/// Compile semantic functions together with the exact layout that checked
/// their ordered input declarations.
pub fn compile_function_registry_with_layout(
    hir: &HirAssembly,
    mir: &MirAssembly,
    analysis: &runmat_mir::analysis::AnalysisStore,
) -> Result<(FunctionRegistry, crate::layout::VmAssemblyLayout), CompileError> {
    let layout = derive_layout(hir, mir)
        .map_err(|err| CompileError::new(format!("failed to derive VM layout: {err:?}")))?;
    let functions = compile_semantic_functions(
        hir,
        mir,
        &layout,
        None,
        analysis,
        &[],
        #[cfg(feature = "native-accel")]
        crate::bytecode::fusion_stage::OrderedFusionStageAnalysis::new(analysis),
    )?;
    Ok((FunctionRegistry::new(functions), layout))
}

fn compile_semantic_functions(
    hir: &HirAssembly,
    mir: &MirAssembly,
    layout: &crate::layout::VmAssemblyLayout,
    entrypoint: Option<EntrypointId>,
    analysis: &runmat_mir::analysis::AnalysisStore,
    initializers: &[FrozenTestSuperclassInitialization],
    #[cfg(feature = "native-accel")] stage_analysis: Option<
        crate::bytecode::fusion_stage::OrderedFusionStageAnalysis<'_>,
    >,
) -> Result<HashMap<FunctionId, FunctionBytecode>, CompileError> {
    let entry_target = entrypoint
        .and_then(|entrypoint| layout.entrypoints.get(&entrypoint))
        .map(|entry| entry.target);
    let mut selected = HashMap::new();
    for initializer in initializers {
        use runmat_types::ClassMethodRole;
        let mut classes = mir.classes.iter().filter(|declaration| {
            declaration.source == initializer.source
                && initializer.class.matches_qualified_name(&declaration.name)
        });
        let Some(class) = classes.next() else {
            return Err(CompileError::new(
                "frozen initializer has no exact class source",
            ));
        };
        let parents = &class.inheritance;
        let direct = if let Some(parents) = &parents.direct_superclasses {
            parents.names.as_slice() == std::slice::from_ref(&initializer.parent)
        } else {
            parents.declared_super_class.as_deref() == Some(initializer.parent.display_name())
        };
        let mut constructors = class
            .methods
            .iter()
            .filter(|method| !method.is_static && method.role == ClassMethodRole::Constructor);
        let Some(constructor) = constructors.next() else {
            return Err(CompileError::new(
                "frozen initializer has no constructor declaration",
            ));
        };
        if classes.next().is_some()
            || !direct
            || constructors.next().is_some()
            || Some(constructor.function) == entry_target
            || mir.functions.get(&constructor.function).is_none_or(|body| {
                body.source != initializer.source
                    || body.class_method_owner.as_ref().is_none_or(|owner| {
                        owner.declaring_class != initializer.class
                            || owner.role != ClassMethodRole::Constructor
                            || owner.is_static
                    })
            })
            || !hir
                .functions
                .iter()
                .any(|body| body.id == constructor.function)
            || selected.insert(constructor.function, initializer).is_some()
        {
            return Err(CompileError::new(
                "frozen initializer differs from its exact emitted owner",
            ));
        }
    }
    let mut functions = HashMap::new();
    for function in &hir.functions {
        if Some(function.id) == entry_target {
            continue;
        }
        let selected_inputs = if mir
            .bodies
            .get(&function.id)
            .is_some_and(|body| body.abi.ordered_inputs.is_some())
        {
            Some(
                mir.retained_ordered_function_inputs(function.id)
                    .map_err(CompileError::new)?
                    .ok_or_else(|| {
                        CompileError::new("selected ordered inputs were not retained")
                    })?,
            )
        } else {
            None
        };
        let mut compiler = Compiler::new_for_function(hir, mir, layout.clone(), function.id)?;
        if let Some(initializer) = selected.get(&function.id) {
            compiler.select_frozen_initializer(&initializer.class, &initializer.parent)?;
        }
        if let Some(checked) = &selected_inputs {
            compiler.compile_selected_ordered_body(checked)?;
        } else {
            compiler.compile()?;
        }
        crate::bytecode::validate_sequence_register_flow(&compiler.instructions)
            .map_err(CompileError::new)?;
        // Compilation seals statement PCs and resume points into its own
        // layout. The initial assembly layout predates those updates and
        // cannot authenticate the emitted function stream.
        let function_layout = compiler
            .layout
            .as_ref()
            .and_then(|layout| layout.functions.get(&function.id))
            .ok_or_else(|| {
                CompileError::new(format!("missing VM layout for function {:?}", function.id))
            })?;
        let retained_callable_parent = mir
            .retained_callable_parent(function.id)
            .map_err(CompileError::new)?;
        let lexical_projection = mir
            .lexical_environment_projection(function.id)
            .map_err(CompileError::new)?;
        let source_id = hir
            .modules
            .get(function.module.0)
            .map(|module| crate::bytecode::BytecodeSourceRef::Program(module.source_id));
        let resume_points = compiler
            .layout
            .as_ref()
            .and_then(|layout| layout.functions.get(&function.id))
            .map(|layout| layout.resume_points.clone())
            .unwrap_or_default();
        #[cfg(feature = "native-accel")]
        let fusion_stage_projection = mir
            .bodies
            .get(&function.id)
            .and_then(|body| {
                stage_analysis.and_then(|selected| {
                    crate::bytecode::FusionStageProjection::project(
                        body,
                        selected,
                        crate::bytecode::FusionStageSelectionOrigin::FunctionBody,
                        function_layout,
                        crate::bytecode::fusion_stage::FusionStageStream {
                            instructions: &compiler.instructions,
                            catch_scopes: &compiler.catch_scopes,
                            resume_points: &resume_points,
                            source_id,
                            var_count: compiler.var_count,
                        },
                    )
                })
            })
            .map(std::sync::Arc::new);
        #[cfg(feature = "native-accel")]
        let fusion_scaffold = fusion_stage_projection.as_ref().and_then(|projection| {
            function_fusion::derive_function_scaffold(
                mir,
                function.id,
                function_layout,
                &resume_points,
                projection,
                &compiler.instructions,
                &compiler.instr_spans,
            )
        });
        functions.insert(
            function.id,
            FunctionBytecode {
                spawn_contract: runmat_mir::analysis::function_spawn_safety(mir, function.id)
                    .map(super::program::CompilerSpawnContract::issue),
                ordered_inputs: None,
                function: function.id,
                definition_owner: std::sync::Arc::new(
                    runmat_value::FunctionDefinitionOwner::default(),
                ),
                display_name: function_layout.display_name.clone(),
                source_text: function.source_text.clone(),
                class_method_owner: mir
                    .functions
                    .get(&function.id)
                    .ok_or_else(|| {
                        CompileError::new(format!(
                            "missing MIR metadata for function {:?}",
                            function.id
                        ))
                    })?
                    .class_method_owner
                    .clone(),
                private_owner_scope: function_layout.private_owner_scope.clone(),
                source_id,
                selected_source_owner: None,
                selected_interop_receipt: None,
                selected_executable_product: None,
                selected_static_capture: None,
                selected_class_product: None,
                source_file: None,
                private_source_owner: None,
                source_role: hir.function_source_role(function),
                lexical_parent: retained_callable_parent,
                portable_function: runmat_types::ProgramFunctionId(
                    u32::try_from(function.id.0)
                        .map_err(|_| CompileError::new("portable function identity overflow"))?,
                ),
                portable_lexical_parent: retained_callable_parent
                    .map(|parent| {
                        u32::try_from(parent.0)
                            .map(runmat_types::ProgramFunctionId)
                            .map_err(|_| CompileError::new("portable parent identity overflow"))
                    })
                    .transpose()?,
                binding_origin: None,
                capabilities: analysis
                    .function_for_local(function.id)
                    .map(|analysis| analysis.capabilities.clone())
                    .ok_or_else(|| {
                        CompileError::new(format!(
                            "missing canonical analysis summary for function {:?}",
                            function.id
                        ))
                    })?,
                #[cfg(feature = "native-accel")]
                fusion_stage_projection,
                #[cfg(feature = "native-accel")]
                fusion_scaffold,
                instructions: compiler.instructions,
                catch_scopes: compiler.catch_scopes,
                instr_spans: compiler.instr_spans,
                call_arg_spans: compiler.call_arg_spans,
                coverage_sites: Vec::new(),
                var_count: compiler.var_count,
                input_slots: function_layout
                    .frame_abi
                    .fixed_inputs
                    .iter()
                    .filter(|slot| Some(**slot) != function_layout.frame_abi.varargin)
                    .map(|slot| slot.0)
                    .collect(),
                varargin_slot: function_layout.frame_abi.varargin.map(|slot| slot.0),
                implicit_nargin_slot: function_layout.frame_abi.implicit_nargin.map(|slot| slot.0),
                output_slots: function_layout
                    .frame_abi
                    .fixed_outputs
                    .iter()
                    .filter(|slot| Some(**slot) != function_layout.frame_abi.varargout)
                    .map(|slot| slot.0)
                    .collect(),
                varargout_slot: function_layout.frame_abi.varargout.map(|slot| slot.0),
                implicit_nargout_slot: function_layout
                    .frame_abi
                    .implicit_nargout
                    .map(|slot| slot.0),
                capture_slots: function_layout
                    .captures
                    .iter()
                    .map(|capture| capture.slot.0)
                    .collect(),
                lexical_binding_slots: {
                    let mut bindings = function_layout
                        .binding_slots
                        .iter()
                        .filter_map(|(binding, slot)| {
                            let kind = if lexical_projection.owned.contains(binding) {
                                crate::bytecode::program::LexicalBindingKind::Owned
                            } else if lexical_projection.inherited.contains(binding) {
                                crate::bytecode::program::LexicalBindingKind::Inherited
                            } else if lexical_projection.transit.contains(binding) {
                                crate::bytecode::program::LexicalBindingKind::Transit
                            } else {
                                return None;
                            };
                            Some(crate::bytecode::program::LexicalBindingSlot {
                                binding: *binding,
                                slot: slot.0,
                                kind,
                            })
                        })
                        .collect::<Vec<_>>();
                    bindings.sort_by_key(|entry| entry.binding);
                    bindings
                },
                inherited_storage_slots: lexical_projection
                    .inherited_storage
                    .iter()
                    .map(|entry| {
                        let slot = function_layout
                            .binding_slots
                            .get(&entry.binding)
                            .ok_or_else(|| {
                                CompileError::new("inherited canonical storage has no local slot")
                            })?;
                        let name = hir
                            .bindings
                            .iter()
                            .find(|binding| binding.id == entry.binding)
                            .map(|binding| binding.name.0.clone())
                            .ok_or_else(|| {
                                CompileError::new(
                                    "inherited canonical storage has no semantic name",
                                )
                            })?;
                        let owner_function = layout
                            .functions
                            .get(&entry.owner)
                            .map(|owner| owner.display_name.clone())
                            .ok_or_else(|| {
                                CompileError::new("inherited canonical storage owner has no layout")
                            })?;
                        let kind = match entry.kind {
                            runmat_mir::MirInheritedStorageKind::Global => {
                                crate::bytecode::program::InheritedStorageKind::Global
                            }
                            runmat_mir::MirInheritedStorageKind::Persistent => {
                                crate::bytecode::program::InheritedStorageKind::Persistent
                            }
                        };
                        Ok(crate::bytecode::program::InheritedStorageSlot {
                            binding: entry.binding,
                            slot: slot.0,
                            owner: entry.owner,
                            portable_owner: runmat_types::ProgramFunctionId(
                                u32::try_from(entry.owner.0).map_err(|_| {
                                    CompileError::new(
                                    "inherited storage owner exceeds portable function identity",
                                )
                                })?,
                            ),
                            name,
                            owner_function,
                            kind,
                        })
                    })
                    .collect::<Result<Vec<_>, CompileError>>()?,
                creates_lexical_environment: lexical_projection.creates_activation,
                var_names: function_layout_var_names(hir, function_layout)?,
                // A fresh function activation has storage for its bindings,
                // not assigned language values. Invocation installs actual
                // inputs, captures and implicit values before entering it.
                // Workspace entrypoints retain their separate import policy.
                initially_unassigned_slots: function_layout
                    .binding_slots
                    .values()
                    .map(|slot| slot.0)
                    .collect(),
                argument_validations: function
                    .argument_validations
                    .iter()
                    .filter_map(|validation| {
                        function_layout
                            .binding_slots
                            .get(&validation.binding)
                            .map(|slot| {
                                crate::bytecode::program::FunctionArgumentValidation::from_mir(
                                    slot.0, validation,
                                )
                            })
                    })
                    .collect(),
                resume_points,
                regions: Vec::new(),
                parfor_regions: Vec::new(),
                spmd_regions: Vec::new(),
                distributed_values: Vec::new(),
                collective_contracts: Vec::new(),
            },
        );
        if let Some(selected) = selected_inputs {
            let body = functions
                .get_mut(&function.id)
                .expect("just inserted function");
            let ordered = function_layout
                .project_ordered_function_inputs(&selected, body)
                .map_err(CompileError::new)?;
            body.ordered_inputs = Some(std::sync::Arc::new(ordered));
        }
        #[cfg(feature = "native-accel")]
        function_fusion::certify_compiled_function_scaffold(
            functions
                .get_mut(&function.id)
                .expect("just inserted function"),
            mir,
        )
        .map_err(CompileError::new)?;
    }
    Ok(functions)
}

fn function_layout_var_names(
    hir: &HirAssembly,
    function_layout: &crate::layout::VmFunctionLayout,
) -> Result<HashMap<usize, String>, CompileError> {
    let mut names = HashMap::new();
    for (binding, slot) in &function_layout.binding_slots {
        let hir_binding = hir.bindings.get(binding.0).ok_or_else(|| {
            CompileError::new(format!("missing HIR binding for VM slot {:?}", binding))
        })?;
        names.insert(slot.0, hir_binding.name.0.clone());
    }
    Ok(names)
}

fn function_layout_initially_unassigned_slots(
    hir: &HirAssembly,
    function_layout: &crate::layout::VmFunctionLayout,
) -> HashSet<usize> {
    function_layout
        .binding_slots
        .iter()
        .filter_map(|(binding, slot)| {
            hir.bindings
                .get(binding.0)
                .is_some_and(|hir_binding| {
                    matches!(hir_binding.role, runmat_hir::BindingRole::ExternalWorkspace)
                })
                .then_some(slot.0)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::compile;
    use crate::Instr;
    use futures::executor::block_on;
    #[cfg(feature = "native-accel")]
    use runmat_accelerate::fusion::prepare_fusion_plan;
    use runmat_hir::{
        lower, AssignmentCreationPolicy, BuiltinId, CallableFallbackPolicy, CallableIdentity,
        DefPath, DefPathSegment, FunctionId, IndexResultContext, LoweringContext, MethodId,
        OperatorKind, PackageName, QualifiedName, RequestedOutputCount, SymbolName,
    };
    use runmat_mir::lowering::lower_assembly;
    use runmat_mir::{
        MirAggregateKind, MirBody, MirCallee, MirConstant, MirIndexComponent, MirIndexPlan,
        MirOperand, MirOutputTarget, MirPlace, MirRvalue, MirStmtKind, MirSubscriptChain,
        MirSubscriptStep, MirTerminatorKind,
    };
    use runmat_value::Value;
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn mutate_assignment_place(
        body: &mut MirBody,
        mut mutation: impl FnMut(&mut MirPlace) -> bool,
    ) -> bool {
        // A fixed target is represented by one source occurrence shared by
        // its preparation phases and commit. Mutate that same contract in
        // every phase so the negative case reaches the context validator,
        // rather than failing because two copies disagree.
        let mut prepared = None;
        'select: for block in &body.blocks {
            for statement in &block.statements {
                let assignment = match &statement.kind {
                    MirStmtKind::PrepareFixedAssignment(phase) => &phase.assignment,
                    MirStmtKind::PreparedAssign { preparation, .. } => preparation,
                    _ => continue,
                };
                let mut place = assignment.mutation.place.clone();
                if mutation(&mut place) {
                    prepared = Some((assignment.source_statement, place));
                    break 'select;
                }
            }
        }
        if let Some((source, place)) = prepared {
            for block in &mut body.blocks {
                for statement in &mut block.statements {
                    let assignment = match &mut statement.kind {
                        MirStmtKind::PrepareFixedAssignment(phase) => &mut phase.assignment,
                        MirStmtKind::PreparedAssign { preparation, .. } => preparation,
                        _ => continue,
                    };
                    if assignment.source_statement == source {
                        assignment.mutation.place = place.clone();
                    }
                }
            }
            return true;
        }
        for block in &mut body.blocks {
            for statement_index in 0..block.statements.len() {
                let (original, replacement) = {
                    let MirStmtKind::Assign { place, .. } =
                        &mut block.statements[statement_index].kind
                    else {
                        continue;
                    };
                    let original = place.clone();
                    if !mutation(place) {
                        continue;
                    }
                    (original, place.clone())
                };
                if let Some(previous) = statement_index
                    .checked_sub(1)
                    .and_then(|index| block.statements.get_mut(index))
                {
                    if let MirStmtKind::PlaceMutation(annotation) = &mut previous.kind {
                        if annotation.place == original {
                            annotation.place = replacement;
                        }
                    }
                }
                return true;
            }
        }
        false
    }

    fn mutate_first_subscript_chain(
        body: &mut MirBody,
        mut mutation: impl FnMut(&mut MirSubscriptChain),
    ) -> bool {
        for block in &mut body.blocks {
            for statement in &mut block.statements {
                let value = match &mut statement.kind {
                    MirStmtKind::PreparedAssign { value, .. }
                    | MirStmtKind::Assign { value, .. }
                    | MirStmtKind::MultiAssign { value, .. }
                    | MirStmtKind::SequenceAssign { value, .. }
                    | MirStmtKind::Expr(value) => value,
                    MirStmtKind::PrepareFixedAssignment(_)
                    | MirStmtKind::CaptureSequence { .. }
                    | MirStmtKind::PlaceMutation(_)
                    | MirStmtKind::WorkspaceEffect { .. }
                    | MirStmtKind::StatementOutput(_)
                    | MirStmtKind::EnvironmentEffect(_) => continue,
                };
                if let MirRvalue::SubscriptChain(chain) = value {
                    mutation(chain);
                    return true;
                }
            }
        }
        false
    }

    fn mutate_first_call(body: &mut MirBody, mut mutation: impl FnMut(&mut runmat_mir::MirCall)) {
        for block in &mut body.blocks {
            for statement in &mut block.statements {
                let value = match &mut statement.kind {
                    MirStmtKind::Assign { value, .. }
                    | MirStmtKind::MultiAssign { value, .. }
                    | MirStmtKind::Expr(value) => value,
                    _ => continue,
                };
                if let MirRvalue::Call(call) = value {
                    call.syntax = runmat_hir::CallSyntax::Method;
                    call.callee =
                        MirCallee::Static(CallableIdentity::Method(MethodId("method".to_owned())));
                    call.fallback_policy = CallableFallbackPolicy::ObjectDispatch;
                    mutation(call);
                    return;
                }
            }
        }
        panic!("expected call in lowered MIR");
    }

    fn mutate_assignment_index_context(
        body: &mut MirBody,
        kind: runmat_hir::IndexKind,
        context: IndexResultContext,
    ) -> bool {
        fn mutate_nested(
            place: &mut MirPlace,
            kind: runmat_hir::IndexKind,
            context: IndexResultContext,
        ) -> bool {
            match place {
                MirPlace::Index(base, indexing) => {
                    if mutate_nested(base, kind, context) {
                        return true;
                    }
                    if indexing.kind == kind {
                        indexing.result_context = context;
                        return true;
                    }
                    false
                }
                MirPlace::Member(base, _) | MirPlace::DynamicMember(base, _) => {
                    mutate_nested(base, kind, context)
                }
                MirPlace::Local(_) | MirPlace::Binding(_) => false,
            }
        }

        mutate_assignment_place(body, |place| mutate_nested(place, kind, context))
    }

    fn unique_csv_temp_path(prefix: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time before unix epoch")
            .as_nanos();
        std::env::temp_dir().join(format!(
            "runmat_{prefix}_{}_{}.csv",
            std::process::id(),
            nanos
        ))
    }

    #[test]
    fn compile_attaches_derived_layout() {
        let ast = runmat_parser::parse("x = 1 + 2;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");

        let layout = bytecode.layout.as_ref().expect("layout");
        let entrypoint_layout = &layout.entrypoints[&entrypoint];
        let function_layout = &layout.functions[&entrypoint_layout.target];
        assert_eq!(bytecode.var_count, function_layout.local_count);
        assert_eq!(bytecode.var_types.len(), function_layout.local_count);
    }

    #[test]
    fn default_compile_binds_function_capabilities_from_mir_analysis() {
        let ast = runmat_parser::parse(
            "function output = onDevice(input); output = gpuArray(input); end; y = onDevice(1);",
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let function = bytecode
            .bound_functions
            .values()
            .find(|function| function.display_name == "onDevice")
            .expect("compiled semantic function");
        assert!(function
            .capabilities
            .0
            .contains(&runmat_types::CapabilityRequirement::Accelerator));
    }

    #[test]
    fn default_compile_preserves_capabilities_through_function_handle_flow() {
        let ast = runmat_parser::parse(
            "function output = onDevice(input); output = gpuArray(input); end; \
             function output = throughHandle(input); target = @onDevice; output = target(input); end; \
             y = throughHandle(1);",
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let analysis = runmat_mir::analysis::analyze_assembly(&mir);
        let function_analysis = |name: &str| {
            let id = mir
                .functions
                .iter()
                .find_map(|(id, metadata)| (metadata.name.0 == name).then_some(*id))
                .expect("semantic function");
            analysis
                .function(runmat_types::ProgramFunctionId(
                    u32::try_from(id.0).expect("portable function id"),
                ))
                .expect("function analysis")
        };
        assert_eq!(
            function_analysis("throughHandle").outputs,
            function_analysis("onDevice").outputs,
            "callable invocation must preserve its semantic output facts"
        );

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        for name in ["onDevice", "throughHandle"] {
            let function = bytecode
                .bound_functions
                .values()
                .find(|function| function.display_name == name)
                .expect("compiled semantic function");
            assert!(
                function
                    .capabilities
                    .0
                    .contains(&runmat_types::CapabilityRequirement::Accelerator),
                "{name} must retain the accelerator requirement"
            );
        }
    }

    #[test]
    fn compile_lowers_simple_assignment_arithmetic() {
        let ast = runmat_parser::parse("x = 1 + 2;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");

        assert_eq!(bytecode.instructions.len(), 4);
        assert!(matches!(bytecode.instructions[0], Instr::LoadConst(1.0)));
        assert!(matches!(bytecode.instructions[1], Instr::LoadConst(2.0)));
        assert!(matches!(bytecode.instructions[2], Instr::Add));
        assert!(matches!(bytecode.instructions[3], Instr::StoreVar(_)));
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn compile_records_semantic_fusion_metadata() {
        let ast = runmat_parser::parse("x = 1 + 2; y = x * 3;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");

        assert!(
            bytecode.fusion_metadata.mir_fusion_signal_count > 0,
            "expected non-zero MIR fusion signal count"
        );
        assert!(
            bytecode.fusion_metadata.mir_fusion_candidate_group_count > 0,
            "expected non-zero MIR fusion candidate group count"
        );
        assert!(
            !bytecode
                .fusion_metadata
                .mir_fusion_candidate_groups
                .is_empty(),
            "expected non-empty MIR fusion candidate groups"
        );
        assert!(
            bytecode
                .fusion_metadata
                .mir_fusion_candidate_groups
                .iter()
                .all(|group| group.stmt_end > group.stmt_start),
            "expected candidate groups to carry non-empty statement spans"
        );
        assert!(
            bytecode
                .fusion_metadata
                .mir_fusion_candidate_groups
                .iter()
                .all(|group| group.source_span.end > group.source_span.start),
            "expected candidate groups to carry non-empty source spans"
        );
        assert!(
            bytecode.fusion_metadata.instruction_window_count > 0,
            "expected non-zero semantic instruction window count"
        );
        assert_eq!(
            bytecode.fusion_metadata.instruction_window_count,
            bytecode.fusion_metadata.instruction_windows.len(),
            "window count should match serialized semantic instruction window entries"
        );
        assert!(
            bytecode
                .fusion_metadata
                .instruction_windows
                .iter()
                .all(|window| window.span.end >= window.span.start),
            "expected semantic instruction windows to carry valid instruction spans"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn compile_emits_semantic_window_scaffolds_and_runtime_plan_reconciles_nodes() {
        let ast = runmat_parser::parse("x = 1 + 2; y = x * 3;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let runtime_groups = bytecode.runtime_fusion_groups();
        let runtime_graph = bytecode.runtime_accel_graph_for_fusion(&runtime_groups);
        assert!(
            runtime_graph.is_some(),
            "expected runtime accel graph when semantic fusion candidates/windows exist"
        );
        assert!(
            !bytecode.fusion_groups.is_empty(),
            "expected semantic-window fusion scaffolds"
        );
        assert!(
            bytecode
                .fusion_groups
                .iter()
                .all(|group| group.nodes.is_empty()),
            "compile should not assign accel node IDs to semantic-window groups"
        );

        let runtime_groups = if let Some(graph) = runtime_graph.as_ref() {
            bytecode.runtime_fusion_groups_for_graph(graph)
        } else {
            bytecode.fusion_groups.clone()
        };
        let runtime_plan = prepare_fusion_plan(
            runtime_graph.as_ref(),
            &runtime_groups,
            bytecode.fusion_metadata.mir_fusion_candidate_group_count,
        )
        .expect("runtime fusion planning should reconcile executable groups");
        assert!(
            runtime_plan
                .groups
                .iter()
                .any(|group| !group.group.nodes.is_empty()),
            "runtime fusion planning should reconcile node IDs from accel graph"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn compile_keeps_multi_window_groups_node_empty_before_runtime_reconciliation() {
        let ast =
            runmat_parser::parse("a = 1 + 2; b = a * 3; marker = 'x'; c = b - 4; d = c ./ 2;")
                .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        assert!(
            bytecode.fusion_groups.len() >= 2,
            "expected multiple semantic-window fusion groups for split accel-capable runs"
        );
        assert!(
            bytecode
                .fusion_groups
                .iter()
                .all(|group| group.nodes.is_empty()),
            "compile-time semantic-window groups must remain node-empty"
        );

        let runtime_groups = bytecode.runtime_fusion_groups();
        let runtime_graph = bytecode.runtime_accel_graph_for_fusion(&runtime_groups);
        let runtime_groups = if let Some(graph) = runtime_graph.as_ref() {
            bytecode.runtime_fusion_groups_for_graph(graph)
        } else {
            bytecode.fusion_groups.clone()
        };
        let runtime_plan = prepare_fusion_plan(
            runtime_graph.as_ref(),
            &runtime_groups,
            bytecode.fusion_metadata.mir_fusion_candidate_group_count,
        )
        .expect("runtime fusion planning should reconcile executable groups");
        assert!(
            runtime_plan
                .groups
                .iter()
                .any(|group| !group.group.nodes.is_empty()),
            "runtime reconciliation should assign accel nodes"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn compile_semantically_gates_bytecode_fusion_groups() {
        let ast = runmat_parser::parse("x = 1;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let runtime_graph =
            bytecode.runtime_accel_graph_for_fusion(&bytecode.runtime_fusion_groups());

        assert_eq!(
            bytecode.fusion_metadata.mir_fusion_candidate_group_count, 0,
            "expected no semantic fusion candidate groups"
        );
        assert!(
            runtime_graph.is_none(),
            "expected runtime accel graph to be omitted when semantic candidate groups are absent"
        );
        assert!(
            bytecode.fusion_groups.is_empty(),
            "expected bytecode fusion groups to be gated off when semantic candidates are absent"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn compile_omits_accel_graph_when_signals_exist_but_no_candidate_group() {
        let ast = runmat_parser::parse("x = 1 + 2;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let runtime_graph =
            bytecode.runtime_accel_graph_for_fusion(&bytecode.runtime_fusion_groups());

        assert!(
            bytecode.fusion_metadata.mir_fusion_signal_count > 0,
            "expected non-zero fusion signal count for arithmetic operation"
        );
        assert_eq!(
            bytecode.fusion_metadata.mir_fusion_candidate_group_count, 0,
            "expected no semantic candidate groups for a single-operation run"
        );
        assert!(
            runtime_graph.is_none(),
            "expected runtime accel graph omission to follow semantic candidate-group gating"
        );
        assert!(
            bytecode.fusion_groups.is_empty(),
            "expected no executable bytecode fusion groups without semantic candidates"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn compile_omits_accel_graph_when_candidates_overlap_only_logical_ops() {
        let ast =
            runmat_parser::parse("a = true; b = false; c = a & b; d = c | a;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let runtime_graph =
            bytecode.runtime_accel_graph_for_fusion(&bytecode.runtime_fusion_groups());

        assert!(
            bytecode.fusion_metadata.mir_fusion_candidate_group_count > 0,
            "logical chain should still produce semantic candidate groups"
        );
        assert!(
            runtime_graph.is_none(),
            "expected runtime accel graph omission when candidate overlap is non-accelerable logical ops"
        );
        assert!(
            bytecode.fusion_groups.is_empty(),
            "expected no executable fusion groups for logical-only candidate overlap"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn candidate_accel_capability_gate_rejects_logical_ops() {
        let instructions = vec![Instr::LogicalAnd, Instr::LogicalOr];
        let instr_spans = vec![
            runmat_hir::Span { start: 10, end: 20 },
            runmat_hir::Span { start: 21, end: 30 },
        ];
        let candidates = vec![crate::bytecode::FusionCandidateGroup {
            id: 0,
            signal_count: 2,
            function: runmat_hir::FunctionId(0),
            block: runmat_mir::BasicBlockId(0),
            stmt_start: 0,
            stmt_end: 2,
            source_span: runmat_hir::Span { start: 10, end: 30 },
        }];
        assert!(
            !super::candidates_touch_accel_capable_instruction(
                &instructions,
                &instr_spans,
                &candidates,
            ),
            "logical ops should not trigger accel-graph construction gate"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn candidate_accel_capability_gate_accepts_binary_ops() {
        let instructions = vec![Instr::Add, Instr::ElemMul];
        let instr_spans = vec![
            runmat_hir::Span { start: 10, end: 20 },
            runmat_hir::Span { start: 21, end: 30 },
        ];
        let candidates = vec![crate::bytecode::FusionCandidateGroup {
            id: 0,
            signal_count: 2,
            function: runmat_hir::FunctionId(0),
            block: runmat_mir::BasicBlockId(0),
            stmt_start: 0,
            stmt_end: 2,
            source_span: runmat_hir::Span { start: 10, end: 30 },
        }];
        assert!(
            super::candidates_touch_accel_capable_instruction(
                &instructions,
                &instr_spans,
                &candidates,
            ),
            "elementwise arithmetic ops should trigger accel-graph construction gate"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn candidate_accel_capability_gate_rejects_partial_span_overlap() {
        let instructions = vec![Instr::Add];
        let instr_spans = vec![runmat_hir::Span { start: 10, end: 20 }];
        let candidates = vec![crate::bytecode::FusionCandidateGroup {
            id: 0,
            signal_count: 1,
            function: runmat_hir::FunctionId(0),
            block: runmat_mir::BasicBlockId(0),
            stmt_start: 0,
            stmt_end: 1,
            source_span: runmat_hir::Span { start: 19, end: 25 },
        }];
        assert!(
            !super::candidates_touch_accel_capable_instruction(
                &instructions,
                &instr_spans,
                &candidates,
            ),
            "partial boundary overlap should not satisfy accel-capability semantic gate"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn candidate_accel_capability_gate_accepts_reduction_builtin() {
        let instructions = vec![Instr::CallBuiltinMulti("sum".to_string(), 1, 1)];
        let instr_spans = vec![runmat_hir::Span { start: 10, end: 20 }];
        let candidates = vec![crate::bytecode::FusionCandidateGroup {
            id: 0,
            signal_count: 2,
            function: runmat_hir::FunctionId(0),
            block: runmat_mir::BasicBlockId(0),
            stmt_start: 0,
            stmt_end: 2,
            source_span: runmat_hir::Span { start: 10, end: 20 },
        }];
        assert!(
            super::candidates_touch_accel_capable_instruction(
                &instructions,
                &instr_spans,
                &candidates,
            ),
            "reduction builtin call should trigger accel-graph construction gate"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn candidate_accel_capability_gate_rejects_control_assert_builtin() {
        let instructions = vec![Instr::CallBuiltinMulti("assert".to_string(), 1, 0)];
        let instr_spans = vec![runmat_hir::Span { start: 10, end: 20 }];
        let candidates = vec![crate::bytecode::FusionCandidateGroup {
            id: 0,
            signal_count: 2,
            function: runmat_hir::FunctionId(0),
            block: runmat_mir::BasicBlockId(0),
            stmt_start: 0,
            stmt_end: 2,
            source_span: runmat_hir::Span { start: 10, end: 20 },
        }];
        assert!(
            !super::candidates_touch_accel_capable_instruction(
                &instructions,
                &instr_spans,
                &candidates,
            ),
            "control/assertion builtin should not trigger accel-graph construction gate"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn candidate_accel_capability_gate_rejects_sink_builtins() {
        for builtin in ["disp", "fprintf"] {
            let instructions = vec![Instr::CallBuiltinMulti(builtin.to_string(), 1, 0)];
            let instr_spans = vec![runmat_hir::Span { start: 10, end: 20 }];
            let candidates = vec![crate::bytecode::FusionCandidateGroup {
                id: 0,
                signal_count: 2,
                function: runmat_hir::FunctionId(0),
                block: runmat_mir::BasicBlockId(0),
                stmt_start: 0,
                stmt_end: 2,
                source_span: runmat_hir::Span { start: 10, end: 20 },
            }];
            assert!(
                !super::candidates_touch_accel_capable_instruction(
                    &instructions,
                    &instr_spans,
                    &candidates,
                ),
                "sink builtin `{builtin}` should not trigger accel-graph construction gate"
            );
        }
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn compile_scopes_semantic_fusion_metadata_to_entrypoint_target() {
        let source = "x = 1; function z = helper(a); t = a + 1; z = t * 2; end;";
        let ast = runmat_parser::parse(source).expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let runtime_graph =
            bytecode.runtime_accel_graph_for_fusion(&bytecode.runtime_fusion_groups());

        assert_eq!(
            bytecode.fusion_metadata.mir_fusion_signal_count, 0,
            "non-entrypoint helper MIR bodies should not drive entrypoint fusion signal metadata"
        );
        assert_eq!(
            bytecode.fusion_metadata.mir_fusion_candidate_group_count, 0,
            "non-entrypoint helper MIR bodies should not drive entrypoint fusion candidate metadata"
        );
        assert!(
            runtime_graph.is_none(),
            "entrypoint with no semantic candidates should omit runtime accel graph even if helper bodies are fusible"
        );
        assert!(
            bytecode.fusion_groups.is_empty(),
            "entrypoint with no semantic candidates should not emit executable fusion groups"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn fusion_group_semantic_span_filter_requires_full_group_coverage() {
        let instr_spans = vec![
            runmat_hir::Span { start: 0, end: 2 },
            runmat_hir::Span { start: 2, end: 4 },
            runmat_hir::Span { start: 4, end: 6 },
        ];
        let group = runmat_accelerate::fusion::FusionGroup {
            id: 0,
            kind: runmat_accelerate::fusion::FusionKind::ElementwiseChain,
            nodes: vec![],
            shape: runmat_accelerate::graph::ShapeInfo::Scalar,
            span: runmat_accelerate::graph::InstrSpan { start: 1, end: 2 },
            pattern: None,
            stack_layout: None,
        };
        let fully_covering_candidates = vec![crate::bytecode::FusionCandidateGroup {
            id: 0,
            signal_count: 3,
            function: runmat_hir::FunctionId(0),
            block: runmat_mir::BasicBlockId(0),
            stmt_start: 0,
            stmt_end: 2,
            source_span: runmat_hir::Span { start: 2, end: 6 },
        }];
        let partially_covering_candidates = vec![crate::bytecode::FusionCandidateGroup {
            id: 0,
            signal_count: 2,
            function: runmat_hir::FunctionId(0),
            block: runmat_mir::BasicBlockId(0),
            stmt_start: 0,
            stmt_end: 1,
            source_span: runmat_hir::Span { start: 0, end: 3 },
        }];
        let non_overlapping_candidates = vec![crate::bytecode::FusionCandidateGroup {
            id: 0,
            signal_count: 2,
            function: runmat_hir::FunctionId(0),
            block: runmat_mir::BasicBlockId(0),
            stmt_start: 0,
            stmt_end: 1,
            source_span: runmat_hir::Span { start: 8, end: 10 },
        }];

        assert!(
            super::fusion_group_within_semantic_candidate_spans(
                &group,
                &instr_spans,
                &fully_covering_candidates
            ),
            "expected full coverage when all instruction source spans intersect semantic candidate spans"
        );
        assert!(
            !super::fusion_group_within_semantic_candidate_spans(
                &group,
                &instr_spans,
                &partially_covering_candidates
            ),
            "expected group rejection when only part of the instruction span range intersects semantic candidate spans"
        );
        assert!(
            !super::fusion_group_within_semantic_candidate_spans(
                &group,
                &instr_spans,
                &non_overlapping_candidates
            ),
            "expected no overlap when instruction source spans are disjoint from semantic candidate spans"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn fusion_group_semantic_span_filter_rejects_multi_candidate_union_coverage() {
        let instr_spans = vec![
            runmat_hir::Span { start: 0, end: 2 },
            runmat_hir::Span { start: 2, end: 4 },
        ];
        let group = runmat_accelerate::fusion::FusionGroup {
            id: 0,
            kind: runmat_accelerate::fusion::FusionKind::ElementwiseChain,
            nodes: vec![],
            shape: runmat_accelerate::graph::ShapeInfo::Scalar,
            span: runmat_accelerate::graph::InstrSpan { start: 0, end: 1 },
            pattern: None,
            stack_layout: None,
        };
        let split_candidates = vec![
            crate::bytecode::FusionCandidateGroup {
                id: 0,
                signal_count: 1,
                function: runmat_hir::FunctionId(0),
                block: runmat_mir::BasicBlockId(0),
                stmt_start: 0,
                stmt_end: 1,
                source_span: runmat_hir::Span { start: 0, end: 2 },
            },
            crate::bytecode::FusionCandidateGroup {
                id: 1,
                signal_count: 1,
                function: runmat_hir::FunctionId(0),
                block: runmat_mir::BasicBlockId(0),
                stmt_start: 1,
                stmt_end: 2,
                source_span: runmat_hir::Span { start: 2, end: 4 },
            },
        ];

        assert!(
            !super::fusion_group_within_semantic_candidate_spans(
                &group,
                &instr_spans,
                &split_candidates
            ),
            "expected rejection when bytecode group coverage requires unioning multiple semantic candidate spans"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn candidates_build_fusion_groups_from_accel_graph_nodes() {
        let accel_graph = runmat_accelerate::graph::AccelGraph {
            nodes: vec![
                runmat_accelerate::graph::AccelNode {
                    id: 0,
                    label: runmat_accelerate::graph::AccelNodeLabel::Primitive(
                        runmat_accelerate::graph::PrimitiveOp::Add,
                    ),
                    category: runmat_accelerate::graph::AccelOpCategory::Elementwise,
                    inputs: vec![0, 0],
                    outputs: vec![1],
                    span: runmat_accelerate::graph::InstrSpan { start: 0, end: 0 },
                    tags: vec![runmat_accelerate::graph::AccelGraphTag::Elementwise],
                },
                runmat_accelerate::graph::AccelNode {
                    id: 1,
                    label: runmat_accelerate::graph::AccelNodeLabel::Primitive(
                        runmat_accelerate::graph::PrimitiveOp::ElemMul,
                    ),
                    category: runmat_accelerate::graph::AccelOpCategory::Elementwise,
                    inputs: vec![1, 0],
                    outputs: vec![2],
                    span: runmat_accelerate::graph::InstrSpan { start: 1, end: 1 },
                    tags: vec![runmat_accelerate::graph::AccelGraphTag::Elementwise],
                },
            ],
            values: vec![
                runmat_accelerate::graph::ValueInfo {
                    id: 0,
                    origin: runmat_accelerate::graph::ValueOrigin::Variable {
                        kind: runmat_accelerate::graph::VarKind::Global,
                        index: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
                runmat_accelerate::graph::ValueInfo {
                    id: 1,
                    origin: runmat_accelerate::graph::ValueOrigin::NodeOutput {
                        node: 0,
                        output: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
                runmat_accelerate::graph::ValueInfo {
                    id: 2,
                    origin: runmat_accelerate::graph::ValueOrigin::NodeOutput {
                        node: 1,
                        output: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
            ],
            var_bindings: std::collections::HashMap::new(),
            node_bindings: std::collections::HashMap::new(),
        };
        let instr_spans = vec![
            runmat_hir::Span { start: 10, end: 11 },
            runmat_hir::Span { start: 11, end: 12 },
        ];
        let candidates = vec![crate::bytecode::FusionCandidateGroup {
            id: 0,
            signal_count: 2,
            function: runmat_hir::FunctionId(0),
            block: runmat_mir::BasicBlockId(0),
            stmt_start: 0,
            stmt_end: 2,
            source_span: runmat_hir::Span { start: 10, end: 12 },
        }];

        let windows = super::derive_semantic_fusion_instruction_windows(
            &[Instr::Add, Instr::ElemMul],
            &instr_spans,
            &candidates,
        );
        let groups = super::derive_semantic_fusion_groups_from_candidates(&windows, &accel_graph);
        assert_eq!(groups.len(), 1, "expected one semantic-driven fusion group");
        assert_eq!(groups[0].nodes, vec![0, 1]);
        assert_eq!(
            groups[0].kind,
            runmat_accelerate::fusion::FusionKind::ElementwiseChain
        );
        assert_eq!(
            groups[0].shape,
            runmat_accelerate::graph::ShapeInfo::Unknown
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn windows_fallback_to_empty_node_groups_when_mapping_drops_all_nodes() {
        let windows = vec![crate::bytecode::FusionInstructionWindow {
            span: runmat_accelerate::graph::InstrSpan { start: 7, end: 9 },
            kind: crate::bytecode::FusionInstructionKind::Elementwise,
        }];
        let groups = super::derive_semantic_fusion_groups_from_instruction_windows(&windows);
        assert_eq!(
            groups.len(),
            1,
            "semantic windows fallback should preserve executable-group scaffolding even when graph mapping is unavailable"
        );
        assert_eq!(
            groups[0].nodes,
            Vec::<runmat_accelerate::graph::NodeId>::new()
        );
        assert_eq!(groups[0].span.start, 7);
        assert_eq!(groups[0].span.end, 9);
        assert_eq!(
            groups[0].kind,
            runmat_accelerate::fusion::FusionKind::ElementwiseChain
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn windows_preserve_unmapped_windows_alongside_mapped_groups() {
        let accel_graph = runmat_accelerate::graph::AccelGraph {
            nodes: vec![runmat_accelerate::graph::AccelNode {
                id: 0,
                label: runmat_accelerate::graph::AccelNodeLabel::Primitive(
                    runmat_accelerate::graph::PrimitiveOp::Add,
                ),
                category: runmat_accelerate::graph::AccelOpCategory::Elementwise,
                inputs: vec![0, 0],
                outputs: vec![1],
                span: runmat_accelerate::graph::InstrSpan { start: 0, end: 0 },
                tags: vec![],
            }],
            values: vec![
                runmat_accelerate::graph::ValueInfo {
                    id: 0,
                    origin: runmat_accelerate::graph::ValueOrigin::Variable {
                        kind: runmat_accelerate::graph::VarKind::Global,
                        index: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
                runmat_accelerate::graph::ValueInfo {
                    id: 1,
                    origin: runmat_accelerate::graph::ValueOrigin::NodeOutput {
                        node: 0,
                        output: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
            ],
            var_bindings: std::collections::HashMap::new(),
            node_bindings: std::collections::HashMap::new(),
        };
        let windows = vec![
            crate::bytecode::FusionInstructionWindow {
                span: runmat_accelerate::graph::InstrSpan { start: 0, end: 0 },
                kind: crate::bytecode::FusionInstructionKind::Elementwise,
            },
            crate::bytecode::FusionInstructionWindow {
                span: runmat_accelerate::graph::InstrSpan { start: 5, end: 5 },
                kind: crate::bytecode::FusionInstructionKind::Elementwise,
            },
        ];
        let groups = super::derive_semantic_fusion_groups_preserving_unmapped_windows(
            &windows,
            &accel_graph,
        );
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].nodes, vec![0]);
        assert_eq!(
            groups[1].nodes,
            Vec::<runmat_accelerate::graph::NodeId>::new()
        );
        assert_eq!(groups[0].span.start, 0);
        assert_eq!(groups[1].span.start, 5);
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn windows_map_accel_nodes_without_semantic_tags() {
        let accel_graph = runmat_accelerate::graph::AccelGraph {
            nodes: vec![runmat_accelerate::graph::AccelNode {
                id: 0,
                label: runmat_accelerate::graph::AccelNodeLabel::Primitive(
                    runmat_accelerate::graph::PrimitiveOp::Add,
                ),
                category: runmat_accelerate::graph::AccelOpCategory::Elementwise,
                inputs: vec![0, 0],
                outputs: vec![1],
                span: runmat_accelerate::graph::InstrSpan { start: 0, end: 0 },
                tags: vec![],
            }],
            values: vec![
                runmat_accelerate::graph::ValueInfo {
                    id: 0,
                    origin: runmat_accelerate::graph::ValueOrigin::Variable {
                        kind: runmat_accelerate::graph::VarKind::Global,
                        index: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
                runmat_accelerate::graph::ValueInfo {
                    id: 1,
                    origin: runmat_accelerate::graph::ValueOrigin::NodeOutput {
                        node: 0,
                        output: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
            ],
            var_bindings: std::collections::HashMap::new(),
            node_bindings: std::collections::HashMap::new(),
        };
        let windows = vec![crate::bytecode::FusionInstructionWindow {
            span: runmat_accelerate::graph::InstrSpan { start: 0, end: 0 },
            kind: crate::bytecode::FusionInstructionKind::Elementwise,
        }];
        let groups = super::derive_semantic_fusion_groups_from_candidates(&windows, &accel_graph);
        assert_eq!(
            groups.len(),
            1,
            "semantic windows should still map accel nodes when graph semantic tags are absent"
        );
        assert_eq!(groups[0].nodes, vec![0]);
        assert_eq!(
            groups[0].kind,
            runmat_accelerate::fusion::FusionKind::ElementwiseChain
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn windows_without_tags_reject_category_mismatch() {
        let accel_graph = runmat_accelerate::graph::AccelGraph {
            nodes: vec![runmat_accelerate::graph::AccelNode {
                id: 0,
                label: runmat_accelerate::graph::AccelNodeLabel::Builtin {
                    name: "sum".into(),
                    origin: Default::default(),
                },
                category: runmat_accelerate::graph::AccelOpCategory::Reduction,
                inputs: vec![0],
                outputs: vec![1],
                span: runmat_accelerate::graph::InstrSpan { start: 0, end: 0 },
                tags: vec![],
            }],
            values: vec![
                runmat_accelerate::graph::ValueInfo {
                    id: 0,
                    origin: runmat_accelerate::graph::ValueOrigin::Variable {
                        kind: runmat_accelerate::graph::VarKind::Global,
                        index: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
                runmat_accelerate::graph::ValueInfo {
                    id: 1,
                    origin: runmat_accelerate::graph::ValueOrigin::NodeOutput {
                        node: 0,
                        output: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
            ],
            var_bindings: std::collections::HashMap::new(),
            node_bindings: std::collections::HashMap::new(),
        };
        let windows = vec![crate::bytecode::FusionInstructionWindow {
            span: runmat_accelerate::graph::InstrSpan { start: 0, end: 0 },
            kind: crate::bytecode::FusionInstructionKind::Elementwise,
        }];
        let groups = super::derive_semantic_fusion_groups_from_candidates(&windows, &accel_graph);
        assert!(
            groups.is_empty(),
            "missing tags should not bypass category mismatch for semantic window mapping"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn windows_reject_covering_node_span_at_compile_mapping_stage() {
        let accel_graph = runmat_accelerate::graph::AccelGraph {
            nodes: vec![runmat_accelerate::graph::AccelNode {
                id: 0,
                label: runmat_accelerate::graph::AccelNodeLabel::Primitive(
                    runmat_accelerate::graph::PrimitiveOp::Add,
                ),
                category: runmat_accelerate::graph::AccelOpCategory::Elementwise,
                inputs: vec![0, 0],
                outputs: vec![1],
                span: runmat_accelerate::graph::InstrSpan { start: 0, end: 2 },
                tags: vec![runmat_accelerate::graph::AccelGraphTag::Elementwise],
            }],
            values: vec![
                runmat_accelerate::graph::ValueInfo {
                    id: 0,
                    origin: runmat_accelerate::graph::ValueOrigin::Variable {
                        kind: runmat_accelerate::graph::VarKind::Global,
                        index: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
                runmat_accelerate::graph::ValueInfo {
                    id: 1,
                    origin: runmat_accelerate::graph::ValueOrigin::NodeOutput {
                        node: 0,
                        output: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
            ],
            var_bindings: std::collections::HashMap::new(),
            node_bindings: std::collections::HashMap::new(),
        };
        let windows = vec![crate::bytecode::FusionInstructionWindow {
            span: runmat_accelerate::graph::InstrSpan { start: 1, end: 1 },
            kind: crate::bytecode::FusionInstructionKind::Elementwise,
        }];
        let groups = super::derive_semantic_fusion_groups_from_candidates(&windows, &accel_graph);
        assert!(
            groups.is_empty(),
            "compile-time mapping should reject covering node spans and defer reconciliation to runtime sanitization"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn windows_reject_overly_wide_covering_node_spans() {
        let accel_graph = runmat_accelerate::graph::AccelGraph {
            nodes: vec![runmat_accelerate::graph::AccelNode {
                id: 0,
                label: runmat_accelerate::graph::AccelNodeLabel::Primitive(
                    runmat_accelerate::graph::PrimitiveOp::Add,
                ),
                category: runmat_accelerate::graph::AccelOpCategory::Elementwise,
                inputs: vec![0, 0],
                outputs: vec![1],
                span: runmat_accelerate::graph::InstrSpan { start: 0, end: 4 },
                tags: vec![runmat_accelerate::graph::AccelGraphTag::Elementwise],
            }],
            values: vec![
                runmat_accelerate::graph::ValueInfo {
                    id: 0,
                    origin: runmat_accelerate::graph::ValueOrigin::Variable {
                        kind: runmat_accelerate::graph::VarKind::Global,
                        index: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
                runmat_accelerate::graph::ValueInfo {
                    id: 1,
                    origin: runmat_accelerate::graph::ValueOrigin::NodeOutput {
                        node: 0,
                        output: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
            ],
            var_bindings: std::collections::HashMap::new(),
            node_bindings: std::collections::HashMap::new(),
        };
        let windows = vec![crate::bytecode::FusionInstructionWindow {
            span: runmat_accelerate::graph::InstrSpan { start: 2, end: 2 },
            kind: crate::bytecode::FusionInstructionKind::Elementwise,
        }];
        let groups = super::derive_semantic_fusion_groups_from_candidates(&windows, &accel_graph);
        assert!(
            groups.is_empty(),
            "semantic windows should reject overly broad covering node spans"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn windows_reject_partial_overlap_at_compile_mapping_stage() {
        let accel_graph = runmat_accelerate::graph::AccelGraph {
            nodes: vec![runmat_accelerate::graph::AccelNode {
                id: 0,
                label: runmat_accelerate::graph::AccelNodeLabel::Primitive(
                    runmat_accelerate::graph::PrimitiveOp::Add,
                ),
                category: runmat_accelerate::graph::AccelOpCategory::Elementwise,
                inputs: vec![0, 0],
                outputs: vec![1],
                span: runmat_accelerate::graph::InstrSpan { start: 0, end: 1 },
                tags: vec![runmat_accelerate::graph::AccelGraphTag::Elementwise],
            }],
            values: vec![
                runmat_accelerate::graph::ValueInfo {
                    id: 0,
                    origin: runmat_accelerate::graph::ValueOrigin::Variable {
                        kind: runmat_accelerate::graph::VarKind::Global,
                        index: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
                runmat_accelerate::graph::ValueInfo {
                    id: 1,
                    origin: runmat_accelerate::graph::ValueOrigin::NodeOutput {
                        node: 0,
                        output: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
            ],
            var_bindings: std::collections::HashMap::new(),
            node_bindings: std::collections::HashMap::new(),
        };
        let windows = vec![crate::bytecode::FusionInstructionWindow {
            span: runmat_accelerate::graph::InstrSpan { start: 1, end: 2 },
            kind: crate::bytecode::FusionInstructionKind::Elementwise,
        }];
        let groups = super::derive_semantic_fusion_groups_from_candidates(&windows, &accel_graph);
        assert!(
            groups.is_empty(),
            "compile-time mapping should reject partial overlap and defer reconciliation to runtime sanitization"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn windows_reject_partial_overlap_with_large_boundary_shift() {
        let accel_graph = runmat_accelerate::graph::AccelGraph {
            nodes: vec![runmat_accelerate::graph::AccelNode {
                id: 0,
                label: runmat_accelerate::graph::AccelNodeLabel::Primitive(
                    runmat_accelerate::graph::PrimitiveOp::Add,
                ),
                category: runmat_accelerate::graph::AccelOpCategory::Elementwise,
                inputs: vec![0, 0],
                outputs: vec![1],
                span: runmat_accelerate::graph::InstrSpan { start: 0, end: 2 },
                tags: vec![runmat_accelerate::graph::AccelGraphTag::Elementwise],
            }],
            values: vec![
                runmat_accelerate::graph::ValueInfo {
                    id: 0,
                    origin: runmat_accelerate::graph::ValueOrigin::Variable {
                        kind: runmat_accelerate::graph::VarKind::Global,
                        index: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
                runmat_accelerate::graph::ValueInfo {
                    id: 1,
                    origin: runmat_accelerate::graph::ValueOrigin::NodeOutput {
                        node: 0,
                        output: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
            ],
            var_bindings: std::collections::HashMap::new(),
            node_bindings: std::collections::HashMap::new(),
        };
        let windows = vec![crate::bytecode::FusionInstructionWindow {
            span: runmat_accelerate::graph::InstrSpan { start: 2, end: 3 },
            kind: crate::bytecode::FusionInstructionKind::Elementwise,
        }];
        let groups = super::derive_semantic_fusion_groups_from_candidates(&windows, &accel_graph);
        assert!(
            groups.is_empty(),
            "semantic windows should reject partial overlap when boundary shift exceeds tolerance"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn windows_reject_disjoint_gap_at_compile_mapping_stage() {
        let accel_graph = runmat_accelerate::graph::AccelGraph {
            nodes: vec![runmat_accelerate::graph::AccelNode {
                id: 0,
                label: runmat_accelerate::graph::AccelNodeLabel::Primitive(
                    runmat_accelerate::graph::PrimitiveOp::Add,
                ),
                category: runmat_accelerate::graph::AccelOpCategory::Elementwise,
                inputs: vec![0, 0],
                outputs: vec![1],
                span: runmat_accelerate::graph::InstrSpan { start: 0, end: 0 },
                tags: vec![runmat_accelerate::graph::AccelGraphTag::Elementwise],
            }],
            values: vec![
                runmat_accelerate::graph::ValueInfo {
                    id: 0,
                    origin: runmat_accelerate::graph::ValueOrigin::Variable {
                        kind: runmat_accelerate::graph::VarKind::Global,
                        index: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
                runmat_accelerate::graph::ValueInfo {
                    id: 1,
                    origin: runmat_accelerate::graph::ValueOrigin::NodeOutput {
                        node: 0,
                        output: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
            ],
            var_bindings: std::collections::HashMap::new(),
            node_bindings: std::collections::HashMap::new(),
        };
        let windows = vec![crate::bytecode::FusionInstructionWindow {
            span: runmat_accelerate::graph::InstrSpan { start: 1, end: 1 },
            kind: crate::bytecode::FusionInstructionKind::Elementwise,
        }];
        let groups = super::derive_semantic_fusion_groups_from_candidates(&windows, &accel_graph);
        assert!(
            groups.is_empty(),
            "compile-time mapping should reject disjoint graph/window spans and leave reconciliation to runtime sanitization"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn windows_reject_accel_nodes_with_large_disjoint_gap() {
        let accel_graph = runmat_accelerate::graph::AccelGraph {
            nodes: vec![runmat_accelerate::graph::AccelNode {
                id: 0,
                label: runmat_accelerate::graph::AccelNodeLabel::Primitive(
                    runmat_accelerate::graph::PrimitiveOp::Add,
                ),
                category: runmat_accelerate::graph::AccelOpCategory::Elementwise,
                inputs: vec![0, 0],
                outputs: vec![1],
                span: runmat_accelerate::graph::InstrSpan { start: 0, end: 0 },
                tags: vec![runmat_accelerate::graph::AccelGraphTag::Elementwise],
            }],
            values: vec![
                runmat_accelerate::graph::ValueInfo {
                    id: 0,
                    origin: runmat_accelerate::graph::ValueOrigin::Variable {
                        kind: runmat_accelerate::graph::VarKind::Global,
                        index: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
                runmat_accelerate::graph::ValueInfo {
                    id: 1,
                    origin: runmat_accelerate::graph::ValueOrigin::NodeOutput {
                        node: 0,
                        output: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
            ],
            var_bindings: std::collections::HashMap::new(),
            node_bindings: std::collections::HashMap::new(),
        };
        let windows = vec![crate::bytecode::FusionInstructionWindow {
            span: runmat_accelerate::graph::InstrSpan { start: 3, end: 3 },
            kind: crate::bytecode::FusionInstructionKind::Elementwise,
        }];
        let groups = super::derive_semantic_fusion_groups_from_candidates(&windows, &accel_graph);
        assert!(
            groups.is_empty(),
            "semantic windows should reject accel-node mapping when disjoint span gap exceeds tolerance"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn window_kind_is_not_overridden_by_graph_category() {
        let accel_graph = runmat_accelerate::graph::AccelGraph {
            nodes: vec![runmat_accelerate::graph::AccelNode {
                id: 0,
                label: runmat_accelerate::graph::AccelNodeLabel::Primitive(
                    runmat_accelerate::graph::PrimitiveOp::Add,
                ),
                category: runmat_accelerate::graph::AccelOpCategory::Reduction,
                inputs: vec![0, 0],
                outputs: vec![1],
                span: runmat_accelerate::graph::InstrSpan { start: 0, end: 0 },
                tags: vec![runmat_accelerate::graph::AccelGraphTag::Elementwise],
            }],
            values: vec![
                runmat_accelerate::graph::ValueInfo {
                    id: 0,
                    origin: runmat_accelerate::graph::ValueOrigin::Variable {
                        kind: runmat_accelerate::graph::VarKind::Global,
                        index: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
                runmat_accelerate::graph::ValueInfo {
                    id: 1,
                    origin: runmat_accelerate::graph::ValueOrigin::NodeOutput {
                        node: 0,
                        output: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
            ],
            var_bindings: std::collections::HashMap::new(),
            node_bindings: std::collections::HashMap::new(),
        };
        let instr_spans = vec![runmat_hir::Span { start: 10, end: 11 }];
        let candidates = vec![crate::bytecode::FusionCandidateGroup {
            id: 0,
            signal_count: 1,
            function: runmat_hir::FunctionId(0),
            block: runmat_mir::BasicBlockId(0),
            stmt_start: 0,
            stmt_end: 1,
            source_span: runmat_hir::Span { start: 10, end: 11 },
        }];

        let windows = super::derive_semantic_fusion_instruction_windows(
            &[Instr::Add],
            &instr_spans,
            &candidates,
        );
        let groups = super::derive_semantic_fusion_groups_from_candidates(&windows, &accel_graph);
        assert_eq!(groups.len(), 1, "expected one semantic fusion group");
        assert_eq!(
            groups[0].kind,
            runmat_accelerate::fusion::FusionKind::ElementwiseChain,
            "semantic instruction-window kind should drive fusion kind classification"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn candidates_build_fusion_groups_from_transpose_nodes() {
        let accel_graph = runmat_accelerate::graph::AccelGraph {
            nodes: vec![runmat_accelerate::graph::AccelNode {
                id: 0,
                label: runmat_accelerate::graph::AccelNodeLabel::Primitive(
                    runmat_accelerate::graph::PrimitiveOp::Transpose,
                ),
                category: runmat_accelerate::graph::AccelOpCategory::Transpose,
                inputs: vec![0],
                outputs: vec![1],
                span: runmat_accelerate::graph::InstrSpan { start: 0, end: 0 },
                tags: vec![runmat_accelerate::graph::AccelGraphTag::Transpose],
            }],
            values: vec![
                runmat_accelerate::graph::ValueInfo {
                    id: 0,
                    origin: runmat_accelerate::graph::ValueOrigin::Variable {
                        kind: runmat_accelerate::graph::VarKind::Global,
                        index: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
                runmat_accelerate::graph::ValueInfo {
                    id: 1,
                    origin: runmat_accelerate::graph::ValueOrigin::NodeOutput {
                        node: 0,
                        output: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
            ],
            var_bindings: std::collections::HashMap::new(),
            node_bindings: std::collections::HashMap::new(),
        };
        let instr_spans = vec![runmat_hir::Span { start: 10, end: 11 }];
        let candidates = vec![crate::bytecode::FusionCandidateGroup {
            id: 0,
            signal_count: 1,
            function: runmat_hir::FunctionId(0),
            block: runmat_mir::BasicBlockId(0),
            stmt_start: 0,
            stmt_end: 1,
            source_span: runmat_hir::Span { start: 10, end: 11 },
        }];

        let windows = super::derive_semantic_fusion_instruction_windows(
            &[Instr::Transpose],
            &instr_spans,
            &candidates,
        );
        let groups = super::derive_semantic_fusion_groups_from_candidates(&windows, &accel_graph);
        assert_eq!(
            groups.len(),
            1,
            "expected transpose-tagged accel node to participate in semantic fusion-group mapping"
        );
        assert_eq!(groups[0].nodes, vec![0]);
        assert_eq!(
            groups[0].kind,
            runmat_accelerate::fusion::FusionKind::ElementwiseChain
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn elementwise_window_excludes_reduction_nodes() {
        let accel_graph = runmat_accelerate::graph::AccelGraph {
            nodes: vec![runmat_accelerate::graph::AccelNode {
                id: 0,
                label: runmat_accelerate::graph::AccelNodeLabel::Builtin {
                    name: "sum".into(),
                    origin: Default::default(),
                },
                category: runmat_accelerate::graph::AccelOpCategory::Reduction,
                inputs: vec![0],
                outputs: vec![1],
                span: runmat_accelerate::graph::InstrSpan { start: 0, end: 0 },
                tags: vec![runmat_accelerate::graph::AccelGraphTag::Reduction],
            }],
            values: vec![
                runmat_accelerate::graph::ValueInfo {
                    id: 0,
                    origin: runmat_accelerate::graph::ValueOrigin::Variable {
                        kind: runmat_accelerate::graph::VarKind::Global,
                        index: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
                runmat_accelerate::graph::ValueInfo {
                    id: 1,
                    origin: runmat_accelerate::graph::ValueOrigin::NodeOutput {
                        node: 0,
                        output: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
            ],
            var_bindings: std::collections::HashMap::new(),
            node_bindings: std::collections::HashMap::new(),
        };
        let windows = vec![crate::bytecode::FusionInstructionWindow {
            span: runmat_accelerate::graph::InstrSpan { start: 0, end: 0 },
            kind: crate::bytecode::FusionInstructionKind::Elementwise,
        }];
        let groups = super::derive_semantic_fusion_groups_from_candidates(&windows, &accel_graph);
        assert!(
            groups.is_empty(),
            "elementwise semantic windows should not absorb reduction-tagged accel nodes"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn reduction_window_accepts_reduction_nodes() {
        let accel_graph = runmat_accelerate::graph::AccelGraph {
            nodes: vec![runmat_accelerate::graph::AccelNode {
                id: 0,
                label: runmat_accelerate::graph::AccelNodeLabel::Builtin {
                    name: "sum".into(),
                    origin: Default::default(),
                },
                category: runmat_accelerate::graph::AccelOpCategory::Reduction,
                inputs: vec![0],
                outputs: vec![1],
                span: runmat_accelerate::graph::InstrSpan { start: 0, end: 0 },
                tags: vec![runmat_accelerate::graph::AccelGraphTag::Reduction],
            }],
            values: vec![
                runmat_accelerate::graph::ValueInfo {
                    id: 0,
                    origin: runmat_accelerate::graph::ValueOrigin::Variable {
                        kind: runmat_accelerate::graph::VarKind::Global,
                        index: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
                runmat_accelerate::graph::ValueInfo {
                    id: 1,
                    origin: runmat_accelerate::graph::ValueOrigin::NodeOutput {
                        node: 0,
                        output: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
            ],
            var_bindings: std::collections::HashMap::new(),
            node_bindings: std::collections::HashMap::new(),
        };
        let windows = vec![crate::bytecode::FusionInstructionWindow {
            span: runmat_accelerate::graph::InstrSpan { start: 0, end: 0 },
            kind: crate::bytecode::FusionInstructionKind::Reduction,
        }];
        let groups = super::derive_semantic_fusion_groups_from_candidates(&windows, &accel_graph);
        assert_eq!(
            groups.len(),
            1,
            "reduction semantic windows should include reduction-tagged accel nodes"
        );
        assert_eq!(groups[0].nodes, vec![0]);
        assert_eq!(
            groups[0].kind,
            runmat_accelerate::fusion::FusionKind::Reduction
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn candidate_instruction_windows_split_on_non_accel_ops() {
        let instructions = vec![Instr::Add, Instr::LoadConst(1.0), Instr::ElemMul];
        let instr_spans = vec![
            runmat_hir::Span { start: 10, end: 11 },
            runmat_hir::Span { start: 11, end: 12 },
            runmat_hir::Span { start: 12, end: 13 },
        ];
        let candidates = vec![crate::bytecode::FusionCandidateGroup {
            id: 0,
            signal_count: 3,
            function: runmat_hir::FunctionId(0),
            block: runmat_mir::BasicBlockId(0),
            stmt_start: 0,
            stmt_end: 3,
            source_span: runmat_hir::Span { start: 10, end: 13 },
        }];

        let windows = super::derive_semantic_fusion_instruction_windows(
            &instructions,
            &instr_spans,
            &candidates,
        );
        assert_eq!(
            windows.len(),
            2,
            "expected non-accel instruction boundary to split semantic instruction windows"
        );
        assert_eq!(windows[0].span.start, 0);
        assert_eq!(windows[0].span.end, 0);
        assert_eq!(windows[1].span.start, 2);
        assert_eq!(windows[1].span.end, 2);
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn candidates_without_overlap_do_not_build_fusion_groups() {
        let accel_graph = runmat_accelerate::graph::AccelGraph {
            nodes: vec![runmat_accelerate::graph::AccelNode {
                id: 0,
                label: runmat_accelerate::graph::AccelNodeLabel::Primitive(
                    runmat_accelerate::graph::PrimitiveOp::Add,
                ),
                category: runmat_accelerate::graph::AccelOpCategory::Elementwise,
                inputs: vec![0, 0],
                outputs: vec![1],
                span: runmat_accelerate::graph::InstrSpan { start: 0, end: 0 },
                tags: vec![runmat_accelerate::graph::AccelGraphTag::Elementwise],
            }],
            values: vec![
                runmat_accelerate::graph::ValueInfo {
                    id: 0,
                    origin: runmat_accelerate::graph::ValueOrigin::Variable {
                        kind: runmat_accelerate::graph::VarKind::Global,
                        index: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
                runmat_accelerate::graph::ValueInfo {
                    id: 1,
                    origin: runmat_accelerate::graph::ValueOrigin::NodeOutput {
                        node: 0,
                        output: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
            ],
            var_bindings: std::collections::HashMap::new(),
            node_bindings: std::collections::HashMap::new(),
        };
        let instr_spans = vec![runmat_hir::Span { start: 10, end: 11 }];
        let candidates = vec![crate::bytecode::FusionCandidateGroup {
            id: 0,
            signal_count: 1,
            function: runmat_hir::FunctionId(0),
            block: runmat_mir::BasicBlockId(0),
            stmt_start: 0,
            stmt_end: 1,
            source_span: runmat_hir::Span {
                start: 100,
                end: 101,
            },
        }];

        let windows = super::derive_semantic_fusion_instruction_windows(
            &[Instr::Add],
            &instr_spans,
            &candidates,
        );
        let groups = super::derive_semantic_fusion_groups_from_candidates(&windows, &accel_graph);
        assert!(
            groups.is_empty(),
            "expected no semantic-driven fusion groups when candidate spans do not overlap instruction source spans"
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn candidates_with_partial_overlap_do_not_build_fusion_groups() {
        let accel_graph = runmat_accelerate::graph::AccelGraph {
            nodes: vec![runmat_accelerate::graph::AccelNode {
                id: 0,
                label: runmat_accelerate::graph::AccelNodeLabel::Primitive(
                    runmat_accelerate::graph::PrimitiveOp::Add,
                ),
                category: runmat_accelerate::graph::AccelOpCategory::Elementwise,
                inputs: vec![0, 0],
                outputs: vec![1],
                span: runmat_accelerate::graph::InstrSpan { start: 0, end: 0 },
                tags: vec![runmat_accelerate::graph::AccelGraphTag::Elementwise],
            }],
            values: vec![
                runmat_accelerate::graph::ValueInfo {
                    id: 0,
                    origin: runmat_accelerate::graph::ValueOrigin::Variable {
                        kind: runmat_accelerate::graph::VarKind::Global,
                        index: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
                runmat_accelerate::graph::ValueInfo {
                    id: 1,
                    origin: runmat_accelerate::graph::ValueOrigin::NodeOutput {
                        node: 0,
                        output: 0,
                    },
                    ty: runmat_builtins::Type::Num,
                    shape: runmat_accelerate::graph::ShapeInfo::Scalar,
                    constant: None,
                },
            ],
            var_bindings: std::collections::HashMap::new(),
            node_bindings: std::collections::HashMap::new(),
        };
        let instr_spans = vec![runmat_hir::Span { start: 10, end: 20 }];
        let candidates = vec![crate::bytecode::FusionCandidateGroup {
            id: 0,
            signal_count: 1,
            function: runmat_hir::FunctionId(0),
            block: runmat_mir::BasicBlockId(0),
            stmt_start: 0,
            stmt_end: 1,
            source_span: runmat_hir::Span { start: 19, end: 25 },
        }];

        let windows = super::derive_semantic_fusion_instruction_windows(
            &[Instr::Add],
            &instr_spans,
            &candidates,
        );
        let groups = super::derive_semantic_fusion_groups_from_candidates(&windows, &accel_graph);
        assert!(
            groups.is_empty(),
            "expected no semantic-driven fusion groups when candidate spans only partially overlap instruction spans"
        );
    }

    #[test]
    fn compile_records_semantic_spawn_site_metadata() {
        let ast = runmat_parser::parse("fut = make(); task = spawn(fut);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");

        assert!(
            bytecode.async_metadata.mir_spawn_site_count > 0,
            "expected non-zero spawn site count"
        );
        assert!(
            !bytecode.async_metadata.mir_spawn_sites.is_empty(),
            "expected spawn site metadata entries"
        );
        assert_eq!(
            bytecode.async_metadata.mir_spawn_site_count,
            bytecode.async_metadata.mir_spawn_sites.len(),
            "spawn site count should match listed sites"
        );
        let unique_sites = bytecode
            .async_metadata
            .mir_spawn_sites
            .iter()
            .map(|site| (site.function, site.block, site.stmt_index))
            .collect::<std::collections::HashSet<_>>();
        assert!(
            unique_sites.len() == bytecode.async_metadata.mir_spawn_sites.len(),
            "spawn site metadata entries should be distinct"
        );
        assert_eq!(
            bytecode.async_metadata.runtime_model,
            crate::bytecode::program::AsyncRuntimeModel::LazyFutureDescriptorLane,
            "semantic async metadata should surface the current lazy-future runtime model"
        );
        assert_eq!(
            bytecode.async_metadata.mir_await_site_count, 0,
            "spawn-only program should not report await sites"
        );
        assert!(
            bytecode.async_metadata.mir_await_sites.is_empty(),
            "spawn-only program should have an empty await-site list"
        );
    }

    #[test]
    fn compile_scopes_spawn_site_metadata_to_entrypoint_target() {
        let source = "x = 1; function z = helper(a); fut = make(); z = spawn(fut); end;";
        let ast = runmat_parser::parse(source).expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");

        assert_eq!(
            bytecode.async_metadata.mir_spawn_site_count, 0,
            "spawn sites in non-entrypoint helper bodies should not be attributed to the entrypoint bytecode artifact"
        );
        assert!(
            bytecode.async_metadata.mir_spawn_sites.is_empty(),
            "spawn site list should be empty when only helper bodies contain spawn expressions"
        );
        assert_eq!(
            bytecode.async_metadata.mir_await_site_count, 0,
            "program without entrypoint await should not report await sites"
        );
    }

    #[test]
    fn compile_records_semantic_await_site_metadata() {
        let source = "async function y = inc(x); y = x + 1; end; t = inc(2); z = await(t);";
        let ast = runmat_parser::parse(source).expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");

        assert!(
            bytecode.async_metadata.mir_await_site_count > 0,
            "expected non-zero await site count"
        );
        assert!(
            !bytecode.async_metadata.mir_await_sites.is_empty(),
            "expected await site metadata entries"
        );
        assert_eq!(
            bytecode.async_metadata.mir_await_site_count,
            bytecode.async_metadata.mir_await_sites.len(),
            "await site count should match listed sites"
        );
        let unique_sites = bytecode
            .async_metadata
            .mir_await_sites
            .iter()
            .map(|site| (site.function, site.block, site.resume))
            .collect::<std::collections::HashSet<_>>();
        assert!(
            unique_sites.len() == bytecode.async_metadata.mir_await_sites.len(),
            "await site metadata entries should be distinct"
        );
        assert_eq!(
            bytecode.async_metadata.runtime_model,
            crate::bytecode::program::AsyncRuntimeModel::LazyFutureDescriptorLane,
            "semantic async metadata should surface the current lazy-future runtime model"
        );
    }

    #[test]
    fn compile_scopes_await_site_metadata_to_entrypoint_target() {
        let source = "x = 1; async function z = helper(a); z = await(a); end;";
        let ast = runmat_parser::parse(source).expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");

        assert_eq!(
            bytecode.async_metadata.mir_await_site_count, 0,
            "await sites in non-entrypoint helper bodies should not be attributed to the entrypoint bytecode artifact"
        );
        assert!(
            bytecode.async_metadata.mir_await_sites.is_empty(),
            "await site list should be empty when only helper bodies contain await expressions"
        );
    }

    #[test]
    fn compile_interprets_visible_assignment() {
        let ast = runmat_parser::parse("x = 1 + 2;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let export = &layout.entrypoints[&entrypoint].exports[0];

        assert_eq!(bytecode.var_names[&export.slot.0], "x");

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[export.slot.0], Value::Num(3.0));
    }

    #[test]
    fn current_workspace_eval_reserves_later_external_read_slot() {
        let ast =
            runmat_parser::parse("eval('old_callback = @() 1;'); first = feval(old_callback);")
                .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let slot = bytecode
            .var_names
            .iter()
            .find_map(|(slot, name)| (name == "old_callback").then_some(*slot))
            .expect("later external workspace read has a reserved frame slot");
        assert!(bytecode.initially_unassigned_slots.contains(&slot));
        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::LoadVar(read) if *read == slot)));
    }

    #[test]
    fn compile_interprets_builtin_assignment() {
        let ast = runmat_parser::parse("x = sqrt(9);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let export = &layout.entrypoints[&entrypoint].exports[0];

        assert!(matches!(
            bytecode.instructions.as_slice(),
            [
                Instr::LoadConst(9.0),
                Instr::CallBuiltinMulti(name, 1, 1),
                Instr::StoreVar(_),
            ] if name == "sqrt"
        ));

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[export.slot.0], Value::Num(3.0));
    }

    #[test]
    fn compile_interprets_uigetfile_cancel_destructuring() {
        let ast =
            runmat_parser::parse("[file, path] = uigetfile('*.xlsx', 'Select a spreadsheet');")
                .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        let file_slot = bytecode
            .var_names
            .iter()
            .find_map(|(slot, name)| (name == "file").then_some(*slot))
            .expect("file slot");
        let path_slot = bytecode
            .var_names
            .iter()
            .find_map(|(slot, name)| (name == "path").then_some(*slot))
            .expect("path slot");

        assert_eq!(vars[file_slot], Value::Num(0.0));
        assert_eq!(vars[path_slot], Value::Num(0.0));
    }

    #[test]
    fn compile_interprets_uiputfile_cancel_destructuring() {
        let ast = runmat_parser::parse("[file, path] = uiputfile('*.xlsx', 'Save spreadsheet');")
            .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        let file_slot = bytecode
            .var_names
            .iter()
            .find_map(|(slot, name)| (name == "file").then_some(*slot))
            .expect("file slot");
        let path_slot = bytecode
            .var_names
            .iter()
            .find_map(|(slot, name)| (name == "path").then_some(*slot))
            .expect("path slot");

        assert_eq!(vars[file_slot], Value::Num(0.0));
        assert_eq!(vars[path_slot], Value::Num(0.0));
    }

    #[test]
    fn compile_interprets_matrix_literal_assignment() {
        let ast = runmat_parser::parse("x = [1 2; 3 4];").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let export = &layout.entrypoints[&entrypoint].exports[0];

        assert!(matches!(
            bytecode.instructions.as_slice(),
            [
                Instr::LoadConst(1.0),
                Instr::LoadConst(2.0),
                Instr::LoadConst(3.0),
                Instr::LoadConst(4.0),
                Instr::CreateMatrix(2, 2),
                Instr::StoreVar(_),
            ]
        ));

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        let Value::Tensor(tensor) = &vars[export.slot.0] else {
            panic!("expected tensor");
        };
        assert_eq!(tensor.shape(), vec![2, 2]);
        assert_eq!(tensor.materialize_f64(), vec![1.0, 3.0, 2.0, 4.0]);
    }

    #[test]
    fn compile_interprets_simple_matrix_indexing() {
        let ast = runmat_parser::parse("x = [1 2; 3 4]; y = x(2, 1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let y_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "y")
            .expect("y export");

        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::Index(2))));
        assert!(!bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::IndexSlice(2, 2, 0, 0))));

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[y_export.slot.0], Value::Num(3.0));
    }

    #[test]
    fn compile_interprets_simple_colon_slice() {
        let ast = runmat_parser::parse("x = [1 2; 3 4]; y = x(:, 2);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let y_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "y")
            .expect("y export");

        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::IndexSlice(2, 1, 1, 0))));

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        let Value::Tensor(tensor) = &vars[y_export.slot.0] else {
            panic!("expected tensor");
        };
        assert_eq!(tensor.shape(), vec![2, 1]);
        assert_eq!(tensor.materialize_f64(), vec![2.0, 4.0]);
    }

    #[test]
    fn compile_lowers_ambiguous_local_index_to_slice() {
        let ast =
            runmat_parser::parse("x = [10 20 30 40]; a = find([0 1 1]); idx = a + 1; y = x(idx);")
                .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let y_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "y")
            .expect("y export");

        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::IndexSlice(1, _, _, _))));
        assert!(!bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::Index(1))));

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        let Value::Tensor(tensor) = &vars[y_export.slot.0] else {
            panic!("expected tensor");
        };
        assert_eq!(tensor.shape(), vec![1, 2]);
        assert_eq!(tensor.materialize_f64(), vec![30.0, 40.0]);
    }

    #[test]
    fn compile_lowers_ambiguous_local_store_index_to_slice() {
        let ast =
            runmat_parser::parse("x = [10 20 30 40]; idx = [2 4]; x(idx) = [9 8];").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let x_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "x")
            .expect("x export");

        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::StoreSlice(1, _, _, _))));
        assert!(!bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::StoreIndex(1))));

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        let Value::Tensor(tensor) = &vars[x_export.slot.0] else {
            panic!("expected tensor");
        };
        assert_eq!(tensor.shape(), vec![1, 4]);
        assert_eq!(tensor.materialize_f64(), vec![10.0, 9.0, 30.0, 8.0]);
    }

    #[test]
    fn compile_rejects_invalid_scalar_index_plan_with_identifier() {
        let ast = runmat_parser::parse("x = [1 2 3]; y = x(2);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");
        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign {
                    value: MirRvalue::Index { indexing, .. },
                    ..
                } = &mut stmt.kind
                {
                    indexing.plan = MirIndexPlan::Scalar;
                    indexing.components = vec![MirIndexComponent::Colon];
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected indexed assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirScalarIndexPlanInvalid")
        );
    }

    #[test]
    fn contextual_end_read_accepts_slice_plan() {
        let ast = runmat_parser::parse("x = [1 2 3]; y = x(end);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign {
                    value: MirRvalue::Index { indexing, .. },
                    ..
                } = &mut stmt.kind
                {
                    indexing.plan = MirIndexPlan::Slice;
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected indexed assignment in lowered MIR");

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let output = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "y")
            .expect("y export");
        let values = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(values[output.slot.0], Value::Num(3.0));
    }

    #[test]
    fn compile_rejects_slice_plan_selector_dimension_beyond_mask_width() {
        let ast = runmat_parser::parse("x = [1 2 3]; y = x(1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign {
                    value: MirRvalue::Index { indexing, .. },
                    ..
                } = &mut stmt.kind
                {
                    indexing.plan = MirIndexPlan::Slice;
                    let seed = indexing.components.first().cloned().expect("seed selector");
                    let mut components = vec![seed; 33];
                    components[32] = MirIndexComponent::Colon;
                    indexing.components = components;
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected indexed assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirSliceIndexPlanInvalid")
        );
    }

    #[test]
    fn compile_rejects_slice_plan_end_dimension_beyond_mask_width() {
        let ast = runmat_parser::parse("x = [1 2 3]; y = x(1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign {
                    value: MirRvalue::Index { indexing, .. },
                    ..
                } = &mut stmt.kind
                {
                    indexing.plan = MirIndexPlan::Slice;
                    let seed = indexing.components.first().cloned().expect("seed selector");
                    let mut components = vec![seed; 33];
                    components[32] = MirIndexComponent::Colon;
                    indexing.components = components;
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected indexed assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirSliceIndexPlanInvalid")
        );
    }

    #[test]
    fn contextual_end_range_accepts_scalar_plan() {
        let ast = runmat_parser::parse("x = [1 2 3 4]; y = x(1:end);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign {
                    value: MirRvalue::Index { indexing, .. },
                    ..
                } = &mut stmt.kind
                {
                    indexing.plan = MirIndexPlan::Scalar;
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected indexed assignment in lowered MIR");

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let output = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "y")
            .expect("y export");
        let values = block_on(crate::interpret(&bytecode)).expect("interpret");
        let Value::Tensor(value) = &values[output.slot.0] else {
            panic!("expected tensor output");
        };
        assert_eq!(value.materialize_f64(), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn contextual_end_range_accepts_slice_plan() {
        let ast = runmat_parser::parse("x = [1 2 3 4]; y = x(1:end);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign {
                    value: MirRvalue::Index { indexing, .. },
                    ..
                } = &mut stmt.kind
                {
                    indexing.plan = MirIndexPlan::Slice;
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected indexed assignment in lowered MIR");

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let output = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "y")
            .expect("y export");
        let values = block_on(crate::interpret(&bytecode)).expect("interpret");
        let Value::Tensor(value) = &values[output.slot.0] else {
            panic!("expected tensor output");
        };
        assert_eq!(value.materialize_f64(), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn compile_rejects_invalid_paren_cell_plan_with_identifier() {
        let ast = runmat_parser::parse("x = [1 2 3]; y = x(2);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign {
                    value: MirRvalue::Index { indexing, .. },
                    ..
                } = &mut stmt.kind
                {
                    indexing.plan = MirIndexPlan::Cell;
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected indexed assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirParenCellPlanInvalid")
        );
    }

    #[test]
    fn compile_rejects_index_assignment_with_read_context_identifier() {
        let ast = runmat_parser::parse("x=[1,2,3]; x(1)=4;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let patched = mutate_assignment_place(body, |place| {
            let MirPlace::Index(_, indexing) = place else {
                return false;
            };
            indexing.result_context = IndexResultContext::ReadSingle;
            true
        });
        assert!(patched, "expected indexed assignment place in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirIndexContextInvalid")
        );
    }

    #[test]
    fn compile_rejects_index_assignment_with_deletion_context_identifier() {
        let ast = runmat_parser::parse("x=[1,2,3]; x(1)=4;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let patched = mutate_assignment_place(body, |place| {
            let MirPlace::Index(_, indexing) = place else {
                return false;
            };
            indexing.result_context = IndexResultContext::DeletionTarget;
            true
        });
        assert!(patched, "expected indexed assignment place in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirDeletionContextWithoutDeleteInvalid")
        );
    }

    #[test]
    fn compile_rejects_invalid_cell_expand_all_shape_with_identifier() {
        let ast = runmat_parser::parse("c = {1,2;3,4}; [a,b] = c{:,2};").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::MultiAssign {
                    value: MirRvalue::Index { indexing, .. },
                    ..
                } = &mut stmt.kind
                {
                    indexing.cell_expand_all = true;
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(
            patched,
            "expected multi-assign cell expansion in lowered MIR"
        );

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirCellExpandPlanInvalid")
        );
    }

    #[test]
    fn contextual_end_expression_expands_in_call_arguments() {
        let ast = runmat_parser::parse("c = {10, 20, 30, 40}; x = feval(@max, c{end/2}, 0);")
            .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let output = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "x")
            .expect("x export");
        let values = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(values[output.slot.0], Value::Num(20.0));
    }

    #[test]
    fn compile_rejects_invalid_mir_aggregate_shape_with_identifier() {
        let ast = runmat_parser::parse("x = [1 2 3];").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign {
                    value: MirRvalue::Aggregate { row_lengths, .. },
                    ..
                } = &mut stmt.kind
                {
                    *row_lengths = vec![2, 2];
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected aggregate assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirAggregateShapeInvalid")
        );
    }

    #[test]
    fn compile_rejects_invalid_cell_index_component_with_identifier() {
        let ast = runmat_parser::parse("c = {1}; c{1} = 2;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let patched = mutate_assignment_place(body, |place| {
            let MirPlace::Index(_, indexing) = place else {
                return false;
            };
            if !matches!(indexing.kind, runmat_hir::IndexKind::Brace) {
                return false;
            }
            indexing.components = vec![MirIndexComponent::Colon];
            true
        });
        assert!(
            patched,
            "expected brace index assignment place in lowered MIR"
        );

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirCellIndexPlanInvalid")
        );
    }

    #[test]
    fn compile_rejects_cell_assignment_colon_selector_from_source_with_identifier() {
        let ast = runmat_parser::parse("c = {1,2;3,4}; c{:,2} = 9;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirCellIndexPlanInvalid")
        );
    }

    #[test]
    fn compile_rejects_mismatched_cell_index_context_with_identifier() {
        let ast = runmat_parser::parse("c = {1}; c{1} = 2;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let patched = mutate_assignment_place(body, |place| {
            let MirPlace::Index(_, indexing) = place else {
                return false;
            };
            if !matches!(indexing.kind, runmat_hir::IndexKind::Brace) {
                return false;
            }
            indexing.result_context = runmat_hir::IndexResultContext::ReadSingle;
            true
        });
        assert!(
            patched,
            "expected brace index assignment place in lowered MIR"
        );

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirIndexContextInvalid")
        );
    }

    #[test]
    fn compile_rejects_member_store_back_brace_index_with_read_context_identifier() {
        let ast = runmat_parser::parse("c = {struct('x', 1)}; c{1}.x = 2;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let patched = mutate_assignment_index_context(
            body,
            runmat_hir::IndexKind::Brace,
            IndexResultContext::ReadSingle,
        );
        assert!(
            patched,
            "expected member-over-brace assignment in lowered MIR"
        );

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirIndexContextInvalid")
        );
    }

    #[test]
    fn compile_rejects_member_store_back_brace_index_with_deletion_context_identifier() {
        let ast = runmat_parser::parse("c = {struct('x', 1)}; c{1}.x = 2;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let patched = mutate_assignment_index_context(
            body,
            runmat_hir::IndexKind::Brace,
            IndexResultContext::DeletionTarget,
        );
        assert!(
            patched,
            "expected member-over-brace assignment in lowered MIR"
        );

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirIndexContextInvalid")
        );
    }

    #[test]
    fn compile_rejects_member_store_back_paren_index_with_read_context_identifier() {
        let ast = runmat_parser::parse("s = struct('x', {1, 2}); s(1).x = 3;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let patched = mutate_assignment_index_context(
            body,
            runmat_hir::IndexKind::Paren,
            IndexResultContext::ReadSingle,
        );
        assert!(
            patched,
            "expected member-over-paren assignment in lowered MIR"
        );

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirIndexContextInvalid")
        );
    }

    #[test]
    fn compile_rejects_member_store_back_paren_index_with_deletion_context_identifier() {
        let ast = runmat_parser::parse("s = struct('x', {1, 2}); s(1).x = 3;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let patched = mutate_assignment_index_context(
            body,
            runmat_hir::IndexKind::Paren,
            IndexResultContext::DeletionTarget,
        );
        assert!(
            patched,
            "expected member-over-paren assignment in lowered MIR"
        );

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirIndexContextInvalid")
        );
    }

    #[test]
    fn compile_interprets_member_store_back_paren_assignment() {
        let ast = runmat_parser::parse(
            "s = struct('x', {1, 2}); s(2).x = 9; t = s(2); y = getfield(t, 'x');",
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let y_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "y")
            .expect("y export");

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[y_export.slot.0], Value::Num(9.0));
    }

    #[test]
    fn compile_interprets_readtable_weekly_groupsummary_workflow() {
        let path = unique_csv_temp_path("readtable_weekly");
        std::fs::write(
            &path,
            "Date,Orders,Revenue\n2024-03-11,10,100\n2024-03-12,20,300\n2024-03-18,6,90\n",
        )
        .expect("write csv");
        let source = format!(
            "\
T = readtable('{}');\n\
importedDate = T.Date;\n\
T.Week = dateshift(T.Date, 'start', 'week');\n\
weekly = groupsummary(T, 'Week', 'mean', {{'Orders', 'Revenue'}});\n\
weekly.Properties.VariableNames(end-1:end) = {{'AvgOrders', 'AvgRevenue'}};\n\
weekly = sortrows(weekly, 'Week');\n\
out = weekly.AvgRevenue;\n",
            path.to_string_lossy()
        );
        let ast = runmat_parser::parse(&source).expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let out_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "out")
            .expect("out export");
        let imported_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "importedDate")
            .expect("imported date export");

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert!(
            matches!(&vars[imported_export.slot.0], Value::Object(object)
            if object.is_class(runmat_types::standard::DATETIME))
        );
        let Value::Tensor(tensor) = &vars[out_export.slot.0] else {
            panic!(
                "expected numeric AvgRevenue tensor, got {:?}",
                vars[out_export.slot.0]
            );
        };
        assert_eq!(tensor.shape(), vec![2, 1]);
        assert_eq!(tensor.materialize_f64(), vec![200.0, 90.0]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn compile_interprets_text_import_datetime_weekly_groupsummary_workflow() {
        let path = unique_csv_temp_path("readtable_weekly_text");
        std::fs::write(
            &path,
            "Date,Orders,Revenue\n2024-03-11,10,100\n2024-03-12,20,300\n2024-03-18,6,90\n",
        )
        .expect("write csv");
        let source = format!(
            "\
T = readtable('{}','DatetimeType','text','TextType','string');\n\
importedDate = T.Date;\n\
T.Date = datetime(T.Date, 'InputFormat', 'yyyy-MM-dd');\n\
T.Week = dateshift(T.Date, 'start', 'week');\n\
weekly = groupsummary(T, 'Week', 'mean', {{'Orders', 'Revenue'}});\n\
weekly.Properties.VariableNames(end-1:end) = {{'AvgOrders', 'AvgRevenue'}};\n\
weekly = sortrows(weekly, 'Week');\n\
out = weekly.AvgRevenue;\n",
            path.to_string_lossy()
        );
        let ast = runmat_parser::parse(&source).expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let exports = &layout.entrypoints[&entrypoint].exports;
        let output = exports
            .iter()
            .find(|export| export.name == "out")
            .expect("out export");
        let imported = exports
            .iter()
            .find(|export| export.name == "importedDate")
            .expect("date export");

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert!(matches!(&vars[imported.slot.0], Value::StringArray(array)
        if array.shape == [3, 1]
            && array.data().iter().map(|text| text.as_str().expect("nonmissing imported text")).eq([
                "2024-03-11", "2024-03-12", "2024-03-18"
            ])));
        let Value::Tensor(tensor) = &vars[output.slot.0] else {
            panic!(
                "expected numeric AvgRevenue tensor, got {:?}",
                vars[output.slot.0]
            );
        };
        assert_eq!(tensor.shape(), vec![2, 1]);
        assert_eq!(tensor.materialize_f64(), vec![200.0, 90.0]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn compile_interprets_imhist_uint8_workflow() {
        let ast = runmat_parser::parse(
            "\
img = uint8([0 1 1; 2 2 2]);\n\
[counts, bins] = imhist(img);\n\
[peak, idx] = max(counts);\n\
dominant = bins(idx);\n\
total = sum(counts);\n\
summary = [peak; dominant; total];\n",
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let summary_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "summary")
            .expect("summary export");

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        let Value::Tensor(tensor) = &vars[summary_export.slot.0] else {
            panic!(
                "expected numeric summary tensor, got {:?}",
                vars[summary_export.slot.0]
            );
        };
        assert_eq!(tensor.shape(), vec![3, 1]);
        assert_eq!(tensor.materialize_f64(), vec![3.0, 2.0, 6.0]);
    }

    #[test]
    fn compile_interprets_butter_filter_workflow() {
        let ast = runmat_parser::parse(
            "\
[b, a] = butter(2, 0.25, 'low');\n\
x = [1 zeros(1, 5)];\n\
y = filter(b, a, x);\n\
expected = [0.0976310729378175 0.2873096041807672 0.3359654745135361];\n\
err = max(abs(y(1:3) - expected));\n\
summary = [numel(b); numel(a); all(isfinite(y)); err < 1e-12];\n",
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let summary_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "summary")
            .expect("summary export");

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        let Value::Tensor(tensor) = &vars[summary_export.slot.0] else {
            panic!(
                "expected numeric summary tensor, got {:?}",
                vars[summary_export.slot.0]
            );
        };
        assert_eq!(tensor.shape(), vec![4, 1]);
        assert_eq!(tensor.materialize_f64(), vec![3.0, 3.0, 1.0, 1.0]);
    }

    #[test]
    fn compile_interprets_rref_rank_workflow() {
        let ast = runmat_parser::parse(
            "\
A = [1 2 3; 2 4 6; 1 1 1];\n\
rankA = rank(A);\n\
[R, p] = rref(A);\n\
expected = [1 0 -1; 0 1 2; 0 0 0];\n\
expected_p = [1 2];\n\
err = max(max(abs(R - expected)));\n\
pivot_ok = all(p == expected_p);\n\
summary = [rankA; double(err < 1e-12); numel(p); double(pivot_ok)];\n",
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let summary_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "summary")
            .expect("summary export");

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        let Value::Tensor(tensor) = &vars[summary_export.slot.0] else {
            panic!(
                "expected numeric summary tensor, got {:?}",
                vars[summary_export.slot.0]
            );
        };
        assert_eq!(tensor.shape(), vec![4, 1]);
        assert_eq!(tensor.materialize_f64(), vec![2.0, 1.0, 2.0, 1.0]);
    }

    #[test]
    fn compile_interprets_symbolic_limit_workflow() {
        let ast = runmat_parser::parse(
            "\
syms x h\n\
syms('z')\n\
f1 = limit(sin(x)/x, x, 0);\n\
f2 = limit((cos(x+h) - cos(x))/h, h, 0);\n\
f3 = limit(sin(z)/z + 1, z, 0);\n",
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let entry_layout = &layout.entrypoints[&entrypoint];
        let f1_export = entry_layout
            .exports
            .iter()
            .find(|export| export.name == "f1")
            .expect("f1 export");
        let f2_export = entry_layout
            .exports
            .iter()
            .find(|export| export.name == "f2")
            .expect("f2 export");
        let f3_export = entry_layout
            .exports
            .iter()
            .find(|export| export.name == "f3")
            .expect("f3 export");

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert!(matches!(&vars[f1_export.slot.0], Value::Symbolic(_)));
        assert_eq!(vars[f1_export.slot.0].to_string(), "1");
        assert_eq!(vars[f2_export.slot.0].to_string(), "-sin(x)");
        assert_eq!(vars[f3_export.slot.0].to_string(), "2");
    }

    #[test]
    fn compile_interprets_symbolic_function_declaration_workflow() {
        let ast = runmat_parser::parse(
            "\
syms Y(X);\n\
a = 0;\n\
z = 0;\n\
applied = Y(a);\n\
reapplied = applied(1);\n\
cond = applied == z;\n\
dydx = diff(Y, X);\n\
eqn = diff(Y, X) == 2*Y + X;\n\
syms('F(P, Q)');\n\
probe = F(1, 2);\n",
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let entry_layout = &layout.entrypoints[&entrypoint];
        let export = |name: &str| {
            entry_layout
                .exports
                .iter()
                .find(|export| export.name == name)
                .unwrap_or_else(|| panic!("{name} export"))
                .slot
                .0
        };

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[export("Y")].to_string(), "Y(X)");
        assert_eq!(vars[export("X")].to_string(), "X");
        assert_eq!(vars[export("applied")].to_string(), "Y(0)");
        assert_eq!(vars[export("reapplied")].to_string(), "Y(0)");
        assert_eq!(vars[export("cond")].to_string(), "Y(0) == 0");
        assert_eq!(vars[export("dydx")].to_string(), "diff(Y(X), X)");
        assert_eq!(
            vars[export("eqn")].to_string(),
            "diff(Y(X), X) == 2*Y(X) + X"
        );
        assert_eq!(vars[export("F")].to_string(), "F(P, Q)");
        assert_eq!(vars[export("P")].to_string(), "P");
        assert_eq!(vars[export("Q")].to_string(), "Q");
        assert_eq!(vars[export("probe")].to_string(), "F(1, 2)");
    }

    #[test]
    fn compile_rejects_symbolic_function_arity_mismatch() {
        let ast = runmat_parser::parse(
            "\
syms Y(X);\n\
bad = Y(1, 2);\n",
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let err = block_on(crate::interpret(&bytecode)).expect_err("arity mismatch should fail");

        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:SymbolicFunctionArity")
        );
    }

    #[test]
    fn compile_interprets_symbolic_fractional_power_limit() {
        let ast = runmat_parser::parse(
            "\
syms x\n\
f = (cos(x)^(1/3) - 1) / x^2;\n\
L = limit(f, x, 0);\n",
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let l_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "L")
            .expect("L export");

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        let Value::Symbolic(expr) = &vars[l_export.slot.0] else {
            panic!(
                "expected symbolic limit result, got {:?}",
                vars[l_export.slot.0]
            );
        };
        let result = expr.constant_value().expect("constant limit result");
        assert!((result + 1.0 / 6.0).abs() < 1e-12, "{result}");
    }

    #[test]
    fn compile_interprets_scalar_symbolic_power() {
        let ast = runmat_parser::parse(
            "\
syms x\n\
a = x^2;\n\
b = 2^x;\n",
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let entry_layout = &layout.entrypoints[&entrypoint];
        let a_export = entry_layout
            .exports
            .iter()
            .find(|export| export.name == "a")
            .expect("a export");
        let b_export = entry_layout
            .exports
            .iter()
            .find(|export| export.name == "b")
            .expect("b export");

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert!(matches!(&vars[a_export.slot.0], Value::Symbolic(_)));
        assert!(matches!(&vars[b_export.slot.0], Value::Symbolic(_)));
        assert_eq!(vars[a_export.slot.0].to_string(), "x^2");
        assert_eq!(vars[b_export.slot.0].to_string(), "2^x");
    }

    #[test]
    fn compile_interprets_nonscalar_symbolic_power_operand() {
        let ast = runmat_parser::parse(
            "\
syms x\n\
y = x^[1 2; 3 4];\n",
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let entry_layout = &layout.entrypoints[&entrypoint];
        let y_export = entry_layout
            .exports
            .iter()
            .find(|export| export.name == "y")
            .expect("y export");

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        match &vars[y_export.slot.0] {
            Value::SymbolicArray(array) => {
                assert_eq!(array.shape, vec![2, 2]);
                assert_eq!(
                    array
                        .data()
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>(),
                    vec!["x", "x^3", "x^2", "x^4"]
                );
            }
            other => panic!("expected symbolic array, got {other:?}"),
        }
    }

    #[test]
    fn compile_rejects_dynamic_member_store_back_paren_index_with_read_context_identifier() {
        let ast =
            runmat_parser::parse("s = struct('x', {1, 2}); f = 'x'; s(1).(f) = 3;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let patched = mutate_assignment_index_context(
            body,
            runmat_hir::IndexKind::Paren,
            IndexResultContext::ReadSingle,
        );
        assert!(
            patched,
            "expected dynamic-member-over-paren assignment in lowered MIR"
        );

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirIndexContextInvalid")
        );
    }

    #[test]
    fn compile_rejects_dynamic_member_store_back_paren_index_with_deletion_context_identifier() {
        let ast =
            runmat_parser::parse("s = struct('x', {1, 2}); f = 'x'; s(1).(f) = 3;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let patched = mutate_assignment_index_context(
            body,
            runmat_hir::IndexKind::Paren,
            IndexResultContext::DeletionTarget,
        );
        assert!(
            patched,
            "expected dynamic-member-over-paren assignment in lowered MIR"
        );

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirIndexContextInvalid")
        );
    }

    #[test]
    fn compile_interprets_dynamic_member_store_back_paren_assignment() {
        let ast = runmat_parser::parse(
            "s = struct('x', {1, 2}); f = 'x'; s(2).(f) = 9; t = s(2); y = getfield(t, f);",
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let y_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "y")
            .expect("y export");

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[y_export.slot.0], Value::Num(9.0));
    }

    #[test]
    fn compile_rejects_dynamic_member_store_back_brace_index_with_read_context_identifier() {
        let ast =
            runmat_parser::parse("c = {struct('x', 1)}; f = 'x'; c{1}.(f) = 3;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let patched = mutate_assignment_index_context(
            body,
            runmat_hir::IndexKind::Brace,
            IndexResultContext::ReadSingle,
        );
        assert!(
            patched,
            "expected dynamic-member-over-brace assignment in lowered MIR"
        );

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirIndexContextInvalid")
        );
    }

    #[test]
    fn compile_rejects_dynamic_member_store_back_brace_index_with_deletion_context_identifier() {
        let ast =
            runmat_parser::parse("c = {struct('x', 1)}; f = 'x'; c{1}.(f) = 3;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let patched = mutate_assignment_index_context(
            body,
            runmat_hir::IndexKind::Brace,
            IndexResultContext::DeletionTarget,
        );
        assert!(
            patched,
            "expected dynamic-member-over-brace assignment in lowered MIR"
        );

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirIndexContextInvalid")
        );
    }

    #[test]
    fn compile_interprets_dynamic_member_store_back_brace_assignment() {
        let ast = runmat_parser::parse(
            "c = {struct('x', 1)}; f = 'x'; c{1}.(f) = 9; t = c{1}; y = getfield(t, f);",
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let y_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "y")
            .expect("y export");

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[y_export.slot.0], Value::Num(9.0));
    }

    #[test]
    fn compile_interprets_dynamic_member_nested_index_delete_store_back() {
        let ast = runmat_parser::parse(
            "s = struct(); s.x = {1, 2, 3}; f = 'x'; s(1).(f)(2) = []; z = getfield(s(1), f); y = z{2};",
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let y_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "y")
            .expect("y export");

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[y_export.slot.0], Value::Num(3.0));
    }

    #[test]
    fn compile_rejects_multi_assign_call_output_count_mismatch_with_identifier() {
        let ast = runmat_parser::parse("[a, b] = deal(1, 2);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::MultiAssign {
                    value: MirRvalue::Call(call),
                    ..
                } = &mut stmt.kind
                {
                    call.requested_outputs = RequestedOutputCount::One;
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected multi-assign call in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirMultiAssignOutputCountMismatch")
        );
    }

    #[test]
    fn compile_rejects_multi_assign_index_target_context_mismatch_with_identifier() {
        let ast = runmat_parser::parse("a(1)=0; [x, b] = deal(1, 2);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut indexed_place_for_target: Option<MirPlace> = None;
        for block in &body.blocks {
            for stmt in &block.statements {
                if let MirStmtKind::Assign { place, .. } = &stmt.kind {
                    let mut cloned = place.clone();
                    if let MirPlace::Index(_, ref mut idx) = cloned {
                        idx.result_context = IndexResultContext::ReadSingle;
                        indexed_place_for_target = Some(cloned);
                    }
                }
                if indexed_place_for_target.is_some() {
                    break;
                }
            }
            if indexed_place_for_target.is_some() {
                break;
            }
        }

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::MultiAssign { targets, .. } = &mut stmt.kind {
                    let place = indexed_place_for_target
                        .clone()
                        .expect("expected indexed place in lowered MIR");
                    if let Some(target) = targets.targets.first_mut() {
                        *target = MirOutputTarget::Place(place);
                        patched = true;
                    }
                }
                if patched {
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(
            patched,
            "expected indexed multi-assign output target in lowered MIR"
        );

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirIndexContextInvalid")
        );
    }

    #[test]
    fn compile_rejects_multi_assign_index_target_deletion_context_identifier() {
        let ast = runmat_parser::parse("a(1)=0; [x, b] = deal(1, 2);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut indexed_place_for_target: Option<MirPlace> = None;
        for block in &body.blocks {
            for stmt in &block.statements {
                if let MirStmtKind::Assign { place, .. } = &stmt.kind {
                    let mut cloned = place.clone();
                    if let MirPlace::Index(_, ref mut idx) = cloned {
                        idx.result_context = IndexResultContext::DeletionTarget;
                        indexed_place_for_target = Some(cloned);
                    }
                }
                if indexed_place_for_target.is_some() {
                    break;
                }
            }
            if indexed_place_for_target.is_some() {
                break;
            }
        }

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::MultiAssign { targets, .. } = &mut stmt.kind {
                    let place = indexed_place_for_target
                        .clone()
                        .expect("expected indexed place in lowered MIR");
                    if let Some(target) = targets.targets.first_mut() {
                        *target = MirOutputTarget::Place(place);
                        patched = true;
                    }
                }
                if patched {
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(
            patched,
            "expected indexed multi-assign output target in lowered MIR"
        );

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirIndexContextInvalid")
        );
    }

    #[test]
    fn compile_rejects_nonempty_delete_rhs_with_identifier() {
        let ast = runmat_parser::parse("x = [1 2 3]; x(2) = [];").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign { place, value } = &mut stmt.kind {
                    if matches!(place, MirPlace::Index(_, _)) {
                        *value = MirRvalue::Aggregate {
                            kind: MirAggregateKind::Tensor,
                            row_lengths: vec![1],
                            elements: vec![runmat_mir::MirAggregateElement::Single(
                                MirOperand::Constant(MirConstant::Number("1".to_string())),
                            )],
                        };
                        patched = true;
                        break;
                    }
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected indexed delete assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirDeleteAssignmentRhsInvalid")
        );
    }

    #[test]
    fn compile_rejects_delete_place_mismatch_with_identifier() {
        let ast = runmat_parser::parse("x = [1 2 3]; x(2) = [];").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign { place, .. } = &mut stmt.kind {
                    if let MirPlace::Index(base, _) = place {
                        *place = (**base).clone();
                        patched = true;
                        break;
                    }
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected indexed delete assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(err.identifier, None);
        assert!(err
            .message
            .contains("place mutation annotation must be followed by its exact assignment"));
    }

    #[test]
    fn compile_rejects_delete_on_nonindexed_target_with_identifier() {
        let ast = runmat_parser::parse("x = [1 2 3]; x(2) = [];").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let replacement = body
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .find_map(|stmt| match &stmt.kind {
                MirStmtKind::Assign {
                    place: MirPlace::Index(base, _),
                    ..
                } => Some((**base).clone()),
                _ => None,
            })
            .expect("expected indexed delete assignment target");

        let mut patched_assign = false;
        let mut patched_mutation = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                match &mut stmt.kind {
                    MirStmtKind::Assign { place, .. } => {
                        if matches!(place, MirPlace::Index(_, _)) {
                            *place = replacement.clone();
                            patched_assign = true;
                        }
                    }
                    MirStmtKind::PlaceMutation(mutation) => {
                        if matches!(mutation.kind, runmat_hir::PlaceMutationKind::Delete) {
                            mutation.place = replacement.clone();
                            patched_mutation = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        assert!(
            patched_assign,
            "expected indexed delete assign stmt in lowered MIR"
        );
        assert!(
            patched_mutation,
            "expected delete place mutation stmt in lowered MIR"
        );

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirDeleteAssignmentTargetInvalid")
        );
    }

    #[test]
    fn compile_rejects_delete_on_brace_index_target_with_identifier() {
        let ast = runmat_parser::parse("x = [1 2 3]; x(2) = [];").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched_assign = false;
        let mut patched_mutation = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                match &mut stmt.kind {
                    MirStmtKind::Assign {
                        place: MirPlace::Index(_, indexing),
                        ..
                    } => {
                        indexing.kind = runmat_hir::IndexKind::Brace;
                        patched_assign = true;
                    }
                    MirStmtKind::PlaceMutation(mutation) => {
                        if let MirPlace::Index(_, indexing) = &mut mutation.place {
                            indexing.kind = runmat_hir::IndexKind::Brace;
                            patched_mutation = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        assert!(
            patched_assign,
            "expected indexed delete assign stmt in lowered MIR"
        );
        assert!(
            patched_mutation,
            "expected delete place mutation stmt in lowered MIR"
        );

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirDeleteAssignmentIndexKindInvalid")
        );
    }

    #[test]
    fn compile_rejects_delete_with_nondeletion_index_context_with_identifier() {
        let ast = runmat_parser::parse("x = [1 2 3]; x(2) = [];").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched_assign = false;
        let mut patched_mutation = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                match &mut stmt.kind {
                    MirStmtKind::Assign {
                        place: MirPlace::Index(_, indexing),
                        ..
                    } => {
                        indexing.result_context = IndexResultContext::AssignmentTarget;
                        patched_assign = true;
                    }
                    MirStmtKind::PlaceMutation(mutation) => {
                        if let MirPlace::Index(_, indexing) = &mut mutation.place {
                            indexing.result_context = IndexResultContext::AssignmentTarget;
                            patched_mutation = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        assert!(
            patched_assign,
            "expected indexed delete assign stmt in lowered MIR"
        );
        assert!(
            patched_mutation,
            "expected delete place mutation stmt in lowered MIR"
        );

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirDeleteAssignmentContextInvalid")
        );
    }

    #[test]
    fn compile_rejects_deletion_context_without_delete_with_identifier() {
        let ast = runmat_parser::parse("x = [1 2 3]; x(2) = 9;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let patched_assign = mutate_assignment_place(body, |place| {
            let MirPlace::Index(_, indexing) = place else {
                return false;
            };
            indexing.result_context = IndexResultContext::DeletionTarget;
            true
        });
        assert!(
            patched_assign,
            "expected indexed non-delete assign stmt in lowered MIR"
        );

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirDeletionContextWithoutDeleteInvalid")
        );
    }

    #[test]
    fn compile_rejects_delete_with_nonexisting_creation_policy_with_identifier() {
        let ast = runmat_parser::parse("x = [1 2 3]; x(2) = [];").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::PlaceMutation(mutation) = &mut stmt.kind {
                    if matches!(mutation.kind, runmat_hir::PlaceMutationKind::Delete) {
                        mutation.creation_policy = AssignmentCreationPolicy::CreateArrayByIndex;
                        patched = true;
                        break;
                    }
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected delete place mutation in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirDeleteAssignmentCreationPolicyInvalid")
        );
    }

    #[test]
    fn compile_rejects_invalid_read_index_context_with_identifier() {
        let ast = runmat_parser::parse("x = [1 2 3]; y = x(2);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign {
                    value: MirRvalue::Index { indexing, .. },
                    ..
                } = &mut stmt.kind
                {
                    indexing.result_context = IndexResultContext::AssignmentTarget;
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected indexed read assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirIndexContextInvalid")
        );
    }

    #[test]
    fn compile_rejects_unsupported_mir_unary_operator_with_identifier() {
        let ast = runmat_parser::parse("x = -1;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign {
                    value: MirRvalue::Unary(op, _),
                    ..
                } = &mut stmt.kind
                {
                    *op = OperatorKind::Add;
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected unary assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirOperatorUnsupported")
        );
    }

    #[test]
    fn compile_rejects_unsupported_mir_binary_operator_with_identifier() {
        let ast = runmat_parser::parse("x = 1 + 2;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign {
                    value: MirRvalue::Binary(_, op, _),
                    ..
                } = &mut stmt.kind
                {
                    *op = OperatorKind::Transpose;
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected binary assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirOperatorUnsupported")
        );
    }

    #[test]
    fn compile_emits_typed_parfor_instruction() {
        let source = "parfor (i = 1:10, 4); y = i; end";
        let ast = runmat_parser::parse(source).expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile parfor");
        assert!(bytecode.instructions.iter().any(|instruction| matches!(
            instruction,
            Instr::ExecuteParfor {
                has_maximum_workers: true,
                ..
            }
        )));
    }

    #[test]
    fn compile_emits_typed_spmd_instruction() {
        let source = "spmd (2, 8); y = 1; end";
        let ast = runmat_parser::parse(source).expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile SPMD");
        assert!(bytecode.instructions.iter().any(|instruction| matches!(
            instruction,
            Instr::ExecuteSpmd {
                header: crate::BytecodeSpmdHeader::Range,
                ..
            }
        )));
    }

    #[test]
    fn compile_emits_typed_distributed_instruction() {
        let ast = runmat_parser::parse("x = 1;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");
        let value = body
            .blocks
            .iter_mut()
            .flat_map(|block| block.statements.iter_mut())
            .find_map(|statement| match &mut statement.kind {
                MirStmtKind::Assign { value, .. } => Some(value),
                _ => None,
            })
            .expect("assignment rvalue");
        *value = MirRvalue::Distributed(runmat_mir::parallel::MirDistributedOp::Create {
            id: runmat_types::DistributedValueId {
                function: runmat_types::ProgramFunctionId(0),
                ordinal: 0,
            },
            owner: runmat_types::DistributedOwner::Region(runmat_types::ParallelRegionId(
                runmat_types::RegionId {
                    function: runmat_types::ProgramFunctionId(0),
                    ordinal: 0,
                },
            )),
            input: MirOperand::Constant(MirConstant::Number("1".into())),
            scheme: runmat_types::DistributionScheme::Replicated,
        });

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile distributed value");
        assert!(bytecode.instructions.iter().any(|instruction| matches!(
            instruction,
            Instr::Distributed(crate::BytecodeDistributedOp::Create {
                id: runmat_types::DistributedValueId {
                    function: runmat_types::ProgramFunctionId(0),
                    ordinal: 0,
                },
                owner: runmat_types::DistributedOwner::Region(_),
                scheme: runmat_types::DistributionScheme::Replicated,
            })
        )));
    }

    #[test]
    fn compile_rejects_unknown_mir_builtin_id_with_identifier() {
        let ast = runmat_parser::parse("x = sin(1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign {
                    value: MirRvalue::Call(call),
                    ..
                } = &mut stmt.kind
                {
                    call.callee = MirCallee::Static(CallableIdentity::Builtin(BuiltinId(
                        "__not_a_builtin".into(),
                    )));
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected call assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(err.identifier.as_deref(), Some("RunMat:MirBuiltinUnknown"));
    }

    #[test]
    fn compile_rejects_invalid_mir_number_literal_with_identifier() {
        let ast = runmat_parser::parse("x = 1;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign { value, .. } = &mut stmt.kind {
                    *value = MirRvalue::Use(MirOperand::Constant(MirConstant::Number(
                        "not_a_number".into(),
                    )));
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirNumberLiteralInvalid")
        );
    }

    #[test]
    fn compile_rejects_unknown_mir_constant_with_identifier() {
        let ast = runmat_parser::parse("x = pi;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign { value, .. } = &mut stmt.kind {
                    *value = MirRvalue::Use(MirOperand::Constant(MirConstant::Symbol(
                        runmat_hir::SymbolName("definitely_missing_constant".to_string()),
                    )));
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(err.identifier.as_deref(), Some("RunMat:MirConstantUnknown"));
    }

    #[test]
    fn compile_rejects_missing_mir_function_handle_runtime_name_with_identifier() {
        let ast = runmat_parser::parse("f = @sin;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign { value, .. } = &mut stmt.kind {
                    *value = MirRvalue::Use(MirOperand::FunctionHandle(
                        CallableIdentity::ExternalName(QualifiedName(vec![
                            SymbolName("pkg".to_string()),
                            SymbolName(String::new()),
                            SymbolName("broken".to_string()),
                        ])),
                    ));
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirFunctionHandleNameMissing")
        );
    }

    #[test]
    fn compile_rejects_single_segment_external_function_handle_name_with_identifier() {
        let ast = runmat_parser::parse("f = @sin;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign { value, .. } = &mut stmt.kind {
                    *value =
                        MirRvalue::Use(MirOperand::FunctionHandle(CallableIdentity::ExternalName(
                            QualifiedName(vec![SymbolName("pkg".to_string())]),
                        )));
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirFunctionHandleNameMissing")
        );
    }

    #[test]
    fn compile_rejects_empty_dynamic_function_handle_name_with_identifier() {
        let ast = runmat_parser::parse("f = @sin;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign { value, .. } = &mut stmt.kind {
                    *value = MirRvalue::Use(MirOperand::FunctionHandle(
                        CallableIdentity::DynamicName(SymbolName(String::new())),
                    ));
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirFunctionHandleNameMissing")
        );
    }

    #[test]
    fn compile_rejects_whitespace_dynamic_function_handle_name_with_identifier() {
        let ast = runmat_parser::parse("f = @sin;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign { value, .. } = &mut stmt.kind {
                    *value = MirRvalue::Use(MirOperand::FunctionHandle(
                        CallableIdentity::DynamicName(SymbolName("   ".to_string())),
                    ));
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirFunctionHandleNameMissing")
        );
    }

    #[test]
    fn compile_rejects_empty_builtin_function_handle_name_with_identifier() {
        let ast = runmat_parser::parse("f = @sin;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign { value, .. } = &mut stmt.kind {
                    *value = MirRvalue::Use(MirOperand::FunctionHandle(CallableIdentity::Builtin(
                        BuiltinId(String::new()),
                    )));
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirFunctionHandleNameMissing")
        );
    }

    #[test]
    fn compile_rejects_whitespace_builtin_function_handle_name_with_identifier() {
        let ast = runmat_parser::parse("f = @sin;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign { value, .. } = &mut stmt.kind {
                    *value = MirRvalue::Use(MirOperand::FunctionHandle(CallableIdentity::Builtin(
                        BuiltinId("   ".to_string()),
                    )));
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirFunctionHandleNameMissing")
        );
    }

    #[test]
    fn compile_lowers_method_function_handle_target_to_typed_instruction() {
        let ast = runmat_parser::parse("f = @sin;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign { value, .. } = &mut stmt.kind {
                    *value = MirRvalue::Use(MirOperand::FunctionHandle(CallableIdentity::Method(
                        MethodId("m".to_string()),
                    )));
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected assignment in lowered MIR");

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile should succeed");
        assert!(bytecode.instructions.iter().any(|instr| matches!(
            instr,
            Instr::CreateMethodFunctionHandle(name) if name == "m"
        )));
    }

    #[test]
    fn compile_lowers_struct_aggregate_literal_to_typed_instruction() {
        let ast = runmat_parser::parse("s = struct{a = 1, a = 2, b = 3};").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile should succeed");
        assert!(bytecode.instructions.iter().any(|instr| match instr {
            Instr::CreateStructLiteral(fields) => {
                fields.as_slice() == ["a".to_string(), "a".to_string(), "b".to_string()]
            }
            _ => false,
        }));
    }

    #[test]
    fn compile_lowers_object_aggregate_literal_to_typed_instruction() {
        let ast = runmat_parser::parse("p = ?Point{x = 1, y = 2};").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile should succeed");
        assert!(bytecode.instructions.iter().any(|instr| match instr {
            Instr::CreateObjectLiteral { class_name, fields } => {
                class_name.is(runmat_types::StaticClassIdentity::new("Point"))
                    && fields.as_slice() == ["x".to_string(), "y".to_string()]
            }
            _ => false,
        }));
    }

    #[test]
    fn compile_rejects_whitespace_method_function_handle_name_with_identifier() {
        let ast = runmat_parser::parse("f = @sin;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign { value, .. } = &mut stmt.kind {
                    *value = MirRvalue::Use(MirOperand::FunctionHandle(CallableIdentity::Method(
                        MethodId("   ".to_string()),
                    )));
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirFunctionHandleNameMissing")
        );
    }

    #[test]
    fn compile_rejects_empty_imported_module_function_handle_name_with_identifier() {
        let ast = runmat_parser::parse("f = @sin;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign { value, .. } = &mut stmt.kind {
                    *value = MirRvalue::Use(MirOperand::FunctionHandle(
                        CallableIdentity::Imported(DefPath {
                            package: PackageName("pkg".to_string()),
                            module: QualifiedName(vec![]),
                            item: vec![DefPathSegment::Function(SymbolName("target".to_string()))],
                        }),
                    ));
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirFunctionHandleNameMissing")
        );
    }

    #[test]
    fn compile_rejects_imported_function_handle_missing_item_with_identifier() {
        let ast = runmat_parser::parse("f = @sin;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign { value, .. } = &mut stmt.kind {
                    *value = MirRvalue::Use(MirOperand::FunctionHandle(
                        CallableIdentity::Imported(DefPath {
                            package: PackageName("pkg".to_string()),
                            module: QualifiedName(vec![
                                SymbolName("pkg".to_string()),
                                SymbolName("mod".to_string()),
                            ]),
                            item: vec![],
                        }),
                    ));
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirFunctionHandleNameMissing")
        );
    }

    #[test]
    fn compile_rejects_imported_function_handle_mismatched_item_with_identifier() {
        let ast = runmat_parser::parse("f = @sin;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign { value, .. } = &mut stmt.kind {
                    *value = MirRvalue::Use(MirOperand::FunctionHandle(
                        CallableIdentity::Imported(DefPath {
                            package: PackageName("pkg".to_string()),
                            module: QualifiedName(vec![
                                SymbolName("pkg".to_string()),
                                SymbolName("target".to_string()),
                            ]),
                            item: vec![DefPathSegment::Function(SymbolName(
                                "different".to_string(),
                            ))],
                        }),
                    ));
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirFunctionHandleNameMissing")
        );
    }

    #[test]
    fn compile_rejects_unsupported_mir_static_call_fallback_policy_with_identifier() {
        let ast = runmat_parser::parse("x = sin(1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign {
                    value: MirRvalue::Call(call),
                    ..
                } = &mut stmt.kind
                {
                    call.callee = MirCallee::Static(CallableIdentity::Method(MethodId("m".into())));
                    call.fallback_policy = CallableFallbackPolicy::ObjectDispatch;
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected call assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirCallFallbackPolicyUnsupported")
        );
    }

    #[test]
    fn compile_rejects_static_call_with_mismatched_imported_identity_name_shape() {
        let ast = runmat_parser::parse("x = sin(1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign {
                    value: MirRvalue::Call(call),
                    ..
                } = &mut stmt.kind
                {
                    call.callee = MirCallee::Static(CallableIdentity::Imported(DefPath {
                        package: PackageName("pkg".to_string()),
                        module: QualifiedName(vec![
                            SymbolName("pkg".to_string()),
                            SymbolName("target".to_string()),
                        ]),
                        item: vec![DefPathSegment::Function(SymbolName(
                            "different".to_string(),
                        ))],
                    }));
                    call.fallback_policy = CallableFallbackPolicy::RuntimeNameResolution;
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected call assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirCallTargetNameInvalid")
        );
    }

    #[test]
    fn compile_rejects_static_call_with_single_segment_external_identity() {
        let ast = runmat_parser::parse("x = sin(1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign {
                    value: MirRvalue::Call(call),
                    ..
                } = &mut stmt.kind
                {
                    call.callee =
                        MirCallee::Static(CallableIdentity::ExternalName(QualifiedName(vec![
                            SymbolName("sqrt".to_string()),
                        ])));
                    call.fallback_policy = CallableFallbackPolicy::ExternalBoundary;
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected call assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirCallTargetNameInvalid")
        );
    }

    #[test]
    fn compile_rejects_static_call_with_method_identity_name_shape() {
        let ast = runmat_parser::parse("x = sin(1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign {
                    value: MirRvalue::Call(call),
                    ..
                } = &mut stmt.kind
                {
                    call.callee = MirCallee::Static(CallableIdentity::Method(MethodId(
                        "remote_inc".to_string(),
                    )));
                    call.fallback_policy = CallableFallbackPolicy::RuntimeNameResolution;
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected call assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirCallTargetNameInvalid")
        );
    }

    #[test]
    fn compile_rejects_static_call_with_whitespace_dynamic_identity_name_shape() {
        let ast = runmat_parser::parse("x = sin(1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::Assign {
                    value: MirRvalue::Call(call),
                    ..
                } = &mut stmt.kind
                {
                    call.callee = MirCallee::Static(CallableIdentity::DynamicName(SymbolName(
                        "   ".to_string(),
                    )));
                    call.fallback_policy = CallableFallbackPolicy::RuntimeNameResolution;
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected call assignment in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirCallTargetNameInvalid")
        );
    }

    #[test]
    fn compile_rejects_multi_assign_static_call_with_invalid_name_shape() {
        let ast = runmat_parser::parse("[a, b] = max([1,2]);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::MultiAssign {
                    value: MirRvalue::Call(call),
                    ..
                } = &mut stmt.kind
                {
                    call.callee = MirCallee::Static(CallableIdentity::Imported(DefPath {
                        package: PackageName("pkg".to_string()),
                        module: QualifiedName(vec![
                            SymbolName("pkg".to_string()),
                            SymbolName("target".to_string()),
                        ]),
                        item: vec![DefPathSegment::Function(SymbolName(
                            "different".to_string(),
                        ))],
                    }));
                    call.fallback_policy = CallableFallbackPolicy::RuntimeNameResolution;
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected multi-assign call in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirCallTargetNameInvalid")
        );
    }

    #[test]
    fn compile_rejects_multi_assign_static_call_with_method_identity_name_shape() {
        let ast = runmat_parser::parse("[a, b] = max([1,2]);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::MultiAssign {
                    value: MirRvalue::Call(call),
                    ..
                } = &mut stmt.kind
                {
                    call.callee = MirCallee::Static(CallableIdentity::Method(MethodId(
                        "remote_pair".to_string(),
                    )));
                    call.fallback_policy = CallableFallbackPolicy::RuntimeNameResolution;
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected multi-assign call in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirCallTargetNameInvalid")
        );
    }

    #[test]
    fn compile_rejects_unsupported_mir_method_call_fallback_policy_with_identifier() {
        // `max(1);` is a statement call at nargout 0 (MATLAB R2026a,
        // https://www.mathworks.com/help/matlab/ref/nargout.html Tips) and
        // takes the statement route; an assigned call takes method lowering.
        let ast = runmat_parser::parse("y = max(1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        mutate_first_call(body, |call| {
            call.fallback_policy = CallableFallbackPolicy::ExternalBoundary;
        });

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirMethodFallbackPolicyUnsupported")
        );
    }

    #[test]
    fn compile_rejects_missing_mir_method_call_receiver_with_identifier() {
        let ast = runmat_parser::parse("y = max(1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");

        mutate_first_call(body, |call| call.args.clear());

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirMethodCallReceiverMissing")
        );
    }

    #[test]
    fn compile_rejects_invalid_mir_method_call_callee_with_identifier() {
        let ast = runmat_parser::parse("y = max(1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");
        mutate_first_call(body, |_| {});

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                let maybe_call = match &mut stmt.kind {
                    MirStmtKind::Assign {
                        value: MirRvalue::Call(call),
                        ..
                    }
                    | MirStmtKind::Expr(MirRvalue::Call(call)) => Some(call),
                    _ => None,
                };
                if let Some(call) = maybe_call {
                    if matches!(
                        call.syntax,
                        runmat_hir::CallSyntax::Method | runmat_hir::CallSyntax::DottedInvoke
                    ) {
                        call.callee = MirCallee::Dynamic(MirOperand::Constant(
                            MirConstant::Number("1".into()),
                        ));
                        patched = true;
                        break;
                    }
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected method call in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirMethodCallCalleeInvalid")
        );
    }

    #[test]
    fn compile_rejects_imported_mir_method_call_callee_with_identifier() {
        let ast = runmat_parser::parse("y = max(1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");
        mutate_first_call(body, |_| {});

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                let maybe_call = match &mut stmt.kind {
                    MirStmtKind::Assign {
                        value: MirRvalue::Call(call),
                        ..
                    }
                    | MirStmtKind::Expr(MirRvalue::Call(call)) => Some(call),
                    _ => None,
                };
                if let Some(call) = maybe_call {
                    if matches!(
                        call.syntax,
                        runmat_hir::CallSyntax::Method | runmat_hir::CallSyntax::DottedInvoke
                    ) {
                        call.callee = MirCallee::Static(CallableIdentity::Imported(DefPath {
                            package: PackageName("pkg".into()),
                            module: QualifiedName(vec![
                                SymbolName("pkg".into()),
                                SymbolName("method".into()),
                            ]),
                            item: vec![DefPathSegment::Function(SymbolName("method".into()))],
                        }));
                        patched = true;
                        break;
                    }
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected method call in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirMethodCallCalleeInvalid")
        );
    }

    #[test]
    fn compile_rejects_invalid_mir_multi_assign_method_call_callee_with_identifier() {
        let ast = runmat_parser::parse("[a, b] = max(1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");
        mutate_first_call(body, |_| {});

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::MultiAssign {
                    value: MirRvalue::Call(call),
                    ..
                } = &mut stmt.kind
                {
                    if matches!(
                        call.syntax,
                        runmat_hir::CallSyntax::Method | runmat_hir::CallSyntax::DottedInvoke
                    ) {
                        call.callee = MirCallee::Dynamic(MirOperand::Constant(
                            MirConstant::Number("1".into()),
                        ));
                        patched = true;
                        break;
                    }
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected multi-assign method call in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirMethodCallCalleeInvalid")
        );
    }

    #[test]
    fn compile_rejects_imported_mir_multi_assign_method_call_callee_with_identifier() {
        let ast = runmat_parser::parse("[a, b] = max(1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");
        mutate_first_call(body, |_| {});

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                if let MirStmtKind::MultiAssign {
                    value: MirRvalue::Call(call),
                    ..
                } = &mut stmt.kind
                {
                    if matches!(
                        call.syntax,
                        runmat_hir::CallSyntax::Method | runmat_hir::CallSyntax::DottedInvoke
                    ) {
                        call.callee = MirCallee::Static(CallableIdentity::Imported(DefPath {
                            package: PackageName("pkg".into()),
                            module: QualifiedName(vec![
                                SymbolName("pkg".into()),
                                SymbolName("method".into()),
                            ]),
                            item: vec![DefPathSegment::Function(SymbolName("method".into()))],
                        }));
                        patched = true;
                        break;
                    }
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected multi-assign method call in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirMethodCallCalleeInvalid")
        );
    }

    #[test]
    fn compile_rejects_multisegment_external_mir_method_call_callee_with_identifier() {
        let ast = runmat_parser::parse("y = max(1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");
        mutate_first_call(body, |_| {});

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                let maybe_call = match &mut stmt.kind {
                    MirStmtKind::Assign {
                        value: MirRvalue::Call(call),
                        ..
                    }
                    | MirStmtKind::Expr(MirRvalue::Call(call)) => Some(call),
                    _ => None,
                };
                if let Some(call) = maybe_call {
                    if matches!(
                        call.syntax,
                        runmat_hir::CallSyntax::Method | runmat_hir::CallSyntax::DottedInvoke
                    ) {
                        call.callee =
                            MirCallee::Static(CallableIdentity::ExternalName(QualifiedName(vec![
                                SymbolName("pkg".into()),
                                SymbolName("method".into()),
                            ])));
                        patched = true;
                        break;
                    }
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected method call in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirMethodCallCalleeInvalid")
        );
    }

    #[test]
    fn compile_rejects_empty_method_name_mir_method_call_callee_with_identifier() {
        let ast = runmat_parser::parse("y = max(1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");
        mutate_first_call(body, |_| {});

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                let maybe_call = match &mut stmt.kind {
                    MirStmtKind::Assign {
                        value: MirRvalue::Call(call),
                        ..
                    }
                    | MirStmtKind::Expr(MirRvalue::Call(call)) => Some(call),
                    _ => None,
                };
                if let Some(call) = maybe_call {
                    if matches!(
                        call.syntax,
                        runmat_hir::CallSyntax::Method | runmat_hir::CallSyntax::DottedInvoke
                    ) {
                        call.callee =
                            MirCallee::Static(CallableIdentity::Method(MethodId(String::new())));
                        patched = true;
                        break;
                    }
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected method call in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirMethodCallCalleeInvalid")
        );
    }

    #[test]
    fn compile_rejects_whitespace_method_name_mir_method_call_callee_with_identifier() {
        let ast = runmat_parser::parse("y = max(1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");
        mutate_first_call(body, |_| {});

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                let maybe_call = match &mut stmt.kind {
                    MirStmtKind::Assign {
                        value: MirRvalue::Call(call),
                        ..
                    }
                    | MirStmtKind::Expr(MirRvalue::Call(call)) => Some(call),
                    _ => None,
                };
                if let Some(call) = maybe_call {
                    if matches!(
                        call.syntax,
                        runmat_hir::CallSyntax::Method | runmat_hir::CallSyntax::DottedInvoke
                    ) {
                        call.callee = MirCallee::Static(CallableIdentity::Method(MethodId(
                            "   ".to_string(),
                        )));
                        patched = true;
                        break;
                    }
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected method call in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirMethodCallCalleeInvalid")
        );
    }

    #[test]
    fn compile_rejects_whitespace_single_segment_external_mir_method_call_callee_with_identifier() {
        let ast = runmat_parser::parse("y = max(1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");
        mutate_first_call(body, |_| {});

        let mut patched = false;
        for block in &mut body.blocks {
            for stmt in &mut block.statements {
                let maybe_call = match &mut stmt.kind {
                    MirStmtKind::Assign {
                        value: MirRvalue::Call(call),
                        ..
                    }
                    | MirStmtKind::Expr(MirRvalue::Call(call)) => Some(call),
                    _ => None,
                };
                if let Some(call) = maybe_call {
                    if matches!(
                        call.syntax,
                        runmat_hir::CallSyntax::Method | runmat_hir::CallSyntax::DottedInvoke
                    ) {
                        call.callee =
                            MirCallee::Static(CallableIdentity::ExternalName(QualifiedName(vec![
                                SymbolName("   ".into()),
                            ])));
                        patched = true;
                        break;
                    }
                }
            }
            if patched {
                break;
            }
        }
        assert!(patched, "expected method call in lowered MIR");

        let err = compile(&hir.assembly, &mir, entrypoint).expect_err("compile should fail");
        assert_eq!(
            err.identifier.as_deref(),
            Some("RunMat:MirMethodCallCalleeInvalid")
        );
    }

    #[test]
    fn compile_lowers_statement_semantic_call_to_zero_outputs() {
        let ast =
            runmat_parser::parse("function y = f(x); y = nargout(); end; f(10);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");

        // A named statement call runs at nargout = 0 on the automatic
        // statement route; the callee's first output, when it assigns one,
        // becomes ans.
        assert!(bytecode.instructions.iter().any(|instr| matches!(
            instr,
            Instr::CallAutomaticStatement {
                identity: runmat_types::CallableIdentity::BoundFunction(_),
                requested_outputs: 0,
                ..
            }
        )));
    }

    #[test]
    fn compile_lowers_method_calls_with_explicit_object_dispatch_policy() {
        let ast = runmat_parser::parse("obj = 1; obj.method(1);").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        assert!(bytecode.instructions.iter().any(|instruction| matches!(
            instruction,
            Instr::ReadSubscriptPath { steps, .. }
                if matches!(
                    steps.as_slice(),
                    [crate::bytecode::BytecodeSubscriptStep::DottedInvoke {
                        member,
                        arguments,
                        ..
                    }] if member.0 == "method"
                        && arguments
                            == &[crate::bytecode::BytecodeDottedInvokeArgument::Call(
                                runmat_runtime::call::arguments::ArgumentSpec::Single,
                            )]
                )
        )));
    }

    #[test]
    fn compile_rejects_malformed_typed_dotted_invoke_chains() {
        type MalformedChainCase = (&'static str, fn(&mut MirSubscriptChain), &'static str);

        fn empty(chain: &mut MirSubscriptChain) {
            chain.steps.clear();
        }
        fn uncaptured_sequence(chain: &mut MirSubscriptChain) {
            let MirSubscriptStep::DottedInvoke { arguments, .. } = &mut chain.steps[0] else {
                panic!("expected dotted invocation step");
            };
            let runmat_mir::MirDottedInvokeArgument::Call(region) = &mut arguments[0] else {
                panic!("expected call argument region");
            };
            region.argument =
                runmat_mir::MirCallArg::CapturedSequence(runmat_mir::MirSequenceLocalId(999));
        }

        let cases: &[MalformedChainCase] = &[
            ("empty", empty, "RunMat:MirSubscriptChainInvalid"),
            (
                "uncaptured sequence",
                uncaptured_sequence,
                "RunMat:MirSubscriptChainInvalid",
            ),
        ];

        for (label, mutation, expected_identifier) in cases {
            let ast = runmat_parser::parse("obj = 1; obj.method(1);").expect("parse");
            let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
            let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
            let entrypoint = hir.assembly.entrypoints[0].id;
            let function = hir.assembly.entrypoints[0].target;
            assert!(
                mutate_first_subscript_chain(
                    mir.bodies.get_mut(&function).expect("entry body"),
                    *mutation,
                ),
                "expected typed dotted invocation for {label}"
            );
            let error = match compile(&hir.assembly, &mir, entrypoint) {
                Err(error) => error,
                Ok(_) => panic!("{label} chain should fail compilation"),
            };
            assert_eq!(
                error.identifier.as_deref(),
                Some(*expected_identifier),
                "unexpected identifier for {label}"
            );
        }
    }

    #[test]
    fn compile_interprets_simple_indexed_assignment() {
        let ast = runmat_parser::parse("x = [1 2; 3 4]; x(1, 2) = 9;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let x_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "x")
            .expect("x export");

        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::StoreIndex(2))));
        assert!(!bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::StoreSlice(2, 2, 0, 0))));

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        let Value::Tensor(tensor) = &vars[x_export.slot.0] else {
            panic!("expected tensor");
        };
        assert_eq!(tensor.shape(), vec![2, 2]);
        assert_eq!(tensor.materialize_f64(), vec![1.0, 3.0, 9.0, 4.0]);
    }

    #[test]
    fn compile_interprets_simple_slice_assignment() {
        let ast = runmat_parser::parse("x = [1 2; 3 4]; x(:, 2) = [9; 8];").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let x_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "x")
            .expect("x export");

        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::StoreSlice(2, 1, 1, 0))));

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        let Value::Tensor(tensor) = &vars[x_export.slot.0] else {
            panic!("expected tensor");
        };
        assert_eq!(tensor.shape(), vec![2, 2]);
        assert_eq!(tensor.materialize_f64(), vec![1.0, 3.0, 9.0, 8.0]);
    }

    #[test]
    fn compile_interprets_simple_cell_indexing() {
        let ast = runmat_parser::parse("c = {1, 2}; x = c{2};").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let x_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "x")
            .expect("x export");

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[x_export.slot.0], Value::Num(2.0));
    }

    #[test]
    fn compile_preserves_dotted_invoke_origin_and_executes_before_following_member() {
        let ast = runmat_parser::parse("obj = 1; y = obj.method(2).field;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let bytecode =
            compile(&hir.assembly, &mir, hir.assembly.entrypoints[0].id).expect("compile");
        let paths = bytecode
            .instructions
            .iter()
            .filter_map(|instruction| match instruction {
                Instr::ReadSubscriptPath {
                    steps, selection, ..
                } => Some((steps, selection)),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(paths.len(), 2);
        assert_eq!(*paths[0].1, runmat_types::SequenceUse::RequireSingle);
        assert_eq!(*paths[1].1, runmat_types::SequenceUse::RequireSingle);
        assert!(matches!(
            paths[0].0.as_slice(),
                [crate::bytecode::BytecodeSubscriptStep::DottedInvoke { member, arguments, .. }]
                    if member.0 == "method"
                        && arguments == &[crate::bytecode::BytecodeDottedInvokeArgument::Call(
                            runmat_runtime::call::arguments::ArgumentSpec::Single,
                        )]
        ));
        assert!(matches!(paths[1].0.as_slice(),
            [crate::bytecode::BytecodeSubscriptStep::Member(field)] if field.0 == "field"));
    }

    #[test]
    fn contextual_end_consumes_prepared_prefix_before_final_path() {
        let ast = runmat_parser::parse("obj = 1; y = obj.field{end}.next;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let bytecode =
            compile(&hir.assembly, &mir, hir.assembly.entrypoints[0].id).expect("compile");
        let prefix = bytecode.instructions.iter().find_map(|instruction| {
            if let Instr::BeginSubscriptEndReceiver { prefix } = instruction {
                Some(prefix)
            } else {
                None
            }
        });
        assert!(matches!(
            prefix.map(Vec::as_slice),
            Some([crate::bytecode::BytecodeSubscriptStep::Member(member)])
                if member.0 == "field"
        ));
        let final_steps = bytecode.instructions.iter().find_map(|instruction| {
            if let Instr::ReadSubscriptPath { steps, .. } = instruction {
                Some(steps)
            } else {
                None
            }
        });
        assert!(matches!(
            final_steps.map(Vec::as_slice),
            Some([
                crate::bytecode::BytecodeSubscriptStep::Braces { .. },
                crate::bytecode::BytecodeSubscriptStep::Member(member),
            ]) if member.0 == "next"
        ));
    }

    #[test]
    fn compile_interprets_simple_cell_indexed_assignment() {
        let ast = runmat_parser::parse("c = {1, 2}; c{2} = 9; x = c{2};").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let x_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "x")
            .expect("x export");

        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::StoreIndexCell { num_indices: 1, .. })));

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[x_export.slot.0], Value::Num(9.0));
    }

    #[test]
    fn variadic_scalar_cell_rhs_does_not_use_sequence_register() {
        let ast = runmat_parser::parse(
            "function [fixed, varargout] = nativeVariadicAbi(x, varargin)\n\
             fixed = nargin;\n\
             varargout{1} = x;\n\
             varargout{2} = varargin{1};\n\
             end\n",
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let function_id = hir
            .assembly
            .functions
            .iter()
            .find(|function| function.name.0 == "nativeVariadicAbi")
            .map(|function| function.id)
            .expect("variadic semantic function");
        let registry = super::compile_semantic_function_registry(&hir.assembly, &mir)
            .expect("compile semantic functions");
        let function = registry
            .get(&function_id)
            .expect("compiled variadic semantic function");
        assert!(function
            .instructions
            .iter()
            .any(|instruction| matches!(instruction,
                Instr::ReadSubscriptPath {
                    steps,
                    selection: runmat_types::SequenceUse::RequireSingle,
                    context: runmat_types::ObjectIndexingContext::Expression,
                    to_sequence_register: false,
                } if matches!(steps.as_slice(),
                    [crate::bytecode::BytecodeSubscriptStep::Braces { .. }]))));
        assert!(!function
            .instructions
            .iter()
            .any(|instruction| matches!(instruction, Instr::IndexCellList { .. })));
        assert!(!function.instructions.iter().any(|instruction| matches!(
            instruction,
            Instr::ReadSubscriptPath {
                to_sequence_register: true,
                ..
            }
        )));
    }

    #[test]
    fn prepared_cell_destination_consumes_cell_sequence_immediately() {
        let ast =
            runmat_parser::parse("dst = {0, 0}; src = {1, 2}; [dst{:}] = src{:};").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function_id = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get(&function_id).expect("entrypoint MIR body");
        assert!(body
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| matches!(
                &statement.kind,
                MirStmtKind::MultiAssign { targets, value }
                    if targets.targets.iter().any(|target| matches!(
                        target,
                        MirOutputTarget::Sequence(
                            runmat_mir::MirSequenceTarget::CellContents { .. }
                        )
                    )) && matches!(
                        value,
                        MirRvalue::Index { indexing, .. }
                            if indexing.kind == runmat_hir::IndexKind::Brace
                                && indexing.result_context
                                    == IndexResultContext::ReadCommaList
                    )
            )));

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let cell_sequence_producers = bytecode
            .instructions
            .iter()
            .enumerate()
            .filter_map(|(pc, instruction)| {
                matches!(instruction, Instr::IndexCellList { .. }).then_some(pc)
            })
            .collect::<Vec<_>>();
        assert_eq!(cell_sequence_producers.len(), 1);
        for producer in cell_sequence_producers {
            assert!(matches!(
                bytecode.instructions.get(producer + 1),
                Some(Instr::CommitPreparedOutputTargets { .. })
            ));
        }
    }

    #[test]
    fn scalar_cell_contents_read_uses_validated_single_value_subscript_path() {
        let ast = runmat_parser::parse("c = {7,8}; x = c{:};").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile scalar cell read");

        assert!(bytecode.instructions.iter().any(|instruction| matches!(
            instruction,
            Instr::ReadSubscriptPath {
                steps,
                selection: runmat_types::SequenceUse::SelectPrefix { count: 1 },
                context: runmat_types::ObjectIndexingContext::Expression,
                to_sequence_register: false,
            } if matches!(steps.as_slice(),
                [crate::bytecode::BytecodeSubscriptStep::Braces { selectors }]
                    if selectors == &[crate::bytecode::BytecodeSubscriptSelector::Colon])
        )));
        assert!(!bytecode
            .instructions
            .iter()
            .any(|instruction| matches!(instruction, Instr::IndexCell { .. })));
        let x_export = bytecode.layout.as_ref().unwrap().entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "x")
            .expect("x export");
        let vars = block_on(crate::interpret(&bytecode)).expect("single cell value");
        assert_eq!(vars[x_export.slot.0], Value::Num(7.0));
    }

    #[test]
    fn scalar_cell_contents_read_rejects_mutated_plan_and_expansion_marker() {
        for (mutate, expected) in [
            (0, "RunMat:MirCellIndexPlanInvalid"),
            (1, "RunMat:MirCellExpandPlanInvalid"),
        ] {
            let ast = runmat_parser::parse("c = {7}; x = c{:};").expect("parse");
            let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
            let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
            let entrypoint = hir.assembly.entrypoints[0].id;
            let body = mir
                .bodies
                .get_mut(&hir.assembly.entrypoints[0].target)
                .unwrap();
            let indexing = body
                .blocks
                .iter_mut()
                .flat_map(|block| &mut block.statements)
                .find_map(|statement| match &mut statement.kind {
                    MirStmtKind::MultiAssign {
                        value: MirRvalue::Index { indexing, .. },
                        ..
                    } if indexing.kind == runmat_hir::IndexKind::Brace
                        && indexing.result_context == IndexResultContext::ReadCommaList =>
                    {
                        Some(indexing)
                    }
                    _ => None,
                })
                .expect("scalar brace read in MIR");
            if mutate == 0 {
                indexing.plan = MirIndexPlan::Scalar;
            } else {
                indexing.cell_expand_all = false;
            }
            let error = compile(&hir.assembly, &mir, entrypoint)
                .expect_err("mutated scalar brace read must fail validation");
            assert_eq!(error.identifier.as_deref(), Some(expected));
        }
    }

    #[test]
    fn compile_uses_contextual_cell_end_selector_for_reads() {
        let ast = runmat_parser::parse("c = {1, 2, 3}; x = c{end};").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let x_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "x")
            .expect("x export");

        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::LoadSubscriptEnd { component: 0, .. })));
        assert!(bytecode.instructions.iter().any(|instruction| matches!(
            instruction,
            Instr::ReadSubscriptPath { steps, .. }
                if matches!(
                    steps.as_slice(),
                    [crate::bytecode::BytecodeSubscriptStep::Braces { selectors }]
                        if selectors == &[crate::bytecode::BytecodeSubscriptSelector::Value]
                )
        )));

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[x_export.slot.0], Value::Num(3.0));
    }

    #[test]
    fn compile_uses_contextual_cell_end_selector_for_stores() {
        let ast = runmat_parser::parse("c = {1, 2, 3}; c{end} = 9; x = c{3};").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let x_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "x")
            .expect("x export");

        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::LoadContextualIndexEnd { component: 0 })));
        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::StoreIndexCell { num_indices: 1 })));

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[x_export.slot.0], Value::Num(9.0));
    }

    #[test]
    fn compile_uses_contextual_cell_end_offset_in_semantic_function_reads() {
        let ast = runmat_parser::parse(
            "function y = tail_cell(c); y = c{end-1}; end; c = {1, 2, 3}; x = tail_cell(c);",
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let function_id = bytecode
            .function_registry
            .resolve_name("tail_cell")
            .expect("tail_cell semantic function id");
        let function = bytecode
            .function_registry
            .get(function_id)
            .expect("tail_cell semantic bytecode");
        assert!(function
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::LoadSubscriptEnd { component: 0, .. })));

        let layout = bytecode.layout.as_ref().expect("layout");
        let x_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "x")
            .expect("x export");
        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[x_export.slot.0], Value::Num(2.0));
    }

    #[test]
    fn compile_uses_contextual_cell_end_offset_in_semantic_function_stores() {
        let ast = runmat_parser::parse(
            "function y = patch_cell(c, v); c{end-1} = v; y = c{2}; end; c = {1, 2, 3}; x = patch_cell(c, 9);",
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let function_id = bytecode
            .function_registry
            .resolve_name("patch_cell")
            .expect("patch_cell semantic function id");
        let function = bytecode
            .function_registry
            .get(function_id)
            .expect("patch_cell semantic bytecode");
        assert!(function
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::LoadContextualIndexEnd { component: 0 })));

        let layout = bytecode.layout.as_ref().expect("layout");
        let x_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "x")
            .expect("x export");
        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[x_export.slot.0], Value::Num(9.0));
    }

    #[test]
    fn compile_supports_general_cell_end_expression_reads() {
        let ast = runmat_parser::parse("c = {10, 20, 30, 40}; x = c{end/2};").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::LoadSubscriptEnd { component: 0, .. })));
        let layout = bytecode.layout.as_ref().expect("layout");
        let x_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "x")
            .expect("x export");
        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[x_export.slot.0], Value::Num(20.0));
    }

    #[test]
    fn compile_rejects_fractional_cell_end_expression_read_index() {
        let ast = runmat_parser::parse("c = {10, 20, 30, 40, 50}; x = c{end/2};").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let err = block_on(crate::interpret(&bytecode))
            .expect_err("fractional cell end expression selector should fail");
        assert_eq!(err.identifier(), Some("RunMat:CellIndexType"));
        assert!(err.to_string().contains("Unsupported cell index type"));
    }

    #[test]
    fn compile_supports_general_cell_end_expression_stores() {
        let ast = runmat_parser::parse("c = {1, 2, 3, 4}; c{floor(end/2)} = 9; x = c{2};")
            .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::LoadContextualIndexEnd { component: 0 })));
        let layout = bytecode.layout.as_ref().expect("layout");
        let x_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "x")
            .expect("x export");
        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[x_export.slot.0], Value::Num(9.0));
    }

    #[test]
    fn compile_supports_cell_brace_end_plus_one_growth_for_vectors() {
        let ast = runmat_parser::parse("c = {1, 2}; c{end+1} = 9; x = c{3};").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::LoadContextualIndexEnd { component: 0 })));
        let layout = bytecode.layout.as_ref().expect("layout");
        let x_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "x")
            .expect("x export");
        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[x_export.slot.0], Value::Num(9.0));
    }

    #[test]
    fn compile_supports_cell_brace_linear_gap_growth_for_vectors() {
        let ast = runmat_parser::parse(
            "c = {1, 2}; c{5} = 9; a = isempty(c{3}); b = isempty(c{4}); x = c{5};",
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let c_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "c")
            .expect("c export");
        let a_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "a")
            .expect("a export");
        let b_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "b")
            .expect("b export");
        let x_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "x")
            .expect("x export");
        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[a_export.slot.0], Value::Bool(true));
        assert_eq!(vars[b_export.slot.0], Value::Bool(true));
        assert_eq!(vars[x_export.slot.0], Value::Num(9.0));
        match &vars[c_export.slot.0] {
            Value::Cell(ca) => {
                assert_eq!(ca.rows, 1);
                assert_eq!(ca.cols, 5);
            }
            other => panic!("expected cell export, got {other:?}"),
        }
    }

    #[test]
    fn compile_supports_cell_brace_linear_end_plus_k_growth_for_vectors() {
        let ast = runmat_parser::parse("c = {1, 2}; c{end+3} = 9; a = isempty(c{3}); x = c{5};")
            .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::LoadContextualIndexEnd { component: 0 })));
        let layout = bytecode.layout.as_ref().expect("layout");
        let a_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "a")
            .expect("a export");
        let x_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "x")
            .expect("x export");
        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[a_export.slot.0], Value::Bool(true));
        assert_eq!(vars[x_export.slot.0], Value::Num(9.0));
    }

    #[test]
    fn compile_linear_cell_growth_from_5_by_0_normalizes_to_row_vector() {
        let ast = runmat_parser::parse("c = cell(5,0); c{3} = 2; v = c{3};").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let c_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "c")
            .expect("c export");
        let v_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "v")
            .expect("v export");
        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[v_export.slot.0], Value::Num(2.0));
        match &vars[c_export.slot.0] {
            Value::Cell(ca) => {
                assert_eq!(ca.rows, 1);
                assert_eq!(ca.cols, 3);
            }
            other => panic!("expected cell export, got {other:?}"),
        }
    }

    #[test]
    fn compile_linear_cell_growth_from_0_by_5_normalizes_to_row_vector() {
        let ast = runmat_parser::parse("c = cell(0,5); c{3} = 2; v = c{3};").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let c_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "c")
            .expect("c export");
        let v_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "v")
            .expect("v export");
        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[v_export.slot.0], Value::Num(2.0));
        match &vars[c_export.slot.0] {
            Value::Cell(ca) => {
                assert_eq!(ca.rows, 1);
                assert_eq!(ca.cols, 3);
            }
            other => panic!("expected cell export, got {other:?}"),
        }
    }

    #[test]
    fn compile_rejects_cell_brace_end_plus_one_growth_for_matrix_linear_assignment() {
        let ast = runmat_parser::parse("c = {1, 2; 3, 4}; c{end+1} = 9;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let err = block_on(crate::interpret(&bytecode))
            .expect_err("matrix linear brace end+1 growth should be rejected");
        assert_eq!(err.identifier(), Some("RunMat:UnsupportedCellGrowth"));
    }

    #[test]
    fn compile_supports_cell_brace_subscript_growth_with_empty_fillers() {
        let ast =
            runmat_parser::parse("c = {1, 2; 3, 4}; c{3,3} = 9; a = c{3,3}; b = isempty(c{2,3});")
                .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let c_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "c")
            .expect("c export");
        let a_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "a")
            .expect("a export");
        let b_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "b")
            .expect("b export");
        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");

        assert_eq!(vars[a_export.slot.0], Value::Num(9.0));
        assert_eq!(vars[b_export.slot.0], Value::Bool(true));
        match &vars[c_export.slot.0] {
            Value::Cell(ca) => {
                assert_eq!(ca.rows, 3);
                assert_eq!(ca.cols, 3);
            }
            other => panic!("expected cell export, got {other:?}"),
        }
    }

    #[test]
    fn compile_supports_cell_brace_end_plus_one_subscript_growth() {
        let ast =
            runmat_parser::parse("c = {1, 2; 3, 4}; c{end,end+1} = 8; x = c{2,3};").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        assert!(
            bytecode
                .instructions
                .iter()
                .filter(|instr| matches!(instr, Instr::LoadContextualIndexEnd { .. }))
                .count()
                >= 2
        );
        let layout = bytecode.layout.as_ref().expect("layout");
        let x_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "x")
            .expect("x export");
        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[x_export.slot.0], Value::Num(8.0));
    }

    #[test]
    fn compile_supports_mixed_cell_colon_expansion() {
        let ast = runmat_parser::parse("c = {1,2;3,4}; [a,b] = c{:,2}; z = a + b;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let z_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "z")
            .expect("z export");

        assert!(bytecode.instructions.iter().any(|instr| matches!(
            instr,
            Instr::IndexCellExpand {
                num_indices,
                out_count,
                ..
            } if *num_indices == 2 && *out_count == 2
        )));

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[z_export.slot.0], Value::Num(6.0));
    }

    #[test]
    fn compile_3d_slice_roundtrip_uses_contextual_slice_paths() {
        let ast = runmat_parser::parse(
            r#"
            A = reshape([1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24], 3, 4, 2);
            S = A(1:2, 2:3, end);
            A(1:2, 2:3, end) = S;
        "#,
        )
        .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::IndexSlice(3, _, _, _))));
        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::StoreSlice(3, _, _, _))));
        assert!(
            bytecode
                .instructions
                .iter()
                .filter(|instr| matches!(instr, Instr::LoadContextualIndexEnd { component: 2 }))
                .count()
                >= 2
        );

        let run = block_on(crate::interpret(&bytecode));
        assert!(
            run.is_ok(),
            "roundtrip script should interpret successfully: {run:?}"
        );
    }

    #[test]
    fn interpreter_range_loop_binds_colon_elements_bit_for_bit() {
        let ranges = [
            (0.0, 0.1, 1.0),
            (1.0, -0.3, -2.0),
            (-1.5, 0.25, 1.5),
            (0.1, 0.1, 0.9),
            (0.0, 1.0 / 3.0, 2.0),
            (1e15, 0.7, 1e15 + 10.0),
            (-0.0, 1.0, 2.0),
            (3.0, -1.0, 3.0),
            (5.0, 1.0, 1.0),
            (1.0, 0.0, 3.0),
        ];
        for (start, step, stop) in ranges {
            let range = format!("{start:?}:{step:?}:{stop:?}");
            let source = format!(
                "seen = []; last = -1; for k = {range}, seen(end + 1) = k; last = k; end; expected = {range};"
            );
            let ast = runmat_parser::parse(&source).expect("parse");
            let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
            let mir = lower_assembly(&hir.assembly).expect("lower MIR");
            let entrypoint = hir.assembly.entrypoints[0].id;
            let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
            assert!(bytecode
                .instructions
                .iter()
                .any(|instr| matches!(instr, Instr::NextRangeLoop { .. })));
            let layout = bytecode.layout.as_ref().expect("layout");
            let slot = |name: &str| {
                layout.entrypoints[&entrypoint]
                    .exports
                    .iter()
                    .find(|export| export.name == name)
                    .unwrap_or_else(|| panic!("{name} export"))
                    .slot
                    .0
            };
            let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
            let bits = |value: &Value| -> Vec<u64> {
                match value {
                    Value::Num(number) => vec![number.to_bits()],
                    Value::Tensor(tensor) => tensor
                        .materialize_f64()
                        .iter()
                        .map(|x| x.to_bits())
                        .collect(),
                    other => panic!("{range}: unexpected {other:?}"),
                }
            };
            let seen = bits(&vars[slot("seen")]);
            let expected = bits(&vars[slot("expected")]);
            assert_eq!(seen, expected, "{range}");
            match expected.last() {
                Some(last) => assert_eq!(bits(&vars[slot("last")]), vec![*last], "{range}"),
                None => assert_eq!(vars[slot("last")], Value::Num(-1.0), "{range}"),
            }
        }
    }

    #[test]
    fn compile_interprets_basic_if_statement() {
        let ast = runmat_parser::parse("if 1; x = 2; else; x = 3; end").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let x_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "x")
            .expect("x export");

        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::JumpIfFalse(_))));

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[x_export.slot.0], Value::Num(2.0));
    }

    #[test]
    fn compile_interprets_basic_switch_statement() {
        let ast =
            runmat_parser::parse("switch 2; case 1; x = 1; case 2; x = 2; otherwise; x = 3; end")
                .expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let x_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "x")
            .expect("x export");

        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::CallBuiltinMulti(name, 2, 1)
                if name == runmat_runtime::builtins::introspection::switch_case_matches::SWITCH_CASE_MATCHES_BUILTIN_NAME)));

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[x_export.slot.0], Value::Num(2.0));
    }

    #[test]
    fn switch_on_text_uses_strcmp_and_cell_cases_match_any_element() {
        let source = "s = 'abc'; x = 0;\n\
            switch s\n case 'x'\n x = 1;\n case 'abcd'\n x = 2;\n case {'yy', 'abc'}\n x = 3;\n otherwise\n x = 4;\n end\n\
            y = 0; switch 'zz'\n case {'a', 'zzz'}\n y = 1;\n otherwise\n y = 2;\n end\n\
            z = 0; switch 3\n case [1 2 3]\n z = 1;\n case {1, 3}\n z = 2;\n end";
        let ast = runmat_parser::parse(source).expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let layout = bytecode.layout.as_ref().expect("layout");
        let slot = |name: &str| {
            layout.entrypoints[&entrypoint]
                .exports
                .iter()
                .find(|export| export.name == name)
                .expect("export")
                .slot
                .0
        };
        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[slot("x")], Value::Num(3.0));
        assert_eq!(vars[slot("y")], Value::Num(2.0));
        assert_eq!(vars[slot("z")], Value::Num(2.0));
    }

    #[test]
    fn compile_lowers_unreachable_terminator() {
        let ast = runmat_parser::parse("x = 1;").expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mut mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let function = hir.assembly.entrypoints[0].target;
        let body = mir.bodies.get_mut(&function).expect("entry body");
        body.blocks.last_mut().expect("entry block").terminator.kind =
            MirTerminatorKind::Unreachable;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");

        assert!(bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::Return)));
    }

    #[test]
    fn compile_external_semantic_function_handle_keeps_identity() {
        let helper_ast =
            runmat_parser::parse("function y = remote_inc(x); y = x + 1; end; helper_marker = 0;")
                .expect("parse helper definition");
        let helper_hir = lower(&helper_ast, &LoweringContext::empty()).expect("lower helper HIR");
        let helper_mir = lower_assembly(&helper_hir.assembly).expect("lower helper MIR");
        let helper_entrypoint = helper_hir.assembly.entrypoints[0].id;
        let helper_bytecode = compile(&helper_hir.assembly, &helper_mir, helper_entrypoint)
            .expect("compile helper definition");
        let helper_function = helper_bytecode
            .function_registry
            .resolve_name("remote_inc")
            .expect("compiled helper identity");
        let helper_body = helper_bytecode
            .function_registry
            .get_current(helper_function)
            .expect("compiled helper body")
            .clone();
        let helper_owner = Arc::clone(&helper_body.definition_owner);

        let ast = runmat_parser::parse("h = @remote_inc; y = feval(h, 2);").expect("parse");
        let mut bound_functions = HashMap::new();
        bound_functions.insert("remote_inc".to_string(), helper_function);
        let context = LoweringContext::empty().with_bound_functions(&bound_functions);
        let hir = lower(&ast, &context).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let mut bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        assert!(bytecode.instructions.iter().any(|instr| matches!(
            instr,
            Instr::CreateExternalBoundFunctionHandle(function, name, _)
                if *function == helper_function && name == "remote_inc"
        )));
        bytecode
            .function_registry
            .insert_replacing_name(helper_body);

        let runtime = runmat_runtime::context::RuntimeContext::new(std::rc::Rc::new(
            runmat_runtime::execution::RuntimeExecutionService::new(),
        ));
        let vars = block_on(runtime.scope(crate::interpret(&bytecode))).expect("interpret");
        assert!(vars
            .iter()
            .any(|value| matches!(value, Value::Num(n) if (*n - 3.0).abs() < 1e-12)));
        let binding = vars
            .iter()
            .find_map(|value| match value {
                Value::BoundFunctionHandle(handle)
                    if handle.name == "remote_inc" && handle.function == helper_function.0 =>
                {
                    Some(runmat_value::BoundFunctionBinding {
                        function: handle.function,
                        authority: handle.authority.clone(),
                    })
                }
                _ => None,
            })
            .expect("retained external bound handle");
        assert!(helper_owner.has_handles());

        let foreign = runmat_runtime::context::RuntimeContext::new(std::rc::Rc::new(
            runmat_runtime::execution::RuntimeExecutionService::new(),
        ));
        let wrong = block_on(
            runmat_runtime::user_functions::try_call_bound_function_in_context(
                &foreign,
                binding.clone(),
                &[Value::Num(2.0)],
                1,
            ),
        )
        .expect("typed bound route")
        .expect_err("another live runtime cannot invoke the helper");
        assert_eq!(wrong.identifier(), Some("RunMat:UnavailableBoundFunction"));

        drop(runtime);
        let ended = block_on(
            runmat_runtime::user_functions::try_call_bound_function_in_context(
                &foreign,
                binding.clone(),
                &[Value::Num(2.0)],
                1,
            ),
        )
        .expect("typed bound route")
        .expect_err("an ended runtime cannot invoke the helper");
        assert_eq!(ended.identifier(), Some("RunMat:UnavailableBoundFunction"));
        drop(vars);
        drop(binding);
        assert!(!helper_owner.has_handles());
    }

    #[test]
    fn compile_external_semantic_direct_call_uses_host_invoker() {
        let ast = runmat_parser::parse("y = remote_inc(2);").expect("parse");
        let mut bound_functions = HashMap::new();
        bound_functions.insert("remote_inc".to_string(), FunctionId(9001));
        let context = LoweringContext::empty().with_bound_functions(&bound_functions);
        let hir = lower(&ast, &context).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        assert!(bytecode.instructions.iter().any(|instr| matches!(
            instr,
            Instr::CallFunctionMulti {
                identity: CallableIdentity::ExternalFunction {
                    function: FunctionId(9001),
                    ..
                },
                arg_count: 1,
                out_count: 1,
                ..
            }
        )));

        let _resolver_guard = runmat_runtime::user_functions::install_semantic_function_resolver(
            Some(Arc::new(|name| {
                if name == "remote_inc" {
                    Some(9001)
                } else {
                    None
                }
            })),
        )
        .expect("call-port scope");
        let _invoker_guard = runmat_runtime::user_functions::install_external_function_invoker(
            Some(Arc::new(|call| {
                assert_eq!(call.function, 9001);
                assert_eq!(call.arguments.len(), 1);
                assert_eq!(call.arguments.first(), Some(&Value::Num(2.0)));
                assert_eq!(call.requested_outputs, 1);
                Box::pin(async move {
                    runmat_runtime::execution::RootedValueSequence::new(
                        runmat_value::ValueSequence::single(Value::Num(3.0))
                            .map_err(runmat_runtime::sequence::sequence_error_to_runtime)?,
                    )
                    .map_err(|error| error.into_runtime_error())
                })
            })),
        );

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert!(vars
            .iter()
            .any(|value| matches!(value, Value::Num(n) if (*n - 3.0).abs() < 1e-12)));
    }

    #[test]
    fn compile_preserves_workspace_first_bound_function_identity() {
        let ast = runmat_parser::parse("run(\"setup.m\"); y = remote_inc(2);").expect("parse");
        let mut bound_functions = HashMap::new();
        bound_functions.insert("remote_inc".to_string(), FunctionId(9001));
        let context = LoweringContext::empty().with_bound_functions(&bound_functions);
        let hir = lower(&ast, &context).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint)
            .expect("workspace-first semantic function should compile");
        assert!(bytecode.instructions.iter().any(|instr| matches!(
            instr,
            Instr::CallWorkspaceFirstMulti {
                identity: CallableIdentity::ExternalFunction {
                    function: FunctionId(9001),
                    display_name,
                },
                fallback_policy: CallableFallbackPolicy::None,
                ..
            } if display_name.as_str() == "remote_inc"
        )));
    }

    #[test]
    fn load_then_local_function_keeps_workspace_first_semantic_identity() {
        let source = "a = 7; save('fixture.mat', 'a'); clear a; load('fixture.mat'); \
                      y = local_value(a); function out = local_value(x); out = x + 1; end";
        let ast = runmat_parser::parse(source).expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;
        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        let local_function = bytecode
            .function_registry
            .functions
            .values()
            .find(|function| function.display_name == "local_value")
            .expect("local function has a semantic identity")
            .function;
        assert!(bytecode.instructions.iter().any(|instr| matches!(
            instr,
            Instr::CallWorkspaceFirstMulti {
                name,
                identity: CallableIdentity::BoundFunction(function),
                fallback_policy: CallableFallbackPolicy::None,
                arg_count: 1,
                out_count: 1,
                ..
            } if name == "local_value" && *function == local_function
        )));
    }

    #[test]
    fn compile_interprets_async_call_and_await_via_semantic_future_lane() {
        let source = "async function y = inc(x); y = x + 1; end; t = inc(2); z = await(t);";
        let ast = runmat_parser::parse(source).expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        assert!(
            bytecode
                .instructions
                .iter()
                .any(|instr| matches!(instr, Instr::CreateSemanticFuture(FunctionId(_), 1, 1))),
            "expected async direct call lowering to create a semantic future descriptor"
        );
        let layout = bytecode.layout.as_ref().expect("layout");
        let z_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "z")
            .expect("z export");

        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[z_export.slot.0], Value::Num(3.0));
    }

    #[test]
    fn compile_emits_explicit_spawn_instruction() {
        let source = "async function y = inc(x); y = x + 1; end; t = spawn(inc(2)); z = await(t);";
        let ast = runmat_parser::parse(source).expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        assert!(
            bytecode
                .instructions
                .iter()
                .any(|instr| matches!(instr, Instr::Spawn)),
            "expected MIR spawn lowering to emit an explicit spawn instruction"
        );
        assert!(
            bytecode
                .instructions
                .iter()
                .any(|instr| matches!(instr, Instr::Await)),
            "expected MIR await lowering to emit an explicit await instruction"
        );

        let layout = bytecode.layout.as_ref().expect("layout");
        let z_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "z")
            .expect("z export");
        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[z_export.slot.0], Value::Num(3.0));
    }

    #[test]
    fn compile_lowers_async_expansion_call_to_future_expand_instruction() {
        let source = "async function y = inc(x); y = x + 1; end; args = {2}; t = inc(args{:}); z = await(t);";
        let ast = runmat_parser::parse(source).expect("parse");
        let hir = lower(&ast, &LoweringContext::empty()).expect("lower HIR");
        let mir = lower_assembly(&hir.assembly).expect("lower MIR");
        let entrypoint = hir.assembly.entrypoints[0].id;

        let bytecode = compile(&hir.assembly, &mir, entrypoint).expect("compile");
        assert!(
            bytecode.instructions.iter().any(|instr| matches!(
                instr,
                Instr::CreateSemanticFutureExpandMultiOutput(FunctionId(_), _, 1)
            )),
            "expected async expansion call lowering to create a semantic future expansion descriptor"
        );
        let layout = bytecode.layout.as_ref().expect("layout");
        let z_export = layout.entrypoints[&entrypoint]
            .exports
            .iter()
            .find(|export| export.name == "z")
            .expect("z export");
        let vars = block_on(crate::interpret(&bytecode)).expect("interpret");
        assert_eq!(vars[z_export.slot.0], Value::Num(3.0));
    }
}
