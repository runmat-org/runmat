use std::collections::BTreeSet;

use crate::ir::*;
use crate::{NativeCodegenError, NativeCodegenResult};
use runmat_types::{CapabilitySet, EffectSet, ProgramPointId};

pub(super) struct OperationSite {
    pub point: ProgramPointId,
    pub output_point: ProgramPointId,
    pub phase: NativeSitePhase,
    pub ordinal: u32,
    pub source: NativeSourceLocation,
}

#[derive(Clone)]
pub(super) struct OperationRequirements {
    pub effects: EffectSet,
    pub capabilities: CapabilitySet,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_rvalue(
    ctx: &mut super::context::FunctionLoweringContext<'_>,
    site: OperationSite,
    value: &runmat_mir::MirRvalue,
    locals: &[NativeValueId],
    output_locals: &[Option<runmat_mir::MirLocalId>],
    result: NativeRvalueResult,
    requirements: OperationRequirements,
    side_effect_epoch: &mut NativeValueId,
) -> NativeCodegenResult<NativeInstruction> {
    let construct = runmat_mir::rvalue_construct_kind(value);
    if matches!(value, runmat_mir::MirRvalue::Call(call) if call.requires_local_script_secret()) {
        return Err(NativeCodegenError::new(
            "native.capability.local_script_vault",
            "script vault calls require the local interpreter",
        )
        .at_point(site.point)
        .for_construct(construct));
    }
    if let runmat_mir::MirRvalue::Call(call) = value {
        call.validate_authored_free_arguments().map_err(|message| {
            NativeCodegenError::new("native.ir.authored_call_arguments", message)
                .at_point(site.point)
                .for_construct(construct)
        })?;
    }
    if construct.native_lowering_class() == runmat_mir::NativeLoweringClass::CapabilityRejection {
        return Err(NativeCodegenError::new(
            "native.capability.distributed_core_pending",
            "construct requires the R25 distributed core",
        )
        .at_point(site.point)
        .for_construct(construct));
    }
    let inputs = rvalue_inputs(value, locals)?;
    build_instruction(
        ctx,
        site,
        construct,
        NativeOperation::Rvalue {
            value: value.clone(),
            result,
        },
        inputs,
        output_locals,
        requirements,
        side_effect_epoch,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_statement(
    ctx: &mut super::context::FunctionLoweringContext<'_>,
    site: OperationSite,
    statement: &runmat_mir::MirStmtKind,
    locals: &[NativeValueId],
    inputs: Vec<NativeValueId>,
    output_locals: &[runmat_mir::MirLocalId],
    requirements: OperationRequirements,
    side_effect_epoch: &mut NativeValueId,
) -> NativeCodegenResult<NativeInstruction> {
    runmat_gc_api::safepoint_poll();
    let construct = runmat_mir::statement_construct_kind(statement);
    let mut all_inputs = inputs;
    all_inputs.extend(statement_inputs(statement, locals)?);
    deduplicate(&mut all_inputs);
    build_instruction(
        ctx,
        site,
        construct,
        NativeOperation::Statement(statement.clone()),
        all_inputs,
        &output_locals.iter().copied().map(Some).collect::<Vec<_>>(),
        requirements,
        side_effect_epoch,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_instruction(
    ctx: &mut super::context::FunctionLoweringContext<'_>,
    site: OperationSite,
    construct: runmat_mir::MirConstructKind,
    operation: NativeOperation,
    inputs: Vec<NativeValueId>,
    output_locals: &[Option<runmat_mir::MirLocalId>],
    requirements: OperationRequirements,
    side_effect_epoch: &mut NativeValueId,
) -> NativeCodegenResult<NativeInstruction> {
    let class = runmat_mir::effective_native_lowering_class(construct, &requirements.effects);
    let outputs = output_locals
        .iter()
        .map(|local| {
            Ok(NativeOutput {
                value: ctx.value(),
                value_type: local.map_or(NativeValueType::Generic, |local| {
                    ctx.value_type(site.output_point, local)
                }),
                local: local
                    .map(|local| super::function::checked_local(local, ctx.function))
                    .transpose()?,
            })
        })
        .collect::<NativeCodegenResult<Vec<_>>>()?;
    let requires_safepoint = class != runmat_mir::NativeLoweringClass::NativeOperation
        || !requirements.effects.0.is_empty();
    let frame_state = requires_safepoint.then(|| {
        super::context::frame_state(
            site.point,
            site.source.clone(),
            &[],
            inputs.clone(),
            *side_effect_epoch,
        )
    });
    // The caller installs ordered locals after construction; keeping this
    // helper independent avoids hidden mutation of the SSA environment.
    let effect_epoch_output = (!requirements.effects.0.is_empty()).then(|| ctx.value());
    let embedded_constructs = match &operation {
        NativeOperation::Rvalue { value, .. } => runmat_mir::rvalue_construct_inventory(value)
            .into_iter()
            .skip(1)
            .collect(),
        NativeOperation::Statement(statement) => {
            runmat_mir::statement_construct_inventory(statement)
                .into_iter()
                .skip(1)
                .collect()
        }
    };
    let instruction = NativeInstruction {
        id: ctx.instruction(),
        site: NativeMirSite {
            point: site.point,
            phase: site.phase,
            ordinal: site.ordinal,
            construct,
        },
        source: site.source,
        class,
        effects: requirements.effects,
        capabilities: requirements.capabilities,
        inputs,
        outputs,
        effect_epoch_output,
        embedded_constructs,
        operation,
        safepoint: requires_safepoint.then(|| ctx.safepoint()),
        frame_state,
    };
    if let Some(output) = instruction.effect_epoch_output {
        *side_effect_epoch = output;
    }
    Ok(instruction)
}

pub(super) fn install_frame_locals(instruction: &mut NativeInstruction, locals: &[NativeValueId]) {
    if let Some(state) = &mut instruction.frame_state {
        state.locals = locals
            .iter()
            .enumerate()
            .map(|(local, value)| NativeFrameLocal {
                local: NativeLocalId(local as u32),
                value: *value,
            })
            .collect();
    }
}

pub(super) fn root_local(place: &runmat_mir::MirPlace) -> Option<runmat_mir::MirLocalId> {
    match place {
        runmat_mir::MirPlace::Local(local) => Some(*local),
        runmat_mir::MirPlace::Binding(_) => None,
        runmat_mir::MirPlace::Member(base, _)
        | runmat_mir::MirPlace::DynamicMember(base, _)
        | runmat_mir::MirPlace::Index(base, _) => root_local(base),
    }
}

pub(super) fn rvalue_inputs(
    value: &runmat_mir::MirRvalue,
    locals: &[NativeValueId],
) -> NativeCodegenResult<Vec<NativeValueId>> {
    let mut inputs = Vec::new();
    collect_rvalue_inputs(value, locals, &mut inputs)?;
    deduplicate(&mut inputs);
    Ok(inputs)
}

fn statement_inputs(
    statement: &runmat_mir::MirStmtKind,
    locals: &[NativeValueId],
) -> NativeCodegenResult<Vec<NativeValueId>> {
    let mut inputs = Vec::new();
    match statement {
        runmat_mir::MirStmtKind::PrepareFixedAssignment(preparation) => {
            let mut result = Ok(());
            preparation.visit_external_operands(|operand| {
                if result.is_ok() {
                    result = collect_operand(operand, locals, &mut inputs);
                }
            });
            result?;
        }
        runmat_mir::MirStmtKind::PreparedAssign { .. } => {}
        runmat_mir::MirStmtKind::Assign { place, .. } => {
            collect_place_inputs(place, locals, &mut inputs)?;
        }
        runmat_mir::MirStmtKind::MultiAssign { targets, .. } => {
            for target in &targets.targets {
                match target {
                    runmat_mir::MirOutputTarget::Place(place) => {
                        collect_place_inputs(place, locals, &mut inputs)?
                    }
                    runmat_mir::MirOutputTarget::Sequence(target) => {
                        collect_place_inputs(target.base(), locals, &mut inputs)?;
                        let mut result = Ok(());
                        target.visit_operands(|operand| {
                            if result.is_ok() {
                                result = collect_operand(operand, locals, &mut inputs);
                            }
                        });
                        result?;
                    }
                    runmat_mir::MirOutputTarget::Discard => {}
                }
            }
        }
        runmat_mir::MirStmtKind::SequenceAssign { target, .. } => match target {
            runmat_mir::MirSequenceTarget::Member { base, .. } => {
                collect_place_inputs(base, locals, &mut inputs)?;
            }
            runmat_mir::MirSequenceTarget::DynamicMember { base, member } => {
                collect_place_inputs(base, locals, &mut inputs)?;
                collect_operand(member, locals, &mut inputs)?;
            }
            runmat_mir::MirSequenceTarget::CellContents { base, indexing } => {
                collect_place_inputs(base, locals, &mut inputs)?;
                let mut result = Ok(());
                indexing.visit_operands(|operand| {
                    if result.is_ok() {
                        result = collect_operand(operand, locals, &mut inputs);
                    }
                });
                result?;
            }
        },
        runmat_mir::MirStmtKind::CaptureSequence { source, .. } => {
            let mut result = Ok(());
            source.visit_outer_operands(|operand| {
                if result.is_ok() {
                    result = collect_operand(operand, locals, &mut inputs);
                }
            });
            result?;
        }
        runmat_mir::MirStmtKind::PlaceMutation(mutation) => {
            collect_place_inputs(&mutation.place, locals, &mut inputs)?;
        }
        runmat_mir::MirStmtKind::StatementOutput(output) => {
            if let runmat_mir::MirStatementOutputSource::Local(local) = output.source {
                collect_operand(&runmat_mir::MirOperand::Local(local), locals, &mut inputs)?;
            }
        }
        runmat_mir::MirStmtKind::Expr(_)
        | runmat_mir::MirStmtKind::WorkspaceEffect { .. }
        | runmat_mir::MirStmtKind::EnvironmentEffect(_) => {}
    }
    Ok(inputs)
}

fn collect_rvalue_inputs(
    value: &runmat_mir::MirRvalue,
    locals: &[NativeValueId],
    output: &mut Vec<NativeValueId>,
) -> NativeCodegenResult<()> {
    use runmat_mir::MirRvalue as R;
    match value {
        R::Use(operand) | R::Unary(_, operand) | R::Spawn(operand) => {
            collect_operand(operand, locals, output)?;
        }
        R::Binary(left, _, right) => {
            collect_operand(left, locals, output)?;
            collect_operand(right, locals, output)?;
        }
        R::ShortCircuit {
            left,
            right_temps,
            right,
            ..
        } => {
            collect_operand(left, locals, output)?;
            for statement in right_temps {
                match &statement.kind {
                    runmat_mir::MirStmtKind::Assign { place, value } => {
                        collect_rvalue_inputs(value, locals, output)?;
                        collect_place_inputs(place, locals, output)?;
                    }
                    runmat_mir::MirStmtKind::MultiAssign { targets, value } => {
                        collect_rvalue_inputs(value, locals, output)?;
                        for target in &targets.targets {
                            if let runmat_mir::MirOutputTarget::Place(place) = target {
                                collect_place_inputs(place, locals, output)?;
                            }
                        }
                    }
                    runmat_mir::MirStmtKind::Expr(value) => {
                        collect_rvalue_inputs(value, locals, output)?;
                    }
                    runmat_mir::MirStmtKind::PlaceMutation(mutation) => {
                        collect_place_inputs(&mutation.place, locals, output)?;
                    }
                    _ => {}
                }
            }
            collect_operand(right, locals, output)?;
        }
        R::Range { start, step, end } => {
            collect_operand(start, locals, output)?;
            if let Some(step) = step {
                collect_operand(step, locals, output)?;
            }
            collect_operand(end, locals, output)?;
        }
        R::Call(call) => {
            if let runmat_mir::MirCallee::Dynamic(operand) = &call.callee {
                collect_operand(operand, locals, output)?;
            }
            for argument in &call.args {
                match argument {
                    runmat_mir::MirCallArg::Single(operand) => {
                        collect_operand(operand, locals, output)?;
                    }
                    runmat_mir::MirCallArg::Expansion(source) => {
                        let mut result = Ok(());
                        source.visit_outer_operands(|operand| {
                            if result.is_ok() {
                                result = collect_operand(operand, locals, output);
                            }
                        });
                        result?;
                    }
                    runmat_mir::MirCallArg::CapturedSequence(_) => {}
                }
            }
        }
        R::Aggregate { elements, .. } => {
            for element in elements {
                if let Some(operand) = element.operand() {
                    collect_operand(operand, locals, output)?;
                }
            }
        }
        R::StructLiteral { fields } | R::ObjectLiteral { fields, .. } => {
            for (_, operand) in fields {
                collect_operand(operand, locals, output)?;
            }
        }
        R::Index { base, indexing } => {
            collect_operand(base, locals, output)?;
            collect_indexing_inputs(indexing, locals, output)?;
        }
        R::SubscriptChain(chain) => {
            let mut result = Ok(());
            chain.visit_outer_operands(|operand| {
                if result.is_ok() {
                    result = collect_operand(operand, locals, output);
                }
            });
            result?;
        }
        R::Member { base, .. } => collect_operand(base, locals, output)?,
        R::DynamicMember { base, member, .. } => {
            collect_operand(base, locals, output)?;
            collect_operand(member, locals, output)?;
        }
        R::Future { args, .. } | R::ExternalFuture { args, .. } => {
            for argument in args {
                match argument {
                    runmat_mir::MirCallArg::Single(operand) => {
                        collect_operand(operand, locals, output)?;
                    }
                    runmat_mir::MirCallArg::Expansion(source) => {
                        let mut result = Ok(());
                        source.visit_outer_operands(|operand| {
                            if result.is_ok() {
                                result = collect_operand(operand, locals, output);
                            }
                        });
                        result?;
                    }
                    runmat_mir::MirCallArg::CapturedSequence(_) => {}
                }
            }
        }
        R::Distributed(operation) => {
            for operand in operation.operands() {
                collect_operand(operand, locals, output)?;
            }
        }
        R::Collective(operation) => {
            for operand in operation.operands() {
                collect_operand(operand, locals, output)?;
            }
        }
        R::WorkspaceFirstStaticProperty { .. } | R::MetaClass(_) | R::Colon | R::End => {}
    }
    Ok(())
}

fn collect_place_inputs(
    place: &runmat_mir::MirPlace,
    locals: &[NativeValueId],
    output: &mut Vec<NativeValueId>,
) -> NativeCodegenResult<()> {
    match place {
        runmat_mir::MirPlace::Local(local) => push_local(*local, locals, output)?,
        runmat_mir::MirPlace::Binding(_) => {}
        runmat_mir::MirPlace::Member(base, _) => collect_place_inputs(base, locals, output)?,
        runmat_mir::MirPlace::DynamicMember(base, member) => {
            collect_place_inputs(base, locals, output)?;
            collect_operand(member, locals, output)?;
        }
        runmat_mir::MirPlace::Index(base, indexing) => {
            collect_place_inputs(base, locals, output)?;
            collect_indexing_inputs(indexing, locals, output)?;
        }
    }
    Ok(())
}

fn collect_indexing_inputs(
    indexing: &runmat_mir::MirIndexing,
    locals: &[NativeValueId],
    output: &mut Vec<NativeValueId>,
) -> NativeCodegenResult<()> {
    let mut error = None;
    indexing.visit_outer_operands(|operand| {
        if error.is_none() {
            error = collect_operand(operand, locals, output).err();
        }
    });
    error.map_or(Ok(()), Err)
}

fn collect_operand(
    operand: &runmat_mir::MirOperand,
    locals: &[NativeValueId],
    output: &mut Vec<NativeValueId>,
) -> NativeCodegenResult<()> {
    if let runmat_mir::MirOperand::Local(local) = operand {
        push_local(*local, locals, output)?;
    }
    Ok(())
}

fn push_local(
    local: runmat_mir::MirLocalId,
    locals: &[NativeValueId],
    output: &mut Vec<NativeValueId>,
) -> NativeCodegenResult<()> {
    let value = locals.get(local.0).copied().ok_or_else(|| {
        NativeCodegenError::new(
            "native.lowering.local_identity",
            "MIR operation references a local outside its function",
        )
    })?;
    output.push(value);
    Ok(())
}

fn deduplicate(values: &mut Vec<NativeValueId>) {
    let mut seen = BTreeSet::new();
    values.retain(|value| seen.insert(*value));
}
