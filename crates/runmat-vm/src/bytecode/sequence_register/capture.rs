use std::collections::{BTreeMap, BTreeSet, VecDeque};

use runmat_runtime::call::arguments::ArgumentSpec;

use super::{normal_successors, Instr};

pub(super) fn validate_sequence_capture_flow(instructions: &[Instr]) -> Result<(), String> {
    if instructions.is_empty() {
        return Ok(());
    }
    let mut entry_states = BTreeMap::<usize, BTreeSet<usize>>::new();
    let mut pending = VecDeque::from([(0usize, BTreeSet::new())]);
    while let Some((pc, incoming)) = pending.pop_front() {
        if pc >= instructions.len() {
            if incoming.is_empty() {
                continue;
            }
            return Err(format!("captured comma-separated sequence locals {incoming:?} remain live at the function boundary"));
        }
        if let Some(existing) = entry_states.get(&pc) {
            if existing != &incoming {
                return Err(format!("captured comma-separated sequence state disagrees at control-flow join instruction {pc}: {existing:?} versus {incoming:?}"));
            }
            continue;
        }
        entry_states.insert(pc, incoming.clone());
        let mut outgoing = incoming;
        if let Instr::EnterTry { catch_pc, .. } = &instructions[pc] {
            pending.push_back((*catch_pc, BTreeSet::new()));
        }
        if let Instr::MoveCapturedSequence {
            source_slot,
            destination_slot,
        } = &instructions[pc]
        {
            if source_slot == destination_slot
                || outgoing.contains(destination_slot)
                || !outgoing.remove(source_slot)
            {
                return Err(format!("captured CSL move lacks a unique live source and empty destination at instruction {pc}"));
            }
            outgoing.insert(*destination_slot);
        }
        if let Some(slot) = capture_slot(&instructions[pc]) {
            if !outgoing.insert(slot) {
                return Err(format!("captured comma-separated sequence local {slot} is overwritten at instruction {pc} before consumption"));
            }
        }
        if let Instr::LoadPreparedIndexEnd {
            component,
            expansion_slots,
        }
        | Instr::LoadExpandedSubscriptEnd {
            component,
            expansion_slots,
            ..
        } = &instructions[pc]
        {
            let invalid_width = match &instructions[pc] {
                Instr::LoadExpandedSubscriptEnd {
                    preceding,
                    component_count,
                    ..
                } => {
                    expansion_slots.is_empty()
                        || *preceding > *component
                        || *preceding > expansion_slots.len()
                        || expansion_slots.len() >= *component_count
                }
                _ => expansion_slots.len() > *component,
            };
            if invalid_width
                || expansion_slots.iter().any(|slot| !outgoing.contains(slot))
                || expansion_slots.iter().collect::<BTreeSet<_>>().len() != expansion_slots.len()
            {
                return Err(format!(
                    "invalid expanded end selector captures at instruction {pc}"
                ));
            }
        }
        let mut consumed = BTreeSet::new();
        if let Some(specs) = captured_argument_specs(&instructions[pc]) {
            for slot in specs.iter().filter_map(|spec| match spec {
                ArgumentSpec::CapturedSequence { slot } => Some(*slot),
                _ => None,
            }) {
                consume(slot, pc, &mut consumed, &mut outgoing)?;
            }
        }
        for slot in captured_aggregate_slots(&instructions[pc]) {
            consume(slot, pc, &mut consumed, &mut outgoing)?;
        }
        for slot in captured_subscript_argument_slots(&instructions[pc]) {
            consume(slot, pc, &mut consumed, &mut outgoing)?;
        }
        let successors = normal_successors(instructions, pc)?;
        if successors.is_empty()
            && !super::control_flow::is_exceptional_exit(&instructions[pc])
            && !outgoing.is_empty()
        {
            return Err(format!("captured comma-separated sequence locals {outgoing:?} remain live at function exit instruction {pc}"));
        }
        pending.extend(successors.into_iter().map(|next| (next, outgoing.clone())));
    }
    Ok(())
}

fn consume(
    slot: usize,
    pc: usize,
    consumed: &mut BTreeSet<usize>,
    live: &mut BTreeSet<usize>,
) -> Result<(), String> {
    if !consumed.insert(slot) {
        return Err(format!("captured comma-separated sequence local {slot} is consumed more than once by instruction {pc}"));
    }
    if !live.remove(&slot) {
        return Err(format!("captured comma-separated sequence local {slot} is consumed at instruction {pc} without a live capture"));
    }
    Ok(())
}

fn capture_slot(instruction: &Instr) -> Option<usize> {
    match instruction {
        Instr::CaptureMemberSequence { sequence_slot, .. }
        | Instr::CaptureMemberDynamicSequence { sequence_slot }
        | Instr::CaptureCellContentsSequence { sequence_slot, .. }
        | Instr::CaptureReturnedOutputsSequence { sequence_slot }
        | Instr::CaptureSubscriptPath { sequence_slot, .. } => Some(*sequence_slot),
        _ => None,
    }
}

fn captured_argument_specs(instruction: &Instr) -> Option<&[ArgumentSpec]> {
    match instruction {
        Instr::CallFevalExpandMultiOutput(specs, _)
        | Instr::CallFevalExpandMultiOutputUsingOutputSlot(specs, _)
        | Instr::CreateSemanticFutureExpandMultiOutput(_, specs, _)
        | Instr::CreateExternalFuture(_, specs, _)
        | Instr::CallSemanticFunctionExpandMultiOutput(_, specs, _)
        | Instr::CallBuiltinExpandMultiOutput(_, specs, _)
        | Instr::CallBuiltinExpandMultiOutputUsingOutputSlot(_, specs, _)
        | Instr::CallFunctionExpandMultiOutputUsingOutputSlot { specs, .. }
        | Instr::CallFunctionExpandMultiOutput { specs, .. }
        | Instr::CallAutomaticStatement { specs, .. }
        | Instr::CallAuthoredFree { specs, .. }
        | Instr::CallWorkspaceFirstExpandMultiOutput { specs, .. }
        | Instr::CallWorkspaceFirstExpandMultiOutputUsingOutputSlot { specs, .. }
        | Instr::CallSemanticNestedFunctionExpandMultiOutputUsingOutputSlot { specs, .. }
        | Instr::CallSemanticNestedFunctionExpandMultiOutput { specs, .. }
        | Instr::CallSuperConstructorExpandMultiOutput { specs, .. }
        | Instr::CallSuperMethodExpandMultiOutput { specs, .. }
        | Instr::CallMethodOrMemberIndexExpandMultiOutputUsingOutputSlot { specs, .. }
        | Instr::CallMethodOrMemberIndexExpandMultiOutput { specs, .. }
        | Instr::ScheduleFeval { args: specs, .. }
        | Instr::SubmitBatch { args: specs }
        | Instr::SubmitJob { args: specs }
        | Instr::FetchOutputs { args: specs, .. }
        | Instr::FetchNext { args: specs, .. }
        | Instr::WaitFutures { args: specs, .. }
        | Instr::EnsurePool(specs)
        | Instr::CurrentPool(specs) => Some(specs),
        _ => None,
    }
}

fn captured_aggregate_slots(instruction: &Instr) -> impl Iterator<Item = usize> + '_ {
    match instruction {
        Instr::CreateMatrixFromSequences { elements, .. }
        | Instr::CreateCellFromSequences { elements, .. } => Some(elements.as_slice()),
        _ => None,
    }
    .into_iter()
    .flatten()
    .filter_map(|element| match element {
        crate::bytecode::AggregateElementSpec::CapturedSequence { slot } => Some(*slot),
        crate::bytecode::AggregateElementSpec::Single => None,
    })
}

fn captured_subscript_argument_slots(instruction: &Instr) -> impl Iterator<Item = usize> + '_ {
    let steps = match instruction {
        Instr::ReadSubscriptPath { steps, .. } | Instr::CaptureSubscriptPath { steps, .. } => {
            Some(steps.as_slice())
        }
        Instr::FinishFixedAssignmentTarget { endpoint, .. } => Some(std::slice::from_ref(endpoint)),
        _ => None,
    };
    let steps = steps.unwrap_or(&[]);
    let dotted = steps
        .iter()
        .filter_map(|step| match step {
            crate::bytecode::BytecodeSubscriptStep::DottedInvoke { arguments, .. } => {
                Some(arguments.as_slice())
            }
            _ => None,
        })
        .flatten()
        .filter_map(|argument| match argument {
            crate::bytecode::BytecodeDottedInvokeArgument::Call(
                ArgumentSpec::CapturedSequence { slot },
            ) => Some(*slot),
            crate::bytecode::BytecodeDottedInvokeArgument::Colon
            | crate::bytecode::BytecodeDottedInvokeArgument::Call(_) => None,
        });
    let indexed = steps
        .iter()
        .filter_map(|step| match step {
            crate::bytecode::BytecodeSubscriptStep::Parentheses { selectors }
            | crate::bytecode::BytecodeSubscriptStep::Braces { selectors } => {
                Some(selectors.as_slice())
            }
            _ => None,
        })
        .flatten()
        .chain(
            match instruction {
                Instr::PrepareParenthesesPathStep { selectors, .. }
                | Instr::PrepareBracesPathStep { selectors, .. } => selectors.as_slice(),
                _ => &[],
            }
            .iter(),
        )
        .filter_map(|selector| match selector {
            crate::bytecode::BytecodeSubscriptSelector::Expansion(
                ArgumentSpec::CapturedSequence { slot },
            ) => Some(*slot),
            _ => None,
        });
    dotted.chain(indexed)
}

#[cfg(test)]
mod tests;
