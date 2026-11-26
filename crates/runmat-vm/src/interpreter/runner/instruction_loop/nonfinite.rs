//! Select the numeric values produced by one language instruction.

use crate::bytecode::{Bytecode, Instr};
use crate::interpreter::dispatch::{
    route::{family, InstructionDispatchFamily},
    SequenceState,
};
use crate::interpreter::stack::InterpreterStack;
use runmat_runtime::context::RuntimeContext;
use runmat_runtime::debug_context::numeric_result_is_nonfinite;
use runmat_runtime::RuntimeError;
use runmat_value::Value;

/// A scalar assignment consumes its value. Inspect that operand while it
/// still belongs to the frame, then stop only if the assignment succeeds.
pub(super) async fn scalar_input(
    runtime: &RuntimeContext,
    bytecode: &Bytecode,
    instruction: &Instr,
    stack: &InterpreterStack,
) -> Result<bool, RuntimeError> {
    let distance = match instruction {
        // Compiler temporaries use the same store opcode but have no authored
        // binding. Reading and staging a value must not trigger a new stop.
        Instr::StoreVar(index) if bytecode.var_names.contains_key(index) => 1,
        Instr::StoreLocal(_) | Instr::CommitFixedAssignment { .. } => 1,
        Instr::StoreIndex(indices) => indices.saturating_add(1),
        _ => return Ok(false),
    };
    let Some(value) = stack
        .len()
        .checked_sub(distance)
        .and_then(|index| stack.get(index))
    else {
        return Ok(false);
    };
    let scalar = match value {
        Value::Num(_) | Value::Complex(..) => true,
        Value::Tensor(value) => value.len() == 1,
        Value::ComplexTensor(value) => value.len() == 1,
        Value::SparseTensor(value) => value.rows == 1 && value.cols == 1,
        Value::GpuTensor(value) => value.shape().iter().all(|&extent| extent == 1),
        _ => false,
    };
    if scalar {
        numeric_result_is_nonfinite(runtime, value).await
    } else {
        Ok(false)
    }
}

pub(super) async fn published_results(
    runtime: &RuntimeContext,
    instruction: &Instr,
    stack: &InterpreterStack,
    sequences: &SequenceState,
) -> Result<bool, RuntimeError> {
    use InstructionDispatchFamily::*;
    let values = match family(instruction) {
        Call if matches!(
            instruction,
            Instr::CallWorkspaceFirstMulti {
                bare_identifier: true,
                ..
            } | Instr::CallWorkspaceFirstMultiUsingOutputSlot {
                bare_identifier: true,
                ..
            }
        ) =>
        {
            return Ok(false);
        }
        Call => sequences
            .staged_call_outputs(stack)
            .unwrap_or_else(|| fixed_outputs(instruction, stack)),
        Arithmetic | Aggregate => fixed_outputs(instruction, stack),
        Indexing | Object | Parallel
            if matches!(
                instruction,
                Instr::Index(..)
                    | Instr::IndexSlice(..)
                    | Instr::IndexCell { .. }
                    | Instr::IndexCellExpand { .. }
                    | Instr::ReadSubscriptPath {
                        to_sequence_register: false,
                        ..
                    }
                    | Instr::LoadMember(..)
                    | Instr::LoadMemberDynamic
                    | Instr::LoadMemberSequence { .. }
                    | Instr::LoadMemberDynamicSequence { .. }
                    | Instr::FetchOutputs { .. }
                    | Instr::FetchNext { .. }
                    | Instr::WaitFutures { .. }
            ) =>
        {
            fixed_outputs(instruction, stack)
        }
        _ => return Ok(false),
    };
    for value in values {
        if numeric_result_is_nonfinite(runtime, value).await? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Read only the slots the opcode published. A zero-output call may leave
/// unrelated expression operands on the stack.
fn fixed_outputs<'a>(instruction: &Instr, stack: &'a InterpreterStack) -> &'a [Value] {
    let count = instruction.stack_effect().map_or(0, |effect| effect.pushes);
    stack
        .len()
        .checked_sub(count)
        .map_or(&[], |start| &stack.as_slice()[start..])
}
