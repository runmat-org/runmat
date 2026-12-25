use crate::bytecode::program::ExecutionContext;
use crate::interpreter::vars::InterpreterVars;
use runmat_runtime::RuntimeError;
use runmat_value::Value;

/// Refresh a typed shared binding before the ordinary slot read. Frames with
/// no selected nested environment remain on the original zero-overhead path.
pub(super) fn refresh(
    context: &ExecutionContext,
    vars: &mut InterpreterVars,
    slot: usize,
) -> Result<bool, RuntimeError> {
    let Some(environment) = context.lexical_environment.as_ref() else {
        return Ok(true);
    };
    let Some(binding) = context
        .lexical_binding_slots
        .iter()
        .find(|binding| binding.slot == slot)
    else {
        return Ok(true);
    };
    if binding.kind == crate::bytecode::program::LexicalBindingKind::Transit {
        return Ok(true);
    }
    if let Some(value) =
        runmat_runtime::call::lexical::read_binding_lease(environment, binding.binding)?
    {
        let prepared = if let Some(frame) = crate::runtime::workspace::workspace_frame_identity() {
            Some(
                crate::runtime::workspace::prepare_workspace_frame_import_lease(
                    frame,
                    &context.runtime,
                    slot,
                    value,
                )?,
            )
        } else {
            let retired = vars.replace_lexical(slot, value).ok_or_else(|| {
                crate::interpreter::errors::mex(
                    "LexicalEnvironment",
                    "shared binding slot is outside its frame",
                )
            })?;
            drop(retired);
            None
        };
        if let Some(prepared) = prepared.as_ref() {
            prepared.checkpoint_before_publication()?;
        }
        vars.get(slot).ok_or_else(|| {
            crate::interpreter::errors::mex(
                "LexicalEnvironment",
                "shared binding slot is outside its frame",
            )
        })?;
        if let Some(prepared) = prepared {
            prepared.commit();
        }
        return Ok(true);
    }
    let prepared = crate::runtime::workspace::workspace_frame_identity()
        .map(|frame| {
            crate::runtime::workspace::prepare_workspace_frame_unassign(
                frame,
                Some(&context.runtime),
                slot,
            )
        })
        .transpose()?;
    if let Some(prepared) = &prepared {
        prepared.checkpoint_before_publication()?;
    }
    if vars.get(slot).is_some() {
        let _retired = vars.replace_owned(slot, Value::Num(0.0));
    }
    if let Some(prepared) = prepared {
        prepared.commit();
    }
    Ok(false)
}

/// Whether the load at `pc` only copies an unset shared binding into a new handle whose
/// function never reads that copy, because it reads the live binding instead.
pub(super) fn unset_load_only_fills_a_handle(
    bytecode: &crate::bytecode::Bytecode,
    registry: &crate::bytecode::FunctionRegistry,
    pc: usize,
) -> bool {
    use crate::bytecode::program::LexicalBindingKind;
    use crate::bytecode::Instr;
    let Some(rest) = bytecode.instructions.get(pc..) else {
        return false;
    };
    let loads = rest
        .iter()
        .take_while(|instr| matches!(instr, Instr::LoadVar(_)))
        .count();
    let Some(Instr::CreateSemanticClosure(function, _, capture_count, _)) = rest.get(loads) else {
        return false;
    };
    let Some(target) = registry.get(*function) else {
        return false;
    };
    if loads == 0 || loads > *capture_count || target.capture_slots.len() != *capture_count {
        return false;
    }
    let copy = target.capture_slots[*capture_count - loads];
    let kind = target
        .lexical_binding_slots
        .iter()
        .find(|binding| binding.slot == copy)
        .map(|binding| binding.kind);
    match kind {
        Some(LexicalBindingKind::Inherited) => true,
        Some(LexicalBindingKind::Transit) => target
            .instructions
            .iter()
            .all(|instr| cannot_read_copy(registry, instr, copy)),
        Some(LexicalBindingKind::Owned) | None => false,
    }
}

/// Accepts only instructions that read no workspace name, as `eval` could, and not this slot.
fn cannot_read_copy(
    registry: &crate::bytecode::FunctionRegistry,
    instr: &crate::bytecode::Instr,
    copy: usize,
) -> bool {
    use crate::bytecode::Instr;
    match instr {
        // The nested callee refreshes its own slots, but `evalin` in it could read this frame.
        Instr::CallSemanticNestedFunctionMulti { function, .. }
        | Instr::CallSemanticNestedFunctionMultiUsingOutputSlot { function, .. } => registry
            .get(*function)
            .is_some_and(|callee| !callee.instructions.iter().any(evaluates_source)),
        Instr::LoadConst(_)
        | Instr::LoadInt(_)
        | Instr::LoadBool(_)
        | Instr::LoadString(_)
        | Instr::LoadCharRow(_)
        | Instr::LoadVar(_)
        | Instr::LoadLocal(_)
        | Instr::StoreVar(_)
        | Instr::StoreLocal(_)
        | Instr::CaptureCallOutputSequence
        | Instr::CaptureScalarSequence
        | Instr::CaptureReturnedOutputsSequence { .. }
        | Instr::Equal
        | Instr::CreateRange(_)
        | Instr::BeginOutputAssignment { .. }
        | Instr::BeginSequenceOutputTarget { .. }
        | Instr::BeginPreparedIndexSelectors { .. }
        | Instr::FinishCellContentsSequenceOutputTarget { .. }
        | Instr::LoadPreparedOutputCardinality
        | Instr::CommitPreparedOutputTargets { .. }
        | Instr::Jump(_)
        | Instr::JumpIfFalse(_)
        | Instr::Pop
        | Instr::Return
        | Instr::ReturnValue => {
            let mut reads_copy = false;
            instr.visit_vm_slot_accesses(|slot, _| reads_copy |= slot == copy);
            !reads_copy
        }
        _ => false,
    }
}

/// Whether the instruction calls `evalin`, `eval` or a similar builtin by its name.
fn evaluates_source(instr: &crate::bytecode::Instr) -> bool {
    use crate::bytecode::Instr;
    match instr {
        Instr::CallBuiltinMulti(name, ..)
        | Instr::CallBuiltinMultiUsingOutputSlot(name, ..)
        | Instr::CallBuiltinExpandMultiOutput(name, ..)
        | Instr::CallBuiltinExpandMultiOutputUsingOutputSlot(name, ..)
        | Instr::CallWorkspaceFirstMulti { name, .. }
        | Instr::CallWorkspaceFirstMultiUsingOutputSlot { name, .. }
        | Instr::CallWorkspaceFirstExpandMultiOutput { name, .. }
        | Instr::CallWorkspaceFirstExpandMultiOutputUsingOutputSlot { name, .. } => {
            crate::call::builtins::is_vm_dynamic_workspace_builtin(name)
        }
        _ => false,
    }
}

/// Publish only a successful local store through its binding owner. A child
/// never creates a second cell for an inherited ancestor binding.
pub(super) fn publish(
    context: &ExecutionContext,
    vars: &InterpreterVars,
    slot: usize,
) -> Result<(), RuntimeError> {
    let Some(environment) = context.lexical_environment.as_ref() else {
        return Ok(());
    };
    let Some(binding) = context
        .lexical_binding_slots
        .iter()
        .find(|binding| binding.slot == slot)
    else {
        return Ok(());
    };
    if binding.kind == crate::bytecode::program::LexicalBindingKind::Transit {
        return Ok(());
    }
    let value = vars.get(slot).map(|value| value.clone()).ok_or_else(|| {
        crate::interpreter::errors::mex(
            "LexicalEnvironment",
            "shared binding slot is outside its frame",
        )
    })?;
    if binding.kind == crate::bytecode::program::LexicalBindingKind::Owned {
        runmat_runtime::call::lexical::write_owned_binding(environment, binding.binding, value)
    } else {
        runmat_runtime::call::lexical::write_binding(environment, binding.binding, value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bytecode::program::{LexicalBindingKind, LexicalBindingSlot};
    use runmat_types::BindingId;

    #[test]
    fn anonymous_transit_keeps_its_snapshot_while_descendant_sees_parent_cell() {
        runmat_gc::gc_test_context(|| {
            let (environment, _roots) =
                runmat_runtime::call::lexical::allocate_environment(None).unwrap();
            let binding = BindingId(7);
            assert!(
                runmat_runtime::call::lexical::reserve_owned_binding(&environment, binding)
                    .unwrap()
            );
            runmat_runtime::call::lexical::write_owned_binding(
                &environment,
                binding,
                Value::Num(10.0),
            )
            .unwrap();
            let mut context = ExecutionContext {
                lexical_environment: Some(environment.clone()),
                lexical_binding_slots: vec![LexicalBindingSlot {
                    binding,
                    slot: 0,
                    kind: LexicalBindingKind::Transit,
                }],
                ..ExecutionContext::default()
            };
            let mut snapshot = InterpreterVars::from_owned(vec![Value::Num(3.0)]);
            assert!(refresh(&context, &mut snapshot, 0).unwrap());
            assert_eq!(snapshot.get(0).as_deref(), Some(&Value::Num(3.0)));
            let _ = snapshot.replace_owned(0, Value::Num(4.0));
            publish(&context, &snapshot, 0).unwrap();
            assert_eq!(
                runmat_runtime::call::lexical::read_binding(&environment, binding).unwrap(),
                Some(Value::Num(10.0))
            );
            context.lexical_binding_slots[0].kind = LexicalBindingKind::Inherited;
            assert!(refresh(&context, &mut snapshot, 0).unwrap());
            assert_eq!(snapshot.get(0).as_deref(), Some(&Value::Num(10.0)));
            runmat_runtime::call::lexical::remove_binding(&environment, binding).unwrap();
            assert!(!refresh(&context, &mut snapshot, 0).unwrap());
            assert_eq!(snapshot.get(0).as_deref(), Some(&Value::Num(0.0)));
        });
    }
}
