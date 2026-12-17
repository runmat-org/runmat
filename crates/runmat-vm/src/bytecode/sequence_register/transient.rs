use super::super::Instr;

const REGISTER_NAME: &str = "comma-separated sequence register";

pub(super) fn validate(instructions: &[Instr]) -> Result<(), String> {
    let mut live_producer = None;
    for (pc, instruction) in instructions.iter().enumerate() {
        if let Instr::CallAutomaticStatement {
            identity,
            fallback_policy,
            workspace_name,
            requested_outputs,
            ..
        } = instruction
        {
            let exact_name = match requested_outputs {
                // A named statement call at nargout = 0.
                0 => {
                    workspace_name.as_deref().is_none_or(|workspace| {
                        matches!(identity, runmat_types::CallableIdentity::DynamicName(name)
                            if workspace == name.0 && *fallback_policy == runmat_types::CallableFallbackPolicy::RuntimeNameResolution)
                    }) && matches!(
                            identity,
                            runmat_types::CallableIdentity::Builtin(_)
                                | runmat_types::CallableIdentity::DynamicName(_)
                                | runmat_types::CallableIdentity::BoundFunction(_)
                                | runmat_types::CallableIdentity::ExternalFunction { .. }
                                | runmat_types::CallableIdentity::ExternalName(_)
                        )
                }
                1 => {
                    matches!(
                        identity,
                        runmat_types::CallableIdentity::DynamicName(name)
                            if runmat_builtins::builtin_method_may_have_no_statement_output(&name.0)
                                && workspace_name.as_deref().is_none_or(|workspace| workspace == name.0)
                    ) && *fallback_policy
                        == runmat_types::CallableFallbackPolicy::RuntimeNameResolution
                }
                _ => false,
            };
            if !exact_name {
                return Err(format!(
                    "automatic statement has an invalid callable identity at instruction {pc}"
                ));
            }
        }
        if is_producer(instruction) {
            if let Some(producer) = live_producer {
                return Err(format!(
                    "{REGISTER_NAME} is overwritten at instruction {pc} before the value produced at instruction {producer} is consumed"
                ));
            }
            if matches!(instruction, Instr::CaptureCallOutputSequence)
                && !pc
                    .checked_sub(1)
                    .and_then(|previous| instructions.get(previous))
                    .is_some_and(is_output_slot_call)
            {
                return Err(format!(
                    "{REGISTER_NAME} capture at instruction {pc} must immediately follow a dynamically sized call"
                ));
            }
            live_producer = Some(pc);
            continue;
        }
        if is_consumer(instruction) {
            let Some(producer) = live_producer.take() else {
                return Err(format!(
                    "{REGISTER_NAME} is consumed at instruction {pc} without a producer"
                ));
            };
            if producer + 1 != pc {
                return Err(format!(
                    "{REGISTER_NAME} produced at instruction {producer} must be consumed immediately, before instruction {pc}"
                ));
            }
            if is_automatic_producer(&instructions[producer])
                != matches!(instruction, Instr::PublishAutomaticStatement { .. })
            {
                return Err(format!(
                    "{REGISTER_NAME} automatic result producer and consumer disagree at instruction {pc}"
                ));
            }
            continue;
        }
        if let Some(producer) = live_producer {
            return Err(format!(
                "{REGISTER_NAME} produced at instruction {producer} crosses instruction {pc} instead of being consumed immediately"
            ));
        }
    }
    if let Some(producer) = live_producer {
        return Err(format!(
            "{REGISTER_NAME} produced at instruction {producer} remains live at the function boundary"
        ));
    }
    for (pc, instruction) in instructions.iter().enumerate() {
        for successor in super::control_flow::normal_successors(instructions, pc)? {
            if matches!(
                instructions.get(successor),
                Some(Instr::PublishAutomaticStatement { .. })
            ) && (successor != pc + 1 || !is_automatic_producer(instruction))
            {
                return Err(format!("automatic statement at instruction {successor} can be entered without its producer"));
            }
        }
    }
    Ok(())
}

fn is_producer(instruction: &Instr) -> bool {
    matches!(
        instruction,
        Instr::LoadMemberSequenceUsingOutputSlot { .. }
            | Instr::LoadMemberDynamicSequenceUsingOutputSlot { .. }
            | Instr::IndexCellList { .. }
            | Instr::ReadSubscriptPath {
                to_sequence_register: true,
                ..
            }
            | Instr::CaptureCallOutputSequence
            | Instr::CaptureScalarSequence
            | Instr::CallAutomaticStatement { .. }
            | Instr::FetchOutputs {
                automatic_statement: true,
                ..
            }
    )
}

fn is_consumer(instruction: &Instr) -> bool {
    matches!(
        instruction,
        Instr::StoreMemberSequence(_)
            | Instr::StoreMemberDynamicSequence
            | Instr::CommitPreparedOutputTargets { .. }
            | Instr::CommitFixedAssignment { .. }
            | Instr::PublishAutomaticStatement { .. }
    )
}

fn is_automatic_producer(instruction: &Instr) -> bool {
    matches!(
        instruction,
        Instr::CallAutomaticStatement { .. }
            | Instr::FetchOutputs {
                automatic_statement: true,
                ..
            }
            | Instr::ReadSubscriptPath {
                context: runmat_types::ObjectIndexingContext::AutomaticStatement,
                to_sequence_register: true,
                ..
            }
    )
}

fn is_output_slot_call(instruction: &Instr) -> bool {
    matches!(
        instruction,
        Instr::CallFevalMultiUsingOutputSlot(..)
            | Instr::CallFevalExpandMultiOutputUsingOutputSlot(..)
            | Instr::CallBuiltinMultiUsingOutputSlot(..)
            | Instr::CallBuiltinExpandMultiOutputUsingOutputSlot(..)
            | Instr::CallFunctionMultiUsingOutputSlot { .. }
            | Instr::CallWorkspaceFirstMultiUsingOutputSlot { .. }
            | Instr::CallSemanticFunctionMultiUsingOutputSlot(..)
            | Instr::CallSemanticNestedFunctionMultiUsingOutputSlot { .. }
            | Instr::CallMethodOrMemberIndexExpandMultiOutputUsingOutputSlot { .. }
            | Instr::CallFunctionExpandMultiOutputUsingOutputSlot { .. }
            | Instr::CallSemanticNestedFunctionExpandMultiOutputUsingOutputSlot { .. }
            | Instr::CallWorkspaceFirstExpandMultiOutputUsingOutputSlot { .. }
            | Instr::CallAuthoredFree {
                outputs: crate::bytecode::instr::AuthoredFreeCallOutputs::FromSlot(_),
                ..
            }
    )
}
