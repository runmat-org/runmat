use super::super::Instr;
use crate::bytecode::{BytecodeSubscriptSelector as Selector, BytecodeSubscriptStep as Step};
use runmat_runtime::call::arguments::ArgumentSpec;

// The widths used for end must come from the same captures, in source
// order, as the selectors consumed by this receiver. Nested receivers
// prepare their own end expressions.
fn validate_expanded_end(
    instructions: &[Instr],
    pc: usize,
    selectors: &[Selector],
) -> Result<(), String> {
    let mut depth = 0usize;
    for instruction in instructions[..pc - 1].iter().rev() {
        match instruction {
            Instr::FinishSubscriptEndReceiver { .. } | Instr::FinishDottedInvokeReceiver { .. } => {
                depth += 1
            }
            Instr::BeginSubscriptEndReceiver { .. } if depth == 0 => break,
            Instr::BeginSubscriptEndReceiver { .. } => depth -= 1,
            Instr::LoadSubscriptEnd { .. } if depth == 0 => {
                return Err(format!("expanded parentheses at instruction {pc} cannot use fixed-position end preparation"));
            }
            Instr::LoadExpandedSubscriptEnd {
                component,
                component_count,
                expansion_slots,
            } if depth == 0 => {
                let mut slots = expansion_slots.iter();
                if *component_count != selectors.len()
                    || !matches!(selectors.get(*component), Some(Selector::Value))
                    || selectors
                        .iter()
                        .enumerate()
                        .any(|(i, selector)| match selector {
                            Selector::Expansion(ArgumentSpec::CapturedSequence { slot }) => {
                                i >= *component || slots.next() != Some(slot)
                            }
                            Selector::Expansion(_) => true,
                            _ => false,
                        })
                    || slots.next().is_some()
                {
                    return Err(format!(
                        "expanded end captures disagree with selectors at instruction {pc}"
                    ));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

pub(super) fn validate_subscript_descriptors(instructions: &[Instr]) -> Result<(), String> {
    for (pc, instruction) in instructions.iter().enumerate() {
        if let Instr::ReadSubscriptPath {
            steps,
            selection,
            context: runmat_types::ObjectIndexingContext::AutomaticStatement,
            to_sequence_register,
        } = instruction
        {
            if !*to_sequence_register
                || *selection != runmat_types::SequenceUse::RequireSingle
                || !matches!(
                    steps.last(),
                    Some(
                        super::super::super::BytecodeSubscriptStep::DottedInvoke { .. }
                            | super::super::super::BytecodeSubscriptStep::Parentheses { .. }
                    )
                )
            {
                return Err(format!("automatic statement subscript at instruction {pc} has no verified terminal method and output owner"));
            }
        }
        if matches!(
            instruction,
            Instr::CaptureSubscriptPath {
                context: runmat_types::ObjectIndexingContext::AutomaticStatement,
                ..
            }
        ) {
            return Err(format!(
                "automatic statement at instruction {pc} cannot publish an expansion sequence"
            ));
        }
        let (steps, selection, to_register) = match instruction {
            Instr::ReadSubscriptPath {
                steps,
                selection,
                to_sequence_register,
                ..
            } => (steps, Some(*selection), *to_sequence_register),
            Instr::CaptureSubscriptPath { steps, .. } => (steps, None, false),
            Instr::BeginSubscriptEndReceiver { prefix } => (prefix, None, false),
            _ => continue,
        };
        if !matches!(instruction, Instr::BeginSubscriptEndReceiver { .. }) && steps.is_empty() {
            return Err(format!("subscript path at instruction {pc} is empty"));
        }
        let dotted = steps.iter().any(|step| {
            matches!(
                step,
                super::super::super::BytecodeSubscriptStep::DottedInvoke { .. }
            )
        });
        if dotted
            && (steps.len() != 1 || matches!(instruction, Instr::BeginSubscriptEndReceiver { .. }))
        {
            return Err(format!(
                "dotted invocation at instruction {pc} must be its own execution segment"
            ));
        }
        for step in steps {
            if let Step::Braces { selectors } = step {
                if selectors
                    .iter()
                    .any(|selector| matches!(selector, Selector::Expansion(_)))
                {
                    return Err(format!(
                        "brace step at instruction {pc} contains an application expansion"
                    ));
                }
            }
        }
        if let Some(Step::Parentheses { selectors }) = steps.first() {
            if selectors
                .iter()
                .any(|selector| matches!(selector, Selector::Expansion(_)))
                && pc > 0
                && matches!(
                    instructions[pc - 1],
                    Instr::FinishSubscriptEndReceiver { .. }
                )
            {
                validate_expanded_end(instructions, pc, selectors)?;
            }
        }
        if dotted
            && !matches!(
                pc.checked_sub(1)
                    .and_then(|previous| instructions.get(previous)),
                Some(Instr::FinishDottedInvokeReceiver { .. })
            )
        {
            return Err(format!(
                "dotted invocation at instruction {pc} has no prepared execution segment"
            ));
        }
        steps.iter().try_fold(0usize, |total, step| {
            total.checked_add(step.operand_count()).ok_or_else(|| {
                format!("subscript path operand count overflows at instruction {pc}")
            })
        })?;
        let automatic_statement = matches!(
            instruction,
            Instr::ReadSubscriptPath {
                context: runmat_types::ObjectIndexingContext::AutomaticStatement,
                ..
            }
        );
        // The automatic statement descriptor above selects zero or one
        // output; transient flow requires its own immediate publisher.
        if to_register
            && !automatic_statement
            && selection != Some(runmat_types::SequenceUse::SelectDestinationCardinality)
        {
            return Err(format!(
                "subscript path at instruction {pc} writes the sequence register without destination-cardinality selection"
            ));
        }
    }
    for (pc, instruction) in instructions.iter().enumerate() {
        let Instr::FinishDottedInvokeReceiver {
            argument_operand_count,
            ..
        } = instruction
        else {
            continue;
        };
        let Some(next) = instructions.get(pc + 1) else {
            return Err(format!(
                "dotted invocation at instruction {pc} has no execution segment"
            ));
        };
        let steps = match next {
            Instr::ReadSubscriptPath { steps, .. } | Instr::CaptureSubscriptPath { steps, .. } => {
                steps.as_slice()
            }
            _ => {
                return Err(format!(
                    "dotted invocation at instruction {pc} is not followed by its execution segment"
                ))
            }
        };
        let [super::super::super::BytecodeSubscriptStep::DottedInvoke { arguments, .. }] = steps
        else {
            return Err(format!(
                "dotted invocation at instruction {pc} has an invalid execution segment"
            ));
        };
        let count = arguments.iter().try_fold(0usize, |total, argument| {
            let width = match argument {
                super::super::super::BytecodeDottedInvokeArgument::Colon => 0,
                super::super::super::BytecodeDottedInvokeArgument::Call(spec) => {
                    spec.stack_operand_count()
                }
            };
            total.checked_add(width)
        });
        if count != Some(*argument_operand_count) {
            return Err(format!(
                "dotted invocation at instruction {pc} declares the wrong argument operand count"
            ));
        }
    }
    Ok(())
}
