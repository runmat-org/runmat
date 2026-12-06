//! Axes-state commands of the form `f(mode)` / `f(ax, mode)` (`shading`,
//! `grid`, `box`): an optional leading axes target followed by one text mode.
use crate::catalog::inference::{
    argument_error, finish_fixed_outputs, leading_axes_target_offset, possible_axes_target,
    possible_character_row,
};
use crate::BuiltinCatalogEntry;
use runmat_types::*;

pub(super) struct ModeCommand {
    pub name: &'static str,
    pub arity_code: &'static str,
    pub argument_code: &'static str,
    pub target_code: &'static str,
    pub modes: &'static [&'static str],
    /// `shading` requires a mode; `grid` and `box` toggle without one.
    pub mode_required: bool,
}

pub(super) fn infer(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    command: &ModeCommand,
) -> CallInference {
    let mut diagnostics = vec![];
    let offset = leading_axes_target_offset(&request.arguments, 1);
    if offset == 1 && !possible_axes_target(&request.arguments[0]) {
        diagnostics.push(argument_error(
            command.target_code,
            format!("{} target must be a scalar axes handle", command.name),
            0,
        ));
    }
    let controls = request.arguments.len() - offset;
    if controls > 1 || (command.mode_required && controls == 0) {
        diagnostics.push(argument_error(
            command.arity_code,
            if command.mode_required {
                format!(
                    "{} accepts exactly one mode after an optional axes target",
                    command.name
                )
            } else {
                format!(
                    "{} accepts at most one mode after an optional axes target",
                    command.name
                )
            },
            offset + controls.min(1),
        ));
    }
    for (index, argument) in request.arguments.iter().enumerate().skip(offset) {
        let invalid = match argument.kind {
            ValueKindFact::Unknown => false,
            ValueKindFact::Character => !possible_character_row(&argument.shape),
            ValueKindFact::String => {
                !matches!(argument.storage, StorageFact::Unknown | StorageFact::Scalar)
            }
            _ => true,
        };
        let invalid_text = request
            .literals
            .literal_string_at(index)
            .is_some_and(|text| {
                let text = text.trim().to_ascii_lowercase();
                !command.modes.contains(&text.as_str())
            });
        if invalid
            || invalid_text
            || matches!(
                argument.residency,
                ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
            )
        {
            diagnostics.push(argument_error(
                command.argument_code,
                format!("{} requires supported text mode", command.name),
                index,
            ));
        }
    }
    let output = ValueFact::scalar(ValueKindFact::Logical);
    finish_fixed_outputs(entry, request, vec![output], diagnostics)
}
