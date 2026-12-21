use super::super::facts::*;
use crate::catalog::inference::{argument_error, finish_fixed};
use crate::BuiltinCatalogEntry;
use runmat_types::*;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    arity(request, 2, Some(3), &mut diagnostics);
    let unit = request
        .arguments
        .len()
        .checked_sub(1)
        .and_then(|idx| request.literals.literal_string_at(idx))
        .is_some_and(|v| {
            let label = v.trim().to_ascii_lowercase();
            crate::DateShiftUnit::parse_text(label.strip_suffix('s').unwrap_or(&label)).is_some()
        });
    if request.arguments.len() > 2 && !unit {
        text(request, 2, &mut diagnostics);
        if request
            .literals
            .literal_string_at(2)
            .is_some_and(|text| !["openright", "openleft", "open", "closed"].contains(&text.trim()))
        {
            diagnostics.push(argument_error(
                "RM-TIMERANGE-INCLUSIVITY",
                "unsupported interval inclusivity",
                2,
            ));
        }
    }
    let bound = |index| {
        if unit {
            ValueFact::unknown(DynamicReason::RuntimeValue)
        } else {
            retained(request, index)
        }
    };
    finish_fixed(
        entry,
        request,
        object(
            StaticClassIdentity::new("timerange"),
            &[
                ("Start", bound(0)),
                ("End", bound(1)),
                ("Inclusivity", string()),
            ],
        ),
        diagnostics,
    )
}
