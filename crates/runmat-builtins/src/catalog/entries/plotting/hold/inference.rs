use crate::{
    catalog::inference::{
        argument_error, finish_fixed_outputs, known_invalid_scalar_object_handle,
    },
    BuiltinCatalogEntry,
};
use runmat_types::*;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = vec![];
    let is_axes = |argument| !known_invalid_scalar_object_handle(argument, &[standard::AXES]);
    if request.arguments.len() > 2 {
        diagnostics.push(argument_error(
            "RM-CATALOG-HOLD-ARITY",
            "hold accepts a mode with an optional leading axes handle",
            2,
        ));
    }
    if let Some((index, mode)) = request.arguments.iter().enumerate().next_back() {
        let invalid_kind = match mode.kind {
            ValueKindFact::Object(_) if index == 0 => !is_axes(mode),
            ValueKindFact::Unknown | ValueKindFact::Character => false,
            ValueKindFact::String => {
                mode.storage != StorageFact::Scalar && mode.storage != StorageFact::Unknown
            }
            ValueKindFact::Numeric(numeric) => {
                numeric.domain == NumericDomain::Complex
                    || mode.shape.element_count().is_some_and(|n| n != 1)
                    || mode.storage == StorageFact::Sparse
            }
            ValueKindFact::Logical => {
                mode.storage != StorageFact::Scalar && mode.storage != StorageFact::Unknown
            }
            _ => true,
        };
        let invalid_text = request
            .literals
            .literal_string_at(index)
            .is_some_and(|text| {
                !matches!(
                    text.trim().to_ascii_lowercase().as_str(),
                    "" | "on" | "off" | "all"
                )
            });
        let invalid_number = request
            .literals
            .numeric_at(index)
            .is_some_and(|number| number != 0.0 && number != 1.0);
        if invalid_kind || invalid_text || invalid_number {
            diagnostics.push(argument_error("RM-CATALOG-HOLD-MODE", "hold requires on/off/all, empty text, or an exact numeric/logical scalar zero or one", index));
        }
    }
    if request.arguments.len() == 2 {
        let target = &request.arguments[0];
        let admitted = match target.kind {
            ValueKindFact::Unknown | ValueKindFact::Numeric(_) => true,
            ValueKindFact::Object(_) => is_axes(target),
            _ => false,
        };
        if !admitted || target.shape.element_count().is_some_and(|n| n != 1) {
            diagnostics.push(argument_error(
                "RM-CATALOG-HOLD-TARGET",
                "hold target must be a scalar axes handle",
                0,
            ));
        }
    }
    // Handle existence and per-axes policy are runtime state; no value is returned.
    finish_fixed_outputs(entry, request, vec![], diagnostics)
}

pub(super) fn query(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    use crate::catalog::inference::{finish_fixed, possible_axes_target};
    let mut errors = vec![];
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
        || request
            .arguments
            .first()
            .is_some_and(|a| !possible_axes_target(a))
    {
        errors.push(argument_error(
            "RM-CATALOG-ISHOLD-AXES",
            "ishold accepts one optional axes handle",
            0,
        ));
    }
    finish_fixed(
        entry,
        request,
        ValueFact::proven(
            ValueKindFact::Logical,
            ShapeFact::Scalar,
            StorageFact::Scalar,
        ),
        errors,
    )
}
