use crate::{
    catalog::inference::{argument_error, finish_fixed},
    BuiltinCatalogEntry,
};
use runmat_types::*;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.is_empty() {
        diagnostics.push(argument_error(
            "RM-CATALOG-SURF-DATA",
            "surf requires Z or X,Y,Z surface coordinates",
            0,
        ));
    }
    // Positional color data and name/value parsing remain the runtime's typed
    // plotting boundary. A numeric second argument is C for the two-data form,
    // but Y for the three-data form, so no speculative shape inference here.
    // `surf(ax, ___)`: an axes or uiaxes object may lead the coordinates.
    let offset = usize::from(request.arguments.first().is_some_and(|first| {
        matches!(first.kind, ValueKindFact::Object(_))
            && crate::catalog::inference::possible_axes_target(first)
    }));
    if request.arguments.len() == offset && offset == 1 {
        diagnostics.push(argument_error(
            "RM-CATALOG-SURF-DATA",
            "surf requires Z or X,Y,Z surface coordinates",
            1,
        ));
    }
    if let Some(first) = request.arguments.get(offset) {
        if !matches!(
            first.kind,
            ValueKindFact::Numeric(_) | ValueKindFact::Unknown
        ) {
            diagnostics.push(argument_error(
                "RM-CATALOG-SURF-NUMERIC",
                "surf coordinate data must be numeric",
                offset,
            ));
        }
    }
    finish_fixed(
        entry,
        request,
        ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        })),
        diagnostics,
    )
}
