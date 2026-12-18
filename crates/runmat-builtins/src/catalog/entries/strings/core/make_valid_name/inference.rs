use super::super::genvarname::inference::{invalid_text, name_output};
use crate::{
    catalog::inference::{argument_error, finish_fixed_outputs},
    BuiltinCatalogEntry,
};
use runmat_types::*;
pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len().is_multiple_of(2) {
        diagnostics.push(argument_error(
            "RM-CATALOG-MAKE-VALID-NAME-ARITY",
            "Expected text followed by name-value pairs",
            0,
        ));
    }
    for (i, arg) in request.arguments.iter().enumerate() {
        if invalid_text(arg, i == 0) {
            diagnostics.push(argument_error(
                "RM-CATALOG-MAKE-VALID-NAME-TEXT",
                "Expected text input and scalar text options",
                i,
            ));
        }
    }
    let names = name_output(request);
    let flags = match &names.kind {
        ValueKindFact::Character => ValueFact::scalar(ValueKindFact::Logical),
        ValueKindFact::Unknown => ValueFact::unknown(DynamicReason::RuntimeValue),
        _ => ValueFact::proven(ValueKindFact::Logical, names.shape.clone(), names.storage),
    };
    finish_fixed_outputs(entry, request, vec![names, flags], diagnostics)
}
