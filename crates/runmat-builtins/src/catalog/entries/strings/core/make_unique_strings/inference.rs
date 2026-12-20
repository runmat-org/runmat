use super::super::genvarname::inference::{invalid_text, name_output};
use crate::{
    catalog::inference::{argument_error, finish_fixed_outputs},
    BuiltinCatalogEntry,
};
use runmat_types::*;
pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if !(1..=3).contains(&request.arguments.len()) {
        diagnostics.push(argument_error(
            "RM-CATALOG-MAKE-UNIQUE-STRINGS-ARITY",
            "Expected one to three inputs",
            0,
        ));
    }
    for (i, arg) in request.arguments.iter().take(1).enumerate() {
        if invalid_text(arg, i == 0) {
            diagnostics.push(argument_error(
                "RM-CATALOG-MAKE-UNIQUE-STRINGS-TEXT",
                "Expected a character vector, cell array of character vectors or string array",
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
