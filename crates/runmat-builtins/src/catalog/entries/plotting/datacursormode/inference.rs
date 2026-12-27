use crate::{
    catalog::inference::{argument_error, finish_fixed_outputs},
    BuiltinCatalogEntry,
};
use runmat_types::*;
pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let count = request.arguments.len();
    let mut diagnostics = Vec::new();
    if count > 2 {
        diagnostics.push(argument_error(
            "RM-CATALOG-DATACURSORMODE-ARITY",
            "unsupported datacursormode argument count",
            0,
        ));
    }
    let command = count == 2
        || (count == 1
            && (request.literals.literal_string_at(0).is_some()
                || matches!(
                    request.arguments[0].kind,
                    ValueKindFact::Character | ValueKindFact::String
                )));
    finish_fixed_outputs(
        entry,
        request,
        if command {
            vec![]
        } else {
            vec![ValueFact::unknown(DynamicReason::RuntimeValue)]
        },
        diagnostics,
    )
}
