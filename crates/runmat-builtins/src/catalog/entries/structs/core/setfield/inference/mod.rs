mod path;

use crate::catalog::inference::finish_fixed;
use crate::BuiltinCatalogEntry;
use runmat_types::{CallInference, CallRequest};

pub(in crate::catalog) fn infer(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let (output, diagnostics) = if entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        path::infer(request)
    } else {
        (
            runmat_types::ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue),
            vec![crate::catalog::argument_error(
                "RM-SETFIELD-ARITY",
                "setfield requires a target, a field path and a value",
                request.arguments.len(),
            )],
        )
    };
    finish_fixed(entry, request, output, diagnostics)
}
