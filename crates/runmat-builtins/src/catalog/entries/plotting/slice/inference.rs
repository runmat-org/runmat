use crate::{
    catalog::inference::{argument_error, finish_fixed},
    BuiltinCatalogEntry,
};
use runmat_types::*;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        diagnostics.push(argument_error("RM-CATALOG-SLICE-ARITY", "slice requires volume data and three slice coordinates, with optional grid, axes and method", 0));
    }
    // The output is a native graphics receiver, never a fabricated numeric
    // handle fact. Data/control interpretation belongs to the runtime parser.
    finish_fixed(
        entry,
        request,
        ValueFact::unknown(DynamicReason::RuntimeValue),
        diagnostics,
    )
}
