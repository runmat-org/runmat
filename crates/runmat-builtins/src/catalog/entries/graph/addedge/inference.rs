//! Static inference for addedge.

use super::super::shared::{arity, graph_operand};
use crate::{catalog::inference::finish_fixed, BuiltinCatalogEntry};
use runmat_types::{CallInference, CallRequest};

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    arity(request, &mut diagnostics, 2, 4);
    graph_operand(request, &mut diagnostics, false);
    if request.arguments.len() >= 3 {
        super::super::shared::node_list_selector(request, &mut diagnostics, 1);
        super::super::shared::node_list_selector(request, &mut diagnostics, 2);
    }
    let mut output = request.arguments.first().cloned().unwrap_or_else(|| {
        runmat_types::ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue)
    });
    if let runmat_types::ValueKindFact::Object(ref mut object) = output.kind {
        object.properties.clear();
        object.properties_complete = false;
    }
    finish_fixed(entry, request, output, diagnostics)
}
