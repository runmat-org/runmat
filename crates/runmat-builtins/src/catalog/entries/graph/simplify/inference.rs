//! Static inference for simplify.

use super::super::shared::{arity, graph_operand};
use crate::{catalog::inference::finish_fixed_outputs, BuiltinCatalogEntry};
use runmat_types::{CallInference, CallRequest};

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if let Some(expr) = request
        .arguments
        .first()
        .filter(|v| v.kind == runmat_types::ValueKindFact::Symbolic)
    {
        arity(request, &mut diagnostics, 1, 1);
        return finish_fixed_outputs(entry, request, vec![expr.clone()], diagnostics);
    }
    arity(request, &mut diagnostics, 1, 5);
    graph_operand(request, &mut diagnostics, false);
    let mut output = request.arguments.first().cloned().unwrap_or_else(|| {
        runmat_types::ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue)
    });
    if let runmat_types::ValueKindFact::Object(ref mut object) = output.kind {
        object.properties.clear();
        object.properties_complete = false;
    }
    finish_fixed_outputs(
        entry,
        request,
        vec![
            output,
            super::super::shared::double_fact(runmat_types::ShapeFact::from(vec![None, Some(1)])),
            super::super::shared::double_fact(runmat_types::ShapeFact::from(vec![None, Some(1)])),
        ],
        diagnostics,
    )
}
