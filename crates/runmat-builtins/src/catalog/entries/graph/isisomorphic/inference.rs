//! Static inference for isisomorphic.

use super::super::shared::{arity, graph_operand};
use crate::{catalog::inference::finish_fixed, BuiltinCatalogEntry};
use runmat_types::{CallInference, CallRequest};

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    arity(request, &mut diagnostics, 2, 6);
    graph_operand(request, &mut diagnostics, false);
    if request
        .arguments
        .get(1)
        .is_some_and(|v| !super::super::shared::possibly_graph_object(v, false))
    {
        diagnostics.push(crate::catalog::inference::argument_error(
            "RM-CATALOG-GRAPH-OBJECT",
            "expected second graph or digraph",
            1,
        ));
    }
    if matches!(request.arguments.len(), 3 | 5) {
        diagnostics.push(crate::catalog::inference::argument_error(
            "RM-CATALOG-GRAPH-ARITY",
            "expected name-value pairs",
            request.arguments.len() - 1,
        ));
    }
    let output = runmat_types::ValueFact::proven(
        runmat_types::ValueKindFact::Logical,
        runmat_types::ShapeFact::Scalar,
        runmat_types::StorageFact::Scalar,
    );
    finish_fixed(entry, request, output, diagnostics)
}
