//! Static inference for adjacency.

use super::super::shared::{arity, double_fact, graph_operand};
use crate::{catalog::inference::finish_fixed, BuiltinCatalogEntry};
use runmat_types::{CallInference, CallRequest, ShapeFact};

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    arity(request, &mut diagnostics, 1, 2);
    graph_operand(request, &mut diagnostics, false);
    let mut result = double_fact(ShapeFact::from(vec![None, None]));
    result.storage = runmat_types::StorageFact::Sparse;
    finish_fixed(entry, request, result, diagnostics)
}
