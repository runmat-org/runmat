//! Static inference for isdag.

use super::super::shared::{arity, graph_operand};
use crate::{catalog::inference::finish_fixed, BuiltinCatalogEntry};
use runmat_types::{CallInference, CallRequest};

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    arity(request, &mut diagnostics, 1, 1);
    graph_operand(request, &mut diagnostics, true);
    let output = runmat_types::ValueFact::proven(
        runmat_types::ValueKindFact::Logical,
        runmat_types::ShapeFact::Scalar,
        runmat_types::StorageFact::Scalar,
    );
    finish_fixed(entry, request, output, diagnostics)
}
