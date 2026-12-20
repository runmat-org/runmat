//! Static inference for incidence.

use super::super::shared::{arity, graph_operand};
use crate::{catalog::inference::finish_fixed, BuiltinCatalogEntry};
use runmat_types::{CallInference, CallRequest};

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    arity(request, &mut diagnostics, 1, 1);
    graph_operand(request, &mut diagnostics, false);
    let mut output =
        super::super::shared::double_fact(runmat_types::ShapeFact::from(vec![None, None]));
    output.storage = runmat_types::StorageFact::Sparse;
    finish_fixed(entry, request, output, diagnostics)
}
