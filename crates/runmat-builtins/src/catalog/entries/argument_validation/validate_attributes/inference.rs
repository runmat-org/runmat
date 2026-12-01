use super::super::inference::finish;
use crate::BuiltinCatalogEntry;
use runmat_types::*;
pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    // The result sequence is always empty; validation outcomes depend on values.
    finish(request, entry, vec![], Vec::new())
}
