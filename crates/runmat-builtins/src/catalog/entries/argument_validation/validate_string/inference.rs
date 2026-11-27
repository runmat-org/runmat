use super::super::inference::finish;
use crate::BuiltinCatalogEntry;
use runmat_types::*;
pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    // The matched text is a string scalar or a character vector, chosen by
    // the class of validStrings at run time.
    finish(
        request,
        entry,
        vec![ValueFact::unknown(DynamicReason::RuntimeValue)],
        Vec::new(),
    )
}
