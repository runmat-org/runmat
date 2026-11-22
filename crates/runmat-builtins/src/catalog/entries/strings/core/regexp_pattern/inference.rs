use crate::{catalog::inference::finish_fixed, BuiltinCatalogEntry};
use runmat_types::{CallInference, CallRequest};

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics =
        super::super::pattern::facts::first_text_input_diagnostics(request, "regexpPattern");
    let arity = request.arguments.len();
    if arity == 0 || arity.is_multiple_of(2) || arity > 9 {
        diagnostics.push(crate::catalog::inference::argument_error(
            "RM.REGEXP_PATTERN.ARITY",
            "regexpPattern requires an expression and optional name-value pairs",
            0,
        ));
    }
    finish_fixed(
        entry,
        request,
        super::super::pattern::facts::regexp_pattern_fact(),
        diagnostics,
    )
}
