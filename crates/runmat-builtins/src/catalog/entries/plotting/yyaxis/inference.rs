use crate::{
    catalog::inference::{argument_error, finish_fixed_outputs, possible_axes_target},
    BuiltinCatalogEntry,
};
use runmat_types::*;
pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut errors = vec![];
    let n = request.arguments.len();
    if !entry.descriptor.accepts_input_count(n) {
        errors.push(argument_error(
            "RM-CATALOG-YYAXIS-ARITY",
            "yyaxis requires a side with an optional leading axes handle",
            n.min(2),
        ));
    } else {
        if n == 2 && !possible_axes_target(&request.arguments[0]) {
            errors.push(argument_error(
                "RM-CATALOG-YYAXIS-TARGET",
                "yyaxis requires a scalar axes target",
                0,
            ));
        }
        let side = &request.arguments[n - 1];
        if !matches!(
            side.kind,
            ValueKindFact::Unknown | ValueKindFact::Character | ValueKindFact::String
        ) || request
            .literals
            .literal_string_at(n - 1)
            .is_some_and(|s| !s.eq_ignore_ascii_case("left") && !s.eq_ignore_ascii_case("right"))
        {
            errors.push(argument_error(
                "RM-CATALOG-YYAXIS-SIDE",
                "yyaxis requires 'left' or 'right'",
                n - 1,
            ));
        }
    }
    finish_fixed_outputs(entry, request, vec![], errors)
}
