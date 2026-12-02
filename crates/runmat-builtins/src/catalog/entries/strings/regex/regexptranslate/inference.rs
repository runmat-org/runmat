use crate::catalog::inference::argument_error;
use crate::BuiltinCatalogEntry;
use runmat_types::*;
pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if !(2..=3).contains(&request.arguments.len()) {
        diagnostics.push(argument_error(
            "RM-CATALOG-REGEXPTRANSLATE-ARITY",
            "regexptranslate requires an operation, text and, for 'flexible', an expression",
            request.arguments.len(),
        ));
    }
    // The result has the class of str: char row, cell or string array.
    let mut contract = CallContract::fixed(vec![ValueFact::unknown(DynamicReason::RuntimeValue)]);
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    let mut result = infer_call(&contract, request);
    result.dynamic_outputs = request.outputs.requested.known_count().is_none();
    result.diagnostics.extend(diagnostics);
    result
}
