use crate::catalog::inference::argument_error;
use crate::BuiltinCatalogEntry;
use runmat_types::*;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut contract =
        CallContract::fixed(vec![ValueFact::unknown(DynamicReason::DynamicDispatch)]);
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    let mut result = infer_call(&contract, request);
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        result.diagnostics.push(argument_error(
            "RM-SWITCH-CASE-ARITY",
            "switch case test requires the switch value and one case value",
            request.arguments.len(),
        ));
    }
    result
}
