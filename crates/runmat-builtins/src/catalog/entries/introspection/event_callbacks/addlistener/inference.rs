use crate::catalog::inference::argument_error;
use crate::BuiltinCatalogEntry;
use runmat_types::*;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if !matches!(request.arguments.len(), 3 | 4) {
        diagnostics.push(argument_error(
            "RM-ADDLISTENER-ARITY",
            "expected target, event or property name, optional property event and callback",
            request.arguments.len().saturating_sub(1),
        ));
    }
    if let Some(target) = request.arguments.first() {
        if !matches!(
            &target.kind,
            ValueKindFact::Unknown
                | ValueKindFact::Object(ObjectFact {
                    handle_semantics: None | Some(true),
                    ..
                })
        ) {
            diagnostics.push(argument_error(
                "RM-ADDLISTENER-TARGET",
                "target must be a handle object",
                0,
            ));
        }
    }
    let callback_index = if request.arguments.len() == 4 { 3 } else { 2 };
    for (index, name) in request
        .arguments
        .iter()
        .enumerate()
        .take(callback_index)
        .skip(1)
    {
        if !matches!(
            name.kind,
            ValueKindFact::Unknown | ValueKindFact::String | ValueKindFact::Character
        ) || (matches!(name.kind, ValueKindFact::String) && name.shape.is_definitely_nonscalar())
        {
            diagnostics.push(argument_error(
                "RM-ADDLISTENER-EVENT",
                "event name must be scalar text",
                index,
            ));
        }
    }
    if let Some(callback) = request.arguments.get(callback_index) {
        if !matches!(
            callback.kind,
            ValueKindFact::Unknown
                | ValueKindFact::Callable(_)
                | ValueKindFact::String
                | ValueKindFact::Character
        ) {
            diagnostics.push(argument_error(
                "RM-ADDLISTENER-CALLBACK",
                "callback must be callable or scalar text",
                callback_index,
            ));
        }
    }
    let mut contract = CallContract::fixed(vec![ValueFact::unknown(DynamicReason::RuntimeValue)]);
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    let mut result = infer_call(&contract, request);
    result.diagnostics.extend(diagnostics);
    result
}
