use crate::{
    catalog::inference::{argument_error, finish_fixed},
    BuiltinCatalogEntry,
};
use runmat_types::*;
pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let typed_root = request
        .arguments
        .first()
        .and_then(|input| match &input.kind {
            ValueKindFact::Object(object) => Some((input, object)),
            _ => None,
        });
    for (index, input) in request.arguments.iter().enumerate() {
        if let Some((_, object)) = typed_root {
            let accepted = match index {
                0 => {
                    object.handle_semantics != Some(false)
                        && object
                            .runtime_class
                            .as_ref()
                            .is_none_or(|class| class.is(standard::FIGURE))
                        && input.shape.element_count().is_none_or(|count| count == 1)
                }
                1 => matches!(
                    input.kind,
                    ValueKindFact::Unknown | ValueKindFact::String | ValueKindFact::Character
                ),
                _ => false,
            };
            if !accepted
                || matches!(
                    input.residency,
                    ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
                )
            {
                diagnostics.push(argument_error(
                    "RM-CATALOG-CLF-TARGET",
                    "expected one app Figure and optional 'reset'",
                    index,
                ));
            }
            continue;
        }
        if !matches!(
            input.kind,
            ValueKindFact::Unknown
                | ValueKindFact::Numeric(_)
                | ValueKindFact::String
                | ValueKindFact::Character
        ) || input
            .numeric()
            .is_some_and(|n| n.domain == NumericDomain::Complex)
        {
            diagnostics.push(argument_error(
                "RM-CATALOG-CLF-TARGET",
                "expected figure numbers, all, or reset",
                index,
            ));
        }
    }
    let output = if typed_root.is_some() {
        // The handle stays live, but pre-clear properties do not necessarily
        // survive reset. Do not propagate their original inference facts.
        ValueFact::scalar(ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(standard::FIGURE.owned()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(true),
        }))
    } else if request
        .arguments
        .first()
        .is_some_and(|input| input.kind == ValueKindFact::Unknown)
    {
        ValueFact::unknown(DynamicReason::RuntimeValue)
    } else {
        // Legacy empty, singleton, multiple, and all forms return a handle/count.
        ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }))
    };
    finish_fixed(entry, request, output, diagnostics)
}
