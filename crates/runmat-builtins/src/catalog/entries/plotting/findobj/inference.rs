use crate::{
    catalog::inference::{argument_error, finish_fixed_outputs},
    BuiltinCatalogEntry,
};
use runmat_types::*;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    for (index, argument) in request.arguments.iter().enumerate() {
        if matches!(
            argument.residency,
            ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
        ) {
            diagnostics.push(argument_error(
                "RM-CATALOG-FINDOBJ-RESIDENCY",
                "search roots, controls, and property values must be host graphics metadata",
                index,
            ));
        }
    }
    let first = request.arguments.first();
    let mut app_root = false;
    let mut unknown_root = false;
    if let Some(first) = first {
        let invalid = match &first.kind {
            ValueKindFact::Object(object) => {
                app_root = true;
                object.handle_semantics == Some(false)
                    || first.shape.element_count().is_some_and(|count| count != 1)
                    || object.runtime_class.as_ref().is_some_and(|class| {
                        !class.is(standard::FIGURE)
                            && standard::app_control_graphics_leaf(class).is_none()
                    })
            }
            ValueKindFact::Unknown => {
                unknown_root = true;
                false
            }
            ValueKindFact::Logical | ValueKindFact::Callable(_) | ValueKindFact::Foreign(_) => true,
            _ => false,
        };
        if invalid {
            diagnostics.push(argument_error(
                "RM-CATALOG-FINDOBJ-ROOT",
                "first argument must be a graphics root or a text predicate",
                0,
            ));
        }
        if first
            .numeric()
            .is_some_and(|number| number.domain == NumericDomain::Complex)
        {
            diagnostics.push(argument_error(
                "RM-CATALOG-FINDOBJ-ROOT",
                "graphics root handles must be real",
                0,
            ));
        }
    }
    let mut output = if !diagnostics.is_empty() {
        ValueFact::unknown(DynamicReason::UnsupportedRepresentation)
    } else if unknown_root {
        ValueFact::unknown(DynamicReason::RuntimeValue)
    } else {
        let kind = if app_root {
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: None,
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(true),
            })
        } else {
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            })
        };
        let mut value = ValueFact::proven(
            kind,
            ShapeFact::Unknown,
            if app_root {
                StorageFact::Unknown
            } else {
                StorageFact::Dense
            },
        );
        value.certainty = CertaintyFact::Dynamic(DynamicReason::RuntimeValue);
        value
    };
    output.residency = ResidencyFact::Host;
    finish_fixed_outputs(entry, request, vec![output], diagnostics)
}
