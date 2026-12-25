use crate::{catalog::inference::finish_fixed, BuiltinCatalogEntry};
use runmat_types::*;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    if entry.identity.name == "confusionchart" {
        let mut errors = Vec::new();
        let has_parent = matches!(request.arguments.first().map(|a| &a.kind),
            Some(ValueKindFact::Object(object)) if object.runtime_class.as_ref().is_some_and(|class| class.is(standard::FIGURE)));
        if !entry
            .descriptor
            .accepts_input_count(request.arguments.len() - usize::from(has_parent))
        {
            errors.push(crate::catalog::inference::argument_error(
                "RM-CATALOG-CONFUSIONCHART-ARITY",
                "provide counts or label vectors",
                0,
            ));
        }
        return finish_fixed(
            entry,
            request,
            ValueFact::proven(
                ValueKindFact::Object(ObjectFact {
                    class: None,
                    runtime_class: Some(standard::GRAPHICS_CONFUSION_MATRIX.owned()),
                    properties: Default::default(),
                    properties_complete: false,
                    handle_semantics: Some(true),
                }),
                ShapeFact::Scalar,
                StorageFact::Opaque,
            ),
            errors,
        );
    }
    // The table object, runtime variable selector, and chart property values
    // are admitted by the single runtime owner. Static facts do not assert a
    // particular grouping or resident transfer from a dynamic table value.
    crate::catalog::inference::finish_positional(
        entry,
        request,
        ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        })),
    )
}
