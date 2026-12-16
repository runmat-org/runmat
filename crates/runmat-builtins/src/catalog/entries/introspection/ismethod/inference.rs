use crate::{
    catalog::inference::{argument_error, finish_fixed_outputs},
    BuiltinCatalogEntry,
};
use runmat_types::*;
pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    infer_member(request, entry, false)
}

pub(super) fn infer_property(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    infer_member(request, entry, true)
}

fn infer_member(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    property: bool,
) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 2 {
        diagnostics.push(argument_error(
            if property {
                "RM-CATALOG-ISPROP-ARITY"
            } else {
                "RM-CATALOG-ISMETHOD-ARITY"
            },
            "unsupported number of input arguments",
            request.arguments.len(),
        ));
    }
    if let Some(input) = request.arguments.get(1) {
        if !matches!(input.kind, ValueKindFact::Unknown)
            && match input.kind {
                ValueKindFact::String => input.shape.element_count().is_some_and(|n| n != 1),
                ValueKindFact::Character => {
                    !crate::catalog::inference::possible_character_row(&input.shape)
                }
                _ => true,
            }
        {
            diagnostics.push(argument_error(
                if property {
                    "RM-CATALOG-ISPROP-INPUT"
                } else {
                    "RM-CATALOG-ISMETHOD-INPUT"
                },
                if property {
                    "property name requires scalar row text"
                } else {
                    "method name requires scalar row text"
                },
                1,
            ));
        }
    }
    let mut result = ValueFact::scalar(ValueKindFact::Logical);
    if property {
        result.shape = request
            .arguments
            .first()
            .map_or(ShapeFact::Unknown, |value| value.shape.clone());
    }
    let outputs = vec![result];
    finish_fixed_outputs(entry, request, outputs, diagnostics)
}
