use crate::{
    catalog::inference::{argument_error, finish_fixed_outputs},
    BuiltinCatalogEntry,
};
use runmat_types::*;
pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    for (index, input) in request.arguments.iter().enumerate() {
        if !matches!(input.kind, ValueKindFact::Unknown)
            && (crate::catalog::inference::known_invalid_text_scalar(input)
                || !matches!(input.kind, ValueKindFact::String | ValueKindFact::Character))
        {
            diagnostics.push(argument_error(
                "RM-CATALOG-DBSTATUS-TEXT",
                "expected scalar row text",
                index,
            ));
        }
    }
    let outputs = vec![ValueFact::proven(
        ValueKindFact::Struct(StructFact::array(
            [
                "name",
                "file",
                "line",
                "anonymous",
                "expression",
                "cond",
                "identifier",
            ]
            .into_iter()
            .map(|field| {
                (
                    field.into(),
                    ValueFact::unknown(DynamicReason::RuntimeValue),
                )
            })
            .collect(),
            true,
            Vec::new(),
            false,
        )),
        ShapeFact::from(vec![None, Some(1)]),
        StorageFact::Dense,
    )];
    finish_fixed_outputs(entry, request, outputs, diagnostics)
}
