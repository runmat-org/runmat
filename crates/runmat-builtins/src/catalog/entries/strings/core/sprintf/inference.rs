use crate::{
    catalog::inference::{argument_error, finish_fixed_outputs},
    BuiltinCatalogEntry,
};
use runmat_types::{CallInference, CallRequest, ShapeFact, StorageFact, ValueFact, ValueKindFact};

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.is_empty() {
        diagnostics.push(argument_error(
            "RM-CATALOG-SPRINTF-ARITY",
            "sprintf requires formatSpec",
            0,
        ));
    }
    if let Some(input) = request.arguments.first() {
        if !matches!(
            input.kind,
            ValueKindFact::String | ValueKindFact::Character | ValueKindFact::Unknown
        ) {
            diagnostics.push(argument_error(
                "RM-CATALOG-SPRINTF-FORMAT",
                "sprintf requires scalar text formatSpec",
                0,
            ));
        }
    }
    finish_fixed_outputs(
        entry,
        request,
        vec![
            match request.arguments.first().map(|arg| &arg.kind) {
                Some(ValueKindFact::String) => ValueFact::scalar(ValueKindFact::String),
                Some(ValueKindFact::Character) => ValueFact::proven(
                    ValueKindFact::Character,
                    ShapeFact::from(vec![Some(1), None]),
                    StorageFact::Dense,
                ),
                _ => ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue),
            },
            ValueFact::proven(
                ValueKindFact::Character,
                ShapeFact::Ranked { rank: 2 },
                StorageFact::Dense,
            ),
        ],
        diagnostics,
    )
}
