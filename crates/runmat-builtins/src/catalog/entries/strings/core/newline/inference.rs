use crate::{
    catalog::inference::{argument_error, finish_fixed},
    BuiltinCatalogEntry,
};
use runmat_types::{CallInference, CallRequest, ShapeFact, StorageFact, ValueFact, ValueKindFact};

fn character_output() -> ValueFact {
    ValueFact::proven(
        ValueKindFact::Character,
        ShapeFact::from(vec![Some(1), Some(1)]),
        StorageFact::Dense,
    )
}

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = if request.arguments.is_empty() {
        vec![]
    } else {
        vec![argument_error(
            "RM-CATALOG-NEWLINE-ARITY",
            "newline takes no inputs",
            0,
        )]
    };
    finish_fixed(entry, request, character_output(), diagnostics)
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_types::{LiteralContext, OutputSelection};
    #[test]
    fn newline_infers_one_dense_character_and_rejects_arguments() {
        let entry = &super::super::NEWLINE_CATALOG_ENTRY;
        let request = CallRequest {
            arguments: vec![],
            literals: LiteralContext::default(),
            outputs: OutputSelection::default(),
        };
        let valid = infer(&request, entry);
        let output = &valid.outputs[0];
        assert_eq!(output.kind, ValueKindFact::Character);
        assert_eq!(output.shape.known_dims(), Some(vec![Some(1), Some(1)]));
        assert_eq!(output.storage, StorageFact::Dense);
        assert!(valid.diagnostics.is_empty());
        let invalid = CallRequest {
            arguments: vec![ValueFact::scalar(ValueKindFact::String)],
            ..request
        };
        assert!(infer(&invalid, entry)
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "RM-CATALOG-NEWLINE-ARITY"));
    }
}
