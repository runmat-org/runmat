use crate::catalog::inference::{argument_error, finish_fixed};
use crate::BuiltinCatalogEntry;
use runmat_types::*;

#[derive(Clone, Copy)]
enum Operation {
    Construct,
    AddParameter,
    Required,
    Parse,
}

pub(super) fn construct(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    infer(request, entry, Operation::Construct)
}
pub(super) fn add_parameter(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    infer(request, entry, Operation::AddParameter)
}
pub(super) fn required(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    infer(request, entry, Operation::Required)
}
pub(super) fn parse(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    infer(request, entry, Operation::Parse)
}

fn infer(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    operation: Operation,
) -> CallInference {
    let mut diagnostics = Vec::new();
    let valid_arity = match operation {
        Operation::Construct => request.arguments.is_empty(),
        Operation::AddParameter => matches!(request.arguments.len(), 3 | 4),
        Operation::Required => matches!(request.arguments.len(), 2 | 3),
        // Only the live parser knows the positional prefix length.
        Operation::Parse => !request.arguments.is_empty(),
    };
    if !valid_arity {
        diagnostics.push(argument_error(
            "RM-INPUTPARSER-ARITY",
            "inputParser operation has invalid input arity",
            0,
        ));
    }
    let output = if matches!(operation, Operation::Construct) {
        ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(StaticClassIdentity::new("inputParser").owned()),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(true),
            }),
            ShapeFact::Scalar,
            StorageFact::Opaque,
        )
    } else {
        let mut receiver = request
            .arguments
            .first()
            .cloned()
            .unwrap_or_else(|| ValueFact::unknown(DynamicReason::RuntimeValue));
        if let ValueKindFact::Object(object) = &mut receiver.kind {
            // Both operations mutate the aliased handle. Old property facts
            // must not describe the post-publication Results generation.
            object.properties.clear();
            object.properties_complete = false;
        }
        receiver
    };
    finish_fixed(entry, request, output, diagnostics)
}
