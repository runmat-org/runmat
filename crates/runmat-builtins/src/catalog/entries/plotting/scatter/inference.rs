use crate::BuiltinCatalogEntry;
use runmat_types::*;
pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut result = super::super::coordinate_inference::infer(
        request,
        entry,
        super::super::coordinate_inference::Handles::Scalar,
    );
    if result.diagnostics.is_empty() {
        for fact in &mut result.outputs {
            fact.kind = ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(
                    if entry.identity.name == "bubblechart" {
                        standard::GRAPHICS_BUBBLE_CHART
                    } else {
                        standard::GRAPHICS_SCATTER
                    }
                    .owned(),
                ),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(true),
            });
            fact.storage = StorageFact::Opaque;
        }
    }
    result
}
