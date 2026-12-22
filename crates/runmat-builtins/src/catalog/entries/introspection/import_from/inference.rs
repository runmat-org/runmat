use crate::catalog::inference::argument_error;
use crate::BuiltinCatalogEntry;
use runmat_types::*;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut contract = CallContract::dynamic(DynamicReason::RuntimeValue);
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    let mut result = infer_call(&contract, request);
    if entry.identity.name == "design_run" {
        if request.arguments.len().is_multiple_of(2) {
            result.diagnostics.push(argument_error(
                "RM-DESIGN-RUN-ARITY",
                "design_run expects a design and name/value pairs",
                0,
            ));
        } else if let Some(output) = result.outputs.first_mut() {
            if let ValueKindFact::Object(obj) = &request.arguments[0].kind {
                output.kind = ValueKindFact::Object(ObjectFact {
                    properties: Default::default(),
                    properties_complete: false,
                    ..obj.clone()
                });
            }
        }
        return result;
    }
    if request.arguments.len() == 1 {
        let path = request.literals.literal_string_at(0).unwrap_or_default();
        let class = match path.rsplit('.').next() {
            Some("circuit") => Some("design.Circuit"),
            Some("fea") => Some("design.Study"),
            Some("part") => Some("design.Part"),
            Some("assembly") => Some("design.Assembly"),
            _ => None,
        };
        if let (Some(name), Some(output)) = (class, result.outputs.first_mut()) {
            output.kind = ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: ClassIdentity::new(name).ok(),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(false),
            });
        }
    }
    if request.arguments.is_empty() {
        result.diagnostics.push(argument_error(
            "RM-IMPORT-FROM-ARITY",
            "an import names the file it reads",
            0,
        ));
    }
    result
}
