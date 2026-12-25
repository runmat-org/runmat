use crate::{
    catalog::inference::{argument_error, finish_fixed_outputs},
    BuiltinCatalogEntry,
};
use runmat_types::*;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let name = entry.identity.name;
    let count = request.arguments.len();
    let valid = match name {
        "settings" => count == 0,
        "addGroup" | "addSetting" => entry.descriptor.accepts_input_count(count),
        "removeGroup" | "removeSetting" | "hasGroup" | "hasSetting" => count == 2,
        _ => count == 1,
    };
    let diagnostics = if valid {
        vec![]
    } else {
        vec![argument_error(
            "RM-CATALOG-SETTINGS-ARITY",
            "invalid settings argument count",
            count.saturating_sub(1),
        )]
    };
    let outputs = if name.starts_with("clear") || name.starts_with("remove") {
        vec![]
    } else if name.starts_with("has") {
        vec![ValueFact::proven(
            ValueKindFact::Logical,
            ShapeFact::Scalar,
            StorageFact::Dense,
        )]
    } else {
        let class = if name == "addSetting" {
            "matlab.settings.Setting"
        } else {
            "matlab.settings.SettingsGroup"
        };
        vec![ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(ClassIdentity::from(class)),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(true),
            }),
            ShapeFact::Scalar,
            StorageFact::Opaque,
        )]
    };
    finish_fixed_outputs(entry, request, outputs, diagnostics)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn receiver_facts_remain_opaque_and_removal_has_no_status_output() {
        let request = |arguments: usize, outputs: usize| CallRequest {
            arguments: vec![ValueFact::unknown(DynamicReason::RuntimeValue); arguments],
            literals: LiteralContext::new(vec![]),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(outputs)),
        };
        let root = infer(&request(0, 1), &super::super::SETTINGS_CATALOG_ENTRY);
        let ValueKindFact::Object(object) = &root.outputs[0].kind else {
            panic!("root object")
        };
        assert_eq!(
            object.runtime_class,
            Some(ClassIdentity::from("matlab.settings.SettingsGroup"))
        );
        assert_eq!(object.handle_semantics, Some(true));
        assert!(object.properties.is_empty());
        assert!(!object.properties_complete);
        let removed = infer(&request(2, 0), &super::super::REMOVE_SETTING_CATALOG_ENTRY);
        assert!(removed.outputs.is_empty());
        assert!(removed.diagnostics.is_empty());
        let invalid = infer(&request(3, 1), &super::super::ADD_SETTING_CATALOG_ENTRY);
        assert!(!invalid.diagnostics.is_empty());
        let creation = infer(&request(2, 1), &super::super::ADD_SETTING_CATALOG_ENTRY);
        assert!(creation.effects.0.contains(&EffectKind::HostCallback));
        assert!(creation.effects.0.contains(&EffectKind::Unknown));
        let active = infer(
            &request(1, 1),
            &super::super::HAS_ACTIVE_VALUE_CATALOG_ENTRY,
        );
        assert!(matches!(active.outputs[0].kind, ValueKindFact::Logical));
        assert_eq!(active.outputs[0].shape, ShapeFact::Scalar);
        assert!(!active.effects.0.contains(&EffectKind::EnvironmentWrite));
        assert!(!infer(
            &request(0, 1),
            &super::super::HAS_ACTIVE_VALUE_CATALOG_ENTRY
        )
        .diagnostics
        .is_empty());
    }
}
