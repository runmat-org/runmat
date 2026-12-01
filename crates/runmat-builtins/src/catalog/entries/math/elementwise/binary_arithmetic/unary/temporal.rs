use super::*;

pub(super) fn temporal_infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut output = request
        .arguments
        .first()
        .cloned()
        .unwrap_or_else(|| ValueFact::unknown(DynamicReason::RuntimeValue));
    if entry.identity.name.starts_with("table.") || entry.identity.name.starts_with("timetable.") {
        if let ValueKindFact::Object(object) = &mut output.kind {
            // Variable methods may promote classes or alter inner widths.
            object.properties.clear();
            object.properties_complete = false;
        }
    } else if matches!(&output.kind, ValueKindFact::Object(object)
        if object.runtime_class.as_ref().is_some_and(is_elapsed_class))
    {
        output.alias = AliasFact::Unknown;
    }
    let mut contract = CallContract::fixed(vec![output]);
    contract.effects = entry.contract.effect_set();
    let mut result = infer_call(&contract, request);
    if request.arguments.len() != 1 {
        result
            .diagnostics
            .push(crate::catalog::inference::argument_error(
                "RM.TEMPORAL_UNARY.ARITY",
                "expected one temporal receiver",
                0,
            ));
    }
    if let Some(input) = request.arguments.first() {
        let expected = entry
            .identity
            .name
            .split('.')
            .next()
            .expect("method class name");
        let invalid = match &input.kind {
            ValueKindFact::Unknown => false,
            ValueKindFact::Object(object) => object
                .runtime_class
                .as_ref()
                .is_some_and(|class| class.display_name() != expected),
            _ => true,
        };
        if invalid {
            result
                .diagnostics
                .push(crate::catalog::inference::argument_error(
                    "RM.TEMPORAL_UNARY.CLASS",
                    "incorrect temporal receiver class",
                    0,
                ));
        }
    }
    result
}

macro_rules! temporal_entry {
    ($entry:ident, $descriptor:ident, $name:literal, $label:literal, $minus:literal) => {
        pub const $descriptor: BuiltinDescriptor = BuiltinDescriptor {
            signatures: &[BuiltinSignatureDescriptor { label: $label, inputs: INPUTS, outputs: OUTPUTS }],
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: BuiltinCompletionPolicy::MethodOnly,
            errors: &[BuiltinErrorDescriptor { code: "RM.TEMPORAL_UNARY.INVALID_INPUT", identifier: Some("RunMat:UnaryTemporal:InvalidInput"), when: "Receiver class or real temporal component storage is invalid.", message: "unary temporal operation: invalid receiver or component storage" }],
        };
        pub const $entry: BuiltinCatalogEntry = BuiltinCatalogEntry {
            identity: BuiltinCatalogIdentity { name: $name },
            descriptor: &$descriptor,
            documentation: BuiltinDocumentation {
                title: Some($name), slug: Some($name), summary: "Apply unary arithmetic to a temporal array.",
                description: "Unary plus preserves the temporal value. Unary minus negates every stored temporal component while preserving shape, class, Format and other metadata. Exact replacement retains the existing class declaration and managed allocation ownership.",
                sections: &[],
                ..documentation($name, $minus)
            },
            contract: BuiltinContractDeclaration { maturity: BuiltinContractMaturity::Complete, inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(temporal_infer)), ..UPLUS_CATALOG_ENTRY.contract },
            integer_capabilities: &[],
            integer_audit: Some(&BuiltinIntegerAuditDescriptor { kind: BuiltinIntegerAuditKind::NotApplicable, canonical_builtin: None, notes: "The unary receiver is a duration or calendarDuration object with real floating temporal component storage. Native integer inputs are not temporal aliases." }),
            placement: BuiltinPlacementContract { distributed: BuiltinDistributedPolicy::Unsupported, ..UPLUS_CATALOG_ENTRY.placement },
            ..UPLUS_CATALOG_ENTRY
        };
    };
}
temporal_entry!(
    DURATION_UPLUS_CATALOG_ENTRY,
    DURATION_UPLUS_DESCRIPTOR,
    "duration.uplus",
    "C = uplus(durationArray)",
    false
);
temporal_entry!(
    DURATION_UMINUS_CATALOG_ENTRY,
    DURATION_UMINUS_DESCRIPTOR,
    "duration.uminus",
    "C = uminus(durationArray)",
    true
);
temporal_entry!(
    CALENDAR_DURATION_UPLUS_CATALOG_ENTRY,
    CALENDAR_DURATION_UPLUS_DESCRIPTOR,
    "calendarDuration.uplus",
    "C = uplus(calendarDurationArray)",
    false
);
temporal_entry!(
    CALENDAR_DURATION_UMINUS_CATALOG_ENTRY,
    CALENDAR_DURATION_UMINUS_DESCRIPTOR,
    "calendarDuration.uminus",
    "C = uminus(calendarDurationArray)",
    true
);
