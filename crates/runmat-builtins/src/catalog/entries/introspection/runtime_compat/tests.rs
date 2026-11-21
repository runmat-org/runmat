use super::*;
use runmat_types::*;
#[test]
fn unknown_version_controls_remain_dynamic_inputs_with_logical_output() {
    let request = CallRequest {
        arguments: vec![
            ValueFact::unknown(DynamicReason::RuntimeValue),
            ValueFact::unknown(DynamicReason::RuntimeValue),
        ],
        literals: LiteralContext::default(),
        outputs: OutputSelection::new(RequestedOutputCount::One),
    };
    let result = inference::infer_ver_less_than(&request, &VER_LESS_THAN_CATALOG_ENTRY);
    assert!(result.diagnostics.is_empty());
    assert_eq!(result.outputs[0].kind, ValueKindFact::Logical);
}
#[test]
fn compatibility_forms_have_distinct_outputs_and_errors() {
    let zero = CallRequest {
        arguments: vec![],
        literals: LiteralContext::default(),
        outputs: OutputSelection::new(RequestedOutputCount::One),
    };
    assert_eq!(
        inference::infer_isdeployed(&zero, &ISDEPLOYED_CATALOG_ENTRY).outputs[0].kind,
        ValueKindFact::Logical
    );
    assert_eq!(
        inference::infer_version(&zero, &VERSION_CATALOG_ENTRY).outputs[0].kind,
        ValueKindFact::String
    );
    let release = crate::infer_catalog_call(&MATLAB_RELEASE_CATALOG_ENTRY, &zero);
    assert!(release.diagnostics.is_empty());
    let ValueKindFact::Object(info) = &release.outputs[0].kind else {
        panic!("release object");
    };
    assert_eq!(info.runtime_class, Some(standard::MATLAB_RELEASE.owned()));
    assert!(info.properties_complete);
    assert_eq!(
        info.properties.len(),
        standard::MATLAB_RELEASE_MEMBERS.len()
    );
    for name in ["Release", "Stage"] {
        assert_eq!(info.properties[name].kind, ValueKindFact::String);
    }
    assert!(matches!(
        &info.properties["Update"].kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real
        })
    ));
    let ValueKindFact::Object(date) = &info.properties["Date"].kind else {
        panic!("build date");
    };
    assert_eq!(date.runtime_class, Some(standard::DATETIME.owned()));
    let bad = CallRequest {
        arguments: vec![ValueFact::scalar(ValueKindFact::Logical)],
        ..zero
    };
    assert!(
        !inference::infer_ver_less_than(&bad, &VER_LESS_THAN_CATALOG_ENTRY)
            .diagnostics
            .is_empty()
    );

    let mut comparison = CallRequest {
        arguments: vec![
            ValueFact::scalar(ValueKindFact::String),
            ValueFact::scalar(ValueKindFact::String),
            ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                class: NumericClass::UInt64,
                domain: NumericDomain::Real,
            })),
        ],
        ..bad
    };
    let entry = &IS_MATLAB_RELEASE_OLDER_THAN_CATALOG_ENTRY;
    let accepted = crate::infer_catalog_call(entry, &comparison);
    assert!(accepted.diagnostics.is_empty());
    assert_eq!(accepted.outputs[0].kind, ValueKindFact::Logical);

    comparison.arguments[2].residency = ResidencyFact::Device { provider: None };
    let device = crate::infer_catalog_call(entry, &comparison);
    assert!(device.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RM.RELEASE_COMPARISON.UPDATE" && diagnostic.argument == Some(2)
    }));
    comparison.arguments[2].residency = ResidencyFact::Host;
    comparison.arguments[0].residency = ResidencyFact::Remote { pool: None };
    let remote = crate::infer_catalog_call(entry, &comparison);
    assert!(remote.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RM.RELEASE_COMPARISON.TEXT" && diagnostic.argument == Some(0)
    }));
}

#[test]
fn version_does_not_claim_two_outputs() {
    let request = CallRequest {
        arguments: vec![],
        literals: LiteralContext::default(),
        outputs: OutputSelection::new(RequestedOutputCount::Exactly(2)),
    };
    let result = inference::infer_version(&request, &VERSION_CATALOG_ENTRY);
    assert!(!result.diagnostics.is_empty());
}
