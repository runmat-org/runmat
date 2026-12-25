use crate::catalog::inference::{argument_error, finish_fixed};
use crate::BuiltinCatalogEntry;
use runmat_types::{
    CallInference, CallRequest, ObjectFact, ShapeFact, StaticClassIdentity, StorageFact, ValueFact,
    ValueKindFact,
};
use std::collections::BTreeMap;

fn object(class: StaticClassIdentity, properties: BTreeMap<String, ValueFact>) -> ValueFact {
    ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(class.owned()),
            properties,
            properties_complete: true,
            handle_semantics: (class == runmat_types::standard::UNIT_TEST_EVENTUALLY)
                .then_some(true),
        }),
        ShapeFact::Scalar,
        StorageFact::Opaque,
    )
}

pub(super) fn is_equal_to(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = if request.arguments.len() == 1 {
        Vec::new()
    } else {
        vec![argument_error(
            "RM-TESTING-IS-EQUAL-TO-ARITY",
            "IsEqualTo currently requires exactly one expected value",
            0,
        )]
    };
    let expected = request
        .arguments
        .first()
        .cloned()
        .unwrap_or_else(|| ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue));
    let properties = BTreeMap::from([("Expected".into(), expected)]);
    finish_fixed(
        entry,
        request,
        object(runmat_types::standard::UNIT_TEST_IS_EQUAL_TO, properties),
        diagnostics,
    )
}

fn boolean_constraint(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    class: StaticClassIdentity,
) -> CallInference {
    let diagnostics = if request.arguments.is_empty() {
        Vec::new()
    } else {
        vec![argument_error(
            "RM-TESTING-BOOLEAN-CONSTRAINT-ARITY",
            "This constraint accepts no inputs",
            0,
        )]
    };
    finish_fixed(entry, request, object(class, BTreeMap::new()), diagnostics)
}

pub(super) fn is_true(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    boolean_constraint(request, entry, runmat_types::standard::UNIT_TEST_IS_TRUE)
}

pub(super) fn is_false(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    boolean_constraint(request, entry, runmat_types::standard::UNIT_TEST_IS_FALSE)
}

pub(super) fn is_finite(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    boolean_constraint(request, entry, runmat_types::standard::UNIT_TEST_IS_FINITE)
}

fn named(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    class: StaticClassIdentity,
    field: &str,
) -> CallInference {
    let arity = if class == runmat_types::standard::UNIT_TEST_EVENTUALLY {
        entry
            .descriptor
            .accepts_input_count(request.arguments.len())
    } else {
        request.arguments.len() == 1
    };
    let diagnostics = if arity {
        Vec::new()
    } else {
        vec![argument_error(
            "RM-TESTING-CONSTRAINT-ARITY",
            "Expected a constraint argument and any complete option pairs",
            0,
        )]
    };
    let unknown = || ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue);
    let mut properties = BTreeMap::from([(field.into(), unknown())]);
    if class == runmat_types::standard::UNIT_TEST_EVENTUALLY {
        properties.insert("FinalReturnValue".into(), unknown());
    }
    finish_fixed(entry, request, object(class, properties), diagnostics)
}

pub(super) fn is_of_class(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    named(
        request,
        entry,
        runmat_types::standard::UNIT_TEST_IS_OF_CLASS,
        "Class",
    )
}
pub(super) fn has_field(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    named(
        request,
        entry,
        runmat_types::standard::UNIT_TEST_HAS_FIELD,
        "Field",
    )
}
pub(super) fn eventually(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    named(
        request,
        entry,
        runmat_types::standard::UNIT_TEST_EVENTUALLY,
        "Timeout",
    )
}
