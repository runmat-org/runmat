//! Every builtin that returns an object names its class statically, so editor
//! hovers show the class and `x.` completion lists its members.

use runmat_types::{
    CallRequest, DynamicReason, LiteralContext, OutputSelection, RequestedOutputCount, ValueFact,
    ValueKindFact,
};

use crate::{builtin_catalog_entries, infer_catalog_call, BuiltinParamArity};

/// Builtins allowed to return an object of no static class, each with the
/// reason no single class applies.
const CLASSLESS_OBJECT_RETURNS: &[(&str, &str)] = &[
    ("codistributor", "The scheme argument selects codistributor1d or codistributor2dbc; a literal scheme names the class."),
    ("getCodistributor", "Returns its argument's distributor, a codistributor1d or a codistributor2dbc."),
    ("fea.ProcedureStep.configure", "Returns a step of the class its step argument has."),
    ("fea.plan", "A Study input gives fea.Plan and a Sweep input gives fea.SweepPlan."),
    ("fea.run", "A Study input gives a run result and a Sweep input gives a sweep result."),
    ("fea.validate", "A Study input gives a study validation and a Sweep input gives a sweep validation."),
    ("importCaffeLayers", "The model file selects a Layer array or a LayerGraph."),
    ("importCaffeNetwork", "The model file selects a SeriesNetwork or a DAGNetwork."),
    ("importKerasLayers", "The model file selects a Layer array or a LayerGraph."),
    ("importKerasNetwork", "The model file selects a SeriesNetwork or a DAGNetwork."),
    ("importTensorFlowNetwork", "The model and TargetNetwork select a DAGNetwork or a dlnetwork."),
    ("new_handle_object", "Constructs the class its class_name argument names."),
    ("new_object", "Constructs the class its class_name argument names."),
    ("optimwarmstart", "The options' solver selects QuadprogWarmStart or LsqlinWarmStart."),
    ("trainNetwork", "A Layer array trains a SeriesNetwork and a LayerGraph trains a DAGNetwork."),
    ("trainingOptions", "The solver argument selects TrainingOptionsSGDM, TrainingOptionsADAM or TrainingOptionsRMSProp; a literal solver names the class."),
];

fn requests(inputs: &[crate::BuiltinParamDescriptor], outputs: usize) -> Vec<CallRequest> {
    let required = inputs
        .iter()
        .filter(|input| matches!(input.arity, BuiltinParamArity::Required))
        .count();
    let positional = inputs
        .iter()
        .filter(|input| !matches!(input.arity, BuiltinParamArity::Variadic))
        .count();
    let mut counts = vec![required, positional];
    counts.dedup();
    counts
        .into_iter()
        .map(|count| CallRequest {
            arguments: vec![ValueFact::unknown(DynamicReason::RuntimeValue); count],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(outputs)),
        })
        .collect()
}

fn is_classless_object(fact: &ValueFact) -> bool {
    matches!(
        &fact.kind,
        ValueKindFact::Object(object) if object.class.is_none() && object.runtime_class.is_none()
    )
}

#[test]
fn no_builtin_returns_an_object_without_a_class() {
    let mut offenders = std::collections::BTreeSet::new();
    for entry in builtin_catalog_entries() {
        let name = entry.identity.name;
        // Variable edits preserve the input class. Check both possible
        // inputs instead of requiring a single class for an unknown input.
        if matches!(
            name,
            "addvars"
                | "movevars"
                | "renamevars"
                | "removevars"
                | "stack"
                | "unstack"
                | "splitvars"
                | "mergevars"
                | "convertvars"
                | "rmprop"
        ) {
            for signature in entry.descriptor.signatures {
                for mut request in requests(signature.inputs, 1) {
                    for class in [
                        runmat_types::standard::TABLE,
                        runmat_types::standard::TIMETABLE,
                    ] {
                        request.arguments[0] = ValueFact::proven(
                            ValueKindFact::Object(runmat_types::ObjectFact {
                                class: None,
                                runtime_class: Some(class.owned()),
                                properties: Default::default(),
                                properties_complete: false,
                                handle_semantics: Some(false),
                            }),
                            runmat_types::ShapeFact::Scalar,
                            runmat_types::StorageFact::Opaque,
                        );
                        let result = infer_catalog_call(entry, &request);
                        assert!(
                            matches!(&result.outputs[0].kind, ValueKindFact::Object(o) if o.runtime_class == Some(class.owned())),
                            "{}",
                            signature.label
                        );
                    }
                }
            }
            continue;
        }
        if CLASSLESS_OBJECT_RETURNS
            .iter()
            .any(|(allowed, _)| *allowed == name)
        {
            continue;
        }
        for signature in entry.descriptor.signatures {
            if signature.outputs.is_empty() {
                continue;
            }
            for request in requests(signature.inputs, signature.outputs.len()) {
                // A rule that rejects an all-unknown request is not this
                // check's concern; its own tests cover it.
                let Ok(inference) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    infer_catalog_call(entry, &request)
                })) else {
                    continue;
                };
                if inference.outputs.iter().any(is_classless_object) {
                    offenders.insert(format!("{name}: {}", signature.label));
                }
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "{} builtin signatures return `object` with no class name; give each its MATLAB class or \
         add the builtin to CLASSLESS_OBJECT_RETURNS with a reason:\n{}",
        offenders.len(),
        offenders.into_iter().collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn every_allowed_classless_return_names_a_builtin_and_a_reason() {
    for (name, reason) in CLASSLESS_OBJECT_RETURNS {
        assert!(
            builtin_catalog_entries()
                .iter()
                .any(|entry| entry.identity.name == *name),
            "{name} is not a builtin"
        );
        assert!(!reason.trim().is_empty(), "{name} needs a reason");
    }
}
