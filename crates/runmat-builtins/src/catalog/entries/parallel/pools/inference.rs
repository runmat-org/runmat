//! Session-pool facts are owned by the pool identities, not the parallel-data router.

use crate::catalog::inference::{argument_error, finish_fixed, literal_text};
use crate::BuiltinCatalogEntry;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, ExecutionFact, ValueFact, ValueKindFact,
};

fn pool() -> ValueFact {
    ValueFact::scalar(ValueKindFact::Execution(ExecutionFact::Pool))
}

pub(super) fn infer_parpool(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let count = request.arguments.len();
    // The runtime matches AttachedFiles exactly. The normalized literal
    // accessor would erase the spelling needed for that distinction.
    let bad_option = count > 2
        && request
            .literals
            .literal_args
            .get(count - 2)
            .and_then(literal_text)
            .is_some_and(|name| name != "AttachedFiles");
    let diagnostics = if !entry.descriptor.accepts_input_count(count) || bad_option {
        vec![argument_error(
            "RM-CATALOG-PARPOOL-ARITY",
            "parpool accepts a pool kind, worker count, and one AttachedFiles option",
            2,
        )]
    } else {
        Vec::new()
    };
    finish_fixed(entry, request, pool(), diagnostics)
}

pub(super) fn infer_background_pool(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let diagnostics = if request.arguments.is_empty() {
        Vec::new()
    } else {
        vec![argument_error(
            "RM-CATALOG-BACKGROUNDPOOL-ARITY",
            "backgroundPool takes no inputs",
            0,
        )]
    };
    finish_fixed(entry, request, pool(), diagnostics)
}

pub(super) fn infer_gcp(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = if request.arguments.len() > 1 {
        vec![argument_error(
            "RM-CATALOG-GCP-ARITY",
            "gcp accepts no arguments or the option 'nocreate'",
            1,
        )]
    } else if request.arguments.len() == 1
        && request
            .literals
            .literal_string_at(0)
            .is_some_and(|option| option.trim() != "nocreate")
    {
        vec![argument_error(
            "RM-CATALOG-GCP-OPTION",
            "gcp accepts only the option 'nocreate'",
            0,
        )]
    } else {
        Vec::new()
    };
    // With an argument, the only valid result depends on session state: a pool
    // handle or an empty double matrix. No single exact fact represents both.
    let output = if request.arguments.is_empty() {
        pool()
    } else {
        ValueFact::unknown(DynamicReason::RuntimeValue)
    };
    finish_fixed(entry, request, output, diagnostics)
}

pub(super) fn infer_composite(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() > 2 {
        diagnostics.push(argument_error(
            "RM-CATALOG-COMPOSITE-ARITY",
            "Composite accepts an optional pool and worker selection",
            2,
        ));
    }
    for (i, input) in request.arguments.iter().enumerate() {
        let valid = match input.kind {
            ValueKindFact::Unknown => true,
            ValueKindFact::Execution(ExecutionFact::Pool) => i == 0,
            ValueKindFact::Numeric(_) => {
                i + 1 == request.arguments.len()
                    && input.shape.element_count().is_none_or(|n| n == 1 || n == 2)
            }
            _ => false,
        };
        if !valid {
            diagnostics.push(argument_error("RM-CATALOG-COMPOSITE-INPUT","Expected a pool followed by an optional worker count or range, or a worker selection alone",i));
        }
    }
    finish_fixed(
        entry,
        request,
        ValueFact::unknown(DynamicReason::RuntimeValue),
        diagnostics,
    )
}

pub(super) fn infer_constant(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 1 {
        diagnostics.push(argument_error(
            "RM-CATALOG-CONSTANT-ARITY",
            "The data constructor takes one input",
            0,
        ));
    }
    let value = ValueFact::scalar(ValueKindFact::Object(runmat_types::ObjectFact {
        class: None,
        runtime_class: Some(runmat_types::standard::POOL_CONSTANT.owned()),
        properties: request
            .arguments
            .first()
            .map(|arg| ("Value".into(), arg.clone()))
            .into_iter()
            .collect(),
        properties_complete: true,
        handle_semantics: Some(false),
    }));
    finish_fixed(entry, request, value, diagnostics)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::entries::parallel::pools::{GCP_CATALOG_ENTRY, PARPOOL_CATALOG_ENTRY};
    use runmat_types::{
        EffectKind, LiteralContext, LiteralValue, OutputSelection, RequestedOutputCount,
    };

    fn request(arguments: Vec<ValueFact>, literals: Vec<LiteralValue>) -> CallRequest {
        CallRequest {
            arguments,
            literals: LiteralContext::new(literals),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(1)),
        }
    }

    #[test]
    fn pool_creation_has_an_exact_handle_and_inspection_stays_dynamic() {
        let created = infer_parpool(&request(Vec::new(), Vec::new()), &PARPOOL_CATALOG_ENTRY);
        assert_eq!(
            created.outputs[0].kind,
            ValueKindFact::Execution(ExecutionFact::Pool)
        );
        let automatic = infer_gcp(&request(Vec::new(), Vec::new()), &GCP_CATALOG_ENTRY);
        assert_eq!(
            automatic.outputs[0].kind,
            ValueKindFact::Execution(ExecutionFact::Pool)
        );
        assert!(automatic.effects.0.contains(&EffectKind::EnvironmentWrite));
        let inspected = infer_gcp(
            &request(
                vec![ValueFact::unknown(DynamicReason::RuntimeValue)],
                vec![LiteralValue::String("nocreate".into())],
            ),
            &GCP_CATALOG_ENTRY,
        );
        assert_eq!(inspected.outputs[0].kind, ValueKindFact::Unknown);
        assert!(inspected.diagnostics.is_empty());
    }

    #[test]
    fn known_invalid_pool_forms_are_diagnosed() {
        let unknown = ValueFact::unknown(DynamicReason::RuntimeValue);
        for name in ["NotARealOption", "attachedfiles", "AttachedFiles "] {
            let inferred = infer_parpool(
                &request(
                    vec![unknown.clone(); 3],
                    vec![LiteralValue::Unknown, LiteralValue::String(name.into())],
                ),
                &PARPOOL_CATALOG_ENTRY,
            );
            let [diagnostic] = inferred.diagnostics.as_slice() else {
                panic!("expected one diagnostic for {name:?}");
            };
            assert_eq!(diagnostic.code, "RM-CATALOG-PARPOOL-ARITY");
        }
        for attached in [
            LiteralValue::String("AttachedFiles".into()),
            LiteralValue::Character("AttachedFiles".into()),
            LiteralValue::Keyword("AttachedFiles".into()),
        ] {
            for arity in [2, 3, 4] {
                let mut literals = vec![LiteralValue::Unknown; arity];
                literals[arity - 2] = attached.clone();
                let inferred = infer_parpool(
                    &request(vec![unknown.clone(); arity], literals),
                    &PARPOOL_CATALOG_ENTRY,
                );
                assert!(
                    inferred.diagnostics.is_empty(),
                    "{:?}",
                    inferred.diagnostics
                );
            }
        }
        assert!(!infer_gcp(
            &request(vec![unknown], vec![LiteralValue::String("create".into())]),
            &GCP_CATALOG_ENTRY,
        )
        .diagnostics
        .is_empty());
    }
}

pub(super) fn infer_data_queue(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let diagnostics = if matches!(request.arguments.len(), 0) {
        vec![]
    } else {
        vec![argument_error(
            "RM-CATALOG-DATA_QUEUE-ARITY",
            "Invalid argument count for parallel.pool.DataQueue",
            0,
        )]
    };
    crate::catalog::inference::finish_fixed_outputs(
        entry,
        request,
        vec![ValueFact::scalar(ValueKindFact::Object(
            runmat_types::ObjectFact {
                class: None,
                runtime_class: Some(runmat_types::standard::DATA_QUEUE.owned()),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(true),
            },
        ))],
        diagnostics,
    )
}
pub(super) fn infer_pollable_queue(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let diagnostics = if matches!(request.arguments.len(), 0 | 2) {
        vec![]
    } else {
        vec![argument_error(
            "RM-CATALOG-POLLABLE_QUEUE-ARITY",
            "Invalid argument count for parallel.pool.PollableDataQueue",
            0,
        )]
    };
    crate::catalog::inference::finish_fixed_outputs(
        entry,
        request,
        vec![ValueFact::scalar(ValueKindFact::Object(
            runmat_types::ObjectFact {
                class: None,
                runtime_class: Some(runmat_types::standard::POLLABLE_QUEUE.owned()),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(true),
            },
        ))],
        diagnostics,
    )
}
pub(super) fn infer_queue_send(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let diagnostics = if matches!(request.arguments.len(), 2) {
        vec![]
    } else {
        vec![argument_error(
            "RM-CATALOG-QUEUE_SEND-ARITY",
            "Invalid argument count for send",
            0,
        )]
    };
    crate::catalog::inference::finish_fixed_outputs(entry, request, vec![], diagnostics)
}
pub(super) fn infer_queue_poll(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let diagnostics = if matches!(request.arguments.len(), 1 | 2) {
        vec![]
    } else {
        vec![argument_error(
            "RM-CATALOG-QUEUE_POLL-ARITY",
            "Invalid argument count for poll",
            0,
        )]
    };
    crate::catalog::inference::finish_fixed_outputs(
        entry,
        request,
        vec![
            ValueFact::unknown(DynamicReason::RuntimeValue),
            ValueFact::unknown(DynamicReason::RuntimeValue),
        ],
        diagnostics,
    )
}
pub(super) fn infer_queue_after_each(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let diagnostics = if matches!(request.arguments.len(), 2) {
        vec![]
    } else {
        vec![argument_error(
            "RM-CATALOG-QUEUE_AFTER_EACH-ARITY",
            "Invalid argument count for afterEach",
            0,
        )]
    };
    crate::catalog::inference::finish_fixed_outputs(
        entry,
        request,
        vec![ValueFact::unknown(DynamicReason::RuntimeValue)],
        diagnostics,
    )
}

pub(super) fn infer_store(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let signature = &entry.descriptor.signatures[0];
    let diagnostics = if request.arguments.len() == signature.inputs.len() {
        vec![]
    } else {
        vec![argument_error(
            "RM-CATALOG-STORE-ARITY",
            format!("Expected {}", signature.label),
            0,
        )]
    };
    crate::catalog::inference::finish_fixed_outputs(
        entry,
        request,
        vec![ValueFact::unknown(DynamicReason::RuntimeValue); signature.outputs.len()],
        diagnostics,
    )
}
