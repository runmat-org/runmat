use crate::{catalog::inference::argument_error, BuiltinCatalogEntry};
use runmat_types::{infer_call, CallContract, CallInference, CallRequest};

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    use runmat_types::{
        standard::{UNIT_TEST_RUNNER, UNIT_TEST_SUITE},
        ValueKindFact,
    };
    if let [suite] = request.arguments.as_slice() {
        let suite_receiver = matches!(&suite.kind, ValueKindFact::Object(object)
            if object.runtime_class.as_ref().is_some_and(|class| class.is(UNIT_TEST_SUITE)));
        if suite_receiver {
            return crate::catalog::inference::infer_catalog_call(
                &crate::TEST_SUITE_RUN_CATALOG_ENTRY,
                request,
            );
        }
        let unresolved_receiver = matches!(&suite.kind, ValueKindFact::Unknown)
            || matches!(&suite.kind, ValueKindFact::Object(object) if object.runtime_class.is_none());
        if unresolved_receiver && request.outputs.requested.known_count() != Some(0) {
            // A successful value-producing call selects the TestSuite arm.
            // Keep possible script effects until the operand is known.
            let mut result = crate::catalog::inference::infer_catalog_call(
                &crate::TEST_SUITE_RUN_CATALOG_ENTRY,
                request,
            );
            result.effects.0.extend(entry.contract.effect_set().0);
            result.capabilities.0.extend(entry.contract.capability_set().0);
            return result;
        }
    }
    if let [runner, _suite] = request.arguments.as_slice() {
        let possible_runner = match &runner.kind {
            ValueKindFact::Unknown => true,
            ValueKindFact::Object(object) => object
                .runtime_class
                .as_ref()
                .is_none_or(|class| class.is(UNIT_TEST_RUNNER)),
            _ => false,
        };
        if possible_runner {
            return crate::catalog::inference::infer_catalog_call(
                &crate::TEST_RUNNER_RUN_CATALOG_ENTRY,
                request,
            );
        }
    }
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 1 {
        diagnostics.push(argument_error(
            "RM-CATALOG-RUN-ARITY",
            "run requires one script path",
            0,
        ));
    }
    if let Some(path) = request.arguments.first() {
        if !matches!(path.kind, runmat_types::ValueKindFact::Unknown)
            && !super::super::text_input::scalar(path)
        {
            diagnostics.push(argument_error(
                "RM-CATALOG-RUN-SCRIPT",
                "run expects a character row or string scalar",
                0,
            ));
        }
    }
    let mut contract = CallContract::fixed(Vec::new());
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    let mut result = infer_call(&contract, request);
    diagnostics.append(&mut result.diagnostics);
    result.diagnostics = diagnostics;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_types::*;

    #[test]
    fn unknown_source_preserves_dynamic_effects_without_invented_outputs() {
        let request = CallRequest {
            arguments: vec![ValueFact::unknown(DynamicReason::RuntimeValue)],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(0)),
        };
        let result = infer(&request, &super::super::RUN_CATALOG_ENTRY);
        assert!(result.diagnostics.is_empty());
        assert!(result.outputs.is_empty());
        assert!(result.effects.0.contains(&EffectKind::Unknown));
        assert!(result.effects.0.contains(&EffectKind::WorkspaceWrite));
    }

    #[test]
    fn rejects_known_invalid_paths_and_requested_outputs() {
        let request = CallRequest {
            arguments: vec![ValueFact::scalar(ValueKindFact::Logical)],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        };
        let result = infer(&request, &super::super::RUN_CATALOG_ENTRY);
        assert!(result.diagnostics.len() >= 2);
    }

    #[test]
    fn unknown_kind_with_row_shape_can_still_be_text() {
        let request = CallRequest {
            arguments: vec![ValueFact::proven(
                ValueKindFact::Unknown,
                ShapeFact::from(vec![Some(1), Some(5)]),
                StorageFact::Unknown,
            )],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(0)),
        };
        assert!(infer(&request, &super::super::RUN_CATALOG_ENTRY)
            .diagnostics
            .is_empty());
    }

    #[test]
    fn two_argument_run_selects_the_test_runner_contract() {
        let runner = ValueFact::scalar(ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(standard::UNIT_TEST_RUNNER.owned()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(true),
        }));
        let request = CallRequest {
            arguments: vec![runner, ValueFact::unknown(DynamicReason::RuntimeValue)],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        };
        let result = infer(&request, &super::super::RUN_CATALOG_ENTRY);
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(matches!(
            &result.outputs[0].kind,
            ValueKindFact::Object(result)
                if result.runtime_class.as_ref().is_some_and(|class| class.display_name() == "matlab.unittest.TestResult")
        ));
        assert!(!result.effects.0.contains(&EffectKind::WorkspaceWrite));
        let unresolved_suite = CallRequest {
            arguments: vec![ValueFact::unknown(DynamicReason::RuntimeValue)],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        };
        let result = infer(&unresolved_suite, &super::super::RUN_CATALOG_ENTRY);
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert_eq!(result.outputs.len(), 1);
        assert!(result.effects.0.contains(&EffectKind::WorkspaceWrite));

        let suite = ValueFact::scalar(ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(standard::UNIT_TEST_SUITE.owned()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(false),
        }));
        let selected_suite = CallRequest {
            arguments: vec![suite],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        };
        let result = infer(&selected_suite, &super::super::RUN_CATALOG_ENTRY);
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(matches!(
            &result.outputs[0].kind,
            ValueKindFact::Object(result)
                if result.runtime_class.as_ref().is_some_and(|class| class.display_name() == "matlab.unittest.TestResult")
        ));
        assert!(!result.effects.0.contains(&EffectKind::WorkspaceWrite));
    }

    #[test]
    fn canonical_semantics_preserve_dynamic_workspace_execution() {
        let entry = crate::builtin_catalog_entry_by_name("run").unwrap();
        let semantics = entry.legacy_semantics();
        assert_eq!(
            semantics.workspace_effect,
            Some(crate::BuiltinWorkspaceEffect::LoadsExternalBindings)
        );
        assert!(semantics.effects.workspace);
        assert!(semantics.effects.filesystem);
        assert!(semantics.effects.unknown);
        assert!(crate::builtin_semantics_for_name("run").is_none());
    }
}
