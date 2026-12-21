use std::collections::BTreeMap;

use runmat_hir::{CallableIdentity, FunctionId};
use runmat_types::{
    infer_call, CallContract, CallInference, CallRequest, DynamicReason, LiteralContext,
    LiteralValue, OutputSelection, ValueFact, ValueKindFact, ValueSequenceFact,
};

use crate::analysis::dataflow;
use crate::{MirCall, MirCallArg, MirCallee, MirOperand, MirSequenceLocalId};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FunctionSummary {
    pub outputs: Vec<ValueFact>,
    /// Additional return facts for exact argument contexts. Only the diagnostic
    /// analysis populates these; generic/executable summaries keep them empty.
    pub contextual_outputs: Vec<ContextualOutputs>,
    pub outputs_complete: bool,
    pub variadic_outputs: bool,
    pub effects: runmat_types::EffectSet,
    pub capabilities: runmat_types::CapabilitySet,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ContextualOutputs {
    pub arguments: Vec<ValueFact>,
    pub outputs: Vec<ValueFact>,
}

/// Flow analysis depends on the summaries it actually consults, including
/// functions used through handles, futures and nested expressions.
pub(crate) trait SummaryLookup {
    fn get(&self, id: &FunctionId) -> Option<&FunctionSummary>;
}
impl SummaryLookup for BTreeMap<FunctionId, FunctionSummary> {
    fn get(&self, id: &FunctionId) -> Option<&FunctionSummary> {
        BTreeMap::get(self, id)
    }
}

pub(crate) fn infer_mir_call(
    call: &MirCall,
    facts: &[Option<ValueFact>],
    sequences: &BTreeMap<MirSequenceLocalId, ValueSequenceFact>,
    literals: &[LiteralValue],
    summaries: &dyn SummaryLookup,
    selection: OutputSelection,
) -> CallInference {
    let arguments = call
        .args
        .iter()
        .flat_map(|argument| argument_facts(argument, facts, sequences, summaries))
        .collect();
    infer_mir_call_with_arguments(call, facts, arguments, literals, summaries, selection)
}

pub(crate) fn argument_facts(
    argument: &MirCallArg,
    facts: &[Option<ValueFact>],
    sequences: &BTreeMap<MirSequenceLocalId, ValueSequenceFact>,
    summaries: &dyn SummaryLookup,
) -> Vec<ValueFact> {
    match argument {
        MirCallArg::CapturedSequence(id) => {
            let sequence = sequences
                .get(id)
                .cloned()
                .unwrap_or_else(ValueSequenceFact::dynamic);
            if sequence.outputs.is_empty() && sequence.variadic {
                vec![ValueFact::unknown(DynamicReason::RuntimeValue)]
            } else {
                sequence.outputs
            }
        }
        MirCallArg::Single(operand)
        | MirCallArg::Expansion(
            crate::MirExpansionSource::ReturnedOutputs(operand)
            | crate::MirExpansionSource::Member { base: operand, .. },
        ) => vec![operand_fact(operand, facts, summaries)],
        MirCallArg::Expansion(source) => vec![operand_fact(source.base(), facts, summaries)],
    }
}

pub(crate) fn infer_mir_call_with_arguments(
    call: &MirCall,
    facts: &[Option<ValueFact>],
    arguments: Vec<ValueFact>,
    literals: &[LiteralValue],
    summaries: &dyn SummaryLookup,
    selection: OutputSelection,
) -> CallInference {
    let request = CallRequest {
        arguments,
        literals: LiteralContext::new(literals.to_vec()),
        outputs: selection,
    };

    if let Some(function) = bound_function(call) {
        if let Some(summary) = summaries.get(&function) {
            let outputs = summary
                .contextual_outputs
                .iter()
                .find(|context| context.arguments == request.arguments)
                .map_or(&summary.outputs, |context| &context.outputs);
            return infer_call(
                &CallContract {
                    outputs: outputs.clone(),
                    variadic_output: (summary.variadic_outputs || !summary.outputs_complete)
                        .then(|| Box::new(ValueFact::unknown(DynamicReason::RuntimeValue))),
                    maximum_outputs: (summary.outputs_complete && !summary.variadic_outputs)
                        .then_some(summary.outputs.len()),
                    effects: summary.effects.clone(),
                    capabilities: summary.capabilities.clone(),
                    dynamic_reason: (!summary.outputs_complete || summary.variadic_outputs)
                        .then_some(DynamicReason::RuntimeValue),
                },
                &request,
            );
        }
    }

    if let Some(name) = catalog_builtin_name(call) {
        // Runtime dispatch gives an instance method on the first argument
        // priority over a builtin of the same name. For a typed receiver, use
        // the corresponding contract before applying primitive restrictions.
        if !name.contains('.') {
            if request
                .arguments
                .first()
                .is_some_and(|fact| matches!(fact.kind, ValueKindFact::Exception(_)))
            {
                if let Some(entry) = runmat_builtins::builtin_catalog_entry_for_class_method(
                    &runmat_types::standard::MEXCEPTION.owned(),
                    &name.as_str().into(),
                ) {
                    return runmat_builtins::infer_catalog_call(entry, &request);
                }
            }
            if let Some(ValueFact {
                kind: ValueKindFact::Object(receiver),
                ..
            }) = request.arguments.first()
            {
                if let Some(entry) = receiver.runtime_class.as_ref().and_then(|class| {
                    runmat_builtins::builtin_catalog_entry_for_class_method(
                        class,
                        &name.as_str().into(),
                    )
                }) {
                    return runmat_builtins::infer_catalog_call(entry, &request);
                }
            }
        }
        if let Some(entry) = runmat_builtins::builtin_catalog_entry_by_name(&name) {
            if matches!(
                entry.contract.maturity,
                runmat_builtins::BuiltinContractMaturity::LegacyResolver
            ) {
                if let Some(mut inference) = super::infer_legacy_builtin(&name, &request) {
                    inference.effects.0.extend(entry.contract.effect_set().0);
                    inference
                        .capabilities
                        .0
                        .extend(entry.contract.capability_set().0);
                    return inference;
                }
            }
            return runmat_builtins::infer_catalog_call(entry, &request);
        }
    }
    if let Some(name) = static_name(call) {
        if let Some(inference) = super::infer_legacy_builtin(&name, &request) {
            return inference;
        }
    }

    if let MirCallee::Dynamic(operand) = &call.callee {
        if let ValueKindFact::Callable(callable) = operand_fact(operand, facts, summaries).kind {
            return runmat_builtins::infer_callable_call(&callable, &request);
        }
    }

    // Unknown output geometry alone does not describe an unresolved target's
    // effects. Preserve dynamic dispatch even when a producer supplies a
    // narrower coarse declaration for the call site.
    let mut contract = CallContract::dynamic(DynamicReason::UnresolvedCallable);
    contract.effects.0.insert(runmat_types::EffectKind::Unknown);
    infer_call(&contract, &request)
}

fn catalog_builtin_name(call: &MirCall) -> Option<String> {
    match &call.callee {
        MirCallee::Static(CallableIdentity::Builtin(builtin)) if !builtin.0.is_empty() => {
            Some(builtin.0.clone())
        }
        _ => None,
    }
}

fn bound_function(call: &MirCall) -> Option<FunctionId> {
    match &call.callee {
        MirCallee::Static(
            CallableIdentity::BoundFunction(function)
            | CallableIdentity::AnonymousFunction(function),
        ) => Some(*function),
        _ => None,
    }
}

fn static_name(call: &MirCall) -> Option<String> {
    match &call.callee {
        MirCallee::Static(identity) => identity.display_name(),
        MirCallee::SuperConstructor { super_class, .. } => {
            Some(super_class.display_name().to_owned())
        }
        MirCallee::SuperMethod { method, .. } => Some(method.display_name().to_owned()),
        MirCallee::Dynamic(_) => None,
    }
}

fn operand_fact(
    operand: &MirOperand,
    facts: &[Option<ValueFact>],
    summaries: &dyn SummaryLookup,
) -> ValueFact {
    match operand {
        MirOperand::Local(local) => facts
            .get(local.0)
            .and_then(Clone::clone)
            .unwrap_or_else(dynamic_value),
        MirOperand::Constant(constant) => dataflow::constant_fact(constant),
        MirOperand::FunctionHandle(identity) => {
            let summary = match identity {
                CallableIdentity::BoundFunction(function)
                | CallableIdentity::AnonymousFunction(function) => summaries.get(function),
                _ => None,
            };
            ValueFact::scalar(ValueKindFact::Callable(runmat_types::CallableFact {
                identity: Some(identity.clone()),
                capabilities: summary
                    .map_or_else(Default::default, |summary| summary.capabilities.clone()),
                parameters: Vec::new(),
                parameters_complete: false,
                outputs: summary.map_or_else(Vec::new, |summary| summary.outputs.clone()),
                outputs_complete: summary.is_some_and(|summary| summary.outputs_complete),
                variadic_inputs: true,
                variadic_outputs: summary.is_none_or(|summary| summary.variadic_outputs),
                captures: Vec::new(),
                captures_complete: false,
            }))
        }
    }
}

fn dynamic_value() -> ValueFact {
    ValueFact::unknown(DynamicReason::Unspecified)
}
