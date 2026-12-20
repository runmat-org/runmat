use std::collections::BTreeMap;

use runmat_hir::{FunctionId, Span};
use runmat_types::{DynamicReason, LiteralValue, RangeStepFact, ValueFact, ValueKindFact};

use crate::{MirOperand, MirOutputTarget, MirRvalue};

use crate::analysis::engine::FlowState;

use super::call::{argument_facts, infer_mir_call_with_arguments};
use super::{
    collective_fact, distributed_fact, infer_binary_operator, infer_unary_operator, FunctionSummary,
};
use crate::analysis::workspace_effect::{
    expansion_exposes_current_workspace, exposes_current_workspace,
};

pub(crate) fn infer_rvalue(
    value: &MirRvalue,
    state: &mut FlowState,
    summaries: &BTreeMap<FunctionId, FunctionSummary>,
    span: Span,
    diagnostics: &mut Vec<crate::MirDiagnostic>,
) -> ValueFact {
    if !matches!(value, MirRvalue::Call(_)) && exposes_current_workspace(value) {
        // A contextual selector or dotted preparation can mutate a source
        // binding between evaluation steps. The ordinary single-snapshot
        // inference below cannot prove a value across that boundary.
        state.invalidate_current_workspace_bindings();
        return dynamic_value();
    }
    match value {
        MirRvalue::Use(MirOperand::FunctionHandle(identity)) => {
            function_handle_fact(identity, summaries)
        }
        MirRvalue::Aggregate {
            kind,
            row_lengths,
            elements,
        } => {
            let inference =
                infer_aggregate_with_summaries(kind, row_lengths, elements, state, summaries);
            append_inference_diagnostics(
                &inference.diagnostics,
                span,
                "aggregate-contract",
                diagnostics,
            );
            inference.fact
        }
        MirRvalue::Future {
            function,
            requested_outputs,
            ..
        } => {
            let output = summaries.get(function).map_or_else(
                runmat_types::ValueSequenceFact::dynamic,
                |summary| {
                    let mut outputs = summary.outputs.clone();
                    if let Some(count) = requested_outputs.known_count() {
                        outputs.truncate(count);
                    }
                    runmat_types::ValueSequenceFact {
                        outputs,
                        variadic: requested_outputs.known_count().is_none()
                            && summary.variadic_outputs,
                    }
                },
            );
            ValueFact::scalar(ValueKindFact::Execution(
                runmat_types::ExecutionFact::Future {
                    output,
                    state: runmat_types::FutureStateFact::Lazy,
                },
            ))
        }
        MirRvalue::ExternalFuture { .. } => ValueFact::scalar(ValueKindFact::Execution(
            runmat_types::ExecutionFact::Future {
                output: runmat_types::ValueSequenceFact::dynamic(),
                state: runmat_types::FutureStateFact::Lazy,
            },
        )),
        MirRvalue::Spawn(operand) => {
            let output = match operand_fact_with_summaries(operand, state, summaries).kind {
                ValueKindFact::Execution(runmat_types::ExecutionFact::Future {
                    output, ..
                })
                | ValueKindFact::Execution(runmat_types::ExecutionFact::Task { output, .. }) => {
                    output.first_or_else(|| ValueFact::unknown(DynamicReason::RuntimeValue))
                }
                ValueKindFact::Callable(callable) => callable
                    .outputs
                    .first()
                    .cloned()
                    .unwrap_or_else(dynamic_value),
                _ => dynamic_value(),
            };
            ValueFact::scalar(ValueKindFact::Execution(
                runmat_types::ExecutionFact::Task {
                    output: runmat_types::ValueSequenceFact::single(output),
                    spawn_safety: runmat_types::SpawnSafetyFact::RequiresIsolation,
                },
            ))
        }
        MirRvalue::Call(_) => {
            infer_rvalue_outputs(value, state, summaries, None, span, diagnostics)
                .into_iter()
                .next()
                .unwrap_or_else(dynamic_value)
        }
        MirRvalue::Index { base, .. }
            if matches!(
                operand_fact_with_summaries(base, state, summaries).kind,
                ValueKindFact::Callable(_)
            ) =>
        {
            infer_rvalue_outputs(value, state, summaries, None, span, diagnostics)
                .into_iter()
                .next()
                .unwrap_or_else(dynamic_value)
        }
        MirRvalue::Index { base, indexing } => {
            let inference = crate::analysis::dataflow::indexed_value_inference(
                &operand_fact_with_summaries(base, state, summaries),
                indexing,
                &super::index_selectors(indexing, state),
            );
            append_inference_diagnostics(
                &inference.diagnostics,
                span,
                "fact-inference",
                diagnostics,
            );
            inference.fact
        }
        MirRvalue::Distributed(operation) => distributed_fact(operation, state),
        MirRvalue::Collective(operation) => collective_fact(operation, state),
        MirRvalue::Binary(left, operator, right) => {
            let inference = infer_binary_operator(
                *operator,
                operand_fact_with_summaries(left, state, summaries),
                operand_fact_with_summaries(right, state, summaries),
                [operand_literal(left, state), operand_literal(right, state)],
            );
            append_inference_diagnostics(
                &inference.diagnostics,
                span,
                "operator-contract",
                diagnostics,
            );
            inference.fact
        }
        MirRvalue::Unary(operator, operand) => {
            let inference = infer_unary_operator(
                *operator,
                operand_fact_with_summaries(operand, state, summaries),
                operand_literal(operand, state),
            );
            append_inference_diagnostics(
                &inference.diagnostics,
                span,
                "operator-contract",
                diagnostics,
            );
            inference.fact
        }
        MirRvalue::Range { start, step, end } => {
            let numeric = |operand: &MirOperand| {
                runmat_types::LiteralContext::numeric_from_literal(&operand_literal(operand, state))
            };
            let step = step.as_ref().map_or(RangeStepFact::Implicit, |operand| {
                numeric(operand).map_or(RangeStepFact::Unknown, RangeStepFact::Known)
            });
            let inference = runmat_types::infer_range(numeric(start), step, numeric(end));
            append_inference_diagnostics(
                &inference.diagnostics,
                span,
                "fact-inference",
                diagnostics,
            );
            inference.fact
        }
        _ => {
            let inference =
                crate::analysis::dataflow::simple_rvalue_inference(value, &state.value_facts());
            append_inference_diagnostics(
                &inference.diagnostics,
                span,
                "fact-inference",
                diagnostics,
            );
            inference.fact
        }
    }
}

fn infer_aggregate_with_summaries(
    kind: &crate::MirAggregateKind,
    row_lengths: &[usize],
    elements: &[crate::MirAggregateElement],
    state: &FlowState,
    summaries: &BTreeMap<FunctionId, FunctionSummary>,
) -> runmat_types::FactInference {
    let mut offset = 0usize;
    let mut rows = Vec::with_capacity(row_lengths.len());
    for &length in row_lengths {
        let Some(end) = offset.checked_add(length) else {
            return runmat_types::FactInference::exact(dynamic_value());
        };
        let Some(row) = elements.get(offset..end) else {
            return runmat_types::FactInference::exact(dynamic_value());
        };
        rows.push(
            row.iter()
                .map(|element| {
                    element.operand().map_or_else(dynamic_value, |operand| {
                        operand_fact_with_summaries(operand, state, summaries)
                    })
                })
                .collect::<Vec<_>>(),
        );
        offset = end;
    }
    if offset != elements.len() {
        return runmat_types::FactInference::exact(dynamic_value());
    }
    match kind {
        crate::MirAggregateKind::Tensor => runmat_types::infer_tensor_aggregate(&rows),
        crate::MirAggregateKind::Cell => runmat_types::infer_cell_aggregate(&rows),
    }
}

pub(crate) fn infer_expansion_sequence(
    source: &crate::MirExpansionSource,
    state: &FlowState,
    summaries: &BTreeMap<FunctionId, FunctionSummary>,
) -> runmat_types::SequenceFactInference {
    if expansion_exposes_current_workspace(source) {
        return runmat_types::SequenceFactInference::exact(
            runmat_types::ValueSequenceFact::dynamic(),
        );
    }
    match source {
        crate::MirExpansionSource::SubscriptChain(chain) => {
            crate::analysis::dataflow::infer_subscript_chain_sequence(chain, &state.value_facts())
        }
        crate::MirExpansionSource::CellContents { base, indexing } => {
            runmat_types::infer_index_sequence(
                &operand_fact_with_summaries(base, state, summaries),
                indexing.kind,
                &super::index_selectors(indexing, state),
                indexing.result_context,
            )
        }
        crate::MirExpansionSource::Member { base, member } => runmat_types::infer_member_sequence(
            &operand_fact_with_summaries(base, state, summaries),
            member,
        ),
        crate::MirExpansionSource::DynamicMember { .. }
        | crate::MirExpansionSource::ReturnedOutputs(_) => {
            runmat_types::SequenceFactInference::exact(runmat_types::ValueSequenceFact::dynamic())
        }
    }
}

pub(crate) fn infer_rvalue_outputs(
    value: &MirRvalue,
    state: &mut FlowState,
    summaries: &BTreeMap<FunctionId, FunctionSummary>,
    targets: Option<&crate::MirOutputTargetList>,
    span: Span,
    diagnostics: &mut Vec<crate::MirDiagnostic>,
) -> Vec<ValueFact> {
    if !matches!(value, MirRvalue::Call(_)) && exposes_current_workspace(value) {
        state.invalidate_current_workspace_bindings();
        return vec![dynamic_value()];
    }
    if let MirRvalue::Distributed(operation) = value {
        if let Some(sequence) = super::distributed_output_sequence(operation) {
            return sequence.outputs;
        }
    }
    if let MirRvalue::Index { base, .. } = value {
        if let ValueKindFact::Callable(callable) =
            operand_fact_with_summaries(base, state, summaries).kind
        {
            let requested = targets.map_or(runmat_types::RequestedOutputCount::One, |targets| {
                targets.requested_outputs
            });
            let mut selection = runmat_types::OutputSelection::new(requested);
            if let Some(targets) = targets {
                // A sequence destination has runtime width, so later target
                // offsets are not statically known. Keep discard facts only
                // across the proven fixed-width prefix.
                for (index, target) in targets.targets.iter().enumerate() {
                    match target {
                        MirOutputTarget::Discard => {
                            selection.discarded.insert(index);
                        }
                        MirOutputTarget::Sequence(_) => break,
                        MirOutputTarget::Place(_) => {}
                    }
                }
            }
            let inference = runmat_types::infer_call(
                &callable.call_contract(DynamicReason::RuntimeValue),
                &runmat_types::CallRequest {
                    arguments: Vec::new(),
                    literals: Default::default(),
                    outputs: selection,
                },
            );
            append_inference_diagnostics(
                &inference.diagnostics,
                span,
                "callable-index-contract",
                diagnostics,
            );
            return inference.outputs;
        }
    }
    let MirRvalue::Call(call) = value else {
        let inference = match value {
            MirRvalue::Index { base, indexing } => {
                crate::analysis::dataflow::indexed_value_inference(
                    &operand_fact_with_summaries(base, state, summaries),
                    indexing,
                    &super::index_selectors(indexing, state),
                )
            }
            MirRvalue::Binary(left, operator, right) => infer_binary_operator(
                *operator,
                operand_fact_with_summaries(left, state, summaries),
                operand_fact_with_summaries(right, state, summaries),
                [operand_literal(left, state), operand_literal(right, state)],
            ),
            MirRvalue::Unary(operator, operand) => infer_unary_operator(
                *operator,
                operand_fact_with_summaries(operand, state, summaries),
                operand_literal(operand, state),
            ),
            _ => crate::analysis::dataflow::simple_rvalue_inference(value, &state.value_facts()),
        };
        append_inference_diagnostics(&inference.diagnostics, span, "fact-inference", diagnostics);
        return vec![inference.fact];
    };
    // Lowering emits the anonymous body twice, once for statement calls
    // and once for varargout forwarding. The synthetic statement branch
    // alone cannot prove a zero-output call at the callback's use site.
    let requested = if state.forwards_anonymous_outputs
        && targets.is_none()
        && call.requested_outputs.known_count() == Some(0)
    {
        runmat_types::RequestedOutputCount::CurrentFunctionNargout
    } else {
        call.requested_outputs
    };
    let mut selection = runmat_types::OutputSelection::new(requested);
    if let Some(targets) = targets {
        for (index, target) in targets.targets.iter().enumerate() {
            if matches!(target, MirOutputTarget::Discard) {
                selection.discarded.insert(index);
            }
        }
    }
    let callee_facts = state.value_facts();
    let mut current_facts = callee_facts.clone();
    let mut arguments = Vec::new();
    let mut literals = Vec::new();
    for argument in &call.args {
        let facts = argument_facts(argument, &current_facts, state.sequence_facts(), summaries);
        // Literals are indexed like argument facts. A captured sequence has
        // no single operand, so each of its facts gets an unknown literal;
        // skipping it would shift every later literal onto the wrong argument.
        match argument.operand() {
            Some(operand) => literals.push(operand_literal(operand, state)),
            None => literals.extend(std::iter::repeat_n(LiteralValue::Unknown, facts.len())),
        }
        arguments.extend(facts);
        if matches!(argument, crate::MirCallArg::Expansion(source) if expansion_exposes_current_workspace(source))
        {
            state.invalidate_current_workspace_bindings();
            current_facts = state.value_facts();
        }
    }
    let inference = infer_mir_call_with_arguments(
        call,
        &callee_facts,
        arguments,
        &literals,
        summaries,
        selection,
    );
    append_inference_diagnostics(&inference.diagnostics, span, "call-contract", diagnostics);
    inference.outputs
}

pub(crate) fn append_inference_diagnostics(
    inferred: &[runmat_types::InferenceDiagnostic],
    span: Span,
    category: &'static str,
    diagnostics: &mut Vec<crate::MirDiagnostic>,
) {
    diagnostics.extend(inferred.iter().map(|diagnostic| {
        let severity = match diagnostic.severity {
            runmat_types::InferenceSeverity::Error => crate::MirDiagnosticSeverity::Error,
            runmat_types::InferenceSeverity::Warning => crate::MirDiagnosticSeverity::Warning,
            runmat_types::InferenceSeverity::Note => crate::MirDiagnosticSeverity::Information,
        };
        crate::MirDiagnostic::new(
            diagnostic.code.clone(),
            severity,
            diagnostic.message.clone(),
            span,
        )
        .with_runtime_check()
        .with_primary_label("static value contract is not satisfied here")
        .with_category(category)
    }));
}

pub(crate) fn operand_fact(operand: &MirOperand, state: &FlowState) -> ValueFact {
    crate::analysis::dataflow::simple_rvalue_fact(
        &MirRvalue::Use(operand.clone()),
        &state.value_facts(),
    )
}

fn operand_fact_with_summaries(
    operand: &MirOperand,
    state: &FlowState,
    summaries: &BTreeMap<FunctionId, FunctionSummary>,
) -> ValueFact {
    operand_fact_from_values(operand, &state.value_facts(), summaries)
}

pub(super) fn operand_fact_from_values(
    operand: &MirOperand,
    facts: &[Option<ValueFact>],
    summaries: &BTreeMap<FunctionId, FunctionSummary>,
) -> ValueFact {
    match operand {
        MirOperand::Local(local) => facts
            .get(local.0)
            .and_then(Clone::clone)
            .unwrap_or_else(dynamic_value),
        MirOperand::Constant(constant) => crate::analysis::dataflow::constant_fact(constant),
        MirOperand::FunctionHandle(identity) => function_handle_fact(identity, summaries),
    }
}

fn function_handle_fact(
    identity: &runmat_hir::CallableIdentity,
    summaries: &BTreeMap<FunctionId, FunctionSummary>,
) -> ValueFact {
    let summary = match identity {
        runmat_hir::CallableIdentity::BoundFunction(function)
        | runmat_hir::CallableIdentity::AnonymousFunction(function) => summaries.get(function),
        _ => None,
    };
    ValueFact::scalar(ValueKindFact::Callable(runmat_types::CallableFact {
        identity: Some(identity.clone()),
        capabilities: summary.map_or_else(Default::default, |summary| summary.capabilities.clone()),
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

pub(crate) fn rvalue_literal(value: &MirRvalue, state: &FlowState) -> LiteralValue {
    match value {
        MirRvalue::Use(MirOperand::Constant(constant)) => {
            crate::analysis::dataflow::literal_value(constant)
        }
        MirRvalue::Use(MirOperand::Local(local)) => state.locals[local.0].literal.clone(),
        MirRvalue::Unary(operator, operand) => {
            runmat_types::infer_unary_literal(*operator, &operand_literal(operand, state))
        }
        MirRvalue::Binary(left, operator, right) => runmat_types::infer_binary_literal(
            *operator,
            &operand_literal(left, state),
            &operand_literal(right, state),
        ),
        MirRvalue::Aggregate {
            kind: crate::MirAggregateKind::Tensor,
            row_lengths,
            elements,
        } => {
            let values = elements
                .iter()
                .map(|element| {
                    element
                        .operand()
                        .map(|operand| operand_literal(operand, state))
                        .unwrap_or(LiteralValue::Unknown)
                })
                .collect::<Vec<_>>();
            if values
                .iter()
                .any(|value| matches!(value, LiteralValue::Unknown))
            {
                LiteralValue::Unknown
            } else if row_lengths.len() <= 1 {
                LiteralValue::Vector(values)
            } else if row_lengths.windows(2).any(|pair| pair[0] != pair[1]) {
                LiteralValue::Unknown
            } else {
                LiteralValue::Matrix(
                    values
                        .chunks(row_lengths.first().copied().unwrap_or(0).max(1))
                        .map(<[LiteralValue]>::to_vec)
                        .collect(),
                )
            }
        }
        _ => LiteralValue::Unknown,
    }
}

pub(super) fn operand_literal(operand: &MirOperand, state: &FlowState) -> LiteralValue {
    match operand {
        MirOperand::Constant(constant) => crate::analysis::dataflow::literal_value(constant),
        MirOperand::Local(local) => state.locals[local.0].literal.clone(),
        MirOperand::FunctionHandle(_) => LiteralValue::Unknown,
    }
}

fn dynamic_value() -> ValueFact {
    ValueFact::unknown(DynamicReason::Unspecified)
}
