use crate::{
    catalog::inference::{
        argument_error,
        deep_learning::{
            infer_network_output, known_default_output_count, known_state_rows, network_possible,
            NetworkInferenceCaller,
        },
        finish_fixed_outputs,
    },
    BuiltinCatalogEntry,
};
use runmat_types::{CallInference, CallRequest, DynamicReason, ValueFact, ValueKindFact};

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let selector = (2..request.arguments.len()).find(|&index| {
        request
            .literals
            .literal_string_at(index)
            .is_some_and(|text| text.eq_ignore_ascii_case("Outputs"))
    });
    if request.arguments.len() < 2
        || request.arguments.len() == 3
            && matches!(
                request.arguments[2].kind,
                ValueKindFact::String | ValueKindFact::Character
            )
        || selector.is_some_and(|index| index + 2 != request.arguments.len())
    {
        diagnostics.push(argument_error(
            "RM-DL-FORWARD-ARITY",
            "forward requires a network, its positional inputs, and an optional Outputs name-value pair",
            request.arguments.len().saturating_sub(1),
        ));
    }
    if request
        .arguments
        .first()
        .is_some_and(|net| !network_possible(net))
    {
        diagnostics.push(argument_error(
            "RM-DL-FORWARD-NETWORK",
            "network must be a dlnetwork or supported trained network object",
            0,
        ));
    }
    let output = infer_network_output(
        request.arguments.first(),
        request.arguments.get(1),
        NetworkInferenceCaller::Forward,
    );
    diagnostics.extend(output.diagnostics());
    let known_count = if selector.is_none() {
        known_default_output_count(request.arguments.first())
    } else {
        selector.and_then(|index| {
            let selected = request.arguments.get(index + 1)?;
            match &selected.kind {
                ValueKindFact::Character => Some(1),
                ValueKindFact::String | ValueKindFact::Cell(_) => selected.shape.element_count(),
                _ => None,
            }
        })
    };
    let unknown = || ValueFact::unknown(DynamicReason::RuntimeValue);
    let size = known_count
        .map(|count| count + 1)
        .unwrap_or_else(|| request.outputs.requested.known_count().unwrap_or(1).max(1));
    let mut outputs = vec![unknown(); size];
    if selector.is_none() && !outputs.is_empty() {
        outputs[0] = output.output;
    }
    if let Some(count) = known_count {
        outputs[count] = super::super::dlnetwork::state_rows_table_fact(known_state_rows(
            request.arguments.first(),
        ));
    }
    finish_fixed_outputs(entry, request, outputs, diagnostics)
}
