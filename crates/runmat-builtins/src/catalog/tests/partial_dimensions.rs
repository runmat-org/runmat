//! Losing shape information must not turn an accepted call into an error.
//! Vary one input at a time so a second invalid argument cannot hide a failure.

use crate::{builtin_catalog_entries, infer_catalog_call, BuiltinCatalogEntry};
use runmat_types::{
    CallRequest, DynamicReason, InferenceSeverity, LiteralContext, NumericClass, NumericDomain,
    NumericFact, OutputSelection, RequestedOutputCount, ShapeFact, StorageFact, ValueFact,
    ValueKindFact,
};

#[test]
fn accepted_arguments_remain_possible_with_partial_dimensions() {
    for &entry in builtin_catalog_entries() {
        let limit = super::input_probe_limit(entry.descriptor.signatures);
        for inputs in 1..=limit {
            // Include every bounded output count. For variadic outputs also
            // exercise one result per input, plus one more.
            let results = entry
                .descriptor
                .output_limit(Some(inputs))
                .unwrap_or(inputs + 1);
            for outputs in 0..=results.max(2) {
                if entry.descriptor.accepts_counts(inputs, outputs) {
                    check_call(entry, inputs, outputs);
                }
            }
        }
    }
}

fn check_call(entry: &BuiltinCatalogEntry, inputs: usize, outputs: usize) {
    let mut request = CallRequest {
        arguments: vec![ValueFact::unknown(DynamicReason::RuntimeValue); inputs],
        literals: LiteralContext::default(),
        outputs: OutputSelection::new(RequestedOutputCount::Exactly(outputs)),
    };
    let numeric = |class, domain| ValueKindFact::Numeric(NumericFact { class, domain });
    let kinds = [
        numeric(NumericClass::Double, NumericDomain::Real),
        numeric(NumericClass::Double, NumericDomain::Complex),
        numeric(NumericClass::Single, NumericDomain::Real),
        numeric(NumericClass::Int32, NumericDomain::Real),
        ValueKindFact::Logical,
        ValueKindFact::String,
        ValueKindFact::Character,
    ];
    for index in 0..inputs {
        for kind in &kinds {
            request.arguments[index] =
                ValueFact::proven(kind.clone(), ShapeFact::Unknown, StorageFact::Dense);
            check_shapes(entry, &mut request, index, outputs);
        }
        request.arguments[index] = ValueFact::unknown(DynamicReason::RuntimeValue);
    }
}

fn check_shapes(
    entry: &BuiltinCatalogEntry,
    request: &mut CallRequest,
    index: usize,
    outputs: usize,
) {
    let error = |call: &CallRequest| {
        infer_catalog_call(entry, call)
            .diagnostics
            .into_iter()
            .find(|d| matches!(d.severity, InferenceSeverity::Error))
    };
    // Several concrete shapes reduce to the same partial shape. Check each once.
    let mut checked = Vec::new();
    for (rows, columns) in [
        (1, 1),
        (1, 3),
        (3, 1),
        (2, 3),
        (3, 3),
        (0, 1),
        (1, 0),
        (0, 0),
    ] {
        let dims = |r, c| ShapeFact::from(vec![r, c]);
        request.arguments[index].shape = dims(Some(rows), Some(columns));
        if error(request).is_some() {
            continue;
        }
        for shape in [
            dims(None, Some(columns)),
            dims(Some(rows), None),
            ShapeFact::Ranked { rank: 2 },
            ShapeFact::Unknown,
        ] {
            if checked.contains(&shape) {
                continue;
            }
            request.arguments[index].shape = shape.clone();
            if let Some(diagnostic) = error(request) {
                panic!(
                    "{} ({} inputs, {outputs} outputs), argument {} {:?} accepted at {rows}x{columns} but rejected at {shape:?}: {}",
                    entry.identity.name, request.arguments.len(), index + 1,
                    request.arguments[index].kind, diagnostic.code,
                );
            }
            checked.push(shape);
        }
    }
}
