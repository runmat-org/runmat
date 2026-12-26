use super::super::shared::{arity, graph_operand};
use crate::{
    catalog::inference::{argument_error, finish_fixed_outputs},
    BuiltinCatalogEntry,
};
use runmat_types::{
    CallInference, CallRequest, CellFact, DynamicReason, ShapeFact, StorageFact, ValueFact,
    ValueKindFact,
};
pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = vec![];
    arity(request, &mut diagnostics, 1, usize::MAX);
    graph_operand(request, &mut diagnostics, false);
    let n = request.arguments.len();
    if n != 0 && n.is_multiple_of(2) {
        diagnostics.push(argument_error(
            "RM-GRAPH-CYCLE-OPTIONS",
            "expected name-value pairs",
            n - 1,
        ));
    }
    let column = ValueFact::proven(
        ValueKindFact::Cell(CellFact {
            element: Box::new(ValueFact::unknown(DynamicReason::RuntimeValue)),
            elements: vec![],
            elements_complete: false,
        }),
        ShapeFact::from(vec![None, Some(1)]),
        StorageFact::Dense,
    );
    finish_fixed_outputs(entry, request, vec![column.clone(), column], diagnostics)
}
