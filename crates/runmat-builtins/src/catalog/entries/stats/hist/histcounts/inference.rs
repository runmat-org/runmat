use super::HistcountsOption;
use crate::catalog::inference::{argument_error, is_temporal};
use crate::BuiltinCatalogEntry;
use runmat_types::{
    infer_call, CallContract, CallInference, CallRequest, DimensionFact, LiteralValue,
    NumericClass, NumericDomain, NumericFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.is_empty() {
        diagnostics.push(argument_error(
            "RM-CATALOG-HISTCOUNTS-ARITY",
            "histcounts requires observations",
            0,
        ));
    }
    let categorical = matches!(request.arguments.first().map(|v|&v.kind),Some(ValueKindFact::Object(o)) if o.runtime_class==Some(runmat_types::standard::CATEGORICAL.owned()));
    let temporal = request.arguments.first().is_some_and(is_temporal);
    if let Some(data) = request
        .arguments
        .first()
        .filter(|_| !categorical && !temporal)
    {
        if data.storage == StorageFact::Sparse
            || !matches!(
                data.kind,
                ValueKindFact::Numeric(NumericFact {
                    domain: NumericDomain::Real,
                    ..
                }) | ValueKindFact::Logical
                    | ValueKindFact::Unknown
            )
        {
            diagnostics.push(argument_error(
                "RM-CATALOG-HISTCOUNTS-DATA",
                "histcounts requires real numeric or logical observations",
                0,
            ));
        }
    }

    // A known edge-vector length fixes the successful result shape without
    // inspecting values. A bin count also fixes it; a default or method does
    // not, because constant data can collapse the default to one bin.
    let mut bins = None;
    let mut options_start = 1;
    if request.arguments.len() > 1
        && request.literals.literal_string_at(1).is_none()
        && ((temporal && is_temporal(&request.arguments[1]))
            || matches!(
                request.arguments[1].kind,
                ValueKindFact::Numeric(_) | ValueKindFact::Logical
            ))
    {
        let control = &request.arguments[1];
        bins = edge_bins(&control.shape)
            .or_else(|| known_positive_bin_count(request.literals.literal_args.get(1)));
        options_start = 2;
    }
    if categorical && request.arguments.len().is_multiple_of(2) {
        options_start = 2;
        bins = request.arguments[1].shape.element_count();
    }
    let mut index = options_start;
    // A dynamic control can still be a positional bin argument. Select
    // that prefix only when a name/value tail would otherwise be incomplete.
    let total = request.arguments.len();
    if index < 2
        && entry.descriptor.option_names(index, total).is_none()
        && request
            .arguments
            .get(index)
            .is_some_and(|arg| matches!(arg.kind, ValueKindFact::Unknown))
        && request.literals.literal_string_at(index).is_none()
    {
        index += 1;
    }
    let names = entry.descriptor.option_names(index, total);
    if total >= 1 && names.is_none() {
        diagnostics.push(argument_error(
            "RM-CATALOG-HISTCOUNTS-OPTIONS",
            "histcounts options require name/value pairs",
            total.saturating_sub(1),
        ));
    }
    for index in names.into_iter().flatten() {
        match request
            .literals
            .literal_string_at(index)
            .as_deref()
            .and_then(HistcountsOption::parse)
        {
            Some(HistcountsOption::BinEdges) => {
                bins = edge_bins(&request.arguments[index + 1].shape);
            }
            Some(HistcountsOption::NumBins) => {
                bins = known_positive_bin_count(request.literals.literal_args.get(index + 1));
            }
            Some(HistcountsOption::BinWidth | HistcountsOption::BinMethod) => bins = None,
            _ => {}
        }
    }
    let count_shape = bins.map_or(ShapeFact::Unknown, row);
    let edge_shape = bins
        .and_then(|n| n.checked_add(1))
        .map_or(ShapeFact::Unknown, row);
    let count = request.outputs.requested.known_count().unwrap_or(3);
    if categorical
        && request
            .outputs
            .requested
            .known_count()
            .is_some_and(|n| n > 2)
    {
        diagnostics.push(argument_error(
            "RM-CATALOG-HISTCOUNTS-OUTPUTS",
            "categorical histcounts supports at most two outputs",
            count,
        ));
    } else if count > 3 {
        diagnostics.push(argument_error(
            "RM-CATALOG-HISTCOUNTS-OUTPUTS",
            "histcounts supports at most three outputs",
            count,
        ));
    }
    let outputs = (0..count.min(if categorical { 2 } else { 3 }))
        .map(|slot| match slot {
            0 => double(count_shape.clone()),
            1 if categorical => ValueFact::proven(
                ValueKindFact::Cell(runmat_types::CellFact {
                    element: Box::new(ValueFact::unknown(
                        runmat_types::DynamicReason::RuntimeValue,
                    )),
                    elements: Vec::new(),
                    elements_complete: false,
                }),
                count_shape.clone(),
                StorageFact::Dense,
            ),
            1 if temporal => ValueFact::proven(
                request.arguments[0].kind.clone(),
                edge_shape.clone(),
                request.arguments[0].storage,
            ),
            1 => double(edge_shape.clone()),
            _ => double(
                request
                    .arguments
                    .first()
                    .map_or(ShapeFact::Unknown, |value| value.shape.clone()),
            ),
        })
        .collect();
    let mut contract = CallContract::fixed(outputs);
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    let mut result = infer_call(&contract, request);
    result.dynamic_outputs = request.outputs.requested.known_count().is_none();
    result.diagnostics.extend(diagnostics);
    result
}

fn edge_bins(shape: &ShapeFact) -> Option<usize> {
    let dims = shape.known_dims()?;
    let mut length = 1usize;
    let mut non_singletons = 0;
    for dim in dims {
        let dim = dim?;
        non_singletons += usize::from(dim > 1);
        length = length.checked_mul(dim)?;
    }
    (non_singletons == 1 && length > 1).then_some(length - 1)
}

fn known_positive_bin_count(literal: Option<&LiteralValue>) -> Option<usize> {
    match literal? {
        LiteralValue::Integer { text, .. } => text.parse::<usize>().ok().filter(|n| *n > 0),
        LiteralValue::Number(number)
            if number.is_finite()
                && *number > 0.0
                && number.fract() == 0.0
                && *number < usize::MAX as f64 =>
        {
            Some(*number as usize)
        }
        LiteralValue::Real { text, .. } => text
            .parse::<f64>()
            .ok()
            .and_then(|n| known_positive_bin_count(Some(&LiteralValue::Number(n)))),
        _ => None,
    }
}

fn row(length: usize) -> ShapeFact {
    ShapeFact::Shaped {
        dims: vec![DimensionFact::Known(1), DimensionFact::Known(length)],
    }
}

fn double(shape: ShapeFact) -> ValueFact {
    ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        shape,
        StorageFact::Dense,
    )
}
