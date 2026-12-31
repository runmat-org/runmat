use super::{TopKComparison, TopKForm};
use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::BuiltinCatalogEntry;
use runmat_types::*;

/// Read exact integer literals without routing wide controls through binary64.
fn control(request: &CallRequest, index: usize) -> Option<usize> {
    let literal = request.literals.literal_args.get(index)?;
    let literal = match literal {
        LiteralValue::Vector(values) if values.len() == 1 => &values[0],
        LiteralValue::Matrix(rows) if rows.len() == 1 && rows[0].len() == 1 => &rows[0][0],
        other => other,
    };
    match literal {
        LiteralValue::Bool(value) => Some(usize::from(*value)),
        LiteralValue::Integer { .. } => usize::try_from(literal.integer_value_i128()?).ok(),
        other => TopKForm::count(LiteralContext::numeric_from_literal(other)?).ok(),
    }
}

fn invalid_control(request: &CallRequest, index: usize, decoded: Option<usize>) -> bool {
    let fact = &request.arguments[index];
    if fact.shape.element_count().is_some_and(|count| count != 1)
        || !matches!(
            fact.kind,
            ValueKindFact::Logical
                | ValueKindFact::Numeric(NumericFact {
                    domain: NumericDomain::Real,
                    ..
                })
                | ValueKindFact::Unknown
        )
    {
        return true;
    }
    decoded.is_none()
        && request
            .literals
            .literal_args
            .get(index)
            .is_some_and(|literal| match literal {
                LiteralValue::Unknown | LiteralValue::Symbolic(_) => false,
                LiteralValue::Vector(v) => !matches!(v.as_slice(), [LiteralValue::Unknown]),
                LiteralValue::Matrix(rows) => {
                    !(rows.len() == 1 && matches!(rows[0].as_slice(), [LiteralValue::Unknown]))
                }
                _ => true,
            })
}

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let Some(input) = request.arguments.first() else {
        return finish_fixed_outputs(
            entry,
            request,
            vec![ValueFact::unknown(DynamicReason::RuntimeValue); 2],
            vec![argument_error(
                "RM-TOPK-ARITY",
                "input array and k are required",
                0,
            )],
        );
    };
    if request.arguments.len() < 2 {
        diagnostics.push(argument_error("RM-TOPK-ARITY", "k is required", 1));
    }
    if !matches!(
        input.kind,
        ValueKindFact::Numeric(_) | ValueKindFact::Logical | ValueKindFact::Unknown
    ) || input.storage == StorageFact::Sparse
        || input.numeric().is_some_and(|n| {
            n.class.integer_class().is_some() && n.domain == NumericDomain::Complex
        })
    {
        diagnostics.push(argument_error(
            "RM-TOPK-INPUT",
            "expected dense floating, real integer, or logical input",
            0,
        ));
    }
    let k = control(request, 1);
    if request.arguments.len() >= 2 && invalid_control(request, 1, k) {
        diagnostics.push(argument_error(
            "RM-TOPK-K",
            "k must be a nonnegative integer scalar in range",
            1,
        ));
    }
    let form = TopKForm::for_outputs(
        entry.descriptor,
        request.arguments.len(),
        request.outputs.requested.known_count().unwrap_or(1),
    );
    if form.is_none()
        && request.arguments.len() >= 2
        && TopKForm::select(entry.descriptor, request.arguments.len()).is_none()
    {
        diagnostics.push(argument_error(
            "RM-TOPK-ARITY",
            "unexpected top-k arguments",
            5,
        ));
    }
    let axis = form.as_ref().and_then(|f| f.dimension);
    let dimension = axis.and_then(|i| control(request, i));
    if let Some(i) = axis {
        if dimension == Some(0) || invalid_control(request, i, dimension) {
            diagnostics.push(argument_error(
                "RM-TOPK-DIM",
                "dimension must be a positive integer scalar",
                i,
            ));
        }
    }
    if let Some(i) = form.and_then(|f| f.option) {
        for slot in [i, i + 1] {
            let valid = match request.literals.literal_string_at(slot) {
                Some(text) if slot == i => TopKForm::accepts_option(&text),
                Some(text) => TopKComparison::parse(&text).is_some(),
                None => {
                    let arg = &request.arguments[slot];
                    match arg.kind {
                        ValueKindFact::Unknown => true,
                        ValueKindFact::String => arg.shape.element_count().is_none_or(|n| n == 1),
                        ValueKindFact::Character => arg
                            .shape
                            .known_dims()
                            .and_then(|dims| dims.first().copied().flatten())
                            .is_none_or(|rows| rows == 1),
                        _ => false,
                    }
                }
            };
            if !valid {
                diagnostics.push(argument_error(
                    "RM-TOPK-OPTION",
                    "expected ComparisonMethod and a supported method",
                    slot,
                ));
            }
        }
    }
    let mut output = ValueFact::unknown(DynamicReason::RuntimeValue);
    output.kind = input.kind.clone();
    output.layout = LayoutFact::ColumnMajor;
    output.shape = shape(&input.shape, k, dimension, axis.is_some());
    output.residency = if input.residency == ResidencyFact::Host {
        ResidencyFact::Host
    } else {
        ResidencyFact::Unknown
    };
    output.storage = storage(&output);
    let mut indices = output.clone();
    indices.kind = ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Double,
        domain: NumericDomain::Real,
    });
    indices.storage = storage(&indices);
    finish_fixed_outputs(entry, request, vec![output, indices], diagnostics)
}

fn shape(
    input: &ShapeFact,
    k: Option<usize>,
    dimension: Option<usize>,
    explicit: bool,
) -> ShapeFact {
    let Some(mut dims) = input.known_dims().map(|dims| dims.to_vec()) else {
        return ShapeFact::Unknown;
    };
    while dims.len() < 2 {
        dims.push(Some(1));
    }
    let axis = if explicit {
        let Some(dimension) = dimension.filter(|d| *d > 0) else {
            return ShapeFact::Unknown;
        };
        dimension - 1
    } else {
        let mut chosen = None;
        for (index, dim) in dims.iter().enumerate() {
            match dim {
                Some(n) if *n > 1 => {
                    chosen = Some(index);
                    break;
                }
                None => return ShapeFact::Unknown,
                _ => {}
            }
        }
        chosen.unwrap_or(0)
    };
    if axis < dims.len() {
        dims[axis] = match (k, dims[axis]) {
            (Some(0), _) => Some(0),
            (Some(k), Some(n)) => Some(k.min(n)),
            _ => None,
        };
    } else if k.is_none_or(|k| k == 0) {
        // A zero selection introduces the trailing zero axis; an arbitrarily
        // large runtime dimension must not allocate a compiler shape vector.
        return ShapeFact::Unknown;
    }
    ShapeFact::from(dims)
}

fn storage(value: &ValueFact) -> StorageFact {
    if value.residency != ResidencyFact::Host {
        return StorageFact::Unknown;
    }
    match value.shape.element_count() {
        Some(1) if matches!(value.kind, ValueKindFact::Unknown) => StorageFact::Unknown,
        Some(1)
            if !value
                .numeric()
                .is_some_and(|n| n.class == NumericClass::Single) =>
        {
            StorageFact::Scalar
        }
        Some(_) => StorageFact::Dense,
        None => StorageFact::Unknown,
    }
}

#[cfg(test)]
mod tests;
