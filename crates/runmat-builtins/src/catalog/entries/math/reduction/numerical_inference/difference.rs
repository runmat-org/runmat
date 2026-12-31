use super::*;
use crate::DifferenceForm;

pub(crate) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let output = if let Some(input) = request.arguments.first() {
        if DifferenceForm::candidates(false, request.arguments.len() - 1, [None; 2])
            .next()
            .is_none()
        {
            diagnostics.push(invalid(entry, "expected data, order, and dimension"));
        }
        if input.kind == ValueKindFact::Unknown {
            ValueFact::unknown(DynamicReason::RuntimeValue)
        } else if input.kind == ValueKindFact::Symbolic {
            symbolic(request, entry, &mut diagnostics)
        } else {
            numerical(input, request, entry, &mut diagnostics)
        }
    } else {
        diagnostics.push(invalid(entry, "input data is required"));
        ValueFact::unknown(DynamicReason::RuntimeValue)
    };
    finish(request, entry, vec![output], diagnostics)
}

fn numerical(
    input: &ValueFact,
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    diagnostics: &mut Vec<InferenceDiagnostic>,
) -> ValueFact {
    let order = if default_control(request, 1) {
        Some(1)
    } else {
        scalar_literal(request, 1).and_then(|value| {
            if let Some(integer) = value.integer_value_i128() {
                return usize::try_from(integer).ok();
            }
            crate::ResolveContext::numeric_from_literal(value)
                .and_then(|n| runmat_types::decode_shape_dimension(n).ok())
        })
    };
    let temporal = matches!(&input.kind,ValueKindFact::Object(o) if o.runtime_class.as_ref().is_some_and(|class|class.is(runmat_types::standard::DATETIME)||class.is(runmat_types::standard::DURATION)));
    if !temporal
        && !numeric_samples(input)
        && !matches!(
            input.kind,
            ValueKindFact::Character | ValueKindFact::Unknown
        )
    {
        diagnostics.push(invalid_input(
            crate::NumericalReductionKind::Difference,
            "expected numeric, logical, or character data",
        ));
        return ValueFact::unknown(DynamicReason::UnsupportedRepresentation);
    }
    let axis = if default_control(request, 2) {
        default_axis(&input.shape, false)
    } else {
        scalar_literal(request, 2).and_then(positive_axis)
    };
    for (position, decoded, message) in [
        (1, order, "difference order must be a nonnegative integer"),
        (2, axis, "dimension must be a positive integer"),
    ] {
        if default_control(request, position) {
            continue;
        }
        let control = &request.arguments[position];
        let unknown = matches!(
            scalar_literal(request, position),
            None | Some(LiteralValue::Unknown | LiteralValue::Symbolic(_))
        );
        if control
            .shape
            .element_count()
            .is_some_and(|count| count != 1)
            || !matches!(
                control.kind,
                ValueKindFact::Unknown
                    | ValueKindFact::Numeric(NumericFact {
                        domain: NumericDomain::Real,
                        ..
                    })
            )
            || (!unknown && decoded.is_none())
        {
            diagnostics.push(invalid(entry, message));
        }
    }
    // Execution validates both controls before returning a zero-order identity.
    if order == Some(0) {
        let mut identity = input.clone();
        identity.alias = runmat_types::AliasFact::Identity;
        return identity;
    }
    let shape = match (explicit_dims(&input.shape), axis, order) {
        (Some(mut dimensions), Some(axis), Some(order)) => {
            // Runtime pads trailing singleton metadata before differencing.
            // An unbounded public axis is not materialized by inference.
            if axis > dimensions.len() {
                ShapeFact::Ranked { rank: axis }
            } else {
                dimensions[axis - 1] =
                    dimensions[axis - 1].map(|extent| extent.saturating_sub(order));
                ShapeFact::from(dimensions)
            }
        }
        (None, Some(axis), Some(_)) => {
            input
                .shape
                .rank()
                .map_or(ShapeFact::Unknown, |rank| ShapeFact::Ranked {
                    rank: rank.max(axis),
                })
        }
        _ => ShapeFact::Unknown,
    };
    if temporal {
        if order.is_none() {
            return ValueFact::unknown(DynamicReason::RuntimeValue);
        }
        let mut result = ValueFact::proven(
            ValueKindFact::Object(runmat_types::ObjectFact {
                class: None,
                runtime_class: Some(runmat_types::standard::DURATION.owned()),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(false),
            }),
            shape,
            StorageFact::Opaque,
        );
        result.residency = ResidencyFact::Host;
        return result;
    }
    let mut output = input.clone();
    output.shape = shape;
    output.alias = runmat_types::AliasFact::Unique;
    if input.storage != StorageFact::Sparse {
        output.storage = StorageFact::Dense;
    }
    if matches!(
        input.kind,
        ValueKindFact::Character | ValueKindFact::Logical
    ) {
        if order.is_none() {
            return ValueFact::unknown(DynamicReason::RuntimeValue);
        }
        output.kind = ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        });
    }
    if input.residency != ResidencyFact::Host {
        output.residency = ResidencyFact::Unknown;
        output.storage = StorageFact::Unknown;
    }
    output
}

fn default_control(request: &CallRequest, index: usize) -> bool {
    let Some(control) = request.arguments.get(index) else {
        return true;
    };
    matches!(literal(request, index), Some(LiteralValue::Empty))
        || matches!(literal(request,index), Some(LiteralValue::Vector(v)) if v.is_empty())
        || (matches!(
            control.kind,
            ValueKindFact::Numeric(NumericFact {
                domain: NumericDomain::Real,
                ..
            })
        ) && control.shape.element_count() == Some(0))
}

fn scalar_literal(request: &CallRequest, index: usize) -> Option<&LiteralValue> {
    match literal(request, index)? {
        LiteralValue::Vector(v) if v.len() == 1 => Some(&v[0]),
        LiteralValue::Matrix(rows) if rows.len() == 1 && rows[0].len() == 1 => Some(&rows[0][0]),
        value => Some(value),
    }
}

fn symbolic(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    diagnostics: &mut Vec<InferenceDiagnostic>,
) -> ValueFact {
    if request
        .arguments
        .first()
        .is_some_and(|input| input.shape.element_count().is_some_and(|count| count != 1))
    {
        diagnostics.push(invalid(
            entry,
            "symbolic differentiation requires a scalar expression",
        ));
    }
    let mut variables = [None; 2];
    for (slot, arg) in request.arguments.iter().skip(1).take(2).enumerate() {
        variables[slot] = match arg.kind {
            ValueKindFact::Character | ValueKindFact::String => {
                if request
                    .literals
                    .literal_string_at(slot + 1)
                    .is_some_and(|text| !crate::is_valid_symbolic_identifier(text.trim()))
                {
                    diagnostics.push(invalid(entry, "expected a valid variable name"));
                }
                Some(true)
            }
            ValueKindFact::Unknown | ValueKindFact::Symbolic => None,
            _ => Some(false),
        };
    }
    let mut forms = DifferenceForm::candidates(true, request.arguments.len() - 1, variables);
    match forms.next() {
        None => diagnostics.push(invalid(entry, "expected a variable and optional order")),
        Some(form) if forms.next().is_none() => {
            if let Some(index) = form.order {
                let position = index + 1;
                let argument = &request.arguments[position];
                if argument
                    .shape
                    .element_count()
                    .is_some_and(|count| count != 1)
                    || !matches!(
                        argument.kind,
                        ValueKindFact::Numeric(NumericFact {
                            domain: NumericDomain::Real,
                            ..
                        }) | ValueKindFact::Logical
                            | ValueKindFact::Unknown
                            | ValueKindFact::Symbolic
                    )
                {
                    diagnostics.push(invalid(entry, "symbolic order must be a real scalar"));
                }
                if let Some(n) = scalar_literal(request, position)
                    .and_then(crate::ResolveContext::numeric_from_literal)
                {
                    if let Err(message) = DifferenceForm::symbolic_order(n) {
                        diagnostics.push(invalid(entry, message));
                    }
                }
            }
        }
        Some(_) => {}
    }
    ValueFact::scalar(ValueKindFact::Symbolic)
}
