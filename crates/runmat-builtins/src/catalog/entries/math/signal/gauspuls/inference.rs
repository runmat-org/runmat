use crate::catalog::inference::{argument_error, literal_text};
use crate::BuiltinCatalogEntry;
use runmat_types::*;
pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let mode = request.literals.literal_args.first().and_then(literal_text);
    let cutoff = mode
        .as_ref()
        .is_some_and(|mode| mode.eq_ignore_ascii_case("cutoff"));
    let selected = if cutoff {
        Some(true)
    } else {
        request
            .arguments
            .first()
            .and_then(|value| match value.kind {
                ValueKindFact::String | ValueKindFact::Character => Some(true),
                ValueKindFact::Unknown => None,
                _ => Some(false),
            })
    };
    if selected == Some(true)
        && request
            .arguments
            .first()
            .is_some_and(crate::catalog::inference::known_invalid_text_scalar)
    {
        diagnostics.push(argument_error(
            "RM-CATALOG-GAUSPULS-MODE",
            "gauspuls mode must be a scalar string or a character row",
            0,
        ));
    }
    if let Some(mode) = mode {
        if !cutoff {
            diagnostics.push(argument_error(
                "RM-CATALOG-GAUSPULS-MODE",
                format!("unsupported gauspuls mode '{mode}'"),
                0,
            ));
        }
    }
    let limit = super::gauspuls_output_limit(selected, request.arguments.len());
    if limit.is_none() {
        diagnostics.push(argument_error("RM-CATALOG-GAUSPULS-ARITY","gauspuls expects sample times and up to three controls, or cutoff mode and up to four controls",request.arguments.len().saturating_sub(1)));
    }
    let primary = if selected == Some(true) {
        double_scalar()
    } else {
        sample_output(request, &mut diagnostics)
    };
    for (index, value) in request.arguments.iter().enumerate().skip(1) {
        if crate::catalog::placeholder::Placeholder::Real.possible(request, index, value) {
            continue;
        }
        if value.shape.is_definitely_nonscalar()
            || !matches!(
                value.kind,
                ValueKindFact::Numeric(NumericFact {
                    domain: NumericDomain::Real,
                    ..
                }) | ValueKindFact::Logical
                    | ValueKindFact::Unknown
            )
        {
            diagnostics.push(argument_error(
                "RM-CATALOG-GAUSPULS-PARAMETER",
                "gauspuls controls must be real scalar values or empty default placeholders",
                index,
            ));
        }
        if let (Some(control), Some(literal)) = (
            super::GAUSPULS_CONTROLS.get(index - 1),
            request.literals.literal_args.get(index),
        ) {
            let scalar = match literal {
                LiteralValue::Vector(values) if values.len() == 1 => &values[0],
                LiteralValue::Matrix(rows) if rows.len() == 1 && rows[0].len() == 1 => &rows[0][0],
                other => other,
            };
            let number = match scalar {
                LiteralValue::Bool(b) => Some(f64::from(u8::from(*b))),
                LiteralValue::Integer { .. } => scalar.integer_value_i128().map(|n| n as f64),
                _ => LiteralContext::numeric_from_literal(scalar),
            };
            if scalar.integer_is_exact_binary64() == Some(false) {
                diagnostics.push(argument_error(
                    "RM-CATALOG-GAUSPULS-PARAMETER",
                    format!("{} must be exactly representable as double", control.name),
                    index,
                ));
            } else if number.is_some_and(|n| !control.accepts(n)) {
                diagnostics.push(argument_error("RM-CATALOG-GAUSPULS-PARAMETER","frequency/bandwidth must be positive; reference/cutoff levels must be negative",index));
            }
        }
    }
    let outputs = vec![primary; limit.unwrap_or(0)];
    let mut contract = CallContract::fixed(outputs);
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    let mut result = infer_call(&contract, request);
    result.dynamic_outputs = request.outputs.requested.known_count().is_none();
    result.diagnostics.extend(diagnostics);
    result
}
fn double_scalar() -> ValueFact {
    ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Double,
        domain: NumericDomain::Real,
    }))
}
fn sample_output(request: &CallRequest, diagnostics: &mut Vec<InferenceDiagnostic>) -> ValueFact {
    let Some(input) = request.arguments.first() else {
        return ValueFact::unknown(DynamicReason::RuntimeValue);
    };
    let class = match input.kind {
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Real,
        }) => NumericClass::Single,
        ValueKindFact::Numeric(NumericFact {
            domain: NumericDomain::Real,
            ..
        })
        | ValueKindFact::Logical => NumericClass::Double,
        ValueKindFact::Unknown | ValueKindFact::String | ValueKindFact::Character => {
            return ValueFact::unknown(DynamicReason::RuntimeValue)
        }
        _ => {
            diagnostics.push(argument_error(
                "RM-CATALOG-GAUSPULS-INPUT",
                "gauspuls expects real numeric sample times",
                0,
            ));
            return ValueFact::unknown(DynamicReason::UnsupportedRepresentation);
        }
    };
    let storage = if input.shape.element_count() == Some(1) && class == NumericClass::Double {
        StorageFact::Scalar
    } else if input.shape.element_count().is_some() {
        StorageFact::Dense
    } else {
        StorageFact::Unknown
    };
    ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class,
            domain: NumericDomain::Real,
        }),
        input.shape.clone(),
        storage,
    )
}
