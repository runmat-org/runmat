use crate::catalog::inference::{argument_error, finish_fixed};
use crate::BuiltinCatalogEntry;
use runmat_types::*;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let tail = entry.identity.name == "tail";
    let count_code = if tail {
        "RM-TAIL-COUNT"
    } else {
        "RM-HEAD-COUNT"
    };
    if !(1..=2).contains(&request.arguments.len()) {
        diagnostics.push(argument_error(
            if tail {
                "RM-TAIL-ARITY"
            } else {
                "RM-HEAD-ARITY"
            },
            format!(
                "{} requires an input and an optional positive row count",
                entry.identity.name
            ),
            0,
        ));
    }
    if request.arguments.len() == 2 {
        let count = &request.arguments[1];
        if !matches!(
            count.kind,
            ValueKindFact::Unknown
                | ValueKindFact::Numeric(NumericFact {
                    domain: NumericDomain::Real,
                    ..
                })
        ) || (count.shape.element_count().is_some_and(|n| n != 1))
        {
            diagnostics.push(argument_error(
                count_code,
                "row count must be a positive numeric scalar",
                1,
            ));
        }
        if let Some(value) = request.literals.numeric_at(1) {
            if !value.is_finite()
                || value < 1.0
                || value.fract() != 0.0
                || (!tail && value >= usize::MAX as f64)
            {
                diagnostics.push(argument_error(
                    count_code,
                    "row count must be a positive integer",
                    1,
                ));
            }
        }
    }
    let mut output = ValueFact::unknown(DynamicReason::RuntimeValue);
    if let Some(input) = request.arguments.first() {
        output = input.clone();
        match &input.kind {
            ValueKindFact::Numeric(_)
            | ValueKindFact::Logical
            | ValueKindFact::Character
            | ValueKindFact::String
            | ValueKindFact::Cell(_)
            | ValueKindFact::Struct(_) => {
                if !input.is_scalar() {
                    output.shape = selected_shape(
                        &input.shape,
                        if request.arguments.len() == 1 {
                            Some(8)
                        } else {
                            count_literal(request, tail)
                        },
                    );
                }
                output.alias = AliasFact::Unique;
                output.view = ViewFact::Materialized;
            }
            ValueKindFact::Object(_) => {
                // A table/timetable is scalar object storage; its row schema is
                // runtime metadata. Other object classes may have array extents.
                output.shape = if matches!(&input.kind, ValueKindFact::Object(object) if object.runtime_class.as_ref().is_some_and(|class| class == &standard::TABLE.owned() || class == &standard::TIMETABLE.owned()))
                {
                    ShapeFact::Scalar
                } else {
                    ShapeFact::Unknown
                };
                output.alias = AliasFact::Unique;
            }
            _ => {
                output = ValueFact::unknown(DynamicReason::RuntimeValue);
            }
        }
        output.residency = input.residency.clone();
    }
    finish_fixed(entry, request, output, diagnostics)
}

fn count_literal(request: &CallRequest, saturate: bool) -> Option<usize> {
    match request.literals.literal_args.get(1) {
        Some(LiteralValue::Integer { text, .. }) if saturate => text
            .parse::<u128>()
            .ok()
            .filter(|&value| value > 0)
            .map(|value| usize::try_from(value).unwrap_or(usize::MAX)),
        Some(LiteralValue::Integer { text, .. }) => text.parse().ok(),
        _ => request.literals.numeric_at(1).and_then(|number| {
            (number.is_finite()
                && number >= 1.0
                && number.fract() == 0.0
                && (saturate || number < usize::MAX as f64))
                .then_some(number as usize)
        }),
    }
}

fn selected_shape(input: &ShapeFact, count: Option<usize>) -> ShapeFact {
    let Some(mut dims) = input.known_dims() else {
        return ShapeFact::Unknown;
    };
    if let Some(first) = dims.first_mut() {
        *first = match (*first, count) {
            (Some(rows), Some(n)) => Some(rows.min(n)),
            _ => None,
        };
    }
    ShapeFact::from(dims)
}
