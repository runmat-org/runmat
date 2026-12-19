use super::support::facts::preserve_shape_as_dynamic;
use super::{argument_error, finish_fixed};
use crate::{BuiltinCatalogEntry, RoundTie, RoundingFunction};
use runmat_types::{
    AliasFact, CallInference, CallRequest, DynamicReason, LiteralValue, MutationFact, NumericClass,
    NumericDomain, StorageFact, ValueFact, ValueKindFact,
};

mod result;
mod mode;
#[cfg(test)]
mod tests;

use mode::validate_round_mode;
use result::materialize_rounding_result;

fn duration_result(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    input: &ValueFact,
) -> Option<CallInference> {
    let ValueKindFact::Object(object) = &input.kind else {
        return None;
    };
    if object.runtime_class.as_ref()? != &runmat_types::standard::DURATION.owned() {
        return None;
    }
    let mut diagnostics = vec![];
    if request.arguments.len() > 2
        || request.arguments.get(1).is_some_and(|a| {
            !matches!(
                a.kind,
                ValueKindFact::String | ValueKindFact::Character | ValueKindFact::Unknown
            ) || request
                .literals
                .literal_string_at(1)
                .is_some_and(|s| crate::duration_round_days(&s).is_none())
        })
    {
        diagnostics.push(argument_error(
            "RM-CATALOG-DURATION-ROUND-UNIT",
            "expected a duration and an optional time unit",
            1,
        ));
    }
    let mut result = input.clone();
    if let ValueKindFact::Object(o) = &mut result.kind {
        o.properties.clear();
        o.properties_complete = false;
    }
    result.alias = AliasFact::Unique;
    result.mutation = MutationFact::ValueSemantics;
    Some(finish_fixed(entry, request, result, diagnostics))
}

pub(super) fn infer_round(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let Some(input) = request.arguments.first() else {
        diagnostics.push(argument_error(
            "RM-CATALOG-ROUND-ARITY",
            "round requires an input",
            0,
        ));
        return finish_fixed(
            entry,
            request,
            ValueFact::unknown(DynamicReason::RuntimeValue),
            diagnostics,
        );
    };
    if let Some(result) = duration_result(request, entry, input) {
        return result;
    }
    let count = request.arguments.len();
    if count == 2
        && matches!(
            &input.kind,
            ValueKindFact::Unknown | ValueKindFact::Object(_)
        )
        && matches!(
            request.arguments[1].kind,
            ValueKindFact::String | ValueKindFact::Character
        )
    {
        return finish_fixed(
            entry,
            request,
            ValueFact::unknown(DynamicReason::RuntimeValue),
            diagnostics,
        );
    }
    let literal = |i| request.literals.literal_string_at(i);
    let text = |i: usize| {
        matches!(
            request.arguments[i].kind,
            ValueKindFact::String | ValueKindFact::Character | ValueKindFact::Unknown
        )
    };
    let directed = (4..=5).contains(&count)
        || (count == 3
            && (literal(1).is_some_and(|key| RoundTie::option(&key))
                || (text(1)
                    && literal(1).is_none()
                    && literal(2).is_some_and(|s| RoundTie::parse(&s).is_some()))));
    if directed {
        let key = count - 2;
        if !text(key) || literal(key).is_some_and(|s| !RoundTie::option(&s)) {
            diagnostics.push(argument_error(
                "RM-CATALOG-ROUND-OPTION",
                "expected TieBreaker",
                key,
            ));
        }
        if !text(key + 1) || literal(key + 1).is_some_and(|s| RoundTie::parse(&s).is_none()) {
            diagnostics.push(argument_error(
                "RM-CATALOG-ROUND-DIRECTION",
                "invalid TieBreaker direction",
                key + 1,
            ));
        }
    }
    let positional = if directed { count - 2 } else { count };
    if positional > 3 {
        diagnostics.push(argument_error(
            "RM-CATALOG-ROUND-ARITY",
            "round accepts at most three positional inputs and a TieBreaker pair",
            3,
        ));
    }

    if matches!(input.storage, StorageFact::Sparse) {
        diagnostics.push(argument_error(
            "RM-CATALOG-ROUND-SPARSE",
            "round does not currently accept sparse input",
            0,
        ));
        return finish_fixed(
            entry,
            request,
            ValueFact::unknown(DynamicReason::UnsupportedRepresentation),
            diagnostics,
        );
    }

    if let Some(digits) = request.arguments[..positional].get(1) {
        let scalar_control = digits.shape.element_count().is_none_or(|count| count == 1)
            && matches!(
                digits.kind,
                ValueKindFact::Numeric(_) | ValueKindFact::Logical | ValueKindFact::Unknown
            );
        if !scalar_control {
            diagnostics.push(argument_error(
                "RM-CATALOG-ROUND-DIGITS",
                "round requires N to be an integer-valued numeric scalar",
                1,
            ));
        }
        if let Some(LiteralValue::Number(value)) = request.literals.literal_args.get(1) {
            if !value.is_finite()
                || (value.round() - value).abs() > f64::EPSILON
                || *value < f64::from(i32::MIN)
                || *value > f64::from(i32::MAX)
            {
                diagnostics.push(argument_error(
                    "RM-CATALOG-ROUND-DIGITS",
                    "round requires N to be a finite integer in the supported signed range",
                    1,
                ));
            }
        }
    }

    if positional >= 3 {
        validate_round_mode(request, &mut diagnostics);
    }

    let mut output = input.clone();
    match &mut output.kind {
        ValueKindFact::Numeric(numeric)
            if numeric.domain == NumericDomain::Complex
                && !matches!(numeric.class, NumericClass::Double | NumericClass::Single) =>
        {
            diagnostics.push(argument_error(
                "RM-CATALOG-ROUND-COMPLEX-INTEGER",
                "round does not accept complex fixed-width integer input",
                0,
            ));
            output = ValueFact::unknown(DynamicReason::UnsupportedRepresentation);
        }
        ValueKindFact::Numeric(numeric)
            if !matches!(numeric.class, NumericClass::Double | NumericClass::Single)
                && request.arguments.len() > 1 =>
        {
            diagnostics.push(argument_error(
                "RM-CATALOG-ROUND-INTEGER-FORM",
                "typed integer X supports only round(X)",
                0,
            ));
            output = ValueFact::unknown(DynamicReason::UnsupportedRepresentation);
        }
        ValueKindFact::Numeric(numeric)
            if matches!(numeric.class, NumericClass::Double | NumericClass::Single) =>
        {
            materialize_rounding_result(&mut output);
        }
        ValueKindFact::Numeric(_) => {}
        ValueKindFact::Logical | ValueKindFact::Character => {
            materialize_rounding_result(&mut output);
        }
        ValueKindFact::Unknown => preserve_shape_as_dynamic(&mut output),
        _ => {
            diagnostics.push(argument_error(
                "RM-CATALOG-ROUND-INPUT",
                "round requires numeric, logical, or character input",
                0,
            ));
            output = ValueFact::unknown(DynamicReason::UnsupportedRepresentation);
        }
    }
    finish_fixed(entry, request, output, diagnostics)
}

pub(super) fn infer_rounding(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    function: RoundingFunction,
) -> CallInference {
    let name = match function {
        RoundingFunction::Ceil => "ceil",
        RoundingFunction::Fix => "fix",
        RoundingFunction::Floor => "floor",
    };
    let mut diagnostics = Vec::new();
    let Some(input) = request.arguments.first() else {
        diagnostics.push(argument_error(
            "RM-CATALOG-ROUNDING-ARITY",
            format!("{name} requires exactly one input"),
            0,
        ));
        return finish_fixed(
            entry,
            request,
            ValueFact::unknown(DynamicReason::RuntimeValue),
            diagnostics,
        );
    };
    if !matches!(function, RoundingFunction::Fix) {
        if let Some(result) = duration_result(request, entry, input) {
            return result;
        }
    }
    if request.arguments.len() > 1
        && !(request.arguments.len() == 2
            && !matches!(function, RoundingFunction::Fix)
            && matches!(
                &input.kind,
                ValueKindFact::Unknown | ValueKindFact::Object(_)
            )
            && matches!(
                request.arguments[1].kind,
                ValueKindFact::Unknown | ValueKindFact::String | ValueKindFact::Character
            ))
    {
        diagnostics.push(argument_error(
            "RM-CATALOG-ROUNDING-ARITY",
            format!("{name} accepts exactly one input"),
            1,
        ));
    }

    if matches!(input.storage, StorageFact::Sparse) {
        diagnostics.push(argument_error(
            "RM-CATALOG-ROUNDING-SPARSE",
            format!("{name} does not currently accept sparse input"),
            0,
        ));
        return finish_fixed(
            entry,
            request,
            ValueFact::unknown(DynamicReason::UnsupportedRepresentation),
            diagnostics,
        );
    }

    let mut output = input.clone();
    match &mut output.kind {
        ValueKindFact::Numeric(numeric)
            if numeric.domain == NumericDomain::Complex
                && !matches!(numeric.class, NumericClass::Double | NumericClass::Single) =>
        {
            diagnostics.push(argument_error(
                "RM-CATALOG-ROUNDING-COMPLEX-INTEGER",
                format!("{name} does not accept complex fixed-width integer input"),
                0,
            ));
            output = ValueFact::unknown(DynamicReason::UnsupportedRepresentation);
        }
        ValueKindFact::Numeric(numeric)
            if matches!(numeric.class, NumericClass::Double | NumericClass::Single) =>
        {
            materialize_rounding_result(&mut output);
        }
        ValueKindFact::Numeric(_) => {
            // Every real fixed-width integer is already integral. The runtime
            // returns the exact storage (and resident handle) unchanged.
        }
        ValueKindFact::Logical | ValueKindFact::Character => {
            materialize_rounding_result(&mut output);
        }
        ValueKindFact::Object(object)
            if object
                .runtime_class
                .as_ref()
                .is_some_and(runmat_types::standard::is_tabular) =>
        {
            object.properties.clear();
            object.properties_complete = false;
            output.alias = AliasFact::Unique;
            output.mutation = MutationFact::ValueSemantics;
        }
        ValueKindFact::Object(_) | ValueKindFact::Unknown => {
            preserve_shape_as_dynamic(&mut output);
        }
        _ => {
            diagnostics.push(argument_error(
                "RM-CATALOG-ROUNDING-INPUT",
                format!("{name} requires numeric, logical, character, or supported tabular input"),
                0,
            ));
            output = ValueFact::unknown(DynamicReason::UnsupportedRepresentation);
        }
    }
    finish_fixed(entry, request, output, diagnostics)
}
