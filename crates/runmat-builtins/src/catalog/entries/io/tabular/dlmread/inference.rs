use crate::{catalog::inference::argument_error, BuiltinCatalogEntry};
use runmat_types::*;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut matrix = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![None, None]),
        StorageFact::Dense,
    );
    matrix.layout = LayoutFact::ColumnMajor;
    matrix.contiguity = ContiguityFact::Contiguous;
    matrix.view = ViewFact::Materialized;
    matrix.residency = ResidencyFact::Host;
    let mut contract = CallContract::fixed(vec![matrix]);
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    let mut result = infer_call(&contract, request);
    let len = request.arguments.len();
    if !entry.descriptor.accepts_input_count(len) {
        result.diagnostics.push(argument_error(
            "RM-CATALOG-DLMREAD-ARITY",
            "dlmread accepts filename and up to four controls",
            0,
        ));
    }
    if request
        .arguments
        .first()
        .is_some_and(|value| !super::super::super::repl_fs::text_input::scalar(value))
    {
        result.diagnostics.push(argument_error(
            "RM-CATALOG-DLMREAD-PATH",
            "filename must be scalar text",
            0,
        ));
    }
    if request
        .literals
        .literal_string_at(0)
        .is_some_and(|text| text.trim().is_empty())
    {
        result.diagnostics.push(argument_error(
            "RM-CATALOG-DLMREAD-PATH",
            "filename must not be empty",
            0,
        ));
    }
    if len > 1 && entry.descriptor.accepts_input_count(len) {
        let last = len - 1;
        let value = &request.arguments[last];
        let range = match value.kind {
            ValueKindFact::Character | ValueKindFact::String => request
                .literals
                .literal_string_at(last)
                .as_deref()
                .map(super::dlmread_range_text),
            ValueKindFact::Numeric(_) => value.shape.element_count().map(|n| matches!(n, 2 | 4)),
            _ => None,
        };
        let mut invalid = last;
        let matches = super::dlmread_forms(last, range).any(|form| {
            form.controls.iter().enumerate().all(|(i, &role)| {
                invalid = i + 1;
                accepts(request, i + 1, role)
            })
        });
        if !matches {
            result.diagnostics.push(argument_error(
                "RM-CATALOG-DLMREAD-CONTROL",
                "expected a delimiter, nonnegative row and column offsets, or a final range",
                invalid,
            ));
        }
    }
    result
}

fn accepts(request: &CallRequest, i: usize, role: super::DlmReadControl) -> bool {
    use super::DlmReadControl::*;
    let value = &request.arguments[i];
    match value.kind {
        ValueKindFact::Unknown => return true,
        ValueKindFact::Character | ValueKindFact::String => {
            return (role == Delimiter
                || role == Range
                    && request.literals.literal_string_at(i).is_none_or(|s| {
                        crate::DelimitedRange::parse(&s)
                            .and_then(crate::DelimitedRange::ordered)
                            .is_ok()
                    }))
                && super::super::super::repl_fs::text_input::scalar(value);
        }
        ValueKindFact::Numeric(NumericFact {
            domain: NumericDomain::Real,
            ..
        }) => {}
        _ => return false,
    }
    if role == Range {
        return value
            .shape
            .element_count()
            .is_none_or(|n| matches!(n, 2 | 4));
    }
    if value.shape.is_definitely_nonscalar() {
        return false;
    }
    let valid = |n: i128| {
        if role == Delimiter {
            u32::try_from(n).ok().and_then(char::from_u32).is_some()
        } else {
            usize::try_from(n).is_ok()
        }
    };
    let number = |x: f64| {
        x.is_finite()
            && (x - x.round()).abs() <= f64::EPSILON
            && (role == Delimiter || x >= 0.)
            && valid(x.round() as i128)
    };
    match request.literals.literal_args.get(i) {
        Some(LiteralValue::Number(x)) => number(*x),
        Some(LiteralValue::Real { text, .. }) => text.parse().map_or(true, number),
        Some(n @ LiteralValue::Integer { .. }) => n.integer_value_i128().is_none_or(valid),
        _ => true,
    }
}
