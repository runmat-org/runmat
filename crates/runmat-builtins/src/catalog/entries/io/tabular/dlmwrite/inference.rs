use crate::{catalog::inference::argument_error, BuiltinCatalogEntry};
use runmat_types::*;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let bytes = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Double,
        domain: NumericDomain::Real,
    }));
    let mut contract = CallContract::fixed(vec![bytes]);
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    let mut result = infer_call(&contract, request);
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        result.diagnostics.push(argument_error(
            "RM-CATALOG-DLMWRITE-ARITY",
            "dlmwrite requires filename and matrix",
            0,
        ));
    }
    if request
        .arguments
        .first()
        .is_some_and(|value| !super::super::super::repl_fs::text_input::scalar(value))
    {
        result.diagnostics.push(argument_error(
            "RM-CATALOG-DLMWRITE-PATH",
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
            "RM-CATALOG-DLMWRITE-PATH",
            "filename must not be empty",
            0,
        ));
    }
    if let Some(data) = request.arguments.get(1) {
        let wrong_kind = !matches!(
            data.kind,
            ValueKindFact::Numeric(NumericFact {
                domain: NumericDomain::Real,
                ..
            }) | ValueKindFact::Logical
                | ValueKindFact::Unknown
        );
        let wrong_shape = data.shape.known_dims().is_some_and(|dims| {
            dims.iter()
                .skip(2)
                .any(|extent| extent.is_some_and(|n| n != 1))
        });
        if wrong_kind || wrong_shape {
            result.diagnostics.push(argument_error(
                "RM-CATALOG-DLMWRITE-DATA",
                "data must be a real numeric or logical matrix",
                1,
            ));
        }
    }
    let tokens: Vec<_> = (2..request.arguments.len())
        .map(|i| token(request, i))
        .collect();
    match super::dlmwrite_controls(&tokens) {
        Err(error) => {
            use super::DlmWriteSyntax::*;
            let (i, message) = match error {
                MissingValue(i) => (i, "option requires a value"),
                UnknownName(i) => (i, "unknown dlmwrite option"),
                ExpectedName(i) => (i, "expected an option name or '-append'"),
            };
            result
                .diagnostics
                .push(argument_error("RM-CATALOG-DLMWRITE-OPTION", message, i + 2));
        }
        Ok(roles) => {
            for (role, i) in roles {
                if !valid_value(request, i + 2, role) {
                    result.diagnostics.push(argument_error(
                        "RM-CATALOG-DLMWRITE-VALUE",
                        "invalid dlmwrite control value",
                        i + 2,
                    ));
                }
            }
        }
    }
    result
}

fn token(request: &CallRequest, i: usize) -> super::DlmWriteToken {
    use super::DlmWriteToken::*;
    let value = &request.arguments[i];
    match value.kind {
        ValueKindFact::Unknown => Dynamic,
        ValueKindFact::Character | ValueKindFact::String
            if super::super::super::repl_fs::text_input::scalar(value) =>
        {
            request
                .literals
                .literal_string_at(i)
                .map_or(Dynamic, |s| super::DlmWriteToken::text(&s))
        }
        ValueKindFact::Logical
        | ValueKindFact::Numeric(NumericFact {
            domain: NumericDomain::Real,
            ..
        }) => match value.shape.element_count() {
            Some(1) => Scalar,
            None => Dynamic,
            _ => Other,
        },
        _ => Other,
    }
}

fn valid_value(request: &CallRequest, i: usize, role: super::DlmWriteControl) -> bool {
    use super::DlmWriteControl::*;
    let v = &request.arguments[i];
    if matches!(v.kind, ValueKindFact::Unknown) {
        return true;
    }
    if matches!(v.kind, ValueKindFact::Character | ValueKindFact::String) {
        if !super::super::super::repl_fs::text_input::scalar(v) {
            return false;
        }
        let literal = request.literals.literal_string_at(i);
        return match role {
            Delimiter => literal.is_none_or(|s| !s.is_empty()),
            Precision => literal.is_none_or(|s| super::DlmWriteFormat::parse(&s).is_ok()),
            Append => literal.is_none_or(|s| super::dlmwrite_append(&s).is_some()),
            Newline => literal.is_none_or(|s| super::DlmWriteNewline::parse(&s).is_some()),
            AppendFlag => true,
            Row | Column => false,
        };
    }
    if !matches!(role, Row | Column | Precision | Append)
        || matches!(token(request, i), super::DlmWriteToken::Other)
    {
        return false;
    }
    if role == Append {
        return true;
    }
    let (min, max) = if role == Precision {
        (1, super::DLMWRITE_FORMAT_LIMIT as i128)
    } else {
        (0, usize::MAX as i128)
    };
    let in_bounds = |x: f64| {
        x.is_finite() && (x.round() - x).abs() <= 1e-9 && (min..=max).contains(&(x.round() as i128))
    };
    match request.literals.literal_args.get(i) {
        Some(LiteralValue::Number(n)) => in_bounds(*n),
        Some(LiteralValue::Real { text, .. }) => text.parse().map_or(true, in_bounds),
        Some(LiteralValue::Bool(b)) => *b || min == 0,
        Some(n @ LiteralValue::Integer { .. }) => n
            .integer_value_i128()
            .is_none_or(|x| (min..=max).contains(&x)),
        _ => true,
    }
}
