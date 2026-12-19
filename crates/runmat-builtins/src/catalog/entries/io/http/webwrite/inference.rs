use super::super::response_mode::{literal_response_mode, HttpResponseDialect, HttpResponseMode};
use crate::catalog::inference::{argument_error, finish_fixed};
use crate::parse_http_url;
use crate::BuiltinCatalogEntry;
use runmat_types::*;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() < 2 {
        diagnostics.push(argument_error(
            "RM-CATALOG-WEBWRITE-ARITY",
            "webwrite requires a URL and data",
            0,
        ));
    }
    if request
        .arguments
        .first()
        .is_some_and(|url| !possible_text(url))
    {
        diagnostics.push(argument_error(
            "RM-CATALOG-WEBWRITE-URL",
            "URL must be a character row or string scalar",
            0,
        ));
    }
    if request
        .literals
        .literal_string_at(0)
        .is_some_and(|url| url.trim().is_empty())
    {
        diagnostics.push(argument_error(
            "RM-CATALOG-WEBWRITE-URL",
            "URL must not be empty",
            0,
        ));
    }
    if let Some(url) = request.literals.literal_string_at(0) {
        if !url.trim().is_empty() && parse_http_url(&url).is_err() {
            diagnostics.push(argument_error(
                "RM-CATALOG-WEBWRITE-URL",
                "URL must be an absolute HTTP or HTTPS URL",
                0,
            ));
        }
    }
    let args = request.arguments.get(1..).unwrap_or_default();
    let body_len = super::webwrite_body_len(
        args.len(),
        args.first().is_some_and(possible_text),
        args.get(1)
            .is_some_and(|v| matches!(v.kind, ValueKindFact::Struct(_) | ValueKindFact::Cell(_))),
        args.last()
            .is_some_and(|v| matches!(v.kind, ValueKindFact::Struct(_))),
    );
    // A dynamic last argument might be an options structure following form pairs.
    let ambiguous = args.len() >= 3
        && args.len() % 2 == 1
        && args.first().is_some_and(possible_text)
        && args
            .last()
            .is_some_and(|v| matches!(v.kind, ValueKindFact::Unknown))
        && request.literals.literal_string_at(args.len()).is_none();
    let mode = if ambiguous {
        None
    } else {
        literal_response_mode(request, 1 + body_len, HttpResponseDialect::WebWrite)
    };
    let mut output = match mode {
        Some(HttpResponseMode::Text) => ValueFact::proven(
            ValueKindFact::Character,
            ShapeFact::from(vec![Some(1), None]),
            StorageFact::Dense,
        ),
        Some(HttpResponseMode::Binary) => ValueFact::proven(
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            }),
            ShapeFact::from(vec![Some(1), None]),
            StorageFact::Dense,
        ),
        _ => ValueFact::unknown(DynamicReason::ExternalData),
    };
    output.residency = ResidencyFact::Host;
    finish_fixed(entry, request, output, diagnostics)
}

fn possible_text(value: &ValueFact) -> bool {
    matches!(value.kind, ValueKindFact::Unknown)
        || super::super::super::repl_fs::text_input::scalar(value)
}
