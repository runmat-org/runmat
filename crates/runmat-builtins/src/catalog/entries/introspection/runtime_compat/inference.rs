use crate::catalog::inference::argument_error;
use crate::BuiltinCatalogEntry;
use runmat_types::*;

fn fixed(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    kind: ValueKindFact,
    arity: usize,
    code: &'static str,
) -> CallInference {
    let mut contract = CallContract::fixed(vec![ValueFact::scalar(kind)]);
    contract.effects = entry.contract.effect_set();
    let mut result = infer_call(&contract, request);
    if request.arguments.len() != arity {
        result
            .diagnostics
            .push(argument_error(code, "unsupported argument count", 0));
    }
    for (index, arg) in request.arguments.iter().enumerate() {
        if !matches!(
            arg.kind,
            ValueKindFact::String | ValueKindFact::Character | ValueKindFact::Unknown
        ) || crate::catalog::inference::known_invalid_text_scalar(arg)
        {
            result
                .diagnostics
                .push(argument_error(code, "expected text scalar", index));
        }
    }
    result
}
pub(super) fn infer_isdeployed(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    fixed(
        request,
        entry,
        ValueKindFact::Logical,
        0,
        entry.descriptor.errors[0].code,
    )
}
pub(super) fn infer_ver_less_than(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    fixed(
        request,
        entry,
        ValueKindFact::Logical,
        2,
        "RM.VER_LESS_THAN.INVALID_INPUT",
    )
}
pub(super) fn infer_version(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut result = fixed(
        request,
        entry,
        ValueKindFact::String,
        request.arguments.len().min(1),
        "RM.VERSION.INVALID_INPUT",
    );
    if request.arguments.len() > 1 {
        result.diagnostics.push(argument_error(
            "RM.VERSION.INVALID_INPUT",
            "expected at most one option",
            0,
        ));
    }
    result
}

pub(super) fn computer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    use crate::catalog::inference::{
        default_double_scalar, finish_fixed_outputs, known_invalid_text_scalar, literal_text,
    };
    let mut text = ValueFact::unknown(DynamicReason::RuntimeValue);
    text.kind = ValueKindFact::Character;
    text.residency = ResidencyFact::Host;
    let mut diagnostics = Vec::new();
    let outputs = if request.arguments.is_empty() {
        vec![text.clone(), default_double_scalar(), text]
    } else {
        if request.arguments.len() != 1
            || known_invalid_text_scalar(&request.arguments[0])
            || request
                .literals
                .literal_args
                .first()
                .and_then(literal_text)
                .is_some_and(|s| !s.eq_ignore_ascii_case("arch"))
        {
            diagnostics.push(argument_error(
                "RM.COMPUTER.INVALID_INPUT",
                "expected 'arch'",
                0,
            ));
        }
        vec![text]
    };
    finish_fixed_outputs(entry, request, outputs, diagnostics)
}

pub(super) fn products(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    use crate::catalog::inference::{finish_fixed_outputs, known_invalid_text_scalar};
    let mut errors = Vec::new();
    if request.arguments.len() > 1
        || request
            .arguments
            .first()
            .is_some_and(known_invalid_text_scalar)
    {
        errors.push(argument_error(
            "RM.VER.INVALID_INPUT",
            "expected zero inputs or a product name",
            0,
        ));
    }
    finish_fixed_outputs(
        entry,
        request,
        vec![ValueFact::unknown(DynamicReason::RuntimeValue)],
        errors,
    )
}
pub(super) fn license(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    use crate::catalog::inference::literal_text;
    let mut result = fixed(
        request,
        entry,
        ValueKindFact::Logical,
        2,
        "RM.LICENSE.INVALID_INPUT",
    );
    if request
        .literals
        .literal_args
        .first()
        .and_then(literal_text)
        .is_some_and(|s| !s.eq_ignore_ascii_case("test"))
    {
        result.diagnostics.push(argument_error(
            "RM.LICENSE.INVALID_INPUT",
            "expected the test operation",
            0,
        ));
    }
    result
}

pub(super) fn host_query(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    use crate::catalog::inference::{
        default_double_scalar, finish_fixed_outputs, known_invalid_text_scalar,
    };
    let mut errors = Vec::new();
    if !(entry.identity.name == "docroot" && request.arguments.is_empty())
        && (request.arguments.len() != 1 || known_invalid_text_scalar(&request.arguments[0]))
    {
        errors.push(argument_error(
            entry.descriptor.errors[0].code,
            "expected a text scalar",
            0,
        ));
    }
    let output = if entry.identity.name == "feature" {
        default_double_scalar()
    } else {
        let mut text = ValueFact::unknown(DynamicReason::RuntimeValue);
        text.kind = ValueKindFact::Character;
        text.residency = ResidencyFact::Host;
        text
    };
    finish_fixed_outputs(entry, request, vec![output], errors)
}
