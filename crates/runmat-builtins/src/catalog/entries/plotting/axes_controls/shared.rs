use crate::{
    catalog::inference::{argument_error, finish_fixed_outputs},
    BuiltinCatalogEntry,
};
use runmat_types::*;

pub const AXES_CONTROL_SETTER_OUTPUT_EXTENSION: crate::BuiltinExtensionDescriptor =
    crate::BuiltinExtensionDescriptor {
        id: "axes-control-setter-output",
        mode: crate::BuiltinExtensionMode::RunMatOnly,
        description: "Allow an assigned result from a graphics axes-control setter",
        error_identifier: Some("RunMat:compatibility:AxesControlSetterOutputExtension"),
    };

pub(super) fn infer_limit(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    name: &'static str,
    color_limits: bool,
) -> CallInference {
    use crate::semantics::axis_limits::{LimitFamily, LimitToken};
    let family = if color_limits {
        LimitFamily::Color
    } else {
        LimitFamily::Spatial
    };
    let mut diagnostics = Vec::new();
    if request.arguments.len() > 2 {
        diagnostics.push(argument_error(
            "RM-CATALOG-AXES-LIMIT-ARITY",
            format!("{name} accepts at most one control after an optional axes target"),
            2,
        ));
    }
    let has_target = request.arguments.len() == 2
        || request
            .arguments
            .first()
            .is_some_and(|argument| matches!(argument.kind, ValueKindFact::Object(_)));
    if has_target {
        let target = &request.arguments[0];
        let invalid = match &target.kind {
            ValueKindFact::Unknown => false,
            ValueKindFact::Numeric(numeric) => {
                numeric.domain != NumericDomain::Real || target.storage == StorageFact::Sparse
            }
            ValueKindFact::Object(_) => {
                crate::catalog::inference::known_invalid_scalar_object_handle(
                    target,
                    &[standard::AXES],
                )
            }
            _ => true,
        } || target.shape.element_count().is_some_and(|count| count != 1)
            || matches!(
                target.residency,
                ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
            );
        if invalid {
            diagnostics.push(argument_error(
                "RM-CATALOG-AXES-LIMIT-TARGET",
                format!("{name} requires a host scalar axes handle as its target"),
                0,
            ));
        }
    }
    let control_index = usize::from(has_target);
    let text = request.literals.literal_string_at(control_index);
    let token = text.as_deref().and_then(|text| family.token(text));
    if let Some(argument) = request.arguments.get(control_index) {
        let invalid = match argument.kind {
            ValueKindFact::Unknown => false,
            ValueKindFact::Numeric(numeric) => {
                numeric.domain == NumericDomain::Complex
                    || matches!(argument.storage, StorageFact::Sparse)
                    || argument
                        .shape
                        .element_count()
                        .is_some_and(|count| count != 2 && (has_target || count != 1))
            }
            ValueKindFact::String => {
                !matches!(argument.storage, StorageFact::Unknown | StorageFact::Scalar)
                    || crate::catalog::inference::known_invalid_text_scalar(argument)
            }
            // The existing style decoder flattens all character data, not only
            // a row. Shape alone cannot reject a potentially valid mode.
            ValueKindFact::Character => false,
            _ => true,
        };
        if invalid
            || matches!(
                argument.residency,
                ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
            )
        {
            diagnostics.push(argument_error(
                "RM-CATALOG-AXES-LIMIT-INPUT",
                format!("{name} requires a host two-element real numeric vector or mode token"),
                control_index,
            ));
        }
        if text.is_some() && token.is_none() {
            diagnostics.push(argument_error(
                "RM-CATALOG-AXES-LIMIT-MODE",
                format!("{name} does not support this mode"),
                control_index,
            ));
        }
        let pair = match request.literals.literal_args.get(control_index) {
            Some(LiteralValue::Vector(v)) if v.len() == 2 => Some((&v[0], &v[1])),
            Some(LiteralValue::Matrix(rows)) => match rows.as_slice() {
                [r] if r.len() == 2 => Some((&r[0], &r[1])),
                [r, s] if r.len() == 1 && s.len() == 1 => Some((&r[0], &s[0])),
                _ => None,
            },
            _ => None,
        };
        if let Some((lo, hi)) = pair {
            let number = |value: &LiteralValue| {
                LiteralContext::numeric_from_literal(value)
                    .or_else(|| value.integer_value_i128().map(|n| n as f64))
            };
            if !family.accepts(number(lo), number(hi)) {
                diagnostics.push(argument_error(
                    "RM-CATALOG-AXES-LIMIT-ORDER",
                    format!("{name} requires valid endpoints in increasing order"),
                    control_index,
                ));
            }
        }
    }
    let output = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![Some(1), Some(2)]),
        StorageFact::Dense,
    );
    let mut output = match token {
        Some(
            LimitToken::Mode
            | LimitToken::Method
            | LimitToken::Tight
            | LimitToken::Padded
            | LimitToken::TickAligned,
        ) => ValueFact::proven(
            ValueKindFact::String,
            ShapeFact::from(vec![Some(1), Some(1)]),
            StorageFact::Scalar,
        ),
        None if request
            .arguments
            .get(control_index)
            .is_some_and(|argument| {
                matches!(
                    argument.kind,
                    ValueKindFact::String | ValueKindFact::Character | ValueKindFact::Unknown
                )
            })
            && !color_limits =>
        {
            ValueFact::unknown(DynamicReason::RuntimeValue)
        }
        _ => output,
    };
    output.residency = ResidencyFact::Host;
    finish_fixed_outputs(entry, request, vec![output], diagnostics)
}

pub(super) fn infer_tick_property(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let mut diagnostics = vec![];
    let candidate = crate::semantics::tick_property::candidates(
        entry,
        &request.arguments,
        &request.literals.literal_args,
    )
    .next();
    if candidate.is_none() {
        let name = entry.identity.name;
        diagnostics.push(argument_error(
            if request.arguments.len() > 2 {
                "RM-CATALOG-AXES-CONTROL-ARITY"
            } else {
                "RM-CATALOG-AXES-CONTROL-INPUT"
            },
            format!("{name} requires an optional axes target and a valid host control"),
            request.arguments.len().saturating_sub(1).min(2),
        ));
    }
    // All four forms of each property return the same scalar class when assigned.
    let kind = match entry.descriptor.signatures[0].outputs[0].ty {
        crate::BuiltinParamType::StringScalar => ValueKindFact::String,
        crate::BuiltinParamType::NumericScalar => ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        _ => unreachable!("tick property result"),
    };
    let mut output = ValueFact::scalar(kind);
    output.residency = ResidencyFact::Host;
    finish_fixed_outputs(entry, request, vec![output], diagnostics)
}

pub(super) fn infer_tick_labels(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let mut mode = false;
    let mut labels = false;
    let mut diagnostics = vec![];
    for form in
        crate::semantics::ticks::label_candidates(entry, &request.arguments, &request.literals)
    {
        if form
            .inputs
            .last()
            .is_some_and(|p| p.ty == crate::BuiltinParamType::StringScalar)
        {
            mode = true;
        } else {
            labels = true;
        }
    }
    let mut output = match (mode, labels) {
        (true, false) => ValueFact::scalar(ValueKindFact::String),
        (false, true) => {
            // The axes may pad authored labels to the number of ticks.
            let mut element = ValueFact::proven(
                ValueKindFact::Character,
                ShapeFact::from(vec![Some(1), None]),
                StorageFact::Dense,
            );
            element.residency = ResidencyFact::Host;
            ValueFact::proven(
                ValueKindFact::Cell(CellFact {
                    element: Box::new(element),
                    elements: vec![],
                    elements_complete: false,
                }),
                ShapeFact::from(vec![Some(1), None]),
                StorageFact::Dense,
            )
        }
        (false, false) => {
            diagnostics.push(argument_error(
                "RM-CATALOG-AXES-CONTROL-INPUT",
                format!(
                    "{} requires a mode or tick labels after optional axes",
                    entry.identity.name
                ),
                request.arguments.len().saturating_sub(1).min(2),
            ));
            ValueFact::unknown(DynamicReason::RuntimeValue)
        }
        (true, true) => ValueFact::unknown(DynamicReason::RuntimeValue),
    };
    output.residency = ResidencyFact::Host;
    finish_fixed_outputs(entry, request, vec![output], diagnostics)
}

pub(super) fn infer_scale(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = vec![];
    let name = entry.identity.name;
    let valid =
        crate::semantics::ticks::scale_candidates(entry, &request.arguments, &request.literals)
            .next()
            .is_some();
    if !valid {
        diagnostics.push(argument_error(
            "RM-CATALOG-AXES-CONTROL-INPUT",
            format!("{name} expects linear or log after optional axes"),
            request.arguments.len().saturating_sub(1).min(2),
        ));
    }
    let mut output = ValueFact::scalar(ValueKindFact::String);
    output.residency = ResidencyFact::Host;
    finish_fixed_outputs(entry, request, vec![output], diagnostics)
}

pub(super) fn infer_ticks(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut text = false;
    let mut numeric = false;
    let mut query = false;
    let mut diagnostics = vec![];
    for form in crate::semantics::ticks::candidates(entry, &request.arguments, &request.literals) {
        match form.inputs.last().map(|p| p.ty) {
            Some(crate::BuiltinParamType::StringScalar) => text = true,
            Some(crate::BuiltinParamType::NumericArray) => numeric = true,
            _ => query = true,
        }
    }
    if !text && !query && !numeric {
        diagnostics.push(argument_error("RM-CATALOG-AXES-CONTROL-INPUT",format!("{} requires a finite increasing tick vector, auto, manual or mode after optional axes",entry.identity.name),request.arguments.len().saturating_sub(1).min(2)));
    }
    let mut output = match (text, query || numeric) {
        (true, false) => ValueFact::scalar(ValueKindFact::String),
        (false, true) => {
            let len = if query {
                None
            } else {
                request
                    .arguments
                    .last()
                    .and_then(|v| v.shape.element_count())
            };
            ValueFact::proven(
                ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                }),
                ShapeFact::from(vec![Some(1), len]),
                StorageFact::Dense,
            )
        }
        _ => ValueFact::unknown(DynamicReason::RuntimeValue),
    };
    output.residency = ResidencyFact::Host;
    finish_fixed_outputs(entry, request, vec![output], diagnostics)
}
