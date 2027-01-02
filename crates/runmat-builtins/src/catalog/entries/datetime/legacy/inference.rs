use crate::{catalog::inference::argument_error, BuiltinCatalogEntry};
use runmat_types::{
    broadcast_shape, infer_call, standard, CallContract, CallInference, CallRequest, DimensionFact,
    DynamicReason, InferenceDiagnostic, NumericClass, NumericDomain, NumericFact, ResidencyFact,
    ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

fn host_value(kind: ValueKindFact, shape: ShapeFact) -> ValueFact {
    let storage = if shape.element_count() == Some(1) {
        StorageFact::Scalar
    } else {
        StorageFact::Dense
    };
    ValueFact::proven(kind, shape, storage)
}

fn real_double(shape: ShapeFact) -> ValueFact {
    host_value(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        shape,
    )
}

fn logical(shape: ShapeFact) -> ValueFact {
    host_value(ValueKindFact::Logical, shape)
}

fn character(rows: DimensionFact) -> ValueFact {
    ValueFact::proven(
        ValueKindFact::Character,
        ShapeFact::Shaped {
            dims: vec![rows, DimensionFact::Unknown],
        },
        StorageFact::Dense,
    )
}

fn dynamic_host() -> ValueFact {
    let mut value = ValueFact::unknown(DynamicReason::RuntimeValue);
    value.residency = ResidencyFact::Host;
    value
}

fn datetime_or_number_or_text(value: &ValueFact) -> bool {
    match &value.kind {
        ValueKindFact::Unknown | ValueKindFact::String | ValueKindFact::Character => true,
        ValueKindFact::Numeric(number) => number.domain == NumericDomain::Real,
        ValueKindFact::Object(object) => match object.runtime_class.as_ref() {
            Some(class) => class == &standard::DATETIME.owned(),
            None => object.class.is_none(),
        },
        _ => false,
    }
}

fn real_numeric(value: &ValueFact) -> bool {
    matches!(
        value.kind,
        ValueKindFact::Unknown
            | ValueKindFact::Logical
            | ValueKindFact::Numeric(NumericFact {
                domain: NumericDomain::Real,
                ..
            })
    )
}

fn check_arity(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    valid: bool,
    diagnostics: &mut Vec<InferenceDiagnostic>,
) {
    if !valid {
        diagnostics.push(argument_error(
            "RM-DATETIME-LEGACY-ARITY",
            format!("{}: unsupported input count", entry.identity.name),
            request.arguments.len().saturating_sub(1),
        ));
    }
}

fn check_date(request: &CallRequest, count: usize, diagnostics: &mut Vec<InferenceDiagnostic>) {
    for (index, value) in request.arguments.iter().take(count).enumerate() {
        if !datetime_or_number_or_text(value) {
            diagnostics.push(argument_error(
                "RM-DATETIME-LEGACY-INPUT",
                "expected a real serial date, datetime object, or supported date text",
                index,
            ));
        }
    }
}

fn check_numeric(request: &CallRequest, count: usize, diagnostics: &mut Vec<InferenceDiagnostic>) {
    for (index, value) in request.arguments.iter().take(count).enumerate() {
        if !real_numeric(value) {
            diagnostics.push(argument_error(
                "RM-DATETIME-LEGACY-NUMERIC",
                "expected real numeric date components",
                index,
            ));
        }
    }
}

fn serial_shape(value: &ValueFact, recognize_datevec: bool) -> ShapeFact {
    match &value.kind {
        ValueKindFact::Object(_) => {
            // The host datetime object is scalar even when its __serial payload is an array.
            ShapeFact::Unknown
        }
        ValueKindFact::Character => match value.shape.known_dims() {
            Some(dims) => ShapeFact::from(vec![dims.first().copied().flatten(), Some(1)]),
            None => ShapeFact::Unknown,
        },
        ValueKindFact::String => value.shape.clone(),
        ValueKindFact::Numeric(_) if recognize_datevec => {
            let Some(dims) = value.shape.known_dims() else {
                return ShapeFact::Unknown;
            };
            if dims.len() >= 2 && matches!(dims[1], Some(3 | 6)) {
                return ShapeFact::from(vec![dims[0], Some(1)]);
            }
            if dims.len() >= 2 && dims[1].is_none() {
                // At runtime three or six columns yield one serial per row;
                // every other column count retains the input serial shape.
                return ShapeFact::Unknown;
            }
            if matches!(value.shape.element_count(), Some(3 | 6)) {
                return ShapeFact::Scalar;
            }
            value.shape.clone()
        }
        _ => value.shape.clone(),
    }
}

fn date_array_shape(value: &ValueFact) -> ShapeFact {
    serial_shape(value, false)
}

fn matching_component_shape(
    values: &[ValueFact],
    diagnostics: &mut Vec<InferenceDiagnostic>,
) -> ShapeFact {
    // Scalar components expand. Only a component that cannot be scalar
    // constrains the shape of every successful nonscalar result.
    let mut target: Option<Vec<DimensionFact>> = None;
    let mut all_scalar = true;
    for (index, value) in values.iter().enumerate() {
        all_scalar &= value.is_scalar();
        if !value.shape.is_definitely_nonscalar() {
            continue;
        }
        let ShapeFact::Shaped { dims } = &value.shape else {
            continue;
        };
        let Some(output) = &mut target else {
            target = Some(dims.clone());
            continue;
        };
        if output.len() != dims.len() || output.iter().zip(dims).any(|(a,b)| {
            matches!((a,b), (DimensionFact::Known(x),DimensionFact::Known(y)) if x != y)
        }) {
            diagnostics.push(argument_error(
                "RM-DATETIME-LEGACY-SHAPE",
                "non-scalar date components must have matching shapes",
                index,
            ));
            return ShapeFact::Unknown;
        }
        for (extent, other) in output.iter_mut().zip(dims) {
            if matches!(extent, DimensionFact::Unknown) || matches!(other, DimensionFact::Known(_))
            {
                *extent = other.clone();
            }
        }
    }
    match target {
        Some(dims) => ShapeFact::Shaped { dims },
        None if all_scalar => ShapeFact::Scalar,
        None => ShapeFact::Unknown,
    }
}

fn finish(
    entry: &BuiltinCatalogEntry,
    request: &CallRequest,
    outputs: Vec<ValueFact>,
    mut diagnostics: Vec<InferenceDiagnostic>,
) -> CallInference {
    let mut contract = CallContract::fixed(outputs);
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    let mut result = infer_call(&contract, request);
    diagnostics.append(&mut result.diagnostics);
    result.diagnostics = diagnostics;
    result
}

fn check_text_options(request: &CallRequest, diagnostics: &mut Vec<InferenceDiagnostic>) {
    let args = &request.arguments;
    for (i, arg) in args.iter().enumerate() {
        let text = matches!(arg.kind, ValueKindFact::String | ValueKindFact::Character);
        let number = matches!(
            arg.kind,
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real
            })
        ) && arg.shape.element_count().is_none_or(|n| n == 1);
        if !(matches!(arg.kind, ValueKindFact::Unknown)
            || (text && i < 2)
            || (number && i == args.len() - 1))
        {
            diagnostics.push(argument_error(
                "RM-DATETIME-LEGACY-TEXT",
                "Expected date text, an optional format and an optional scalar pivot year"
                    .to_string(),
                i,
            ));
        }
    }
}

pub(super) fn datenum(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let args = &request.arguments;
    check_arity(
        request,
        entry,
        entry.descriptor.accepts_input_count(args.len()),
        &mut diagnostics,
    );
    let shape = match args.len() {
        0 => ShapeFact::Scalar,
        1 => {
            check_date(request, 1, &mut diagnostics);
            serial_shape(&args[0], true)
        }
        2 | 3
            if args.len() == 2
                || matches!(
                    args[0].kind,
                    ValueKindFact::Character | ValueKindFact::String
                ) =>
        {
            check_text_options(request, &mut diagnostics);
            serial_shape(&args[0], false)
        }
        3 if matches!(args[0].kind, ValueKindFact::Unknown) => ShapeFact::Unknown,
        3..=6 => {
            check_numeric(request, args.len(), &mut diagnostics);
            matching_component_shape(args, &mut diagnostics)
        }
        _ => ShapeFact::Unknown,
    };
    let mut result = real_double(shape);
    if !result.is_scalar() && !result.shape.is_definitely_nonscalar() {
        result.storage = StorageFact::Unknown;
    }
    finish(entry, request, vec![result], diagnostics)
}

pub(super) fn datevec(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    check_arity(
        request,
        entry,
        (1..=3).contains(&request.arguments.len()),
        &mut diagnostics,
    );
    if request.arguments.len() > 1 {
        check_text_options(request, &mut diagnostics);
    } else {
        check_date(request, 1, &mut diagnostics);
    }
    if request.outputs.requested.known_count().is_none() {
        let mut result = finish(entry, request, vec![dynamic_host()], diagnostics);
        result.dynamic_outputs = true;
        return result;
    }
    let serial_shape = request
        .arguments
        .first()
        .map(date_array_shape)
        .unwrap_or(ShapeFact::Unknown);
    let rows = serial_shape
        .element_count()
        .map_or(DimensionFact::Unknown, DimensionFact::Known);
    let count = request.outputs.requested.known_count().unwrap_or(1);
    if count > 6 {
        diagnostics.push(argument_error(
            "RM-DATEVEC-OUTPUTS",
            "datevec supports at most six outputs",
            0,
        ));
    }
    let outputs = if count <= 1 {
        vec![real_double(ShapeFact::Shaped {
            dims: vec![rows, DimensionFact::Known(6)],
        })]
    } else {
        (0..count.min(6))
            .map(|_| {
                real_double(ShapeFact::Shaped {
                    dims: vec![rows.clone(), DimensionFact::Known(1)],
                })
            })
            .collect()
    };
    finish(entry, request, outputs, diagnostics)
}

pub(super) fn datestr(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    check_arity(
        request,
        entry,
        (1..=3).contains(&request.arguments.len()),
        &mut diagnostics,
    );
    check_date(request, 1, &mut diagnostics);
    if let Some(value) = request.arguments.get(1) {
        let numeric = matches!(value.kind, ValueKindFact::Numeric(_));
        let valid_kind = matches!(
            value.kind,
            ValueKindFact::String
                | ValueKindFact::Character
                | ValueKindFact::Unknown
                | ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                })
        );
        let invalid_code = numeric
            && (value.shape.element_count().is_some_and(|count| count != 1)
                || matches!(value.storage, StorageFact::Sparse | StorageFact::Opaque)
                || request.literals.numeric_at(1).is_some_and(|code| {
                    !code.is_finite() || code.fract() != 0.0 || !(-1.0..=31.0).contains(&code)
                }));
        if !valid_kind
            || invalid_code
            || matches!(
                value.residency,
                ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
            )
        {
            diagnostics.push(argument_error(
                "RM-DATESTR-FORMAT",
                "format must be host text or a real double scalar integer from -1 through 31",
                1,
            ));
        }
    }
    if let Some(flag) = request.arguments.get(2) {
        if matches!(flag.kind, ValueKindFact::Numeric(_)) {
            if !matches!(
                request.arguments[0].kind,
                ValueKindFact::Character | ValueKindFact::String | ValueKindFact::Unknown
            ) || !matches!(
                flag.kind,
                ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real
                })
            ) || flag.shape.element_count().is_some_and(|n| n != 1)
                || request
                    .literals
                    .numeric_at(2)
                    .is_some_and(|v| v.fract() != 0.0 || !(-262143.0..=262043.0).contains(&v))
            {
                diagnostics.push(argument_error(
                    "RM-DATESTR-PIVOT",
                    "Expected date text and a scalar integer pivot year",
                    2,
                ));
            }
        } else if !matches!(
            flag.kind,
            ValueKindFact::Character | ValueKindFact::String | ValueKindFact::Unknown
        ) || matches!(
            flag.residency,
            ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
        ) || request
            .literals
            .literal_string_at(2)
            .is_some_and(|v| !v.eq_ignore_ascii_case("local"))
        {
            diagnostics.push(argument_error(
                "RM-DATESTR-LOCAL",
                "Expected the flag 'local'",
                2,
            ));
        }
    }
    let rows = request
        .arguments
        .first()
        .and_then(|value| serial_shape(value, true).element_count())
        .map_or(DimensionFact::Unknown, DimensionFact::Known);
    finish(entry, request, vec![character(rows)], diagnostics)
}

pub(super) fn weekday(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    check_arity(
        request,
        entry,
        (1..=3).contains(&request.arguments.len()),
        &mut diagnostics,
    );
    check_date(request, 1, &mut diagnostics);
    for (index, option) in request.arguments.iter().enumerate().skip(1) {
        let valid = matches!(
            option.kind,
            ValueKindFact::String | ValueKindFact::Character | ValueKindFact::Unknown
        ) && request
            .literals
            .literal_string_at(index)
            .is_none_or(|literal| {
                let value = literal.to_ascii_lowercase();
                (index == 1 && matches!(value.as_str(), "short" | "long"))
                    || (index + 1 == request.arguments.len()
                        && matches!(value.as_str(), "en_us" | "local"))
            });
        if !valid {
            diagnostics.push(argument_error(
                "RM-WEEKDAY-FORM",
                "Expected a day form ('short' or 'long') or language ('en_US' or 'local')",
                index,
            ));
        }
    }
    if request.outputs.requested.known_count().is_none() {
        let mut result = finish(entry, request, vec![dynamic_host()], diagnostics);
        result.dynamic_outputs = true;
        return result;
    }
    let shape = request
        .arguments
        .first()
        .map(date_array_shape)
        .unwrap_or(ShapeFact::Unknown);
    let rows = shape
        .element_count()
        .map_or(DimensionFact::Unknown, DimensionFact::Known);
    let count = request.outputs.requested.known_count().unwrap_or(1);
    if count > 2 {
        diagnostics.push(argument_error(
            "RM-WEEKDAY-OUTPUTS",
            "weekday supports at most two outputs",
            0,
        ));
    }
    let outputs = if count > 1 {
        vec![real_double(shape), character(rows)]
    } else {
        vec![real_double(shape)]
    };
    finish(entry, request, outputs, diagnostics)
}

mod intervals;
pub(super) use intervals::{eomday, etime, isbetween};
