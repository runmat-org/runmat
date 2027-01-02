use crate::catalog::inference::{argument_error, finish_fixed};
use crate::BuiltinCatalogEntry;
use runmat_types::*;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if !entry.descriptor.accepts_counts(request.arguments.len(), 1) {
        diagnostics.push(argument_error(
            "RM-DIAG-ARITY",
            "diag expects an input with optional offset, size and output controls",
            0,
        ));
        return finish_fixed(
            entry,
            request,
            ValueFact::unknown(DynamicReason::RuntimeValue),
            diagnostics,
        );
    }
    let input = &request.arguments[0];
    if !matches!(
        input.kind,
        ValueKindFact::Unknown
            | ValueKindFact::Numeric(_)
            | ValueKindFact::Logical
            | ValueKindFact::Character
    ) {
        diagnostics.push(argument_error(
            "RM-DIAG-INPUT",
            "diag requires numeric, logical, or character input",
            0,
        ));
    }
    if matches!(input.residency, ResidencyFact::Remote { .. }) {
        diagnostics.push(argument_error(
            "RM-DIAG-REMOTE",
            "diag does not accept distributed input",
            0,
        ));
    }
    let mut offset = Some(0isize);
    let mut offset_seen = false;
    let mut size = None;
    use super::{DiagOptions, DiagTemplate};
    let mut options = DiagOptions::default();
    let mut like_prototype = None;
    let mut unknown_control = false;
    for (index, control) in request.arguments.iter().enumerate().skip(1) {
        if like_prototype == Some(index) {
            continue;
        }
        if !unknown_control
            && matches!(
                control.residency,
                ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
            )
        {
            diagnostics.push(argument_error(
                "RM-DIAG-CONTROL-RESIDENCY",
                "diag controls must be host values except a like prototype",
                index,
            ));
        }
        if !unknown_control && matches!(control.kind, ValueKindFact::Logical) {
            diagnostics.push(argument_error(
                "RM-DIAG-OFFSET",
                "diag: diagonal controls must be real numeric values or text",
                index,
            ));
            continue;
        }
        match request.literals.literal_args.get(index) {
            Some(literal) if keyword(literal).is_some() => {
                let option = keyword(literal).expect("keyword checked");
                match options.take_keyword(&option) {
                    Ok(true) => like_prototype = Some(index + 1),
                    Ok(false) => {}
                    Err(message) => {
                        diagnostics.push(argument_error("RM-DIAG-OPTION", message, index))
                    }
                }
            }
            Some(literal) if !offset_seen && singleton_numeric_element(literal).is_some() => {
                offset_seen = true;
                let element = singleton_numeric_element(literal).expect("singleton checked");
                if matches!(element, LiteralValue::Unknown) {
                    unknown_control = true;
                    offset = None;
                } else {
                    offset = literal_offset(element);
                    if offset.is_none() {
                        diagnostics.push(argument_error(
                            "RM-DIAG-OFFSET",
                            "invalid diag offset",
                            index,
                        ));
                    }
                }
            }
            Some(literal)
                if size.is_none()
                    && (offset_seen
                        || matches!(
                            literal,
                            LiteralValue::Vector(_) | LiteralValue::Matrix(_)
                        ))
                    && !matches!(literal, LiteralValue::Unknown) =>
            {
                let values: Vec<_> = match literal {
                    LiteralValue::Vector(values) => values.iter().collect(),
                    LiteralValue::Matrix(rows)
                        if rows.len() == 1 || rows.iter().all(|row| row.len() == 1) =>
                    {
                        rows.iter().flatten().collect()
                    }
                    LiteralValue::Matrix(_) => Vec::new(),
                    single => vec![single],
                };
                if (1..=2).contains(&values.len())
                    && values.iter().any(|v| matches!(v, LiteralValue::Unknown))
                {
                    unknown_control = true;
                } else {
                    size = literal_size(&values);
                    if size.is_none() {
                        diagnostics.push(argument_error(
                            "RM-DIAG-SIZE",
                            "invalid diag size vector",
                            index,
                        ));
                    }
                }
            }
            Some(LiteralValue::Unknown) | None => {
                unknown_control = true;
            }
            Some(literal) if !offset_seen => {
                offset_seen = true;
                offset = literal_offset(literal);
                if offset.is_none() {
                    diagnostics.push(argument_error(
                        "RM-DIAG-OFFSET",
                        "invalid diag offset",
                        index,
                    ));
                }
            }
            _ => diagnostics.push(argument_error(
                "RM-DIAG-ARGUMENT",
                "diag does not accept another control argument",
                index,
            )),
        }
    }
    let vector_option = options.vector;
    let like = options.template == Some(DiagTemplate::Like);
    let numeric_kind = |class| {
        ValueKindFact::Numeric(NumericFact {
            class,
            domain: input.numeric().map_or(NumericDomain::Real, |n| n.domain),
        })
    };
    let output_kind = match options.template {
        Some(DiagTemplate::Double) => numeric_kind(NumericClass::Double),
        Some(DiagTemplate::Integer(class)) => numeric_kind(class.into()),
        Some(DiagTemplate::Logical) => ValueKindFact::Logical,
        _ => input.kind.clone(),
    };
    if input.storage == StorageFact::Sparse && options.template.is_some() {
        diagnostics.push(argument_error(
            "RM-DIAG-SPARSE",
            "sparse diag requires native output storage",
            0,
        ));
    }
    if like_prototype.is_some_and(|index| index >= request.arguments.len()) {
        diagnostics.push(argument_error(
            "RM-DIAG-LIKE",
            "diag like requires a prototype",
            request.arguments.len().saturating_sub(1),
        ));
    }
    let mut output = ValueFact::unknown(DynamicReason::RuntimeValue);
    output.kind = if like || unknown_control {
        ValueKindFact::Unknown
    } else {
        output_kind
    };
    use super::{DiagForm, DiagFormError};
    // An unknown dimension can turn extraction into construction. No column
    // extent is guaranteed until we know which form applies.
    let dimensions = match &input.shape {
        ShapeFact::Scalar => Some((1, 1)),
        ShapeFact::Shaped { dims } => {
            if dims
                .iter()
                .skip(2)
                .any(|d| matches!(d, DimensionFact::Known(n) if *n != 1))
            {
                diagnostics.push(argument_error(
                    "RM-DIAG-RANK",
                    "diag accepts only singleton dimensions beyond the second",
                    0,
                ));
            }
            match (dims.first(), dims.get(1)) {
                (None, None) => Some((1, 1)),
                (Some(DimensionFact::Known(n)), None) => Some((*n, 1)),
                (Some(DimensionFact::Known(m)), Some(DimensionFact::Known(n))) => Some((*m, *n)),
                _ => None,
            }
        }
        _ => None,
    };
    if !unknown_control {
        if let (Some((rows, columns)), Some(k)) = (dimensions, offset) {
            match DiagForm::select(rows, columns, k, size, vector_option) {
                Ok(form) => output.shape = ShapeFact::from(form.dimensions().map(Some).to_vec()),
                Err(error) => {
                    let (code, index) = match error {
                        DiagFormError::VectorInput => ("RM-DIAG-VECTOR", 0),
                        DiagFormError::VectorControls => ("RM-DIAG-VECTOR", 1),
                        DiagFormError::MatrixSize | DiagFormError::Overflow => ("RM-DIAG-SIZE", 0),
                    };
                    diagnostics.push(argument_error(code, error.message(), index));
                }
            }
        } else if vector_option && (size.is_some() || offset.is_some_and(|k| k != 0)) {
            diagnostics.push(argument_error(
                "RM-DIAG-VECTOR",
                DiagFormError::VectorControls.message(),
                1,
            ));
        }
    }
    output.storage = if like || unknown_control || input.residency != ResidencyFact::Host {
        StorageFact::Unknown
    } else if input.storage == StorageFact::Sparse {
        StorageFact::Sparse
    } else {
        StorageFact::Dense
    };
    output.layout = if output.storage == StorageFact::Dense {
        LayoutFact::ColumnMajor
    } else {
        LayoutFact::Unknown
    };
    output.residency = if like || unknown_control || input.residency != ResidencyFact::Host {
        ResidencyFact::Unknown
    } else {
        ResidencyFact::Host
    };
    if unknown_control {
        output.shape = ShapeFact::Unknown;
    }
    if !diagnostics.is_empty() {
        output.certainty = CertaintyFact::Dynamic(DynamicReason::UnsupportedRepresentation);
        output.shape = ShapeFact::Unknown;
    }
    finish_fixed(entry, request, output, diagnostics)
}

fn keyword(value: &LiteralValue) -> Option<String> {
    match value {
        LiteralValue::Character(value)
        | LiteralValue::String(value)
        | LiteralValue::Keyword(value) => Some(value.to_ascii_lowercase()),
        _ => None,
    }
}

fn singleton_numeric_element(value: &LiteralValue) -> Option<&LiteralValue> {
    match value {
        LiteralValue::Vector(values) if values.len() == 1 => values.first(),
        LiteralValue::Matrix(rows) if rows.len() == 1 && rows[0].len() == 1 => rows[0].first(),
        _ => None,
    }
}

fn literal_offset(value: &LiteralValue) -> Option<isize> {
    if let Some(integer) = value.integer_value_i128() {
        return isize::try_from(integer).ok();
    }
    super::diag_float_offset(LiteralContext::numeric_from_literal(value)?).ok()
}

fn literal_size(values: &[&LiteralValue]) -> Option<(usize, usize)> {
    let mut dimensions = values.iter().map(|value| {
        if let Some(integer) = value.integer_value_i128() {
            return usize::try_from(integer).ok();
        }
        let value = LiteralContext::numeric_from_literal(value)?;
        if !value.is_finite() || value.fract() != 0.0 || value < 0.0 || value >= usize::MAX as f64 {
            return None;
        }
        Some(value as usize)
    });
    let rows = dimensions.next()??;
    let columns = dimensions.next().unwrap_or(Some(rows))?;
    dimensions.next().is_none().then_some((rows, columns))
}

#[cfg(test)]
mod tests;
