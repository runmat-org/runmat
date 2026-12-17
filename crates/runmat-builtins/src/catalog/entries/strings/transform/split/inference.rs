use crate::catalog::entries::strings::transform::text_facts::*;
use crate::{catalog::inference::argument_error, BuiltinCatalogEntry};
use runmat_types::*;
pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    arity(
        request,
        super::SPLIT_INPUTS_BASE.len(),
        usize::MAX,
        &mut diagnostics,
    );
    if request.arguments.first().is_some_and(|input| {
        invalid_text(input, CellTextPolicy::ScalarElements) || nonmatrix(&input.shape)
    }) {
        diagnostics.push(argument_error(
            "RM-CATALOG-SPLIT-TEXT",
            "split currently requires scalar or two-dimensional text containers",
            0,
        ));
    }
    use crate::{bind_optional_then_pairs, OptionLayoutError, OptionSlot, SplitOption};
    let first = request
        .literals
        .literal_string_at(1)
        .as_deref()
        .map_or(OptionSlot::Deferred, |name| {
            SplitOption::parse(name).map_or(OptionSlot::Positional, OptionSlot::Option)
        });
    let numeric = request.arguments.get(2).and_then(|v| match v.kind {
        ValueKindFact::Unknown => None,
        ValueKindFact::Numeric(_) => Some(true),
        _ => Some(false),
    });
    let layout =
        super::SplitLayout::select(request.arguments.len().saturating_sub(1), first, numeric);
    let dim = layout.dimension_index().is_some();
    if dim
        && (!real_control(&request.arguments[2])
            || request.arguments[2].shape.is_definitely_nonscalar()
            || request.literals.numeric_at(2).is_some_and(|d| {
                d.fract() != 0.0 || !(1.0..=super::MAX_SPLIT_DIMENSION as f64).contains(&d)
            }))
    {
        diagnostics.push(argument_error(
            "RM-CATALOG-SPLIT-DIMENSION",
            "expected a supported positive integer dimension",
            2,
        ));
    }
    let index = |i: usize| i + 1 + usize::from(dim && i > 0);
    let controls = bind_optional_then_pairs(
        request.arguments.len().saturating_sub(1 + usize::from(dim)),
        |i| {
            let n = index(i);
            if let Some(key) = request.literals.literal_string_at(n) {
                return Ok(SplitOption::parse(&key).map(OptionSlot::Option));
            }
            match request.arguments[n].kind {
                ValueKindFact::Unknown
                | ValueKindFact::Character
                | ValueKindFact::String
                | ValueKindFact::Cell(_) => Ok(Some(OptionSlot::Deferred)),
                _ => Err(n),
            }
        },
        |i, slot| {
            let n = index(i);
            let value = &request.arguments[n];
            if matches!(slot, OptionSlot::Positional)
                || matches!(value.kind, ValueKindFact::Unknown)
            {
                return Ok(());
            }
            let valid = match value.kind {
                ValueKindFact::Logical
                | ValueKindFact::Numeric(NumericFact {
                    domain: NumericDomain::Real,
                    ..
                }) => !value.shape.is_definitely_nonscalar(),
                ValueKindFact::String | ValueKindFact::Character | ValueKindFact::Cell(_) => {
                    request
                        .literals
                        .literal_string_at(n)
                        .is_none_or(|s| crate::parse_split_logical(&s).is_some())
                }
                _ => false,
            };
            if valid {
                Ok(())
            } else {
                Err(n)
            }
        },
        |error| match error {
            OptionLayoutError::MissingValue(i) | OptionLayoutError::UnknownName(i) => index(i),
        },
    );
    if let Err(n) = controls {
        diagnostics.push(argument_error(
            "RM-CATALOG-SPLIT-CONTROL",
            "expected a text delimiter, optional dimension and complete logical option pairs",
            n,
        ));
    }
    let output = host(ValueKindFact::String, output_shape(request, layout));
    crate::catalog::inference::finish_fixed_outputs(
        entry,
        request,
        vec![output; super::SPLIT_OUTPUT.len()],
        diagnostics,
    )
}
fn output_shape(request: &CallRequest, layout: super::SplitLayout) -> ShapeFact {
    // Token counts depend on text contents. Only the surrounding geometry is
    // static; a dynamic explicit dimension cannot be guessed as the default.
    if matches!(
        layout,
        super::SplitLayout::DelimiterAndDimension | super::SplitLayout::Deferred
    ) {
        return ShapeFact::Unknown;
    }
    let Some(input) = request.arguments.first() else {
        return ShapeFact::Unknown;
    };
    let Some(dims) = text_shape(input).known_dims() else {
        return ShapeFact::Unknown;
    };
    let rows = dims.first().copied().flatten();
    let cols = dims.get(1).copied().flatten();
    if rows == Some(0) || cols == Some(0) {
        return ShapeFact::from(vec![rows, cols]);
    }
    match (rows, cols) {
        (Some(1), Some(1)) => ShapeFact::from(vec![None, Some(1)]),
        (_, Some(1)) => ShapeFact::from(vec![rows, None]),
        (_, Some(_)) => ShapeFact::from(vec![rows, cols, None]),
        _ => ShapeFact::Unknown,
    }
}
fn arity(
    request: &CallRequest,
    min: usize,
    max: usize,
    diagnostics: &mut Vec<InferenceDiagnostic>,
) {
    if !(min..=max).contains(&request.arguments.len()) {
        diagnostics.push(argument_error(
            "RM-CATALOG-SPLIT-ARITY",
            "unsupported input count",
            request.arguments.len().min(max),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn identity_facts_reject_missing_and_nontext_inputs() {
        let entry = &super::super::SPLIT_CATALOG_ENTRY;
        let mut request = CallRequest {
            arguments: Vec::new(),
            literals: LiteralContext::default(),
            outputs: OutputSelection::default(),
        };
        assert!(!infer(&request, entry).diagnostics.is_empty());
        request.arguments = vec![ValueFact::scalar(ValueKindFact::Logical); 1];
        assert!(!infer(&request, entry).diagnostics.is_empty());
        let text = ValueFact::proven(
            ValueKindFact::String,
            ShapeFact::from(vec![Some(2), Some(3)]),
            StorageFact::Dense,
        );
        request.arguments = vec![text];
        let result = infer(&request, entry);
        request.arguments.extend([
            ValueFact::scalar(ValueKindFact::String),
            ValueFact::scalar(ValueKindFact::Logical),
        ]);
        request.literals = LiteralContext::new(vec![
            LiteralValue::String("abc".into()),
            LiteralValue::Character("IncludeDelimiters".into()),
        ]);
        assert!(infer(&request, entry).diagnostics.is_empty());
        assert_eq!(
            infer(&request, entry).outputs[0].shape,
            result.outputs[0].shape
        );
        request.arguments[2] = ValueFact::scalar(ValueKindFact::Unknown);
        assert_eq!(
            infer(&request, entry).outputs[0].shape,
            result.outputs[0].shape
        );
        request.arguments.pop();
        assert!(!infer(&request, entry).diagnostics.is_empty());
        assert!(result.diagnostics.is_empty(), "{:#?}", result.diagnostics);
        assert_eq!(result.outputs[0].kind, ValueKindFact::String);
        assert_eq!(
            result.outputs[0].shape,
            ShapeFact::from(vec![Some(2), Some(3), None])
        );
    }
}
