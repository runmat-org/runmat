use crate::catalog::entries::strings::transform::text_facts::*;
use crate::{catalog::inference::argument_error, BuiltinCatalogEntry};
use runmat_types::*;
pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    arity(
        request,
        super::STRSPLIT_INPUTS_BASE.len(),
        usize::MAX,
        &mut diagnostics,
    );
    let output = match request.arguments.first() {
        Some(value) => match value.kind {
            ValueKindFact::String => {
                if value.shape.element_count().is_some_and(|n| n != 1) {
                    diagnostics.push(argument_error(
                        "RM-CATALOG-STRSPLIT-SCALAR",
                        "strsplit requires scalar text",
                        0,
                    ));
                }
                host(ValueKindFact::String, ShapeFact::from(vec![Some(1), None]))
            }
            ValueKindFact::Character => {
                if !crate::catalog::inference::possible_character_row(&value.shape) {
                    diagnostics.push(argument_error(
                        "RM-CATALOG-STRSPLIT-ROW",
                        "strsplit requires one character row",
                        0,
                    ));
                }
                host(
                    ValueKindFact::Cell(CellFact {
                        element: Box::new(host(
                            ValueKindFact::Character,
                            ShapeFact::from(vec![Some(1), None]),
                        )),
                        elements: Vec::new(),
                        elements_complete: false,
                    }),
                    ShapeFact::from(vec![Some(1), None]),
                )
            }
            ValueKindFact::Unknown => unknown(),
            _ => {
                diagnostics.push(argument_error(
                    "RM-CATALOG-STRSPLIT-TEXT",
                    "strsplit requires scalar text, not a cell or numeric container",
                    0,
                ));
                unknown()
            }
        },
        None => unknown(),
    };
    use crate::{
        bind_optional_then_pairs, OptionLayoutError, OptionSlot, StrsplitDelimiterType,
        StrsplitOption,
    };
    let controls = bind_optional_then_pairs(
        request.arguments.len().saturating_sub(1),
        |i| {
            let index = i + 1;
            if let Some(key) = request.literals.literal_string_at(index) {
                return Ok(StrsplitOption::parse(&key).map(OptionSlot::Option));
            }
            let value = &request.arguments[index];
            match value.kind {
                ValueKindFact::Unknown
                | ValueKindFact::String
                | ValueKindFact::Character
                | ValueKindFact::Cell(_) => Ok(Some(OptionSlot::Deferred)),
                _ => Err(index),
            }
        },
        |i, control| {
            let index = i + 1;
            let value = &request.arguments[index];
            let text = request.literals.literal_string_at(index);
            let valid = match value.kind {
                ValueKindFact::Unknown => true,
                ValueKindFact::Logical
                | ValueKindFact::Numeric(NumericFact {
                    domain: NumericDomain::Real,
                    ..
                }) => {
                    matches!(
                        control,
                        OptionSlot::Deferred
                            | OptionSlot::Option(StrsplitOption::CollapseDelimiters)
                    ) && !value.shape.is_definitely_nonscalar()
                }
                ValueKindFact::Cell(_) => {
                    !value.shape.is_definitely_nonscalar()
                        || matches!(control, OptionSlot::Positional)
                }
                ValueKindFact::String if value.shape.is_definitely_nonscalar() => {
                    matches!(control, OptionSlot::Positional)
                }
                ValueKindFact::Character | ValueKindFact::String => match control {
                    OptionSlot::Option(StrsplitOption::DelimiterType) => text
                        .as_deref()
                        .is_none_or(|mode| StrsplitDelimiterType::parse(mode).is_some()),
                    OptionSlot::Option(StrsplitOption::CollapseDelimiters) => text
                        .as_deref()
                        .is_none_or(|v| super::parse_split_logical(v).is_some()),
                    _ => true,
                },
                _ => false,
            };
            if valid {
                Ok(())
            } else {
                Err(index)
            }
        },
        |error| match error {
            OptionLayoutError::UnknownName(i) | OptionLayoutError::MissingValue(i) => i + 1,
        },
    );
    if let Err(index) = controls {
        diagnostics.push(argument_error(
            "RM-CATALOG-STRSPLIT-CONTROL",
            "expected a delimiter or complete CollapseDelimiters and DelimiterType pairs",
            index,
        ));
    }
    crate::catalog::inference::finish_fixed_outputs(
        entry,
        request,
        vec![output; super::STRSPLIT_OUTPUT.len()],
        diagnostics,
    )
}
fn unknown() -> ValueFact {
    ValueFact::unknown(DynamicReason::RuntimeValue)
}
fn arity(
    request: &CallRequest,
    min: usize,
    max: usize,
    diagnostics: &mut Vec<InferenceDiagnostic>,
) {
    if !(min..=max).contains(&request.arguments.len()) {
        diagnostics.push(argument_error(
            "RM-CATALOG-STRSPLIT-ARITY",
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
        let entry = &super::super::STRSPLIT_CATALOG_ENTRY;
        let mut request = CallRequest {
            arguments: Vec::new(),
            literals: LiteralContext::default(),
            outputs: OutputSelection::default(),
        };
        assert!(!infer(&request, entry).diagnostics.is_empty());
        request.arguments = vec![ValueFact::scalar(ValueKindFact::Logical); 1];
        assert!(!infer(&request, entry).diagnostics.is_empty());
        let scalar = ValueFact::scalar(ValueKindFact::String);
        let text = scalar.clone();
        request.arguments = vec![text];
        let result = infer(&request, entry);
        assert!(result.diagnostics.is_empty(), "{:#?}", result.diagnostics);
        assert_eq!(result.outputs[0].kind, ValueKindFact::String);
        assert_eq!(
            result.outputs[0].shape,
            ShapeFact::from(vec![Some(1), None])
        );
        request.arguments.extend([scalar.clone(), scalar.clone()]);
        request.literals = LiteralContext::new(vec![
            LiteralValue::String("ab".into()),
            LiteralValue::Character("DelimiterType".into()),
            LiteralValue::Character("BadMode".into()),
        ]);
        assert!(!infer(&request, entry).diagnostics.is_empty());
        request.literals.literal_args[2] = LiteralValue::Character("RegularExpression".into());
        assert!(infer(&request, entry).diagnostics.is_empty());
        request.literals.literal_args[1] = LiteralValue::Character("CollapseDelimiters".into());
        request.literals.literal_args[2] = LiteralValue::Character(" OFF ".into());
        assert!(infer(&request, entry).diagnostics.is_empty());
        request.literals.literal_args[2] = LiteralValue::Character("sometimes".into());
        assert!(!infer(&request, entry).diagnostics.is_empty());
        request.arguments[2] = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
            class: NumericClass::UInt64,
            domain: NumericDomain::Real,
        }));
        request.literals.literal_args.pop();
        assert!(infer(&request, entry).diagnostics.is_empty());
        request.arguments.pop();
        assert!(!infer(&request, entry).diagnostics.is_empty());
        request.literals = LiteralContext::default();
        assert!(infer(&request, entry).diagnostics.is_empty());
    }
}
