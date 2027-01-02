use super::facts::*;
use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::BuiltinCatalogEntry;
use runmat_types::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SortForm {
    Values,
    Indices,
    Predicate,
}

pub(super) fn options(
    request: &CallRequest,
    predicate: bool,
    diagnostics: &mut Vec<InferenceDiagnostic>,
) {
    let mut dimension_seen = false;
    let mut index = 1;
    while index < request.arguments.len() {
        if let Some(option) = request.literals.literal_string_at(index) {
            let option = super::sort_option_name(option.trim(), predicate);
            let accepted_flag = matches!(option, "ascend" | "ascending" | "descend" | "descending")
                || (predicate
                    && matches!(
                        option,
                        "rows" | "monotonic" | "strictascend" | "strictdescend" | "strictmonotonic"
                    ));
            if accepted_flag {
                index += 1;
                continue;
            }
            let choices: Option<&[&str]> = match option {
                "comparisonmethod" => Some(&["auto", "real", "abs", "magnitude"]),
                "missingplacement" => Some(&["auto", "first", "last"]),
                _ => None,
            };
            if let Some(choices) = choices {
                index += 1;
                if index == request.arguments.len() {
                    diagnostics.push(argument_error(
                        "RM-SORTING-OPTION-VALUE",
                        "name-value option requires a value",
                        index - 1,
                    ));
                    break;
                }
                if text_option(request, index, diagnostics)
                    .is_some_and(|value| !choices.contains(&value.as_str()))
                {
                    diagnostics.push(argument_error(
                        "RM-SORTING-OPTION-VALUE",
                        "unsupported option value",
                        index,
                    ));
                }
            } else {
                diagnostics.push(argument_error(
                    "RM-SORTING-OPTION",
                    "unsupported sorting option",
                    index,
                ));
            }
        } else {
            let value = &request.arguments[index];
            // Sort and argsort skip an empty numeric or logical placeholder
            // before the dimension. Issorted parses a dimension directly.
            let placeholder_kind = matches!(value.kind, ValueKindFact::Logical)
                || matches!(value.kind, ValueKindFact::Numeric(n) if n.domain == NumericDomain::Real);
            if !predicate
                && !dimension_seen
                && placeholder_kind
                && value.shape.may_be_empty()
                && value.storage != StorageFact::Scalar
                && request.literals.numeric_at(index).is_none()
                && !matches!(
                    request.literals.literal_args.get(index),
                    Some(LiteralValue::Bool(_))
                )
            {
                index += 1;
                continue;
            }
            match value.kind {
                ValueKindFact::Unknown | ValueKindFact::Character | ValueKindFact::String => {}
                ValueKindFact::Numeric(numeric) => {
                    let invalid = numeric.domain != NumericDomain::Real
                        || dimension_seen
                        || value.shape.is_definitely_nonscalar()
                        || request.literals.numeric_at(index).is_some_and(|number| {
                            !number.is_finite() || number <= 0.0 || number.fract() != 0.0
                        });
                    if invalid {
                        diagnostics.push(argument_error(
                            "RM-SORTING-DIMENSION",
                            "dimension must be a positive integer scalar",
                            index,
                        ));
                    }
                    dimension_seen = true;
                }
                _ => diagnostics.push(argument_error(
                    "RM-SORTING-OPTION",
                    "unsupported dimension or option",
                    index,
                )),
            }
        }
        index += 1;
    }
}

pub(super) fn infer(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    form: SortForm,
) -> CallInference {
    let mut diagnostics = Vec::new();
    count(request, 1, &mut diagnostics);
    let input = argument(request, 0);
    let mut index_shape = input.shape.clone();
    let object_values = form == SortForm::Values
        && matches!(&input.kind,ValueKindFact::Object(obj) if obj.runtime_class.as_ref().is_some_and(|c|c.is(standard::DATETIME)||c.is(standard::DURATION)||c.is(standard::CATEGORICAL)));
    if object_values {
        if let ValueKindFact::Object(obj) = &input.kind {
            if obj
                .runtime_class
                .as_ref()
                .is_some_and(|c| c.is(standard::CATEGORICAL))
            {
                index_shape = obj
                    .properties
                    .get("Codes")
                    .map(|v| v.shape.clone())
                    .unwrap_or(ShapeFact::Unknown);
            }
        }
    } else if let (SortForm::Values, ValueKindFact::Cell(cell)) = (form, &input.kind) {
        // Cellstr content may be dynamic. Reject proven non-character entries
        // and matrices. Option availability depends on the execution profile.
        let invalid = |element: &ValueFact| match element.kind {
            ValueKindFact::Unknown => false,
            ValueKindFact::Character => {
                dimension(&element.shape, 0).is_some_and(|rows| rows > 1)
                    || element.shape.rank().is_some_and(|rank| rank > 2)
            }
            _ => true,
        };
        if cell.elements.iter().any(invalid) || (!cell.elements_complete && invalid(&cell.element))
        {
            diagnostics.push(argument_error(
                "RM-SORTING-INPUT",
                "sort requires a cell array of character vectors",
                0,
            ));
        }
    } else if form != SortForm::Values || !sparse_elements(&input) {
        accepted_data(
            &input,
            form != SortForm::Indices,
            false,
            &mut diagnostics,
            0,
        );
    }
    options(request, form == SortForm::Predicate, &mut diagnostics);
    let outputs = match form {
        SortForm::Predicate => vec![logical(ShapeFact::Scalar, ResidencyFact::Host)],
        SortForm::Indices => vec![index(index_shape, input.residency.clone())],
        SortForm::Values => vec![input.clone(), index(index_shape, input.residency.clone())],
    };
    finish_fixed_outputs(entry, request, outputs, diagnostics)
}
