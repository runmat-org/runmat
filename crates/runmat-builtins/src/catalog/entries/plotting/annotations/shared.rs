use crate::{
    catalog::inference::{
        argument_error, finish_fixed_outputs, known_axes_target,
        known_invalid_scalar_object_handle, possible_axes_target,
    },
    BuiltinCatalogEntry,
};
use runmat_types::*;

#[derive(Clone, Copy)]
pub(super) enum AnnotationForm {
    AxesText,
    AxesNumericText,
    FigureLabel,
    PositionedText,
    ReferenceLine,
}

fn text_candidate(value: &ValueFact, numeric_allowed: bool) -> bool {
    matches!(
        value.kind,
        ValueKindFact::Unknown
            | ValueKindFact::String
            | ValueKindFact::Character
            | ValueKindFact::Cell(_)
    ) || (numeric_allowed
        && matches!(
            value.kind,
            ValueKindFact::Numeric(NumericFact {
                domain: NumericDomain::Real,
                ..
            })
        )
        && value.shape.element_count().is_none_or(|n| n == 1))
}

fn real_numeric_candidate(value: &ValueFact) -> bool {
    matches!(
        value.kind,
        ValueKindFact::Unknown
            | ValueKindFact::Numeric(NumericFact {
                domain: NumericDomain::Real,
                ..
            })
    ) && value.storage != StorageFact::Sparse
}

fn scalar_numeric_candidate(value: &ValueFact) -> bool {
    real_numeric_candidate(value) && value.shape.element_count().is_none_or(|count| count == 1)
}

fn positioned_form_possible(args: &[ValueFact], target: bool, three_dimensional: bool) -> bool {
    let offset = usize::from(target);
    let coordinate_count = if three_dimensional { 3 } else { 2 };
    let label_index = offset + coordinate_count;
    args.len() > label_index
        && (!target || possible_axes_target(&args[0]))
        && args[offset..label_index]
            .iter()
            .all(scalar_numeric_candidate)
        && text_candidate(&args[label_index], false)
}

pub(super) fn infer(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    form: AnnotationForm,
) -> CallInference {
    let mut diagnostics = Vec::new();
    let args = &request.arguments;
    let first = args.first();
    // `xline(ax, x, ___)`: a leading graphics object, or a leading axes
    // candidate followed by known numeric coordinates, is the axes target.
    let reference_offset = usize::from(
        matches!(form, AnnotationForm::ReferenceLine)
            && first.is_some_and(|value| {
                matches!(value.kind, ValueKindFact::Object(_))
                    || (known_axes_target(value)
                        && args.get(1).is_some_and(|next| {
                            matches!(
                                next.kind,
                                ValueKindFact::Numeric(_) | ValueKindFact::Logical
                            )
                        }))
            }),
    );
    if reference_offset == 1 && first.is_some_and(|value| !possible_axes_target(value)) {
        diagnostics.push(argument_error(
            "RM-CATALOG-REFERENCE-LINE-TARGET",
            "reference line target must be a scalar axes handle",
            0,
        ));
    }
    let coordinate = args.get(reference_offset);
    let minimum = match form {
        AnnotationForm::AxesText
        | AnnotationForm::AxesNumericText
        | AnnotationForm::FigureLabel
        | AnnotationForm::ReferenceLine => 1,
        AnnotationForm::PositionedText => 3,
    };
    if args.len() < minimum + reference_offset {
        diagnostics.push(argument_error(
            "RM-CATALOG-ANNOTATION-ARITY",
            "annotation arguments are incomplete",
            args.len(),
        ));
    }
    if !matches!(form, AnnotationForm::PositionedText) {
        for (index, value) in args.iter().enumerate() {
            if matches!(
                value.residency,
                ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
            ) {
                diagnostics.push(argument_error(
                    "RM-CATALOG-ANNOTATION-RESIDENCY",
                    "graphics annotation controls must be host values",
                    index,
                ));
            }
        }
    }
    match form {
        AnnotationForm::AxesText
        | AnnotationForm::AxesNumericText
        | AnnotationForm::FigureLabel => {
            if let Some(value) = first {
                let numeric_allowed = !matches!(form, AnnotationForm::AxesText);
                let ordinary = text_candidate(value, numeric_allowed);
                let target_class = if matches!(form, AnnotationForm::FigureLabel) {
                    standard::FIGURE
                } else {
                    standard::AXES
                };
                let possible_target = match value.kind {
                    ValueKindFact::Object(_) => {
                        !known_invalid_scalar_object_handle(value, &[target_class])
                    }
                    _ => possible_axes_target(value),
                };
                let targeted =
                    args.len() >= 2 && possible_target && text_candidate(&args[1], numeric_allowed);
                if !ordinary && !targeted {
                    diagnostics.push(argument_error(
                        "RM-CATALOG-ANNOTATION-TEXT",
                        "annotation text must be a supported text or scalar numeric value",
                        0,
                    ));
                }
            }
        }
        AnnotationForm::PositionedText => {
            let possible = [false, true].into_iter().any(|target| {
                [false, true].into_iter().any(|three_dimensional| {
                    positioned_form_possible(args, target, three_dimensional)
                })
            });
            if args.len() >= 3 && !possible {
                diagnostics.push(argument_error(
                    "RM-CATALOG-TEXT-FORM",
                    "text requires real scalar coordinates and a text label",
                    0,
                ));
            }
        }
        AnnotationForm::ReferenceLine => {
            if let Some(value) = coordinate {
                if !real_numeric_candidate(value) && !matches!(value.kind, ValueKindFact::Logical) {
                    diagnostics.push(argument_error(
                        "RM-CATALOG-REFERENCE-LINE-COORDINATE",
                        "reference line coordinates must be real numeric values",
                        reference_offset,
                    ));
                }
            }
        }
    }
    let mut output = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Double,
        domain: NumericDomain::Real,
    }));
    if matches!(form, AnnotationForm::ReferenceLine) {
        if let Some(count) = coordinate.and_then(|value| value.shape.element_count()) {
            if count != 1 {
                output.shape = ShapeFact::from(vec![Some(1), Some(count)]);
                output.storage = StorageFact::Dense;
            }
        } else {
            output.shape = ShapeFact::from(vec![Some(1), None]);
            output.storage = StorageFact::Dense;
        }
    }
    let handles = if entry.identity.name == "title"
        && args.len() >= 2
        && ((args.len().is_multiple_of(2) && text_candidate(&args[0], true))
            || (args.len() % 2 == 1 && possible_axes_target(&args[0])))
    {
        vec![output.clone(), output]
    } else {
        vec![output]
    };
    finish_fixed_outputs(entry, request, handles, diagnostics)
}
