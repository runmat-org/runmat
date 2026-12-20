use super::super::{
    facts::*,
    set_facts::{output_shape, ElementShape, RecordMode},
};
use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::BuiltinCatalogEntry;
use runmat_types::*;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    count(request, 1, &mut diagnostics);
    let input = argument(request, 0);
    let categorical = matches!(&input.kind, ValueKindFact::Object(obj) if obj.runtime_class.as_ref().is_some_and(|class|class.is(standard::CATEGORICAL)));
    let table = matches!(&input.kind,ValueKindFact::Object(o) if o.runtime_class.as_ref().is_some_and(|c|c.is(standard::TABLE)||c.is(standard::TIMETABLE)));
    if !table
        && !categorical
        && !crate::catalog::inference::is_temporal(&input)
        && !sparse_elements(&input)
    {
        accepted_data(&input, true, false, &mut diagnostics, 0);
    }
    let mut flags = super::UniqueSelection::default();
    let mut dynamic = false;
    let mut index = 1;
    while index < request.arguments.len() {
        let option = text_option(request, index, &mut diagnostics);
        if let Some(word) = option {
            let flag = super::unique_option(word.trim()).unwrap_or(&word);
            if let Err(error) = flags.push(flag) {
                diagnostics.push(argument_error(error.code, error.message, index));
            }
            if flag == "treatmissingasdistinct" {
                index += 1;
                if index == request.arguments.len() {
                    diagnostics.push(argument_error(
                        "RM-UNIQUE-OPTION",
                        "TreatMissingAsDistinct requires a scalar logical value",
                        index - 1,
                    ));
                    break;
                }
                let value = &request.arguments[index];
                if value.shape.is_definitely_nonscalar()
                    || !matches!(
                        value.kind,
                        ValueKindFact::Unknown
                            | ValueKindFact::Logical
                            | ValueKindFact::Numeric(NumericFact {
                                domain: NumericDomain::Real,
                                ..
                            })
                    )
                    || request
                        .literals
                        .numeric_at(index)
                        .is_some_and(|v| v != 0.0 && v != 1.0)
                {
                    diagnostics.push(argument_error(
                        "RM-UNIQUE-OPTION",
                        "TreatMissingAsDistinct requires logical or numeric zero/one",
                        index,
                    ));
                }
            }
        } else {
            dynamic = true;
        }
        index += 1;
    }
    if (categorical || table || crate::catalog::inference::is_temporal(&input)) && flags.legacy {
        diagnostics.push(argument_error(
            "RM-UNIQUE-OPTION",
            "object inputs do not support legacy",
            0,
        ));
    }
    let rows = if table || flags.rows {
        RecordMode::Rows
    } else if dynamic {
        RecordMode::Unknown
    } else {
        RecordMode::Elements
    };
    if rows == RecordMode::Rows {
        matrix(&input, 0, &mut diagnostics);
    }
    let mut values = input.clone();
    if sparse_elements(&input) {
        if flags.rows {
            diagnostics.push(argument_error(
                "RM-SORTING-INPUT",
                "unique requires element selection for sparse inputs",
                0,
            ));
        }
        values.storage = StorageFact::Dense;
        values.residency = ResidencyFact::Host;
    }
    if table {
        return finish_fixed_outputs(
            entry,
            request,
            vec![
                values,
                super::super::facts::index(column(None), input.residency.clone()),
                super::super::facts::index(column(None), input.residency.clone()),
            ],
            diagnostics,
        );
    }
    values.shape = output_shape(&input, None, rows, ElementShape::PreserveVector);
    let mapping_length = match rows {
        RecordMode::Rows => dimension(&input.shape, 0),
        RecordMode::Elements => input.shape.element_count(),
        RecordMode::Unknown => None,
    };
    let shape = |length| {
        if dynamic && !flags.rows {
            return ShapeFact::Unknown;
        }
        if flags.legacy && !flags.rows {
            match dimension(&input.shape, 0) {
                Some(1) if input.shape.rank() == Some(2) => {
                    return ShapeFact::from(vec![Some(1), length])
                }
                Some(1) | None => return ShapeFact::Unknown,
                _ => {}
            }
        }
        column(length)
    };
    finish_fixed_outputs(
        entry,
        request,
        vec![
            values,
            super::super::facts::index(shape(None), input.residency.clone()),
            super::super::facts::index(shape(mapping_length), input.residency.clone()),
        ],
        diagnostics,
    )
}
