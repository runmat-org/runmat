use crate::catalog::inference::{argument_error, finish_fixed};
use crate::BuiltinCatalogEntry;
use runmat_types::*;
use std::collections::BTreeMap;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        diagnostics.push(argument_error(
            "RM-PARQUETREAD-ARITY",
            "filename and complete name-value pairs are required",
            0,
        ));
    }
    if request
        .arguments
        .first()
        .is_some_and(|fact| !super::scalar_text_input(fact))
        || request
            .literals
            .literal_string_at(0)
            .is_some_and(|name| name.is_empty())
    {
        diagnostics.push(argument_error(
            "RM-PARQUETREAD-FILENAME",
            "filename must be nonempty scalar text",
            0,
        ));
    }
    use super::{ParquetOutputType, ParquetReadControl, ParquetVariableNamingRule};
    let mut output_type = Some(ParquetOutputType::Auto);
    let mut has_axis = false;
    let mut unknown_option = false;
    for index in (1..request.arguments.len()).step_by(2) {
        if !super::scalar_text_input(&request.arguments[index]) {
            diagnostics.push(argument_error(
                "RM-PARQUETREAD-OPTION-NAME",
                "option names must be scalar text",
                index,
            ));
            continue;
        }
        let Some(name) = request.literals.literal_string_at(index) else {
            // A later dynamic option may replace an earlier OutputType.
            output_type = None;
            unknown_option = true;
            continue;
        };
        match super::ParquetReadControl::parse(&name) {
            None => diagnostics.push(argument_error(
                "RM-PARQUETREAD-OPTION",
                "unsupported Parquet option",
                index,
            )),
            Some(ParquetReadControl::RowFilter) => {
                if let Some(value) = request.arguments.get(index + 1) {
                    match &value.kind {
                        ValueKindFact::Unknown => {}
                        ValueKindFact::Object(object)
                            if object
                                .runtime_class
                                .as_ref()
                                .is_none_or(|class| class.is(crate::ROWFILTER_STANDARD_CLASS)) => {}
                        _ => diagnostics.push(argument_error(
                            "RM-PARQUETREAD-ROWFILTER",
                            "RowFilter requires a typed row predicate",
                            index + 1,
                        )),
                    }
                }
            }
            Some(ParquetReadControl::OutputType) => {
                if let Some(label) = request.literals.literal_string_at(index + 1) {
                    output_type = ParquetOutputType::parse_label(&label);
                    if output_type.is_none() {
                        diagnostics.push(argument_error(
                            "RM-PARQUETREAD-OUTPUT-TYPE",
                            "OutputType must be auto, table, or timetable",
                            index + 1,
                        ));
                    }
                } else {
                    output_type = None;
                }
            }
            Some(ParquetReadControl::VariableNamingRule) => {
                if request
                    .literals
                    .literal_string_at(index + 1)
                    .is_some_and(|label| ParquetVariableNamingRule::parse_label(&label).is_none())
                {
                    diagnostics.push(argument_error(
                        "RM-PARQUETREAD-VARIABLE-NAMING-RULE",
                        "VariableNamingRule must be modify or preserve",
                        index + 1,
                    ));
                }
            }
            Some(
                ParquetReadControl::RowTimes
                | ParquetReadControl::StartTime
                | ParquetReadControl::SampleRate
                | ParquetReadControl::TimeStep,
            ) => has_axis = true,
            _ => {}
        }
    }
    if output_type == Some(ParquetOutputType::Table) && has_axis {
        diagnostics.push(argument_error(
            "RM-PARQUETREAD-TIMETABLE",
            "timetable row-time options require OutputType auto or timetable",
            0,
        ));
    }
    let class = match output_type {
        Some(ParquetOutputType::Table) => Some(standard::TABLE.owned()),
        Some(ParquetOutputType::Timetable) => Some(standard::TIMETABLE.owned()),
        Some(ParquetOutputType::Auto) if has_axis => Some(standard::TIMETABLE.owned()),
        Some(ParquetOutputType::Auto) if !unknown_option => Some(standard::TABLE.owned()),
        _ => None,
    };
    // The scalar value is a tabular object, not a scalar struct or a matrix of
    // the external file's unknown row/column geometry.
    let output = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: class,
            properties: BTreeMap::new(),
            properties_complete: false,
            handle_semantics: Some(false),
        }),
        ShapeFact::Scalar,
        StorageFact::Opaque,
    );
    finish_fixed(entry, request, output, diagnostics)
}
