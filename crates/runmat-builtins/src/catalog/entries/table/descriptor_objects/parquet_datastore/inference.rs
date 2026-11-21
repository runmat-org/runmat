use super::super::facts::*;
use crate::catalog::inference::{argument_error, finish_fixed};
use crate::{
    BuiltinCatalogEntry, ParquetDatastoreControl, ParquetOutputType, ParquetPartitionMethod,
    ParquetVariableNamingRule,
};
use runmat_types::*;
use std::collections::BTreeMap;
// The shared runtime guard rejects native integer payloads recursively.
// Callable contracts are not payloads; only captures participate in this check.
fn rejected_integer(value: &ValueFact) -> bool {
    match &value.kind {
        ValueKindFact::Numeric(numeric) => numeric.class.integer_class().is_some(),
        ValueKindFact::Cell(cell) => {
            rejected_integer(&cell.element) || cell.elements.iter().any(rejected_integer)
        }
        ValueKindFact::Struct(structure) => {
            structure.fields.values().any(rejected_integer)
                || structure
                    .elements
                    .iter()
                    .any(|fields| fields.values().any(rejected_integer))
        }
        ValueKindFact::Object(object) => object.properties.values().any(rejected_integer),
        ValueKindFact::Callable(callable) => callable.captures.iter().any(rejected_integer),
        _ => false,
    }
}
pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    use ParquetDatastoreControl::*;
    let mut diagnostics = Vec::new();
    option_pairs(request, &mut diagnostics);
    if let Some(location) = request.arguments.first() {
        let possible = match &location.kind {
            ValueKindFact::Unknown
            | ValueKindFact::String
            | ValueKindFact::Character
            | ValueKindFact::Cell(_) => true,
            ValueKindFact::Object(object) => object
                .runtime_class
                .as_ref()
                .is_none_or(|class| class.is(crate::FILE_SET_CLASS)),
            _ => false,
        };
        if !possible && !rejected_integer(location) {
            diagnostics.push(argument_error(
                "RM-PARQUET-DATASTORE-LOCATION",
                super::PARQUET_DATASTORE_LOCATION_ERROR.message,
                0,
            ));
        }
    }
    for (index, value) in request.arguments.iter().enumerate() {
        if rejected_integer(value) {
            diagnostics.push(argument_error(
                "RM-PARQUET-DATASTORE-INTEGER",
                "typed-integer constructor arguments are not supported",
                index,
            ));
        }
    }
    let mut read_size = string();
    let mut projection = BTreeMap::new();
    let mut complete = true;
    for index in (1..request.arguments.len().saturating_sub(1)).step_by(2) {
        text(request, index, &mut diagnostics);
        let Some(name) = request.literals.literal_string_at(index) else {
            read_size = ValueFact::unknown(DynamicReason::RuntimeValue);
            complete = false;
            continue;
        };
        match ParquetDatastoreControl::parse(&name) {
            Some(BlockSize) => positive_double(request, index + 1, &mut diagnostics),
            Some(PartitionMethod) => {
                text(request, index + 1, &mut diagnostics);
                if request
                    .literals
                    .literal_string_at(index + 1)
                    .is_some_and(|label| ParquetPartitionMethod::parse_label(&label).is_none())
                {
                    diagnostics.push(argument_error(
                        "RM-PARQUET-DATASTORE-PARTITION-METHOD",
                        "PartitionMethod must be auto, file, bytes, or rowgroup",
                        index + 1,
                    ));
                }
            }
            Some(ReadSize) => {
                let value = &request.arguments[index + 1];
                match value.kind {
                    ValueKindFact::String | ValueKindFact::Character => {
                        text(request, index + 1, &mut diagnostics);
                        if request
                            .literals
                            .literal_string_at(index + 1)
                            .is_some_and(|text| {
                                !text.eq_ignore_ascii_case("file")
                                    && !text.eq_ignore_ascii_case("rowgroup")
                            })
                        {
                            diagnostics.push(argument_error(
                                "RM-PARQUET-DATASTORE-READ-SIZE",
                                "ReadSize must be file, rowgroup, or a positive double integer",
                                index + 1,
                            ));
                        }
                        read_size = string();
                    }
                    ValueKindFact::Unknown => {
                        read_size = ValueFact::unknown(DynamicReason::RuntimeValue)
                    }
                    _ => {
                        positive_double(request, index + 1, &mut diagnostics);
                        read_size = double();
                    }
                }
            }
            Some(control @ (VariableNames | SelectedVariableNames)) => {
                projection.insert(
                    control.label(),
                    ValueFact::unknown(DynamicReason::RuntimeValue),
                );
            }
            Some(control @ (OutputType | VariableNamingRule)) => {
                text(request, index + 1, &mut diagnostics);
                if request.literals.literal_string_at(index + 1).is_some_and(
                    |label| match control {
                        OutputType => ParquetOutputType::parse_label(&label).is_none(),
                        _ => ParquetVariableNamingRule::parse_label(&label).is_none(),
                    },
                ) {
                    diagnostics.push(argument_error(
                        "RM-PARQUET-DATASTORE-PROJECTION",
                        "invalid Parquet datastore output or naming option",
                        index + 1,
                    ));
                }
                projection.insert(control.label(), string());
            }
            Some(RowTimes) => {
                let fact = match request.arguments[index + 1].kind {
                    ValueKindFact::String | ValueKindFact::Character => string(),
                    ValueKindFact::Numeric(_) => double(),
                    _ => ValueFact::unknown(DynamicReason::RuntimeValue),
                };
                projection.insert(RowTimes.label(), fact);
            }
            Some(RowFilter) => {
                projection.insert(RowFilter.label(), retained(request, index + 1));
            }
            Some(option @ (FileExtensions | IncludeSubfolders)) => {
                projection.insert(option.label(), retained(request, index + 1));
            }
            None => diagnostics.push(argument_error(
                "RM-PARQUET-DATASTORE-OPTION",
                "unsupported parquetDatastore option",
                index,
            )),
        }
    }
    projection.extend([
        ("Files", ValueFact::unknown(DynamicReason::RuntimeValue)),
        ("Folders", ValueFact::unknown(DynamicReason::RuntimeValue)),
        ("ReadSize", read_size),
        ("BlockSize", double()),
        ("PartitionMethod", string()),
    ]);
    for control in [VariableNames, SelectedVariableNames] {
        projection
            .entry(control.label())
            .or_insert_with(|| ValueFact::unknown(DynamicReason::RuntimeValue));
    }
    let mut fact = object(
        super::PARQUET_DATASTORE_CLASS,
        &projection.into_iter().collect::<Vec<_>>(),
    );
    if let ValueKindFact::Object(object) = &mut fact.kind {
        object.properties_complete = complete;
        object.handle_semantics = Some(true);
    }
    finish_fixed(entry, request, fact, diagnostics)
}
