//! Parquet nested columns that have an exact table or cell representation.
use super::{invalid_variable, naming, projection, ParquetColumnBuilder, TABLE_CLASS};
use crate::builtins::table::object::table_from_retained_columns_with_class_and_height;
use crate::context::RuntimeContext;
use crate::BuiltinResult;
use arrow_array::{Array, GenericListArray, GenericStringArray, OffsetSizeTrait, StructArray};
use arrow_schema::{DataType, Fields};
use runmat_builtins::ParquetVariableNamingRule;
use runmat_value::{StringArray, StringElement, Value};

pub(in crate::builtins::table) fn plain_nested_parquet_field(kind: &DataType) -> bool {
    matches!(
        kind,
        DataType::Boolean
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float64
            | DataType::Utf8
            | DataType::LargeUtf8
    )
}

pub(super) struct StructColumn {
    fields: Fields,
    columns: Vec<ParquetColumnBuilder>,
    rows: usize,
}

impl StructColumn {
    pub(super) fn new(fields: &Fields) -> BuiltinResult<Self> {
        if fields.is_empty()
            || fields
                .iter()
                .any(|field| !plain_nested_parquet_field(field.data_type()))
        {
            return Err(invalid_variable("parquetread: a nested table requires supported flat string, double, integer, or logical columns"));
        }
        Ok(Self {
            fields: fields.clone(),
            columns: fields
                .iter()
                .map(|field| ParquetColumnBuilder::from_arrow(field, None))
                .collect::<BuiltinResult<_>>()?,
            rows: 0,
        })
    }

    pub(super) fn append(&mut self, input: &dyn Array) -> BuiltinResult<()> {
        let structure = input
            .as_any()
            .downcast_ref::<StructArray>()
            .ok_or_else(|| invalid_variable("parquetread: invalid STRUCT column"))?;
        if structure.fields() != &self.fields || structure.null_count() != 0 {
            return Err(invalid_variable(
                "parquetread: nested table fields changed or a STRUCT row is null",
            ));
        }
        for (input, column) in structure.columns().iter().zip(&mut self.columns) {
            if input.null_count() != 0
                && !matches!(
                    input.data_type(),
                    DataType::Utf8 | DataType::LargeUtf8 | DataType::Float64
                )
            {
                return Err(invalid_variable(
                    "parquetread: null logical or integer nested table values are unavailable",
                ));
            }
            projection::append_array(input.as_ref(), column)?;
        }
        self.rows = self.rows.checked_add(structure.len()).ok_or_else(|| {
            invalid_variable("parquetread: nested table height exceeds the host index range")
        })?;
        Ok(())
    }

    pub(super) async fn finish(
        self,
        runtime: Option<&RuntimeContext>,
        rule: ParquetVariableNamingRule,
    ) -> BuiltinResult<Value> {
        let physical = self
            .fields
            .iter()
            .map(|field| field.name().clone())
            .collect::<Vec<_>>();
        let names = naming::project(physical.iter().map(String::as_str), &physical, rule)?;
        let mut columns = Vec::with_capacity(self.columns.len());
        for column in self.columns {
            // These admitted primitive columns cannot suspend for host time
            // services. Use the same conversion as a top-level column.
            columns.push(Box::pin(column.into_value(runtime, rule)).await?);
        }
        table_from_retained_columns_with_class_and_height(
            runtime,
            TABLE_CLASS,
            names,
            columns.iter(),
            None,
            Some(self.rows),
        )
    }
}

pub(super) fn append_lists<O: OffsetSizeTrait>(
    input: &dyn Array,
    output: &mut Vec<Value>,
) -> BuiltinResult<()> {
    let lists = input
        .as_any()
        .downcast_ref::<GenericListArray<O>>()
        .ok_or_else(|| invalid_variable("parquetread: invalid LIST column"))?;
    for row in 0..lists.len() {
        if lists.is_null(row) {
            return Err(invalid_variable(
                "parquetread: a null LIST cannot be read as an empty string vector",
            ));
        }
        let values = lists.value(row);
        let strings = match values.data_type() {
            DataType::Utf8 => string_vector::<i32>(values.as_ref())?,
            DataType::LargeUtf8 => string_vector::<i64>(values.as_ref())?,
            _ => {
                return Err(invalid_variable(
                    "parquetread: expected string-valued LIST items",
                ))
            }
        };
        output.push(strings);
    }
    Ok(())
}

fn string_vector<O: OffsetSizeTrait>(values: &dyn Array) -> BuiltinResult<Value> {
    let values = values
        .as_any()
        .downcast_ref::<GenericStringArray<O>>()
        .ok_or_else(|| invalid_variable("parquetread: invalid LIST string storage"))?;
    let entries = values
        .iter()
        .map(|item| match item {
            Some(text) => StringElement::text(text),
            None => StringElement::Missing,
        })
        .collect();
    StringArray::from_elements_unbounded(entries, vec![values.len(), 1])
        .map(Value::StringArray)
        .map_err(invalid_variable)
}
