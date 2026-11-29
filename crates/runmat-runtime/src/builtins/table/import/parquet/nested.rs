//! Parquet LIST and STRUCT columns, read as cell columns and nested tables.
use super::{invalid_variable, naming, projection, ParquetColumnBuilder, TABLE_CLASS};
use crate::builtins::table::object::table_from_retained_columns_with_class_and_height;
use crate::context::RuntimeContext;
use crate::BuiltinResult;
use arrow_array::{Array, ArrayRef, GenericListArray, OffsetSizeTrait, StructArray};
use arrow_schema::{DataType, FieldRef, Fields};
use runmat_builtins::ParquetVariableNamingRule;
use runmat_value::{CellArray, Value};

pub(super) struct StructColumn {
    fields: Fields,
    columns: Vec<ParquetColumnBuilder>,
    rows: usize,
}

impl StructColumn {
    /// Every field type that reads as a top-level column reads as a nested
    /// table variable, including lists, categoricals, timestamps and deeper
    /// structs, so parquetwrite's nested tables and timetables read back.
    pub(super) fn new(fields: &Fields) -> BuiltinResult<Self> {
        if fields.is_empty() {
            return Err(invalid_variable(
                "parquetread: a nested table requires at least one field",
            ));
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
            // Use the same conversion as a top-level column.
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

/// A LIST column reads as a cell column vector. Each row's items read with
/// the same conversion as a top-level column of the item type, so a row is a
/// column vector of numbers, logicals or strings, a cell of nested lists, or
/// a table of struct items. Null numeric items read as NaN and null strings
/// as missing.
pub(super) struct ListColumn {
    item: FieldRef,
    rows: Vec<ArrayRef>,
}

impl ListColumn {
    pub(super) fn new(item: &FieldRef) -> BuiltinResult<Self> {
        // Validate the item type once, before any rows are read.
        ParquetColumnBuilder::from_arrow(item, None)?;
        Ok(Self {
            item: item.clone(),
            rows: Vec::new(),
        })
    }

    pub(super) fn append(&mut self, input: &dyn Array) -> BuiltinResult<()> {
        match input.data_type() {
            DataType::List(_) => self.append_rows::<i32>(input),
            DataType::LargeList(_) => self.append_rows::<i64>(input),
            _ => Err(invalid_variable("parquetread: invalid LIST column")),
        }
    }

    fn append_rows<O: OffsetSizeTrait>(&mut self, input: &dyn Array) -> BuiltinResult<()> {
        let lists = input
            .as_any()
            .downcast_ref::<GenericListArray<O>>()
            .ok_or_else(|| invalid_variable("parquetread: invalid LIST column"))?;
        for row in 0..lists.len() {
            if lists.is_null(row) {
                return Err(invalid_variable(
                    "parquetread: a null LIST row has no cell representation",
                ));
            }
            self.rows.push(lists.value(row));
        }
        Ok(())
    }

    pub(super) async fn finish(
        self,
        runtime: Option<&RuntimeContext>,
        rule: ParquetVariableNamingRule,
    ) -> BuiltinResult<Value> {
        let mut values = Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            let mut column = ParquetColumnBuilder::from_arrow(&self.item, None)?;
            projection::append_array(row.as_ref(), &mut column)?;
            values.push(Box::pin(column.into_value(runtime, rule)).await?);
        }
        let len = values.len();
        CellArray::new(values, len, 1)
            .map(Value::Cell)
            .map_err(invalid_variable)
    }
}
