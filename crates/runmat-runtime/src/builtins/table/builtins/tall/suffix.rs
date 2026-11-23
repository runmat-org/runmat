//! Retain a row suffix of compatible host batches and concatenate it once.

use super::error;
use crate::builtins::table::object::{
    row_append::{ArrayRowAppend, TabularRowAppend},
    table_object,
};
use crate::context::{host_allocation::CapturedHostAllocation, RuntimeContext};
use crate::execution::RootedValue;
use crate::{BuiltinResult, RuntimeError};
use runmat_value::Value;
use std::collections::VecDeque;

#[allow(clippy::large_enum_variant)]
enum Schema {
    Array(ArrayRowAppend),
    Tabular(TabularRowAppend),
}

struct Segment {
    value: RootedValue,
    physical_rows: usize,
    retained_rows: usize,
}

pub(super) struct Suffix {
    limit: Option<usize>,
    schema: Option<Schema>,
    rows: usize,
    segments: VecDeque<Segment>,
    empty: Option<RootedValue>,
}

impl Suffix {
    pub(super) fn new(limit: Option<usize>) -> Self {
        Self {
            limit,
            schema: None,
            rows: 0,
            segments: VecDeque::new(),
            empty: None,
        }
    }

    pub(super) async fn append(
        &mut self,
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        mut value: RootedValue,
    ) -> BuiltinResult<()> {
        // The conventional [] input is neutral under vertical concatenation.
        // It contributes no shape/class constraint and no observable row.
        if matches!(value.value(), Value::Tensor(tensor)
            if tensor.numeric_dtype() == runmat_value::NumericDType::F64 && tensor.shape() == [0, 0])
        {
            if self.schema.is_none() && self.empty.is_none() {
                self.empty = Some(value);
            }
            return Ok(());
        }
        let table = table_object(value.value());
        let physical = match (self.schema.as_mut(), table) {
            (Some(Schema::Tabular(schema)), Some(table)) => {
                schema.observe(runtime, allocation, table).await?
            }
            (Some(Schema::Array(schema)), None) => {
                schema.observe(runtime, allocation, value.value()).await?
            }
            (None, Some(table)) => {
                let (schema, physical) =
                    TabularRowAppend::start(runtime, allocation, table).await?;
                self.schema = Some(Schema::Tabular(schema));
                self.empty = None;
                physical
            }
            (None, None) => {
                let mut schema = ArrayRowAppend::new(runtime, allocation, value.value())?;
                let physical = schema.observe(runtime, allocation, value.value()).await?;
                self.schema = Some(Schema::Array(schema));
                self.empty = None;
                physical
            }
            _ => {
                return Err(incompatible(
                    "UniformRead batches changed between tabular and native arrays",
                ));
            }
        };
        if physical == 0 {
            if self.rows == 0 && self.empty.is_none() {
                self.empty = Some(value);
            }
            return Ok(());
        }
        self.empty = None;
        let retained = self.limit.map_or(physical, |limit| limit.min(physical));
        if let Some(limit) = self.limit {
            let allowed_previous = limit - retained;
            while self.rows > allowed_previous {
                let front = self
                    .segments
                    .front_mut()
                    .expect("retained rows have a segment");
                let discard = (self.rows - allowed_previous).min(front.retained_rows);
                self.rows -= discard;
                front.retained_rows -= discard;
                if front.retained_rows == 0 {
                    self.segments.pop_front();
                }
            }
        }
        if retained != physical {
            value = select(runtime, allocation, &value, retained)?;
        }
        self.rows = self
            .rows
            .checked_add(retained)
            .ok_or_else(|| incompatible("UniformRead row count exceeds the host index range"))?;
        self.segments.push_back(Segment {
            value,
            physical_rows: retained,
            retained_rows: retained,
        });
        Ok(())
    }

    pub(super) async fn finish(
        mut self,
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
    ) -> BuiltinResult<RootedValue> {
        if let Some(front) = self.segments.front_mut() {
            if front.physical_rows != front.retained_rows {
                front.value = select(runtime, allocation, &front.value, front.retained_rows)?;
            }
        }
        let batches = self
            .empty
            .iter()
            .chain(self.segments.iter().map(|segment| &segment.value));
        match self.schema {
            Some(Schema::Tabular(schema)) => {
                schema
                    .finish(runtime, allocation, batches.collect(), self.rows)
                    .await
            }
            Some(Schema::Array(schema)) => {
                let output = schema
                    .finish(
                        runtime,
                        allocation,
                        batches.map(|batch| batch.value().clone()).collect(),
                    )
                    .await?;
                RootedValue::in_captured_context(output, runtime, allocation)
            }
            None => {
                if let Some(empty) = self.empty {
                    Ok(empty)
                } else {
                    let output = crate::builtins::array::shape::vertcat::concatenate_host_values(
                        Vec::new(),
                    )?;
                    RootedValue::in_captured_context(output, runtime, allocation)
                }
            }
        }
    }
}

fn select(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    source: &RootedValue,
    rows: usize,
) -> BuiltinResult<RootedValue> {
    let result =
        super::super::selectors::select_tail_rows(Some(runtime), source.value().clone(), rows)?;
    RootedValue::in_captured_context(result, runtime, allocation)
}

fn incompatible(message: &'static str) -> RuntimeError {
    error("gather", "RunMat:tall:UniformRead", message)
}
