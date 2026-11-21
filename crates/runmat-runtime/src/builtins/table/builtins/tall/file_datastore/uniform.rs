//! Retain a row suffix of compatible host batches and concatenate it once.

use super::error;
use crate::context::{host_allocation::CapturedHostAllocation, RuntimeContext};
use crate::execution::RootedValue;
use crate::{BuiltinResult, RuntimeError};
use runmat_value::Value;
use std::collections::VecDeque;

#[derive(PartialEq, Eq)]
struct Schema {
    class: String,
    complex: bool,
    trailing: Vec<usize>,
}

impl Schema {
    fn read(value: &Value) -> BuiltinResult<(Self, usize)> {
        if !matches!(
            value,
            Value::Num(_)
                | Value::Int(_)
                | Value::Tensor(_)
                | Value::Complex(_, _)
                | Value::ComplexTensor(_)
                | Value::Bool(_)
                | Value::LogicalArray(_)
                | Value::CharArray(_)
                | Value::String(_)
                | Value::StringArray(_)
                | Value::Cell(_)
        ) || crate::dispatcher::value_contains_gpu(value)
        {
            return Err(incompatible(
                "UniformRead requires compatible native host array batches",
            ));
        }
        let dimensions = crate::builtins::common::shape::value_dimensions_borrowed(value)?;
        let shape = dimensions.as_slice();
        let mut trailing = shape.get(1..).unwrap_or_default().to_vec();
        // Ordinal row selection and concatenation use implicit singleton
        // axes. A trailing singleton cannot cause a false schema change.
        while trailing.len() > 1 && trailing.last() == Some(&1) {
            trailing.pop();
        }
        if trailing.is_empty() {
            trailing.push(1);
        }
        Ok((
            Self {
                class: crate::builtins::introspection::class_identity::class_name_view(value)
                    .to_owned(),
                complex: matches!(value, Value::Complex(..) | Value::ComplexTensor(_)),
                trailing,
            },
            shape.first().copied().unwrap_or(1),
        ))
    }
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

    pub(super) fn append(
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
        let (schema, physical) = Schema::read(value.value())?;
        match self.schema.as_ref() {
            Some(previous) if previous != &schema => {
                return Err(incompatible(
                    "UniformRead batches changed class, complexity or trailing dimensions",
                ));
            }
            None => {
                self.schema = Some(schema);
                self.empty = None; // A typed empty can replace a prior [].
            }
            Some(_) => {}
        }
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

    pub(super) fn finish(
        mut self,
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
    ) -> BuiltinResult<RootedValue> {
        if let Some(empty) = self.empty {
            return Ok(empty);
        }
        if let Some(front) = self.segments.front_mut() {
            if front.physical_rows != front.retained_rows {
                front.value = select(runtime, allocation, &front.value, front.retained_rows)?;
            }
        }
        let output = crate::builtins::array::shape::vertcat::concatenate_host_values(
            self.segments
                .iter()
                .map(|segment| segment.value.value().clone())
                .collect(),
        )?;
        RootedValue::in_captured_context(output, runtime, allocation)
    }
}

fn select(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    source: &RootedValue,
    rows: usize,
) -> BuiltinResult<RootedValue> {
    let result = super::super::super::selectors::select_tail_rows(
        Some(runtime),
        source.value().clone(),
        rows,
    )?;
    RootedValue::in_captured_context(result, runtime, allocation)
}

fn incompatible(message: &'static str) -> RuntimeError {
    error("gather", "RunMat:tall:UniformRead", message)
}
