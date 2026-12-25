//! Executor-neutral MATLAB `for` iteration semantics.
//!
//! MATLAB iterates a value by columns: the iterable is evaluated once, its
//! second dimension determines the iteration count, and each iteration binds
//! the equivalent of `value(:, column)`. Executors own control-flow state;
//! this module owns the value semantics of that operation.

use runmat_value::{CellArray, CharArray, LogicalArray, ObjectArray, SymbolicArray, Value};

pub use crate::builtins::array::creation::colon::DoubleProgression;
use crate::execution::RootedValue;
use crate::indexing::plan::{build_index_plan, IndexPlan};
use crate::indexing::read_slice::{
    gather_string_slice, read_complex_slice_from_plan, read_gpu_slice_from_plan,
    read_sparse_slice_from_plan, read_tensor_slice_from_plan,
};
use crate::indexing::selectors::SliceSelector;
use crate::{call_builtin_async, RuntimeError};

/// A snapshot of one MATLAB `for` iterable.
///
/// The source value is cloned once when the loop is entered. Later workspace
/// mutation therefore cannot change the loop's remaining values.
#[derive(Debug, Clone)]
pub struct ForColumnIterator {
    source: IterationSource,
    next_column: usize,
    column_count: usize,
}

#[derive(Debug, Clone)]
enum IterationSource {
    Columns(RootedValue),
    /// `for k = start:step:stop` over real double scalars. The loop binds the
    /// same doubles the `colon` row vector holds, one at a time, without
    /// building or placing that vector.
    Progression(DoubleProgression),
}

impl ForColumnIterator {
    /// Capture an iterable and resolve its MATLAB-visible second dimension.
    pub async fn new(source: Value) -> Result<Self, RuntimeError> {
        let source = RootedValue::new(source).map_err(|error| error.into_runtime_error())?;
        let size = call_builtin_async("size", &[source.value().clone(), Value::Num(2.0)]).await?;
        let column_count = dimension_extent(&size)?;
        Ok(Self {
            source: IterationSource::Columns(source),
            next_column: 0,
            column_count,
        })
    }

    /// Capture `start:step:stop` when all three operands are real double
    /// scalars (`Value::Num`). Returns `None` for any other operand, which
    /// iterates the value the `colon` builtin returns instead.
    pub fn real_double_range(
        start: &Value,
        step: Option<&Value>,
        stop: &Value,
    ) -> Result<Option<Self>, RuntimeError> {
        let (Value::Num(start), Value::Num(stop)) = (start, stop) else {
            return Ok(None);
        };
        let step = match step {
            None => 1.0,
            Some(Value::Num(step)) => *step,
            Some(_) => return Ok(None),
        };
        let progression = DoubleProgression::new(*start, step, *stop)?;
        Ok(Some(Self {
            column_count: progression.len(),
            source: IterationSource::Progression(progression),
            next_column: 0,
        }))
    }

    /// Return the next column, or `None` once the captured iterable is exhausted.
    pub async fn next(&mut self) -> Result<Option<RootedValue>, RuntimeError> {
        if self.next_column >= self.column_count {
            return Ok(None);
        }
        let column = self.next_column;
        self.next_column += 1;
        match &self.source {
            IterationSource::Columns(source) => read_column(source, column).await.map(Some),
            IterationSource::Progression(progression) => {
                progression_column(progression, column).map(Some)
            }
        }
    }

    /// The next column when it needs no asynchronous work: the end of the
    /// loop, or the next element of a double range. `None` means the caller
    /// must await [`ForColumnIterator::next`].
    pub fn next_ready(&mut self) -> Option<Result<Option<RootedValue>, RuntimeError>> {
        if self.next_column >= self.column_count {
            return Some(Ok(None));
        }
        let IterationSource::Progression(progression) = &self.source else {
            return None;
        };
        let column = progression_column(progression, self.next_column);
        self.next_column += 1;
        Some(column.map(Some))
    }
}

fn progression_column(
    progression: &DoubleProgression,
    column: usize,
) -> Result<RootedValue, RuntimeError> {
    RootedValue::new(Value::Num(progression.element(column)))
        .map_err(|error| error.into_runtime_error())
}

fn dimension_extent(value: &Value) -> Result<usize, RuntimeError> {
    match value {
        Value::Num(value)
            if value.is_finite()
                && value.fract() == 0.0
                && *value >= 0.0
                && *value <= usize::MAX as f64 =>
        {
            Ok(*value as usize)
        }
        Value::Int(value) => value.try_to_usize().ok_or_else(invalid_dimension),
        other => Err(crate::runtime_error::semantic_error(
            "InvalidLoopDimension",
            format!(
                "size returned a non-scalar loop dimension: {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn invalid_dimension() -> RuntimeError {
    crate::runtime_error::semantic_error(
        "InvalidLoopDimension",
        "size returned a loop dimension outside platform limits",
    )
}

async fn read_column(source: &Value, column: usize) -> Result<RootedValue, RuntimeError> {
    let value = match source {
        Value::Tensor(value) => {
            read_tensor_slice_from_plan(value, &column_plan(value.shape(), column)?)
        }
        Value::ComplexTensor(value) => {
            read_complex_slice_from_plan(value, &column_plan(value.shape(), column)?)
        }
        Value::SparseTensor(value) => {
            read_sparse_slice_from_plan(value, &column_plan(&value.shape(), column)?)
        }
        Value::GpuTensor(value) => {
            read_gpu_slice_from_plan(value, &column_plan(value.shape(), column)?)
        }
        Value::StringArray(value) => {
            gather_string_slice(value, &column_plan(&value.shape, column)?)
        }
        Value::LogicalArray(value) => gather_logical(value, &column_plan(&value.shape, column)?),
        Value::CharArray(value) => gather_char(value, &column_plan(value.shape(), column)?),
        Value::Cell(value) => gather_cell(value, &column_plan(&value.shape, column)?),
        Value::ObjectArray(value) => {
            gather_object_array(value, &column_plan(value.shape(), column)?)
        }
        Value::SymbolicArray(value) => gather_symbolic(value, &column_plan(&value.shape, column)?),
        Value::Object(_) | Value::HandleObject(_) => {
            let path = crate::object::indexing::ObjectSubscriptPath::single(
                crate::object::indexing::ObjectSubscript::parentheses(
                    crate::object::indexing::ObjectIndexSelector::IndexValues {
                        components: runmat_value::ExactArrayStorage::shared_unbounded(vec![
                            crate::object::indexing::ObjectIndexComponent::Colon,
                            Value::Num((column + 1) as f64).into(),
                        ]),
                    },
                ),
            );
            return crate::object::protocol::read_subscript_path_with_access(
                source.clone(),
                path,
                crate::object::protocol::ObjectAccessContext::default(),
            )
            .await;
        }
        // MATLAB scalars have size 1x1 and bind as themselves.
        value => Ok(value.clone()),
    }?;
    RootedValue::new(value).map_err(|error| error.into_runtime_error())
}

fn column_plan(shape: &[usize], column: usize) -> Result<IndexPlan, RuntimeError> {
    build_index_plan(
        &[SliceSelector::Colon, SliceSelector::Scalar(column + 1)],
        2,
        shape,
    )
}

fn gather_logical(value: &LogicalArray, plan: &IndexPlan) -> Result<Value, RuntimeError> {
    let data = gather(&value.data, plan, "logical")?;
    if data.len() == 1 {
        return Ok(Value::Bool(data[0] != 0));
    }
    LogicalArray::new(data, plan.output_shape.clone())
        .map(Value::LogicalArray)
        .map_err(shape_error)
}

fn gather_char(value: &CharArray, plan: &IndexPlan) -> Result<Value, RuntimeError> {
    let data = gather(&value.to_column_major(), plan, "character")?;
    let context = crate::context::legacy::active();
    CharArray::from_column_major(
        data,
        plan.row_major_output_shape_in_context(context.as_ref())?,
    )
    .map(Value::CharArray)
    .map_err(shape_error)
}

fn gather_cell(value: &CellArray, plan: &IndexPlan) -> Result<Value, RuntimeError> {
    let indices = plan
        .indices
        .iter()
        .map(|index| *index as usize + 1)
        .collect::<Vec<_>>();
    crate::object::cell::gather_cell_paren_linear_indices(value, &indices, &plan.output_shape)
}

fn gather_object_array(value: &ObjectArray, plan: &IndexPlan) -> Result<Value, RuntimeError> {
    if let [index] = plan.indices.as_slice() {
        return value.get_linear(*index as usize).cloned().ok_or_else(|| {
            crate::runtime_error::semantic_error("IndexOutOfBounds", "Index out of bounds")
        });
    }
    let context = crate::context::legacy::active();
    crate::execution::object_array::select(
        value,
        plan.indices.iter().map(|&index| index as usize),
        &plan.output_shape,
        context.as_ref(),
    )
    .map(|output| output.with_owned(|value| value))
}

fn gather_symbolic(value: &SymbolicArray, plan: &IndexPlan) -> Result<Value, RuntimeError> {
    let data = gather(value.data(), plan, "symbolic")?;
    SymbolicArray::new(data, plan.output_shape.clone())
        .map(Value::SymbolicArray)
        .map_err(shape_error)
}

fn gather<T: Clone>(data: &[T], plan: &IndexPlan, kind: &str) -> Result<Vec<T>, RuntimeError> {
    plan.indices
        .iter()
        .map(|index| {
            data.get(*index as usize).cloned().ok_or_else(|| {
                crate::runtime_error::semantic_error(
                    "IndexOutOfBounds",
                    format!("{kind} loop column index is out of bounds"),
                )
            })
        })
        .collect()
}

fn shape_error(error: impl std::fmt::Display) -> RuntimeError {
    crate::runtime_error::semantic_error("ShapeMismatch", error.to_string())
}

#[cfg(test)]
mod tests;
