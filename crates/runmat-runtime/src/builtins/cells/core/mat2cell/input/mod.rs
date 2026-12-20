mod numeric;
mod text;

use runmat_value::{CharArray, ComplexTensor, LogicalArray, StringArray, Tensor, Value};

use super::error::{
    mat2cell_error_with_message, MAT2CELL_ERROR_INTERNAL, MAT2CELL_ERROR_INVALID_INPUT,
};
use crate::builtins::common::tensor;
use crate::BuiltinResult;

enum Storage {
    Sparse(runmat_value::SparseTensor),
    Numeric(Tensor),
    Complex(ComplexTensor),
    Logical(LogicalArray),
    String(StringArray),
    Character(CharArray),
}

pub(super) struct Input {
    storage: Storage,
    shape: Vec<usize>,
    dimensions: Vec<usize>,
}

impl Input {
    pub(super) fn new(value: Value) -> BuiltinResult<Self> {
        let storage = match value {
            Value::SparseTensor(value) => Storage::Sparse(value),
            Value::Tensor(value) => Storage::Numeric(value),
            Value::ComplexTensor(value) => Storage::Complex(value),
            Value::LogicalArray(value) => Storage::Logical(value),
            Value::String(value) => Storage::String(StringArray::from_elements_unbounded(vec![value], vec![1, 1]).map_err(internal)?),
            Value::StringArray(value) => Storage::String(value),
            Value::CharArray(value) => Storage::Character(value),
            Value::Complex(real, imaginary) => Storage::Complex(ComplexTensor::new(vec![(real, imaginary)], vec![1, 1]).map_err(internal)?),
            Value::Num(_) | Value::Int(_) | Value::Bool(_) => Storage::Numeric(tensor::value_into_tensor_for("mat2cell", value).map_err(invalid)?),
            other => return Err(invalid(format!("unsupported input type {__vt_other}; expected a numeric, logical, string, or character array", __vt_other = crate::value_text!(other)))),
        };
        let shape = source_shape(&storage);
        let dimensions = normalized_dimensions(&shape);
        Ok(Self {
            storage,
            shape,
            dimensions,
        })
    }

    pub(super) fn dimensions(&self) -> &[usize] {
        &self.dimensions
    }

    pub(super) fn extract(&self, start: &[usize], sizes: &[usize]) -> BuiltinResult<Value> {
        match &self.storage {
            Storage::Sparse(value) => sparse_block(value, start, sizes),
            Storage::Numeric(value) => numeric::real(value, &self.shape, start, sizes),
            Storage::Complex(value) => numeric::complex(value, &self.shape, start, sizes),
            Storage::Logical(value) => numeric::logical(value, &self.shape, start, sizes),
            Storage::String(value) => text::string(value, &self.shape, start, sizes),
            Storage::Character(value) => text::character(value, start, sizes),
        }
    }
}

fn source_shape(storage: &Storage) -> Vec<usize> {
    let shape = match storage {
        Storage::Sparse(value) => vec![value.rows, value.cols],
        Storage::Numeric(value) => value.shape().to_vec(),
        Storage::Complex(value) => value.shape().to_vec(),
        Storage::Logical(value) => value.shape.to_vec(),
        Storage::String(value) if value.shape.is_empty() => vec![1, value.rows()],
        Storage::String(value) => value.shape.as_slice().to_vec(),
        Storage::Character(value) => vec![value.rows, value.cols],
    };
    match shape.len() {
        0 => vec![1, 1],
        1 => vec![1, shape[0]],
        _ => shape,
    }
}

fn normalized_dimensions(shape: &[usize]) -> Vec<usize> {
    match shape.len() {
        0 => vec![1, 1],
        1 => vec![1, shape[0]],
        _ => shape.to_vec(),
    }
}

fn invalid(detail: String) -> crate::RuntimeError {
    mat2cell_error_with_message(format!("mat2cell: {detail}"), &MAT2CELL_ERROR_INVALID_INPUT)
}

fn internal(error: impl std::fmt::Display) -> crate::RuntimeError {
    mat2cell_error_with_message(format!("mat2cell: {error}"), &MAT2CELL_ERROR_INTERNAL)
}

// A rectangular partition selects a contiguous run of stored rows per column.
fn sparse_block(
    source: &runmat_value::SparseTensor,
    start: &[usize],
    sizes: &[usize],
) -> BuiltinResult<Value> {
    use crate::indexing::{plan::admission::Owner, read_slice::sparse_output};
    if sizes[2..].iter().any(|&size| size != 1) {
        return Err(invalid("sparse blocks must be two-dimensional".into()));
    }
    let context = crate::context::legacy::active();
    let owner = Owner::new(context.as_ref())?;
    let mut work = 0;
    let entries = |col: usize| {
        let col = start[1] + col;
        let offset = source.col_ptrs[col];
        let rows = &source.row_indices[offset..source.col_ptrs[col + 1]];
        let begin = rows.partition_point(|&row| row < start[0]);
        let end = rows.partition_point(|&row| row < start[0] + sizes[0]);
        offset + begin..offset + end
    };
    let mut count = 0;
    for col in 0..sizes[1] {
        sparse_output::step(&owner, &mut work)?;
        count += entries(col).len();
    }
    sparse_output::build(context.as_ref(), source, sizes[0], sizes[1], count, |out| {
        let mut index = 0;
        out.pointer(0, 0)?;
        for col in 0..sizes[1] {
            sparse_output::step(&owner, &mut work)?;
            for entry in entries(col) {
                sparse_output::step(&owner, &mut work)?;
                out.set(
                    index,
                    source.row_indices[entry] - start[0],
                    sparse_output::element(source, entry),
                )?;
                index += 1;
            }
            out.pointer(col + 1, index)?;
        }
        Ok(())
    })
    .map(Value::SparseTensor)
}
