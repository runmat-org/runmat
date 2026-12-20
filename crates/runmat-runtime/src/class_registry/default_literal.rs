//! Values of folded class property default arrays (`B = [1 2 3]`, `C = {}`).
//!
//! The compilers fold a constant bracket or brace literal into row-major scalar
//! elements of one class. These helpers own the storage layout of the result so
//! every registration path builds the same value.

use runmat_value::{CellArray, LogicalArray, StringArray, Tensor, Value};

fn column_major<T: Clone>(rows: usize, cols: usize, row_major: &[T]) -> Vec<T> {
    let mut data = Vec::with_capacity(row_major.len());
    for col in 0..cols {
        for row in 0..rows {
            data.push(row_major[row * cols + col].clone());
        }
    }
    data
}

/// Build a numeric, logical or string array from row-major scalar elements.
/// An array with no elements is a double array of the given shape.
pub fn default_matrix_value(
    rows: usize,
    cols: usize,
    elements: Vec<Value>,
) -> Result<Value, String> {
    if elements.len() != rows * cols {
        return Err("class default array shape does not match its elements".into());
    }
    if elements.iter().all(|value| matches!(value, Value::Bool(_))) && !elements.is_empty() {
        let bits: Vec<u8> = elements
            .iter()
            .map(|value| u8::from(matches!(value, Value::Bool(true))))
            .collect();
        return Ok(Value::LogicalArray(LogicalArray::new(
            column_major(rows, cols, &bits),
            vec![rows, cols],
        )?));
    }
    if elements
        .iter()
        .all(|value| matches!(value, Value::String(_)))
        && !elements.is_empty()
    {
        let text: Vec<String> = elements
            .iter()
            .map(|value| match value {
                Value::String(text) => text.as_str().unwrap_or_default().to_owned(),
                _ => unreachable!("all elements are strings"),
            })
            .collect();
        return Ok(Value::StringArray(StringArray::new(
            column_major(rows, cols, &text),
            vec![rows, cols],
        )?));
    }
    let mut numbers = Vec::with_capacity(elements.len());
    for value in &elements {
        numbers.push(match value {
            Value::Num(number) => *number,
            Value::Bool(flag) => f64::from(u8::from(*flag)),
            _ => return Err("class default array mixes element classes".into()),
        });
    }
    Ok(Value::Tensor(Tensor::new(
        column_major(rows, cols, &numbers),
        vec![rows, cols],
    )?))
}

/// Build a cell array from row-major elements.
pub fn default_cell_value(rows: usize, cols: usize, elements: Vec<Value>) -> Result<Value, String> {
    Ok(Value::Cell(CellArray::new(elements, rows, cols)?))
}

#[cfg(test)]
mod tests;
