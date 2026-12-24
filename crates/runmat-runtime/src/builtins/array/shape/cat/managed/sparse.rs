//! Write each output column in row order without expanding implicit zeros.
use super::*;
use crate::indexing::{
    plan::admission::Owner,
    read_slice::sparse_output::{self, Destination, Element},
};
use runmat_value::{ComplexElement, ExactHostSparseClass as Class};

fn shape(value: &Value) -> BuiltinResult<[usize; 2]> {
    if let Value::SparseTensor(s) = value {
        return Ok([s.rows, s.cols]);
    }
    let dims = source_shape(value)?;
    if dims.iter().skip(2).any(|&n| n != 1) {
        return Err(cat_err("cat: sparse concatenation requires matrices"));
    }
    Ok([
        dims.first().copied().unwrap_or(1),
        dims.get(1).copied().unwrap_or(1),
    ])
}

fn class(values: FunctionArgumentView<'_>, omit_empty: bool) -> BuiltinResult<Class> {
    let mut single = false;
    let mut complex = false;
    let mut integer = None;
    let mut logical = true;
    for value in values {
        if omit_empty && shape(value)?.contains(&0) {
            continue;
        }
        let dtype = match value {
            Value::SparseTensor(s) => {
                complex |= s.is_complex();
                s.numeric_dtype()
            }
            Value::Tensor(t) => Some(t.numeric_dtype()),
            Value::ComplexTensor(t) => {
                complex = true;
                Some(t.numeric_dtype())
            }
            Value::Int(v) => Some(NumericScalar::from(v.clone()).numeric_dtype()),
            Value::Complex(..) => {
                complex = true;
                Some(NumericDType::F64)
            }
            Value::Num(_) => Some(NumericDType::F64),
            Value::Bool(_) | Value::LogicalArray(_) => None,
            _ => return Err(cat_err("cat: expected numeric or logical sparse operands")),
        };
        if let Some(dtype) = dtype {
            logical = false;
            single |= dtype == NumericDType::F32;
            integer = integer.or(dtype.integer_class());
        }
    }
    let float = if single {
        NumericDType::F32
    } else {
        NumericDType::F64
    };
    match (logical, complex, integer) {
        (_, true, Some(_)) => Err(cat_err("cat: complex sparse integers are unsupported")),
        (_, true, None) => Ok(Class::Complex(float)),
        (true, _, _) => Ok(Class::Logical),
        _ => Ok(Class::Numeric(
            integer.map(NumericDType::from).unwrap_or(float),
        )),
    }
}

fn converted(value: &Value, index: usize, class: Class) -> BuiltinResult<Element> {
    let (real, imag) = match value {
        Value::SparseTensor(s) if s.is_complex() => {
            let ComplexElement(re, im) = s
                .complex_value_at(index)
                .ok_or_else(|| cat_err("cat: missing sparse component"))?;
            (NumericScalar::F64(re), NumericScalar::F64(im))
        }
        Value::SparseTensor(s) => (
            s.numeric_value_at(index)
                .ok_or_else(|| cat_err("cat: missing sparse value"))?,
            NumericScalar::F64(0.),
        ),
        _ => complex::source_pair(value, index)?,
    };
    Ok(match class {
        Class::Logical => Element::Logical(!real.is_zero()),
        Class::Numeric(dtype) => {
            Element::Numeric(convert_scalar(real, dtype, dtype.integer_class()))
        }
        Class::Complex(NumericDType::F32) => Element::Complex32(ComplexElement(
            real.materialize_f64() as f32,
            imag.materialize_f64() as f32,
        )),
        Class::Complex(_) => Element::Complex64(ComplexElement(
            real.materialize_f64(),
            imag.materialize_f64(),
        )),
    })
}

pub(in crate::builtins::array::shape::cat) fn assemble(
    context: Option<&RuntimeContext>,
    axis: usize,
    values: FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    if axis > 1 {
        return Err(cat_err("cat: sparse arrays require dimension 1 or 2"));
    }
    let owner = Owner::new(context)?;
    let mut omit_empty = false;
    for value in values {
        omit_empty |= !shape(value)?.contains(&0);
    }
    let class = class(values, omit_empty)?;
    let overflow = || cat_err("cat: sparse output dimensions overflow");
    let mut dims = [0usize; 2];
    let mut fixed = None;
    for value in values {
        let size = shape(value)?;
        if omit_empty && size.contains(&0) {
            continue;
        }
        if fixed
            .replace(size[1 - axis])
            .is_some_and(|old| old != size[1 - axis])
        {
            if !omit_empty {
                // Match dense concatenation when all operands are empty and
                // their non-concatenated dimensions disagree.
                return sparse_output::build_class(context, class, 0, 0, 0, |out| {
                    out.pointer(0, 0)
                })
                .map(Value::SparseTensor);
            }
            return Err(cat_err(
                "cat: dimensions of arrays being concatenated are not consistent",
            ));
        }
        dims[1 - axis] = size[1 - axis];
        dims[axis] = dims[axis].checked_add(size[axis]).ok_or_else(overflow)?;
    }
    let [rows, cols] = dims;
    rows.checked_mul(cols).ok_or_else(overflow)?;
    let visit = |mut dest: Option<&mut Destination<'_>>| -> BuiltinResult<usize> {
        let mut work = 0;
        let mut count = 0;
        let mut column = 0;
        // For vertical concatenation interleave source columns. For horizontal
        // concatenation consume each source once, including its empty columns.
        for group in 0..if axis == 0 { cols } else { 1 } {
            let mut base = 0;
            for value in values {
                sparse_output::step(&owner, &mut work)?;
                let [height, width] = shape(value)?;
                if omit_empty && (height == 0 || width == 0) {
                    continue;
                }
                let columns = if axis == 0 {
                    group..group + 1
                } else {
                    0..width
                };
                for col in columns {
                    sparse_output::step(&owner, &mut work)?;
                    if axis == 1 || column == group {
                        if let Some(out) = dest.as_deref_mut() {
                            out.pointer(column, count)?;
                        }
                        column += 1;
                    }
                    let entries = match value {
                        Value::SparseTensor(s) => s.col_ptrs[col]..s.col_ptrs[col + 1],
                        _ => col * height..(col + 1) * height,
                    };
                    for entry in entries {
                        sparse_output::step(&owner, &mut work)?;
                        let element = converted(value, entry, class)?;
                        if element.is_zero() {
                            continue;
                        }
                        if let Some(out) = dest.as_deref_mut() {
                            let row = match value {
                                Value::SparseTensor(s) => s.row_indices[entry],
                                _ => entry - col * height,
                            };
                            out.set(count, base + row, element)?;
                        }
                        count += 1;
                    }
                }
                if axis == 0 {
                    base += height;
                }
            }
        }
        if let Some(out) = dest {
            out.pointer(cols, count)?;
        }
        owner.check()?;
        Ok(count)
    };
    let nnz = visit(None)?;
    sparse_output::build_class(context, class, rows, cols, nnz, |dest| {
        visit(Some(dest)).map(|_| ())
    })
    .map(Value::SparseTensor)
}
