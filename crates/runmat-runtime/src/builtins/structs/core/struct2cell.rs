//! `C = struct2cell(S)`: field values of a structure or structure array as a
//! p-by-size(S) cell array, fields along the first dimension.

use crate::call::BuiltinArguments;
use crate::{BuiltinResult, RuntimeError};
use runmat_builtins::{STRUCT2CELL_DESCRIPTOR, STRUCT2CELL_INPUT, STRUCT2CELL_OUTPUTS};
use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, Value};

const NAME: &str = "struct2cell";

#[runtime_builtin(
    name = "struct2cell",
    binding_variant = "default",
    builtin_path = "crate::builtins::structs::core::struct2cell"
)]
fn struct2cell_builtin(value: Value, rest: BuiltinArguments) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &STRUCT2CELL_DESCRIPTOR,
        &STRUCT2CELL_OUTPUTS,
        NAME,
    )?;
    if !rest.is_empty() {
        return Err(invalid_input());
    }
    let (data, shape) = match &value {
        Value::Struct(structure) => {
            let data: Vec<Value> = structure.fields.values().cloned().collect();
            let count = data.len();
            (data, vec![count, 1])
        }
        Value::StructArray(array) => {
            let fields = array.field_names().len();
            let count = array.len().checked_mul(fields).ok_or_else(invalid_input)?;
            let mut data = Vec::new();
            data.try_reserve_exact(count).map_err(|_| invalid_input())?;
            for element in array.elements() {
                data.extend(element.fields.values().cloned());
            }
            let mut shape = Vec::with_capacity(array.shape().len() + 1);
            shape.push(fields);
            shape.extend_from_slice(array.shape());
            while shape.len() > 2 && shape.last() == Some(&1) {
                shape.pop();
            }
            (data, shape)
        }
        _ => return Err(invalid_input()),
    };
    CellArray::from_column_major(data, shape)
        .map(Value::Cell)
        .map_err(|detail| {
            crate::build_runtime_error(format!("{NAME}: {detail}"))
                .with_builtin(NAME)
                .build()
        })
}

fn invalid_input() -> RuntimeError {
    crate::build_runtime_error(STRUCT2CELL_INPUT.message)
        .with_builtin(NAME)
        .with_identifier("RunMat:struct2cell:InvalidInput")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

#[cfg(test)]
mod tests;
