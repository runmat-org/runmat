//! MATLAB-compatible `subplot` builtin for selecting axes within a figure.

use runmat_builtins::{
    BuiltinErrorDescriptor, SUBPLOT_DESCRIPTOR, SUBPLOT_ERROR_INDEX_OUT_OF_RANGE,
    SUBPLOT_ERROR_INTERNAL, SUBPLOT_ERROR_INVALID_ARGUMENT, SUBPLOT_ERROR_TOO_MANY_OUTPUTS,
    SUBPLOT_INTEGER_GRID_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_plot::plots::AxesGridCell;
use runmat_value::{NumericScalar, Value};

use super::op_common::cmd_parsing::scalar_from_value;
use super::state::FigureError;
use crate::{build_runtime_error, RuntimeError};

const BUILTIN_NAME: &str = "subplot";

fn subplot_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    subplot_error_with_message(error.message, error)
}

fn subplot_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn map_subplot_figure_error(err: FigureError) -> RuntimeError {
    match err {
        FigureError::InvalidSubplotIndex { .. } => subplot_error(&SUBPLOT_ERROR_INDEX_OUT_OF_RANGE),
        FigureError::InvalidSubplotGrid { .. } => subplot_error(&SUBPLOT_ERROR_INVALID_ARGUMENT),
        other => {
            let mut error = subplot_error_with_message(
                format!("{}: {}", SUBPLOT_ERROR_INTERNAL.message, other),
                &SUBPLOT_ERROR_INTERNAL,
            );
            error.source = Some(Box::new(other));
            error
        }
    }
}

#[runtime_builtin(
    name = "subplot",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::subplot"
)]
pub fn subplot_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    rows: Value,
    cols: Value,
    position: Value,
) -> crate::BuiltinResult<f64> {
    subplot_with_runtime(runtime.as_ref(), rows, cols, position)
}

#[cfg(test)]
pub fn subplot_builtin(rows: Value, cols: Value, position: Value) -> crate::BuiltinResult<f64> {
    subplot_with_runtime(None, rows, cols, position)
}

fn subplot_with_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    rows: Value,
    cols: Value,
    position: Value,
) -> crate::BuiltinResult<f64> {
    crate::output_count::validate_fixed_outputs(
        &SUBPLOT_DESCRIPTOR,
        &SUBPLOT_ERROR_TOO_MANY_OUTPUTS,
        "subplot",
    )?;
    if [&rows, &cols, &position]
        .into_iter()
        .any(crate::builtins::common::validation::value_has_native_integer_class)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &SUBPLOT_INTEGER_GRID_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    let m = scalar_from_value(&rows, BUILTIN_NAME)
        .map_err(|_| subplot_error(&SUBPLOT_ERROR_INVALID_ARGUMENT))?;
    let n = scalar_from_value(&cols, BUILTIN_NAME)
        .map_err(|_| subplot_error(&SUBPLOT_ERROR_INVALID_ARGUMENT))?;
    let region = parse_subplot_region(m, n, &position)?;
    let property = super::state::PropertyMutationTarget::alias().with_runtime(runtime);
    super::state::select_subplot_region_for_property(&property, region)
        .map_err(map_subplot_figure_error)
}

fn parse_subplot_region(
    rows: usize,
    columns: usize,
    position: &Value,
) -> crate::BuiltinResult<AxesGridCell> {
    let invalid = || subplot_error(&SUBPLOT_ERROR_INVALID_ARGUMENT);
    let rows = u32::try_from(rows).map_err(|_| invalid())?;
    let columns = u32::try_from(columns).map_err(|_| invalid())?;
    let count = rows
        .checked_mul(columns)
        .filter(|count| *count > 0)
        .ok_or_else(invalid)?;
    let mut selected: Option<AxesGridCell> = None;
    let mut include = |value: &Value| -> crate::BuiltinResult<()> {
        let index = scalar_from_value(value, BUILTIN_NAME).map_err(|_| invalid())?;
        let slot = u32::try_from(index - 1)
            .ok()
            .filter(|slot| *slot < count)
            .ok_or_else(|| subplot_error(&SUBPLOT_ERROR_INDEX_OUT_OF_RANGE))?;
        selected = Some(match selected {
            Some(region) => region.including_slot(slot).ok_or_else(invalid)?,
            None => AxesGridCell::single(rows, columns, slot),
        });
        Ok(())
    };
    if let Value::Tensor(tensor) = position {
        if crate::builtins::common::shape::effective_rank(tensor.shape()) > 2
            || tensor.shape().iter().filter(|size| **size > 1).count() > 1
        {
            return Err(invalid());
        }
        for index in 0..tensor.len() {
            let value = match tensor.numeric_value_at(index).ok_or_else(invalid)? {
                NumericScalar::F64(value) => Value::Num(value),
                NumericScalar::F32(value) => Value::Num(f64::from(value)),
                integer => Value::Int(integer.into_int_value().ok_or_else(invalid)?),
            };
            include(&value)?;
        }
    } else {
        include(position)?;
    }
    selected.ok_or_else(invalid)
}

#[cfg(test)]
#[path = "subplot_tests.rs"]
mod tests;
