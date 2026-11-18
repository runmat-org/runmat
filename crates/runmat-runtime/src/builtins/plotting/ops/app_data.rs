//! Read and write session-owned data on a live graphics receiver.

use crate::context::{host_allocation::require_unbounded_workspace, RuntimeContext};
use crate::{BuiltinResult, RuntimeError};
use runmat_macros::runtime_builtin;
use runmat_value::{GraphicsReceiverRef, Tensor, Value};

use super::properties::{resolve_plot_handle, select_graphics_property, PlotHandle};
use super::state::{self, app_data as storage};

#[runtime_builtin(
    name = "setappdata",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::plotting::app_data"
)]
fn setappdata_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const BUILTIN: &str = "setappdata";
    check_outputs(BUILTIN, requested_outputs, 0)?;
    if arguments.len() != 3 {
        return Err(invalid_arguments(
            BUILTIN,
            "expected an object, name, and value",
        ));
    }
    admit(runtime.as_ref(), BUILTIN)?;
    let receiver = select_receiver(&arguments[0], BUILTIN)?;
    let name = app_data_name(&arguments[1], BUILTIN)?;
    storage::store(
        runtime.as_ref(),
        receiver.as_ref(),
        name.into(),
        arguments[2].clone(),
    )?;
    Ok(Value::Tensor(Tensor::zeros(vec![0, 0])))
}

#[runtime_builtin(
    name = "getappdata",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::plotting::app_data"
)]
fn getappdata_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const BUILTIN: &str = "getappdata";
    check_outputs(BUILTIN, requested_outputs, 1)?;
    if !(1..=2).contains(&arguments.len()) {
        return Err(invalid_arguments(
            BUILTIN,
            "expected an object and optional name",
        ));
    }
    admit(runtime.as_ref(), BUILTIN)?;
    let receiver = select_receiver(&arguments[0], BUILTIN)?;
    match arguments.get(1) {
        Some(name) => {
            let name = app_data_name(name, BUILTIN)?;
            let value = storage::load_named(runtime.as_ref(), receiver.as_ref(), &name)?;
            Ok(value.unwrap_or_else(|| Value::Tensor(Tensor::zeros(vec![0, 0]))))
        }
        None => storage::load_all(runtime.as_ref(), receiver.as_ref()).map(Value::Struct),
    }
}

fn admit(runtime: Option<&RuntimeContext>, builtin: &'static str) -> BuiltinResult<()> {
    require_unbounded_workspace(
        runtime,
        builtin,
        "graphics application-data storage has no finite allocation plan",
    )
}

fn select_receiver(
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<Option<GraphicsReceiverRef>> {
    if let Some(selection) = select_graphics_property(value, builtin)? {
        return Ok(Some(selection.receiver().clone()));
    }
    let receiver = match resolve_plot_handle(value, builtin)? {
        PlotHandle::Root => return Ok(None),
        PlotHandle::Figure(figure) => state::figure_graphics_receiver(figure),
        PlotHandle::Axes(figure, index) => state::axes_graphics_receiver(figure, index),
        PlotHandle::PlotChild(id, _) => state::plot_child_graphics_receiver(id as u64),
        PlotHandle::Ruler(..) | PlotHandle::Text(..) | PlotHandle::Legend(..) => {
            return Err(invalid_arguments(
                builtin,
                "this graphics object does not own application data",
            ));
        }
    };
    receiver
        .map_err(|error| {
            crate::build_runtime_error(error.to_string())
                .with_builtin(builtin)
                .with_identifier("RunMat:graphics:ReceiverIdentityExhausted")
                .build()
        })?
        .map(Some)
        .ok_or_else(|| invalid_arguments(builtin, "the graphics object is retired"))
}

fn app_data_name(value: &Value, builtin: &'static str) -> BuiltinResult<String> {
    use crate::builtins::common::{
        identifiers::MATLAB_NAME_LENGTH_MAX, validation::value_text_scalar_string,
    };
    let name = value_text_scalar_string(value)
        .ok_or_else(|| invalid_arguments(builtin, "the name must be scalar text"))?;
    let mut bytes = name.bytes();
    if name.len() > MATLAB_NAME_LENGTH_MAX
        || !bytes.next().is_some_and(|byte| byte.is_ascii_alphabetic())
        || !bytes.all(|byte| byte == b'_' || byte.is_ascii_alphanumeric())
    {
        return Err(invalid_arguments(
            builtin,
            "the name must start with an ASCII letter and contain letters, digits, or underscores up to namelengthmax",
        ));
    }
    Ok(name)
}

fn check_outputs(
    builtin: &'static str,
    requested: Option<usize>,
    maximum: usize,
) -> BuiltinResult<()> {
    if requested.is_some_and(|count| count > maximum) {
        return Err(crate::build_runtime_error("too many output arguments")
            .with_builtin(builtin)
            .with_identifier("RunMat:graphics:AppDataTooManyOutputs")
            .build());
    }
    Ok(())
}

fn invalid_arguments(builtin: &'static str, message: impl Into<String>) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin(builtin)
        .with_identifier("RunMat:graphics:InvalidAppDataArguments")
        .build()
}
