//! Read and write session-owned data on a live graphics receiver.

use crate::context::{
    host_allocation::{
        require_unbounded_workspace, CapturedHostAllocation, HostAllocationError,
        HostAllocationPlan,
    },
    RuntimeContext,
};
use crate::execution::{RootedValue, RootedValueSequence};
use crate::{BuiltinResult, RuntimeError};
use runmat_macros::runtime_builtin;
use runmat_value::{GraphicsReceiverRef, NumericDType, Tensor, Utf8Text, Value};

use super::properties::{handle_scalar, select_graphics_property};
use super::state::{self, app_data as storage};

#[runtime_builtin(
    name = "rmappdata",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::plotting::app_data"
)]
fn rmappdata_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValueSequence> {
    const BUILTIN: &str = "rmappdata";
    let descriptor = &runmat_builtins::RMAPPDATA_DESCRIPTOR;
    check_outputs(
        BUILTIN,
        requested_outputs,
        descriptor.signatures[0].outputs.len(),
    )?;
    if !descriptor.accepts_input_count(arguments.len()) {
        return Err(invalid_arguments(BUILTIN, descriptor.signatures[0].label));
    }
    let captured = capture(runtime.as_ref(), BUILTIN)?;
    let receiver = select_receiver(&arguments[0], BUILTIN)?;
    let name = app_data_name(
        &arguments[1],
        BUILTIN,
        runtime.as_ref().zip(captured.as_ref()),
    )?;
    storage::remove(runtime.as_ref(), receiver.as_ref(), name.as_str())?;
    Ok(RootedValueSequence::empty())
}

#[runtime_builtin(
    name = "isappdata",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::plotting::app_data"
)]
fn isappdata_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    const BUILTIN: &str = "isappdata";
    let descriptor = &runmat_builtins::ISAPPDATA_DESCRIPTOR;
    check_outputs(
        BUILTIN,
        requested_outputs,
        descriptor.signatures[0].outputs.len(),
    )?;
    if !descriptor.accepts_input_count(arguments.len()) {
        return Err(invalid_arguments(BUILTIN, descriptor.signatures[0].label));
    }
    let captured = capture(runtime.as_ref(), BUILTIN)?;
    let receiver = select_receiver(&arguments[0], BUILTIN)?;
    let name = app_data_name(
        &arguments[1],
        BUILTIN,
        runtime.as_ref().zip(captured.as_ref()),
    )?;
    let found = storage::contains(runtime.as_ref(), receiver.as_ref(), name.as_str())?;
    RootedValue::in_optional_context(Value::Bool(found), runtime.as_ref())
}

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
) -> BuiltinResult<RootedValueSequence> {
    const BUILTIN: &str = "setappdata";
    check_outputs(BUILTIN, requested_outputs, 0)?;
    if !runmat_builtins::SETAPPDATA_DESCRIPTOR.accepts_input_count(arguments.len()) {
        return Err(invalid_arguments(
            BUILTIN,
            "expected an object, name, and value",
        ));
    }
    let captured = capture(runtime.as_ref(), BUILTIN)?;
    let managed = captured
        .as_ref()
        .is_some_and(CapturedHostAllocation::is_managed);
    let receiver = select_receiver(&arguments[0], BUILTIN)?;
    if matches!(&arguments[2], Value::OutputList(_)) {
        return Err(invalid_arguments(
            BUILTIN,
            "the value must be a language value",
        ));
    }
    let authority = runtime.as_ref().zip(captured.as_ref());
    let name = app_data_name(&arguments[1], BUILTIN, authority)?.into_storage(authority)?;
    if let Some((runtime, captured)) = runtime.as_ref().zip(captured.as_ref()).filter(|_| managed) {
        storage::store_managed(runtime, captured, receiver.as_ref(), name, &arguments[2])?;
    } else {
        storage::store(
            runtime.as_ref(),
            receiver.as_ref(),
            name,
            arguments[2].clone(),
        )?;
    }
    Ok(RootedValueSequence::empty())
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
) -> BuiltinResult<RootedValue> {
    const BUILTIN: &str = "getappdata";
    check_outputs(BUILTIN, requested_outputs, 1)?;
    if !runmat_builtins::GETAPPDATA_DESCRIPTOR.accepts_input_count(arguments.len()) {
        return Err(invalid_arguments(
            BUILTIN,
            "expected an object and optional name",
        ));
    }
    let captured = capture(runtime.as_ref(), BUILTIN)?;
    let managed = captured
        .as_ref()
        .is_some_and(CapturedHostAllocation::is_managed);
    let receiver = select_receiver(&arguments[0], BUILTIN)?;
    let authority = runtime.as_ref().zip(captured.as_ref());
    if let Some((runtime, captured)) = authority.filter(|_| managed) {
        return match arguments.get(1) {
            Some(name) => {
                let name = app_data_name(name, BUILTIN, authority)?;
                if let Some(value) = storage::load_named_managed(
                    runtime,
                    captured,
                    receiver.as_ref(),
                    name.as_str(),
                )? {
                    Ok(value)
                } else {
                    empty_managed_result(runtime, captured)
                }
            }
            None => storage::load_all_managed(runtime, captured, receiver.as_ref()),
        };
    }
    let value = match arguments.get(1) {
        Some(name) => {
            let name = app_data_name(name, BUILTIN, authority)?;
            storage::load_named(runtime.as_ref(), receiver.as_ref(), name.as_str())?
                .unwrap_or_else(|| Value::Tensor(Tensor::zeros(vec![0, 0])))
        }
        None => Value::Struct(storage::load_all(runtime.as_ref(), receiver.as_ref())?),
    };
    let rooted = RootedValue::in_optional_context(value, runtime.as_ref())?;
    storage::check_session(runtime.as_ref(), BUILTIN)?;
    Ok(rooted)
}

fn capture(
    runtime: Option<&RuntimeContext>,
    builtin: &'static str,
) -> BuiltinResult<Option<CapturedHostAllocation>> {
    storage::check_session(runtime, builtin)?;
    if let Some(runtime) = runtime {
        return CapturedHostAllocation::capture(runtime)
            .map(Some)
            .map_err(|cause| state::callbacks::graphics_allocation_error(runtime, builtin, cause));
    }
    require_unbounded_workspace(
        None,
        builtin,
        "graphics application data requires an allocation owner",
    )?;
    Ok(None)
}

fn empty_managed_result(
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
) -> BuiltinResult<RootedValue> {
    let error = |cause| state::callbacks::graphics_allocation_error(runtime, "getappdata", cause);
    let shape = [0, 0];
    let bytes =
        HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, &shape).map_err(error)?;
    let receipt = captured
        .admit(runtime, HostAllocationPlan::new(0, bytes).map_err(error)?)
        .map_err(error)?
        .ok_or_else(|| error(HostAllocationError::StaleAuthority))?;
    let result = receipt
        .exact_output_tensor(runtime, NumericDType::F64, &shape)
        .map_err(error)?
        .into_tensor()
        .map_err(|cause| error(cause.into()))?;
    let rooted = RootedValue::in_captured_context(Value::Tensor(result), runtime, captured)?;
    storage::check_session(Some(runtime), "getappdata")?;
    Ok(rooted)
}

fn select_receiver(
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<Option<GraphicsReceiverRef>> {
    if let Some(selection) = select_graphics_property(value, builtin)? {
        return Ok(Some(selection.receiver().clone()));
    }
    let scalar = handle_scalar(value, builtin)?;
    if scalar == 0.0 {
        return Ok(None);
    }
    if !scalar.is_finite() || scalar < 0.0 || scalar.fract() != 0.0 {
        return Err(invalid_arguments(builtin, "the graphics object is invalid"));
    }
    let id = scalar as u64;
    if let Some(receiver) = state::existing_plot_child_graphics_receiver(id) {
        return Ok(Some(receiver));
    }
    if let Some(receiver) = state::axes_receiver_for_alias(id) {
        return Ok(Some(receiver));
    }
    if scalar <= f64::from(u32::MAX) {
        if let Ok(Some(receiver)) =
            state::figure_graphics_receiver(state::FigureHandle::from(scalar as u32))
        {
            return Ok(Some(receiver));
        }
    }
    Err(
        crate::build_runtime_error("the graphics handle is unissued or retired")
            .with_builtin(builtin)
            .with_identifier("RunMat:graphics:ReceiverRetired")
            .build(),
    )
}

enum AppDataName<'a> {
    Borrowed(&'a str),
    Converted(Utf8Text),
}

impl AppDataName<'_> {
    fn as_str(&self) -> &str {
        match self {
            Self::Borrowed(name) => name,
            Self::Converted(name) => name.as_str(),
        }
    }

    fn into_storage(
        self,
        authority: Option<(&RuntimeContext, &CapturedHostAllocation)>,
    ) -> BuiltinResult<Utf8Text> {
        match (self, authority) {
            // Copy into a fresh paid owner. Promoting the caller's shared
            // string in place would leave its claim live if the write fails.
            (Self::Borrowed(name), Some((runtime, captured))) => {
                crate::call::argument_text::copy_parts_captured(&[name], runtime, captured)
            }
            (Self::Borrowed(name), None) => Ok(name.into()),
            (Self::Converted(name), _) => Ok(name),
        }
    }
}

fn app_data_name<'a>(
    value: &'a Value,
    builtin: &'static str,
    authority: Option<(&RuntimeContext, &CapturedHostAllocation)>,
) -> BuiltinResult<AppDataName<'a>> {
    use crate::builtins::common::identifiers::MATLAB_NAME_LENGTH_MAX;
    let invalid = || invalid_arguments(builtin, "the name must be scalar text");
    let name = match value {
        Value::String(text) => AppDataName::Borrowed(text.as_str().ok_or_else(invalid)?),
        Value::StringArray(array) if array.data().len() == 1 => {
            array.validate_layout().map_err(|_| invalid())?;
            AppDataName::Borrowed(array.data()[0].as_str().ok_or_else(invalid)?)
        }
        Value::CharArray(array) if array.data().len() <= MATLAB_NAME_LENGTH_MAX => {
            AppDataName::Converted(match authority {
                Some((runtime, captured)) => {
                    crate::call::argument_text::convert_captured(value, runtime, captured)?
                }
                None => crate::call::argument_text::convert(value, None)?,
            })
        }
        _ => return Err(invalid()),
    };
    let mut bytes = name.as_str().bytes();
    if name.as_str().len() > MATLAB_NAME_LENGTH_MAX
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
