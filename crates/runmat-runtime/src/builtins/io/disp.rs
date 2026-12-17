//! MATLAB-compatible `disp` builtin with GPU-aware formatting semantics.

#[cfg(test)]
use runmat_builtins::DISP_DESCRIPTOR;
use runmat_builtins::{
    BuiltinErrorDescriptor, DISP_ERROR_ARG_CONFIG, DISP_ERROR_GATHER, DISP_ERROR_TOO_MANY_OUTPUTS,
};
use runmat_macros::runtime_builtin;
#[cfg(test)]
use runmat_value::set_display_format;
use runmat_value::{
    get_display_format, get_display_presentation, CellArray, CharArray, ComplexTensor,
    DisplayPresentation, DisplaySpacing, FormatMode, IntValue, IntegerStorage, LogicalArray,
    NumericDType, StringArray, StructValue, Tensor, Value,
};

use crate::builtins::common::tensor;
use crate::console::{record_console_line, ConsoleStream};
use crate::context::host_allocation::{
    require_unbounded_workspace, CapturedHostAllocation, HostAllocationError, HostAllocationPlan,
    HostControlVec,
};
use crate::context::RuntimeContext;
use crate::gather_if_needed_async;

/// Minimum column width (in characters) for numeric and logical displays.
const NUMERIC_MIN_COLUMN_WIDTH: usize = 6;
/// Number of leading spaces for cell array rows.
const CELL_ROW_INDENT: usize = 4;
/// Number of spaces used for struct field indentation.
const STRUCT_FIELD_INDENT: usize = 4;
/// Continuation indent for multi-line struct field values.
const STRUCT_CONTINUATION_INDENT: usize = 8;

#[derive(Clone, Copy)]
enum RenderMode {
    TopLevel,
    Nested,
}

fn disp_error(error: &'static BuiltinErrorDescriptor) -> crate::RuntimeError {
    disp_error_with(error, error.message)
}

fn disp_error_with(
    error: &'static BuiltinErrorDescriptor,
    message: impl Into<String>,
) -> crate::RuntimeError {
    let mut builder = crate::build_runtime_error(message).with_builtin("disp");
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn disp_gather_error(source: crate::RuntimeError) -> crate::RuntimeError {
    let message = format!("disp: {source}");
    let mut builder = crate::build_runtime_error(message)
        .with_builtin("disp")
        .with_source(source);
    if let Some(identifier) = DISP_ERROR_GATHER.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runtime_builtin(
    name = "disp",
    binding_variant = "default",
    builtin_path = "crate::builtins::io::disp"
)]
async fn disp_builtin(
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    if matches!(crate::output_count::current_output_count(), Some(n) if n > 0) {
        return Err(disp_error(&DISP_ERROR_TOO_MANY_OUTPUTS));
    }
    if !rest.is_empty() {
        return Err(disp_error(&DISP_ERROR_ARG_CONFIG));
    }

    if let Some(runtime) = crate::context::legacy::active() {
        let admission = |cause| crate::console::console_admission(Some(&runtime), cause);
        let authority = CapturedHostAllocation::capture(&runtime).map_err(admission)?;
        if authority.is_managed() {
            // The legacy fixed-zero-output adapter still consumes this
            // placeholder. Admit it before writing to the console so an
            // output-space refusal cannot leave a partially successful call.
            let shape = [0, 0];
            let retained = HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, &shape)
                .map_err(admission)?;
            let receipt = authority
                .admit(
                    &runtime,
                    HostAllocationPlan::new(0, retained).map_err(admission)?,
                )
                .map_err(admission)?
                .ok_or_else(|| admission(HostAllocationError::MissingManagedOwner))?;
            let empty = receipt
                .exact_output_tensor(&runtime, NumericDType::F64, &shape)
                .map_err(admission)?
                .into_tensor()
                .map_err(|cause| admission(cause.into()))?;
            // Only top-level resident input needs readback. The selected
            // gather owns the transfer and keeps its host allocation alive
            // through formatting; the preview rechecks our original authority.
            let gathered = if matches!(&value, Value::GpuTensor(_)) {
                Some(
                    crate::dispatcher::gather_if_needed_in_context_async(&value, Some(&runtime))
                        .await
                        .map_err(disp_gather_error)?,
                )
            } else {
                None
            };
            if record_managed_preview(&runtime, &authority, gathered.as_ref().unwrap_or(&value))? {
                return Ok(Value::Tensor(empty));
            }
            return require_unbounded_workspace(
                Some(&runtime),
                "disp",
                "this value has no admitted display renderer",
            )
            .and_then(|_| Err(admission(HostAllocationError::StaleAuthority)));
        }
    }
    if let Some(runtime) = crate::context::legacy::active() {
        if let Some(lines) =
            crate::context::settings::language::display_lines(&runtime, &value).await
        {
            record_console_line(ConsoleStream::Stdout, lines?.join("\n"))?;
            return Ok(empty_return_value());
        }
        if let Some(lines) = render::compact_lines(&runtime, &value).await? {
            record_console_line(ConsoleStream::Stdout, lines.join("\n"))?;
            return Ok(empty_return_value());
        }
        if super::display::try_custom_display_hook(&value, &runtime).await? {
            return Ok(empty_return_value());
        }
        if let Some(lines) = default_object_display_lines(&runtime, &value).await {
            record_console_line(ConsoleStream::Stdout, lines?.join("\n"))?;
            return Ok(empty_return_value());
        }
    }
    let host_value = gather_if_needed_async(&value)
        .await
        .map_err(disp_gather_error)?;
    let lines = crate::builtins::deep_learning::display::display_lines(&host_value)
        .unwrap_or_else(|| format_for_disp(&host_value));

    if !lines.is_empty() {
        let body = lines.join("\n");
        record_console_line(ConsoleStream::Stdout, body)?;
    }

    Ok(empty_return_value())
}

pub(crate) mod render;
#[cfg(test)]
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) use render::details_binding;
pub(crate) mod formatted_text;
#[cfg(test)]
use render::render_value;
use render::FinitePreview;
pub(crate) use render::{
    default_object_display_lines, dense_array_display_text, display_atom, format_for_disp,
    format_for_display, format_member_lines, write_display_string_element,
};

/// Publish a supported preview without allocating ordinary formatting storage
/// under a finite workspace. Unsupported renderers leave the console alone.
pub(crate) fn record_managed_preview(
    runtime: &RuntimeContext,
    authority: &CapturedHostAllocation,
    value: &Value,
) -> crate::BuiltinResult<bool> {
    let _scope = runtime.enter();
    let presentation = get_display_presentation();
    with_finite_preview(
        runtime,
        authority,
        value,
        presentation,
        |preview, widths| {
            crate::console::record_measured_output(
                runtime,
                authority,
                ConsoleStream::Stdout,
                |out| preview.write_console(out, widths, presentation),
            )
        },
    )
    .map(|recorded| recorded.is_some())
}

fn with_finite_preview<T>(
    runtime: &RuntimeContext,
    authority: &CapturedHostAllocation,
    value: &Value,
    presentation: DisplayPresentation,
    use_preview: impl FnOnce(FinitePreview<'_>, &mut [usize]) -> crate::BuiltinResult<T>,
) -> crate::BuiltinResult<Option<T>> {
    let admission = |error| crate::console::console_admission(Some(runtime), error);
    authority.check(runtime).map_err(admission)?;
    let Some(preview) = FinitePreview::from_value(value, presentation, runtime, authority)? else {
        return Ok(None);
    };
    let owner = authority
        .control_owner()
        .ok_or_else(|| admission(HostAllocationError::MissingManagedOwner))?;
    let columns = preview.scratch_columns();
    let mut widths = HostControlVec::with_capacity(columns, Some(&owner)).map_err(admission)?;
    for _ in 0..columns {
        widths
            .try_push(0)
            .map_err(|_| admission(HostAllocationError::Overflow))?;
    }
    use_preview(preview, &mut widths).map(Some)
}

pub(crate) fn empty_return_value() -> Value {
    Value::Tensor(Tensor::zeros(vec![0, 0]))
}

#[cfg(test)]
#[path = "disp/tests.rs"]
pub(crate) mod tests;
