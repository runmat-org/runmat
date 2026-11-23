//! Capture the shared console renderer using call-local presentation options.

use runmat_builtins::FormatCommand;
use runmat_value::{
    get_display_presentation, select_display_format_owner, DisplayFormatOwner, DisplayPresentation,
    DisplaySpacing, Value,
};

use crate::builtins::common::shape::effective_rank;
use crate::builtins::strings::common::{scalar_text_input, TextInput};
use crate::call::BuiltinArguments;
use crate::context::host_allocation::{
    host_allocation_runtime_error, require_unbounded_workspace, CapturedHostAllocation,
    HostAllocationError,
};
use crate::context::RuntimeContext;
use crate::object::protocol::{RetainedInstanceSelection, RetainedObjectMethod};
use crate::{BuiltinResult, RuntimeError};
use std::future::{poll_fn, Future};

const NAME: &str = "formattedDisplayText";

mod materialize;

#[runmat_macros::runtime_builtin(
    name = "formattedDisplayText",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::disp::formatted_text"
)]
pub(super) async fn formatted_display_text_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    rest: BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = runtime.as_ref();
    if crate::output_count::current_output_count_in(runtime).is_some_and(|n| n > 1) {
        return Err(invalid("expected at most one output"));
    }
    let authority = if let Some(runtime) = runtime {
        Some(
            CapturedHostAllocation::capture(runtime)
                .map_err(|error| allocation_error(runtime, error))?,
        )
    } else {
        None
    };
    let style = presentation(&rest, runtime)?;
    let selected = runtime.zip(authority.as_ref());
    if let Some((runtime, authority)) = selected {
        authority
            .check(runtime)
            .map_err(|error| allocation_error(runtime, error))?;
    }
    if let Some(line) = super::render::borrowed_capture_line(&value, style) {
        let parts = [line, "\n"];
        let text = match selected {
            Some((runtime, authority)) => {
                crate::call::argument_text::copy_parts_captured(&parts, runtime, authority)
            }
            None => crate::call::argument_text::copy_parts(&parts, None),
        }
        .map_err(|error| crate::builtins::common::map_control_flow_with_builtin(error, NAME))?;
        return Ok(Value::String(text.into()));
    }
    if let Some((runtime, authority)) = selected.filter(|(_, authority)| authority.is_managed()) {
        let selection = if matches!(&value, Value::Object(_) | Value::HandleObject(_)) {
            crate::class_registry::validate_bootstrapped_value_receiver(Some(runtime), &value)?;
            crate::object::protocol::select_retained_instance_method(runtime, &value, "disp")?
        } else {
            RetainedInstanceSelection::Unselected
        };
        let preview = match selection {
            RetainedInstanceSelection::Selected(method) => {
                return capture_authored_disp(runtime, authority, &value, style, Some(method))
                    .await?
                    .ok_or_else(|| {
                        crate::runtime_error::semantic_error(
                            "SelectedObjectMethodMissing",
                            "selected authored display produced no dispatch",
                        )
                    });
            }
            RetainedInstanceSelection::Absent => true,
            RetainedInstanceSelection::Unselected => {
                let _entry = runtime.enter();
                admits_default_preview(&value)?
            }
        };
        if preview {
            let text = super::with_finite_preview(
                runtime,
                authority,
                &value,
                style,
                |preview, widths| {
                    materialize::write(runtime, authority, |out| {
                        preview.write_capture(out, widths, style)
                    })
                },
            )?;
            if let Some(text) = text {
                return Ok(Value::String(text.into()));
            }
        }
    }
    require_unbounded_workspace(
        runtime,
        NAME,
        "display rendering and capture require an unbounded workspace",
    )?;
    // disp(X) on a class array calls the class's disp method once with the
    // whole array, so object arrays select the same authored method.
    if let Some((runtime, authority)) = selected.filter(|_| {
        matches!(
            &value,
            Value::Object(_) | Value::HandleObject(_) | Value::ObjectArray(_)
        )
    }) {
        if let Some(result) = capture_authored_disp(runtime, authority, &value, style, None).await?
        {
            return Ok(result);
        }
    }
    let value = crate::gather_if_needed_async(&value).await?;
    require_unbounded_workspace(
        runtime,
        NAME,
        "host allocation policy changed before display capture",
    )?;
    if let Some((runtime, authority)) = selected {
        authority
            .check(runtime)
            .map_err(|error| allocation_error(runtime, error))?;
    }
    let owner = DisplayFormatOwner::with_presentation(style);
    let _selection = select_display_format_owner(&owner);
    let lines = super::format_for_disp(&value);
    if lines.is_empty() {
        return Ok(Value::string(""));
    }
    let mut captured = lines.join("\n");
    captured.push('\n');
    Ok(Value::string(captured))
}

fn admits_default_preview(value: &Value) -> BuiltinResult<bool> {
    match value {
        Value::Object(object) => Ok(!crate::object::protocol::selected_receiver_has_authority(
            value,
        )? && !crate::class_registry::may_have_named_instance_method(
            object.class_name(),
            "disp",
        )),
        Value::HandleObject(_) => Ok(false),
        _ => Ok(true),
    }
}

async fn capture_authored_disp(
    runtime: &RuntimeContext,
    authority: &CapturedHostAllocation,
    value: &Value,
    style: DisplayPresentation,
    method: Option<RetainedObjectMethod<'_>>,
) -> BuiltinResult<Option<Value>> {
    let allocation_error = |error| allocation_error(runtime, error);
    let (selected, capture) = runtime.with_formatted_display_capture(style, authority)?;
    let dispatched = {
        let dispatch = selected.construct_result_unboxed(|selected| async move {
            match method {
                Some(method) => {
                    crate::object::protocol::invoke_retained_instance_method(&selected, method, 0)
                        .await
                        .map(Some)
                }
                None => {
                    let args = BuiltinArguments::from_borrowed(
                        std::slice::from_ref(value),
                        Some(&selected),
                    )?;
                    crate::dispatcher::try_call_retained_instance_method_sequence(
                        "disp",
                        &args,
                        Some(0),
                        Some(&selected),
                    )
                    .await
                }
            }
        });
        let mut dispatch = std::pin::pin!(dispatch);
        let cancellation = authority.cancellation_token();
        crate::execution::await_cancellable_with_token(
            &cancellation,
            poll_fn(|cx| {
                authority.check(runtime).map_err(allocation_error)?;
                let result = dispatch.as_mut().poll(cx);
                authority.check(runtime).map_err(allocation_error)?;
                result
            }),
        )
        .await
        .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))??
        .is_some()
    };
    authority.check(runtime).map_err(allocation_error)?;
    if !dispatched {
        return Ok(None);
    }
    let text = finish_captured_display(runtime, authority, capture)?;
    authority.check(runtime).map_err(allocation_error)?;
    Ok(Some(text))
}

pub(super) fn finish_captured_display(
    runtime: &RuntimeContext,
    authority: &CapturedHostAllocation,
    capture: crate::console::CaptureLease,
) -> BuiltinResult<Value> {
    if authority.is_managed() {
        let entries = capture.finish();
        let text = materialize::write(runtime, authority, |out| entries.write_text(out))?;
        return Ok(Value::String(text.into()));
    }
    Ok(Value::string(capture.finish_text()?))
}

fn allocation_error(runtime: &RuntimeContext, cause: HostAllocationError) -> RuntimeError {
    host_allocation_runtime_error(
        Some(runtime),
        "RunMat:formattedDisplayText:OutputAllocation",
        "formattedDisplayText: capture workspace unavailable",
        cause,
    )
}

fn presentation(
    rest: &BuiltinArguments,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<DisplayPresentation> {
    if !rest.len().is_multiple_of(2) {
        return Err(invalid("expected name-value pairs after the display value"));
    }
    let mut style = DisplayPresentation {
        markup: true,
        logical_words: false,
        ..get_display_presentation()
    };
    let mut seen = [false; 4];
    for index in (0..rest.len()).step_by(2) {
        let name = option_text(&rest[index], runtime)?
            .ok_or_else(|| invalid("option names must be nonmissing text"))?;
        let name = name.as_str();
        let value = &rest[index + 1];
        let slot = [
            "NumericFormat",
            "LineSpacing",
            "SuppressMarkup",
            "UseTrueFalseforLogical",
        ]
        .into_iter()
        .position(|label| name.eq_ignore_ascii_case(label))
        .ok_or_else(|| invalid("unrecognized display option"))?;
        if std::mem::replace(&mut seen[slot], true) {
            return Err(invalid("each display option may be supplied once"));
        }
        match slot {
            0 => {
                let text = option_text(value, runtime)?
                    .ok_or_else(|| invalid("NumericFormat must be nonmissing text"))?;
                match FormatCommand::decode(text.as_str()) {
                    Some(FormatCommand::Numeric(mode)) => style.numeric = mode,
                    _ => return Err(invalid("NumericFormat must name a numeric display mode")),
                }
            }
            1 => {
                let text = option_text(value, runtime)?
                    .ok_or_else(|| invalid("LineSpacing must be nonmissing text"))?;
                style.spacing = match FormatCommand::decode(text.as_str()) {
                    Some(FormatCommand::Compact) => DisplaySpacing::Compact,
                    Some(FormatCommand::Loose) => DisplaySpacing::Loose,
                    _ => return Err(invalid("LineSpacing must be compact or loose")),
                };
            }
            2 => style.markup = !logical_flag(value, "SuppressMarkup")?,
            3 => style.logical_words = logical_flag(value, "UseTrueFalseforLogical")?,
            _ => unreachable!("recognized display option"),
        }
    }
    Ok(style)
}

fn option_text<'a>(
    value: &'a Value,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<Option<TextInput<'a>>> {
    match value {
        Value::String(_) => {}
        Value::StringArray(array) if array.data().len() == 1 => {}
        Value::CharArray(array) if array.rows <= 1 && effective_rank(array.shape()) <= 2 => {}
        _ => return Err(invalid("expected a string scalar or character vector")),
    }
    scalar_text_input(value, runtime, |active, source| {
        crate::context::host_allocation::host_allocation_runtime_error(
            Some(active),
            "RunMat:formattedDisplayText:AllocationFailed",
            "formattedDisplayText: could not allocate option text",
            source,
        )
    })
}

/// MathWorks documents these options as `false (0)` or `true (1)`, so a
/// numeric 0 or 1 is accepted as well as a logical scalar.
fn logical_flag(value: &Value, name: &str) -> BuiltinResult<bool> {
    let numeric = |number: f64| match number {
        0.0 => Ok(false),
        1.0 => Ok(true),
        _ => Err(invalid(&format!("{name} must be true, false, 1 or 0"))),
    };
    match value {
        Value::Bool(flag) => Ok(*flag),
        Value::LogicalArray(array) if array.data.len() == 1 => Ok(array.data[0] != 0),
        Value::Num(number) => numeric(*number),
        Value::Int(number) => numeric(number.to_f64()),
        Value::Tensor(tensor) if tensor.len() == 1 => {
            numeric(tensor.as_f64_slice().map_or(f64::NAN, |data| data[0]))
        }
        _ => Err(invalid(&format!("{name} must be a logical scalar"))),
    }
}

fn invalid(detail: &str) -> RuntimeError {
    crate::build_runtime_error(format!("{NAME}: {detail}"))
        .with_builtin(NAME)
        .with_identifier("RunMat:formattedDisplayText:InvalidArgument")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
