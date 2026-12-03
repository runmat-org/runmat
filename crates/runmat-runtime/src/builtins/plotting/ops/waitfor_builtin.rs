//! Public `waitfor`: route the selected object to its existing wait owner.
//!
//! Figure, Axes and app-control waits belong to the native or browser
//! graphics host; ordinary handle objects wait on the Runtime lane. A closed
//! or invalid graphics handle returns immediately, as in MATLAB, before any
//! host is required.

use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_value::{GraphicsReceiverKind, Value};

const BUILTIN: &str = "waitfor";

fn error(identifier: &str, message: &str) -> RuntimeError {
    build_runtime_error(message)
        .with_builtin(BUILTIN)
        .with_identifier(identifier)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

/// The receiver kind of a graphics handle object, or `None` for an ordinary
/// handle object.
fn graphics_kind(value: &Value) -> Option<GraphicsReceiverKind> {
    let Value::HandleObject(handle) = value else {
        return None;
    };
    runmat_gc::gc_with_value(&handle.target, |target| match target {
        Value::Object(object) => object.graphics_receiver().map(|receiver| receiver.kind()),
        _ => None,
    })
    .ok()
    .flatten()
}

fn is_numeric_scalar(value: &Value) -> bool {
    super::op_common::handles::numeric_handle_scalar(value).is_some()
}

#[runmat_macros::runtime_builtin(
    name = "waitfor",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::plotting::waitfor_builtin"
)]
pub async fn waitfor_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: BuiltinArguments,
) -> BuiltinResult<Value> {
    if requested_outputs.is_some_and(|count| count > 0) {
        return Err(error(
            "RunMat:waitfor:TooManyOutputs",
            "waitfor returns no outputs",
        ));
    }
    if !(1..=3).contains(&arguments.len()) {
        return Err(error(
            "RunMat:waitfor:InvalidArguments",
            "waitfor: expected a handle and optional property and value",
        ));
    }
    let runtime = runtime.ok_or_else(|| {
        crate::context::RuntimeCapabilityError::new(
            crate::context::RuntimeCapability::GraphicsPresentation,
            BUILTIN,
        )
        .into_runtime_error()
    })?;
    let kind = graphics_kind(&arguments[0]);
    let graphics = kind.is_some() || is_numeric_scalar(&arguments[0]);
    if graphics {
        // waitfor.html: a handle that does not exist returns immediately.
        if !super::isgraphics::graphics_handle_valid(&arguments[0], None, BUILTIN) {
            return empty(&runtime);
        }
    } else if !matches!(&arguments[0], Value::HandleObject(_)) {
        return Err(error(
            "RunMat:waitfor:InvalidArguments",
            "waitfor: expected a graphics or handle object",
        ));
    }
    // `plot`, `line`, `axes` and the other constructors return numbers in
    // RunMat; a number that names a live child or Axes waits on that exact
    // object. A Figure number keeps the Figure owner's numeric path.
    let (kind, arguments) = match numeric_object(&arguments[0]) {
        Some(object) => {
            let kind = graphics_kind(&object);
            let object = crate::execution::RootedValue::in_context(object, &runtime)?;
            let mut arguments = arguments;
            arguments.pop_front();
            (kind, arguments.try_insert_in_context(0, object, &runtime)?)
        }
        None => (kind, arguments),
    };
    route(&runtime, kind, graphics, arguments).await?;
    empty(&runtime)
}

/// The issued graphics object for a numeric plot child, decoration or Axes
/// handle; `None` for Figure numbers, the root and non-numeric values.
fn numeric_object(value: &Value) -> Option<Value> {
    use super::properties::{resolve_plot_handle, PlotHandle};
    use super::state;
    let scalar = super::op_common::handles::numeric_handle_scalar(value)?;
    let receiver = match resolve_plot_handle(value, BUILTIN).ok()? {
        PlotHandle::PlotChild(..) if state::is_decoration_alias(scalar) => {
            state::live_decoration_receiver(scalar)?
        }
        PlotHandle::PlotChild(id, _) => state::existing_plot_child_graphics_receiver(id as u64)?,
        PlotHandle::Axes(figure, index) => state::axes_graphics_receiver(figure, index).ok()??,
        _ => return None,
    };
    state::graphics_receiver_object(receiver).ok()?
}

fn empty(runtime: &RuntimeContext) -> BuiltinResult<Value> {
    crate::aggregate::structure::operations::empty_numeric_in_context(Some(runtime))
}

#[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
async fn route(
    runtime: &RuntimeContext,
    _kind: Option<GraphicsReceiverKind>,
    _graphics: bool,
    arguments: BuiltinArguments,
) -> BuiltinResult<()> {
    // The browser router selects Figure, Axes, app-control and ordinary owners.
    runtime.wait_for_browser_arguments(arguments).await
}

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
async fn route(
    runtime: &RuntimeContext,
    kind: Option<GraphicsReceiverKind>,
    graphics: bool,
    arguments: BuiltinArguments,
) -> BuiltinResult<()> {
    if !graphics {
        return runtime.wait_for_selected_ordinary_handle(arguments).await;
    }
    match kind {
        None | Some(GraphicsReceiverKind::Figure { .. }) => runtime
            .wait_for_native_figure_arguments(arguments)
            .await
            .map(|_| ()),
        Some(GraphicsReceiverKind::Axes { .. }) => runtime
            .wait_for_selected_axes_arguments(arguments)
            .await
            .map(|_| ()),
        Some(GraphicsReceiverKind::AppControl { .. }) => runtime
            .wait_for_selected_app_control_arguments(arguments)
            .await
            .map(|_| ()),
        Some(GraphicsReceiverKind::PlotChild { .. } | GraphicsReceiverKind::UiTable { .. }) => {
            runtime
                .wait_for_selected_child_arguments(arguments)
                .await
                .map(|_| ())
        }
        Some(_) => Err(unsupported_object()),
    }
}

#[cfg(not(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
)))]
async fn route(
    runtime: &RuntimeContext,
    _kind: Option<GraphicsReceiverKind>,
    graphics: bool,
    arguments: BuiltinArguments,
) -> BuiltinResult<()> {
    if !graphics {
        return runtime.wait_for_selected_ordinary_handle(arguments).await;
    }
    // A live graphics object in a build without a graphics host can never
    // change or close through user interaction.
    Err(crate::context::RuntimeCapabilityError::new(
        crate::context::RuntimeCapability::GraphicsPresentation,
        BUILTIN,
    )
    .into_runtime_error())
}

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
fn unsupported_object() -> RuntimeError {
    error(
        "RunMat:waitfor:UnsupportedObject",
        "waitfor: menus and grid layout options cannot be observed yet; wait on their Figure",
    )
}

#[cfg(test)]
#[path = "waitfor_builtin/tests.rs"]
mod tests;
