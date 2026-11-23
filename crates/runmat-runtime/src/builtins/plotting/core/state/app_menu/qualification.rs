//! Internal language bindings for selected native and Browser acceptance.
//!
//! These registrations are absent from release builds and never published in
//! the public catalog. They execute the real constructor and presentation path.

use super::{construction, Role, RuntimeContext};
use crate::builtin::{
    admitted_builtin_future_with, rejected_builtin_future, BuiltinContinuationInput,
    RuntimeBuiltinBinding, RuntimeBuiltinFuture, RuntimeBuiltinInvocation,
};
use crate::execution::RootedValueSequence;
use runmat_builtins::{BuiltinBindingIdentity, BuiltinCatalogIdentity};

const ITEM: &str = "uimenu";
const CONTEXT: &str = "uicontextmenu";
const PRESS_TARGET: &str = "uibutton";
#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
const LABEL: &str = "uilabel";
#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
const GRID: &str = "uigridlayout";
#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
use super::app_control::grid_scroll::{IN_VIEW as GRID_IN_VIEW, NAME as GRID_SCROLL};

#[derive(Clone, Copy)]
enum Constructor {
    Menu(Role),
    PressTarget,
    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    Label,
    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    GridLayout,
    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    GridParentContainer,
}

type Invoke = fn(RuntimeBuiltinInvocation<'_>) -> RuntimeBuiltinFuture;

#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
fn grid_parent_binding(name: &str) -> Option<(&'static str, Invoke)> {
    Some(match name {
        "uipanel" => ("uipanel", |invocation| {
            invoke(invocation, "uipanel", Constructor::GridParentContainer)
        }),
        "uibuttongroup" => ("uibuttongroup", |invocation| {
            invoke(
                invocation,
                "uibuttongroup",
                Constructor::GridParentContainer,
            )
        }),
        "uitabgroup" => ("uitabgroup", |invocation| {
            invoke(invocation, "uitabgroup", Constructor::GridParentContainer)
        }),
        "uitab" => ("uitab", |invocation| {
            invoke(invocation, "uitab", Constructor::GridParentContainer)
        }),
        _ => return None,
    })
}

fn admits(runtime: &RuntimeContext, name: &'static str) -> bool {
    runtime.execution_assignment().is_none()
        && !runtime.is_cancelled()
        && runtime
            .service_ports()
            .require_fresh_app_figure_presentation(name)
            .is_ok_and(|presenter| presenter.admits_staged_menu_qualification(runtime))
}

pub(crate) fn selected_qualification_binding(
    runtime: &RuntimeContext,
    name: &str,
) -> Option<RuntimeBuiltinBinding> {
    let (builtin, invoke): (&'static str, Invoke) = match name {
        ITEM => (ITEM, invoke_item),
        CONTEXT => (CONTEXT, invoke_context),
        PRESS_TARGET => (PRESS_TARGET, invoke_press_target),
        #[cfg(any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        ))]
        LABEL => (LABEL, invoke_label),
        #[cfg(any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        ))]
        GRID => (GRID, invoke_grid_layout),
        #[cfg(any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        ))]
        GRID_SCROLL => (GRID_SCROLL, invoke_grid_scroll),
        #[cfg(any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        ))]
        GRID_IN_VIEW => (GRID_IN_VIEW, invoke_grid_in_view),
        #[cfg(any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        ))]
        _ => grid_parent_binding(name)?,
        #[cfg(not(any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        )))]
        _ => return None,
    };
    admits(runtime, builtin).then(|| {
        RuntimeBuiltinBinding::new(
            BuiltinBindingIdentity {
                builtin: BuiltinCatalogIdentity { name: builtin },
                variant: "selected-menu-qualification",
            },
            invoke,
        )
    })
}

fn invoke_item(invocation: RuntimeBuiltinInvocation<'_>) -> RuntimeBuiltinFuture {
    invoke(invocation, ITEM, Constructor::Menu(Role::Item))
}

fn invoke_context(invocation: RuntimeBuiltinInvocation<'_>) -> RuntimeBuiltinFuture {
    invoke(invocation, CONTEXT, Constructor::Menu(Role::Context))
}

fn invoke_press_target(invocation: RuntimeBuiltinInvocation<'_>) -> RuntimeBuiltinFuture {
    invoke(invocation, PRESS_TARGET, Constructor::PressTarget)
}

#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
fn invoke_label(invocation: RuntimeBuiltinInvocation<'_>) -> RuntimeBuiltinFuture {
    invoke(invocation, LABEL, Constructor::Label)
}

#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
fn invoke_grid_layout(invocation: RuntimeBuiltinInvocation<'_>) -> RuntimeBuiltinFuture {
    invoke(invocation, GRID, Constructor::GridLayout)
}

#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
fn invoke_grid_scroll(invocation: RuntimeBuiltinInvocation<'_>) -> RuntimeBuiltinFuture {
    let BuiltinContinuationInput {
        args,
        context,
        requested_outputs,
        ..
    } = match invocation.into_continuation_input() {
        Ok(input) => input,
        Err(error) => return rejected_builtin_future(error),
    };
    admitted_builtin_future_with(context, GRID_SCROLL, move |runtime| async move {
        let runtime = runtime
            .as_ref()
            .filter(|runtime| admits(runtime, GRID_SCROLL))
            .ok_or_else(|| {
                super::error(GRID_SCROLL, "requires the selected Grid scroll presenter")
            })?;
        if requested_outputs.is_some_and(|count| count != 0) {
            return Err(super::error(GRID_SCROLL, "does not return outputs"));
        }
        super::app_control::grid_scroll::dispatch(runtime, args.view()).await?;
        Ok(RootedValueSequence::empty())
    })
}

#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
fn invoke_grid_in_view(invocation: RuntimeBuiltinInvocation<'_>) -> RuntimeBuiltinFuture {
    let BuiltinContinuationInput {
        args,
        context,
        requested_outputs,
        ..
    } = match invocation.into_continuation_input() {
        Ok(input) => input,
        Err(error) => return rejected_builtin_future(error),
    };
    admitted_builtin_future_with(context, GRID_IN_VIEW, move |runtime| async move {
        let runtime = runtime
            .as_ref()
            .filter(|runtime| admits(runtime, GRID_IN_VIEW))
            .ok_or_else(|| super::error(GRID_IN_VIEW, "requires the selected Grid viewport"))?;
        if requested_outputs.is_some_and(|count| count > 1) {
            return Err(super::error(GRID_IN_VIEW, "returns at most one output"));
        }
        let value = super::app_control::grid_scroll::visibility(runtime, args.view())?;
        if requested_outputs == Some(0) {
            Ok(RootedValueSequence::empty())
        } else {
            crate::execution::RootedValue::in_context(value, runtime)?.try_into_sequence()
        }
    })
}

fn invoke(
    invocation: RuntimeBuiltinInvocation<'_>,
    name: &'static str,
    constructor: Constructor,
) -> RuntimeBuiltinFuture {
    let BuiltinContinuationInput {
        args,
        context,
        requested_outputs,
        ..
    } = match invocation.into_continuation_input() {
        Ok(input) => input,
        Err(error) => return rejected_builtin_future(error),
    };
    admitted_builtin_future_with(context, name, move |runtime| async move {
        let runtime = runtime
            .as_ref()
            .filter(|runtime| admits(runtime, name))
            .ok_or_else(|| {
                super::error(name, "requires the live selected qualification presenter")
            })?;
        if requested_outputs.is_some_and(|count| count > 1) {
            return Err(super::error(name, "returns at most one output"));
        }
        let receiver = match constructor {
            Constructor::Menu(role) => construction::construct(runtime, role, args.view()).await?,
            Constructor::PressTarget => {
                super::app_control::qualify_press_target(runtime, args.view()).await?
            }
            #[cfg(any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            Constructor::Label => super::app_control::create_label(runtime, args.view()).await?,
            #[cfg(any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            Constructor::GridLayout => {
                super::app_control::create_grid_layout(runtime, args.view()).await?
            }
            #[cfg(any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            Constructor::GridParentContainer => {
                super::app_control::create_grid_parent_container(runtime, args.view(), name).await?
            }
        };
        if requested_outputs == Some(0) {
            Ok(RootedValueSequence::empty())
        } else {
            receiver.try_into_sequence()
        }
    })
}
