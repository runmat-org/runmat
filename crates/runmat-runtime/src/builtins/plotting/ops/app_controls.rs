//! App control, layout and menu constructors.
//!
//! Each builtin runs the shared constructor in `state::app_control` or
//! `state::app_menu`. Controls live in the selected Figure's scene and render
//! through the native and browser presenters that already draw the Figure.

use super::coordinate_admission::terminal;
use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::BuiltinResult;
use runmat_builtins::{BuiltinDescriptor, BuiltinErrorDescriptor};

#[derive(Clone, Copy)]
enum Family {
    Control,
    Menu,
}

async fn construct(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
    name: &'static str,
    family: Family,
    descriptor: &'static BuiltinDescriptor,
    too_many_outputs: &'static BuiltinErrorDescriptor,
) -> BuiltinResult<RootedValue> {
    {
        let _scope = runtime.as_ref().map(RuntimeContext::enter);
        crate::output_count::validate_fixed_outputs(descriptor, too_many_outputs, name)
            .map_err(terminal)?;
    }
    let runtime = runtime.ok_or_else(|| unavailable(name))?;
    construct_in(&runtime, arguments, name, family).await
}

#[cfg(feature = "app-ui")]
async fn construct_in(
    runtime: &RuntimeContext,
    arguments: BuiltinArguments,
    name: &'static str,
    family: Family,
) -> BuiltinResult<RootedValue> {
    match family {
        Family::Control => {
            super::state::app_control::create_public_control(runtime, arguments.view(), name)
                .await
        }
        Family::Menu => {
            super::state::app_menu::create_public_menu(runtime, arguments.view(), name).await
        }
    }
}

#[cfg(not(feature = "app-ui"))]
async fn construct_in(
    _runtime: &RuntimeContext,
    _arguments: BuiltinArguments,
    name: &'static str,
    _family: Family,
) -> BuiltinResult<RootedValue> {
    Err(unavailable(name))
}

#[cfg(feature = "app-ui")]
fn unavailable(name: &'static str) -> crate::RuntimeError {
    super::state::app_control::host_unavailable(name)
}

#[cfg(not(feature = "app-ui"))]
fn unavailable(name: &'static str) -> crate::RuntimeError {
    crate::build_runtime_error(format!(
        "{name}: app controls require a native or browser graphics host"
    ))
    .with_builtin(name)
    .with_identifier("RunMat:graphics:AppHostUnavailable")
    .build()
}

#[runmat_macros::runtime_builtin(
    name = "uilabel",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::app_controls"
)]
pub async fn uilabel_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    construct(
        runtime,
        arguments,
        "uilabel",
        Family::Control,
        &runmat_builtins::UILABEL_DESCRIPTOR,
        &runmat_builtins::UILABEL_ERROR_TOO_MANY_OUTPUTS,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "uibutton",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::app_controls"
)]
pub async fn uibutton_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    construct(
        runtime,
        arguments,
        "uibutton",
        Family::Control,
        &runmat_builtins::UIBUTTON_DESCRIPTOR,
        &runmat_builtins::UIBUTTON_ERROR_TOO_MANY_OUTPUTS,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "uicheckbox",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::app_controls"
)]
pub async fn uicheckbox_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    construct(
        runtime,
        arguments,
        "uicheckbox",
        Family::Control,
        &runmat_builtins::UICHECKBOX_DESCRIPTOR,
        &runmat_builtins::UICHECKBOX_ERROR_TOO_MANY_OUTPUTS,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "uieditfield",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::app_controls"
)]
pub async fn uieditfield_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    construct(
        runtime,
        arguments,
        "uieditfield",
        Family::Control,
        &runmat_builtins::UIEDITFIELD_DESCRIPTOR,
        &runmat_builtins::UIEDITFIELD_ERROR_TOO_MANY_OUTPUTS,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "uicontrol",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::app_controls"
)]
pub async fn uicontrol_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    construct(
        runtime,
        arguments,
        "uicontrol",
        Family::Control,
        &runmat_builtins::UICONTROL_DESCRIPTOR,
        &runmat_builtins::UICONTROL_ERROR_TOO_MANY_OUTPUTS,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "uitabgroup",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::app_controls"
)]
pub async fn uitabgroup_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    construct(
        runtime,
        arguments,
        "uitabgroup",
        Family::Control,
        &runmat_builtins::UITABGROUP_DESCRIPTOR,
        &runmat_builtins::UITABGROUP_ERROR_TOO_MANY_OUTPUTS,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "uitab",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::app_controls"
)]
pub async fn uitab_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    construct(
        runtime,
        arguments,
        "uitab",
        Family::Control,
        &runmat_builtins::UITAB_DESCRIPTOR,
        &runmat_builtins::UITAB_ERROR_TOO_MANY_OUTPUTS,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "uigridlayout",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::app_controls"
)]
pub async fn uigridlayout_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    construct(
        runtime,
        arguments,
        "uigridlayout",
        Family::Control,
        &runmat_builtins::UIGRIDLAYOUT_DESCRIPTOR,
        &runmat_builtins::UIGRIDLAYOUT_ERROR_TOO_MANY_OUTPUTS,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "uimenu",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::app_controls"
)]
pub async fn uimenu_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    construct(
        runtime,
        arguments,
        "uimenu",
        Family::Menu,
        &runmat_builtins::UIMENU_DESCRIPTOR,
        &runmat_builtins::UIMENU_ERROR_TOO_MANY_OUTPUTS,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "uicontextmenu",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::app_controls"
)]
pub async fn uicontextmenu_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    construct(
        runtime,
        arguments,
        "uicontextmenu",
        Family::Menu,
        &runmat_builtins::UICONTEXTMENU_DESCRIPTOR,
        &runmat_builtins::UICONTEXTMENU_ERROR_TOO_MANY_OUTPUTS,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "uipanel",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::app_controls"
)]
pub async fn uipanel_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    construct(
        runtime,
        arguments,
        "uipanel",
        Family::Control,
        &runmat_builtins::UIPANEL_DESCRIPTOR,
        &runmat_builtins::UIPANEL_ERROR_TOO_MANY_OUTPUTS,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "uibuttongroup",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::app_controls"
)]
pub async fn uibuttongroup_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    construct(
        runtime,
        arguments,
        "uibuttongroup",
        Family::Control,
        &runmat_builtins::UIBUTTONGROUP_DESCRIPTOR,
        &runmat_builtins::UIBUTTONGROUP_ERROR_TOO_MANY_OUTPUTS,
    )
    .await
}

#[cfg(all(test, feature = "app-ui"))]
mod tests {
    use crate::builtins::plotting::state::app_control::PUBLIC_CONTROL_CONSTRUCTORS;

    #[test]
    fn every_app_constructor_is_registered_and_needs_a_graphics_host() {
        for name in PUBLIC_CONTROL_CONSTRUCTORS
            .iter()
            .chain(["uimenu", "uicontextmenu"].iter())
        {
            assert!(
                !crate::builtin::runtime_builtin_bindings_by_name(name).is_empty(),
                "{name} is not registered"
            );
            let error = futures::executor::block_on(crate::call_builtin_async_with_outputs(
                name,
                &[],
                1,
            ))
            .expect_err("no graphics host is selected");
            assert_eq!(
                error.identifier(),
                Some("RunMat:graphics:AppHostUnavailable"),
                "{name}: {error:?}"
            );
        }
    }
}
