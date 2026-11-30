//! Axes Tag, UserData and lifecycle callbacks (ButtonDownFcn, CreateFcn,
//! DeleteFcn). They live with the exact Axes receiver and never reach the
//! renderer.

use super::callbacks::lifecycle::LifecycleAction;
use super::*;
use crate::context::RuntimeContext;
use runmat_value::Value;

#[derive(Default)]
pub(crate) struct AxesLanguage {
    tag: String,
    user_data: Option<callbacks::GraphicsValueToken>,
    button_down: Option<LifecycleAction>,
    create: Option<LifecycleAction>,
    delete: Option<LifecycleAction>,
}

impl std::fmt::Debug for AxesLanguage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AxesLanguage")
            .field("tag", &self.tag)
            .finish_non_exhaustive()
    }
}

/// Lower-case names of the properties this module owns.
pub(crate) fn is_language_property(name: &str) -> bool {
    matches!(
        name,
        "tag" | "userdata" | "buttondownfcn" | "createfcn" | "deletefcn"
    )
}

fn error(name: &'static str, detail: &str) -> crate::RuntimeError {
    crate::build_runtime_error(format!("{name}: {detail}"))
        .with_builtin(name)
        .with_identifier("RunMat:graphics:AxesProperty")
        .build()
}

fn lifecycle_name(property: &str) -> &'static str {
    match property {
        "buttondownfcn" => "ButtonDownFcn",
        "createfcn" => "CreateFcn",
        _ => "DeleteFcn",
    }
}

fn lifecycle_label(property: &str) -> &'static str {
    match property {
        "buttondownfcn" => "<axes ButtonDownFcn>",
        "createfcn" => "<axes CreateFcn>",
        _ => "<axes DeleteFcn>",
    }
}

fn axes_index(selection: &GraphicsPropertySelection, name: &'static str) -> BuiltinResult<usize> {
    match selection.receiver().kind() {
        GraphicsReceiverKind::Axes { index, .. } => Ok(index),
        _ => Err(error(name, "requires an exact Axes")),
    }
}

pub(crate) fn read(
    runtime: Option<&RuntimeContext>,
    selection: &GraphicsPropertySelection,
    property: &str,
    name: &'static str,
) -> BuiltinResult<Value> {
    let index = axes_index(selection, name)?;
    let guard = registry();
    let state = selection
        .validate(&guard)
        .map_err(|cause| map_figure_error(name, cause))?;
    let language = &state.axes_receivers[&index].language;
    let empty = || Value::Tensor(runmat_value::Tensor::zeros(vec![0, 0]));
    let callback = |action: &Option<LifecycleAction>| -> BuiltinResult<Value> {
        match (action, runtime) {
            (Some(action), Some(runtime)) => action.authored(runtime),
            (Some(_), None) => Err(error(name, "callback readback requires its Runtime")),
            (None, _) => Ok(Value::CharArray(runmat_value::CharArray::new_row(""))),
        }
    };
    let value = match property {
        "tag" => Value::CharArray(runmat_value::CharArray::new_row(&language.tag)),
        "userdata" => language
            .user_data
            .as_ref()
            .and_then(|token| token.resolve_in_context(runtime))
            .unwrap_or_else(empty),
        "buttondownfcn" => callback(&language.button_down)?,
        "createfcn" => callback(&language.create)?,
        _ => callback(&language.delete)?,
    };
    drop(guard);
    selection
        .ensure_current()
        .map_err(|cause| map_figure_error(name, cause))?;
    Ok(value)
}

pub(crate) fn set(
    runtime: Option<&RuntimeContext>,
    selection: &GraphicsPropertySelection,
    property: &str,
    value: &Value,
    name: &'static str,
) -> BuiltinResult<()> {
    let index = axes_index(selection, name)?;
    enum Edit {
        Tag(String),
        UserData(callbacks::GraphicsValueToken),
        Callback(Option<LifecycleAction>),
    }
    let edit = match property {
        "tag" => Edit::Tag(
            crate::builtins::plotting::style::value_as_string(value)
                .ok()
                .flatten()
                .ok_or_else(|| error(name, "Tag must be a character vector or string scalar"))?,
        ),
        "userdata" => Edit::UserData(callbacks::retain_value_in_context(
            runtime,
            value.clone(),
            name,
        )?),
        _ => {
            let runtime = runtime.ok_or_else(|| error(name, "callbacks require a Runtime"))?;
            let action = LifecycleAction::prepare(
                runtime,
                value,
                lifecycle_name(property),
                lifecycle_label(property),
            )?;
            Edit::Callback(action.is_callable().then_some(action))
        }
    };
    let mut guard = registry();
    selection
        .validate(&guard)
        .map_err(|cause| map_figure_error(name, cause))?;
    let language = &mut guard
        .figures
        .get_mut(&selection.figure_handle())
        .and_then(|state| state.axes_receivers.get_mut(&index))
        .ok_or_else(|| error(name, "Axes retired"))?
        .language;
    let retired = match edit {
        Edit::Tag(tag) => {
            language.tag = tag;
            None
        }
        Edit::UserData(token) => language.user_data.replace(token),
        Edit::Callback(action) => {
            let slot = match property {
                "buttondownfcn" => &mut language.button_down,
                "createfcn" => &mut language.create,
                _ => &mut language.delete,
            };
            *slot = action;
            None
        }
    };
    drop(guard);
    drop(retired);
    Ok(())
}

/// Run the Axes' CreateFcn (after construction) or DeleteFcn (before
/// deletion), when one is set.
pub(crate) async fn run_lifecycle(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    create: bool,
    name: &'static str,
) -> BuiltinResult<()> {
    let index = axes_index(selection, name)?;
    let (action, receiver) = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        let entry = &state.axes_receivers[&index];
        let action = if create {
            entry.language.create.clone()
        } else {
            entry.language.delete.clone()
        };
        (action, entry.receiver.clone())
    };
    let Some(action) = action else {
        return Ok(());
    };
    action
        .invoke(runtime, &receiver, |guard, selection| {
            selection
                .validate(guard)
                .map(|_| ())
                .map_err(|cause| map_figure_error(name, cause))
        })
        .await
}

pub(crate) fn axes_metadata_for_selection(
    selection: &GraphicsPropertySelection,
    index: usize,
) -> Option<runmat_plot::plots::AxesMetadata> {
    let guard = registry();
    let state = selection.validate(&guard).ok()?;
    state.figure.axes_metadata(index).cloned()
}
