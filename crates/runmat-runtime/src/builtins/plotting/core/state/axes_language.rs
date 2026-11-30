//! Axes Tag, UserData and lifecycle callbacks (ButtonDownFcn, CreateFcn,
//! DeleteFcn). They live with the exact Axes receiver and never reach the
//! renderer.

#[cfg(any(test, feature = "app-ui"))]
use super::callbacks::lifecycle::LifecycleAction;
#[cfg(not(any(test, feature = "app-ui")))]
use no_app_ui::LifecycleAction;

/// Builds without app UI have no graphics callbacks: Axes ButtonDownFcn,
/// CreateFcn and DeleteFcn refuse a callable value and never run.
#[cfg(not(any(test, feature = "app-ui")))]
mod no_app_ui {
    use crate::context::RuntimeContext;
    use crate::BuiltinResult;
    use runmat_value::{GraphicsReceiverRef, Value};

    #[derive(Clone)]
    pub(in super::super) enum LifecycleAction {}

    impl LifecycleAction {
        /// An empty value clears the callback; any other value is refused.
        pub(in super::super) fn prepare_optional(
            _runtime: &RuntimeContext,
            value: &Value,
            name: &'static str,
            _source_label: &'static str,
        ) -> BuiltinResult<Option<Self>> {
            let empty = matches!(value, Value::Tensor(tensor) if tensor.is_empty())
                || crate::builtins::plotting::style::value_as_string(value)
                    .ok()
                    .flatten()
                    .is_some_and(|text| text.is_empty());
            if empty {
                return Ok(None);
            }
            Err(crate::build_runtime_error(format!(
                "{name}: graphics callbacks need app UI support in this build"
            ))
            .with_builtin(name)
            .with_identifier("RunMat:graphics:AxesProperty")
            .build())
        }

        pub(in super::super) fn authored(&self, _runtime: &RuntimeContext) -> BuiltinResult<Value> {
            match *self {}
        }

        #[allow(dead_code)]
        pub(in super::super) fn is_callable(&self) -> bool {
            match *self {}
        }

        pub(in super::super) async fn invoke(
            &self,
            _runtime: &RuntimeContext,
            _receiver: &GraphicsReceiverRef,
            _validate: impl Fn(
                &super::PlotRegistry,
                &super::GraphicsPropertySelection,
            ) -> BuiltinResult<()>,
        ) -> BuiltinResult<()> {
            match *self {}
        }
    }
}
use super::*;
use crate::context::RuntimeContext;
use runmat_value::Value;

#[cfg(any(test, feature = "app-ui"))]
impl LifecycleAction {
    /// The action for a callback value; `None` when the value clears it.
    fn prepare_optional(
        runtime: &RuntimeContext,
        value: &Value,
        name: &'static str,
        source_label: &'static str,
    ) -> BuiltinResult<Option<Self>> {
        let action = Self::prepare(runtime, value, name, source_label)?;
        Ok(action.is_callable().then_some(action))
    }
}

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
            Edit::Callback(LifecycleAction::prepare_optional(
                runtime,
                value,
                lifecycle_name(property),
                lifecycle_label(property),
            )?)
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

/// Whether any Axes in this Figure has a DeleteFcn to run when the Figure
/// closes.
#[cfg_attr(not(any(test, feature = "app-ui")), allow(dead_code))]
pub(super) fn figure_has_delete_callbacks(state: &FigureState) -> bool {
    state.axes_receivers.values().any(|entry| {
        entry
            .language
            .delete
            .as_ref()
            .is_some_and(LifecycleAction::is_callable)
    })
}

/// The Axes DeleteFcn actions of a closing Figure, captured before the close
/// so each one runs against its still-live Axes.
#[cfg_attr(not(any(test, feature = "app-ui")), allow(dead_code))]
pub(super) fn figure_delete_actions(
    state: &FigureState,
) -> Vec<(GraphicsReceiverRef, LifecycleAction)> {
    let mut actions = state
        .axes_receivers
        .iter()
        .filter_map(|(index, entry)| {
            let action = entry.language.delete.as_ref()?;
            action
                .is_callable()
                .then(|| (*index, entry.receiver.clone(), action.clone()))
        })
        .collect::<Vec<_>>();
    actions.sort_by_key(|(index, _, _)| *index);
    actions
        .into_iter()
        .map(|(_, receiver, action)| (receiver, action))
        .collect()
}

/// Run captured Axes DeleteFcn actions; keep running after a failure and
/// return the first error.
#[cfg_attr(not(any(test, feature = "app-ui")), allow(dead_code))]
pub(super) async fn run_figure_delete_actions(
    runtime: &RuntimeContext,
    actions: Vec<(GraphicsReceiverRef, LifecycleAction)>,
    name: &'static str,
) -> Option<crate::RuntimeError> {
    let mut first_error = None;
    for (receiver, action) in actions {
        let result = action
            .invoke(runtime, &receiver, |guard, selection| {
                selection
                    .validate(guard)
                    .map(|_| ())
                    .map_err(|cause| map_figure_error(name, cause))
            })
            .await;
        if let Err(error) = result {
            first_error.get_or_insert(error);
        }
    }
    first_error
}

pub(crate) fn axes_metadata_for_selection(
    selection: &GraphicsPropertySelection,
    index: usize,
) -> Option<runmat_plot::plots::AxesMetadata> {
    let guard = registry();
    let state = selection.validate(&guard).ok()?;
    state.figure.axes_metadata(index).cloned()
}
