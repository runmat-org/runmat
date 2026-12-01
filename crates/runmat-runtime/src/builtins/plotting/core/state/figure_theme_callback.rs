//! Figure ThemeChangedFcn. The callback lives on the Figure's own state, next
//! to its UserData, and runs after a theme edit changes the light or dark
//! palette the Figure shows. The callback receives the Figure and a
//! ThemeChangedData event with Theme, PreviousTheme, Source and EventName.

use super::axes_language::LifecycleAction;
use super::*;
use crate::builtins::plotting::figure::theme;
use crate::context::RuntimeContext;
use runmat_plot::styling::FigureThemeMode;
use runmat_value::Value;

const NAME: &str = "ThemeChangedFcn";
const SOURCE_LABEL: &str = "<figure ThemeChangedFcn>";
const EVENT_CLASS: &str = "matlab.ui.eventdata.ThemeChangedData";

/// A prepared ThemeChangedFcn value; `None` inside clears the callback.
pub(crate) struct ThemeChangedCallback(Option<LifecycleAction>);

impl std::fmt::Debug for ThemeChangedCallback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("ThemeChangedCallback")
            .field(&self.0.is_some())
            .finish()
    }
}

impl ThemeChangedCallback {
    /// Move the callback into a Figure that is being published.
    pub(super) fn install(self, state: &mut FigureState) {
        state.theme_changed = self.0;
    }

    /// Prepare a function handle, cell callback or command text for the
    /// active Runtime. An empty value ('' or []) clears the callback.
    pub(crate) fn prepare(value: &Value, builtin: &'static str) -> BuiltinResult<Self> {
        let runtime = crate::context::legacy::active();
        let Some(runtime) = runtime.as_ref() else {
            let empty = matches!(value, Value::Tensor(tensor) if tensor.is_empty())
                || crate::builtins::plotting::style::value_as_string(value)
                    .ok()
                    .flatten()
                    .is_some_and(|text| text.is_empty());
            return if empty {
                Ok(Self(None))
            } else {
                Err(crate::builtins::plotting::plotting_error(
                    builtin,
                    format!("{builtin}: ThemeChangedFcn requires a Runtime"),
                ))
            };
        };
        LifecycleAction::prepare_optional(runtime, value, NAME, SOURCE_LABEL).map(Self)
    }
}

/// Store a prepared ThemeChangedFcn on the Figure. The replaced callback is
/// released after the registry lock is gone.
pub(crate) fn set_figure_theme_changed_for_property(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    callback: ThemeChangedCallback,
) -> Result<(), FigureError> {
    let (retired, figure_clone) = with_figure_mut_for_property(property, handle, |state| {
        std::mem::replace(&mut state.theme_changed, callback.0)
    })?;
    drop(retired);
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok(())
}

/// The authored ThemeChangedFcn value, read in the active Runtime.
pub(super) fn authored(state: &FigureState) -> BuiltinResult<Value> {
    match (&state.theme_changed, crate::context::legacy::active()) {
        // An unset callback reads as MATLAB's '' (0x0).
        (None, _) => runmat_value::CharArray::from_unicode_scalars(Vec::new(), 0, 0)
            .map(Value::CharArray)
            .map_err(|cause| crate::builtins::plotting::plotting_error(NAME, cause)),
        (Some(action), Some(runtime)) => action.authored(&runtime),
        (Some(_), None) => Err(crate::builtins::plotting::plotting_error(
            NAME,
            "ThemeChangedFcn readback requires its Runtime",
        )),
    }
}

/// The light or dark palette the Figure shows now. Capture it before a
/// theme edit and pass it to [`run_theme_changed`] after the edit.
pub(crate) fn figure_palette(handle: FigureHandle) -> Option<FigureThemeMode> {
    let mode = registry().figures.get(&handle)?.figure.theme_mode;
    Some(theme::effective(mode))
}

/// Run the Figure's ThemeChangedFcn when its palette differs from
/// `previous`. Setting the theme the Figure already shows runs nothing.
pub(crate) async fn run_theme_changed(
    runtime: &RuntimeContext,
    handle: FigureHandle,
    previous: FigureThemeMode,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let (mode, action, receiver) = {
        let guard = registry();
        let Some(state) = guard.figures.get(&handle) else {
            return Ok(());
        };
        let Some(action) = state.theme_changed.clone() else {
            return Ok(());
        };
        let Some(receiver) = state.figure_receiver.clone() else {
            return Ok(());
        };
        (state.figure.theme_mode, action, receiver)
    };
    let current = theme::effective(mode);
    if current == previous {
        return Ok(());
    }
    let event: &dyn Fn(&RuntimeContext, &Value) -> BuiltinResult<crate::execution::RootedValue> =
        &move |runtime: &RuntimeContext, source: &Value| {
            let mut event =
                runmat_value::UnboundedObjectBuilder::with_property_capacity(EVENT_CLASS, 4);
            event.insert("Theme".into(), theme::value(current));
            event.insert("PreviousTheme".into(), theme::value(previous));
            event.insert("Source".into(), source.clone());
            event.insert(
                "EventName".into(),
                Value::CharArray(runmat_value::CharArray::new_row("ThemeChanged")),
            );
            crate::execution::RootedValue::in_context(Value::Object(event.finish()), runtime)
        };
    action
        .invoke_with_event(runtime, &receiver, Some(event), |guard, selection| {
            selection
                .validate(guard)
                .map(|_| ())
                .map_err(|cause| map_figure_error(builtin, cause))
        })
        .await
}
