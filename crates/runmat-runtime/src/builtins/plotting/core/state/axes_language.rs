//! Axes Tag, UserData and lifecycle callbacks (ButtonDownFcn, CreateFcn,
//! DeleteFcn). They live with the exact Axes receiver and never reach the
//! renderer.

#[cfg(any(test, feature = "app-ui"))]
pub(super) use super::callbacks::lifecycle::LifecycleAction;
#[cfg(not(any(test, feature = "app-ui")))]
pub(super) use no_app_ui::LifecycleAction;

/// Builds without app UI have no graphics callbacks: Axes ButtonDownFcn,
/// CreateFcn and DeleteFcn refuse a callable value and never run.
#[cfg(not(any(test, feature = "app-ui")))]
mod no_app_ui {
    use crate::context::RuntimeContext;
    use crate::BuiltinResult;
    use runmat_value::{GraphicsReceiverRef, Value};

    pub(in super::super) type EventBuilder<'a> =
        dyn Fn(&RuntimeContext, &Value) -> BuiltinResult<crate::execution::RootedValue> + 'a;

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

        #[allow(dead_code)]
        pub(in super::super) fn belongs_to(&self, _runtime: &RuntimeContext) -> bool {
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

        #[allow(dead_code)]
        pub(in super::super) async fn invoke_with_event(
            &self,
            _runtime: &RuntimeContext,
            _receiver: &GraphicsReceiverRef,
            _event: Option<&EventBuilder<'_>>,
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
    pub(super) fn prepare_optional(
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
    /// The callback queue's claim for a ButtonDownFcn press. It holds no
    /// callable: a press runs `button_down` as it is when the press runs.
    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    press: Option<press::PressClaim>,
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
    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    if property == "buttondownfcn" {
        if let Some(runtime) = runtime {
            press::register(runtime, selection, index, name)?;
        }
    }
    Ok(())
}

/// Whether the selected session owns this live Axes' Figure, so it may
/// register the Axes' pointer callbacks.
#[cfg(feature = "plot-core")]
pub(crate) fn owned_by(runtime: &RuntimeContext, receiver: &GraphicsReceiverRef) -> bool {
    let GraphicsReceiverKind::Axes { figure, index } = receiver.kind() else {
        return false;
    };
    let guard = registry();
    guard
        .figures
        .get(&FigureHandle::from(figure))
        .is_some_and(|state| {
            state.control_owner == Some(runtime.local_identity())
                && state
                    .axes_receivers
                    .get(&index)
                    .is_some_and(|entry| entry.receiver.shares_lease(receiver))
        })
}

/// Axes ButtonDownFcn on a primary press. The host reports a press on the
/// presented plot box as an Axes press gesture; this selects the Axes' queue
/// claim and runs its ButtonDownFcn with the Axes as source.
#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
pub(crate) mod press {
    use super::*;
    use crate::builtins::plotting::coordinate_admission::CoordinateWork;
    use crate::context::{
        GraphicsCallbackHostEvent, GraphicsCallbackIngress, GraphicsCallbackKind,
        GraphicsCallbackResult, GraphicsCallbackRolePayload,
        GraphicsSelectedBoundCallbackResponder,
    };
    use std::rc::Rc;

    const NAME: &str = "ButtonDownFcn";

    /// Revokes the queue claim when the Axes or its callback goes away.
    pub(crate) struct PressClaim(GraphicsCallbackIngress);

    impl Drop for PressClaim {
        fn drop(&mut self) {
            self.0.revoke();
        }
    }

    /// Register (or clear) the queue claim after ButtonDownFcn changed.
    pub(super) fn register(
        runtime: &RuntimeContext,
        selection: &GraphicsPropertySelection,
        index: usize,
        name: &'static str,
    ) -> BuiltinResult<()> {
        let callable = {
            let guard = registry();
            let state = selection
                .validate(&guard)
                .map_err(|cause| map_figure_error(name, cause))?;
            state.axes_receivers[&index]
                .language
                .button_down
                .as_ref()
                .is_some_and(LifecycleAction::is_callable)
        };
        let Some(queue) = runtime
            .service_ports()
            .graphics_callback_queue()
            .and_then(|queue| queue.upgrade())
        else {
            // A session without a callback queue never presents a press.
            return Ok(());
        };
        let take_claim = |claim: Option<PressClaim>| -> BuiltinResult<Option<PressClaim>> {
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
            Ok(std::mem::replace(&mut language.press, claim))
        };
        if !callable {
            let old = take_claim(None)?;
            queue.clear_graphics_property_response(
                selection.receiver(),
                GraphicsCallbackKind::AxesButtonDown,
            );
            drop(old);
            return record_takes_presses(selection, index, false, name);
        }
        let responder: Rc<GraphicsSelectedBoundCallbackResponder> =
            Rc::new(|runtime, event, payload| {
                Box::pin(async move { run(&runtime, event.position, payload).await })
            });
        let old = queue.replace_selected_property_transaction(
            runtime.clone(),
            selection.receiver().clone(),
            GraphicsCallbackKind::AxesButtonDown,
            responder,
            |ingress| take_claim(Some(PressClaim(ingress))),
        )?;
        drop(old);
        record_takes_presses(selection, index, true, name)
    }

    /// Tell hosts whether this Axes takes presses: a ui Figure whose only
    /// input is a UIAxes with a ButtonDownFcn admits presses, and one whose
    /// UIAxes have none admits only passive hover.
    fn record_takes_presses(
        selection: &GraphicsPropertySelection,
        index: usize,
        takes_presses: bool,
        name: &'static str,
    ) -> BuiltinResult<()> {
        let handle = selection.figure_handle();
        let unchanged = registry()
            .figures
            .get(&handle)
            .and_then(|state| state.figure.axes_metadata(index))
            .is_none_or(|meta| meta.takes_presses == takes_presses);
        if unchanged {
            return Ok(());
        }
        let (_, figure) = with_figure_mut(handle, |state| {
            state.figure.set_axes_takes_presses(index, takes_presses)
        })
        .map_err(|cause| map_figure_error(name, cause))?;
        notify_with_figure(handle, &figure, FigureEventKind::Updated);
        Ok(())
    }

    /// The queue claim and payload for a press on Axes `index` of the exact
    /// presented scene, or None when that Axes has no ButtonDownFcn or a
    /// pan, zoom or data cursor mode takes the press.
    pub(crate) fn select(
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        index: usize,
        point: Option<[f64; 2]>,
    ) -> Option<(
        GraphicsCallbackIngress,
        GraphicsCallbackHostEvent,
        GraphicsCallbackRolePayload,
    )> {
        let GraphicsReceiverKind::Figure { figure: id } = figure.kind() else {
            return None;
        };
        let guard = registry();
        let state = guard.figures.get(&FigureHandle::from(id)).filter(|state| {
            state.scene_lease.shares_lease(scene)
                && state
                    .figure_receiver
                    .as_ref()
                    .is_some_and(|owner| owner.shares_lease(figure))
        })?;
        if state.pan_mode.enabled
            || state.zoom_mode.enabled
            || state.data_cursor_mode.enabled
            || state
                .pan_axes_modes
                .get(&index)
                .is_some_and(|mode| mode.enabled)
            || state
                .zoom_axes_modes
                .get(&index)
                .is_some_and(|mode| mode.enabled)
        {
            return None;
        }
        let entry = state.axes_receivers.get(&index)?;
        entry
            .language
            .button_down
            .as_ref()
            .filter(|action| action.is_callable())?;
        let ingress = entry.language.press.as_ref()?.0.clone();
        Some((
            ingress,
            GraphicsCallbackHostEvent {
                figure: id,
                kind: GraphicsCallbackKind::AxesButtonDown,
                // The data point under the press, for IntersectionPoint.
                position: point.map(|[x, y]| (x, y)),
            },
            GraphicsCallbackRolePayload::Action {
                figure: figure.clone(),
                scene: scene.clone(),
                axes: entry.receiver.clone(),
            },
        ))
    }

    /// The Hit event MATLAB passes to an Axes ButtonDownFcn: Button 1 (the
    /// primary button) and IntersectionPoint, the [x y z] data point under
    /// the press (NaN when the press has no 2-D data point).
    fn hit_event(
        runtime: &RuntimeContext,
        source: &Value,
        point: Option<(f64, f64)>,
    ) -> BuiltinResult<crate::execution::RootedValue> {
        let (x, y, z) = point.map_or((f64::NAN, f64::NAN, f64::NAN), |(x, y)| (x, y, 0.0));
        let intersection = runmat_value::Tensor::new(vec![x, y, z], vec![1, 3])
            .map_err(|cause| error(NAME, &cause.to_string()))?;
        let mut event = runmat_value::UnboundedObjectBuilder::with_property_capacity(
            "matlab.graphics.eventdata.Hit",
            4,
        );
        event.insert("Button".into(), Value::Num(1.0));
        event.insert("IntersectionPoint".into(), Value::Tensor(intersection));
        event.insert("Source".into(), source.clone());
        event.insert(
            "EventName".into(),
            Value::CharArray(runmat_value::CharArray::new_row("Hit")),
        );
        crate::execution::RootedValue::in_context(Value::Object(event.finish()), runtime)
    }

    async fn run(
        runtime: &RuntimeContext,
        point: Option<(f64, f64)>,
        payload: GraphicsCallbackRolePayload,
    ) -> BuiltinResult<GraphicsCallbackResult> {
        let GraphicsCallbackRolePayload::Action {
            figure,
            scene,
            axes,
        } = &payload
        else {
            return Err(error(NAME, "expected an Axes press"));
        };
        let selection = GraphicsPropertySelection::capture(axes.clone())
            .map_err(|cause| map_figure_error(NAME, cause))?;
        let index = axes_index(&selection, NAME)?;
        let action = {
            let guard = registry();
            let state = selection
                .validate(&guard)
                .map_err(|cause| map_figure_error(NAME, cause))?;
            state
                .axes_receivers
                .get(&index)
                .and_then(|entry| entry.language.button_down.clone())
        };
        let Some(action) = action else {
            return Ok(GraphicsCallbackResult::Completed);
        };
        let work = CoordinateWork::admit(Some(runtime), NAME)?;
        let event: &dyn Fn(
            &RuntimeContext,
            &Value,
        ) -> BuiltinResult<crate::execution::RootedValue> =
            &move |runtime: &RuntimeContext, source: &Value| hit_event(runtime, source, point);
        let callback = action
            .invoke_with_event(runtime, axes, Some(event), |guard, selection| {
                selection
                    .validate(guard)
                    .map(|_| ())
                    .map_err(|cause| map_figure_error(NAME, cause))
            })
            .await;
        let presentation =
            super::super::app_control::present_successor(runtime, &work, figure, scene).await;
        callback?;
        presentation?;
        Ok(GraphicsCallbackResult::Completed)
    }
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
