//! Turn exact selected control input into the state change and callback.

use super::*;
#[cfg(any(test, all(feature = "plot-web", target_arch = "wasm32")))]
use crate::context::GraphicsCallbackHostTicket;
use crate::context::{
    GraphicsCallbackHostEvent, GraphicsCallbackResult, GraphicsCallbackRolePayload,
    RuntimeGraphicsCallbackQueue, SessionSourceEvaluation,
};
use std::rc::Rc;

pub(super) struct RegisteredAction {
    pub(super) token: Option<callbacks::PlotCallableToken>,
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    role: GraphicsCallbackKind,
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    ingress: GraphicsCallbackIngress,
}

impl RegisteredAction {
    /// The control was deleted; a callback it is running keeps running.
    pub(super) fn revoke_for_source_deletion(&self, interruptible: bool) {
        #[cfg(any(
            test,
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        ))]
        self.ingress.revoke_for_source_deletion(interruptible);
        #[cfg(not(any(
            test,
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        )))]
        let _ = interruptible;
    }
}

#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
impl RegisteredAction {
    pub(super) fn editor_ingress(&self) -> Option<GraphicsCallbackIngress> {
        (self.role.is_app_editor() && self.ingress.is_live()).then(|| self.ingress.clone())
    }
}

#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
impl Drop for RegisteredAction {
    fn drop(&mut self) {
        // A numeric Figure clear/close can retire the subtree outside the
        // installing Runtime. Revoke the exact claim without finding a queue
        // through whatever happens to be the ambient Runtime at that point.
        self.ingress.revoke();
    }
}

pub(super) struct PreparedAction {
    queue: RuntimeGraphicsCallbackQueue,
    selected: RuntimeContext,
    role: GraphicsCallbackKind,
    token: Option<callbacks::PlotCallableToken>,
    source: Option<SessionSourceEvaluation>,
}

#[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
pub(super) fn prepare(
    runtime: &RuntimeContext,
    kind: AppControlKind,
    value: Option<&Value>,
    name: &'static str,
) -> BuiltinResult<Option<PreparedAction>> {
    let Some(role) = action_role(kind) else {
        return Ok(None);
    };
    prepare_role(runtime, role, value, name)
}

pub(super) fn prepare_role(
    runtime: &RuntimeContext,
    role: GraphicsCallbackKind,
    value: Option<&Value>,
    name: &'static str,
) -> BuiltinResult<Option<PreparedAction>> {
    let token = retain_callback(runtime, value, name)?;
    if (role.is_app_control_input()
        || matches!(
            role,
            GraphicsCallbackKind::AppButtonPushed | GraphicsCallbackKind::AppEditorDraft
        ))
        && token.is_none()
    {
        return Ok(None);
    }
    prepare_token(runtime, role, token, name)
}

/// Retain a Callback property value: a function handle, a callback cell or
/// command text. An empty value retains nothing.
pub(super) fn retain_callback(
    runtime: &RuntimeContext,
    value: Option<&Value>,
    name: &'static str,
) -> BuiltinResult<Option<callbacks::PlotCallableToken>> {
    value
        .filter(|value| !is_empty(value))
        .map(|value| {
            match value {
                Value::Cell(cell)
                    if cell.data().len() <= 64
                        && cell.data().first().is_some_and(Value::is_function_handle) => {}
                value if value.is_function_handle() => {}
                Value::String(_) | Value::CharArray(_) => {
                    super::language::text(value, 4096, name)?;
                }
                _ => {
                    return Err(failure(
                        name,
                        "expected a function handle, callback cell or command text",
                    ))
                }
            }
            callbacks::retain_behavior_in_context(Some(runtime), value.clone(), name)
        })
        .transpose()
}

/// Prepare the queue registration of a retained Callback under `role`.
pub(super) fn prepare_token(
    runtime: &RuntimeContext,
    role: GraphicsCallbackKind,
    token: Option<callbacks::PlotCallableToken>,
    name: &'static str,
) -> BuiltinResult<Option<PreparedAction>> {
    let queue = runtime
        .service_ports()
        .graphics_callback_queue()
        .and_then(|queue| queue.upgrade())
        .ok_or_else(|| failure(name, "selected graphics callback queue is unavailable"))?;
    let (selected, source) = match token.as_ref() {
        Some(token) => {
            let selected = token
                .prepare_behavior(runtime)?
                .ok_or_else(|| failure(name, "callback has no selected execution owner"))?;
            let source = token
                .source_text(&selected)
                .map(|text| {
                    SessionSourceEvaluation::prepare(
                        &selected,
                        Arc::from(text),
                        Arc::from("<app control callback>"),
                        0,
                    )
                })
                .transpose()?;
            (selected, source)
        }
        None => (runtime.clone(), None),
    };
    Ok(Some(PreparedAction {
        queue,
        selected,
        role,
        token,
        source,
    }))
}

pub(super) fn is_empty(value: &Value) -> bool {
    match value {
        Value::CharArray(value) => value.data().is_empty(),
        Value::String(runmat_value::StringElement::Text(value)) => {
            value.as_str().len() <= 4096 && value.as_str().trim().is_empty()
        }
        Value::Tensor(value) => value.is_empty(),
        Value::Cell(value) => value.data().is_empty(),
        _ => false,
    }
}

pub(super) fn read_action(
    runtime: &RuntimeContext,
    token: Option<callbacks::PlotCallableToken>,
) -> BuiltinResult<Value> {
    token
        .map(|token| token.resolve_in_context(runtime))
        .unwrap_or_else(|| Ok(Value::CharArray(runmat_value::CharArray::new_row(""))))
}

pub(super) fn install(
    runtime: &RuntimeContext,
    receiver: GraphicsReceiverRef,
    action: PreparedAction,
    name: &'static str,
) -> BuiltinResult<()> {
    let selection = GraphicsPropertySelection::capture(receiver.clone())
        .map_err(|error| map_figure_error(name, error))?;
    let role = action.role;
    let callback_token = action.token.clone();
    let source = action.source;
    let responder: Rc<GraphicsSelectedBoundCallbackResponder> =
        Rc::new(move |runtime, event, payload| {
            let token = callback_token.clone();
            let source = source.clone();
            Box::pin(async move { invoke(&runtime, event, payload, token, source).await })
        });
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    let old = action.queue.replace_selected_property_transaction(
        action.selected,
        receiver,
        role,
        responder,
        |_ingress| {
            replace_action(
                runtime,
                &selection,
                role,
                Some(RegisteredAction {
                    token: action.token,
                    #[cfg(any(
                        test,
                        all(feature = "gui", not(target_arch = "wasm32")),
                        all(feature = "plot-web", target_arch = "wasm32")
                    ))]
                    role,
                    #[cfg(any(
                        test,
                        all(feature = "gui", not(target_arch = "wasm32")),
                        all(feature = "plot-web", target_arch = "wasm32")
                    ))]
                    ingress: _ingress,
                }),
                name,
            )
        },
    )?;
    retirement.arm();
    drop(old);
    Ok(())
}

/// Store a classic text control's Callback. R2026a UIControl keeps the
/// Callback value on every style; a text control never runs it, so the
/// value is held by the control with no queue role. A Style change to a
/// clickable style registers it under that style's role.
pub(super) fn park(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    token: Option<callbacks::PlotCallableToken>,
    name: &'static str,
) -> BuiltinResult<()> {
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    let old = {
        let mut guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
        let slot = owned_slot(runtime, selection, state, name)?;
        let state = guard
            .figures
            .get_mut(&selection.figure_handle())
            .expect("validated figure");
        let entry = state
            .app_controls
            .get_mut(&slot)
            .expect("validated control");
        std::mem::replace(&mut entry.properties.parked_callback, token)
    };
    retirement.arm();
    drop(old);
    Ok(())
}

pub(super) fn clear_action(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    role: GraphicsCallbackKind,
    name: &'static str,
) -> BuiltinResult<()> {
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    let old = replace_action(runtime, selection, role, None, name)?;
    if let Some(queue) = runtime
        .service_ports()
        .graphics_callback_queue()
        .and_then(|queue| queue.upgrade())
    {
        queue.clear_graphics_property_response(selection.receiver(), role);
    }
    retirement.arm();
    drop(old);
    Ok(())
}

fn replace_action(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    role: GraphicsCallbackKind,
    action: Option<RegisteredAction>,
    name: &'static str,
) -> BuiltinResult<Option<RegisteredAction>> {
    let mut guard = registry();
    let state = selection
        .validate(&guard)
        .map_err(|error| map_figure_error(name, error))?;
    let slot = owned_slot(runtime, selection, state, name)?;
    // The action is not part of the paint snapshot and does not rotate its
    // lease. A queued event for the old action still has the old queue claim.
    let state = guard
        .figures
        .get_mut(&selection.figure_handle())
        .expect("validated figure");
    let entry = state
        .app_controls
        .get_mut(&slot)
        .expect("validated control");
    let target = if role == GraphicsCallbackKind::AppEditorDraft {
        &mut entry.editor_draft
    } else if let Some(index) = input_index(role) {
        &mut entry.input_actions[index]
    } else {
        &mut entry.action
    };
    Ok(std::mem::replace(target, action))
}

/// Classic pointer and key callbacks, and the panel size callbacks.
pub(super) const INPUT_ROLES: usize = 5;

/// Whether a control of this kind and class has the input callback `role`:
/// a uicontrol has ButtonDownFcn, KeyPressFcn and KeyReleaseFcn; a panel or
/// button group has ButtonDownFcn, SizeChangedFcn and ResizeFcn. A tab group
/// or tab has ButtonDownFcn and SizeChangedFcn; R2026a TabGroup and Tab have
/// no ResizeFcn.
pub(super) fn has_input_role(
    classic: bool,
    container: Option<runmat_plot::plots::app_control::AppControlKind>,
    role: GraphicsCallbackKind,
) -> bool {
    let panel = container.is_some_and(|kind| kind.has_container_callbacks());
    match role {
        GraphicsCallbackKind::AppControlButtonDown => classic || panel,
        GraphicsCallbackKind::AppControlKeyPress | GraphicsCallbackKind::AppControlKeyRelease => {
            classic
        }
        GraphicsCallbackKind::AppPanelSizeChanged => panel,
        GraphicsCallbackKind::AppPanelResize => container.is_some_and(|kind| kind.has_panel_body()),
        _ => false,
    }
}

/// The `Entry::input_actions` index of a classic pointer or key callback.
pub(super) fn input_index(role: GraphicsCallbackKind) -> Option<usize> {
    match role {
        GraphicsCallbackKind::AppControlButtonDown => Some(0),
        GraphicsCallbackKind::AppControlKeyPress => Some(1),
        GraphicsCallbackKind::AppControlKeyRelease => Some(2),
        GraphicsCallbackKind::AppPanelSizeChanged => Some(3),
        GraphicsCallbackKind::AppPanelResize => Some(4),
        _ => None,
    }
}

/// The classic pointer or key callback a property name selects.
pub(super) fn input_role(property: &str) -> Option<GraphicsCallbackKind> {
    [
        ("ButtonDownFcn", GraphicsCallbackKind::AppControlButtonDown),
        ("KeyPressFcn", GraphicsCallbackKind::AppControlKeyPress),
        ("KeyReleaseFcn", GraphicsCallbackKind::AppControlKeyRelease),
        ("SizeChangedFcn", GraphicsCallbackKind::AppPanelSizeChanged),
        ("ResizeFcn", GraphicsCallbackKind::AppPanelResize),
    ]
    .into_iter()
    .find_map(|(name, role)| property.eq_ignore_ascii_case(name).then_some(role))
}

/// Submit input from an exact presented surface. A slot alone cannot select
/// the runtime, live control, or its action. The caller owns ticket polling and
/// should retain it until the selected queue services the event.
#[cfg(test)]
pub(super) fn request_activation(
    figure: &GraphicsReceiverRef,
    scene: &GraphicsSceneLease,
    slot: u32,
) -> BuiltinResult<Option<GraphicsCallbackHostTicket>> {
    let Some((ingress, event, payload)) = select_activation(figure, scene, slot, None)? else {
        return Ok(None);
    };
    ingress
        .request_bound(event, payload)
        .map(Some)
        .map_err(|_| failure("app control", "the selected queue could not accept input"))
}

/// A slider, list box or pop-up gesture on an exact presented scene.
#[cfg(test)]
pub(super) fn request_choice_activation(
    figure: &GraphicsReceiverRef,
    scene: &GraphicsSceneLease,
    slot: u32,
    choice: runmat_value::GraphicsAppControlChoice,
) -> BuiltinResult<Option<GraphicsCallbackHostTicket>> {
    let Some((ingress, event, payload)) = select_activation(figure, scene, slot, Some(choice))?
    else {
        return Ok(None);
    };
    ingress
        .request_bound(event, payload)
        .map(Some)
        .map_err(|_| failure("app control", "the selected queue could not accept input"))
}

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(crate) fn submit_presented_activation(
    gesture: runmat_plot::plots::app_geometry::AppSurfaceGesture,
    host_queue: &std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> BuiltinResult<()> {
    let Some((ingress, event, payload)) = select_surface_activation(&gesture)? else {
        return Ok(());
    };
    ingress
        .send_app_gesture(event, payload, gesture, host_queue)
        .map_err(|error| {
            failure(
                "app control",
                format!(
                    "the selected queue could not accept the gesture: {:?}",
                    error.failure
                ),
            )
        })
}

#[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
pub(crate) fn request_presented_activation(
    gesture: runmat_plot::plots::app_geometry::AppSurfaceGesture,
    host_queue: &std::sync::Arc<std::sync::atomic::AtomicBool>,
    execution: Option<&crate::context::GraphicsCallbackExecutionIngress>,
) -> BuiltinResult<Option<GraphicsCallbackHostTicket>> {
    let Some((ingress, event, payload)) = select_surface_activation(&gesture)? else {
        return Ok(None);
    };
    ingress
        .request_app_gesture(event, payload, gesture, host_queue, execution)
        .map(Some)
        .map_err(|error| {
            failure(
                "app control",
                format!(
                    "the selected queue could not accept the gesture: {:?}",
                    error.failure
                ),
            )
        })
}

#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
fn select_surface_activation(
    gesture: &runmat_plot::plots::app_geometry::AppSurfaceGesture,
) -> BuiltinResult<
    Option<(
        GraphicsCallbackIngress,
        GraphicsCallbackHostEvent,
        GraphicsCallbackRolePayload,
    )>,
> {
    if gesture.opening_attachment().is_some() {
        return Err(failure(
            "app control",
            "a context opening needs its pre-paint receipt owner",
        ));
    }
    if let Some(index) = gesture.axes_press() {
        return Ok(super::super::axes_language::press::select(
            gesture.figure(),
            gesture.scene(),
            index,
            gesture.axes_press_point(),
        ));
    }
    if gesture.menu_revision().is_some()
        || gesture.context_attachment().is_some()
        || gesture.programmatic_context().is_some()
    {
        return super::super::app_menu::select_presented_action(gesture);
    }
    select_activation(
        gesture.figure(),
        gesture.scene(),
        gesture.slot(),
        gesture.control_choice(),
    )
}

#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
fn select_activation(
    figure: &GraphicsReceiverRef,
    scene: &GraphicsSceneLease,
    slot: u32,
    choice: Option<runmat_value::GraphicsAppControlChoice>,
) -> BuiltinResult<
    Option<(
        GraphicsCallbackIngress,
        GraphicsCallbackHostEvent,
        GraphicsCallbackRolePayload,
    )>,
> {
    const NAME: &str = "app control";
    let GraphicsReceiverKind::Figure { figure: id } = figure.kind() else {
        return Err(failure(NAME, "input requires the presented Figure"));
    };
    let (ingress, role, payload) = {
        let guard = registry();
        let state = guard
            .figures
            .get(&FigureHandle::from(id))
            .filter(|state| {
                state.scene_lease.shares_lease(scene)
                    && state
                        .figure_receiver
                        .as_ref()
                        .is_some_and(|owner| owner.shares_lease(figure))
            })
            .ok_or_else(|| failure(NAME, "input selected a retired scene"))?;
        let Some(entry) = state.app_controls.get(&slot) else {
            return Ok(None);
        };
        let tab_group = state
            .figure
            .app_control_frames()
            .iter()
            .find(|frame| frame.slot == slot && frame.kind == AppControlKind::Tab)
            .and_then(|frame| frame.parent_slot);
        if let Some(role) = choice.and_then(|choice| choice.input_role()) {
            // A size change runs SizeChangedFcn, or ResizeFcn when only that is set.
            let role = if role == GraphicsCallbackKind::AppPanelSizeChanged
                && entry.input_actions[input_index(role).expect("size role")].is_none()
            {
                GraphicsCallbackKind::AppPanelResize
            } else {
                role
            };
            let Some(action) =
                input_index(role).and_then(|index| entry.input_actions[index].as_ref())
            else {
                return Ok(None);
            };
            if action.role != role || !action_matches(state, id, &entry.receiver, role, true) {
                return Ok(None);
            }
            (
                action.ingress.clone(),
                role,
                GraphicsCallbackRolePayload::AppButton {
                    figure: figure.clone(),
                    scene: scene.clone(),
                    control: entry.receiver.clone(),
                    choice,
                },
            )
        } else if let Some(group_slot) = tab_group {
            let Some(group) = state.app_controls.get(&group_slot) else {
                return Ok(None);
            };
            let Some(action) = &group.action else {
                return Ok(None);
            };
            if action.role != GraphicsCallbackKind::AppTabSelectionChanged
                || !tab_selection_matches(state, id, &group.receiver, &entry.receiver, true)
            {
                return Ok(None);
            }
            (
                action.ingress.clone(),
                action.role,
                GraphicsCallbackRolePayload::AppTabSelection {
                    figure: figure.clone(),
                    scene: scene.clone(),
                    group: group.receiver.clone(),
                    tab: entry.receiver.clone(),
                },
            )
        } else {
            let Some(action) = &entry.action else {
                return Ok(None);
            };
            if !action.role.is_app_button()
                || !action_matches(state, id, &entry.receiver, action.role, true)
            {
                return Ok(None);
            }
            (
                action.ingress.clone(),
                action.role,
                GraphicsCallbackRolePayload::AppButton {
                    figure: figure.clone(),
                    scene: scene.clone(),
                    control: entry.receiver.clone(),
                    choice,
                },
            )
        }
    };
    if let Some(runmat_value::GraphicsAppControlChoice::SizeChanged { width, height }) = choice {
        // A host reports each presented scene's size; run the size callbacks
        // only when it differs from the last size they ran for.
        let mut guard = registry();
        let Some(entry) = guard
            .figures
            .get_mut(&FigureHandle::from(id))
            .and_then(|state| state.app_controls.get_mut(&slot))
        else {
            return Ok(None);
        };
        if entry.presented_size == Some([width, height]) {
            return Ok(None);
        }
        entry.presented_size = Some([width, height]);
    }
    Ok(Some((
        ingress,
        GraphicsCallbackHostEvent {
            figure: id,
            kind: role,
            position: None,
        },
        payload,
    )))
}

pub(super) enum Change {
    Push,
    /// ButtonDownFcn, KeyPressFcn or KeyReleaseFcn of a classic control.
    Input(runmat_value::GraphicsAppControlChoice),
    ClassicControl,
    ClassicEditCommand,
    ValueChanged {
        previous: Value,
        value: Value,
    },
    ValueChanging(Value),
    Tab(tabs::TabChange),
}

async fn invoke(
    runtime: &RuntimeContext,
    event: GraphicsCallbackHostEvent,
    payload: GraphicsCallbackRolePayload,
    token: Option<callbacks::PlotCallableToken>,
    source: Option<SessionSourceEvaluation>,
) -> BuiltinResult<GraphicsCallbackResult> {
    const NAME: &str = "app control";
    if event.kind.is_app_editor() {
        return edit_field::handle_selected_input(runtime, event, &payload, token, source).await;
    }
    let (control, tab, choice) = match &payload {
        GraphicsCallbackRolePayload::AppButton {
            control, choice, ..
        } => (control, None, *choice),
        GraphicsCallbackRolePayload::AppTabSelection { group, tab, .. } => (group, Some(tab), None),
        _ => return Err(failure(NAME, "expected exact selected control input")),
    };
    if !callback_payload_valid(control, event.kind, &payload) {
        return Err(failure(NAME, "input selected a retired scene"));
    }
    let work = CoordinateWork::admit(Some(runtime), NAME)?;
    let selection = GraphicsPropertySelection::capture(control.clone())
        .map_err(|error| map_figure_error(NAME, error))?;
    let changes = if let Some(tab) = tab {
        let Some((change, (_, scene))) = tabs::select(runtime, &work, &selection, tab, true, NAME)?
        else {
            return Ok(GraphicsCallbackResult::Completed);
        };
        notify_current(&scene);
        Change::Tab(change)
    } else if let Some(choice) = choice.filter(|choice| choice.input_role().is_some()) {
        Change::Input(choice)
    } else if let Some(choice) = choice {
        let (runs_callback, update) = update_frame(
            runtime,
            &work,
            &selection,
            NAME,
            |frame| Ok(super::choice::apply_gesture(frame, choice)),
            true,
        )?;
        if let Some((_, scene)) = update {
            notify_current(&scene);
        }
        let Some(runs_callback) = runs_callback else {
            return Ok(GraphicsCallbackResult::Completed);
        };
        if !runs_callback {
            // A list box wheel scroll moved ListboxTop only.
            work.check()?;
            let (figure, original) = payload.figure_and_scene();
            present_successor(runtime, &work, figure, original).await?;
            return Ok(GraphicsCallbackResult::Completed);
        }
        Change::ClassicControl
    } else if event.kind == GraphicsCallbackKind::AppButtonValueChanged {
        let (values, update) = update_frame(
            runtime,
            &work,
            &selection,
            NAME,
            |frame| {
                let radio = matches!(frame.kind, AppControlKind::RadioButton { .. });
                let value = frame
                    .kind
                    .value()
                    .ok_or_else(|| failure(NAME, "ValueChanged requires a toggle control"))?;
                let next = !value;
                frame.kind = frame.kind.with_value(next).expect("validated toggle");
                Ok((value, next, radio))
            },
            true,
        )?;
        if let Some((_, scene)) = update {
            notify_current(&scene);
        }
        if values.2 {
            Change::ClassicControl
        } else {
            Change::ValueChanged {
                previous: Value::Bool(values.0),
                value: Value::Bool(values.1),
            }
        }
    } else {
        Change::Push
    };
    work.check()?;
    let callback = run_callback(runtime, &work, control, changes, token, source).await;
    let (figure, original) = payload.figure_and_scene();
    let presentation = present_successor(runtime, &work, figure, original).await;
    // A callback error remains the primary diagnostic. Its already-applied
    // toggle still needs a paint attempt; a paint failure alone is not success.
    callback?;
    presentation?;
    Ok(GraphicsCallbackResult::Completed)
}

pub(super) async fn run_callback(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    control: &GraphicsReceiverRef,
    changes: Change,
    token: Option<callbacks::PlotCallableToken>,
    source: Option<SessionSourceEvaluation>,
) -> BuiltinResult<()> {
    const NAME: &str = "app control";
    let Some(token) = token else {
        return Ok(());
    };
    if let Some(source) = source {
        source.evaluate(runtime.clone()).await?;
        return work.check();
    }
    let source_object = graphics_receiver::graphics_receiver_object(control.clone())
        .map_err(|source| plotting_error_with_source(NAME, source.to_string(), source))?
        .ok_or_else(|| failure(NAME, "control retired before callback"))?;
    let rooted_source =
        RootedValue::new(source_object).map_err(|source| source.into_runtime_error())?;
    let rooted_event = event_data(rooted_source.value(), changes, NAME)?;
    let value = token.resolve_in_context(runtime)?;
    let mut args = vec![rooted_source.value().clone(), rooted_event.value().clone()];
    let function = match value {
        Value::Cell(cell) => {
            args.extend(cell.data().iter().skip(1).cloned());
            cell.data()
                .first()
                .expect("callback cell was validated")
                .clone()
        }
        function => function,
    };
    work.check()?;
    crate::call_feval_async_with_outputs_in_context(runtime, function, &args, 0).await?;
    work.check()
}

pub(in super::super) async fn present_successor(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    receiver: &GraphicsReceiverRef,
    original: &GraphicsSceneLease,
) -> BuiltinResult<()> {
    present_selected_successor(runtime, work, receiver, original, None, false).await
}

pub(super) async fn present_successor_with_editor(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    receiver: &GraphicsReceiverRef,
    original: &GraphicsSceneLease,
    draft: Option<(&runmat_plot::plots::app_geometry::AppEditorReceipt, bool)>,
) -> BuiltinResult<()> {
    let editor = draft.and_then(|(receipt, eligible)| eligible.then_some(receipt));
    present_selected_successor(runtime, work, receiver, original, editor, draft.is_some()).await
}

#[cfg(any(test, feature = "app-ui"))]
pub(in super::super) async fn present_context_opening_successor(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    receiver: &GraphicsReceiverRef,
    original: &GraphicsSceneLease,
) -> BuiltinResult<()> {
    let scope = runtime.graphics_callback_mutation();
    let editor = scope.as_ref().and_then(|scope| scope.opening_editor());
    // A real change that retires focus must still present. The exact opening
    // anchor will refuse to mount on that new frame, without undoing the write.
    present_selected_successor(runtime, work, receiver, original, editor, false).await
}

async fn present_selected_successor(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    receiver: &GraphicsReceiverRef,
    original: &GraphicsSceneLease,
    editor: Option<&runmat_plot::plots::app_geometry::AppEditorReceipt>,
    require_focus: bool,
) -> BuiltinResult<()> {
    const NAME: &str = "app control";
    work.check()?;
    let scope = runtime
        .graphics_callback_mutation()
        .ok_or_else(|| failure(NAME, "control input no longer owns its scene"))?;
    if scope.committed_figure_retirement(receiver, original) {
        return Ok(());
    }
    let successor = scope
        .final_scene(receiver, original)
        .ok_or_else(|| failure(NAME, "control input no longer owns its scene"))?;
    if successor.shares_lease(original) {
        return Ok(());
    }
    let handle = FigureHandle::from(successor.figure());
    let scene = {
        let guard = registry();
        let state = guard
            .figures
            .get(&handle)
            .filter(|state| {
                state.scene_lease.shares_lease(&successor)
                    && state
                        .figure_receiver
                        .as_ref()
                        .is_some_and(|figure| figure.shares_lease(receiver))
            })
            .ok_or_else(|| failure(NAME, "control scene retired before presentation"))?;
        RuntimeGraphicsScene {
            receiver: receiver.clone(),
            snapshot: FigureSnapshotEntry {
                handle,
                revision: state.revision,
                scene_lease: successor,
                figure: state.figure.snapshot(),
            },
        }
    };
    let service = runtime
        .service_ports()
        .require_graphics_presentation(NAME)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
    let continuation = editor
        .and_then(|editor| service.prepare_app_editor_successor(runtime, editor, scene.scene()));
    present(runtime, service.as_ref(), &scene).await?;
    if require_focus && !continuation.is_some_and(|continuation| continuation.retained_focus()) {
        return Err(crate::build_runtime_error(
            "changing callback retired the editor's presented focus",
        )
        .with_identifier("RunMat:graphics:EditorFocusRetired")
        .build());
    }
    work.check()
}

fn event_data(source: &Value, change: Change, name: &'static str) -> BuiltinResult<RootedValue> {
    let (class, event) = match &change {
        Change::Input(runmat_value::GraphicsAppControlChoice::Key { released, key }) => {
            return key_event_data(source, *released, key);
        }
        // SizeChangedFcn and ResizeFcn receive an EventData with Source and
        // EventName 'SizeChanged'.
        Change::Input(runmat_value::GraphicsAppControlChoice::SizeChanged { .. }) => {
            let mut data =
                runmat_value::UnboundedObjectBuilder::with_property_capacity("event.EventData", 2);
            data.insert("Source".into(), source.clone());
            data.insert(
                "EventName".into(),
                Value::CharArray(runmat_value::CharArray::new_row("SizeChanged")),
            );
            return rooted_event(data);
        }
        Change::ClassicControl | Change::Input(_) => {
            return RootedValue::new(Value::Tensor(Tensor::zeros(vec![0, 0])))
                .map_err(|source| source.into_runtime_error());
        }
        Change::ClassicEditCommand => {
            return Err(failure(
                name,
                "classic edit Callback requires a selected command",
            ));
        }
        Change::ValueChanged { .. } => ("matlab.ui.eventdata.ValueChangedData", "ValueChanged"),
        Change::ValueChanging(_) => ("matlab.ui.eventdata.ValueChangingData", "ValueChanging"),
        Change::Push => ("matlab.ui.eventdata.ButtonPushedData", "ButtonPushed"),
        Change::Tab(_) => (
            "matlab.ui.eventdata.SelectionChangedData",
            "SelectionChanged",
        ),
    };
    let mut data = runmat_value::UnboundedObjectBuilder::with_property_capacity(
        class,
        match &change {
            Change::Push => 2,
            Change::ValueChanging(_) => 3,
            _ => 4,
        },
    );
    data.insert("Source".into(), source.clone());
    data.insert(
        "EventName".into(),
        Value::CharArray(runmat_value::CharArray::new_row(event)),
    );
    match change {
        Change::ClassicControl | Change::Input(_) => {
            unreachable!("classic controls use empty event data")
        }
        Change::ClassicEditCommand => unreachable!("classic edit has no admitted event payload"),
        Change::Push => rooted_event(data),
        Change::ValueChanging(value) => {
            let value = RootedValue::new(value).map_err(|source| source.into_runtime_error())?;
            data.insert("Value".into(), value.value().clone());
            rooted_event(data)
        }
        Change::ValueChanged { previous, value } => {
            let previous =
                RootedValue::new(previous).map_err(|source| source.into_runtime_error())?;
            let value = RootedValue::new(value).map_err(|source| source.into_runtime_error())?;
            data.insert("PreviousValue".into(), previous.value().clone());
            data.insert("Value".into(), value.value().clone());
            rooted_event(data)
        }
        Change::Tab(change) => {
            let old = RootedValue::new(tabs::tab_value(change.old.as_ref(), name)?)
                .map_err(|source| source.into_runtime_error())?;
            let new = RootedValue::new(tabs::tab_value(Some(&change.new), name)?)
                .map_err(|source| source.into_runtime_error())?;
            data.insert("OldValue".into(), old.value().clone());
            data.insert("NewValue".into(), new.value().clone());
            rooted_event(data)
        }
    }
}

/// KeyPressFcn and KeyReleaseFcn event data (R2026a UIControl KeyPressFcn:
/// Character, Modifier, Key, Source and EventName).
fn key_event_data(
    source: &Value,
    released: bool,
    key: &runmat_value::GraphicsAppControlKey,
) -> BuiltinResult<RootedValue> {
    let modifiers: Vec<Value> = [
        (key.shift, "shift"),
        (key.control, "control"),
        (key.alt, "alt"),
        (key.command, "command"),
    ]
    .into_iter()
    .filter(|(held, _)| *held)
    .map(|(_, name)| Value::CharArray(runmat_value::CharArray::new_row(name)))
    .collect();
    let count = modifiers.len();
    let modifier = runmat_value::CellArray::new(modifiers, 1, count)
        .map(Value::Cell)
        .map_err(|_| failure("app control", "cannot materialize key modifiers"))?;
    let character = key.character.map(String::from).unwrap_or_default();
    let mut data = runmat_value::UnboundedObjectBuilder::with_property_capacity(
        "matlab.ui.eventdata.KeyData",
        5,
    );
    data.insert(
        "Character".into(),
        Value::CharArray(runmat_value::CharArray::new_row(&character)),
    );
    data.insert("Modifier".into(), modifier);
    data.insert(
        "Key".into(),
        Value::CharArray(runmat_value::CharArray::new_row(key.key)),
    );
    data.insert("Source".into(), source.clone());
    data.insert(
        "EventName".into(),
        Value::CharArray(runmat_value::CharArray::new_row(if released {
            "KeyRelease"
        } else {
            "KeyPress"
        })),
    );
    rooted_event(data)
}

fn rooted_event(data: runmat_value::UnboundedObjectBuilder) -> BuiltinResult<RootedValue> {
    RootedValue::new(Value::Object(data.finish())).map_err(|source| source.into_runtime_error())
}
