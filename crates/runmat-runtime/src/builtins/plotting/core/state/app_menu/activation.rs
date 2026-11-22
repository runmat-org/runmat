//! Resolve a selected presented menu action to its exact callback claim.

use super::*;
use crate::context::{GraphicsCallbackIngress, GraphicsCallbackKind, GraphicsCallbackRolePayload};
use runmat_value::ContextInteractionCoordinates;
#[cfg(any(test, feature = "menu-qualification"))]
use crate::context::{
    GraphicsCallbackResult, GraphicsSelectedBoundCallbackResponder, RuntimeGraphicsCallbackQueue,
    SessionSourceEvaluation,
};
#[cfg(any(test, feature = "menu-qualification"))]
use crate::execution::RootedValue;
#[cfg(any(test, feature = "menu-qualification"))]
use std::rc::Rc;

const NAME: &str = "MenuSelectedFcn";
#[cfg(any(test, feature = "menu-qualification"))]
const OPENING_NAME: &str = "ContextMenuOpeningFcn";
#[cfg(any(test, feature = "menu-qualification"))]
const MAX_COMMAND_BYTES: usize = 4096;

pub(super) struct MenuCallback {
    #[cfg(any(test, feature = "menu-qualification"))]
    pub(super) token: callbacks::PlotCallableToken,
    pub(super) ingress: GraphicsCallbackIngress,
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    command_source: bool,
}

impl MenuCallback {
    pub(super) fn accepts_context_hit(
        &self,
        figure_kind: FigureKind,
        target: Option<&GraphicsReceiverRef>,
    ) -> bool {
        self.command_source || figure_kind == FigureKind::Plot || is_ordinary_graphics_target(target)
    }

    pub(super) fn accepts_opening_hit(
        &self,
        state: &FigureState,
        target: &GraphicsReceiverRef,
        interaction: Option<ContextInteractionCoordinates>,
    ) -> bool {
        self.accepts_context_hit(state.figure.kind(), Some(target))
            || label_opening_coordinates(state, target, interaction).is_some()
    }
}

impl Drop for MenuCallback {
    fn drop(&mut self) {
        // Parent/Figure retirement need not occur on this callback's Runtime.
        self.ingress.revoke();
    }
}

#[cfg(test)]
pub(in super::super) async fn set_on_select(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    value: &Value,
) -> BuiltinResult<()> {
    test_set_callback(runtime, selection, value, NAME).await
}

#[cfg(test)]
pub(in super::super) async fn set_on_opening(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    value: &Value,
) -> BuiltinResult<()> {
    test_set_callback(runtime, selection, value, OPENING_NAME).await
}

#[cfg(test)]
async fn test_set_callback(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    value: &Value,
    name: &'static str,
) -> BuiltinResult<()> {
    let args = [Value::from(name), value.clone()];
    super::construction::set(
        Some(runtime),
        selection,
        crate::call::FunctionArgumentView::from_slice(&args),
        name,
    )
    .await
}

#[cfg(any(test, feature = "menu-qualification"))]
pub(super) fn callback_property(role: Role) -> (&'static str, GraphicsCallbackKind) {
    match role {
        Role::Item => (NAME, GraphicsCallbackKind::MenuSelected),
        Role::Context => (OPENING_NAME, GraphicsCallbackKind::ContextMenuOpening),
    }
}

#[cfg(any(test, feature = "menu-qualification"))]
pub(super) struct PreparedAction {
    queue: RuntimeGraphicsCallbackQueue,
    selected: RuntimeContext,
    role: GraphicsCallbackKind,
    token: callbacks::PlotCallableToken,
    responder: Rc<GraphicsSelectedBoundCallbackResponder>,
    command_source: bool,
}

#[cfg(any(test, feature = "menu-qualification"))]
impl PreparedAction {
    pub(super) fn install<T>(
        self,
        receiver: &GraphicsReceiverRef,
        publish: impl FnOnce(MenuCallback) -> BuiltinResult<T>,
    ) -> BuiltinResult<T> {
        let Self {
            queue,
            selected,
            role,
            token,
            responder,
            command_source,
        } = self;
        queue.replace_selected_property_transaction(
            selected,
            receiver.clone(),
            role,
            responder,
            |ingress| {
                publish(MenuCallback {
                    token,
                    ingress,
                    command_source,
                })
            },
        )
    }

    pub(super) fn install_unreturned(
        self,
        runtime: &RuntimeContext,
        work: &CoordinateWork<'_>,
        selection: &GraphicsPropertySelection,
        menu_role: Role,
    ) -> BuiltinResult<()> {
        let (name, _) = callback_property(menu_role);
        let old = self.install(selection.receiver(), |callback| {
            let mut guard = registry();
            work.check()?;
            let state = owned_figure(&guard, runtime, selection, name)?;
            if !state
                .app_menus
                .entry(selection.receiver())
                .is_some_and(|entry| entry.role == menu_role && entry.callback.is_none())
            {
                return Err(error(
                    name,
                    "the unreturned Menu changed before callback installation",
                ));
            }
            let state = guard
                .figures
                .get_mut(&selection.figure_handle())
                .expect("validated Figure");
            // The unreturned scene's pending bars already encode eligibility.
            // Installing the claim must not replace that admitted snapshot.
            state.app_menus.bump_edit_generation();
            Ok(replace_slot(state, selection.receiver(), Some(callback)))
        })?;
        debug_assert!(old.is_none());
        Ok(())
    }
}

#[cfg(any(test, feature = "menu-qualification"))]
pub(super) fn prepare_callback(
    runtime: &RuntimeContext,
    value: &Value,
    menu_role: Role,
) -> BuiltinResult<Option<PreparedAction>> {
    let (name, role) = callback_property(menu_role);
    if !body_present(value, name)? {
        return Ok(None);
    }
    let queue = runtime
        .service_ports()
        .graphics_callback_queue()
        .and_then(|queue| queue.upgrade())
        .ok_or_else(|| error(name, "selected graphics callback queue is unavailable"))?;
    let token = callbacks::retain_behavior_in_context(Some(runtime), value.clone(), name)?;
    let selected = token
        .prepare_behavior(runtime)?
        .ok_or_else(|| error(name, "menu callback has no selected execution owner"))?;
    let ports = selected
        .service_ports()
        .clone()
        .with_selected_foreground_graphics(runtime.service_ports());
    let selected = selected.with_service_ports(ports);
    let source = token
        .source_text(&selected)
        .map(|text| {
            SessionSourceEvaluation::prepare(
                &selected,
                Arc::from(text),
                Arc::from(match menu_role {
                    Role::Item => "<menu callback>",
                    Role::Context => "<context menu opening callback>",
                }),
                0,
            )
        })
        .transpose()?;
    let command_source = source.is_some();
    let callable = token.clone();
    let responder: Rc<GraphicsSelectedBoundCallbackResponder> =
        Rc::new(move |runtime, event, payload| {
            let source = source.clone();
            let callable = callable.clone();
            Box::pin(async move {
                let menu = match &payload {
                    GraphicsCallbackRolePayload::MenuBarSelection { menu, .. } => menu,
                    GraphicsCallbackRolePayload::ContextMenuSelection { menu, .. } => menu,
                    GraphicsCallbackRolePayload::ContextMenuOpening { context, .. } => context,
                    _ => return Err(error(name, "expected exact presented menu input")),
                };
                if !super::super::callback_payload_valid(menu, event.kind, &payload) {
                    return Err(error(name, "selected menu input is no longer current"));
                }
                let work = CoordinateWork::admit(Some(&runtime), name)?;
                if let Some(source) = source {
                    source.evaluate(runtime.clone()).await?;
                } else if let Some((target, coordinates)) = label_opening_hit(&payload) {
                    invoke_callable_with_event(
                        &runtime,
                        &work,
                        menu,
                        &callable,
                        Some((target, coordinates)),
                        name,
                    )
                    .await?;
                } else if matches!(
                    &payload,
                    GraphicsCallbackRolePayload::MenuBarSelection { .. }
                ) || ordinary_context_source(&payload) {
                    invoke_callable(&runtime, &work, menu, &callable, name).await?;
                } else {
                    return Err(error(name, "context callback event data is unavailable"));
                }
                if event.kind == GraphicsCallbackKind::ContextMenuOpening {
                    let (figure, scene) = payload.figure_and_scene();
                    // A callback may choose the actual visible rows. Require
                    // its selected successor before publishing that popup.
                    super::super::app_control::present_context_opening_successor(
                        &runtime, &work, figure, scene,
                    ).await?;
                }
                work.check()?;
                Ok(GraphicsCallbackResult::Completed)
            })
        });
    Ok(Some(PreparedAction {
        queue,
        selected,
        role,
        token,
        responder,
        command_source,
    }))
}

fn context_target(payload: &GraphicsCallbackRolePayload) -> Option<&GraphicsReceiverRef> {
    match payload {
        GraphicsCallbackRolePayload::ContextMenuOpening { target, .. } => Some(target),
        GraphicsCallbackRolePayload::ContextMenuSelection { target, .. } => target.as_ref(),
        _ => None,
    }
}

fn label_opening_coordinates(
    state: &FigureState,
    target: &GraphicsReceiverRef,
    interaction: Option<ContextInteractionCoordinates>,
) -> Option<ContextInteractionCoordinates> {
    let GraphicsReceiverKind::AppControl { figure, slot } = target.kind() else {
        return None;
    };
    let point = interaction?;
    let entry = state.app_controls.get(&slot)?;
    (figure == state.scene_lease.figure()
        && state.figure.kind() == FigureKind::Ui
        && entry.class == runmat_types::standard::UI_LABEL
        && entry.receiver.shares_lease(target)
        && point.table.is_none()
        && point
            .location
            .into_iter()
            .chain(point.screen_location)
            .all(f64::is_finite))
    .then_some(point)
}

#[cfg(any(test, feature = "menu-qualification"))]
fn label_opening_hit(
    payload: &GraphicsCallbackRolePayload,
) -> Option<(&GraphicsReceiverRef, ContextInteractionCoordinates)> {
    let GraphicsCallbackRolePayload::ContextMenuOpening {
        figure,
        target,
        interaction,
        ..
    } = payload
    else {
        return None;
    };
    let GraphicsReceiverKind::Figure { figure: number } = figure.kind() else {
        return None;
    };
    let guard = registry();
    let state = guard.figures.get(&FigureHandle::from(number))?;
    if !state.figure_receiver.as_ref()?.shares_lease(figure) {
        return None;
    }
    Some((target, label_opening_coordinates(state, target, *interaction)?))
}

fn is_ordinary_graphics_target(target: Option<&GraphicsReceiverRef>) -> bool {
    target.is_some_and(|target| {
        matches!(
            target.kind(),
            GraphicsReceiverKind::Axes { .. } | GraphicsReceiverKind::PlotChild { .. }
        )
    })
}

#[cfg(any(test, feature = "menu-qualification"))]
fn ordinary_context_source(payload: &GraphicsCallbackRolePayload) -> bool {
    if is_ordinary_graphics_target(context_target(payload)) {
        return true;
    }
    let (figure, _) = payload.figure_and_scene();
    let GraphicsReceiverKind::Figure { figure: number } = figure.kind() else {
        return false;
    };
    registry()
        .figures
        .get(&FigureHandle::from(number))
        .is_some_and(|state| {
            state.figure.kind() == FigureKind::Plot
                && state
                    .figure_receiver
                    .as_ref()
                    .is_some_and(|issued| issued.shares_lease(figure))
        })
}

#[cfg(any(test, feature = "menu-qualification"))]
pub(super) async fn invoke_callable(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    menu: &GraphicsReceiverRef,
    callable: &callbacks::PlotCallableToken,
    name: &'static str,
) -> BuiltinResult<()> {
    invoke_callable_with_event(runtime, work, menu, callable, None, name).await
}

#[cfg(any(test, feature = "menu-qualification"))]
async fn invoke_callable_with_event(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    menu: &GraphicsReceiverRef,
    callable: &callbacks::PlotCallableToken,
    label_hit: Option<(&GraphicsReceiverRef, ContextInteractionCoordinates)>,
    name: &'static str,
) -> BuiltinResult<()> {
    let source = graphics_receiver::graphics_receiver_object(menu.clone())
        .map_err(|cause| plotting_error_with_source(name, cause.to_string(), cause))?
        .ok_or_else(|| error(name, "menu retired before callback"))?;
    let source = RootedValue::in_context(source, runtime)?;
    let event = label_hit
        .map(|(target, coordinates)| {
            label_opening_event(runtime, source.value(), target, coordinates, name)
        })
        .transpose()?;
    // Menu-bar selection and ordinary context callbacks have no typed UI event.
    let event_value = if let Some(event) = &event {
        event.value().clone()
    } else {
        Value::Tensor(
            Tensor::new(Vec::new(), vec![0, 0])
                .map_err(|cause| super::super::super::plotting_error(name, cause))?,
        )
    };
    let mut args = vec![source.value().clone(), event_value];
    let function = match callable.resolve_in_context(runtime)? {
        Value::Cell(cell) => {
            let (function, extras) = cell
                .data()
                .split_first()
                .filter(|(function, _)| function.is_function_handle())
                .ok_or_else(|| error(name, "callback cell no longer has a function handle"))?;
            args.extend_from_slice(extras);
            function.clone()
        }
        function if function.is_function_handle() => function,
        _ => return Err(error(name, "menu callback is not a function handle")),
    };
    work.check()?;
    crate::call_feval_sequence_async_with_outputs_in_context(runtime, function, &args, 0).await?;
    Ok(())
}

#[cfg(any(test, feature = "menu-qualification"))]
fn label_opening_event(
    runtime: &RuntimeContext,
    source: &Value,
    target: &GraphicsReceiverRef,
    coordinates: ContextInteractionCoordinates,
    name: &'static str,
) -> BuiltinResult<RootedValue> {
    let context_object = graphics_receiver::graphics_receiver_object(target.clone())
        .map_err(|cause| plotting_error_with_source(name, cause.to_string(), cause))?
        .ok_or_else(|| error(name, "the selected Label retired before opening"))?;
    let context_object = RootedValue::in_context(context_object, runtime)?;
    let point = |point: [f64; 2]| {
        Tensor::new(point.to_vec(), vec![1, 2])
            .map(Value::Tensor)
            .map_err(|cause| super::super::super::plotting_error(name, cause))
    };
    let mut interaction = runmat_value::UnboundedStructValueBuilder::new();
    interaction.insert("Location", point(coordinates.location)?);
    interaction.insert("ScreenLocation", point(coordinates.screen_location)?);
    let mut event = runmat_value::UnboundedObjectBuilder::with_property_capacity(
        "matlab.ui.eventdata.ContextMenuOpeningData",
        4,
    );
    event.insert("Source".into(), source.clone());
    event.insert(
        "EventName".into(),
        Value::CharArray(runmat_value::CharArray::new_row("ContextMenuOpening")),
    );
    event.insert("ContextObject".into(), context_object.value().clone());
    event.insert(
        "InteractionInformation".into(),
        Value::Struct(interaction.finish()),
    );
    RootedValue::in_context(Value::Object(event.finish()), runtime)
}

#[cfg(any(test, feature = "menu-qualification"))]
fn replace_slot(
    state: &mut FigureState,
    receiver: &GraphicsReceiverRef,
    value: Option<MenuCallback>,
) -> Option<MenuCallback> {
    let entry = state
        .app_menus
        .entries
        .iter_mut()
        .find(|entry| entry.receiver.shares_lease(receiver))
        .expect("selected Menu item");
    std::mem::replace(&mut entry.callback, value)
}

#[cfg(any(test, feature = "menu-qualification"))]
pub(super) fn body_present(value: &Value, name: &'static str) -> BuiltinResult<bool> {
    let invalid = || {
        error(
            name,
            "expected a function handle, callback cell or bounded command text",
        )
    };
    match value {
        Value::Tensor(value) if value.is_empty() => Ok(false),
        Value::Cell(cell) if cell.validate_layout().is_ok() => {
            if cell.data().is_empty() {
                Ok(false)
            } else if cell.data().len() <= 64 && cell.data()[0].is_function_handle() {
                Ok(true)
            } else {
                Err(invalid())
            }
        }
        Value::String(value) => value
            .as_str()
            .filter(|text| text.len() <= MAX_COMMAND_BYTES)
            .map(|text| !text.trim().is_empty())
            .ok_or_else(invalid),
        Value::CharArray(value)
            if matches!(value.shape(), [1, _] | [0, 0])
                && value.data().len() <= MAX_COMMAND_BYTES
                && value.validate_layout().is_ok() =>
        {
            if value.data().is_empty() {
                return Ok(false);
            }
            value
                .try_row_string()
                .ok()
                .flatten()
                .filter(|text| text.len() <= MAX_COMMAND_BYTES)
                .map(|text| !text.trim().is_empty())
                .ok_or_else(invalid)
        }
        _ if value.is_function_handle() => Ok(true),
        _ => Err(invalid()),
    }
}

/// Source-only fixture: production ingress requires a real renderer gesture.
#[cfg(test)]
pub(in super::super) fn capture_bar_selection(
    runtime: &RuntimeContext,
    menu: &GraphicsPropertySelection,
) -> BuiltinResult<Option<(GraphicsCallbackIngress, GraphicsCallbackRolePayload)>> {
    let work = CoordinateWork::admit(Some(runtime), NAME)?;
    let guard = registry();
    let state = owned_figure(&guard, runtime, menu, NAME)?;
    let tree = &state.app_menus;
    let menu_tree = state
        .figure
        .app_menu_bar()
        .map(|bar| bar.revision())
        .ok_or_else(|| error(NAME, "no live menu tree"))?;
    let entry = tree
        .entry(menu.receiver())
        .ok_or_else(|| error(NAME, "expected a live Menu item"))?;
    if !menu_bar_matches(
        state,
        menu.figure_receiver(),
        menu_tree,
        menu.receiver(),
        true,
    ) {
        return Err(error(NAME, "menu is unavailable to the selected menu bar"));
    }
    work.check()?;
    let Some(action) = &entry.callback else {
        return Ok(None);
    };
    Ok(Some((
        action.ingress.clone(),
        GraphicsCallbackRolePayload::MenuBarSelection {
            figure: menu.figure_receiver().clone(),
            scene: menu.scene_lease().clone(),
            menu_tree: menu_tree.clone(),
            menu: menu.receiver().clone(),
        },
    )))
}

#[cfg(test)]
pub(in super::super) fn capture_context_selection(
    runtime: &RuntimeContext,
    target: &GraphicsPropertySelection,
    context: &GraphicsReceiverRef,
    menu: &GraphicsReceiverRef,
) -> BuiltinResult<(GraphicsCallbackIngress, GraphicsCallbackRolePayload)> {
    capture_context_item(runtime, target, context, menu, false)
}

#[cfg(test)]
pub(in super::super) fn capture_context_item(
    runtime: &RuntimeContext,
    target: &GraphicsPropertySelection,
    context: &GraphicsReceiverRef,
    menu: &GraphicsReceiverRef,
    branch_opened: bool,
) -> BuiltinResult<(GraphicsCallbackIngress, GraphicsCallbackRolePayload)> {
    let guard = registry();
    let state = owned_figure(&guard, runtime, target, NAME)?;
    if !super::context_selection_matches(&guard.plot_children, state, target.receiver(), context, menu, branch_opened, true) {
        return Err(error(NAME, "expected the attached context item and its presented role"));
    }
    let action = state
        .app_menus
        .entry(menu)
        .and_then(|entry| entry.callback.as_ref())
        .ok_or_else(|| error(NAME, "expected a selected context callback"))?;
    if !action.accepts_context_hit(state.figure.kind(), Some(target.receiver())) {
        return Err(error(NAME, "context callback event data is unavailable"));
    }
    Ok((
        action.ingress.clone(),
        GraphicsCallbackRolePayload::ContextMenuSelection {
            figure: target.figure_receiver().clone(),
            scene: target.scene_lease().clone(),
            target: Some(target.receiver().clone()),
            context: context.clone(),
            menu: menu.clone(),
            interaction: None,
            branch_opened,
        },
    ))
}

#[cfg(test)]
pub(in super::super) fn capture_context_opening(
    runtime: &RuntimeContext,
    target: &GraphicsPropertySelection,
    context: &GraphicsReceiverRef,
) -> BuiltinResult<(GraphicsCallbackIngress, GraphicsCallbackRolePayload)> {
    capture_context_opening_at(runtime, target, context, None)
}

#[cfg(test)]
pub(in super::super) fn capture_context_opening_at(
    runtime: &RuntimeContext,
    target: &GraphicsPropertySelection,
    context: &GraphicsReceiverRef,
    interaction: Option<ContextInteractionCoordinates>,
) -> BuiltinResult<(GraphicsCallbackIngress, GraphicsCallbackRolePayload)> {
    let guard = registry();
    let state = owned_figure(&guard, runtime, target, OPENING_NAME)?;
    if !super::opening_attachment_matches(&guard.plot_children, state, target.receiver(), context, true) {
        return Err(error(
            OPENING_NAME,
            "expected the live attached context menu",
        ));
    }
    let action = state
        .app_menus
        .entry(context)
        .and_then(|entry| entry.callback.as_ref())
        .ok_or_else(|| error(OPENING_NAME, "expected a context opening callback"))?;
    if !action.accepts_opening_hit(state, target.receiver(), interaction) {
        return Err(error(OPENING_NAME, "context callback event data is unavailable"));
    }
    Ok((
        action.ingress.clone(),
        GraphicsCallbackRolePayload::ContextMenuOpening {
            figure: target.figure_receiver().clone(),
            scene: target.scene_lease().clone(),
            target: target.receiver().clone(),
            context: context.clone(),
            interaction,
        },
    ))
}

#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
pub(crate) fn select_presented_action(
    gesture: &runmat_plot::plots::app_geometry::AppSurfaceGesture,
) -> BuiltinResult<
    Option<(
        GraphicsCallbackIngress,
        crate::context::GraphicsCallbackHostEvent,
        GraphicsCallbackRolePayload,
    )>,
> {
    let figure = gesture.figure();
    let scene = gesture.scene();
    let GraphicsReceiverKind::Figure { figure: number } = figure.kind() else {
        return Err(error(NAME, "expected the presented Figure"));
    };
    let guard = registry();
    let state = guard
        .figures
        .get(&FigureHandle::from(number))
        .filter(|state| {
            state
                .figure_receiver
                .as_ref()
                .is_some_and(|current| current.shares_lease(figure))
                && state.scene_lease.shares_lease(scene)
                && state.figure.visible
                && gesture.is_live()
        })
        .ok_or_else(|| error(NAME, "menu presentation has retired"))?;
    let slot = gesture.slot();
    let branch_opened = gesture.context_branch_opened();
    let entry = state
        .app_menus
        .entries
        .iter()
        .find(|entry| entry.slot == slot)
        .ok_or_else(|| error(NAME, "selected menu item is unavailable"))?;
    let payload = if let Some(attachment) = gesture.context_attachment() {
        if !super::context_selection_matches(
            &guard.plot_children,
            state,
            &attachment.target,
            &attachment.menu,
            &entry.receiver,
            branch_opened,
            true,
        ) {
            return Err(error(NAME, "context menu selection is no longer current"));
        }
        GraphicsCallbackRolePayload::ContextMenuSelection {
            figure: figure.clone(),
            scene: scene.clone(),
            target: Some(attachment.target.clone()),
            context: attachment.menu.clone(),
            menu: entry.receiver.clone(),
            interaction: gesture.context_interaction(),
            branch_opened,
        }
    } else if let Some(context) = gesture.programmatic_context() {
        if !super::programmatic_context_selection_matches(state, context, &entry.receiver, branch_opened, true) {
            return Err(error(
                NAME,
                "programmatically opened menu is no longer current",
            ));
        }
        GraphicsCallbackRolePayload::ContextMenuSelection {
            figure: figure.clone(),
            scene: scene.clone(),
            target: None,
            context: context.clone(),
            menu: entry.receiver.clone(),
            interaction: None,
            branch_opened,
        }
    } else {
        let revision = gesture
            .menu_revision()
            .ok_or_else(|| error(NAME, "expected menu presentation"))?;
        let bar = state
            .figure
            .app_menu_bar()
            .filter(|bar| bar.revision().shares_lease(revision))
            .ok_or_else(|| error(NAME, "menu hierarchy has changed"))?;
        if !menu_bar_matches(state, figure, revision, &entry.receiver, true) {
            return Err(error(NAME, "selected menu item is unavailable"));
        }
        let child_items = bar
            .items()
            .iter()
            .filter(|item| item.parent_slot == Some(slot));
        if gesture
            .menu_mnemonic()
            .is_some_and(|key| !bar.admits_mnemonic(slot, key))
        {
            return Err(error(
                NAME,
                "selected menu mnemonic no longer belongs to its item",
            ));
        }
        let valid_kind = if let Some(key) = gesture.menu_accelerator() {
            bar.active_accelerator(key) == Some(slot)
        } else if gesture.menu_branch_opened() {
            child_items.clone().any(|item| item.visible)
        } else {
            child_items.clone().next().is_none()
        };
        if !valid_kind {
            return Err(error(
                NAME,
                "selected menu item changed its presentation role",
            ));
        }
        GraphicsCallbackRolePayload::MenuBarSelection {
            figure: figure.clone(),
            scene: scene.clone(),
            menu_tree: revision.clone(),
            menu: entry.receiver.clone(),
        }
    };
    let Some(action) = &entry.callback else {
        return Ok(None);
    };
    if (gesture.context_attachment().is_some() || gesture.programmatic_context().is_some())
        && !action.accepts_context_hit(state.figure.kind(), context_target(&payload))
    {
        // Language event objects for callback handles and cells must come
        // from the qualified context event contract, never from bar input.
        return Err(error(NAME, "context callback event data is unavailable"));
    }
    Ok(Some((
        action.ingress.clone(),
        crate::context::GraphicsCallbackHostEvent {
            figure: number,
            kind: GraphicsCallbackKind::MenuSelected,
            position: None,
        },
        payload,
    )))
}
