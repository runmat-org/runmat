//! Exact app controls on the existing selected Figure and presentation owner.

use super::*;
use crate::builtins::plotting::coordinate_admission::CoordinateWork;
use crate::context::{
    GraphicsCallbackIngress, GraphicsCallbackKind, GraphicsSelectedBoundCallbackResponder,
};
use crate::context::{
    RuntimeContext, RuntimeContextLocalId, RuntimeGraphicsPresentationService,
    RuntimeGraphicsScene, RuntimeGraphicsSceneProposal,
};
use crate::execution::RootedValue;
use runmat_plot::plots::app_control::{AppControlFrame, AppControlKind, AppTextAlignment};
use runmat_value::Value;

pub(super) struct Entry {
    pub(super) receiver: GraphicsReceiverRef,
    pub(super) owner: RuntimeContextLocalId,
    pub(super) app_data: AppData,
}

pub(super) fn class(kind: AppControlKind) -> runmat_types::StaticClassIdentity {
    use runmat_types::standard::*;
    match kind {
        AppControlKind::Label => UI_LABEL,
        AppControlKind::PushButton => UI_PUSH_BUTTON,
        AppControlKind::StateButton { .. } => UI_STATE_BUTTON,
    }
}

fn button_role(kind: AppControlKind) -> Option<GraphicsCallbackKind> {
    match kind {
        AppControlKind::Label => None,
        AppControlKind::PushButton => Some(GraphicsCallbackKind::AppButtonPushed),
        AppControlKind::StateButton { .. } => Some(GraphicsCallbackKind::AppButtonValueChanged),
    }
}

pub(super) fn button_matches(
    state: &FigureState,
    parent: u32,
    control: &GraphicsReceiverRef,
    role: GraphicsCallbackKind,
    activating: bool,
) -> bool {
    let GraphicsReceiverKind::AppControl { figure, slot } = control.kind() else {
        return false;
    };
    figure == parent
        && state
            .app_controls
            .get(&slot)
            .is_some_and(|entry| entry.receiver.shares_lease(control))
        && state.figure.app_control_frames().iter().any(|frame| {
            frame.slot == slot
                && button_role(frame.kind) == Some(role)
                && (!activating || (frame.visible && frame.enabled))
        })
}

pub(crate) fn owns_button(
    runtime: &RuntimeContext,
    control: &GraphicsReceiverRef,
    role: GraphicsCallbackKind,
) -> bool {
    let GraphicsReceiverKind::AppControl { figure, slot } = control.kind() else {
        return false;
    };
    let guard = registry();
    guard
        .figures
        .get(&FigureHandle::from(figure))
        .is_some_and(|state| {
            state
                .app_controls
                .get(&slot)
                .is_some_and(|entry| entry.owner == runtime.local_identity())
                && button_matches(state, figure, control, role, false)
        })
}

/// Bind each button's responder through the selected session's existing queue.
/// The ingress is inert without a live, exact scene and child payload. Trusted
/// adapters own state updates and MATLAB callback argument construction.
pub fn attach_button_response(
    runtime: &RuntimeContext,
    value: &Value,
    responder: std::rc::Rc<GraphicsSelectedBoundCallbackResponder>,
) -> BuiltinResult<GraphicsCallbackIngress> {
    const NAME: &str = "app button";
    let selection = super::super::properties::select_graphics_property(value, NAME)?
        .ok_or_else(|| failure(NAME, "requires an exact live button"))?;
    let role = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|error| map_figure_error(NAME, error))?;
        let slot = owned_slot(runtime, &selection, state, NAME)?;
        state
            .figure
            .app_control_frames()
            .iter()
            .find(|frame| frame.slot == slot)
            .and_then(|frame| button_role(frame.kind))
            .ok_or_else(|| failure(NAME, "labels do not accept button gestures"))?
    };
    let queue = runtime
        .service_ports()
        .graphics_callback_queue()
        .and_then(|queue| queue.upgrade())
        .ok_or_else(|| failure(NAME, "selected graphics callback queue is unavailable"))?;
    queue.replace_selected_graphics_bound_property_response(
        runtime.clone(),
        selection.receiver().clone(),
        role,
        responder,
    )
}

/// Trusted entry for a prepared frame. Language call forms are admitted by
/// their own parser before using this path.
pub async fn create(
    runtime: &RuntimeContext,
    parent: &Value,
    mut frame: AppControlFrame,
) -> BuiltinResult<RootedValue> {
    const NAME: &str = "app control";
    let work = CoordinateWork::admit(Some(runtime), NAME)?;
    let parent = super::super::properties::select_graphics_property(parent, NAME)?
        .ok_or_else(|| failure(NAME, "requires an exact live app parent"))?;
    let parent = SelectedAppFigure::capture(parent, NAME)?;
    let figure = parent.selection().figure_handle();
    let source = parent.figure();
    let mut frames = source.app_control_frames().to_vec();
    let slot = (0..runmat_plot::plots::app_control::MAX_APP_CONTROLS_PER_FIGURE as u32)
        .find(|slot| !frames.iter().any(|frame| frame.slot == *slot))
        .ok_or_else(|| failure(NAME, "control limit reached"))?;
    frame.slot = slot;
    if !frame.is_valid() {
        return Err(failure(
            NAME,
            "control properties are outside the admitted bounds",
        ));
    }
    let identity = class(frame.kind);
    frames.push(frame);
    let (service, candidate) = admit(runtime, &work, parent.selection(), source, frames, NAME)?;
    let receiver = issue_graphics_receiver(GraphicsReceiverKind::AppControl {
        figure: figure.as_u32(),
        slot,
    })
    .map_err(|source| map_figure_error(NAME, source.into()))?;
    let rooted = {
        let _enter = runtime.enter();
        let object = graphics_receiver::materialize_receiver_object(identity, receiver.clone())
            .map_err(|source| plotting_error_with_source(NAME, source.to_string(), source))?;
        RootedValue::new(object).map_err(|source| source.into_runtime_error())?
    };
    work.check()?;
    let scene = {
        let mut guard = registry();
        let selected = parent.into_current(&guard, NAME)?;
        let state = get_state_mut(&mut guard, figure);
        state.app_controls.insert(
            slot,
            Entry {
                receiver: receiver.clone(),
                owner: runtime.local_identity(),
                app_data: AppData::default(),
            },
        );
        publish(state, candidate, figure, selected.figure_receiver())
    };
    let mut cleanup = UnreturnedControl {
        runtime,
        receiver: Some(receiver),
        parent: scene.receiver.clone(),
    };
    present(runtime, service.as_ref(), &scene).await?;
    work.check()?;
    if !cleanup
        .receiver
        .as_ref()
        .is_some_and(graphics_receiver_valid)
    {
        return Err(failure(NAME, "control retired while presenting"));
    }
    let _ = cleanup.receiver.take();
    notify_current(&scene);
    Ok(rooted)
}

pub(crate) fn read(
    runtime: Option<&RuntimeContext>,
    selection: &GraphicsPropertySelection,
    name: Option<&str>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    let runtime = runtime.ok_or_else(|| failure(builtin, "requires the original runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), builtin)?;
    let frame = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|error| map_figure_error(builtin, error))?;
        let slot = owned_slot(runtime, selection, state, builtin)?;
        state
            .figure
            .app_control_frames()
            .iter()
            .find(|frame| frame.slot == slot)
            .ok_or_else(|| failure(builtin, "control retired"))?
            .clone()
    };
    let name = name.ok_or_else(|| failure(builtin, "select one control property"))?;
    let value = match name.to_ascii_lowercase().as_str() {
        "text" => Value::string(frame.text),
        "position" | "outerposition" => Value::Tensor(
            Tensor::new(frame.position.to_vec(), vec![1, 4])
                .map_err(|_| failure(builtin, "control position cannot be materialized"))?,
        ),
        "fontsize" => Value::Num(f64::from(frame.points)),
        "fontcolor" => color(frame.font_color, builtin)?,
        "backgroundcolor" => color(frame.background_color, builtin)?,
        "visible" => Value::Bool(frame.visible),
        "enable" if !matches!(frame.kind, AppControlKind::Label) => Value::Bool(frame.enabled),
        "wordwrap" => Value::Bool(frame.wrap),
        "horizontalalignment" => Value::from(match frame.alignment {
            AppTextAlignment::Left => "left",
            AppTextAlignment::Center => "center",
            AppTextAlignment::Right => "right",
        }),
        "value" => match frame.kind {
            AppControlKind::StateButton { value } => Value::Bool(value),
            _ => return Err(failure(builtin, "this control has no Value property")),
        },
        _ => return Err(failure(builtin, "unsupported control property")),
    };
    work.check()?;
    selection
        .ensure_current()
        .map_err(|error| map_figure_error(builtin, error))?;
    Ok(value)
}

pub(crate) async fn try_delete(
    runtime: Option<&RuntimeContext>,
    value: &Value,
) -> BuiltinResult<bool> {
    const NAME: &str = "delete";
    let Value::HandleObject(handle) = value else {
        return Ok(false);
    };
    let is_control = runmat_gc::gc_with_value(&handle.target, |value| {
        matches!(value, Value::Object(object) if object.graphics_receiver().is_some_and(|receiver|
            matches!(receiver.kind(), GraphicsReceiverKind::AppControl { .. })))
    })
    .unwrap_or(false);
    if !is_control {
        return Ok(false);
    }
    let selection = super::super::properties::select_graphics_property(value, NAME)?
        .ok_or_else(|| failure(NAME, "control retired"))?;
    let runtime = runtime.ok_or_else(|| failure(NAME, "requires the original runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), NAME)?;
    let (source, slot) = {
        let registry = registry();
        let state = selection
            .validate(&registry)
            .map_err(|error| map_figure_error(NAME, error))?;
        (
            state.figure.snapshot(),
            owned_slot(runtime, &selection, state, NAME)?,
        )
    };
    let frames = source
        .app_control_frames()
        .iter()
        .filter(|frame| frame.slot != slot)
        .cloned()
        .collect();
    let (service, candidate) = admit(runtime, &work, &selection, &source, frames, NAME)?;
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    let (retired, scene) = {
        let mut guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|error| map_figure_error(NAME, error))?;
        if !FigureOwner::ptr_eq(&state.figure.snapshot(), &source) {
            return Err(failure(NAME, "app figure changed during removal"));
        }
        owned_slot(runtime, &selection, state, NAME)?;
        let figure = selection.figure_handle();
        let state = get_state_mut(&mut guard, figure);
        let removed = state.app_controls.remove(&slot);
        (
            removed,
            publish(state, candidate, figure, selection.figure_receiver()),
        )
    };
    retirement.arm();
    drop(retired);
    drop(retirement);
    if let Some(queue) = runtime
        .service_ports()
        .graphics_callback_queue()
        .and_then(|queue| queue.upgrade())
    {
        for role in [
            GraphicsCallbackKind::AppButtonPushed,
            GraphicsCallbackKind::AppButtonValueChanged,
        ] {
            queue.clear_graphics_property_response(selection.receiver(), role);
        }
    }
    let mut correction = RepaintOnDrop {
        runtime,
        parent: Some(scene.receiver.clone()),
    };
    present(runtime, service.as_ref(), &scene).await?;
    let _ = correction.parent.take();
    notify_current(&scene);
    Ok(true)
}

fn owned_slot(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    state: &FigureState,
    name: &'static str,
) -> BuiltinResult<u32> {
    let GraphicsReceiverKind::AppControl { slot, .. } = selection.receiver().kind() else {
        return Err(failure(name, "requires an app control"));
    };
    if !state
        .app_controls
        .get(&slot)
        .is_some_and(|entry| entry.owner == runtime.local_identity())
    {
        return Err(failure(name, "control belongs to another runtime"));
    }
    Ok(slot)
}

fn admit(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    source: &FigureOwner,
    frames: Vec<AppControlFrame>,
    name: &'static str,
) -> BuiltinResult<(std::rc::Rc<dyn RuntimeGraphicsPresentationService>, Figure)> {
    let service = runtime
        .service_ports()
        .require_graphics_presentation(name)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?
        .clone();
    let bytes = source
        .app_control_proposal_bytes(&frames, frames.capacity())
        .ok_or_else(|| failure(name, "control scene retention overflowed"))?;
    let proposal = RuntimeGraphicsSceneProposal::from_property(selection, source, bytes)?;
    {
        let _enter = runtime.enter();
        service.admit_scene_update(&proposal)?;
    }
    work.check()?;
    let mut candidate = source.as_ref().clone();
    candidate
        .replace_app_control_frames(frames)
        .map_err(|detail| failure(name, detail))?;
    if candidate
        .retained_snapshot_bytes()
        .is_none_or(|retained| retained > bytes)
    {
        return Err(failure(
            name,
            "materialized control scene exceeds the admitted retention",
        ));
    }
    Ok((service, candidate))
}

fn publish(
    state: &mut FigureState,
    candidate: Figure,
    figure: FigureHandle,
    parent: &GraphicsReceiverRef,
) -> RuntimeGraphicsScene {
    state.figure = candidate.into();
    state.revision = state.revision.wrapping_add(1);
    RuntimeGraphicsScene {
        receiver: parent.clone(),
        snapshot: FigureSnapshotEntry {
            handle: figure,
            revision: state.revision,
            scene_lease: state.scene_lease.clone(),
            figure: state.figure.snapshot(),
        },
    }
}

fn notify_current(scene: &RuntimeGraphicsScene) {
    let current = {
        let guard = registry();
        guard
            .figures
            .get(&scene.snapshot.handle)
            .is_some_and(|state| {
                state.scene_lease.shares_lease(&scene.snapshot.scene_lease)
                    && state
                        .figure_receiver
                        .as_ref()
                        .is_some_and(|receiver| receiver.shares_lease(&scene.receiver))
            })
    };
    if current {
        notify_event(FigureEventView {
            handle: scene.snapshot.handle,
            kind: FigureEventKind::Updated,
            revision: Some(scene.snapshot.revision),
            figure: Some(scene.figure()),
            receiver: Some(&scene.receiver),
            scene: Some(scene.scene()),
        });
    }
}

async fn present(
    runtime: &RuntimeContext,
    service: &dyn RuntimeGraphicsPresentationService,
    scene: &RuntimeGraphicsScene,
) -> BuiltinResult<()> {
    let snapshot = RuntimeGraphicsScene {
        receiver: scene.receiver.clone(),
        snapshot: scene.snapshot.clone(),
    };
    let mut operation = std::pin::pin!(crate::context::complete_selected_graphics(
        runtime, service, snapshot
    ));
    std::future::poll_fn(|cx| {
        let _enter = runtime.enter();
        std::future::Future::poll(operation.as_mut(), cx)
    })
    .await
}

struct RepaintOnDrop<'a> {
    runtime: &'a RuntimeContext,
    parent: Option<GraphicsReceiverRef>,
}
impl Drop for RepaintOnDrop<'_> {
    fn drop(&mut self) {
        let Some(parent) = self.parent.take() else {
            return;
        };
        let _enter = self.runtime.enter();
        if let Ok(service) = self
            .runtime
            .service_ports()
            .require_graphics_presentation("app control")
        {
            let _ = service.stage_scene(parent);
        }
    }
}

struct UnreturnedControl<'a> {
    runtime: &'a RuntimeContext,
    receiver: Option<GraphicsReceiverRef>,
    parent: GraphicsReceiverRef,
}

impl Drop for UnreturnedControl<'_> {
    fn drop(&mut self) {
        let Some(receiver) = self.receiver.take() else {
            return;
        };
        let GraphicsReceiverKind::AppControl { figure, slot } = receiver.kind() else {
            return;
        };
        let figure = FigureHandle::from(figure);
        let entry = {
            let mut guard = registry();
            let Some(state) = guard.figures.get(&figure) else {
                return;
            };
            if !state
                .app_controls
                .get(&slot)
                .is_some_and(|entry| entry.receiver.shares_lease(&receiver))
            {
                return;
            }
            let state = get_state_mut(&mut guard, figure);
            let frames = state
                .figure
                .app_control_frames()
                .iter()
                .filter(|frame| frame.slot != slot)
                .cloned()
                .collect();
            state
                .figure
                .replace_app_control_frames(frames)
                .expect("a subset of the retained frames");
            state.revision = state.revision.wrapping_add(1);
            state.app_controls.remove(&slot)
        };
        drop(entry);
        drop(RepaintOnDrop {
            runtime: self.runtime,
            parent: Some(self.parent.clone()),
        });
    }
}

fn failure(name: &'static str, detail: &'static str) -> RuntimeError {
    crate::build_runtime_error(format!("{name}: {detail}"))
        .with_builtin(name)
        .with_identifier("RunMat:graphics:AppControl")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn color(value: Option<[f32; 3]>, name: &'static str) -> BuiltinResult<Value> {
    let (values, shape) = match value {
        Some(color) => (color.map(f64::from).to_vec(), vec![1, 3]),
        None => (Vec::new(), vec![0, 0]),
    };
    Tensor::new(values, shape)
        .map(Value::Tensor)
        .map_err(|_| failure(name, "cannot materialize control color"))
}

#[cfg(test)]
#[path = "app_control/tests.rs"]
mod tests;
