//! Exact app controls on the existing selected Figure and presentation owner.

use super::*;
use crate::builtins::plotting::coordinate_admission::CoordinateWork;
use crate::builtins::plotting::style::GraphicsHandleVisibility;
#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
use crate::context::GraphicsCallbackIngress;
use crate::context::{GraphicsCallbackKind, GraphicsSelectedBoundCallbackResponder};
use crate::context::{
    RuntimeContext, RuntimeContextLocalId, RuntimeGraphicsPresentationService,
    RuntimeGraphicsScene, RuntimeGraphicsSceneProposal,
};
use crate::execution::RootedValue;
use runmat_plot::plots::app_control::{
    is_in_subtree, reconcile_tab_selection, visible_in_hierarchy, AppControlFrame, AppControlKind,
    AppTextAlignment,
};
use runmat_value::Value;

#[path = "app_control/language.rs"]
mod language;
#[cfg(any(test, all(feature = "gui", not(target_arch = "wasm32"))))]
#[path = "app_control/wait.rs"]
mod wait;
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub use wait::NativeAppControlWaitRequest;
#[cfg(test)]
#[path = "app_control/fresh_passive.rs"]
mod fresh_passive;
#[path = "app_control/label_text.rs"]
mod label_text;
pub(crate) use language::set;
// Constructor and pointer ingress fixtures do not register a language or
// host API. The selected property routes below remain live.
#[cfg(test)]
use language::{
    create_button, create_button_group, create_check_box, create_grid_layout, create_label,
    create_panel, create_tab, create_tab_group,
};
#[path = "app_control/activation.rs"]
mod activation;
#[cfg(test)]
use activation::request_activation;
#[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
pub(crate) use activation::request_presented_activation;
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(crate) use activation::submit_presented_activation;
#[path = "app_control/tabs.rs"]
mod tabs;
#[path = "app_control/grid.rs"]
mod grid;
#[path = "app_control/reparent.rs"]
mod reparent;
#[path = "app_control/discovery.rs"]
mod discovery;
pub(crate) use discovery::{find_subtree, read_axes_children, read_figure_children};
#[path = "app_control/clear.rs"]
mod clear;
pub(crate) use clear::{clear_selected_figure, AppClearMode};
#[cfg(test)]
use grid::{assign_grid_layout_axes, grid_layout_cell};
pub(crate) use grid::{read_layout_member, set_layout_members};

pub(super) struct Entry {
    pub(super) receiver: GraphicsReceiverRef,
    pub(super) owner: RuntimeContextLocalId,
    pub(super) app_data: AppData,
    receiver_value: callbacks::GraphicsValueToken,
    layout: Option<LayoutEntry>,
    action: Option<activation::RegisteredAction>,
    // Language properties belong to the control. Scene frames contain only
    // the projections needed to paint it.
    properties: ControlProperties,
    #[cfg(any(test, all(feature = "gui", not(target_arch = "wasm32"))))]
    waiters: wait::ControlWaiters,
}

#[derive(Default)]
struct ControlProperties {
    tag: Option<String>,
    handle_visibility: Option<GraphicsHandleVisibility>,
    text: Option<callbacks::GraphicsValueToken>,
    tooltip: Option<callbacks::GraphicsValueToken>,
    user_data: Option<callbacks::GraphicsValueToken>,
}

impl ControlProperties {
    fn has_replacement(&self) -> bool {
        self.tag.is_some()
            || self.handle_visibility.is_some()
            || self.text.is_some()
            || self.tooltip.is_some()
            || self.user_data.is_some()
    }

    fn replace_present(self, current: &mut Self) -> Self {
        Self {
            tag: self.tag.and_then(|tag| current.tag.replace(tag)),
            handle_visibility: self
                .handle_visibility
                .and_then(|visibility| current.handle_visibility.replace(visibility)),
            text: self.text.and_then(|text| current.text.replace(text)),
            tooltip: self
                .tooltip
                .and_then(|tooltip| current.tooltip.replace(tooltip)),
            user_data: self
                .user_data
                .and_then(|user_data| current.user_data.replace(user_data)),
        }
    }

    fn handle_visibility(&self) -> GraphicsHandleVisibility {
        self.handle_visibility.unwrap_or_default()
    }
}

struct LayoutEntry {
    receiver: GraphicsReceiverRef,
    value: callbacks::GraphicsValueToken,
}

fn new_layout_entry(
    runtime: &RuntimeContext,
    figure: FigureHandle,
    slot: u32,
    name: &'static str,
) -> BuiltinResult<LayoutEntry> {
    let _entered = runtime.enter();
    let receiver = issue_graphics_receiver(GraphicsReceiverKind::GridLayoutOptions {
        figure: figure.as_u32(),
        slot,
    })
    .map_err(|source| map_figure_error(name, source.into()))?;
    let value = graphics_receiver::materialize_receiver_object(
        runmat_types::standard::UI_GRID_LAYOUT_OPTIONS,
        receiver.clone(),
    )
    .map_err(|source| plotting_error_with_source(name, source.to_string(), source))?;
    let value = callbacks::retain_value_in_context(Some(runtime), value, name)?;
    Ok(LayoutEntry { receiver, value })
}

/// Validate layout identity, the original child and its current direct grid
/// parent together. A slot, class name or replayed frame grants no authority.
pub(super) fn layout_cell_in_state(
    state: &FigureState,
    slot: u32,
    receiver: &GraphicsReceiverRef,
) -> Option<runmat_plot::plots::app_grid::GridCell> {
    let entry = state.app_controls.get(&slot)?;
    if !entry
        .layout
        .as_ref()
        .is_some_and(|owner| owner.receiver.shares_lease(receiver))
    {
        return None;
    }
    let frames = state.figure.app_control_frames();
    let child = frames.iter().find(|frame| frame.slot == slot)?;
    let parent = child.parent_slot?;
    if state.app_controls.get(&parent)?.owner != entry.owner {
        return None;
    }
    let grid = frames
        .iter()
        .find(|frame| frame.slot == parent)?
        .grid
        .as_ref()?;
    child.grid_cell.filter(|cell| grid.contains(*cell))
}

pub(super) fn class(kind: AppControlKind) -> runmat_types::StaticClassIdentity {
    use runmat_types::standard::*;
    match kind {
        AppControlKind::Panel => UI_PANEL,
        AppControlKind::ButtonGroup => UI_BUTTON_GROUP,
        AppControlKind::TabGroup { .. } => UI_TAB_GROUP,
        AppControlKind::Tab => UI_TAB,
        AppControlKind::GridLayout => UI_GRID_LAYOUT,
        AppControlKind::Label => UI_LABEL,
        AppControlKind::PushButton => UI_PUSH_BUTTON,
        AppControlKind::StateButton { .. } => UI_STATE_BUTTON,
        AppControlKind::CheckBox { .. } => UI_CHECK_BOX,
    }
}

fn graphics_type(kind: AppControlKind) -> &'static str {
    runmat_types::standard::app_control_graphics_type(class(kind))
        .expect("every live app-control class has a graphics Type")
}

fn action_role(kind: AppControlKind) -> Option<GraphicsCallbackKind> {
    match kind {
        AppControlKind::Label
        | AppControlKind::Panel
        | AppControlKind::ButtonGroup
        | AppControlKind::Tab
        | AppControlKind::GridLayout => None,
        AppControlKind::TabGroup { .. } => Some(GraphicsCallbackKind::AppTabSelectionChanged),
        AppControlKind::PushButton => Some(GraphicsCallbackKind::AppButtonPushed),
        AppControlKind::StateButton { .. } | AppControlKind::CheckBox { .. } => {
            Some(GraphicsCallbackKind::AppButtonValueChanged)
        }
    }
}

pub(super) fn action_matches(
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
                && action_role(frame.kind) == Some(role)
                && (!activating
                    || (frame.enabled
                        && visible_in_hierarchy(state.figure.app_control_frames(), slot)))
        })
}

pub(super) fn tab_selection_matches(
    state: &FigureState,
    figure: u32,
    group: &GraphicsReceiverRef,
    tab: &GraphicsReceiverRef,
    activating: bool,
) -> bool {
    tabs::pair(state, figure, group, tab).is_some_and(|(group, tab)| {
        !activating
            || (tab.visible
                && visible_in_hierarchy(state.figure.app_control_frames(), group.slot)
                && group.kind.selected_tab() != Some(tab.slot))
    })
}

pub(crate) fn owns_action(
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
                && action_matches(state, figure, control, role, false)
        })
}

/// Bind each button's responder through the selected session's existing queue.
/// The ingress is inert without a live, exact scene and child payload. Trusted
/// adapters own state updates and MATLAB callback argument construction.
#[cfg(test)]
fn attach_button_response(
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
            .and_then(|frame| {
                frame
                    .kind
                    .is_pressable()
                    .then(|| action_role(frame.kind))
                    .flatten()
            })
            .ok_or_else(|| failure(NAME, "this child does not accept button gestures"))?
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
#[cfg(test)]
async fn create(
    runtime: &RuntimeContext,
    parent: &Value,
    frame: AppControlFrame,
) -> BuiltinResult<RootedValue> {
    const NAME: &str = "app control";
    let work = CoordinateWork::admit(Some(runtime), NAME)?;
    let parent = select_control_parent(runtime, parent, frame.kind, NAME)?;
    create_with_action(
        runtime,
        &work,
        parent,
        PreparedControl {
            frame,
            properties: ControlProperties::default(),
            action: None,
            position_supplied: false,
        },
        NAME,
    )
    .await
}

fn select_control_parent(
    runtime: &RuntimeContext,
    parent: &Value,
    kind: AppControlKind,
    name: &'static str,
) -> BuiltinResult<SelectedAppFigure> {
    if let Some(parent) = super::super::properties::select_graphics_property(parent, name)? {
        return SelectedAppFigure::capture_child_parent(parent, runtime, kind, name);
    }
    if kind.supports_ordinary_figure()
        && kind.accepts_parent(None)
        && is_ordinary_figure_number(parent)
    {
        let handle = crate::builtins::plotting::op_common::handles::parse_optional_figure_handle(
            parent, name,
        )?
        .ok_or_else(|| failure(name, "requires an existing ordinary Figure number"))?;
        let receiver = figure_graphics_receiver(handle)
            .map_err(|source| map_figure_error(name, source.into()))?
            .ok_or_else(|| failure(name, "requires an existing ordinary Figure number"))?;
        let selection = GraphicsPropertySelection::capture(receiver)
            .map_err(|error| map_figure_error(name, error))?;
        let parent = SelectedAppFigure::capture_child_parent(selection, runtime, kind, name)?;
        if parent.figure().kind() == FigureKind::Plot {
            return Ok(parent);
        }
    }
    Err(failure(name, "requires an exact live app parent"))
}

fn is_ordinary_figure_number(value: &Value) -> bool {
    matches!(value, Value::Num(_))
        || matches!(value, Value::Tensor(number) if number.numeric_dtype() == runmat_value::NumericDType::F64)
}

#[cfg(test)]
struct PreparedControl {
    frame: AppControlFrame,
    properties: ControlProperties,
    action: Option<activation::PreparedAction>,
    position_supplied: bool,
}

#[cfg(test)]
fn prepare_control_entry(
    runtime: &RuntimeContext,
    figure: FigureHandle,
    kind: AppControlKind,
    slot: u32,
    has_grid_layout: bool,
    properties: ControlProperties,
    name: &'static str,
) -> BuiltinResult<(RootedValue, Entry)> {
    let receiver = issue_graphics_receiver(GraphicsReceiverKind::AppControl {
        figure: figure.as_u32(),
        slot,
    })
    .map_err(|source| map_figure_error(name, source.into()))?;
    let layout = has_grid_layout
        .then(|| new_layout_entry(runtime, figure, slot, name))
        .transpose()?;
    let _enter = runtime.enter();
    let value = graphics_receiver::materialize_receiver_object(class(kind), receiver.clone())
        .map_err(|source| plotting_error_with_source(name, source.to_string(), source))?;
    let rooted = RootedValue::new(value).map_err(|source| source.into_runtime_error())?;
    let receiver_value =
        callbacks::retain_value_in_context(Some(runtime), rooted.value().clone(), name)?;
    Ok((
        rooted,
        Entry {
            receiver,
            owner: runtime.local_identity(),
            app_data: AppData::default(),
            receiver_value,
            layout,
            action: None,
            properties,
            waiters: wait::ControlWaiters::default(),
        },
    ))
}

#[cfg(test)]
async fn create_with_action(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    parent: SelectedAppFigure,
    prepared: PreparedControl,
    name: &'static str,
) -> BuiltinResult<RootedValue> {
    let PreparedControl {
        mut frame,
        action,
        properties,
        position_supplied,
    } = prepared;
    let figure = parent.selection().figure_handle();
    let source = parent.figure();
    let mut frames = source.app_control_frames().to_vec();
    let slot = (0..runmat_plot::plots::app_control::MAX_APP_CONTROLS_PER_FIGURE as u32)
        .find(|slot| !frames.iter().any(|frame| frame.slot == *slot))
        .ok_or_else(|| failure(name, "control limit reached"))?;
    frame.slot = slot;
    frame.parent_slot = parent.parent_slot();
    grid::attach(&mut frames, &mut frame, position_supplied, name)?;
    if !frame.is_valid() {
        return Err(failure(
            name,
            "control properties are outside the admitted bounds",
        ));
    }
    let kind = frame.kind;
    let has_grid_layout = frame.grid_cell.is_some();
    frames.push(frame);
    reconcile_tab_selection(&mut frames);
    let (service, candidate) = admit(runtime, work, parent.selection(), source, frames, name)?;
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    retirement.arm();
    let (rooted, entry) = prepare_control_entry(
        runtime,
        figure,
        kind,
        slot,
        has_grid_layout,
        properties,
        name,
    )?;
    let receiver = entry.receiver.clone();
    work.check()?;
    let defer_paint = runtime.graphics_callback_mutation().is_some();
    if defer_paint {
        stage_successor_for_flush(runtime, work, service.as_ref(), parent.selection(), name)?;
    }
    let scene = {
        let mut guard = registry();
        let selected = parent.into_current(&guard, name)?;
        let state = selected
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
        if state.app_controls.contains_key(&slot) {
            return Err(failure(
                name,
                "app control slot selected before publication",
            ));
        }
        let mutation = admitted_mutation(runtime, &selected, state, name)?;
        let predecessor = state.scene_lease.clone();
        let state = get_state_mut(&mut guard, figure);
        state.app_controls.insert(slot, entry);
        publish_with_successor(
            state,
            candidate,
            figure,
            selected.figure_receiver(),
            mutation,
            &predecessor,
        )
    };
    let mut cleanup = UnreturnedControl {
        runtime,
        receiver: Some(receiver.clone()),
        parent: scene.receiver.clone(),
    };
    if let Some(action) = action {
        activation::install(runtime, receiver, action, name)?;
        work.check()?;
    }
    if !defer_paint {
        present(runtime, service.as_ref(), &scene).await?;
    }
    work.check()?;
    if !cleanup
        .receiver
        .as_ref()
        .is_some_and(graphics_receiver_valid)
    {
        return Err(failure(name, "control retired while presenting"));
    }
    let _ = cleanup.receiver.take();
    notify_current(&scene);
    Ok(rooted)
}

/// One edge of the live Runtime-owned app hierarchy. A scene frame has the
/// parent slot, but it does not issue a handle or establish session ownership.
struct HierarchyControl<'a> {
    frame: &'a AppControlFrame,
    entry: &'a Entry,
}

impl<'a> HierarchyControl<'a> {
    fn at(
        state: &'a FigureState,
        owner: RuntimeContextLocalId,
        slot: u32,
        name: &'static str,
    ) -> BuiltinResult<Self> {
        let frame = state
            .figure
            .app_control_frames()
            .iter()
            .find(|frame| frame.slot == slot)
            .ok_or_else(|| failure(name, "app control retired"))?;
        Self::from_frame(state, owner, frame, name)
    }

    fn from_frame(
        state: &'a FigureState,
        owner: RuntimeContextLocalId,
        frame: &'a AppControlFrame,
        name: &'static str,
    ) -> BuiltinResult<Self> {
        let entry = state
            .app_controls
            .get(&frame.slot)
            .filter(|entry| entry.owner == owner)
            .ok_or_else(|| failure(name, "app control belongs to another runtime"))?;
        Ok(Self { frame, entry })
    }

    fn parent(
        &self,
        state: &'a FigureState,
        owner: RuntimeContextLocalId,
        name: &'static str,
    ) -> BuiltinResult<Option<Self>> {
        self.frame
            .parent_slot
            .map(|slot| Self::at(state, owner, slot, name))
            .transpose()
    }
}

/// Find an app-control or Figure ancestor without converting a live lease
/// into a numeric alias. Selection and traversal use the same registry guard.
pub(crate) fn find_ancestor(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    closest: bool,
    matches_control: impl Fn(runmat_types::StaticClassIdentity) -> bool,
    matches_figure: bool,
    name: &'static str,
) -> BuiltinResult<Option<GraphicsReceiverRef>> {
    let guard = registry();
    let state = selection
        .validate(&guard)
        .map_err(|error| map_figure_error(name, error))?;
    let slot = owned_slot(runtime, selection, state, name)?;
    let owner = runtime.local_identity();
    let mut control = HierarchyControl::at(state, owner, slot, name)?;
    let mut candidate = None;
    for _ in 0..runmat_plot::plots::app_control::MAX_APP_CONTROLS_PER_FIGURE {
        if matches_control(class(control.frame.kind)) {
            candidate = Some(control.entry.receiver.clone());
            if closest {
                return Ok(candidate);
            }
        }
        match control.parent(state, owner, name)? {
            Some(parent) => control = parent,
            None if matches_figure => return Ok(Some(selection.figure_receiver().clone())),
            None => return Ok(candidate),
        }
    }
    Err(failure(name, "app hierarchy did not reach its Figure"))
}

pub(crate) fn read(
    runtime: Option<&RuntimeContext>,
    selection: &GraphicsPropertySelection,
    name: Option<&str>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    let runtime = runtime.ok_or_else(|| failure(builtin, "requires the original runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), builtin)?;
    if name.is_some_and(|name| name.eq_ignore_ascii_case("children")) {
        return discovery::read_children(runtime, &work, selection, builtin);
    }
    let (frame, action, label_value, parent, measured_geometry) = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|error| map_figure_error(builtin, error))?;
        let slot = owned_slot(runtime, selection, state, builtin)?;
        let owner = runtime.local_identity();
        let control = HierarchyControl::at(state, owner, slot, builtin)?;
        if name.is_some_and(|name| name.eq_ignore_ascii_case("tag")) {
            work.check()?;
            return Ok(Value::string(
                control.entry.properties.tag.as_deref().unwrap_or_default(),
            ));
        }
        if name.is_some_and(|name| name.eq_ignore_ascii_case("handlevisibility")) {
            work.check()?;
            return Ok(Value::string(
                control.entry.properties.handle_visibility().as_str(),
            ));
        }
        let frame = control.frame.clone();
        let parent = if name.is_some_and(|name| name.eq_ignore_ascii_case("parent")) {
            control
                .parent(state, owner, builtin)?
                .map(|parent| parent.entry.receiver_value.clone())
        } else {
            None
        };
        let measured_geometry = frame.kind == AppControlKind::GridLayout
            || frame.grid_cell.is_some()
            || (frame.kind == AppControlKind::Tab
                && state.figure.app_control_frames().iter().any(|group| {
                    Some(group.slot) == frame.parent_slot && group.grid_cell.is_some()
                }));
        let entry = &state.app_controls[&slot];
        let label_value = match name {
            Some(name) if name.eq_ignore_ascii_case("text") => entry.properties.text.clone(),
            Some(name) if name.eq_ignore_ascii_case("tooltip") => entry.properties.tooltip.clone(),
            Some(name) if name.eq_ignore_ascii_case("userdata") => {
                entry.properties.user_data.clone()
            }
            _ => None,
        };
        (
            frame,
            entry
                .action
                .as_ref()
                .and_then(|action| action.token.clone()),
            label_value,
            parent,
            measured_geometry,
        )
    };
    let name = name.ok_or_else(|| failure(builtin, "select one control property"))?;
    if measured_geometry
        && ["position", "innerposition", "outerposition"]
            .iter()
            .any(|property| name.eq_ignore_ascii_case(property))
    {
        work.check()?;
        let geometry = runtime
            .service_ports()
            .require_graphics_presentation(builtin)
            .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?
            .presented_app_geometry(
                runtime,
                selection.figure_receiver(),
                selection.scene_lease(),
                frame.slot,
            )?;
        work.check()?;
        selection
            .ensure_current()
            .map_err(|error| map_figure_error(builtin, error))?;
        let rect = geometry
            .and_then(|geometry| {
                if name.eq_ignore_ascii_case("innerposition") {
                    geometry.inner_position
                } else {
                    Some(geometry.position)
                }
            })
            .ok_or_else(|| {
                failure(
                    builtin,
                    "grid-managed geometry needs a measured selected viewport",
                )
            })?;
        return Tensor::new(rect.to_vec(), vec![1, 4])
            .map(Value::Tensor)
            .map_err(|_| failure(builtin, "control position cannot be materialized"));
    }
    let value = match name.to_ascii_lowercase().as_str() {
        "layout" if frame.kind != AppControlKind::Tab => {
            grid::layout_value(runtime, selection, builtin)?
        }
        property @ ("text" | "tooltip" | "userdata") if frame.kind.has_styled_text() => {
            match label_value {
                Some(value) => value.resolve_in_context(Some(runtime)).ok_or_else(|| {
                    failure(builtin, "control value belongs to a retired runtime")
                })?,
                None if property == "userdata" => Value::Tensor(Tensor::zeros(vec![0, 0])),
                None => Value::CharArray(runmat_value::CharArray::new_row(if property == "text" {
                    &frame.text
                } else {
                    &frame.tooltip
                })),
            }
        }
        "text" if !frame.kind.accepts_children() => Value::string(frame.text),
        "title" if frame.kind.has_panel_title() => Value::string(frame.text),
        "parent" => match parent {
            Some(parent) => parent
                .resolve_in_context(Some(runtime))
                .ok_or_else(|| failure(builtin, "app parent retired"))?,
            None => {
                graphics_receiver::graphics_receiver_object(selection.figure_receiver().clone())
                    .map_err(|source| {
                        plotting_error_with_source(builtin, source.to_string(), source)
                    })?
                    .ok_or_else(|| failure(builtin, "app parent retired"))?
            }
        },
        "position" | "outerposition" if frame.kind != AppControlKind::Tab => Value::Tensor(
            Tensor::new(frame.position.to_vec(), vec![1, 4])
                .map_err(|_| failure(builtin, "control position cannot be materialized"))?,
        ),
        "innerposition" if frame.kind == AppControlKind::Label => Value::Tensor(
            Tensor::new(frame.position.to_vec(), vec![1, 4])
                .map_err(|_| failure(builtin, "control position cannot be materialized"))?,
        ),
        "type" => Value::CharArray(runmat_value::CharArray::new_row(graphics_type(frame.kind))),
        "fontsize"
            if !matches!(frame.kind, AppControlKind::Tab | AppControlKind::GridLayout)
                && !frame.kind.has_tab_header() =>
        {
            Value::Num(frame.points)
        }
        "fontcolor" if !frame.kind.accepts_children() => color(frame.font_color, builtin)?,
        "foregroundcolor" if frame.kind.has_panel_title() => color(frame.font_color, builtin)?,
        "backgroundcolor"
            if frame.kind == AppControlKind::Label && frame.background_color.is_none() =>
        {
            Value::CharArray(runmat_value::CharArray::new_row("none"))
        }
        "backgroundcolor" if !frame.kind.has_tab_header() => {
            color(frame.background_color, builtin)?
        }
        "visible" if frame.kind != AppControlKind::Tab => Value::Bool(frame.visible),
        "enable" if frame.kind.is_pressable() || frame.kind == AppControlKind::Label => {
            Value::Bool(frame.enabled)
        }
        "wordwrap" if !frame.kind.accepts_children() => Value::Bool(frame.wrap),
        "horizontalalignment"
            if !frame.kind.accepts_children()
                && !matches!(frame.kind, AppControlKind::CheckBox { .. }) =>
        {
            Value::from(match frame.alignment {
                AppTextAlignment::Left => "left",
                AppTextAlignment::Center => "center",
                AppTextAlignment::Right => "right",
            })
        }
        "verticalalignment" if frame.kind == AppControlKind::Label => Value::CharArray(
            runmat_value::CharArray::new_row(frame.label_text_style.vertical_alignment.as_str()),
        ),
        "fontangle" if frame.kind.has_styled_text() => Value::CharArray(
            runmat_value::CharArray::new_row(if frame.label_text_style.italic {
                "italic"
            } else {
                "normal"
            }),
        ),
        "fontweight" if frame.kind.has_styled_text() => Value::CharArray(
            runmat_value::CharArray::new_row(frame.label_text_style.font_weight.as_str()),
        ),
        "fontname" if frame.kind.has_styled_text() => {
            Value::CharArray(runmat_value::CharArray::new_row(
                frame
                    .label_text_style
                    .font_name
                    .as_deref()
                    .unwrap_or("proportional"),
            ))
        }
        "titleposition" if frame.kind.has_panel_body() => Value::from(match frame.alignment {
            AppTextAlignment::Left => "lefttop",
            AppTextAlignment::Center => "centertop",
            AppTextAlignment::Right => "righttop",
        }),
        "value" => match frame.kind.value() {
            Some(value) => Value::Bool(value),
            _ => return Err(failure(builtin, "this control has no Value property")),
        },
        "buttonpushedfcn" if frame.kind == AppControlKind::PushButton => {
            activation::read_action(runtime, action)?
        }
        "valuechangedfcn" if frame.kind.value().is_some() => {
            if matches!(frame.kind, AppControlKind::CheckBox { .. }) && action.is_none() {
                Value::Tensor(Tensor::zeros(vec![0, 0]))
            } else {
                activation::read_action(runtime, action)?
            }
        }
        "selectionchangedfcn" if frame.kind.has_tab_header() => {
            activation::read_action(runtime, action)?
        }
        name if frame.kind == AppControlKind::GridLayout => grid::read(&frame, name, builtin)?,
        name if frame.kind.has_tab_header() || frame.kind == AppControlKind::Tab => {
            tabs::read(selection, &frame, name, builtin)?
        }
        _ => return Err(failure(builtin, "unsupported control property")),
    };
    work.check()?;
    selection
        .ensure_current()
        .map_err(|error| map_figure_error(builtin, error))?;
    Ok(value)
}

type UpdatedFrame = (
    std::rc::Rc<dyn RuntimeGraphicsPresentationService>,
    RuntimeGraphicsScene,
);

async fn complete_update(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    updated: Option<UpdatedFrame>,
    defer: bool,
) -> BuiltinResult<()> {
    if let Some((service, scene)) = updated {
        let mut correction = RepaintOnDrop {
            runtime,
            parent: Some(scene.receiver.clone()),
        };
        if !defer {
            present(runtime, service.as_ref(), &scene).await?;
            work.check()?;
        }
        let _ = correction.parent.take();
        notify_current(&scene);
    }
    Ok(())
}

fn update_frame<T>(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    name: &'static str,
    prepare: impl FnOnce(&mut AppControlFrame) -> BuiltinResult<T>,
    defer_paint: bool,
) -> BuiltinResult<(T, Option<UpdatedFrame>)> {
    update_frame_with_properties(
        runtime,
        work,
        selection,
        name,
        |frame| prepare(frame).map(|result| (result, ControlProperties::default())),
        defer_paint,
    )
}

fn update_frame_with_properties<T>(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    name: &'static str,
    prepare: impl FnOnce(&mut AppControlFrame) -> BuiltinResult<(T, ControlProperties)>,
    defer_paint: bool,
) -> BuiltinResult<(T, Option<UpdatedFrame>)> {
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    let (source, slot) = selected_control_source(runtime, selection, name)?;
    let frames = source.app_control_frames();
    let index = frames
        .iter()
        .position(|frame| frame.slot == slot)
        .ok_or_else(|| failure(name, "control retired"))?;
    let original = &frames[index];
    let mut frame = original.clone();
    let (result, properties) = prepare(&mut frame)?;
    if properties.has_replacement() {
        // A later host rejection drops the proposed value; a successful
        // install retires the old root after releasing the registry.
        retirement.arm();
    }
    grid::preserve_occupied_tracks(frames, &mut frame, original);
    grid::validate_placement(frames, &frame, name)?;
    if !frame.is_valid() {
        return Err(failure(
            name,
            "control properties are outside the admitted bounds",
        ));
    }
    if &frame == original {
        work.check()?;
        if properties.has_replacement() {
            // Commit nonvisual values under the same selection and callback
            // authority as a scene edit, without publishing a new frame.
            let displaced = {
                let mut guard = registry();
                let state = selection
                    .validate(&guard)
                    .map_err(|error| map_figure_error(name, error))?;
                owned_slot(runtime, selection, state, name)?;
                let _ = admitted_mutation(runtime, selection, state, name)?;
                // This modifies the language entry only. get_state_mut would
                // open a new scene transaction for an untouched Figure.
                let entry = guard
                    .figures
                    .get_mut(&selection.figure_handle())
                    .expect("selected figure exists under the registry guard")
                    .app_controls
                    .get_mut(&slot)
                    .expect("selected control exists under the registry guard");
                properties.replace_present(&mut entry.properties)
            };
            drop(displaced);
        } else {
            selection
                .ensure_current()
                .map_err(|error| map_figure_error(name, error))?;
        }
        return Ok((result, None));
    }
    let mut frames = frames.to_vec();
    frames[index] = frame;
    let (service, candidate) = admit(runtime, work, selection, &source, frames, name)?;
    if defer_paint {
        stage_successor_for_flush(runtime, work, service.as_ref(), selection, name)?;
    }
    work.check()?;
    let (scene, displaced) = commit_control_update(
        runtime,
        selection,
        &source,
        candidate,
        None,
        name,
        |entry| properties.replace_present(&mut entry.properties),
    )?;
    drop(displaced);
    Ok((result, Some((service, scene))))
}

fn selected_control_source(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    name: &'static str,
) -> BuiltinResult<(FigureOwner, u32)> {
    let guard = registry();
    let state = selection
        .validate(&guard)
        .map_err(|error| map_figure_error(name, error))?;
    Ok((
        state.figure.snapshot(),
        owned_slot(runtime, selection, state, name)?,
    ))
}

/// Publish one successor of the original Figure and any matching entry
/// metadata in the same critical section. The returned metadata leaves the
/// registry guard before its old roots are released.
fn commit_control_update<T>(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    source: &FigureOwner,
    candidate: Figure,
    target_parent: Option<SelectedAppFigure>,
    name: &'static str,
    replace_entry: impl FnOnce(&mut Entry) -> T,
) -> BuiltinResult<(RuntimeGraphicsScene, T)> {
    let mut guard = registry();
    if let Some(target_parent) = target_parent {
        target_parent.into_current(&guard, name)?;
    }
    let state = selection
        .validate(&guard)
        .map_err(|error| map_figure_error(name, error))?;
    let slot = owned_slot(runtime, selection, state, name)?;
    if !FigureOwner::ptr_eq(&state.figure.snapshot(), source) {
        return Err(failure(name, "app figure changed during control update"));
    }
    let figure = selection.figure_handle();
    let parent = selection.figure_receiver();
    let predecessor = state.scene_lease.clone();
    let mutation = admitted_mutation(runtime, selection, state, name)?;
    let state = get_state_mut(&mut guard, figure);
    let old = replace_entry(
        state
            .app_controls
            .get_mut(&slot)
            .expect("selected control exists under the registry guard"),
    );
    let scene = publish_with_successor(state, candidate, figure, parent, mutation, &predecessor);
    #[cfg(any(test, all(feature = "gui", not(target_arch = "wasm32"))))]
    let wakeups = state.app_controls.get_mut(&slot).and_then(|entry| {
        if !entry.waiters.has_waiters() {
            return None;
        }
        let before = source
            .app_control_frames()
            .iter()
            .find(|frame| frame.slot == slot);
        let after = scene
            .figure()
            .app_control_frames()
            .iter()
            .find(|frame| frame.slot == slot);
        before
            .zip(after)
            .map(|(before, after)| entry.waiters.latch_commit(before, after))
    });
    drop(guard);
    #[cfg(any(test, all(feature = "gui", not(target_arch = "wasm32"))))]
    if let Some(wakeups) = wakeups {
        wakeups.wake();
    }
    Ok((scene, old))
}

pub(crate) async fn try_delete(
    runtime: Option<&RuntimeContext>,
    value: &Value,
) -> BuiltinResult<bool> {
    const NAME: &str = "delete";
    let Value::HandleObject(handle) = value else {
        return Ok(false);
    };
    let kind = runmat_gc::gc_with_value(&handle.target, |value| match value {
        Value::Object(object) => object.graphics_receiver().map(GraphicsReceiverRef::kind),
        _ => None,
    })
    .ok()
    .flatten();
    match kind {
        Some(GraphicsReceiverKind::AppControl { .. }) => {}
        Some(GraphicsReceiverKind::GridLayoutOptions { .. }) => {
            return Err(failure(NAME, "layout options retire with their grid child"));
        }
        _ => return Ok(false),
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
    let (frames, slots) = remove_subtree(source.app_control_frames(), slot);
    let (service, candidate) = admit(runtime, &work, &selection, &source, frames, NAME)?;
    let defer_paint = runtime.graphics_callback_mutation().is_some();
    if defer_paint {
        stage_successor_for_flush(runtime, &work, service.as_ref(), &selection, NAME)?;
    }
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
        let mutation = admitted_mutation(runtime, &selection, state, NAME)?;
        let predecessor = state.scene_lease.clone();
        let state = get_state_mut(&mut guard, figure);
        let removed = retire_subtree(state, &slots);
        (
            removed,
            publish_with_successor(
                state,
                candidate,
                figure,
                selection.figure_receiver(),
                mutation,
                &predecessor,
            ),
        )
    };
    release_entries(runtime, retired);
    let mut correction = RepaintOnDrop {
        runtime,
        parent: Some(scene.receiver.clone()),
    };
    if !defer_paint {
        present(runtime, service.as_ref(), &scene).await?;
    }
    work.check()?;
    let _ = correction.parent.take();
    notify_current(&scene);
    Ok(true)
}

fn remove_subtree(frames: &[AppControlFrame], root: u32) -> (Vec<AppControlFrame>, Vec<u32>) {
    let mut kept = Vec::with_capacity(frames.len());
    let mut removed = Vec::new();
    for frame in frames {
        if is_in_subtree(frames, frame.slot, root) {
            removed.push(frame.slot);
        } else {
            kept.push(frame.clone());
        }
    }
    reconcile_tab_selection(&mut kept);
    (kept, removed)
}

fn retire_subtree(state: &mut FigureState, slots: &[u32]) -> Vec<Entry> {
    slots
        .iter()
        .filter_map(|slot| state.app_controls.remove(slot))
        .collect()
}

fn release_entries(runtime: &RuntimeContext, entries: Vec<Entry>) {
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    if let Some(queue) = runtime
        .service_ports()
        .graphics_callback_queue()
        .and_then(|queue| queue.upgrade())
    {
        for entry in &entries {
            // Also retire trusted adapters that registered directly with the queue.
            for role in [
                GraphicsCallbackKind::AppButtonPushed,
                GraphicsCallbackKind::AppButtonValueChanged,
                GraphicsCallbackKind::AppTabSelectionChanged,
            ] {
                queue.clear_graphics_property_response(&entry.receiver, role);
            }
        }
    }
    retirement.arm();
    drop(entries);
}

fn owned_slot(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    state: &FigureState,
    name: &'static str,
) -> BuiltinResult<u32> {
    let slot = match selection.receiver().kind() {
        GraphicsReceiverKind::AppControl { slot, .. }
        | GraphicsReceiverKind::GridLayoutOptions { slot, .. } => slot,
        _ => return Err(failure(name, "requires an app control")),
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

fn stage_successor_for_flush(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    service: &dyn RuntimeGraphicsPresentationService,
    selection: &GraphicsPropertySelection,
    name: &'static str,
) -> BuiltinResult<()> {
    // Request a paint without starting a new flush. This can be used when a
    // callback is already inside a flush or by a synchronous graphics command.
    let _entered = runtime.enter();
    if service.stage_scene(selection.figure_receiver().clone())?
        != crate::context::GraphicsSceneStaging::DeferredToFlush
    {
        return Err(failure(
            name,
            "selected host cannot stage a successor app scene",
        ));
    }
    work.check()
}

fn admitted_mutation(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    state: &FigureState,
    name: &'static str,
) -> BuiltinResult<Option<crate::context::GraphicsCallbackMutationScope>> {
    let mutation = runtime
        .graphics_callback_mutation()
        .filter(|scope| scope.figure() == selection.figure_handle().as_u32());
    if mutation
        .as_ref()
        .is_some_and(|scope| !scope.admits(selection.figure_receiver(), &state.scene_lease))
    {
        return Err(failure(
            name,
            "callback scene retired before control update",
        ));
    }
    Ok(mutation)
}

fn publish_with_successor(
    state: &mut FigureState,
    candidate: Figure,
    figure: FigureHandle,
    parent: &GraphicsReceiverRef,
    mutation: Option<crate::context::GraphicsCallbackMutationScope>,
    predecessor: &GraphicsSceneLease,
) -> RuntimeGraphicsScene {
    state.figure = candidate.into();
    state.revision = state.revision.wrapping_add(1);
    if let Some(mutation) = mutation {
        let recorded = mutation.record_successor(parent, predecessor, &state.scene_lease);
        debug_assert!(recorded);
    }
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
    notify_current_with_kind(scene, FigureEventKind::Updated);
}

fn notify_current_with_kind(scene: &RuntimeGraphicsScene, kind: FigureEventKind) {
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
            kind,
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

#[cfg(test)]
struct UnreturnedControl<'a> {
    runtime: &'a RuntimeContext,
    receiver: Option<GraphicsReceiverRef>,
    parent: GraphicsReceiverRef,
}

#[cfg(test)]
impl Drop for UnreturnedControl<'_> {
    fn drop(&mut self) {
        let Some(receiver) = self.receiver.take() else {
            return;
        };
        let GraphicsReceiverKind::AppControl { figure, slot } = receiver.kind() else {
            return;
        };
        let figure = FigureHandle::from(figure);
        let entries = {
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
            let (frames, slots) = remove_subtree(state.figure.app_control_frames(), slot);
            let state = get_state_mut(&mut guard, figure);
            state
                .figure
                .replace_app_control_frames(frames)
                .expect("a subset of the retained frames");
            state.revision = state.revision.wrapping_add(1);
            retire_subtree(state, &slots)
        };
        release_entries(self.runtime, entries);
        drop(RepaintOnDrop {
            runtime: self.runtime,
            parent: Some(self.parent.clone()),
        });
    }
}

fn failure(name: &'static str, detail: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("{name}: {detail}"))
        .with_builtin(name)
        .with_identifier("RunMat:graphics:AppControl")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn color(value: Option<[f64; 3]>, name: &'static str) -> BuiltinResult<Value> {
    let (values, shape) = match value {
        Some(color) => (color.to_vec(), vec![1, 3]),
        None => (Vec::new(), vec![0, 0]),
    };
    Tensor::new(values, shape)
        .map(Value::Tensor)
        .map_err(|_| failure(name, "cannot materialize control color"))
}

#[cfg(test)]
#[path = "app_control/tests.rs"]
mod tests;
