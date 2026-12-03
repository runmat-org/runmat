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
#[path = "app_control/classic.rs"]
mod classic;
#[path = "app_control/panel.rs"]
mod panel;
#[path = "app_control/choice.rs"]
mod choice;
#[path = "app_control/restyle.rs"]
mod restyle;
#[path = "app_control/button.rs"]
mod button;
#[path = "app_control/focus.rs"]
mod focus;
pub use focus::{AppControlFocusReceipt, AppControlFocusRequest};
#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
#[path = "app_control/wait.rs"]
mod wait;
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub use wait::AppControlWaitRequest as NativeAppControlWaitRequest;
#[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
pub use wait::AppControlWaitRequest;
#[path = "app_control/fresh_passive.rs"]
mod fresh_passive;
#[path = "app_control/label_text.rs"]
mod label_text;
#[cfg(any(test, feature = "app-ui"))]
pub(super) fn bounded_ui_display_text(value: &Value, name: &'static str) -> BuiltinResult<String> {
    label_text::display(value, name)
}
#[cfg(any(test, feature = "app-ui"))]
pub(super) fn parse_ui_switch(value: &Value, name: &'static str) -> BuiltinResult<bool> {
    language::on_off(value, name)
}
#[cfg(any(test, feature = "app-ui"))]
pub(super) use language::parse_color as parse_ui_color;
#[path = "app_control/edit_field.rs"]
mod edit_field;
#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
pub(crate) use edit_field::{presented_editor_ingress, project_editor, AppEditorProjection};
#[cfg(feature = "menu-qualification")]
pub(super) use language::create_button as qualify_press_target;
#[cfg(feature = "app-ui")]
pub(crate) use language::create_public_control;
#[cfg(feature = "app-ui")]
pub(crate) use language::host_unavailable;
pub(crate) use language::set;
#[cfg(all(test, feature = "app-ui"))]
pub(crate) use language::PUBLIC_CONTROL_CONSTRUCTORS;
#[cfg(all(
    feature = "app-ui",
    any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32"),
    )
))]
pub(crate) use lifecycle::foreground_lifecycle_policy;
// Direct fixture helpers for builds without the selected product bindings.
#[cfg(all(
    feature = "menu-qualification",
    any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    )
))]
pub(super) use language::create_grid_parent_container;
#[cfg(test)]
use language::{
    create_button, create_button_group, create_check_box, create_classic_control,
    create_edit_field, create_panel, create_tab, create_tab_group,
};
#[cfg(any(
    test,
    all(
        feature = "menu-qualification",
        any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        )
    )
))]
pub(super) use language::{create_grid_layout, create_label};
#[path = "app_control/activation.rs"]
mod activation;
#[cfg(any(test, feature = "app-ui"))]
pub(super) use activation::present_context_opening_successor;
#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
pub(super) use activation::present_successor;
#[cfg(test)]
use activation::request_activation;
#[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
pub(crate) use activation::request_presented_activation;
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(crate) use activation::submit_presented_activation;
#[path = "app_control/tabs.rs"]
mod tabs;
#[path = "app_control/radio_group.rs"]
mod radio_group;
#[path = "app_control/grid.rs"]
pub(super) mod grid;

/// Bind scroll state to live Runtime receivers, not reusable paint slots.
/// The binding travels with this exact host frame, never into Figure replay.
#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
pub(crate) fn project_grid_viewports(
    scene: &RuntimeGraphicsScene,
) -> Option<runmat_plot::plots::app_geometry::GridViewportScene> {
    use runmat_plot::plots::app_geometry::{GridViewportBinding, GridViewportScene};
    let grids = scene
        .figure()
        .app_control_frames()
        .iter()
        .filter_map(|frame| match &frame.grid {
            Some(grid) => Some((frame, grid.scrollable)),
            // A scrollable panel shares the Grid's scroll route.
            None => frame.scrollable.then_some((frame, true)),
        });
    grids.clone().next()?;
    let guard = registry();
    let state = guard
        .figures
        .get(&FigureHandle::from(scene.scene().figure()))?;
    let owner = state.control_owner?;
    if !state.scene_lease.shares_lease(scene.scene())
        || !state
            .figure_receiver
            .as_ref()?
            .shares_lease(scene.receiver())
    {
        return None;
    }
    let exact_control = |slot| {
        state
            .app_controls
            .get(&slot)
            .filter(|entry| entry.owner == owner && entry.is_live_receiver(&entry.receiver))
            .map(|entry| entry.receiver.clone())
    };
    let bindings = grids
        .filter_map(|(frame, scrollable)| {
            let grid = exact_control(frame.slot)?;
            let parent = match frame.parent_slot {
                Some(parent) => exact_control(parent)?,
                None => scene.receiver().clone(),
            };
            Some(GridViewportBinding::new(grid, parent, scrollable))
        })
        .collect();
    GridViewportScene::new(scene.receiver().clone(), scene.scene().clone(), bindings)
}
#[cfg(all(
    feature = "menu-qualification",
    any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    )
))]
#[path = "app_control/grid_scroll.rs"]
pub(super) mod grid_scroll;
#[path = "app_control/reparent.rs"]
mod reparent;
#[path = "app_control/discovery.rs"]
mod discovery;
#[cfg(any(test, feature = "app-ui"))]
pub(super) use discovery::publish_retained_graphics_handles;
#[cfg(any(test, feature = "app-ui"))]
pub(crate) use discovery::{find_menu_roots, select_menu_figure_alias};
pub(crate) use discovery::{
    find_subtree, read_axes_children, read_figure_children, SubtreeTraversal,
};
#[path = "app_control/clear.rs"]
mod clear;
pub(crate) use clear::{clear_selected_figure, AppClearMode};
#[cfg(test)]
use grid::{assign_grid_layout_axes, grid_layout_cell};
pub(crate) use grid::{read_layout_member, set_layout_members};
#[cfg(any(test, feature = "app-ui"))]
#[path = "app_control/lifecycle.rs"]
pub(super) mod lifecycle;

pub(super) struct Entry {
    // Drop the lease before the entry wakes waiters or releases callbacks.
    receiver_lifetime: Option<runmat_value::GraphicsReceiverOwner>,
    pub(super) receiver: GraphicsReceiverRef,
    // The issuer owns language identity. A renderer can reuse a paint kind
    // across classes, but cannot change the class of an issued receiver.
    pub(super) class: runmat_types::StaticClassIdentity,
    pub(super) owner: RuntimeContextLocalId,
    pub(super) app_data: AppData,
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    pub(super) context_menu: Option<GraphicsReceiverRef>,
    pub(super) receiver_value: callbacks::GraphicsValueToken,
    layout: Option<LayoutEntry>,
    action: Option<activation::RegisteredAction>,
    editor_draft: Option<activation::RegisteredAction>,
    /// Classic ButtonDownFcn, KeyPressFcn and KeyReleaseFcn, indexed by
    /// [`activation::input_index`].
    input_actions: [Option<activation::RegisteredAction>; activation::INPUT_ROLES],
    /// The last panel size a host reported and SizeChangedFcn/ResizeFcn
    /// ran for. A host reports once per presented scene; the same size again
    /// (a callback's own successor scene) runs nothing.
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    presented_size: Option<[f64; 2]>,
    // Language properties belong to the control. Scene frames contain only
    // the projections needed to paint it.
    properties: ControlProperties,
    #[cfg(any(test, feature = "app-ui"))]
    deletion: lifecycle::Deletion,
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    waiters: wait::ControlWaiters,
}

impl Entry {
    pub(super) fn retire_receiver(&mut self) {
        drop(self.receiver_lifetime.take());
    }

    /// The control is deleted: a callback it is running keeps running, with
    /// the control's Interruptible as it was at deletion, and none of its
    /// actions can begin again.
    fn revoke_actions_for_source_deletion(&self) {
        let interruptible = self.callback_interruptible();
        for action in [&self.action, &self.editor_draft]
            .into_iter()
            .chain(self.input_actions.iter())
            .flatten()
        {
            action.revoke_for_source_deletion(interruptible);
        }
    }

    /// The Interruptible the callback dispatcher applies to this control's
    /// callbacks: the classic range or component field, else 'on'.
    fn callback_interruptible(&self) -> bool {
        if self.class == runmat_types::standard::UI_CONTROL {
            self.properties
                .classic_range
                .unwrap_or_default()
                .interruptible
        } else if component_policy_applies(self.class) {
            self.properties.interruptible.unwrap_or(true)
        } else {
            true
        }
    }

    pub(super) fn is_live_receiver(&self, receiver: &GraphicsReceiverRef) -> bool {
        self.receiver.shares_lease(receiver)
            && self.receiver_lifetime.is_some()
            && self.receiver_value.is_live()
    }
}

#[derive(Default)]
struct ControlProperties {
    tag: Option<String>,
    handle_visibility: Option<GraphicsHandleVisibility>,
    text: Option<callbacks::GraphicsValueToken>,
    tooltip: Option<callbacks::GraphicsValueToken>,
    user_data: Option<callbacks::GraphicsValueToken>,
    /// The authored button Icon value; the frame holds the prepared icon.
    icon: Option<callbacks::GraphicsValueToken>,
    classic_range: Option<classic::ControlRange>,
    /// A UI component's Interruptible and BusyAction 'cancel' (uibutton,
    /// uieditfield and the other components; unset means 'on' and 'queue').
    /// Classic controls and panels keep theirs in `classic_range`.
    interruptible: Option<bool>,
    busy_cancel: Option<bool>,
    /// The Callback of a classic style with no callback role ('text'),
    /// held with no queue registration; see [`activation::park`].
    parked_callback: Option<callbacks::PlotCallableToken>,
    edit_field: Option<edit_field::EditFieldState>,
    /// A classic Style change away from 'edit' retires the edit-field state.
    drop_edit_field: bool,
    #[cfg(any(test, feature = "app-ui"))]
    lifecycle: lifecycle::Properties,
}

impl ControlProperties {
    fn has_replacement(&self) -> bool {
        #[cfg(any(test, feature = "app-ui"))]
        if self.lifecycle.has_replacement() {
            return true;
        }
        self.tag.is_some()
            || self.handle_visibility.is_some()
            || self.text.is_some()
            || self.tooltip.is_some()
            || self.user_data.is_some()
            || self.icon.is_some()
            || self.classic_range.is_some()
            || self.interruptible.is_some()
            || self.busy_cancel.is_some()
            || self.edit_field.is_some()
            || self.drop_edit_field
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
            icon: self.icon.and_then(|icon| current.icon.replace(icon)),
            classic_range: self
                .classic_range
                .and_then(|range| current.classic_range.replace(range)),
            interruptible: self
                .interruptible
                .and_then(|on| current.interruptible.replace(on)),
            busy_cancel: self
                .busy_cancel
                .and_then(|cancel| current.busy_cancel.replace(cancel)),
            // `activation::park` owns the held Callback.
            parked_callback: None,
            edit_field: if self.drop_edit_field {
                current.edit_field.take()
            } else {
                self.edit_field
                    .and_then(|state| current.edit_field.replace(state))
            },
            drop_edit_field: false,
            #[cfg(any(test, feature = "app-ui"))]
            lifecycle: self.lifecycle.replace_present(&mut current.lifecycle),
        }
    }

    fn handle_visibility(&self) -> GraphicsHandleVisibility {
        self.handle_visibility.unwrap_or_default()
    }
}

pub(super) struct LayoutEntry {
    pub(super) receiver: GraphicsReceiverRef,
    pub(super) value: callbacks::GraphicsValueToken,
}

pub(super) fn new_layout_entry(
    runtime: &RuntimeContext,
    figure: FigureHandle,
    child: runmat_value::GraphicsGridChild,
    name: &'static str,
) -> BuiltinResult<LayoutEntry> {
    let _entered = runtime.enter();
    let receiver = issue_graphics_receiver(GraphicsReceiverKind::GridLayoutOptions {
        figure: figure.as_u32(),
        child,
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
    child: runmat_value::GraphicsGridChild,
    receiver: &GraphicsReceiverRef,
) -> Option<runmat_plot::plots::app_grid::GridCell> {
    let slot = match child {
        runmat_value::GraphicsGridChild::AppControl(slot) => slot,
        runmat_value::GraphicsGridChild::UiTable(id) => {
            return super::app_table::layout_cell_in_state(state, id, receiver);
        }
        runmat_value::GraphicsGridChild::UiAxes(index) => {
            return super::app_axes::layout_cell_in_state(state, index, receiver);
        }
    };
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

#[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
fn modern_class(kind: AppControlKind) -> runmat_types::StaticClassIdentity {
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
        AppControlKind::RadioButton { .. }
        | AppControlKind::Slider
        | AppControlKind::ListBox
        | AppControlKind::PopupMenu => UI_CONTROL,
        AppControlKind::TextEditField => UI_EDIT_FIELD,
        AppControlKind::NumericEditField => UI_NUMERIC_EDIT_FIELD,
    }
}

fn graphics_type(class: runmat_types::StaticClassIdentity) -> &'static str {
    runmat_types::standard::app_control_graphics_type(class)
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
        AppControlKind::TextEditField | AppControlKind::NumericEditField => {
            Some(GraphicsCallbackKind::AppEditorInput)
        }
        AppControlKind::StateButton { .. }
        | AppControlKind::CheckBox { .. }
        | AppControlKind::RadioButton { .. }
        | AppControlKind::Slider
        | AppControlKind::ListBox
        | AppControlKind::PopupMenu => Some(GraphicsCallbackKind::AppButtonValueChanged),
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
        && state.app_controls.get(&slot).is_some_and(|entry| {
            entry.receiver.shares_lease(control)
                && (!role.is_app_editor() || entry.properties.edit_field.is_some())
                // HitTest 'off': presses never select the control.
                && (role != GraphicsCallbackKind::AppControlButtonDown
                    || entry
                        .properties
                        .classic_range
                        .is_none_or(|range| range.hit_test))
        })
        && state.figure.app_control_frames().iter().any(|frame| {
            frame.slot == slot
                && (role.is_app_control_input()
                    || radio_group::group_slot(
                        state.figure.app_control_frames(),
                        frame.kind,
                        frame.parent_slot,
                    )
                    .is_none())
                && (action_role(frame.kind) == Some(role)
                    || (role.is_app_control_input()
                        && state.app_controls.get(&slot).is_some_and(|entry| {
                            entry.class == runmat_types::standard::UI_CONTROL
                        }))
                    // A panel or button group runs ButtonDownFcn on a press
                    // on its body (R2026a Panel ButtonDownFcn).
                    || (matches!(
                        role,
                        GraphicsCallbackKind::AppControlButtonDown
                            | GraphicsCallbackKind::AppPanelSizeChanged
                            | GraphicsCallbackKind::AppPanelResize
                    ) && frame.kind.has_container_callbacks())
                    || (role == GraphicsCallbackKind::AppEditorDraft && frame.kind.is_edit_field()))
                && (!activating
                    || ((frame.takes_input()
                        || matches!(
                            role,
                            GraphicsCallbackKind::AppControlButtonDown
                                | GraphicsCallbackKind::AppPanelSizeChanged
                                | GraphicsCallbackKind::AppPanelResize
                        ))
                        && (visible_in_hierarchy(state.figure.app_control_frames(), slot)
                            // PickableParts 'all': an invisible uicontrol in a
                            // visible parent takes ButtonDownFcn presses.
                            || (role == GraphicsCallbackKind::AppControlButtonDown
                                && frame.classic_input.pick_invisible
                                && frame.parent_slot.is_none_or(|parent| {
                                    visible_in_hierarchy(state.figure.app_control_frames(), parent)
                                })))))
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

/// Interruptible and BusyAction of a classic uicontrol, read by the callback
/// dispatcher from the exact live control in its original session. Other
/// controls have no policy (None): the dispatcher uses the defaults.
#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
pub(crate) fn callback_execution_policy(
    runtime: &RuntimeContext,
    control: &GraphicsReceiverRef,
) -> Option<super::app_menu::CallbackExecutionPolicy> {
    let GraphicsReceiverKind::AppControl { figure, slot } = control.kind() else {
        return None;
    };
    let _scope = runtime.enter();
    let guard = registry();
    let entry = guard
        .figures
        .get(&FigureHandle::from(figure))?
        .app_controls
        .get(&slot)
        .filter(|entry| {
            entry.receiver.shares_lease(control) && entry.owner == runtime.local_identity()
        })?;
    if entry.class != runmat_types::standard::UI_CONTROL {
        if !component_policy_applies(entry.class) {
            return None;
        }
        return Some(super::app_menu::CallbackExecutionPolicy {
            interruptible: entry.properties.interruptible.unwrap_or(true),
            cancel_when_busy: entry.properties.busy_cancel.unwrap_or(false),
        });
    }
    let range = entry.properties.classic_range.unwrap_or_default();
    Some(super::app_menu::CallbackExecutionPolicy {
        interruptible: range.interruptible,
        cancel_when_busy: range.busy_cancel,
    })
}

/// UI components that keep Interruptible and BusyAction in the component
/// fields. Classic controls, panels, button groups and grid layouts keep
/// their own.
fn component_policy_applies(class: runmat_types::StaticClassIdentity) -> bool {
    use runmat_types::standard::{UI_BUTTON_GROUP, UI_CONTROL, UI_GRID_LAYOUT, UI_PANEL};
    ![UI_CONTROL, UI_PANEL, UI_BUTTON_GROUP, UI_GRID_LAYOUT].contains(&class)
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
    let parent = select_control_parent_for_class(runtime, parent, frame.kind, None, NAME)?;
    create_with_action(
        runtime,
        &work,
        parent,
        PreparedControl {
            class: modern_class(frame.kind),
            frame,
            properties: ControlProperties::default(),
            action: None,
            draft_action: None,
            input_actions: Vec::new(),
            position_supplied: false,
            context_menu: None,
        },
        NAME,
    )
    .await
}

fn select_control_parent_for_class(
    runtime: &RuntimeContext,
    parent: &Value,
    kind: AppControlKind,
    class: Option<runmat_types::StaticClassIdentity>,
    name: &'static str,
) -> BuiltinResult<SelectedAppFigure> {
    let capture = |selection| {
        SelectedAppFigure::capture_child_parent_for_class(selection, runtime, kind, class, name)
    };
    if let Some(parent) = super::super::properties::select_graphics_property(parent, name)? {
        #[cfg(any(test, feature = "app-ui"))]
        if matches!(
            parent.receiver().kind(),
            GraphicsReceiverKind::AppControl { .. }
        ) {
            lifecycle::require_live(runtime, &parent, name)?;
        }
        return capture(parent);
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
        let parent = capture(selection)?;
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

#[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
struct PreparedControl {
    class: runmat_types::StaticClassIdentity,
    frame: AppControlFrame,
    properties: ControlProperties,
    action: Option<activation::PreparedAction>,
    draft_action: Option<activation::PreparedAction>,
    /// Classic ButtonDownFcn, KeyPressFcn and KeyReleaseFcn.
    input_actions: Vec<activation::PreparedAction>,
    position_supplied: bool,
    #[cfg(any(
        test,
        all(
            feature = "app-ui",
            any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            )
        )
    ))]
    context_menu: Option<GraphicsPropertySelection>,
}

#[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
fn prepare_control_entry(
    runtime: &RuntimeContext,
    figure: FigureHandle,
    class: runmat_types::StaticClassIdentity,
    slot: u32,
    has_grid_layout: bool,
    properties: ControlProperties,
    name: &'static str,
) -> BuiltinResult<(RootedValue, Entry)> {
    let (receiver, lifetime) = graphics_receiver::issue_app_control_receiver(
        runtime.app_control_receivers(),
        figure,
        slot,
    )
    .map_err(|source| map_figure_error(name, source.into()))?;
    let layout = has_grid_layout
        .then(|| {
            new_layout_entry(
                runtime,
                figure,
                runmat_value::GraphicsGridChild::AppControl(slot),
                name,
            )
        })
        .transpose()?;
    let _enter = runtime.enter();
    let value = graphics_receiver::materialize_receiver_object(class, receiver.clone())
        .map_err(|source| plotting_error_with_source(name, source.to_string(), source))?;
    let rooted = RootedValue::new(value).map_err(|source| source.into_runtime_error())?;
    let receiver_value =
        callbacks::retain_value_in_context(Some(runtime), rooted.value().clone(), name)?;
    Ok((
        rooted,
        Entry {
            #[cfg(any(
                test,
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            context_menu: None,
            receiver_lifetime: Some(lifetime),
            receiver,
            class,
            owner: runtime.local_identity(),
            app_data: AppData::default(),
            receiver_value,
            layout,
            action: None,
            editor_draft: None,
            input_actions: Default::default(),
            #[cfg(any(
                test,
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            presented_size: None,
            properties,
            #[cfg(any(test, feature = "app-ui"))]
            deletion: lifecycle::Deletion::default(),
            #[cfg(any(
                test,
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            waiters: wait::ControlWaiters::default(),
        },
    ))
}

#[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
async fn create_with_action(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    parent: SelectedAppFigure,
    prepared: PreparedControl,
    name: &'static str,
) -> BuiltinResult<RootedValue> {
    let PreparedControl {
        class,
        mut frame,
        action,
        draft_action,
        input_actions,
        properties,
        position_supplied,
        #[cfg(any(
            test,
            all(
                feature = "app-ui",
                any(
                    all(feature = "gui", not(target_arch = "wasm32")),
                    all(feature = "plot-web", target_arch = "wasm32")
                )
            )
        ))]
        context_menu,
    } = prepared;
    let figure = parent.selection().figure_handle();
    #[cfg(any(
        test,
        all(
            feature = "app-ui",
            any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            )
        )
    ))]
    if let Some(menu) = &context_menu {
        let guard = registry();
        super::app_menu::resolve_control_attachment(&guard, runtime, parent.selection(), menu)?;
    }
    let source = parent.figure();
    let mut frames = source.app_control_frames().to_vec();
    let slot = (0..runmat_plot::plots::app_control::MAX_APP_CONTROLS_PER_FIGURE as u32)
        .find(|slot| !frames.iter().any(|frame| frame.slot == *slot))
        .ok_or_else(|| failure(name, "control limit reached"))?;
    frame.slot = slot;
    frame.parent_slot = parent.parent_slot();
    let grouped_radio = radio_group::select_default(&frames, &mut frame);
    grid::attach(source, &mut frames, &mut frame, position_supplied, name)?;
    if !frame.is_valid() {
        return Err(failure(
            name,
            "control properties are outside the admitted bounds",
        ));
    }
    let has_grid_layout = frame.grid_cell.is_some();
    frames.push(frame);
    reconcile_tab_selection(&mut frames);
    let (service, candidate) = admit(runtime, work, parent.selection(), source, frames, name)?;
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    retirement.arm();
    let (rooted, entry) = prepare_control_entry(
        runtime,
        figure,
        class,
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
    if grouped_radio.is_some() {
        work.check_invocation()?;
    }
    let scene = {
        let mut guard = registry();
        let selected = parent.into_current(&guard, name)?;
        #[cfg(any(
            test,
            all(
                feature = "app-ui",
                any(
                    all(feature = "gui", not(target_arch = "wasm32")),
                    all(feature = "plot-web", target_arch = "wasm32")
                )
            )
        ))]
        let entry = {
            let mut entry = entry;
            if let Some(menu) = &context_menu {
                entry.context_menu = Some(super::app_menu::resolve_control_attachment(
                    &guard, runtime, &selected, menu,
                )?);
            }
            entry
        };
        let state = selected
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
        if state.app_controls.contains_key(&slot) {
            return Err(failure(
                name,
                "app control slot selected before publication",
            ));
        }
        if let Some(group) = grouped_radio {
            radio_group::validate_members(state, runtime, group, name)?;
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
    for action in [action, draft_action]
        .into_iter()
        .flatten()
        .chain(input_actions)
    {
        activation::install(runtime, receiver.clone(), action, name)?;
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
        if matches_control(control.entry.class) {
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
    if name.is_some_and(|name| name.eq_ignore_ascii_case("SelectedObject")) {
        return radio_group::read(runtime, &work, selection, builtin);
    }
    #[cfg(any(test, feature = "app-ui"))]
    if let Some(name) = name {
        if let Some(value) = lifecycle::read(runtime, selection, name, builtin)? {
            work.check()?;
            return Ok(value);
        }
    }
    let (
        class,
        frame,
        action,
        label_value,
        parent,
        measured_geometry,
        classic_range,
        figure_theme,
        parent_size,
    ) = {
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
        if let Some(name) = name.filter(|_| {
            control.frame.kind.is_edit_field()
                && control.entry.class != runmat_types::standard::UI_CONTROL
        }) {
            work.check()?;
            if let Some(value) = control
                .entry
                .properties
                .edit_field
                .as_ref()
                .ok_or_else(|| failure(builtin, "control has no selected edit-field state"))?
                .property(&name.to_ascii_lowercase())?
            {
                return Ok(value);
            }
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
        let classic_parent_size = classic::parent_size(state, frame.parent_slot);
        let entry = &state.app_controls[&slot];
        if component_policy_applies(entry.class) && !frame.kind.has_panel_body() {
            match name.map(str::to_ascii_lowercase).as_deref() {
                Some("interruptible") => {
                    return Ok(Value::Bool(entry.properties.interruptible.unwrap_or(true)))
                }
                Some("busyaction") => {
                    let cancel = entry.properties.busy_cancel.unwrap_or(false);
                    return Ok(Value::CharArray(runmat_value::CharArray::new_row(
                        if cancel { "cancel" } else { "queue" },
                    )));
                }
                _ => {}
            }
        }
        // GridLayout BusyAction: stored with the grid's own properties; its
        // Interruptible lives with its CreateFcn/DeleteFcn lifecycle.
        if entry.class == runmat_types::standard::UI_GRID_LAYOUT
            && name.is_some_and(|name| name.eq_ignore_ascii_case("BusyAction"))
        {
            let cancel = entry.properties.busy_cancel.unwrap_or(false);
            return Ok(Value::CharArray(runmat_value::CharArray::new_row(
                if cancel { "cancel" } else { "queue" },
            )));
        }
        let action = if name.is_some_and(|name| name.eq_ignore_ascii_case("ValueChangingFcn")) {
            &entry.editor_draft
        } else if let Some(index) = name
            .and_then(activation::input_role)
            .and_then(activation::input_index)
        {
            &entry.input_actions[index]
        } else {
            &entry.action
        };
        let label_value = match name {
            Some(name) if name.eq_ignore_ascii_case("text") => entry.properties.text.clone(),
            Some(name)
                if entry.class == runmat_types::standard::UI_CONTROL
                    && name.eq_ignore_ascii_case("string") =>
            {
                entry.properties.text.clone()
            }
            Some(name)
                if name.eq_ignore_ascii_case("tooltip")
                    || (entry.class == runmat_types::standard::UI_CONTROL
                        && name.eq_ignore_ascii_case("tooltipstring")) =>
            {
                entry.properties.tooltip.clone()
            }
            Some(name) if name.eq_ignore_ascii_case("userdata") => {
                entry.properties.user_data.clone()
            }
            Some(name)
                if name.eq_ignore_ascii_case("icon")
                    || (entry.class == runmat_types::standard::UI_CONTROL
                        && name.eq_ignore_ascii_case("cdata")) =>
            {
                entry.properties.icon.clone()
            }
            _ => None,
        };
        (
            entry.class,
            frame,
            action
                .as_ref()
                .and_then(|action| action.token.clone())
                .or_else(|| {
                    name.filter(|name| name.eq_ignore_ascii_case("Callback"))
                        .and(entry.properties.parked_callback.clone())
                }),
            label_value,
            parent,
            measured_geometry,
            entry.properties.classic_range.unwrap_or_default(),
            state.figure.theme_mode,
            classic_parent_size,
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
    if frame.kind.has_container_callbacks() {
        if let Some(value) = panel::read(&frame, &classic_range, parent_size, name, builtin)? {
            work.check()?;
            selection
                .ensure_current()
                .map_err(|error| map_figure_error(builtin, error))?;
            return Ok(value);
        }
        if let Some(value) = tabs::read_in_units(
            selection,
            &frame,
            classic_range.units,
            parent_size,
            name,
            builtin,
        )? {
            return Ok(value);
        }
    }
    if class == runmat_types::standard::UI_CONTROL {
        if let Some(value) = classic::read(
            &frame,
            &classic_range,
            parent_size,
            label_value.as_ref(),
            runtime,
            name,
            builtin,
        )? {
            work.check()?;
            selection
                .ensure_current()
                .map_err(|error| map_figure_error(builtin, error))?;
            return Ok(value);
        }
    }
    let value = match name.to_ascii_lowercase().as_str() {
        "style" if class == runmat_types::standard::UI_CONTROL => {
            Value::CharArray(runmat_value::CharArray::new_row(
                classic::style_name(frame.kind)
                    .ok_or_else(|| failure(builtin, "unsupported classic control style"))?,
            ))
        }
        "string" if class == runmat_types::standard::UI_CONTROL => match label_value {
            Some(value) => value
                .resolve_in_context(Some(runtime))
                .ok_or_else(|| failure(builtin, "control String belongs to a retired runtime"))?,
            None => Value::CharArray(runmat_value::CharArray::new_row(&frame.text)),
        },
        "callback"
            if class == runmat_types::standard::UI_CONTROL
                && classic::supports_callback(frame.kind) =>
        {
            match action {
                Some(action) => activation::read_action(runtime, Some(action))?,
                None => Value::CharArray(runmat_value::CharArray::new_row("")),
            }
        }
        // A classic text control reads the Callback it holds unregistered.
        "callback" if class == runmat_types::standard::UI_CONTROL => {
            activation::read_action(runtime, action)?
        }
        "buttondownfcn" | "keypressfcn" | "keyreleasefcn"
            if class == runmat_types::standard::UI_CONTROL =>
        {
            activation::read_action(runtime, action)?
        }
        "buttondownfcn" | "sizechangedfcn" if frame.kind.has_container_callbacks() => {
            activation::read_action(runtime, action)?
        }
        "resizefcn" if frame.kind.has_panel_body() => activation::read_action(runtime, action)?,
        "min" if class == runmat_types::standard::UI_CONTROL && classic::has_range(frame.kind) => {
            Value::Num(classic_range.min)
        }
        "max" if class == runmat_types::standard::UI_CONTROL && classic::has_range(frame.kind) => {
            Value::Num(classic_range.max)
        }
        "layout" if frame.kind != AppControlKind::Tab => {
            grid::layout_value(runtime, selection, builtin)?
        }
        property @ ("text" | "tooltip" | "userdata")
            if frame.kind.has_styled_text()
                || (property != "text" && frame.kind.has_text_style())
                || (property == "tooltip" && frame.kind.has_tooltip_only())
                || (property == "userdata" && frame.kind.keeps_container_user_data()) =>
        {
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
        "icon" if button::has_icon(class, frame.kind) => match label_value {
            Some(value) => value
                .resolve_in_context(Some(runtime))
                .ok_or_else(|| failure(builtin, "control value belongs to a retired runtime"))?,
            None => Value::CharArray(runmat_value::CharArray::new_row("")),
        },
        "iconalignment" if button::has_icon(class, frame.kind) => Value::CharArray(
            runmat_value::CharArray::new_row(frame.icon_alignment.as_str()),
        ),
        "text" if !frame.kind.accepts_children() => Value::string(frame.text),
        "title" if frame.kind.has_panel_title() => Value::string(frame.text),
        "parent" => match parent {
            Some(parent) => parent
                .resolve_in_context(Some(runtime))
                .ok_or_else(|| failure(builtin, "app parent retired"))?,
            None => graphics_receiver::graphics_receiver_object_in_context(
                selection.figure_receiver().clone(),
                Some(runtime),
            )
            .map_err(|source| plotting_error_with_source(builtin, source.to_string(), source))?
            .ok_or_else(|| failure(builtin, "app parent retired"))?,
        },
        "position" | "outerposition" if frame.kind != AppControlKind::Tab => Value::Tensor(
            Tensor::new(frame.position.to_vec(), vec![1, 4])
                .map_err(|_| failure(builtin, "control position cannot be materialized"))?,
        ),
        "innerposition"
            if frame.kind.has_matching_inner_position()
                || (frame.kind.is_edit_field() && class != runmat_types::standard::UI_CONTROL) =>
        {
            Value::Tensor(
                Tensor::new(frame.position.to_vec(), vec![1, 4])
                    .map_err(|_| failure(builtin, "control position cannot be materialized"))?,
            )
        }
        "type" => Value::CharArray(runmat_value::CharArray::new_row(graphics_type(class))),
        "fontsize"
            if !matches!(frame.kind, AppControlKind::Tab | AppControlKind::GridLayout)
                && !frame.kind.has_tab_header() =>
        {
            Value::Num(frame.points)
        }
        // Check boxes and radio buttons read the theme text color until
        // FontColor is set. Buttons paint their text on a theme button face
        // and read `[]`; setting `[]` back keeps the theme color.
        "fontcolor"
            if frame.kind.takes_interpreter()
                && !frame.kind.is_button()
                && class != runmat_types::standard::UI_CONTROL =>
        {
            let rgb = frame.font_color.unwrap_or_else(|| {
                current_plot_theme_config()
                    .for_figure(figure_theme)
                    .text_srgb()
                    .map(|channel| f64::from(channel) / 255.0)
            });
            work.check()?;
            selection
                .ensure_current()
                .map_err(|error| map_figure_error(builtin, error))?;
            return color(Some(rgb), builtin);
        }
        "fontcolor" if !frame.kind.accepts_children() => color(frame.font_color, builtin)?,
        "foregroundcolor"
            if frame.kind.has_panel_title()
                || matches!(frame.kind, AppControlKind::RadioButton { .. })
                || frame.kind.has_choice() =>
        {
            color(frame.font_color, builtin)?
        }
        "backgroundcolor" if frame.grid_background_from_theme => {
            let rgb = frame.grid_background(|| {
                current_plot_theme_config()
                    .for_figure(figure_theme)
                    .container_background_srgb()
            });
            work.check()?;
            selection
                .ensure_current()
                .map_err(|error| map_figure_error(builtin, error))?;
            return color(rgb, builtin);
        }
        "backgroundcolor"
            if frame.kind == AppControlKind::Label && frame.background_color.is_none() =>
        {
            Value::CharArray(runmat_value::CharArray::new_row("none"))
        }
        "backgroundcolor" if !frame.kind.has_tab_header() => {
            color(frame.background_color, builtin)?
        }
        "visible" if frame.kind != AppControlKind::Tab => Value::Bool(frame.visible),
        "enable"
            if frame.kind.is_pressable()
                || frame.kind == AppControlKind::Label
                || frame.kind.is_edit_field() =>
        {
            Value::Bool(frame.enabled)
        }
        "editable" if class != runmat_types::standard::UI_CONTROL && frame.kind.is_edit_field() => {
            Value::Bool(!frame.read_only)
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
        "verticalalignment" if frame.kind.is_button() || frame.kind == AppControlKind::Label => {
            Value::CharArray(runmat_value::CharArray::new_row(
                frame.label_text_style.vertical_alignment.as_str(),
            ))
        }
        "interpreter"
            if class != runmat_types::standard::UI_CONTROL && frame.kind.takes_interpreter() =>
        {
            Value::CharArray(runmat_value::CharArray::new_row(
                frame
                    .label_text_style
                    .interpreter
                    .unwrap_or(runmat_plot::plots::text_markup::TextInterpreter::None)
                    .as_str(),
            ))
        }
        "fontangle" if frame.kind.has_text_style() => Value::CharArray(
            runmat_value::CharArray::new_row(if frame.label_text_style.italic {
                "italic"
            } else {
                "normal"
            }),
        ),
        "fontweight" if frame.kind.has_text_style() => Value::CharArray(
            runmat_value::CharArray::new_row(frame.label_text_style.font_weight.as_str()),
        ),
        "fontname" if frame.kind.has_text_style() => {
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
        "value" if frame.kind.has_choice() => {
            choice::value(&frame).ok_or_else(|| failure(builtin, "control has no choice state"))?
        }
        "sliderstep" if class == runmat_types::standard::UI_CONTROL => choice::slider_step(&frame)
            .unwrap_or_else(|| {
                Value::Tensor(
                    Tensor::new(classic_range.slider_step.to_vec(), vec![1, 2])
                        .expect("two-element row"),
                )
            }),
        "listboxtop" if class == runmat_types::standard::UI_CONTROL => choice::listbox_top(&frame)
            .unwrap_or(Value::Num(f64::from(classic_range.listbox_top) + 1.0)),
        "value" => match frame.kind.value() {
            Some(value) if class == runmat_types::standard::UI_CONTROL => {
                Value::Num(classic_range.value(value))
            }
            Some(value) => Value::Bool(value),
            None if class == runmat_types::standard::UI_CONTROL => {
                Value::Num(classic_range.stored_value)
            }
            _ => return Err(failure(builtin, "this control has no Value property")),
        },
        "buttonpushedfcn" if frame.kind == AppControlKind::PushButton => {
            activation::read_action(runtime, action)?
        }
        "valuechangedfcn"
            if language::callback_matches("ValueChangedFcn", frame.kind)
                && (!frame.kind.is_edit_field() || class != runmat_types::standard::UI_CONTROL) =>
        {
            if matches!(frame.kind, AppControlKind::CheckBox { .. }) && action.is_none() {
                Value::Tensor(Tensor::zeros(vec![0, 0]))
            } else {
                activation::read_action(runtime, action)?
            }
        }
        "valuechangingfcn"
            if frame.kind.is_edit_field() && class != runmat_types::standard::UI_CONTROL =>
        {
            activation::read_action(runtime, action)?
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

pub(super) type UpdatedFrame = (
    std::rc::Rc<dyn RuntimeGraphicsPresentationService>,
    RuntimeGraphicsScene,
);

pub(super) async fn complete_update(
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
    grid::preserve_occupied_tracks(&source, &mut frame, original);
    grid::validate_placement(frames, &frame, name)?;
    if !frame.is_valid() {
        return Err(failure(
            name,
            "control properties are outside the admitted bounds",
        ));
    }
    let grouped_selection = radio_group::changed_selection(frames, original, &frame, name)?;
    if &frame == original {
        work.check()?;
        if properties.has_replacement() {
            // Commit nonvisual values under the same selection and callback
            // authority as a scene edit, without publishing a new frame.
            #[cfg(any(
                test,
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            let wakeups;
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
                #[cfg(any(
                    test,
                    all(feature = "gui", not(target_arch = "wasm32")),
                    all(feature = "plot-web", target_arch = "wasm32")
                ))]
                let before = entry.waiters.capture_language(&entry.properties);
                let displaced = properties.replace_present(&mut entry.properties);
                // Tag and HandleVisibility commit without a scene successor;
                // their waiters latch here, under the same registry guard.
                #[cfg(any(
                    test,
                    all(feature = "gui", not(target_arch = "wasm32")),
                    all(feature = "plot-web", target_arch = "wasm32")
                ))]
                {
                    wakeups = before.map(|before| {
                        entry.waiters.latch_commit(
                            original,
                            &before,
                            original,
                            &entry.properties,
                            entry.class == runmat_types::standard::UI_CONTROL,
                        )
                    });
                }
                displaced
            };
            #[cfg(any(
                test,
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            if let Some(wakeups) = wakeups {
                wakeups.wake();
            }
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
    if let Some(group) = grouped_selection {
        radio_group::clear_siblings(&mut frames, group, slot);
    }
    let (service, candidate) = admit(runtime, work, selection, &source, frames, name)?;
    if defer_paint {
        stage_successor_for_flush(runtime, work, service.as_ref(), selection, name)?;
    }
    work.check()?;
    if grouped_selection.is_some() {
        work.check_invocation()?;
    }
    let (scene, displaced) = commit_control_update(
        runtime,
        work,
        selection,
        &source,
        candidate,
        |_, _, _| Ok(()),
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
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    source: &FigureOwner,
    candidate: Figure,
    validate: impl FnOnce(&PlotRegistry, &FigureState, u32) -> BuiltinResult<()>,
    name: &'static str,
    replace_entry: impl FnOnce(&mut Entry) -> T,
) -> BuiltinResult<(RuntimeGraphicsScene, T)> {
    let mut guard = registry();
    let state = selection
        .validate(&guard)
        .map_err(|error| map_figure_error(name, error))?;
    let slot = owned_slot(runtime, selection, state, name)?;
    #[cfg(any(test, feature = "app-ui"))]
    if !lifecycle::admits_live_control_mutation(state, slot) {
        return Err(failure(name, "control is being deleted"));
    }
    if !FigureOwner::ptr_eq(&state.figure.snapshot(), source) {
        return Err(failure(name, "app figure changed during control update"));
    }
    validate(&guard, state, slot)?;
    let frames = source.app_control_frames();
    if let Some(group) = frames
        .iter()
        .find(|frame| frame.slot == slot)
        .and_then(|frame| radio_group::group_slot(frames, frame.kind, frame.parent_slot))
    {
        radio_group::validate_members(state, runtime, group, name)?;
    }
    let figure = selection.figure_handle();
    let parent = selection.figure_receiver();
    let predecessor = state.scene_lease.clone();
    let mutation = admitted_mutation(runtime, selection, state, name)?;
    // All host calls finish before this lock. Check the original invocation
    // at publication without consulting the allocation provider again.
    work.check_invocation()?;
    let state = get_state_mut(&mut guard, figure);
    let entry = state
        .app_controls
        .get_mut(&slot)
        .expect("selected control exists under the registry guard");
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    let language_before = entry.waiters.capture_language(&entry.properties);
    let old = replace_entry(entry);
    let scene = publish_with_successor(state, candidate, figure, parent, mutation, &predecessor);
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    let wakeups = latch_control_waiters(
        state,
        source,
        scene.figure(),
        language_before.map(|language| (slot, language)),
    );
    drop(guard);
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    for wakeups in wakeups {
        wakeups.wake();
    }
    Ok((scene, old))
}

#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
/// Latches the waiters of every control whose committed frame changed. The
/// updated control's language properties were replaced before this call, so
/// its caller passes the snapshot taken before the replacement; that control
/// latches even when its frame is unchanged.
fn latch_control_waiters(
    state: &mut FigureState,
    before: &Figure,
    after: &Figure,
    updated: Option<(u32, wait::LanguageSnapshot)>,
) -> Vec<wait::ControlWakeups> {
    let mut ready = Vec::new();
    let mut original = [None; runmat_plot::plots::app_control::MAX_APP_CONTROLS_PER_FIGURE];
    for frame in before.app_control_frames() {
        original[frame.slot as usize] = Some(frame);
    }
    let (updated_slot, mut updated_language) = match updated {
        Some((slot, language)) => (Some(slot), Some(language)),
        None => (None, None),
    };
    for frame in after.app_control_frames() {
        let Some(entry) = state
            .app_controls
            .get_mut(&frame.slot)
            .filter(|entry| entry.waiters.has_waiters())
        else {
            continue;
        };
        let Some(before) = original[frame.slot as usize] else {
            continue;
        };
        let language_before = if updated_slot == Some(frame.slot) {
            updated_language.take()
        } else if before != frame {
            entry.waiters.capture_language(&entry.properties)
        } else {
            None
        };
        if let Some(language_before) = language_before {
            ready.push(entry.waiters.latch_commit(
                before,
                &language_before,
                frame,
                &entry.properties,
                entry.class == runmat_types::standard::UI_CONTROL,
            ));
        }
    }
    ready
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
        #[cfg(any(test, feature = "app-ui"))]
        Some(GraphicsReceiverKind::Figure { .. }) => {
            return lifecycle::try_delete_retained_figure(runtime, value, NAME).await;
        }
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
        let slot = owned_slot(runtime, &selection, state, NAME)?;
        #[cfg(any(test, feature = "app-ui"))]
        if state.app_controls[&slot].deletion != lifecycle::Deletion::Live {
            return Ok(true);
        }
        (state.figure.snapshot(), slot)
    };
    let before = source.app_control_frames();
    let grouped_member = before
        .iter()
        .find(|frame| frame.slot == slot)
        .and_then(|frame| {
            radio_group::group_slot(before, frame.kind, frame.parent_slot)
                .map(|group| (group, frame.kind.value() == Some(true)))
        });
    if grouped_member.is_some_and(|(_, selected)| selected) {
        return Err(failure(
            NAME,
            "select another direct radio before deleting the selected member",
        ));
    }
    let (frames, slots) = remove_subtree(before, slot);
    let (service, candidate) = admit(runtime, &work, &selection, &source, frames, NAME)?;
    #[cfg(any(test, feature = "app-ui"))]
    let (selection, source, slots, service, candidate, mut cleanup, callback_error) = {
        let Some(actions) = lifecycle::reserve(runtime, &selection, &source, &slots, NAME)? else {
            return Ok(true);
        };
        let mut cleanup = UnreturnedControl {
            runtime,
            receiver: None,
            parent: selection.figure_receiver().clone(),
        };
        if actions.is_empty() {
            (selection, source, slots, service, candidate, cleanup, None)
        } else {
            cleanup.receiver = Some(selection.receiver().clone());
            let callback_error =
                lifecycle::run_deletion_callbacks(runtime, &work, actions, NAME).await?;
            let selection = GraphicsPropertySelection::capture(selection.receiver().clone())
                .map_err(|cause| map_figure_error(NAME, cause))?;
            let (source, slot) = selected_control_source(runtime, &selection, NAME)?;
            let (frames, slots) = remove_subtree(source.app_control_frames(), slot);
            let (service, candidate) = admit(runtime, &work, &selection, &source, frames, NAME)?;
            (
                selection,
                source,
                slots,
                service,
                candidate,
                cleanup,
                callback_error,
            )
        }
    };
    let defer_paint = runtime.graphics_callback_mutation().is_some();
    if defer_paint {
        stage_successor_for_flush(runtime, &work, service.as_ref(), &selection, NAME)?;
    }
    if grouped_member.is_some() {
        work.check_invocation()?;
    }
    let ((retired, retired_tables), scene) = {
        let mut guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|error| map_figure_error(NAME, error))?;
        if !FigureOwner::ptr_eq(&state.figure.snapshot(), &source) {
            return Err(failure(NAME, "app figure changed during removal"));
        }
        owned_slot(runtime, &selection, state, NAME)?;
        if let Some((group, _)) = grouped_member {
            radio_group::validate_members(state, runtime, group, NAME)?;
        }
        let figure = selection.figure_handle();
        let mutation = admitted_mutation(runtime, &selection, state, NAME)?;
        let predecessor = state.scene_lease.clone();
        let axes = super::app_axes::grid_children_to_retire(&state.figure, &slots);
        work.check_invocation()?;
        if !axes.is_empty() {
            super::clear_axes::retire_registered_axes(&mut guard, figure, &axes);
        }
        let state = get_state_mut(&mut guard, figure);
        if !axes.is_empty() {
            state.active_axes = candidate.active_axes_index;
        }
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
    #[cfg(any(test, feature = "app-ui"))]
    let _ = cleanup.receiver.take();
    release_entries(runtime, retired);
    drop(retired_tables);
    let mut table_retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    table_retirement.arm();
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
    #[cfg(any(test, feature = "app-ui"))]
    if let Some(cause) = callback_error {
        return Err(cause);
    }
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

fn retire_subtree(
    state: &mut FigureState,
    slots: &[u32],
) -> (Vec<Entry>, Vec<super::app_table::AppTableEntry>) {
    let figure = &state.figure;
    let tables = state
        .ui_table_receivers
        .extract_if(|id, _| {
            figure.ui_tables().iter().any(|table| {
                table.id() == *id
                    && table
                        .grid_placement()
                        .is_some_and(|parent| slots.contains(&parent.parent_slot))
            })
        })
        .map(|(_, entry)| entry)
        .collect();
    let controls = slots
        .iter()
        .filter_map(|slot| {
            let mut entry = state.app_controls.remove(slot)?;
            entry.retire_receiver();
            entry.revoke_actions_for_source_deletion();
            Some(entry)
        })
        .collect();
    (controls, tables)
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
        | GraphicsReceiverKind::GridLayoutOptions {
            child: runmat_value::GraphicsGridChild::AppControl(slot),
            ..
        } => slot,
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
    mut frames: Vec<AppControlFrame>,
    name: &'static str,
) -> BuiltinResult<(std::rc::Rc<dyn RuntimeGraphicsPresentationService>, Figure)> {
    let service = runtime
        .service_ports()
        .require_graphics_presentation(name)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?
        .clone();
    source.reconcile_app_grid_order(&mut frames);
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
    candidate.prune_ui_table_grid_children(&frames);
    let retired_axes = source
        .app_grid_axes()
        .filter_map(|(index, placement)| {
            (!frames
                .iter()
                .any(|frame| frame.slot == placement.parent_slot))
            .then_some(index)
        })
        .collect::<Vec<_>>();
    for index in retired_axes {
        candidate.retire_axes(index);
    }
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

pub(super) fn stage_successor_for_flush(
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

pub(super) fn admitted_mutation(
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

pub(super) fn publish_with_successor(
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

pub(super) fn notify_current(scene: &RuntimeGraphicsScene) {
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

pub(super) async fn present(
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

#[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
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
        let (entries, tables, wakeups) = {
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
            let original = state.figure.snapshot();
            let before = original.app_control_frames();
            let (mut frames, slots) = remove_subtree(before, slot);
            if let Some(group) = before
                .iter()
                .find(|frame| frame.slot == slot)
                .and_then(|frame| radio_group::group_slot(before, frame.kind, frame.parent_slot))
            {
                radio_group::restore_failed_insert(&mut frames, group);
            }
            let axes = super::app_axes::grid_children_to_retire(&state.figure, &slots);
            if !axes.is_empty() {
                super::clear_axes::retire_registered_axes(&mut guard, figure, &axes);
            }
            let state = get_state_mut(&mut guard, figure);
            let entries = retire_subtree(state, &slots);
            state.figure.prune_ui_table_grid_children(&frames);
            state.figure.reconcile_app_grid_order(&mut frames);
            state
                .figure
                .replace_app_control_frames(frames)
                .expect("a subset of the retained frames");
            if !axes.is_empty() {
                state.active_axes = state.figure.active_axes_index;
            }
            state.revision = state.revision.wrapping_add(1);
            let restored = state.figure.snapshot();
            #[cfg(any(
                test,
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            let wakeups = latch_control_waiters(state, &original, &restored, None);
            #[cfg(not(any(
                test,
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            )))]
            let wakeups: Vec<std::convert::Infallible> = {
                let _ = (&original, &restored);
                Vec::new()
            };
            let (entries, tables) = entries;
            (entries, tables, wakeups)
        };
        release_entries(self.runtime, entries);
        drop(tables);
        #[cfg(any(
            test,
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        ))]
        for wakeups in wakeups {
            wakeups.wake();
        }
        #[cfg(not(any(
            test,
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        )))]
        drop(wakeups);
        let mut table_retirement = callbacks::retire_revoked_values_on_exit(Some(self.runtime));
        table_retirement.arm();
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

pub(super) fn color(value: Option<[f64; 3]>, name: &'static str) -> BuiltinResult<Value> {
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
#[cfg(test)]
pub(super) use tests::Host as AppControlTestHost;
