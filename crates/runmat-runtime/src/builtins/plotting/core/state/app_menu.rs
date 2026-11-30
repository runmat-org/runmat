//! The exact Figure owns menu objects. Canvas scene leases fence input and
//! presentation; public menu constructors and properties remain gated.

use super::*;
use crate::builtins::plotting::coordinate_admission::CoordinateWork;
use crate::builtins::plotting::style::GraphicsHandleVisibility;
use crate::context::RuntimeContext;
use runmat_types::standard::{UI_CONTEXT_MENU, UI_MENU};
use runmat_value::Value;

#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(any(test, feature = "app-ui")), allow(dead_code))]
pub(super) enum Role {
    Item,
    Context,
}

impl Role {
    pub(super) fn class(self) -> runmat_types::StaticClassIdentity {
        match self {
            Self::Item => UI_MENU,
            Self::Context => UI_CONTEXT_MENU,
        }
    }

    fn type_name(self) -> &'static str {
        match self {
            Self::Item => "uimenu",
            Self::Context => "uicontextmenu",
        }
    }
}

#[derive(Clone, PartialEq)]
struct Fields {
    text: String,
    tooltip: String,
    foreground: Option<[f64; 3]>,
    accelerator: Option<char>,
    tag: String,
    visibility: GraphicsHandleVisibility,
    visible: bool,
    enabled: bool,
    checked: bool,
    separator: bool,
    interruptible: bool,
    busy_cancel: bool,
}

impl Default for Fields {
    fn default() -> Self {
        Self {
            text: String::new(),
            tooltip: String::new(),
            foreground: None,
            accelerator: None,
            tag: String::new(),
            visibility: GraphicsHandleVisibility::On,
            visible: true,
            enabled: true,
            checked: false,
            separator: false,
            interruptible: true,
            busy_cancel: false,
        }
    }
}

pub(super) struct Entry {
    pub(super) role: Role,
    receiver: GraphicsReceiverRef,
    slot: u32,
    #[cfg(any(test, feature = "app-ui"))]
    lifetime: runmat_value::GraphicsMenuReceiverOwner,
    pub(super) value: callbacks::GraphicsValueToken,
    parent: GraphicsReceiverRef,
    fields: Fields,
    properties: UserProperties,
    /// getappdata/setappdata values of this menu.
    pub(super) app_data: super::app_data::AppData,
    #[cfg(any(test, feature = "app-ui"))]
    deleting: bool,
    #[cfg(any(test, feature = "app-ui"))]
    deletion_reserved: bool,
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    callback: Option<activation::MenuCallback>,
}

impl Entry {
    fn accepts_input(&self) -> bool {
        #[cfg(any(test, feature = "app-ui"))]
        {
            !self.deletion_reserved
        }
        #[cfg(not(any(test, feature = "app-ui")))]
        {
            true
        }
    }
}

#[derive(Default)]
struct UserProperties {
    tooltip: Option<callbacks::GraphicsValueToken>,
    user_data: Option<callbacks::GraphicsValueToken>,
    #[cfg(any(test, feature = "app-ui"))]
    create: Option<lifecycle::LifecycleAction>,
    #[cfg(any(test, feature = "app-ui"))]
    delete: Option<lifecycle::LifecycleAction>,
}

#[derive(Default)]
pub(super) struct MenuTree {
    /// Per-parent paint order lives here. Parents and children retain their
    /// exact leases even when their relative storage positions change.
    entries: Vec<Entry>,
    #[cfg(any(test, feature = "app-ui"))]
    edit_generation: Option<Arc<std::sync::atomic::AtomicBool>>,
    #[cfg(any(test, feature = "app-ui"))]
    closing: bool,
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    figure_context: Option<GraphicsReceiverRef>,
}

/// Interaction state for one exact Axes receiver. Its menu never survives
/// deletion or becomes owned by another Axes in a reused slot.
#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
#[derive(Debug, Default)]
pub(super) struct AxesContextState {
    menu: Option<GraphicsReceiverRef>,
    disable_hit_test: bool,
    /// `None` is `all` (the R2026a default), `Some(true)` is `visible`,
    /// and `Some(false)` is `none`.
    pickable: Option<bool>,
}

#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
#[derive(Debug, Default)]
pub(super) struct LineContextState {
    menu: Option<GraphicsReceiverRef>,
    disable_hit_test: bool,
    pickability: LinePickability,
}

#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum LinePickability {
    #[default]
    Visible,
    All,
    None,
}

impl MenuTree {
    #[cfg(any(test, feature = "app-ui"))]
    pub(super) fn has_entries(&self) -> bool {
        !self.entries.is_empty()
    }

    #[cfg(any(test, feature = "app-ui"))]
    pub(super) fn bump_edit_generation(&mut self) {
        use std::sync::atomic::{AtomicBool, Ordering};

        if let Some(previous) = self
            .edit_generation
            .replace(Arc::new(AtomicBool::new(true)))
        {
            previous.store(false, Ordering::Release);
        }
    }

    pub(super) fn entry(&self, receiver: &GraphicsReceiverRef) -> Option<&Entry> {
        self.entries
            .iter()
            .find(|entry| entry.receiver.shares_lease(receiver) && entry.value.is_live())
    }

    pub(super) fn entry_mut(&mut self, receiver: &GraphicsReceiverRef) -> Option<&mut Entry> {
        self.entries
            .iter_mut()
            .find(|entry| entry.receiver.shares_lease(receiver) && entry.value.is_live())
    }

    pub(super) fn app_data_mut(&mut self) -> impl Iterator<Item = &mut super::app_data::AppData> {
        self.entries.iter_mut().map(|entry| &mut entry.app_data)
    }
}

#[cfg(any(test, feature = "app-ui"))]
impl Entry {
    pub(super) fn discoverable(
        &self,
        runtime: &RuntimeContext,
        in_callback: bool,
        show_hidden: bool,
    ) -> bool {
        self.value.is_visible_to(Some(runtime))
            && self
                .fields
                .visibility
                .discoverable(in_callback, show_hidden)
    }

    pub(super) fn discovery_candidate(
        &self,
    ) -> (callbacks::GraphicsValueToken, &'static str, String) {
        (
            self.value.clone(),
            self.role.type_name(),
            self.fields.tag.clone(),
        )
    }

    pub(super) fn discovery_value(&self) -> callbacks::GraphicsValueToken {
        self.value.clone()
    }
}

#[cfg(any(test, feature = "app-ui"))]
pub(super) struct MenuDiscoveryGeneration(Option<Arc<std::sync::atomic::AtomicBool>>);

#[cfg(any(test, feature = "app-ui"))]
impl MenuTree {
    pub(super) fn discovery_generation(&self) -> MenuDiscoveryGeneration {
        MenuDiscoveryGeneration(self.edit_generation())
    }

    pub(super) fn matches_discovery_generation(
        &self,
        generation: &MenuDiscoveryGeneration,
    ) -> bool {
        self.unchanged_since(generation.0.as_ref())
    }

    pub(super) fn discovery_children<'a>(
        &'a self,
        parent: &'a GraphicsReceiverRef,
        runtime: &'a RuntimeContext,
        in_callback: bool,
        show_hidden: bool,
    ) -> impl DoubleEndedIterator<Item = &'a Entry> + 'a {
        self.entries.iter().rev().filter(move |entry| {
            entry.parent.shares_lease(parent)
                && entry.discoverable(runtime, in_callback, show_hidden)
        })
    }

    pub(super) fn discovery_children_of_entry<'a>(
        &'a self,
        parent: &'a Entry,
        runtime: &'a RuntimeContext,
        in_callback: bool,
        show_hidden: bool,
    ) -> impl DoubleEndedIterator<Item = &'a Entry> + 'a {
        self.discovery_children(&parent.receiver, runtime, in_callback, show_hidden)
    }
}

/// Revalidate the selected host gesture's local paint binding. Stable Menu
/// handles themselves never grant a slot or access to a presentation scene.
pub(crate) fn matches_paint_slot(
    figure: &GraphicsReceiverRef,
    scene: &GraphicsSceneLease,
    receiver: &GraphicsReceiverRef,
    slot: u32,
) -> bool {
    let guard = registry();
    guard
        .figures
        .get(&FigureHandle::from(scene.figure()))
        .is_some_and(|state| {
            state.scene_lease.shares_lease(scene)
                && state
                    .figure_receiver
                    .as_ref()
                    .is_some_and(|owned| owned.shares_lease(figure))
                && state
                    .app_menus
                    .entry(receiver)
                    .is_some_and(|entry| entry.slot == slot)
        })
}

/// The root opens; an item selects. Both belong to one owning foreground session.
pub(crate) fn owns_action(
    runtime: &RuntimeContext,
    menu: &GraphicsReceiverRef,
    kind: runmat_value::GraphicsCallbackKind,
) -> bool {
    let role = match kind {
        runmat_value::GraphicsCallbackKind::MenuSelected => Role::Item,
        runmat_value::GraphicsCallbackKind::ContextMenuOpening => Role::Context,
        _ => return false,
    };
    let guard = registry();
    let Ok(selection) = GraphicsPropertySelection::capture_in_registry(menu.clone(), &guard) else {
        return false;
    };
    owned_figure(&guard, runtime, &selection, "MenuSelectedFcn").is_ok_and(|state| {
        state
            .app_menus
            .entry(menu)
            .is_some_and(|entry| entry.role == role && entry.value.is_visible_to(Some(runtime)))
    })
}

#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
pub(crate) struct CallbackExecutionPolicy {
    pub(crate) interruptible: bool,
    pub(crate) cancel_when_busy: bool,
}

/// The dispatcher reads the live policy from the exact callback-owning menu
/// in its original session, never from a painted row or numeric coordinate.
#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
pub(crate) fn callback_execution_policy(
    runtime: &RuntimeContext,
    menu: &GraphicsReceiverRef,
) -> Option<CallbackExecutionPolicy> {
    let _scope = runtime.enter();
    let guard = registry();
    let selection = GraphicsPropertySelection::capture_in_registry(menu.clone(), &guard).ok()?;
    let state = selection.validate(&guard).ok()?;
    // A suspended mutation scope cannot make writes. This read may inspect
    // the current policy of another incoming Figure in the same session.
    if state.control_owner != Some(runtime.local_identity())
        || runtime.execution_assignment().is_some()
        || state.figure.geometry_source().is_some()
    {
        return None;
    }
    let entry = state.app_menus.entry(menu)?;
    if !entry.value.is_visible_to(Some(runtime)) {
        return None;
    }
    Some(CallbackExecutionPolicy {
        interruptible: entry.fields.interruptible,
        cancel_when_busy: entry.fields.busy_cancel,
    })
}

pub(super) fn menu_bar_matches(
    state: &FigureState,
    figure: &GraphicsReceiverRef,
    menu_tree: &GraphicsSceneLease,
    menu: &GraphicsReceiverRef,
    activating: bool,
) -> bool {
    let tree = &state.app_menus;
    if !state
        .figure
        .app_menu_bar()
        .is_some_and(|bar| bar.revision().shares_lease(menu_tree))
    {
        return false;
    }
    let mut current = menu;
    for _ in 0..tree.entries.len() {
        let Some(entry) = tree.entry(current) else {
            return false;
        };
        if entry.role != Role::Item
            || (activating
                && !(entry.accepts_input() && entry.fields.enabled && entry.fields.visible))
        {
            return false;
        }
        if entry.parent.shares_lease(figure) {
            return true;
        }
        current = &entry.parent;
    }
    false
}

fn error(builtin: &'static str, detail: &'static str) -> RuntimeError {
    crate::build_runtime_error(detail)
        .with_builtin(builtin)
        .with_identifier("RunMat:graphics:Menu")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn on_off(value: bool) -> &'static str {
    if value {
        "on"
    } else {
        "off"
    }
}

/// `Visible` of a ContextMenu, read from a presented frame. `None` when the
/// selection is not a ContextMenu.
#[cfg(any(test, feature = "app-ui"))]
pub(crate) async fn read_context_visible(
    runtime: Option<&RuntimeContext>,
    selection: &GraphicsPropertySelection,
    name: &'static str,
) -> BuiltinResult<Option<Value>> {
    use runmat_plot::plots::app_geometry::ContextPopupReadback;
    let Some(runtime) = runtime else {
        return Ok(None);
    };
    let work = CoordinateWork::admit(Some(runtime), name)?;
    let is_context = {
        let _scope = runtime.enter();
        let guard = registry();
        let state = owned_figure(&guard, runtime, selection, name)?;
        state
            .app_menus
            .entry(selection.receiver())
            .is_some_and(|entry| entry.role == Role::Context)
    };
    if !is_context {
        return Ok(None);
    }
    let posted = matches!(
        context::presented_popup_readback(runtime, &work, selection, name).await?,
        ContextPopupReadback::Posted(_)
    );
    Ok(Some(Value::CharArray(runmat_value::CharArray::new_row(
        on_off(posted),
    ))))
}

pub(crate) fn read(
    runtime: Option<&RuntimeContext>,
    selection: &GraphicsPropertySelection,
    property: Option<&str>,
    name: &'static str,
) -> BuiltinResult<Value> {
    let runtime = runtime.ok_or_else(|| error(name, "menu requires its original runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), name)?;
    let _scope = runtime.enter();
    let Some(property) = property else {
        #[cfg(any(test, feature = "app-ui"))]
        return read_properties(runtime, &work, selection, name);
        #[cfg(not(any(test, feature = "app-ui")))]
        return Err(error(name, "expected one selected menu property"));
    };
    let property = property.to_ascii_lowercase();
    let guard = registry();
    let state = owned_figure(&guard, runtime, selection, name)?;
    let entry = state
        .app_menus
        .entry(selection.receiver())
        .ok_or_else(|| error(name, "menu has retired"))?;
    #[cfg(any(test, feature = "app-ui"))]
    if property == "beingdeleted" {
        return Ok(Value::Bool(entry.deleting));
    }
    #[cfg(any(test, feature = "app-ui"))]
    if property == "visible" && entry.role == Role::Context {
        use runmat_plot::plots::app_geometry::ContextPopupReadback;
        drop(guard);
        let posted = matches!(
            context::legacy_popup_readback(runtime, &work, selection, name)?,
            ContextPopupReadback::Posted(_)
        );
        return Ok(Value::CharArray(runmat_value::CharArray::new_row(on_off(
            posted,
        ))));
    }
    #[cfg(any(test, feature = "app-ui"))]
    if property == "position" && entry.role == Role::Item {
        let position = state.app_menus.item_position(entry);
        work.check()?;
        return Ok(Value::Num(position as f64));
    }
    #[cfg(any(test, feature = "app-ui"))]
    if matches!(property.as_str(), "contextmenu" | "uicontextmenu") && entry.role == Role::Item {
        drop(guard);
        work.check()?;
        return runmat_value::ObjectArray::empty(
            runmat_types::standard::GRAPHICS_PLACEHOLDER,
            vec![0, 0],
        )
        .map(Value::ObjectArray)
        .map_err(|message| crate::builtins::plotting::plotting_error(name, message));
    }
    #[cfg(any(test, feature = "app-ui"))]
    if matches!(property.as_str(), "createfcn" | "deletefcn") {
        let callback = if property == "createfcn" {
            &entry.properties.create
        } else {
            &entry.properties.delete
        };
        let callback = callback.clone();
        drop(guard);
        work.check()?;
        return callback.map_or_else(
            || Ok(Value::CharArray(runmat_value::CharArray::new_row(""))),
            |callback| callback.authored(runtime),
        );
    }
    if property == "userdata" || (property == "tooltip" && entry.role == Role::Item) {
        let token = if property == "tooltip" {
            entry.properties.tooltip.clone()
        } else {
            entry.properties.user_data.clone()
        };
        drop(guard);
        work.check()?;
        selection
            .ensure_current()
            .map_err(|source| map_figure_error(name, source))?;
        return match token {
            Some(token) => token
                .resolve_in_context(Some(runtime))
                .ok_or_else(|| error(name, "menu property has retired")),
            None if property == "tooltip" => {
                Ok(Value::CharArray(runmat_value::CharArray::new_row("")))
            }
            None => Ok(Value::Tensor(Tensor::zeros(vec![0, 0]))),
        };
    }
    #[cfg(any(test, feature = "app-ui"))]
    if property == "children" {
        let children = construction::visible_children(&guard, state, runtime, selection, true)
            .rev()
            .map(|(_, entry)| entry.value.clone())
            .collect();
        drop(guard);
        return super::app_control::publish_retained_graphics_handles(
            runtime, &work, selection, children, name,
        );
    }
    #[cfg(any(test, feature = "app-ui"))]
    if (matches!(property.as_str(), "menuselectedfcn" | "callback") && entry.role == Role::Item)
        || (matches!(property.as_str(), "contextmenuopeningfcn" | "callback")
            && entry.role == Role::Context)
    {
        let token = entry.callback.as_ref().map(|action| action.token.clone());
        drop(guard);
        work.check()?;
        return token.map_or_else(
            || Ok(Value::CharArray(runmat_value::CharArray::new_row(""))),
            |token| token.resolve_in_context(runtime),
        );
    }
    if property == "parent" {
        let parent = entry.parent.clone();
        drop(guard);
        let parent = graphics_receiver::graphics_receiver_object(parent)
            .map_err(|source| plotting_error_with_source(name, source.to_string(), source))?
            .ok_or_else(|| error(name, "menu parent has retired"))?;
        work.check()?;
        selection
            .ensure_current()
            .map_err(|source| map_figure_error(name, source))?;
        return Ok(parent);
    }
    let fields = &entry.fields;
    if property == "foregroundcolor" && entry.role == Role::Item {
        let authored = fields.foreground;
        let theme_mode = state.figure.theme_mode;
        drop(guard);
        let color = authored.unwrap_or_else(|| {
            current_plot_theme_config()
                .for_figure(theme_mode)
                .text_srgb()
                .map(|channel| f64::from(channel) / 255.0)
        });
        work.check()?;
        selection
            .ensure_current()
            .map_err(|source| map_figure_error(name, source))?;
        return super::app_control::color(Some(color), name);
    }
    if property == "accelerator" && entry.role == Role::Item {
        let accelerator = fields.accelerator;
        drop(guard);
        work.check()?;
        let label = accelerator.map(String::from).unwrap_or_default();
        return Ok(Value::CharArray(runmat_value::CharArray::new_row(&label)));
    }
    let text = match property.as_str() {
        "type" => entry.role.type_name(),
        "tag" => &fields.tag,
        "handlevisibility" => fields.visibility.as_str(),
        "interruptible" => on_off(fields.interruptible),
        "busyaction" => {
            if fields.busy_cancel {
                "cancel"
            } else {
                "queue"
            }
        }
        "text" | "label" if entry.role == Role::Item => &fields.text,
        "enable" if entry.role == Role::Item => on_off(fields.enabled),
        "visible" if entry.role == Role::Item => on_off(fields.visible),
        "checked" if entry.role == Role::Item => on_off(fields.checked),
        "separator" if entry.role == Role::Item => on_off(fields.separator),
        _ => return Err(error(name, "unsupported menu property")),
    };
    let text = text.to_owned();
    drop(guard);
    work.check()?;
    Ok(Value::CharArray(runmat_value::CharArray::new_row(&text)))
}

#[cfg(any(test, feature = "app-ui"))]
fn read_properties(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    name: &'static str,
) -> BuiltinResult<Value> {
    const COMMON: &[&str] = &[
        "BeingDeleted",
        "BusyAction",
        "Children",
        "CreateFcn",
        "DeleteFcn",
        "HandleVisibility",
        "Interruptible",
        "Parent",
        "Tag",
        "Type",
        "UserData",
    ];
    const ITEM: &[&str] = &[
        "Accelerator",
        "Checked",
        "ContextMenu",
        "Enable",
        "ForegroundColor",
        "MenuSelectedFcn",
        "Separator",
        "Text",
        "Tooltip",
        "Visible",
    ];
    let (specific, generation) = {
        let guard = registry();
        let state = owned_figure(&guard, runtime, selection, name)?;
        let item = state
            .app_menus
            .entry(selection.receiver())
            .ok_or_else(|| error(name, "menu has retired"))?;
        let properties = match item.role {
            Role::Item => ITEM,
            Role::Context => &["ContextMenuOpeningFcn"],
        };
        (properties, state.app_menus.edit_generation())
    };
    let count = COMMON.len() + specific.len();
    let mut result = runmat_value::UnboundedStructValueBuilder::with_capacity(count);
    let mut leases = Vec::with_capacity(count);
    for &property in COMMON.iter().chain(specific) {
        work.check()?;
        let value = read(Some(runtime), selection, Some(property), name)?;
        // The next property read can allocate a language handle. Keep all
        // previous values rooted until this synchronous result leaves us.
        let rooted = crate::execution::RootedValue::in_context(value, runtime)?;
        let (value, lease) = rooted.into_value_and_lease();
        leases.push(lease);
        result.insert(property, value);
    }
    work.check()?;
    let guard = registry();
    let state = owned_figure(&guard, runtime, selection, name)?;
    if !state.app_menus.unchanged_since(generation.as_ref()) {
        return Err(error(name, "menu changed while reading its properties"));
    }
    drop(guard);
    Ok(Value::Struct(result.finish()))
}

pub(super) fn owned_figure<'a>(
    guard: &'a PlotRegistry,
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    name: &'static str,
) -> BuiltinResult<&'a FigureState> {
    let state = selection
        .validate(guard)
        .map_err(|source| map_figure_error(name, source))?;
    if state.control_owner != Some(runtime.local_identity())
        || runtime.execution_assignment().is_some()
        || state.figure.geometry_source().is_some()
    {
        return Err(error(name, "menu requires an owned foreground Figure"));
    }
    if runtime
        .graphics_callback_mutation()
        .is_some_and(|scope| !scope.admits(selection.figure_receiver(), &state.scene_lease))
    {
        return Err(error(
            name,
            "menu operation differs from its callback Figure",
        ));
    }
    Ok(state)
}

#[cfg(all(feature = "gui", feature = "app-ui", not(target_arch = "wasm32")))]
pub(crate) fn owns_native_figure_close(
    runtime: &RuntimeContext,
    receiver: &GraphicsReceiverRef,
) -> bool {
    runtime.execution_assignment().is_none()
        && native_figure_close_selected(runtime.local_identity(), receiver)
}

#[cfg(all(feature = "gui", feature = "app-ui", not(target_arch = "wasm32")))]
pub(crate) fn native_figure_close_selected(
    owner: crate::context::RuntimeContextLocalId,
    receiver: &GraphicsReceiverRef,
) -> bool {
    let GraphicsReceiverKind::Figure { figure } = receiver.kind() else {
        return false;
    };
    registry()
        .figures
        .get(&FigureHandle::from(figure))
        .is_some_and(|state| {
            state.control_owner == Some(owner)
                && state.figure.visible
                && state.figure.geometry_source().is_none()
                && state
                    .figure_receiver
                    .as_ref()
                    .is_some_and(|owned| owned.shares_lease(receiver))
        })
}

#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
#[path = "app_menu/activation.rs"]
mod activation;
#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
pub(crate) use activation::select_presented_action;
#[cfg(test)]
pub(super) use activation::{
    capture_bar_selection, capture_context_item, capture_context_opening,
    capture_context_opening_at, capture_context_selection, set_on_opening, set_on_select,
};
#[cfg(any(test, feature = "app-ui"))]
#[path = "app_menu/construction.rs"]
mod construction;

/// Public `uimenu` and `uicontextmenu` constructors on the selected presenter.
#[cfg(feature = "app-ui")]
pub(crate) async fn create_public_menu(
    runtime: &RuntimeContext,
    args: crate::call::FunctionArgumentView<'_>,
    name: &'static str,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    if !runtime.admits_app_controls(name) {
        return Err(super::app_control::host_unavailable(name));
    }
    let role = match name {
        "uimenu" => Role::Item,
        "uicontextmenu" => Role::Context,
        _ => return Err(error(name, "is not a menu constructor")),
    };
    construction::construct(runtime, role, args).await
}
#[cfg(any(test, feature = "app-ui"))]
#[path = "app_menu/lifecycle.rs"]
mod lifecycle;
#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
#[path = "app_menu/context.rs"]
mod context;
#[cfg(feature = "menu-qualification")]
#[path = "app_menu/qualification.rs"]
mod qualification;
#[cfg(any(test, feature = "app-ui"))]
pub(crate) use context::dispatch_explicit_context_open;
#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
pub(crate) use context::needs_selected_context_input;
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(crate) use context::popup_resolver;
#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
pub(super) use context::{
    context_selection_matches, opening_attachment_matches, programmatic_context_selection_matches,
};
#[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
pub(crate) use context::{editor_context_available, resolve_web_popup};
#[cfg(feature = "menu-qualification")]
pub(crate) use qualification::selected_qualification_binding;
#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
#[path = "app_menu/projection.rs"]
mod projection;
#[cfg(any(test, feature = "app-ui"))]
pub(super) use construction::close_owned_figure_with_callbacks;
#[cfg(any(test, feature = "app-ui"))]
pub(crate) use construction::set;
#[cfg(any(test, feature = "app-ui"))]
pub(super) use construction::ClearMenuPlan;
#[cfg(test)]
pub(super) use construction::{child_receivers_in_paint_order, construct};
#[cfg(any(test, feature = "app-ui"))]
pub(crate) use construction::{close_owned_figure_menus, try_delete};
#[cfg(test)]
pub(super) use context::axes_context_recipient;
#[cfg(test)]
pub(super) use context::line_context_recipient;
#[cfg(test)]
pub(super) use context::prepare_explicit_context_open;
#[cfg(test)]
pub(super) use context::{attach_context, project_context, selected_context};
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
pub(super) use context::{prepare_control_attachment, resolve_control_attachment};
#[cfg(any(test, feature = "app-ui"))]
pub(crate) use context::{
    read_attachment_property, read_axes_context_property, read_line_context_property,
    set_attachment_property, set_axes_context_property, set_line_context_property,
};
