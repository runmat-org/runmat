//! Lifecycle properties on the selected AppControl, using retained graphics
//! callback authority. A deletion reservation never holds the registry over
//! authored code.

use super::*;
use callbacks::lifecycle::LifecycleAction;

#[derive(Default)]
pub(super) struct Properties {
    pub(super) create: Option<LifecycleAction>,
    pub(super) delete: Option<LifecycleAction>,
    #[cfg(all(
        feature = "app-ui",
        any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32"),
        )
    ))]
    pub(super) interruptible: Option<bool>,
}

impl Properties {
    pub(super) fn has_replacement(&self) -> bool {
        #[cfg(all(
            feature = "app-ui",
            any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32"),
            )
        ))]
        if self.interruptible.is_some() {
            return true;
        }
        self.create.is_some() || self.delete.is_some()
    }

    pub(super) fn replace_present(self, current: &mut Self) -> Self {
        Self {
            create: self
                .create
                .and_then(|action| current.create.replace(action)),
            delete: self
                .delete
                .and_then(|action| current.delete.replace(action)),
            #[cfg(all(
                feature = "app-ui",
                any(
                    all(feature = "gui", not(target_arch = "wasm32")),
                    all(feature = "plot-web", target_arch = "wasm32"),
                )
            ))]
            interruptible: self
                .interruptible
                .and_then(|value| current.interruptible.replace(value)),
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Deletion {
    #[default]
    Live,
    Reserved,
    Callback,
}

fn owned_control(
    guard: &PlotRegistry,
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    phase: Deletion,
    name: &'static str,
) -> BuiltinResult<()> {
    let state = selection
        .validate(guard)
        .map_err(|cause| map_figure_error(name, cause))?;
    let slot = owned_slot(runtime, selection, state, name)?;
    let entry = &state.app_controls[&slot];
    if entry.deletion != phase || !entry.is_live_receiver(selection.receiver()) {
        return Err(failure(name, "control lifecycle selection changed"));
    }
    Ok(())
}

pub(super) fn source_labels(kind: AppControlKind) -> Option<(&'static str, &'static str)> {
    Some(match kind {
        AppControlKind::Label => ("<label CreateFcn>", "<label DeleteFcn>"),
        AppControlKind::GridLayout => ("<grid CreateFcn>", "<grid DeleteFcn>"),
        AppControlKind::TabGroup { .. } => ("<tabgroup CreateFcn>", "<tabgroup DeleteFcn>"),
        AppControlKind::Tab => ("<tab CreateFcn>", "<tab DeleteFcn>"),
        // Buttons, check boxes, edit fields, panels and every uicontrol style.
        _ => ("<control CreateFcn>", "<control DeleteFcn>"),
    })
}

#[cfg(all(
    feature = "app-ui",
    any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32"),
    )
))]
pub(crate) fn foreground_lifecycle_policy(
    runtime: &RuntimeContext,
    receiver: &GraphicsReceiverRef,
    deleting: bool,
) -> Option<(GraphicsReceiverRef, GraphicsSceneLease, bool)> {
    // Keep the established Grid policy. A Label can adopt only the ordinary
    // foreground frame; scheduler-owned Label lifecycles retain their route.
    let can_schedule_label = !runtime.has_execution_assignment();
    let _scope = runtime.enter();
    let guard = registry();
    let selection =
        GraphicsPropertySelection::capture_in_registry(receiver.clone(), &guard).ok()?;
    let state = selection.validate(&guard).ok()?;
    let slot = owned_slot(runtime, &selection, state, "app control lifecycle").ok()?;
    let entry = state.app_controls.get(&slot)?;
    let supports_foreground = entry.class == runmat_types::standard::UI_GRID_LAYOUT
        || (entry.class == runmat_types::standard::UI_LABEL && can_schedule_label);
    if !supports_foreground
        || entry.deletion
            != if deleting {
                Deletion::Callback
            } else {
                Deletion::Live
            }
        || !entry.is_live_receiver(receiver)
    {
        return None;
    }
    Some((
        selection.figure_receiver().clone(),
        selection.scene_lease().clone(),
        entry.properties.lifecycle.interruptible.unwrap_or(true),
    ))
}

pub(super) async fn created(
    runtime: &RuntimeContext,
    control: &Value,
    name: &'static str,
) -> BuiltinResult<()> {
    let selection = super::super::super::properties::select_graphics_property(control, name)?
        .ok_or_else(|| failure(name, "created control has retired"))?;
    let action = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        let slot = owned_slot(runtime, &selection, state, name)?;
        state.app_controls[&slot]
            .properties
            .lifecycle
            .create
            .clone()
    };
    if let Some(action) = action {
        action
            .invoke(runtime, selection.receiver(), |guard, current| {
                owned_control(guard, runtime, current, Deletion::Live, "CreateFcn")
            })
            .await?;
    }
    Ok(())
}

pub(super) fn read(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    key: &str,
    name: &'static str,
) -> BuiltinResult<Option<Value>> {
    let create = key.eq_ignore_ascii_case("CreateFcn");
    let delete = key.eq_ignore_ascii_case("DeleteFcn");
    let being_deleted = key.eq_ignore_ascii_case("BeingDeleted");
    #[cfg(all(
        feature = "app-ui",
        any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32"),
        )
    ))]
    if key.eq_ignore_ascii_case("Interruptible") {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        let slot = owned_slot(runtime, selection, state, name)?;
        let entry = &state.app_controls[&slot];
        return Ok((entry.class == runmat_types::standard::UI_GRID_LAYOUT)
            .then(|| Value::Bool(entry.properties.lifecycle.interruptible.unwrap_or(true))));
    }
    if !(create || delete || being_deleted) {
        return Ok(None);
    }
    let action = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        let slot = owned_slot(runtime, selection, state, name)?;
        let control = HierarchyControl::at(state, runtime.local_identity(), slot, name)?;
        if source_labels(control.frame.kind).is_none() {
            return Ok(None);
        }
        if being_deleted {
            return Ok(Some(Value::Bool(
                control.entry.deletion == Deletion::Callback,
            )));
        }
        if create {
            control.entry.properties.lifecycle.create.clone()
        } else {
            control.entry.properties.lifecycle.delete.clone()
        }
    };
    match action {
        Some(action) => action.authored(runtime).map(Some),
        None => Ok(Some(Value::CharArray(runmat_value::CharArray::new_row("")))),
    }
}

pub(super) fn require_live(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    name: &'static str,
) -> BuiltinResult<()> {
    let guard = registry();
    let state = selection
        .validate(&guard)
        .map_err(|cause| map_figure_error(name, cause))?;
    let slot = owned_slot(runtime, selection, state, name)?;
    if state.app_controls[&slot].deletion != Deletion::Live {
        return Err(failure(name, "control is being deleted"));
    }
    Ok(())
}

fn needs_async_removal(entry: &Entry) -> bool {
    entry.deletion != Deletion::Live
        || entry
            .properties
            .lifecycle
            .delete
            .as_ref()
            .is_some_and(LifecycleAction::is_callable)
}

/// The owned Figure retires through its registry lease. Raw host/session
/// retirement and the ordinary handle validity flag do not run callbacks.
pub(super) async fn try_delete_retained_figure(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    name: &'static str,
) -> BuiltinResult<bool> {
    let selection = {
        let _scope = runtime.map(RuntimeContext::enter);
        let Some(selection) =
            super::super::super::properties::select_graphics_property(value, name)?
        else {
            return Ok(false);
        };
        selection
    };
    let owner = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        let Some(figure_value) = &state.figure_value else {
            return Ok(false);
        };
        runtime
            .filter(|runtime| figure_value.belongs_to_owner(runtime.local_identity()))
            .ok_or_else(|| failure(name, "Figure deletion requires the original runtime"))?
    };
    let receiver = selection.receiver().clone();
    owner
        .scope(app_menu::close_owned_figure_with_callbacks(
            owner, &receiver, name, true,
        ))
        .await
}

pub(in super::super) fn figure_needs_deletion(state: &FigureState) -> bool {
    state.app_controls.values().any(needs_async_removal)
}

pub(in super::super) fn admits_live_control_mutation(state: &FigureState, slot: u32) -> bool {
    !state.app_menus.is_closing()
        && state
            .app_controls
            .get(&slot)
            .is_some_and(|entry| entry.deletion == Deletion::Live)
}

/// Join the Menu tree and controls under the same Figure close reservation.
pub(in super::super) struct FigureDeletion {
    slots: Vec<u32>,
    actions: DeletionActions,
}

impl FigureDeletion {
    pub(in super::super) fn capture(
        runtime: &RuntimeContext,
        selection: &GraphicsPropertySelection,
        state: &FigureState,
        name: &'static str,
    ) -> BuiltinResult<Self> {
        Self::capture_removing(runtime, selection, state, |_| true, name)
    }

    pub(super) fn capture_removing(
        runtime: &RuntimeContext,
        selection: &GraphicsPropertySelection,
        state: &FigureState,
        remove: impl Fn(u32) -> bool,
        name: &'static str,
    ) -> BuiltinResult<Self> {
        let slots = state
            .figure
            .app_control_frames()
            .iter()
            .filter_map(|frame| remove(frame.slot).then_some(frame.slot))
            .collect::<Vec<_>>();
        let actions = deletion_actions(runtime, selection, state, &slots, name)?
            .ok_or_else(|| failure(name, "a control deletion is already active in this Figure"))?;
        Ok(Self { slots, actions })
    }

    pub(in super::super) fn reserve(&self, state: &mut FigureState) {
        mark_reserved(state, &self.slots);
    }

    pub(super) fn has_callbacks(&self) -> bool {
        !self.actions.is_empty()
    }

    pub(super) fn reserve_for_clear(
        self,
        state: &mut FigureState,
        figure: &GraphicsReceiverRef,
    ) -> ClearReservation {
        self.reserve(state);
        state.app_menus.bump_edit_generation();
        ClearReservation {
            figure: figure.clone(),
            targets: self
                .slots
                .iter()
                .map(|&slot| (slot, state.app_controls[&slot].receiver.clone()))
                .collect(),
            actions: self.actions,
            committed: false,
        }
    }

    pub(in super::super) async fn run(
        self,
        runtime: &RuntimeContext,
        work: &CoordinateWork<'_>,
        name: &'static str,
    ) -> BuiltinResult<Option<RuntimeError>> {
        run_deletion_callbacks(runtime, work, self.actions, name).await
    }
}

/// Clear can yield to user callbacks after admitting its scene. Hold the
/// original exact removal set through that yield and release it on abort.
pub(super) struct ClearReservation {
    figure: GraphicsReceiverRef,
    targets: Vec<(u32, GraphicsReceiverRef)>,
    actions: DeletionActions,
    committed: bool,
}

impl ClearReservation {
    pub(super) async fn run(
        &mut self,
        runtime: &RuntimeContext,
        work: &CoordinateWork<'_>,
        name: &'static str,
    ) -> BuiltinResult<Option<RuntimeError>> {
        run_deletion_callbacks(runtime, work, std::mem::take(&mut self.actions), name).await
    }

    pub(super) fn kept(
        &self,
        state: &FigureState,
        runtime: &RuntimeContext,
        name: &'static str,
    ) -> BuiltinResult<u64> {
        if state.figure.app_control_frames().len() != state.app_controls.len() {
            return Err(failure(
                name,
                "app Figure children changed during clear callbacks",
            ));
        }
        let bit = |slot| {
            1_u64
                .checked_shl(slot)
                .ok_or_else(|| failure(name, "clear control slot is out of bounds"))
        };
        let mut remove = 0;
        for (slot, receiver) in &self.targets {
            if !state.app_controls.get(slot).is_some_and(|entry| {
                entry.owner == runtime.local_identity()
                    && entry.is_live_receiver(receiver)
                    && entry.deletion != Deletion::Live
            }) {
                return Err(failure(name, "selected control clear reservation changed"));
            }
            remove |= bit(*slot)?;
        }
        let mut kept = 0;
        let mut seen = 0;
        for frame in state.figure.app_control_frames() {
            let selected =
                HierarchyControl::from_frame(state, runtime.local_identity(), frame, name)?;
            if !selected.entry.is_live_receiver(&selected.entry.receiver) {
                return Err(failure(name, "a control retired during clear callbacks"));
            }
            let mask = bit(frame.slot)?;
            seen |= mask;
            if remove & mask != 0 {
                continue;
            }
            if let Some(parent) = frame.parent_slot {
                if bit(parent)? & remove != 0 {
                    return Err(failure(
                        name,
                        "an unreserved child entered the clear subtree",
                    ));
                }
            }
            kept |= mask;
        }
        if remove & seen != remove {
            return Err(failure(name, "a reserved control left the clear scene"));
        }
        Ok(kept)
    }

    pub(super) fn committed(mut self) {
        self.committed = true;
    }
}

impl Drop for ClearReservation {
    fn drop(&mut self) {
        if self.committed || self.targets.is_empty() {
            return;
        }
        let GraphicsReceiverKind::Figure { figure } = self.figure.kind() else {
            return;
        };
        let mut guard = registry();
        let Some(state) = guard
            .figures
            .get_mut(&FigureHandle::from(figure))
            .filter(|state| {
                state
                    .figure_receiver
                    .as_ref()
                    .is_some_and(|live| live.shares_lease(&self.figure))
            })
        else {
            return;
        };
        for (slot, receiver) in &self.targets {
            if let Some(entry) = state
                .app_controls
                .get_mut(slot)
                .filter(|entry| entry.is_live_receiver(receiver))
            {
                entry.deletion = Deletion::Live;
            }
        }
        state.app_menus.bump_edit_generation();
    }
}

type DeletionActions = Vec<(GraphicsReceiverRef, LifecycleAction)>;

pub(super) fn reserve(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    source: &FigureOwner,
    slots: &[u32],
    name: &'static str,
) -> BuiltinResult<Option<DeletionActions>> {
    let mut guard = registry();
    let state = selection
        .validate(&guard)
        .map_err(|cause| map_figure_error(name, cause))?;
    if !FigureOwner::ptr_eq(&state.figure.snapshot(), source) {
        return Err(failure(name, "app figure changed during removal"));
    }
    let Some(actions) = deletion_actions(runtime, selection, state, slots, name)? else {
        return Ok(None);
    };
    if !actions.is_empty() {
        let state = guard
            .figures
            .get_mut(&selection.figure_handle())
            .expect("selected Figure");
        mark_reserved(state, slots);
        // An earlier ContextMenu proposal must not attach to a control
        // after its deletion reservation wins, even before pixels change.
        state.app_menus.bump_edit_generation();
    }
    Ok(Some(actions))
}

fn deletion_actions(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    state: &FigureState,
    slots: &[u32],
    name: &'static str,
) -> BuiltinResult<Option<DeletionActions>> {
    let mut actions = Vec::new();
    for slot in slots {
        let entry = state
            .app_controls
            .get(slot)
            .filter(|entry| entry.owner == runtime.local_identity())
            .ok_or_else(|| failure(name, "control subtree owner changed"))?;
        if entry.deletion != Deletion::Live {
            // Recursive deletion of the same subtree is idempotent. A
            // different ancestor cannot take over a reserved descendant.
            return if entry.receiver.shares_lease(selection.receiver()) {
                Ok(None)
            } else {
                Err(failure(name, "control subtree is already being deleted"))
            };
        }
        if let Some(action) = entry
            .properties
            .lifecycle
            .delete
            .as_ref()
            .filter(|action| action.is_callable())
        {
            actions.push((entry.receiver.clone(), action.clone()));
        }
    }
    Ok(Some(actions))
}

fn mark_reserved(state: &mut FigureState, slots: &[u32]) {
    for slot in slots {
        state
            .app_controls
            .get_mut(slot)
            .expect("validated subtree")
            .deletion = Deletion::Reserved;
    }
}

pub(super) async fn run_deletion_callbacks(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    actions: DeletionActions,
    name: &'static str,
) -> BuiltinResult<Option<RuntimeError>> {
    let mut first_error = None;
    for (receiver, action) in actions {
        work.check()?;
        if let Err(cause) = deleting(runtime, &receiver, &action, name).await {
            work.check()?;
            if first_error.is_none() {
                first_error = Some(cause);
            }
        }
    }
    work.check()?;
    Ok(first_error)
}

async fn deleting(
    runtime: &RuntimeContext,
    receiver: &GraphicsReceiverRef,
    action: &LifecycleAction,
    name: &'static str,
) -> BuiltinResult<()> {
    {
        let mut guard = registry();
        let selection = GraphicsPropertySelection::capture_in_registry(receiver.clone(), &guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        let slot = owned_slot(runtime, &selection, state, name)?;
        let state = guard
            .figures
            .get_mut(&selection.figure_handle())
            .expect("selected Figure");
        let entry = state
            .app_controls
            .get_mut(&slot)
            .expect("validated control");
        if entry.deletion != Deletion::Reserved {
            return Err(failure(name, "control deletion reservation changed"));
        }
        entry.deletion = Deletion::Callback;
    }
    action
        .invoke(runtime, receiver, |guard, current| {
            owned_control(guard, runtime, current, Deletion::Callback, "DeleteFcn")
        })
        .await
}
