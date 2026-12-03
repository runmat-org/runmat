//! Staged constructors and Figure context assignment share one exact tree.

use super::projection::{project_rows, project_rows_with_edit, ProjectedEdit};
use super::*;
use crate::builtins::plotting::properties::select_graphics_property;
use crate::{call::FunctionArgumentView, execution::RootedValue};
use runmat_plot::plots::menu_bar::{MenuBarFrame, MAX_MENU_ITEMS, MAX_MENU_TEXT_BYTES};
use runmat_types::standard::FIGURE;

#[path = "construction/reparent.rs"]
mod reparent;
#[path = "construction/clear.rs"]
mod clear;
pub(in super::super) use clear::ClearMenuPlan;

pub(in super::super) async fn construct(
    runtime: &RuntimeContext,
    role: Role,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    let work = CoordinateWork::admit(Some(runtime), role.type_name())?;
    let StagedMenu {
        rooted,
        receiver,
        presentation,
        action,
    } = construct_staged(runtime, &work, role, args)?;
    let mut unpublished = UnreturnedMenu {
        runtime,
        receiver: Some(receiver.clone()),
    };
    if let Some(action) = action {
        let selection = GraphicsPropertySelection::capture(receiver.clone())
            .map_err(|source| map_figure_error(role.type_name(), source))?;
        if presentation
            .update
            .as_ref()
            .is_some_and(|(_, scene)| !selection.scene_lease().shares_lease(scene.scene()))
        {
            return Err(error(
                role.type_name(),
                "menu scene changed before callback installation",
            ));
        }
        action.install_unreturned(runtime, &work, &selection, role)?;
    }
    let scene = presentation.present_new(runtime, &work).await?;
    let create = {
        let guard = registry();
        let selection = GraphicsPropertySelection::capture_in_registry(receiver.clone(), &guard)
            .map_err(|source| map_figure_error(role.type_name(), source))?;
        let state = owned_figure(&guard, runtime, &selection, role.type_name())?;
        state
            .app_menus
            .entry(&receiver)
            .and_then(|entry| entry.properties.create.clone())
    };
    if let Some(create) = create {
        create.invoke(runtime, &receiver).await?;
    }
    if !graphics_receiver_valid(&receiver) {
        return Err(error(
            role.type_name(),
            "menu retired before construction completed",
        ));
    }
    unpublished.receiver = None;
    if let Some(scene) = scene.as_ref() {
        app_control::notify_current(scene);
    }
    Ok(rooted)
}

struct StagedMenu {
    rooted: RootedValue,
    receiver: GraphicsReceiverRef,
    presentation: StructurePresentation,
    action: Option<activation::PreparedAction>,
}

fn construct_staged(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    role: Role,
    mut args: FunctionArgumentView<'_>,
) -> BuiltinResult<StagedMenu> {
    let name = role.type_name();
    let _scope = runtime.enter();
    let mut parent = if args.first().is_some_and(|value| {
        matches!(
            value,
            Value::HandleObject(_) | Value::Num(_) | Value::Tensor(_)
        )
    }) {
        let (parent, rest) = args.split_first().expect("positional parent");
        args = rest;
        Some(parent)
    } else {
        None
    };
    if !args.len().is_multiple_of(2) || args.len() > 64 {
        return Err(error(name, "expected bounded name-value property pairs"));
    }
    let mut fields = Fields::default();
    let mut properties = PropertyEdits::default();
    let mut callback = None;
    for pair in args.chunks_exact(2) {
        let key = text(&pair[0], name)?.to_ascii_lowercase();
        let value = pair.get(1).expect("property value");
        match key.as_str() {
            "parent" => {
                if parent.replace(value).is_some() {
                    return Err(error(name, "provide the parent once"));
                }
            }
            key if callback_key(role, key) => callback = Some(value),
            "contextmenu" | "uicontextmenu" if role == Role::Item => {
                check_inert_context_menu(runtime, value, name)?;
            }
            key => assign_field(&mut fields, &mut properties, role, key, value, name)?,
        }
    }
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    retirement.arm();
    let action = callback
        .map(|value| activation::prepare_callback(runtime, value, role))
        .transpose()?
        .flatten();
    let implicit = if parent.is_none() && current_figure_handle_if_exists().is_none() {
        if properties.position.is_some_and(|position| position != 1) {
            return Err(error(name, "Position exceeds the number of sibling menus"));
        }
        if runtime.graphics_callback_mutation().is_some() {
            return Err(error(name, "cannot replace a selected callback's Figure"));
        }
        work.check()?;
        // The documented default is the ordinary Figure, not uifigure.
        // Keep its returned exact lease even if notification reenters.
        Some(publish_app_figure(
            FigureState::blank(FigureKind::Plot),
            String::new(),
            Default::default(),
            None,
            None,
            name,
            || work.check(),
        )?)
    } else {
        None
    };
    let parent = select_parent(
        parent.or_else(|| implicit.as_ref().map(|value| value.value())),
        name,
    )?;
    let slot = {
        let guard = registry();
        let state = check_parent(&guard, runtime, &parent, role, name)?;
        (0..MAX_MENU_ITEMS)
            .find(|slot| !state.app_menus.uses_slot(*slot))
            .ok_or_else(|| error(name, "Figure menu limit reached"))?
    };
    let (receiver, lifetime) = graphics_receiver::issue_menu_receiver(parent.figure_handle())
        .map_err(|source| map_figure_error(name, source.into()))?;
    let rooted = RootedValue::in_context(
        graphics_receiver::materialize_receiver_object(role.class(), receiver.clone())
            .map_err(|source| plotting_error_with_source(name, source.to_string(), source))?,
        runtime,
    )?;
    let position = properties.position;
    let entry = Entry {
        role,
        receiver: receiver.clone(),
        slot,
        lifetime,
        parent: parent.receiver().clone(),
        fields,
        properties: properties.retain(runtime, name)?,
        app_data: Default::default(),
        deleting: false,
        deletion_reserved: false,
        callback: None,
        value: callbacks::retain_value_in_context(Some(runtime), rooted.value().clone(), name)?,
    };
    let (prepared, insertion) = {
        let guard = registry();
        work.check()?;
        let state = check_parent(&guard, runtime, &parent, role, name)?;
        if state.app_menus.uses_slot(slot) {
            return Err(error(name, "menu slot changed before publication"));
        }
        let insertion = position_insertion(state, &entry.parent, position, None, name)?
            .unwrap_or(state.app_menus.entries.len());
        let (before, after) = state.app_menus.entries.split_at(insertion);
        let mut update = prepare_bar(
            state,
            &parent,
            before.iter().chain([&entry]).chain(after),
            name,
        )?;
        if action.is_some() {
            if let MenuBarUpdate::Replace(Some(bar)) = &mut update {
                if bar.items().iter().any(|row| row.slot == slot) {
                    *bar = bar.revise_callback(slot, true);
                }
            }
        }
        let changes_context =
            super::context::assigned_ancestor(&guard.plot_children, state, parent.receiver());
        (
            PreparedStructure::capture(state, update, changes_context),
            insertion,
        )
    };
    let ((), presentation) =
        commit_presented_structure(runtime, work, &parent, prepared, name, |state| {
            state.app_menus.entries.insert(insertion, entry)
        })?;
    Ok(StagedMenu {
        rooted,
        receiver,
        presentation,
        action,
    })
}

impl MenuTree {
    pub(in super::super) fn is_closing(&self) -> bool {
        self.closing
    }

    fn uses_slot(&self, slot: u32) -> bool {
        self.entries.iter().any(|entry| entry.slot == slot)
    }

    pub(super) fn edit_generation(&self) -> Option<Arc<std::sync::atomic::AtomicBool>> {
        self.edit_generation.clone()
    }

    pub(super) fn unchanged_since(
        &self,
        captured: Option<&Arc<std::sync::atomic::AtomicBool>>,
    ) -> bool {
        match (self.edit_generation.as_ref(), captured) {
            (None, None) => true,
            (Some(current), Some(old)) => Arc::ptr_eq(current, old),
            _ => false,
        }
    }

    pub(super) fn item_position(&self, item: &Entry) -> usize {
        self.entries
            .iter()
            .filter(|entry| item_sibling(entry, &item.parent))
            .take_while(|entry| !std::ptr::eq(*entry, item))
            .count()
            + 1
    }
}

fn item_sibling(entry: &Entry, parent: &GraphicsReceiverRef) -> bool {
    entry.role == Role::Item && entry.parent.shares_lease(parent)
}

fn parse_position(value: &Value, name: &'static str) -> BuiltinResult<usize> {
    use crate::builtins::common::tensor::{is_scalar_tensor, tensor_value_f64};
    let number = match value {
        Value::Num(value) => *value,
        Value::Int(value) => value.to_f64(),
        Value::Tensor(value) if is_scalar_tensor(value) => tensor_value_f64(value, 0),
        _ => f64::NAN,
    };
    if number >= 1.0 && number <= f64::from(MAX_MENU_ITEMS) && number.fract() == 0.0 {
        Ok(number as usize)
    } else {
        Err(error(
            name,
            "Position requires a positive integer scalar within the menu limit",
        ))
    }
}

fn check_inert_context_menu(
    runtime: &RuntimeContext,
    value: &Value,
    name: &'static str,
) -> BuiltinResult<()> {
    // The documented Menu property has no effect. Validate the supplied type
    // and authority without inserting it into the live attachment registry.
    match value {
        Value::Tensor(tensor) if tensor.is_empty() && tensor.shape() == [0, 0] => return Ok(()),
        Value::ObjectArray(array)
            if array.is_empty()
                && array
                    .class_name()
                    .is(runmat_types::standard::GRAPHICS_PLACEHOLDER) =>
        {
            return Ok(());
        }
        _ => {}
    }
    let _scope = runtime.enter();
    let selected = select_graphics_property(value, name)?
        .ok_or_else(|| error(name, "expected an exact live ContextMenu"))?;
    let guard = registry();
    let state = owned_figure(&guard, runtime, &selected, name)?;
    state
        .app_menus
        .entry(selected.receiver())
        .filter(|entry| entry.role == Role::Context && entry.accepts_input())
        .map(|_| ())
        .ok_or_else(|| error(name, "expected an exact live ContextMenu"))
}

/// The insertion index is in the tree with the edited item removed.
/// Neither HandleVisibility nor visible paint filters change sibling rank.
fn position_insertion(
    state: &FigureState,
    parent: &GraphicsReceiverRef,
    position: Option<usize>,
    edited: Option<&Entry>,
    name: &'static str,
) -> BuiltinResult<Option<usize>> {
    let Some(position) = position else {
        return Ok(None);
    };
    let old_rank = edited
        .filter(|entry| item_sibling(entry, parent))
        .map(|entry| state.app_menus.item_position(entry));
    if old_rank == Some(position) {
        return Ok(None);
    }
    let count = state.app_menus.entries.len() - usize::from(edited.is_some());
    let mut rank = 0;
    let mut insertion = None;
    let mut last = None;
    for (index, entry) in state
        .app_menus
        .entries
        .iter()
        .filter(|entry| edited.is_none_or(|item| !std::ptr::eq(*entry, item)))
        .enumerate()
        .filter(|(_, entry)| item_sibling(entry, parent))
    {
        rank += 1;
        let precedes = position <= rank;
        let used_to_precede = old_rank.is_some_and(|old| old <= rank);
        if entry.deletion_reserved && precedes != used_to_precede {
            return Err(error(name, "cannot change a deleting Menu's position"));
        }
        if rank == position {
            insertion = Some(index);
        }
        last = Some(index);
    }
    if position == rank + 1 {
        Ok(Some(last.map_or(count, |index| index + 1)))
    } else {
        insertion
            .map(Some)
            .ok_or_else(|| error(name, "Position exceeds the number of sibling menus"))
    }
}

pub(super) enum MenuBarUpdate {
    Unchanged,
    Replace(Option<MenuBarFrame>),
}

fn prepare_bar<'a>(
    state: &FigureState,
    selection: &'a GraphicsPropertySelection,
    entries: impl IntoIterator<Item = &'a Entry>,
    name: &'static str,
) -> BuiltinResult<MenuBarUpdate> {
    let items = project_rows(selection.figure_receiver(), entries, name)?;
    finish_bar(state, selection, items, name)
}

fn finish_bar(
    state: &FigureState,
    selection: &GraphicsPropertySelection,
    items: Vec<runmat_plot::plots::menu_bar::MenuBarItem>,
    name: &'static str,
) -> BuiltinResult<MenuBarUpdate> {
    let current = state
        .figure
        .app_menu_bar()
        .map_or(&[][..], MenuBarFrame::items);
    if items.as_slice() == current {
        return Ok(MenuBarUpdate::Unchanged);
    }
    let next = if items.is_empty() {
        None
    } else {
        let revision = GraphicsSceneLease::candidate(selection.figure_handle().as_u32());
        Some(MenuBarFrame::new(revision, items).ok_or_else(|| error(name, "invalid menu bar"))?)
    };
    Ok(MenuBarUpdate::Replace(next))
}

/// A changed live bar or attached context subtree retires the old input scene.
/// Unattached menu edits do not change the Figure's selected scene.
pub(super) struct PreparedStructure {
    source: FigureOwner,
    generation: Option<Arc<std::sync::atomic::AtomicBool>>,
    update: MenuBarUpdate,
    changes_context: bool,
}

impl PreparedStructure {
    pub(super) fn capture(
        state: &FigureState,
        update: MenuBarUpdate,
        changes_context: bool,
    ) -> Self {
        Self {
            source: state.figure.snapshot(),
            generation: state.app_menus.edit_generation(),
            update,
            changes_context,
        }
    }
}

pub(super) struct StructurePresentation {
    update: Option<app_control::UpdatedFrame>,
    defer: bool,
}

impl StructurePresentation {
    async fn present_new(
        self,
        runtime: &RuntimeContext,
        work: &CoordinateWork<'_>,
    ) -> BuiltinResult<Option<crate::context::RuntimeGraphicsScene>> {
        let scene = if let Some((service, scene)) = self.update {
            if !self.defer {
                app_control::present(runtime, service.as_ref(), &scene).await?;
            }
            Some(scene)
        } else {
            None
        };
        work.check()?;
        Ok(scene)
    }

    pub(super) async fn complete(
        self,
        runtime: &RuntimeContext,
        work: &CoordinateWork<'_>,
    ) -> BuiltinResult<()> {
        app_control::complete_update(runtime, work, self.update, self.defer).await
    }
}

/// Stage the exact immutable candidate without the registry held, then
/// publish its Figure and tree edits in one selected registry write.
pub(super) fn commit_presented_structure<T>(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    prepared: PreparedStructure,
    name: &'static str,
    apply: impl FnOnce(&mut FigureState) -> T,
) -> BuiltinResult<(T, StructurePresentation)> {
    let admitted = admit_structure(runtime, work, selection, prepared, name)?;
    commit_admitted_structure(runtime, work, selection, admitted, name, apply)
}

pub(super) struct AdmittedStructure {
    source: FigureOwner,
    generation: Option<Arc<std::sync::atomic::AtomicBool>>,
    presentation: Option<(
        std::rc::Rc<dyn crate::context::RuntimeGraphicsPresentationService>,
        Figure,
    )>,
    defer: bool,
}

pub(super) fn admit_structure(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    prepared: PreparedStructure,
    name: &'static str,
) -> BuiltinResult<AdmittedStructure> {
    let PreparedStructure {
        source,
        generation,
        update,
        changes_context,
    } = prepared;
    let defer = runtime.graphics_callback_mutation().is_some();
    let presentation = if changes_context || matches!(&update, MenuBarUpdate::Replace(_)) {
        let next_bar = match &update {
            MenuBarUpdate::Unchanged => source.app_menu_bar(),
            MenuBarUpdate::Replace(next) => next.as_ref(),
        };
        let bytes = source
            .app_menu_proposal_bytes(next_bar)
            .ok_or_else(|| error(name, "menu scene retention cannot be bounded"))?;
        let proposal =
            crate::context::RuntimeGraphicsSceneProposal::from_property(selection, &source, bytes)?;
        let service = runtime
            .service_ports()
            .require_graphics_presentation(name)
            .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?
            .clone();
        {
            let _entered = runtime.enter();
            service.admit_scene_update(&proposal)?;
        }
        work.check()?;
        if defer {
            app_control::stage_successor_for_flush(
                runtime,
                work,
                service.as_ref(),
                selection,
                name,
            )?;
        }
        let mut candidate = source.as_ref().clone();
        if let MenuBarUpdate::Replace(next) = update {
            candidate.replace_app_menu_bar(next);
        }
        if candidate
            .retained_snapshot_bytes()
            .is_none_or(|actual| actual > bytes)
        {
            return Err(error(name, "menu scene exceeds the admitted retention"));
        }
        Some((service, candidate))
    } else {
        None
    };
    Ok(AdmittedStructure {
        source,
        generation,
        presentation,
        defer,
    })
}

/// Sealed publication: the callback queue may call this while replacing a
/// selected claim. No host operation or future runs in this section.
pub(super) fn commit_admitted_structure<T>(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    admitted: AdmittedStructure,
    name: &'static str,
    apply: impl FnOnce(&mut FigureState) -> T,
) -> BuiltinResult<(T, StructurePresentation)> {
    commit_admitted_structure_and_children(runtime, work, selection, admitted, name, |state, _| {
        apply(state)
    })
}

pub(super) fn commit_admitted_structure_and_children<T>(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    admitted: AdmittedStructure,
    name: &'static str,
    apply: impl FnOnce(&mut FigureState, &mut PlotChildRegistry) -> T,
) -> BuiltinResult<(T, StructurePresentation)> {
    let AdmittedStructure {
        source,
        generation,
        presentation,
        defer,
    } = admitted;
    let mut guard = registry();
    work.check()?;
    let state = owned_figure(&guard, runtime, selection, name)?;
    if !FigureOwner::ptr_eq(&state.figure.snapshot(), &source)
        || !state.app_menus.unchanged_since(generation.as_ref())
    {
        return Err(error(
            name,
            "menu's Figure or tree changed before publication",
        ));
    }
    let mutation = runtime.graphics_callback_mutation();
    let predecessor = state.scene_lease.clone();
    if presentation.is_some() {
        get_state_mut(&mut guard, selection.figure_handle());
    }
    let PlotRegistry {
        figures,
        plot_children,
        ..
    } = &mut *guard;
    let state = figures
        .get_mut(&selection.figure_handle())
        .expect("validated Figure");
    state.app_menus.bump_edit_generation();
    let value = apply(state, plot_children);
    let update = presentation.map(|(service, candidate)| {
        let scene = app_control::publish_with_successor(
            state,
            candidate,
            selection.figure_handle(),
            selection.figure_receiver(),
            mutation,
            &predecessor,
        );
        (service, scene)
    });
    Ok((value, StructurePresentation { update, defer }))
}

pub(super) fn select_parent(
    value: Option<&Value>,
    name: &'static str,
) -> BuiltinResult<GraphicsPropertySelection> {
    if let Some(value) = value {
        if let Some(parent) = select_graphics_property(value, name)? {
            if matches!(
                parent.receiver().kind(),
                GraphicsReceiverKind::Figure { .. }
            ) && !matches!(value, Value::HandleObject(handle) if handle.class_name == FIGURE)
            {
                return Err(error(name, "the parent is not a Figure"));
            }
            return Ok(parent);
        }
    }
    let explicit = value
        .map(|value| {
            crate::builtins::plotting::op_common::handles::parse_optional_figure_handle(
                value, name,
            )?
            .ok_or_else(|| error(name, "parent must be an existing Figure or menu"))
        })
        .transpose()?;
    let guard = registry();
    let handle = explicit.unwrap_or(guard.current);
    let state = guard
        .figures
        .get(&handle)
        .ok_or_else(|| error(name, "no existing parent Figure is available"))?;
    if explicit.is_some() && state.figure.kind() != FigureKind::Plot {
        return Err(error(
            name,
            "numeric parent must identify an existing ordinary Figure",
        ));
    }
    let receiver = state
        .figure_receiver
        .clone()
        .ok_or_else(|| error(name, "Figure has no admitted receiver"))?;
    GraphicsPropertySelection::capture_in_registry(receiver, &guard)
        .map_err(|source| map_figure_error(name, source))
}

fn check_parent<'a>(
    guard: &'a PlotRegistry,
    runtime: &RuntimeContext,
    parent: &GraphicsPropertySelection,
    role: Role,
    name: &'static str,
) -> BuiltinResult<&'a FigureState> {
    let state = owned_figure(guard, runtime, parent, name)?;
    if state.app_menus.closing {
        return Err(error(name, "cannot parent menus during Figure deletion"));
    }
    match parent.receiver().kind() {
        GraphicsReceiverKind::Figure { .. } => Ok(state),
        GraphicsReceiverKind::Menu if role == Role::Item => {
            // A Menu is allowed under an exact live Menu or ContextMenu.
            state
                .app_menus
                .entry(parent.receiver())
                .filter(|entry| {
                    !entry.deletion_reserved && entry.value.is_visible_to(Some(runtime))
                })
                .ok_or_else(|| error(name, "menu parent has retired"))?;
            Ok(state)
        }
        _ => Err(error(
            name,
            "parent must be a Figure or an admitted menu container",
        )),
    }
}

fn text(value: &Value, name: &'static str) -> BuiltinResult<String> {
    let valid = match value {
        Value::String(value) => value
            .as_str()
            .is_some_and(|text| text.len() <= MAX_MENU_TEXT_BYTES),
        Value::CharArray(array) => {
            matches!(array.shape(), [1, _] | [0, 0]) && array.data().len() <= MAX_MENU_TEXT_BYTES
        }
        _ => false,
    };
    if !valid {
        return Err(error(name, "expected bounded scalar menu text"));
    }
    super::super::super::style::value_as_string(value)
        .ok()
        .flatten()
        .filter(|text| text.len() <= MAX_MENU_TEXT_BYTES)
        .ok_or_else(|| error(name, "expected bounded scalar menu text"))
}

#[derive(Default)]
struct PropertyEdits<'a> {
    position: Option<usize>,
    tooltip: Option<&'a Value>,
    user_data: Option<&'a Value>,
    create: Option<&'a Value>,
    delete: Option<&'a Value>,
}

impl PropertyEdits<'_> {
    fn is_empty(&self) -> bool {
        self.tooltip.is_none()
            && self.user_data.is_none()
            && self.create.is_none()
            && self.delete.is_none()
    }

    fn retain(self, runtime: &RuntimeContext, name: &'static str) -> BuiltinResult<UserProperties> {
        let _scope = runtime.enter();
        let retain = |value: Option<&Value>| {
            value
                .map(|value| callbacks::retain_value_in_context(Some(runtime), value.clone(), name))
                .transpose()
        };
        Ok(UserProperties {
            tooltip: retain(self.tooltip)?,
            user_data: retain(self.user_data)?,
            create: self
                .create
                .map(|value| lifecycle::LifecycleAction::prepare(runtime, value, "CreateFcn"))
                .transpose()?,
            delete: self
                .delete
                .map(|value| lifecycle::LifecycleAction::prepare(runtime, value, "DeleteFcn"))
                .transpose()?,
        })
    }
}

impl UserProperties {
    fn replace_present(self, current: &mut Self) -> Self {
        Self {
            tooltip: self
                .tooltip
                .and_then(|value| current.tooltip.replace(value)),
            user_data: self
                .user_data
                .and_then(|value| current.user_data.replace(value)),
            create: self.create.and_then(|value| current.create.replace(value)),
            delete: self.delete.and_then(|value| current.delete.replace(value)),
        }
    }
}

fn assign_field<'a>(
    fields: &mut Fields,
    properties: &mut PropertyEdits<'a>,
    role: Role,
    key: &str,
    value: &'a Value,
    name: &'static str,
) -> BuiltinResult<()> {
    match key {
        "tag" => fields.tag = text(value, name)?,
        "userdata" => properties.user_data = Some(value),
        "createfcn" => properties.create = Some(value),
        "deletefcn" => properties.delete = Some(value),
        "tooltip" if role == Role::Item => {
            fields.tooltip = app_control::bounded_ui_display_text(value, name)?;
            properties.tooltip = Some(value);
        }
        "handlevisibility" => {
            fields.visibility = GraphicsHandleVisibility::parse(&text(value, name)?)
                .ok_or_else(|| error(name, "HandleVisibility must be on, callback or off"))?;
        }
        "interruptible" => fields.interruptible = app_control::parse_ui_switch(value, name)?,
        "busyaction" => {
            let choice = text(value, name)?;
            fields.busy_cancel = match choice.to_ascii_lowercase().as_str() {
                "queue" => false,
                "cancel" => true,
                _ => return Err(error(name, "BusyAction must be queue or cancel")),
            };
        }
        "text" | "label" if role == Role::Item => fields.text = text(value, name)?,
        "position" if role == Role::Item => {
            properties.position = Some(parse_position(value, name)?)
        }
        "foregroundcolor" if role == Role::Item => {
            fields.foreground = Some(app_control::parse_ui_color(value, name)?);
        }
        "accelerator" if role == Role::Item => {
            let label = text(value, name)?;
            let mut letters = label.chars();
            let key = letters.next();
            if key.is_some_and(char::is_control) || letters.next().is_some() {
                return Err(error(
                    name,
                    "Accelerator must be empty or one printable character",
                ));
            }
            fields.accelerator = key;
        }
        "visible" if role == Role::Item => {
            fields.visible = app_control::parse_ui_switch(value, name)?
        }
        "enable" if role == Role::Item => {
            fields.enabled = app_control::parse_ui_switch(value, name)?
        }
        "separator" if role == Role::Item => {
            fields.separator = app_control::parse_ui_switch(value, name)?
        }
        "checked" if role == Role::Item => {
            fields.checked = app_control::parse_ui_switch(value, name)?
        }
        _ => return Err(error(name, "unsupported menu property")),
    }
    Ok(())
}

struct CapturedEdit {
    role: Role,
    fields: Fields,
    parent: GraphicsReceiverRef,
    generation: Option<Arc<std::sync::atomic::AtomicBool>>,
}

struct PreparedEdit {
    structure: PreparedStructure,
    parent: GraphicsReceiverRef,
    insertion: Option<usize>,
}

fn callback_key(role: Role, key: &str) -> bool {
    match role {
        Role::Item => matches!(key, "menuselectedfcn" | "callback"),
        Role::Context => matches!(key, "contextmenuopeningfcn" | "callback"),
    }
}

#[allow(clippy::large_enum_variant)]
enum ActionEdit {
    Unchanged,
    Clear,
    Replace(activation::PreparedAction),
}

impl ActionEdit {
    fn changed_visibility(&self, current: bool) -> Option<bool> {
        match self {
            Self::Unchanged => None,
            Self::Clear => current.then_some(false),
            Self::Replace(_) => Some(true),
        }
    }
}

struct EditIntent<'a> {
    fields: &'a Fields,
    parent: Option<GraphicsPropertySelection>,
    roots_changed: bool,
    action: &'a ActionEdit,
    position: Option<usize>,
}

pub(crate) async fn set(
    runtime: Option<&RuntimeContext>,
    selection: &GraphicsPropertySelection,
    args: FunctionArgumentView<'_>,
    name: &'static str,
) -> BuiltinResult<()> {
    let runtime = runtime.ok_or_else(|| error(name, "menu requires its original runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), name)?;
    if args.is_empty() || !args.len().is_multiple_of(2) || args.len() > 64 {
        return Err(error(name, "expected bounded name-value property pairs"));
    }
    let captured = {
        let guard = registry();
        let state = owned_figure(&guard, runtime, selection, name)?;
        let entry = state
            .app_menus
            .entry(selection.receiver())
            .ok_or_else(|| error(name, "menu has retired"))?;
        CapturedEdit {
            role: entry.role,
            fields: entry.fields.clone(),
            parent: entry.parent.clone(),
            generation: state.app_menus.edit_generation(),
        }
    };
    if args.len() == 2 && text(&args[0], name)?.eq_ignore_ascii_case("Children") {
        return set_children(runtime, &work, selection, args, name).await;
    }
    if captured.role == Role::Context
        && args.len() == 2
        && text(&args[0], name)?.eq_ignore_ascii_case("Visible")
    {
        return super::context::set_legacy_popup_visibility(
            runtime, &work, selection, &args[1], name,
        )
        .await;
    }
    let mut fields = captured.fields.clone();
    let mut parent = None;
    let mut properties = PropertyEdits::default();
    let mut callback = None;
    for pair in args.chunks_exact(2) {
        let key = text(&pair[0], name)?.to_ascii_lowercase();
        let value = pair.get(1).expect("property value");
        if key == "parent" {
            parent = Some(select_parent(Some(value), name)?);
        } else if callback_key(captured.role, &key) {
            callback = Some(value);
        } else if captured.role == Role::Item
            && matches!(key.as_str(), "contextmenu" | "uicontextmenu")
        {
            check_inert_context_menu(runtime, value, name)?;
        } else {
            assign_field(
                &mut fields,
                &mut properties,
                captured.role,
                &key,
                value,
                name,
            )?;
        }
    }
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    retirement.arm();
    let action = if let Some(value) = callback {
        let _scope = runtime.enter();
        activation::prepare_callback(runtime, value, captured.role)?
            .map_or(ActionEdit::Clear, ActionEdit::Replace)
    } else {
        ActionEdit::Unchanged
    };
    if parent.is_some() || properties.position.is_some() {
        let guard = registry();
        let state = owned_figure(&guard, runtime, selection, name)?;
        if unchanged_edited_entry(state, selection, &captured, name)?.deletion_reserved {
            return Err(error(name, "cannot move a menu during its deletion"));
        }
    }
    if let Some(parent) = parent.as_ref().filter(|parent| {
        !parent
            .figure_receiver()
            .shares_lease(selection.figure_receiver())
    }) {
        let position = properties.position;
        let roots = properties.retain(runtime, name)?;
        return reparent::move_menu(
            runtime,
            &work,
            selection,
            parent,
            &captured,
            reparent::MoveEdit {
                fields,
                roots,
                action,
                position,
            },
            name,
        )
        .await;
    }
    let Some(PreparedEdit {
        structure,
        parent,
        insertion,
    }) = prepare_edit(
        runtime,
        selection,
        &captured,
        EditIntent {
            fields: &fields,
            parent,
            roots_changed: !properties.is_empty(),
            action: &action,
            position: properties.position,
        },
        name,
    )?
    else {
        return work.check();
    };
    let roots = properties.retain(runtime, name)?;
    let apply = |state: &mut FigureState, action: Option<Option<activation::MenuCallback>>| {
        let entry = apply_edit(
            &mut state.app_menus,
            selection.receiver(),
            fields,
            parent,
            insertion,
        );
        let previous = action.and_then(|action| std::mem::replace(&mut entry.callback, action));
        (roots.replace_present(&mut entry.properties), previous)
    };
    let clear = matches!(&action, ActionEdit::Clear);
    let ((old_properties, old_callback), presentation) = match action {
        ActionEdit::Replace(action) => {
            let admitted = admit_structure(runtime, &work, selection, structure, name)?;
            action.install(selection.receiver(), |callback| {
                commit_admitted_structure(runtime, &work, selection, admitted, name, |state| {
                    apply(state, Some(Some(callback)))
                })
            })?
        }
        ActionEdit::Unchanged | ActionEdit::Clear => {
            commit_presented_structure(runtime, &work, selection, structure, name, |state| {
                apply(state, clear.then_some(None))
            })?
        }
    };
    drop(old_properties);
    if clear && old_callback.is_some() {
        if let Some(queue) = runtime
            .service_ports()
            .graphics_callback_queue()
            .and_then(|queue| queue.upgrade())
        {
            queue.clear_graphics_property_response(
                selection.receiver(),
                activation::callback_property(captured.role).1,
            );
        }
    }
    drop(old_callback);
    drop(retirement);
    presentation.complete(runtime, &work).await
}

fn unchanged_edited_entry<'a>(
    state: &'a FigureState,
    selection: &GraphicsPropertySelection,
    captured: &CapturedEdit,
    name: &'static str,
) -> BuiltinResult<&'a Entry> {
    state
        .app_menus
        .entry(selection.receiver())
        .filter(|entry| {
            entry.role == captured.role
                && entry.parent.shares_lease(&captured.parent)
                && entry.fields == captured.fields
                && state
                    .app_menus
                    .unchanged_since(captured.generation.as_ref())
        })
        .ok_or_else(|| error(name, "menu changed while preparing its properties"))
}

fn prepare_edit(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    captured: &CapturedEdit,
    intent: EditIntent<'_>,
    name: &'static str,
) -> BuiltinResult<Option<PreparedEdit>> {
    let EditIntent {
        fields,
        parent,
        roots_changed,
        action,
        position,
    } = intent;
    let guard = registry();
    let state = owned_figure(&guard, runtime, selection, name)?;
    let entry = unchanged_edited_entry(state, selection, captured, name)?;
    let parent = if let Some(parent) = &parent {
        if !parent
            .figure_receiver()
            .shares_lease(selection.figure_receiver())
        {
            return Err(error(
                name,
                "moving menus to a different Figure is unavailable",
            ));
        }
        check_parent(&guard, runtime, parent, captured.role, name)?;
        parent.receiver()
    } else {
        &entry.parent
    };
    let reparented = !entry.parent.shares_lease(parent);
    let insertion = position_insertion(state, parent, position, Some(entry), name)?
        .or_else(|| reparented.then(|| state.app_menus.entries.len() - 1));
    let action_change = action.changed_visibility(entry.callback.is_some());
    if insertion.is_none() && &entry.fields == fields && !roots_changed && action_change.is_none() {
        return Ok(None);
    }
    if reparented {
        check_move(state, selection, parent, name)?;
    }
    let appearance_changed = entry.fields.text != fields.text
        || entry.fields.foreground != fields.foreground
        || entry.fields.tooltip != fields.tooltip
        || entry.fields.accelerator != fields.accelerator
        || entry.fields.checked != fields.checked
        || entry.fields.separator != fields.separator
        || entry.fields.visible != fields.visible
        || entry.fields.enabled != fields.enabled;
    let parent = parent.clone();
    // Stage the registry permutation in paint order before submitting it.
    let ordered = state
        .app_menus
        .entries
        .iter()
        .filter(|candidate| insertion.is_none() || !std::ptr::eq(*candidate, entry));
    let insert = insertion.unwrap_or(state.app_menus.entries.len());
    let ordered = ordered
        .clone()
        .take(insert)
        .chain(insertion.map(|_| entry))
        .chain(ordered.skip(insert));
    let items = project_rows_with_edit(
        selection.figure_receiver(),
        ordered,
        Some(ProjectedEdit {
            receiver: selection.receiver(),
            parent: &parent,
            fields,
            has_callback: action_change,
        }),
        name,
    )?;
    let mut update = finish_bar(state, selection, items, name)?;
    if let Some(available) = action_change {
        if matches!(&update, MenuBarUpdate::Unchanged) {
            let slot = entry.slot;
            if let Some(bar) = state.figure.app_menu_bar().filter(|bar| {
                menu_bar_matches(
                    state,
                    selection.figure_receiver(),
                    bar.revision(),
                    selection.receiver(),
                    false,
                )
            }) {
                update = MenuBarUpdate::Replace(Some(bar.revise_callback(slot, available)));
            }
        }
    }
    let changes_context = (insertion.is_some() || appearance_changed || action_change.is_some())
        && (super::context::assigned_ancestor(&guard.plot_children, state, selection.receiver())
            || super::context::assigned_ancestor(&guard.plot_children, state, &parent));
    Ok(Some(PreparedEdit {
        structure: PreparedStructure::capture(state, update, changes_context),
        parent,
        insertion,
    }))
}

fn check_move(
    state: &FigureState,
    selection: &GraphicsPropertySelection,
    parent: &GraphicsReceiverRef,
    name: &'static str,
) -> BuiltinResult<()> {
    let contains_selected = |receiver| {
        menu_ancestors(state, receiver)
            .any(|ancestor| ancestor.receiver.shares_lease(selection.receiver()))
    };
    if contains_selected(parent) {
        return Err(error(name, "a menu cannot be parented to its own subtree"));
    }
    Ok(())
}

fn apply_edit<'a>(
    tree: &'a mut MenuTree,
    receiver: &GraphicsReceiverRef,
    fields: Fields,
    parent: GraphicsReceiverRef,
    insertion: Option<usize>,
) -> &'a mut Entry {
    let index = tree
        .entries
        .iter()
        .position(|entry| entry.receiver.shares_lease(receiver))
        .expect("validated menu");
    if let Some(insertion) = insertion {
        let mut entry = tree.entries.remove(index);
        entry.parent = parent;
        entry.fields = fields;
        tree.entries.insert(insertion, entry);
        &mut tree.entries[insertion]
    } else {
        tree.entries[index].fields = fields;
        &mut tree.entries[index]
    }
}

fn menu_ancestors<'a>(
    state: &'a FigureState,
    receiver: &'a GraphicsReceiverRef,
) -> impl Iterator<Item = &'a Entry> + 'a {
    core::iter::successors(state.app_menus.entry(receiver), |entry| {
        state.app_menus.entry(&entry.parent)
    })
    .take(state.app_menus.entries.len())
}

/// Raw owned edges; the language's `Children` ordering and HandleVisibility
/// filter are separate from how a menu presenter walks these entries.
#[cfg(test)]
pub(in super::super) fn child_receivers_in_paint_order(
    runtime: &RuntimeContext,
    parent: &GraphicsPropertySelection,
) -> BuiltinResult<Vec<GraphicsReceiverRef>> {
    const NAME: &str = "menu children";
    let work = CoordinateWork::admit(Some(runtime), NAME)?;
    let guard = registry();
    let state = check_parent(&guard, runtime, parent, Role::Item, NAME)?;
    work.check()?;
    Ok(state
        .app_menus
        .entries
        .iter()
        .filter(|entry| {
            entry.parent.shares_lease(parent.receiver()) && entry.value.is_visible_to(Some(runtime))
        })
        .map(|entry| entry.receiver.clone())
        .collect())
}

pub(super) fn visible_children<'a>(
    guard: &PlotRegistry,
    state: &'a FigureState,
    runtime: &'a RuntimeContext,
    parent: &GraphicsPropertySelection,
    for_read: bool,
) -> impl DoubleEndedIterator<Item = (usize, &'a Entry)> + 'a {
    let show_hidden = guard.root_show_hidden_handles;
    let in_callback = runtime
        .graphics_callback_mutation()
        .is_some_and(|scope| scope.is_live())
        || (for_read && callbacks::lifecycle::can_discover(guard, state, runtime));
    let parent = parent.receiver().clone();
    state
        .app_menus
        .entries
        .iter()
        .enumerate()
        .filter(move |(_, entry)| {
            entry.role == Role::Item
                && entry.parent.shares_lease(&parent)
                && entry.discoverable(runtime, in_callback, show_hidden)
        })
}

async fn set_children(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    args: FunctionArgumentView<'_>,
    name: &'static str,
) -> BuiltinResult<()> {
    if args.len() != 2 || !text(&args[0], name)?.eq_ignore_ascii_case("children") {
        return Err(error(name, "expected a single Children assignment"));
    }
    let children = match &args[1] {
        value @ Value::HandleObject(_) => std::slice::from_ref(value),
        Value::ObjectArray(array)
            if array.len() <= MAX_MENU_ITEMS as usize
                && (array.class_name().is(UI_MENU)
                    || (array.is_empty()
                        && array
                            .class_name()
                            .is(runmat_types::standard::GRAPHICS_PLACEHOLDER)))
                && matches!(array.shape(), [1, _] | [_, 1] | [0, 0]) =>
        {
            array.data()
        }
        _ => {
            return Err(error(
                name,
                "Children requires a vector of exact Menu handles",
            ))
        }
    };
    let children = children
        .iter()
        .map(|child| {
            select_graphics_property(child, name)?
                .map(|selected| selected.receiver().clone())
                .ok_or_else(|| error(name, "Children requires a live Menu handle"))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let (structure, order) = {
        let guard = registry();
        let state = owned_figure(&guard, runtime, selection, name)?;
        let parent = state
            .app_menus
            .entry(selection.receiver())
            .ok_or_else(|| error(name, "Children requires an exact Menu or ContextMenu"))?;
        let siblings: Vec<_> = visible_children(&guard, state, runtime, selection, false).collect();
        if children.len() != siblings.len() {
            return Err(error(
                name,
                "Children must permute exactly the visible children",
            ));
        }
        let mut seen = [false; MAX_MENU_ITEMS as usize];
        let mut order: Vec<_> = (0..state.app_menus.entries.len()).collect();
        // MATLAB lists these handles in reverse paint order. Hidden siblings stay
        // in their actual positions; they cannot leak through get or set.
        for ((destination, _), requested) in siblings.iter().zip(children.iter().rev()) {
            let source = siblings
                .iter()
                .find_map(|(index, entry)| entry.receiver.shares_lease(requested).then_some(*index))
                .ok_or_else(|| error(name, "Children contains an unrelated or hidden Menu"))?;
            if std::mem::replace(&mut seen[source], true) {
                return Err(error(
                    name,
                    "Children contains the same Menu more than once",
                ));
            }
            order[*destination] = source;
        }
        work.check()?;
        if order.iter().copied().eq(0..order.len()) {
            return Ok(());
        }
        if parent.deletion_reserved
            || siblings
                .iter()
                .any(|(index, entry)| entry.deletion_reserved && order[*index] != *index)
        {
            return Err(error(name, "cannot reorder Children reserved for deletion"));
        }
        let update = prepare_bar(
            state,
            selection,
            order.iter().map(|&index| &state.app_menus.entries[index]),
            name,
        )?;
        let changes_context =
            super::context::assigned_ancestor(&guard.plot_children, state, selection.receiver());
        (
            PreparedStructure::capture(state, update, changes_context),
            order,
        )
    };
    let ((), presentation) =
        commit_presented_structure(runtime, work, selection, structure, name, |state| {
            let entries = std::mem::take(&mut state.app_menus.entries);
            let mut old: Vec<_> = entries.into_iter().map(Some).collect();
            state.app_menus.entries = order
                .into_iter()
                .map(|index| old[index].take().expect("validated menu permutation"))
                .collect();
        })?;
    presentation.complete(runtime, work).await
}

pub(crate) async fn try_delete(
    runtime: Option<&RuntimeContext>,
    value: &Value,
) -> BuiltinResult<bool> {
    const NAME: &str = "delete";
    let Value::HandleObject(handle) = value else {
        return Ok(false);
    };
    if handle.class_name != UI_MENU && handle.class_name != UI_CONTEXT_MENU {
        return Ok(false);
    }
    let runtime =
        runtime.ok_or_else(|| error(NAME, "menu deletion requires its original runtime"))?;
    let selection = {
        let _scope = runtime.enter();
        select_graphics_property(value, NAME)?
            .filter(|selection| {
                selection.receiver().kind() == GraphicsReceiverKind::Menu
                    && graphics_receiver_class(selection.receiver())
                        .is_some_and(|class| handle.class_name == class)
            })
            .ok_or_else(|| error(NAME, "expected an exact live menu"))?
    };
    delete(runtime, &selection).await?;
    Ok(true)
}

async fn delete(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
) -> BuiltinResult<()> {
    const NAME: &str = "delete";
    let work = CoordinateWork::admit(Some(runtime), NAME)?;
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    let initial = {
        let guard = registry();
        let state = owned_figure(&guard, runtime, selection, NAME)?;
        let root = state
            .app_menus
            .entry(selection.receiver())
            .ok_or_else(|| error(NAME, "expected an exact live menu"))?;
        // A second delete on this same exact reserved subtree leaves the
        // first operation responsible for its callbacks and retirement.
        if root.deletion_reserved {
            return Ok(());
        }
        let subtree = MenuSubtree::capture(state, selection.receiver());
        let mut callbacks = Vec::new();
        for receiver in &subtree.0 {
            let entry = state
                .app_menus
                .entry(receiver)
                .ok_or_else(|| error(NAME, "menu subtree changed"))?;
            if entry.deletion_reserved {
                return Err(error(NAME, "a nested menu deletion is already active"));
            }
            if let Some(action) = entry
                .properties
                .delete
                .as_ref()
                .filter(|action| action.is_callable())
            {
                callbacks.push((receiver.clone(), action.clone()));
            }
        }
        (
            prepare_delete(&guard.plot_children, state, selection, &subtree, NAME)?,
            subtree,
            callbacks,
        )
    };
    let (mut prepared, subtree, callbacks) = initial;
    let mut cleanup = None;
    let mut first_error = None;
    let refresh;
    let selection = if callbacks.is_empty() {
        selection
    } else {
        // A known presentation refusal must not invoke any user callback.
        let admitted = admit_structure(runtime, &work, selection, prepared, NAME)?;
        {
            let mut guard = registry();
            work.check()?;
            let state = owned_figure(&guard, runtime, selection, NAME)?;
            if !FigureOwner::ptr_eq(&state.figure.snapshot(), &admitted.source)
                || !state
                    .app_menus
                    .unchanged_since(admitted.generation.as_ref())
            {
                return Err(error(NAME, "menu changed before deletion callbacks"));
            }
            let state = guard
                .figures
                .get_mut(&selection.figure_handle())
                .expect("admitted menu Figure");
            state.app_menus.bump_edit_generation();
            for entry in state
                .app_menus
                .entries
                .iter_mut()
                .filter(|entry| subtree.contains(&entry.receiver))
            {
                entry.deletion_reserved = true;
            }
        }
        // A callback may already have performed effects when its future
        // fails or is dropped. Retire the original subtree exactly once.
        cleanup = Some(UnreturnedMenu {
            runtime,
            receiver: Some(selection.receiver().clone()),
        });
        first_error = run_deletion_callbacks(runtime, &work, callbacks, NAME).await?;
        {
            let guard = registry();
            refresh = GraphicsPropertySelection::capture_in_registry(
                selection.receiver().clone(),
                &guard,
            )
            .map_err(|cause| map_figure_error(NAME, cause))?;
            let state = owned_figure(&guard, runtime, &refresh, NAME)?;
            prepared = prepare_delete(&guard.plot_children, state, &refresh, &subtree, NAME)?;
        }
        &refresh
    };
    let admitted = admit_structure(runtime, &work, selection, prepared, NAME)?;
    let (retired, presentation) = commit_admitted_structure_and_children(
        runtime,
        &work,
        selection,
        admitted,
        NAME,
        |state, children| subtree.retire(children, state),
    )?;
    retirement.arm();
    release_retired_entries(runtime, retired);
    if let Some(cleanup) = cleanup.as_mut() {
        cleanup.receiver = None;
    }
    drop(retirement);
    let result = presentation.complete(runtime, &work).await;
    first_error.map_or(result, Err)
}

type DeletionCallbacks = Vec<(GraphicsReceiverRef, lifecycle::LifecycleAction)>;

async fn run_deletion_callbacks(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    callbacks: DeletionCallbacks,
    name: &'static str,
) -> BuiltinResult<Option<crate::RuntimeError>> {
    let mut first_error = None;
    for (receiver, action) in callbacks {
        work.check()?;
        {
            let mut guard = registry();
            let selection =
                GraphicsPropertySelection::capture_in_registry(receiver.clone(), &guard)
                    .map_err(|cause| map_figure_error(name, cause))?;
            owned_figure(&guard, runtime, &selection, name)?;
            let state = guard
                .figures
                .get_mut(&selection.figure_handle())
                .expect("callback's Figure");
            let entry = state
                .app_menus
                .entries
                .iter_mut()
                .find(|entry| entry.receiver.shares_lease(&receiver) && entry.deletion_reserved)
                .ok_or_else(|| error(name, "deleting callback receiver retired"))?;
            entry.deleting = true;
        }
        if let Err(error) = action.invoke(runtime, &receiver).await {
            if first_error.is_none() {
                first_error = Some(error)
            }
        }
    }
    Ok(first_error)
}

/// The language `close` command owns callbacks; low-level Figure retirement
/// still cannot execute user code (provisional and canceled teardown use it).
pub(crate) async fn close_owned_figure_menus(
    runtime: &RuntimeContext,
    receiver: &GraphicsReceiverRef,
) -> BuiltinResult<bool> {
    close_owned_figure_with_callbacks(runtime, receiver, "close", false).await
}

pub(in super::super) async fn close_owned_figure_with_callbacks(
    runtime: &RuntimeContext,
    receiver: &GraphicsReceiverRef,
    name: &'static str,
    force: bool,
) -> BuiltinResult<bool> {
    let needed = {
        let guard = registry();
        let selection = GraphicsPropertySelection::capture_in_registry(receiver.clone(), &guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        let state = selection
            .validate(&guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        force
            || state.app_menus.closing
            || app_control::lifecycle::figure_needs_deletion(state)
            || super::super::axes_language::figure_has_delete_callbacks(state)
            || state.app_menus.entries.iter().any(|entry| {
                entry.deletion_reserved
                    || entry
                        .properties
                        .delete
                        .as_ref()
                        .is_some_and(lifecycle::LifecycleAction::is_callable)
            })
    };
    if !needed {
        return Ok(false);
    }
    let work = CoordinateWork::admit(Some(runtime), name)?;
    let (callbacks, controls, axes_deletes) = {
        let mut guard = registry();
        work.check()?;
        let selection = GraphicsPropertySelection::capture_in_registry(receiver.clone(), &guard)
            .map_err(|cause| map_figure_error(name, cause))?;
        let state = owned_figure(&guard, runtime, &selection, name)?;
        if state.app_menus.closing {
            return Ok(true);
        }
        if state
            .app_menus
            .entries
            .iter()
            .any(|entry| entry.deletion_reserved)
        {
            return Err(error(
                name,
                "a menu deletion is already active in this Figure",
            ));
        }
        let controls =
            app_control::lifecycle::FigureDeletion::capture(runtime, &selection, state, name)?;
        let axes_deletes = super::super::axes_language::figure_delete_actions(state);
        let mut callbacks = Vec::new();
        for root in state
            .app_menus
            .entries
            .iter()
            .filter(|entry| entry.parent.shares_lease(receiver))
        {
            for child in MenuSubtree::capture(state, &root.receiver).0 {
                let entry = state
                    .app_menus
                    .entry(&child)
                    .ok_or_else(|| error(name, "menu subtree changed"))?;
                if let Some(action) = entry
                    .properties
                    .delete
                    .as_ref()
                    .filter(|action| action.is_callable())
                {
                    callbacks.push((child, action.clone()));
                }
            }
        }
        let state = guard
            .figures
            .get_mut(&selection.figure_handle())
            .expect("admitted Figure");
        state.app_menus.closing = true;
        state.app_menus.bump_edit_generation();
        for entry in &mut state.app_menus.entries {
            entry.deletion_reserved = true;
        }
        controls.reserve(state);
        (callbacks, controls, axes_deletes)
    };
    let mut close = ExactFigureClose {
        runtime,
        receiver: Some(receiver.clone()),
        name,
    };
    let first_error = run_deletion_callbacks(runtime, &work, callbacks, name).await?;
    let control_error = controls.run(runtime, &work, name).await?;
    let axes_error =
        super::super::axes_language::run_figure_delete_actions(runtime, axes_deletes, name).await;
    // The exact scene may have changed within the selected callbacks. Its
    // original Figure receiver, not a stale scene or numeric alias, owns close.
    let close_result = {
        let _scope = runtime.enter();
        close_figure_receiver(name, receiver).map(|_| true)
    };
    if close_result.is_ok() {
        close.receiver = None;
    }
    first_error
        .or(control_error)
        .or(axes_error)
        .map_or(close_result, Err)
}

struct ExactFigureClose<'a> {
    runtime: &'a RuntimeContext,
    receiver: Option<GraphicsReceiverRef>,
    name: &'static str,
}

impl Drop for ExactFigureClose<'_> {
    fn drop(&mut self) {
        if let Some(receiver) = self.receiver.take() {
            let _scope = self.runtime.enter();
            let _ = close_figure_receiver(self.name, &receiver);
        }
    }
}

fn prepare_delete(
    children: &PlotChildRegistry,
    state: &FigureState,
    selection: &GraphicsPropertySelection,
    subtree: &MenuSubtree,
    name: &'static str,
) -> BuiltinResult<PreparedStructure> {
    let update = prepare_bar(state, selection, subtree.remaining(state), name)?;
    let changes_context = super::context::assigned_ancestor(children, state, selection.receiver());
    Ok(PreparedStructure::capture(state, update, changes_context))
}

struct MenuSubtree(Vec<GraphicsReceiverRef>);

fn release_retired_entries(runtime: &RuntimeContext, entries: Vec<Entry>) {
    if let Some(queue) = runtime
        .service_ports()
        .graphics_callback_queue()
        .and_then(|queue| queue.upgrade())
    {
        for entry in &entries {
            if entry.callback.is_some() {
                let (_, kind) = activation::callback_property(entry.role);
                queue.clear_graphics_property_response(&entry.receiver, kind);
            }
        }
    }
    drop(entries);
}

impl MenuSubtree {
    fn capture(state: &FigureState, root: &GraphicsReceiverRef) -> Self {
        let mut subtree = vec![root.clone()];
        let mut index = 0;
        while let Some(parent) = subtree.get(index).cloned() {
            index += 1;
            subtree.extend(
                state
                    .app_menus
                    .entries
                    .iter()
                    .filter(|entry| parent.shares_lease(&entry.parent))
                    .map(|entry| entry.receiver.clone()),
            );
        }
        Self(subtree)
    }

    fn contains(&self, receiver: &GraphicsReceiverRef) -> bool {
        self.0.iter().any(|node| node.shares_lease(receiver))
    }

    fn remaining<'a>(&'a self, state: &'a FigureState) -> impl Iterator<Item = &'a Entry> {
        state
            .app_menus
            .entries
            .iter()
            .filter(|entry| !self.contains(&entry.receiver))
    }

    fn retire(&self, children: &mut PlotChildRegistry, state: &mut FigureState) -> Vec<Entry> {
        super::context::detach_removed(children, state, |receiver| self.contains(receiver));
        let removed: Vec<Entry> = state
            .app_menus
            .entries
            .extract_if(.., |entry| self.contains(&entry.receiver))
            .collect();
        // A deleted item's running callback keeps running, with the item's
        // Interruptible as it was at deletion.
        for entry in &removed {
            if let Some(callback) = &entry.callback {
                callback
                    .ingress
                    .revoke_for_source_deletion(entry.fields.interruptible);
            }
        }
        removed
    }
}

/// Construction may leave a scene update in flight. Retire only the object
/// whose result was never returned, even if cancellation or reentry changed
/// another part of the Figure before the presentation settled.
struct UnreturnedMenu<'a> {
    runtime: &'a RuntimeContext,
    receiver: Option<GraphicsReceiverRef>,
}

impl Drop for UnreturnedMenu<'_> {
    fn drop(&mut self) {
        let Some(receiver) = self.receiver.take() else {
            return;
        };
        let runtime = self.runtime;
        let _scope = runtime.enter();
        let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
        retirement.arm();
        let (retired, repaint) = {
            let mut guard = registry();
            let Ok(selection) =
                GraphicsPropertySelection::capture_in_registry(receiver.clone(), &guard)
            else {
                return;
            };
            let Ok(state) = selection.validate(&guard) else {
                return;
            };
            let subtree = MenuSubtree::capture(state, &receiver);
            let changes_context =
                super::context::assigned_ancestor(&guard.plot_children, state, &receiver);
            // The existing bounded projection stays valid when an exact
            // subtree is removed. A violated invariant must retire its stale
            // presentation rather than keeping an unauthorised menu alive.
            let update = prepare_bar(state, &selection, subtree.remaining(state), "uimenu")
                .unwrap_or_else(|cause| {
                    log::error!(
                        "retiring an invalid menu projection during construction cleanup: {cause}"
                    );
                    MenuBarUpdate::Replace(None)
                });
            let changed = changes_context || matches!(&update, MenuBarUpdate::Replace(_));
            let figure = selection.figure_handle();
            if changed {
                get_state_mut(&mut guard, figure);
            }
            let PlotRegistry {
                figures,
                plot_children,
                ..
            } = &mut *guard;
            let state = figures.get_mut(&figure).expect("validated Figure");
            state.app_menus.bump_edit_generation();
            let retired = subtree.retire(plot_children, state);
            if let MenuBarUpdate::Replace(bar) = update {
                state.figure.replace_app_menu_bar(bar);
            }
            if changed {
                state.revision = state.revision.wrapping_add(1);
                if let Some(scope) = runtime.graphics_callback_mutation() {
                    // Cleanup owns the original receiver, never a replacement
                    // callback scope that may have superseded this invocation.
                    let _ = scope.record_successor(
                        selection.figure_receiver(),
                        selection.scene_lease(),
                        &state.scene_lease,
                    );
                }
            }
            (
                retired,
                changed.then(|| selection.figure_receiver().clone()),
            )
        };
        release_retired_entries(runtime, retired);
        if let Some(figure) = repaint.filter(|_| !runtime.is_cancelled()) {
            if let Ok(service) = runtime
                .service_ports()
                .require_graphics_presentation("uimenu")
            {
                let _ = service.stage_scene(figure);
            }
        }
    }
}
