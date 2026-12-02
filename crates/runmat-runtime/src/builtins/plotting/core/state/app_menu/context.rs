//! Resolve immutable ContextMenu rows only for the exact presented owner.

use super::projection::project_rows;
use super::*;
#[cfg(any(test, feature = "app-ui"))]
use crate::builtins::plotting::properties::select_graphics_property;
use crate::context::RuntimeContextLocalId;
use runmat_plot::plots::menu_bar::MenuBarItem;

const NAME: &str = "ContextMenu";

/// Capture one of the two documented `open` forms. Keep this at the same
/// qualification gate as the ContextMenu constructor until the selected host
/// can return its actual popup-presentation disposition.
#[cfg(any(test, feature = "app-ui"))]
pub(in super::super) fn prepare_explicit_context_open(
    runtime: &RuntimeContext,
    context: &GraphicsPropertySelection,
    coordinates: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<runmat_plot::plots::app_geometry::ProgrammaticContextPopup> {
    use crate::builtins::common::tensor::{is_scalar_tensor, tensor_value_f64};
    use runmat_plot::plots::app_geometry::{ContextMenuPosition, ProgrammaticContextPopup};
    let work = CoordinateWork::admit(Some(runtime), "open")?;
    let invalid_coordinates = || {
        error(
            "open",
            "expected two integer scalar coordinates or a two-element row vector",
        )
    };
    let scalar = |value: &Value| match value {
        Value::Num(value) => Some(*value),
        Value::Int(value) => Some(value.to_f64()),
        Value::Tensor(tensor) if is_scalar_tensor(tensor) => Some(tensor_value_f64(tensor, 0)),
        _ => None,
    };
    let position = match coordinates.len() {
        1 => match &coordinates[0] {
            Value::Tensor(tensor) if tensor.shape() == [1, 2] && tensor.len() == 2 => {
                [tensor_value_f64(tensor, 0), tensor_value_f64(tensor, 1)]
            }
            _ => return Err(invalid_coordinates()),
        },
        2 => [
            scalar(&coordinates[0]).ok_or_else(invalid_coordinates)?,
            scalar(&coordinates[1]).ok_or_else(invalid_coordinates)?,
        ],
        _ => return Err(invalid_coordinates()),
    };
    let position = ContextMenuPosition::new(position).ok_or_else(invalid_coordinates)?;
    let (rows, generation) = {
        let guard = registry();
        let state = owned_figure(&guard, runtime, context, "open")?;
        if !explicit_context_matches(state, context.receiver()) {
            return Err(error(
                "open",
                "expected a selected ContextMenu parented to a visible uifigure",
            ));
        }
        (
            project_rows(context.receiver(), &state.app_menus.entries, "open")?,
            state.app_menus.edit_generation(),
        )
    };
    let owner = runtime.local_identity();
    let number = context.figure_handle();
    let figure = context.figure_receiver().clone();
    let menu = context.receiver().clone();
    let scene = context.scene_lease().clone();
    let cancellation = runtime.cancellation();
    work.check()?;
    ProgrammaticContextPopup::new(
        figure.clone(),
        scene.clone(),
        menu.clone(),
        position,
        rows,
        generation
            .clone()
            .ok_or_else(|| error("open", "menu order was never issued"))?,
        move || {
            !cancellation.is_cancelled()
                && registry().figures.get(&number).is_some_and(|state| {
                    state.control_owner == Some(owner)
                        && state.scene_lease.shares_lease(&scene)
                        && state
                            .figure_receiver
                            .as_ref()
                            .is_some_and(|issued| issued.shares_lease(&figure))
                        && state.app_menus.unchanged_since(generation.as_ref())
                        && explicit_context_matches(state, &menu)
                })
        },
    )
    .ok_or_else(|| {
        error(
            "open",
            "the explicit selected ContextMenu no longer belongs to its Figure",
        )
    })
}

#[cfg(any(test, feature = "app-ui"))]
pub(crate) async fn dispatch_explicit_context_open(
    runtime: &RuntimeContext,
    value: &Value,
    coordinates: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<()> {
    use runmat_plot::plots::app_geometry::ProgrammaticPopupReceipt;
    // The host opens the popup on the scene it presents: show pending
    // changes (a new child, a moved control) first, as drawnow would.
    crate::builtins::plotting::drawnow::present_without_callbacks(runtime, "open").await?;
    let receiver = {
        let _scope = runtime.enter();
        select_graphics_property(value, "open")?
            .ok_or_else(|| error("open", "expected a live selected ContextMenu"))?
    };
    let request = prepare_explicit_context_open(runtime, &receiver, coordinates)?;
    let service = runtime
        .service_ports()
        .require_graphics_presentation("open")
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
    match service
        .prepare_explicit_context_popup(runtime, request)?
        .await?
    {
        ProgrammaticPopupReceipt::Presented
        | ProgrammaticPopupReceipt::OutsideFigure
        | ProgrammaticPopupReceipt::NoVisibleItems => Ok(()),
        ProgrammaticPopupReceipt::Unavailable | ProgrammaticPopupReceipt::Withdrawn => Err(error(
            "open",
            "the selected host did not present the ContextMenu",
        )),
    }
}

/// Read the popup state from the host's acknowledged frame. When the current
/// scene has no acknowledged frame yet, present it first and read again; the
/// state is never guessed.
#[cfg(any(test, feature = "app-ui"))]
pub(super) async fn presented_popup_readback(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    name: &'static str,
) -> BuiltinResult<runmat_plot::plots::app_geometry::ContextPopupReadback> {
    if let Some(readback) = optional_popup_readback(runtime, work, selection, name)? {
        return Ok(readback);
    }
    crate::builtins::plotting::drawnow::present_without_callbacks(runtime, name).await?;
    legacy_popup_readback(runtime, work, selection, name)
}

#[cfg(any(test, feature = "app-ui"))]
pub(super) fn legacy_popup_readback(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    name: &'static str,
) -> BuiltinResult<runmat_plot::plots::app_geometry::ContextPopupReadback> {
    optional_popup_readback(runtime, work, selection, name)?.ok_or_else(|| {
        error(
            name,
            "ContextMenu visibility requires an acknowledged selected viewport",
        )
    })
}

#[cfg(any(test, feature = "app-ui"))]
fn optional_popup_readback(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    name: &'static str,
) -> BuiltinResult<Option<runmat_plot::plots::app_geometry::ContextPopupReadback>> {
    work.check()?;
    let presentation = runtime
        .service_ports()
        .require_graphics_presentation(name)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
    let result = presentation.context_popup_readback(
        runtime,
        selection.figure_receiver(),
        selection.scene_lease(),
        selection.receiver(),
    )?;
    let Some(result) = result else {
        return Ok(None);
    };
    work.check()?;
    let guard = registry();
    let state = owned_figure(&guard, runtime, selection, name)?;
    if !state
        .app_menus
        .entry(selection.receiver())
        .is_some_and(|entry| entry.role == Role::Context)
    {
        return Err(error(
            name,
            "ContextMenu retired during visibility readback",
        ));
    }
    Ok(Some(result))
}

#[cfg(any(test, feature = "app-ui"))]
pub(super) async fn set_legacy_popup_visibility(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    value: &Value,
    name: &'static str,
) -> BuiltinResult<()> {
    use runmat_plot::plots::app_geometry::{
        ContextPopupReadback, ProgrammaticContextPopup, ProgrammaticPopupReceipt,
    };
    let visible = app_control::parse_ui_switch(value, name)?;
    let (generation, owner) = {
        let guard = registry();
        let state = owned_figure(&guard, runtime, selection, name)?;
        if !state
            .app_menus
            .entry(selection.receiver())
            .is_some_and(|entry| entry.role == Role::Context && entry.accepts_input())
        {
            return Err(error(name, "expected an exact live ContextMenu"));
        }
        (state.app_menus.edit_generation(), runtime.local_identity())
    };
    work.check()?;
    if !visible
        && runtime
            .graphics_callback_mutation()
            .is_some_and(|scope| scope.suppress_opening_popup(selection.receiver()))
    {
        // Suppress only this callback's pending popup, even without a
        // completed successor frame. The callback can still settle normally.
        return Ok(());
    }
    let readback = presented_popup_readback(runtime, work, selection, name).await?;
    let posted = match (visible, readback) {
        (true, ContextPopupReadback::Posted(_)) | (false, ContextPopupReadback::Hidden) => return Ok(()),
        (false, ContextPopupReadback::Posted(posted)) => posted,
        (true, ContextPopupReadback::Hidden) => return Err(error(
            name, "opening through legacy Visible requires legacy Position support; use open on a selected uifigure",
        )),
    };
    let number = selection.figure_handle();
    let figure = selection.figure_receiver().clone();
    let menu = selection.receiver().clone();
    let scene = selection.scene_lease().clone();
    let cancellation = runtime.cancellation();
    let request = ProgrammaticContextPopup::withdraw(
        figure.clone(),
        scene.clone(),
        menu.clone(),
        posted,
        move || {
            !cancellation.is_cancelled()
                && registry().figures.get(&number).is_some_and(|state| {
                    state.control_owner == Some(owner)
                        && state.scene_lease.shares_lease(&scene)
                        && state
                            .figure_receiver
                            .as_ref()
                            .is_some_and(|selected| selected.shares_lease(&figure))
                        && state.app_menus.unchanged_since(generation.as_ref())
                        && state.app_menus.entry(&menu).is_some_and(|entry| {
                            entry.role == Role::Context && entry.accepts_input()
                        })
                })
        },
    )
    .ok_or_else(|| {
        error(
            name,
            "context popup withdrawal requires its exact painted opening",
        )
    })?;
    let service = runtime
        .service_ports()
        .require_graphics_presentation(name)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
    match service
        .prepare_explicit_context_popup(runtime, request)?
        .await?
    {
        ProgrammaticPopupReceipt::Withdrawn => Ok(()),
        _ => Err(error(
            name,
            "the selected host did not acknowledge withdrawal of this ContextMenu",
        )),
    }
}

#[cfg(test)]
pub(in super::super) async fn attach_context(
    runtime: &RuntimeContext,
    target: &Value,
    menu: Option<&Value>,
) -> BuiltinResult<()> {
    let target = {
        let _scope = runtime.enter();
        if matches!(target, Value::HandleObject(_)) {
            select_graphics_property(target, NAME)?
                .ok_or_else(|| error(NAME, "expected a live Figure or supported component"))?
        } else {
            super::construction::select_parent(Some(target), NAME)?
        }
    };
    attach_selected_context(runtime, &target, menu).await
}

#[cfg(any(test, feature = "app-ui"))]
async fn attach_selected_context(
    runtime: &RuntimeContext,
    target: &GraphicsPropertySelection,
    menu: Option<&Value>,
) -> BuiltinResult<()> {
    let work = CoordinateWork::admit(Some(runtime), NAME)?;
    let entered = runtime.enter();
    let menu = menu.map(select_context_menu).transpose()?;
    let (prepared, owner, next) = {
        let guard = registry();
        let state = owned_figure(&guard, runtime, target, NAME)?;
        let owner = context_owner(
            &guard.plot_children,
            state,
            runtime.local_identity(),
            target.receiver(),
        )?;
        if state.app_menus.is_closing()
            || matches!(owner, ContextOwner::Control(slot) if !app_control::lifecycle::admits_live_control_mutation(state, slot))
        {
            return Err(error(NAME, "context attachment target is being deleted"));
        }
        let current = attached_menu(&guard.plot_children, state, owner);
        let next = menu
            .as_ref()
            .map(|menu| resolve_attachment(&guard, state, runtime, target, menu))
            .transpose()?;
        work.check()?;
        let unchanged = match (current, next.as_ref()) {
            (None, None) => true,
            (Some(current), Some(next)) => current.shares_lease(next),
            _ => false,
        };
        if unchanged {
            return Ok(());
        }
        (
            super::construction::PreparedStructure::capture(
                state,
                super::construction::MenuBarUpdate::Unchanged,
                true,
            ),
            owner,
            next,
        )
    };
    drop(entered);
    let admitted = super::construction::admit_structure(runtime, &work, target, prepared, NAME)?;
    let ((), presentation) = super::construction::commit_admitted_structure_and_children(
        runtime,
        &work,
        target,
        admitted,
        NAME,
        |state, children| match owner {
            ContextOwner::Figure => state.app_menus.figure_context = next,
            ContextOwner::Axes(index) => {
                state
                    .axes_receivers
                    .get_mut(&index)
                    .expect("selected Axes")
                    .context
                    .menu = next;
            }
            ContextOwner::Control(slot) => {
                state
                    .app_controls
                    .get_mut(&slot)
                    .expect("selected app control")
                    .context_menu = next;
            }
            ContextOwner::Table(id) => {
                state
                    .ui_table_receivers
                    .get_mut(&id)
                    .expect("selected UI table")
                    .context_menu = next;
            }
            ContextOwner::Line(id) => {
                children
                    .entries
                    .get_mut(&id)
                    .expect("selected Line")
                    .context
                    .menu = next;
            }
        },
    )?;
    presentation.complete(runtime, &work).await
}

#[cfg(any(test, feature = "app-ui"))]
fn select_context_menu(value: &Value) -> BuiltinResult<GraphicsPropertySelection> {
    select_graphics_property(value, NAME)?.ok_or_else(|| error(NAME, "expected a live ContextMenu"))
}

#[cfg(any(test, feature = "app-ui"))]
fn is_empty_attachment(value: &Value) -> bool {
    match value {
        Value::Tensor(tensor) => tensor.is_empty() && tensor.shape() == [0, 0],
        Value::ObjectArray(array) => {
            array.is_empty()
                && array
                    .class_name()
                    .is(runmat_types::standard::GRAPHICS_PLACEHOLDER)
        }
        _ => false,
    }
}

/// Prepare the exact menu selection before a Label or its first frame exists.
/// The constructor resolves it again under the child transaction's commit lock.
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
pub(in super::super) fn prepare_control_attachment(
    value: &Value,
) -> BuiltinResult<Option<GraphicsPropertySelection>> {
    (!is_empty_attachment(value))
        .then(|| select_context_menu(value))
        .transpose()
}

#[cfg(any(test, feature = "app-ui"))]
fn resolve_attachment(
    guard: &PlotRegistry,
    state: &FigureState,
    runtime: &RuntimeContext,
    target: &GraphicsPropertySelection,
    menu: &GraphicsPropertySelection,
) -> BuiltinResult<GraphicsReceiverRef> {
    menu.validate(guard)
        .map_err(|cause| map_figure_error(NAME, cause))?;
    if !menu
        .figure_receiver()
        .shares_lease(target.figure_receiver())
        || !state.app_menus.entry(menu.receiver()).is_some_and(|entry| {
            entry.role == Role::Context && entry.value.is_visible_to(Some(runtime))
        })
    {
        return Err(error(
            NAME,
            "ContextMenu must belong to the exact target Figure",
        ));
    }
    Ok(menu.receiver().clone())
}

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
pub(in super::super) fn resolve_control_attachment(
    guard: &PlotRegistry,
    runtime: &RuntimeContext,
    target: &GraphicsPropertySelection,
    menu: &GraphicsPropertySelection,
) -> BuiltinResult<GraphicsReceiverRef> {
    let state = owned_figure(guard, runtime, target, NAME)?;
    resolve_attachment(guard, state, runtime, target, menu)
}

#[cfg(any(test, feature = "app-ui"))]
pub(crate) async fn set_attachment_property(
    runtime: Option<&RuntimeContext>,
    target: &GraphicsPropertySelection,
    value: &Value,
) -> BuiltinResult<()> {
    let runtime =
        runtime.ok_or_else(|| error(NAME, "ContextMenu requires its original runtime"))?;
    attach_selected_context(
        runtime,
        target,
        (!is_empty_attachment(value)).then_some(value),
    )
    .await
}

#[cfg(any(test, feature = "app-ui"))]
pub(crate) fn read_attachment_property(
    runtime: Option<&RuntimeContext>,
    target: &GraphicsPropertySelection,
) -> BuiltinResult<Value> {
    let runtime =
        runtime.ok_or_else(|| error(NAME, "ContextMenu requires its original runtime"))?;
    let _scope = runtime.enter();
    let work = CoordinateWork::admit(Some(runtime), NAME)?;
    let value = if let Some(menu) = selected_context(runtime, target)? {
        graphics_receiver::graphics_receiver_object(menu)
            .map_err(|cause| plotting_error_with_source(NAME, cause.to_string(), cause))?
            .ok_or_else(|| error(NAME, "the selected ContextMenu retired before readback"))?
    } else {
        Value::ObjectArray(
            runmat_value::ObjectArray::empty(
                runmat_types::standard::GRAPHICS_PLACEHOLDER,
                vec![0, 0],
            )
            .map_err(|message| crate::builtins::plotting::plotting_error(NAME, message))?,
        )
    };
    work.check()?;
    target
        .ensure_current()
        .map_err(|source| map_figure_error(NAME, source))?;
    Ok(value)
}

#[derive(Clone, Copy)]
enum ContextOwner {
    Figure,
    Axes(usize),
    Control(u32),
    Table(u32),
    Line(u64),
}

fn context_owner(
    children: &PlotChildRegistry,
    state: &FigureState,
    owner: RuntimeContextLocalId,
    receiver: &GraphicsReceiverRef,
) -> BuiltinResult<ContextOwner> {
    match receiver.kind() {
        GraphicsReceiverKind::Figure { .. }
            if state
                .figure_receiver
                .as_ref()
                .is_some_and(|figure| figure.shares_lease(receiver)) =>
        {
            Ok(ContextOwner::Figure)
        }
        GraphicsReceiverKind::Axes { index, .. }
            if state.control_owner == Some(owner)
                && state.figure.axes_is_live(index)
                && state.axes_receivers.get(&index).is_some_and(|entry| {
                    entry.receiver.shares_lease(receiver)
                        && entry.value.as_ref().is_none_or(|value| value.belongs_to_owner(owner))
                }) => Ok(ContextOwner::Axes(index)),
        GraphicsReceiverKind::AppControl { slot, .. }
            if state.app_controls.get(&slot).is_some_and(|control| {
                control.owner == owner && control.receiver.shares_lease(receiver)
            }) =>
        {
            Ok(ContextOwner::Control(slot))
        }
        GraphicsReceiverKind::UiTable { id, .. }
            if state.control_owner == Some(owner)
                && state.ui_table_receivers.get(&id).is_some_and(|table| {
                    table.receiver.shares_lease(receiver)
                        && table.receiver_value.belongs_to_owner(owner)
                        && table.data.belongs_to_owner(owner)
                })
                && state
                    .figure
                    .ui_tables()
                    .iter()
                    .any(|table| table.id() == id) =>
        {
            Ok(ContextOwner::Table(id))
        }
        GraphicsReceiverKind::PlotChild { id }
            if state.control_owner == Some(owner)
                && children.entries.get(&id).is_some_and(|entry| {
                    entry.receiver.as_ref().is_some_and(|current| current.shares_lease(receiver))
                        && entry.value.as_ref().is_none_or(|value| value.belongs_to_owner(owner))
                        && matches!(entry.state.as_ref(), PlotChildHandleState::Line(line)
                            if state.scene_lease.figure() == line.figure.as_u32()
                                && state.figure.axes_is_live(line.axes_index)
                                && state.figure.plot_axes_indices().get(line.plot_index) == Some(&line.axes_index)
                                && matches!(state.figure.plots().nth(line.plot_index), Some(PlotElement::Line(_))))
                }) =>
        {
            Ok(ContextOwner::Line(id))
        }
        _ => Err(error(
            NAME,
            "expected an owned Figure or supported component",
        )),
    }
}

fn line_accepts_context(entry: &PlotChildEntry) -> bool {
    !entry.context.disable_hit_test && entry.context.pickability == LinePickability::Visible
}

/// Only this same live registry maps render order to exact chart receivers.
/// A printed plot row or its numeric ID cannot enter the input route.
pub(in super::super) fn line_context_recipient(
    children: &PlotChildRegistry,
    state: &FigureState,
    axes: usize,
    drawn: &[runmat_plot::core::FigureSeriesPrimitive],
) -> Option<GraphicsReceiverRef> {
    let number = state.scene_lease.figure();
    let in_axes = |entry: &PlotChildEntry| {
        matches!(
            entry.state.as_ref(), PlotChildHandleState::Line(line)
                if line.figure.as_u32() == number && line.axes_index == axes
        )
    };
    if children
        .entries
        .values()
        .any(|entry| in_axes(entry) && entry.context.pickability == LinePickability::All)
    {
        // MATLAB's 'all' captures unpainted geometry too. A positive GPU
        // color sample cannot rule that out elsewhere in this viewport.
        return None;
    }
    for primitive in drawn {
        use runmat_plot::core::FigureSeriesPrimitiveKind::{LineMarker, LineStroke};
        if !matches!(primitive.kind, LineStroke | LineMarker)
            || state.figure.plot_axes_indices().get(primitive.plot_index) != Some(&axes)
            || !state
                .figure
                .plots()
                .nth(primitive.plot_index)
                .is_some_and(|plot| matches!(plot, PlotElement::Line(_)) && plot.is_visible())
        {
            return None;
        }
        let mut matches = children.entries.values().filter(|entry| {
            in_axes(entry)
                && matches!(entry.state.as_ref(), PlotChildHandleState::Line(line)
                if line.plot_index == primitive.plot_index)
        });
        let entry = matches.next()?;
        if matches.next().is_some() {
            return None;
        }
        if entry.context.pickability == LinePickability::None {
            continue; // The next actually covered draw can capture the click.
        }
        if entry.context.disable_hit_test {
            return axes_context_recipient(state, axes);
        }
        return entry.receiver.clone();
    }
    axes_context_recipient(state, axes)
}

fn attached_menu<'a>(
    children: &'a PlotChildRegistry,
    state: &'a FigureState,
    owner: ContextOwner,
) -> Option<&'a GraphicsReceiverRef> {
    let receiver = match owner {
        ContextOwner::Figure => state.app_menus.figure_context.as_ref(),
        ContextOwner::Axes(index) => state.axes_receivers.get(&index)?.context.menu.as_ref(),
        ContextOwner::Control(slot) => state.app_controls.get(&slot)?.context_menu.as_ref(),
        ContextOwner::Table(id) => state.ui_table_receivers.get(&id)?.context_menu.as_ref(),
        ContextOwner::Line(id) => children.entries.get(&id)?.context.menu.as_ref(),
    }?;
    state
        .app_menus
        .entry(receiver)
        .filter(|entry| entry.role == Role::Context)?;
    Some(receiver)
}

/// An ordinary Figure can own a context menu without an app-control frame
/// or menu bar. Borrow the exact published scene to request input; portable
/// or replayed Figure data cannot acquire this authorization.
pub(crate) fn needs_selected_context_input(
    figure: &GraphicsReceiverRef,
    scene: &GraphicsSceneLease,
) -> bool {
    let guard = registry();
    let Some(state) = guard.figures.get(&FigureHandle::from(scene.figure())) else {
        return false;
    };
    if !state.scene_lease.shares_lease(scene)
        || !state
            .figure_receiver
            .as_ref()
            .is_some_and(|owner| owner.shares_lease(figure))
        || !state.figure.visible
        || state.figure.geometry_source().is_some()
    {
        return false;
    }
    has_context_input(&guard.plot_children, state)
}

fn has_context_input(children: &PlotChildRegistry, state: &FigureState) -> bool {
    if !state
        .app_menus
        .entries
        .iter()
        .any(|entry| entry.role == Role::Context)
    {
        return false;
    }
    attached_menu(children, state, ContextOwner::Figure).is_some()
        || state.app_controls.iter().any(|(&slot, control)| {
            control.is_live_receiver(&control.receiver)
                && attached_menu(children, state, ContextOwner::Control(slot)).is_some()
        })
        || state.axes_receivers.keys().any(|&index| {
            state.figure.axes_is_live(index) && attached_menu(children, state, ContextOwner::Axes(index)).is_some()
        })
        || state.figure.ui_tables().iter().any(|table| attached_menu(children, state, ContextOwner::Table(table.id())).is_some())
        || children.entries.iter().any(|(&id, entry)| {
            matches!(entry.state.as_ref(), PlotChildHandleState::Line(line) if line.figure.as_u32() == state.scene_lease.figure())
                && attached_menu(children, state, ContextOwner::Line(id)).is_some()
        })
}

#[cfg(any(test, feature = "app-ui"))]
pub(crate) fn read_line_context_property(
    runtime: Option<&RuntimeContext>,
    target: &GraphicsPropertySelection,
    property: &str,
) -> BuiltinResult<Value> {
    let runtime = runtime.ok_or_else(|| error(NAME, "Line requires its original runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), NAME)?;
    let guard = registry();
    let state = owned_figure(&guard, runtime, target, NAME)?;
    let ContextOwner::Line(id) = context_owner(
        &guard.plot_children,
        state,
        runtime.local_identity(),
        target.receiver(),
    )?
    else {
        return Err(error(NAME, "expected the exact owned Line"));
    };
    let context = &guard.plot_children.entries[&id].context;
    let disabled = context.disable_hit_test;
    let pickability = context.pickability;
    work.check()?;
    drop(guard);
    if property.eq_ignore_ascii_case("HitTest") {
        Ok(Value::Bool(!disabled))
    } else {
        let name = match pickability {
            LinePickability::Visible => "visible",
            LinePickability::None => "none",
            LinePickability::All => "all",
        };
        Ok(Value::CharArray(runmat_value::CharArray::new_row(name)))
    }
}

#[cfg(any(test, feature = "app-ui"))]
pub(crate) async fn set_line_context_property(
    runtime: Option<&RuntimeContext>,
    target: &GraphicsPropertySelection,
    property: &str,
    value: &Value,
) -> BuiltinResult<()> {
    let runtime = runtime.ok_or_else(|| error(NAME, "Line requires its original runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), NAME)?;
    let cutoff = if property.eq_ignore_ascii_case("HitTest") {
        Ok(!app_control::parse_ui_switch(value, NAME)?)
    } else {
        let value = crate::builtins::plotting::style::value_as_string(value)
            .map_err(|_| error(NAME, "PickableParts requires 'visible', 'none', or 'all'"))?
            .ok_or_else(|| error(NAME, "PickableParts requires 'visible', 'none', or 'all'"))?;
        Err(match value.to_ascii_lowercase().as_str() {
            "visible" => LinePickability::Visible,
            "none" => LinePickability::None,
            "all" => LinePickability::All,
            _ => {
                return Err(error(
                    NAME,
                    "PickableParts requires 'visible', 'none', or 'all'",
                ))
            }
        })
    };
    let (prepared, id) = {
        let guard = registry();
        let state = owned_figure(&guard, runtime, target, NAME)?;
        let ContextOwner::Line(id) = context_owner(
            &guard.plot_children,
            state,
            runtime.local_identity(),
            target.receiver(),
        )?
        else {
            return Err(error(NAME, "expected the exact owned Line"));
        };
        let context = &guard.plot_children.entries[&id].context;
        if match cutoff {
            Ok(disabled) => context.disable_hit_test == disabled,
            Err(pickability) => context.pickability == pickability,
        } {
            return Ok(());
        }
        work.check()?;
        (
            super::construction::PreparedStructure::capture(
                state,
                super::construction::MenuBarUpdate::Unchanged,
                runtime.service_ports().graphics_presentation().is_some()
                    && has_context_input(&guard.plot_children, state),
            ),
            id,
        )
    };
    let admitted = super::construction::admit_structure(runtime, &work, target, prepared, NAME)?;
    let ((), presentation) = super::construction::commit_admitted_structure_and_children(
        runtime,
        &work,
        target,
        admitted,
        NAME,
        |_, children| {
            let context = &mut children
                .entries
                .get_mut(&id)
                .expect("selected Line")
                .context;
            match cutoff {
                Ok(disabled) => context.disable_hit_test = disabled,
                Err(pickability) => context.pickability = pickability,
            }
        },
    )?;
    presentation.complete(runtime, &work).await
}

/// Resolve the receiver selected by an already-proved, unambiguous direct
/// viewport hit. The renderer does not mint the language object or choose the
/// hit policy. An ineligible direct Axes passes through to its exact Figure.
pub(in super::super) fn axes_context_recipient(
    state: &FigureState,
    index: usize,
) -> Option<GraphicsReceiverRef> {
    let axes = state.figure.axes_metadata(index)?;
    if !state.figure.axes_has_independent_layout(index) {
        return None;
    }
    let entry = state.axes_receivers.get(&index)?;
    let pickable = entry
        .context
        .pickable
        .is_none_or(|visible| visible && axes.axes_style.visible);
    if pickable && !entry.context.disable_hit_test {
        Some(entry.receiver.clone())
    } else {
        state.figure_receiver.clone()
    }
}

#[cfg(any(test, feature = "app-ui"))]
pub(crate) fn read_axes_context_property(
    runtime: Option<&RuntimeContext>,
    target: &GraphicsPropertySelection,
    property: &str,
) -> BuiltinResult<Value> {
    let runtime =
        runtime.ok_or_else(|| error(NAME, "ContextMenu requires its original runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), NAME)?;
    let guard = registry();
    let (_, entry) = owned_axes_context(&guard, runtime, target)?;
    work.check()?;
    let (disabled, pickable) = (entry.context.disable_hit_test, entry.context.pickable);
    drop(guard);
    if property.eq_ignore_ascii_case("HitTest") {
        Ok(Value::Bool(!disabled))
    } else {
        let value = match pickable {
            None => "all",
            Some(true) => "visible",
            Some(false) => "none",
        };
        Ok(Value::CharArray(runmat_value::CharArray::new_row(value)))
    }
}

#[cfg(any(test, feature = "app-ui"))]
fn owned_axes_context<'a>(
    guard: &'a PlotRegistry,
    runtime: &RuntimeContext,
    target: &GraphicsPropertySelection,
) -> BuiltinResult<(usize, &'a super::super::AxesReceiverEntry)> {
    let state = owned_figure(guard, runtime, target, NAME)?;
    let ContextOwner::Axes(index) = context_owner(
        &guard.plot_children,
        state,
        runtime.local_identity(),
        target.receiver(),
    )?
    else {
        return Err(error(NAME, "expected an exact owned Axes"));
    };
    Ok((
        index,
        state.axes_receivers.get(&index).expect("selected Axes"),
    ))
}

#[cfg(any(test, feature = "app-ui"))]
pub(crate) async fn set_axes_context_property(
    runtime: Option<&RuntimeContext>,
    target: &GraphicsPropertySelection,
    property: &str,
    value: &Value,
) -> BuiltinResult<()> {
    let runtime =
        runtime.ok_or_else(|| error(NAME, "ContextMenu requires its original runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), NAME)?;
    let hit_test = property.eq_ignore_ascii_case("HitTest");
    let value = if hit_test {
        Some(!app_control::parse_ui_switch(value, NAME)?)
    } else {
        let invalid = || error(NAME, "PickableParts requires 'all', 'visible', or 'none'");
        let value = crate::builtins::plotting::style::value_as_string(value)
            .map_err(|_| invalid())?
            .ok_or_else(invalid)?;
        if value.eq_ignore_ascii_case("all") {
            None
        } else if value.eq_ignore_ascii_case("visible") {
            Some(true)
        } else if value.eq_ignore_ascii_case("none") {
            Some(false)
        } else {
            return Err(invalid());
        }
    };
    let (index, prepared) = {
        let guard = registry();
        let (index, entry) = owned_axes_context(&guard, runtime, target)?;
        let prior = if hit_test {
            Some(entry.context.disable_hit_test)
        } else {
            entry.context.pickable
        };
        work.check()?;
        if prior == value {
            return Ok(());
        }
        let state = owned_figure(&guard, runtime, target, NAME)?;
        let repaint = runtime.service_ports().graphics_presentation().is_some()
            && (entry.context.menu.is_some() || state.app_menus.figure_context.is_some());
        (
            index,
            super::construction::PreparedStructure::capture(
                state,
                super::construction::MenuBarUpdate::Unchanged,
                repaint,
            ),
        )
    };
    let ((), presentation) = super::construction::commit_presented_structure(
        runtime,
        &work,
        target,
        prepared,
        NAME,
        |state| {
            let context = &mut state
                .axes_receivers
                .get_mut(&index)
                .expect("selected Axes")
                .context;
            if hit_test {
                context.disable_hit_test = value.expect("checked HitTest switch");
            } else {
                context.pickable = value;
            }
        },
    )?;
    presentation.complete(runtime, &work).await
}

pub(in super::super) fn context_selection_matches(
    children: &PlotChildRegistry,
    state: &FigureState,
    target: &GraphicsReceiverRef,
    context: &GraphicsReceiverRef,
    menu: &GraphicsReceiverRef,
    branch_opened: bool,
    activating: bool,
) -> bool {
    opening_attachment_matches(children, state, target, context, activating)
        && popup_item_matches(state, context, menu, branch_opened, activating)
}

pub(in super::super) fn programmatic_context_selection_matches(
    state: &FigureState,
    context: &GraphicsReceiverRef,
    menu: &GraphicsReceiverRef,
    branch_opened: bool,
    activating: bool,
) -> bool {
    explicit_context_matches(state, context)
        && popup_item_matches(state, context, menu, branch_opened, activating)
}

fn explicit_context_matches(state: &FigureState, context: &GraphicsReceiverRef) -> bool {
    state.figure.kind() == FigureKind::Ui
        && state.figure.visible
        && state.figure.geometry_source().is_none()
        && state.app_menus.entry(context).is_some_and(|entry| {
            entry.role == Role::Context
                && entry.accepts_input()
                && state
                    .figure_receiver
                    .as_ref()
                    .is_some_and(|figure| entry.parent.shares_lease(figure))
        })
}

fn popup_item_matches(
    state: &FigureState,
    context: &GraphicsReceiverRef,
    menu: &GraphicsReceiverRef,
    branch_opened: bool,
    activating: bool,
) -> bool {
    let tree = &state.app_menus;
    if activating {
        let children = tree.entries.iter().filter(|entry| {
            entry.role == Role::Item && entry.value.is_live() && entry.parent.shares_lease(menu)
        });
        let matches_paint = if branch_opened {
            children.into_iter().any(|child| child.fields.visible)
        } else {
            children.into_iter().next().is_none()
        };
        if !matches_paint {
            return false;
        }
    }
    let mut current = menu;
    for _ in 0..tree.entries.len() {
        let Some(entry) = tree.entry(current) else {
            return false;
        };
        if entry.role != Role::Item
            || (activating
                && !(entry.accepts_input() && entry.fields.visible && entry.fields.enabled))
        {
            return false;
        }
        if entry.parent.shares_lease(context) {
            return true;
        }
        current = &entry.parent;
    }
    false
}

pub(in super::super) fn opening_attachment_matches(
    children: &PlotChildRegistry,
    state: &FigureState,
    target: &GraphicsReceiverRef,
    context: &GraphicsReceiverRef,
    activating: bool,
) -> bool {
    let Some(owner) = state
        .control_owner
        .and_then(|owner| context_owner(children, state, owner, target).ok())
    else {
        return false;
    };
    if !attached_menu(children, state, owner).is_some_and(|menu| menu.shares_lease(context)) {
        return false;
    }
    if activating {
        #[cfg(any(test, feature = "app-ui"))]
        if matches!(owner, ContextOwner::Control(slot) if !app_control::lifecycle::admits_live_control_mutation(state, slot))
        {
            return false;
        }
        if !state
            .app_menus
            .entry(context)
            .is_some_and(Entry::accepts_input)
        {
            return false;
        }
        if let ContextOwner::Axes(index) = owner {
            if !axes_context_recipient(state, index)
                .is_some_and(|current| current.shares_lease(target))
            {
                return false;
            }
        }
        if let ContextOwner::Line(id) = owner {
            if !children.entries.get(&id).is_some_and(|entry| {
                line_accepts_context(entry)
                    && matches!(entry.state.as_ref(), PlotChildHandleState::Line(line)
                        if state.figure.plots().nth(line.plot_index).is_some_and(PlotElement::is_visible))
            }) {
                return false;
            }
        }
    }
    !activating
        || (state.figure.visible
            && state.figure.geometry_source().is_none()
            && state.app_menus.entries.iter().any(|entry| {
                entry.role == Role::Item
                    && entry.value.is_live()
                    && entry.parent.shares_lease(context)
            }))
}

#[cfg(any(test, feature = "app-ui"))]
pub(in super::super) fn selected_context(
    runtime: &RuntimeContext,
    target: &GraphicsPropertySelection,
) -> BuiltinResult<Option<GraphicsReceiverRef>> {
    let work = CoordinateWork::admit(Some(runtime), NAME)?;
    let guard = registry();
    let state = owned_figure(&guard, runtime, target, NAME)?;
    let menu = attached_menu(
        &guard.plot_children,
        state,
        context_owner(
            &guard.plot_children,
            state,
            runtime.local_identity(),
            target.receiver(),
        )?,
    );
    work.check()?;
    Ok(menu.cloned())
}

/// An immutable paint projection. This does not mean a hit or popup occurred.
pub(in super::super) struct ContextProjection {
    #[cfg(test)]
    target: GraphicsPropertySelection,
    menu: GraphicsReceiverRef,
    rows: Vec<MenuBarItem>,
}

impl ContextProjection {
    #[cfg(test)]
    pub(in super::super) fn rows(&self) -> &[MenuBarItem] {
        &self.rows
    }

    #[cfg(test)]
    pub(in super::super) fn is_current(&self, runtime: &RuntimeContext) -> bool {
        selected_context(runtime, &self.target)
            .is_ok_and(|current| current.is_some_and(|menu| menu.shares_lease(&self.menu)))
    }
}

#[cfg(test)]
pub(in super::super) fn project_context(
    runtime: &RuntimeContext,
    target: &GraphicsPropertySelection,
) -> BuiltinResult<Option<ContextProjection>> {
    let work = CoordinateWork::admit(Some(runtime), NAME)?;
    let guard = registry();
    let state = owned_figure(&guard, runtime, target, NAME)?;
    let projection = project_attachment(
        &guard.plot_children,
        state,
        runtime.local_identity(),
        target.clone(),
    )?;
    work.check()?;
    Ok(projection)
}

fn project_attachment(
    children: &PlotChildRegistry,
    state: &FigureState,
    owner: RuntimeContextLocalId,
    target: GraphicsPropertySelection,
) -> BuiltinResult<Option<ContextProjection>> {
    let Some(menu) = attached_menu(
        children,
        state,
        context_owner(children, state, owner, target.receiver())?,
    ) else {
        return Ok(None);
    };
    let rows = project_rows(menu, &state.app_menus.entries, NAME)?;
    Ok(Some(ContextProjection {
        #[cfg(test)]
        target,
        menu: menu.clone(),
        rows,
    }))
}

#[cfg(any(test, feature = "app-ui"))]
pub(super) fn assigned_ancestor(
    children: &PlotChildRegistry,
    state: &FigureState,
    receiver: &GraphicsReceiverRef,
) -> bool {
    let mut current = receiver;
    for _ in 0..state.app_menus.entries.len() {
        let Some(entry) = state.app_menus.entry(current) else {
            return false;
        };
        if entry.role == Role::Context {
            return state
                .app_menus
                .figure_context
                .as_ref()
                .is_some_and(|menu| menu.shares_lease(current))
                || state.axes_receivers.values().any(|axis| {
                    axis.context
                        .menu
                        .as_ref()
                        .is_some_and(|menu| menu.shares_lease(current))
                })
                || state.app_controls.values().any(|control| {
                    control
                        .context_menu
                        .as_ref()
                        .is_some_and(|menu| menu.shares_lease(current))
                })
                || state.ui_table_receivers.values().any(|table| {
                    table
                        .context_menu
                        .as_ref()
                        .is_some_and(|menu| menu.shares_lease(current))
                })
                || children.entries.values().any(|child| {
                    child.state.figure_axes().0.as_u32() == state.scene_lease.figure()
                        && child
                            .context
                            .menu
                            .as_ref()
                            .is_some_and(|menu| menu.shares_lease(current))
                });
        }
        current = &entry.parent;
    }
    false
}

#[cfg(any(test, feature = "app-ui"))]
pub(super) fn detach_removed(
    children: &mut PlotChildRegistry,
    state: &mut FigureState,
    removed: impl Fn(&GraphicsReceiverRef) -> bool,
) {
    if state
        .app_menus
        .figure_context
        .as_ref()
        .is_some_and(&removed)
    {
        state.app_menus.figure_context = None;
    }
    for axes in state.axes_receivers.values_mut() {
        if axes.context.menu.as_ref().is_some_and(&removed) {
            axes.context.menu = None;
        }
    }
    for target in state.app_controls.values_mut() {
        if target.context_menu.as_ref().is_some_and(&removed) {
            target.context_menu = None;
        }
    }
    for target in state.ui_table_receivers.values_mut() {
        if target.context_menu.as_ref().is_some_and(&removed) {
            target.context_menu = None;
        }
    }
    for child in children.entries.values_mut() {
        if child.state.figure_axes().0.as_u32() == state.scene_lease.figure()
            && child.context.menu.as_ref().is_some_and(&removed)
        {
            child.context.menu = None;
        }
    }
}

#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
#[path = "context/presenter.rs"]
mod presenter;
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(crate) use presenter::popup_resolver;
#[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
pub(crate) use presenter::{editor_context_available, resolve_web_popup};
