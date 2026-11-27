//! Programmatic scroll on one live, measured selected GridLayout or
//! scrollable panel viewport.

use super::*;
use crate::builtins::plotting::properties::select_graphics_property;
use crate::call::FunctionArgumentView;
use runmat_plot::plots::{
    app_control::MAX_APP_GRID_CHILDREN,
    app_geometry::{GridScrollRequest, GridViewportRead},
    app_grid::{GridScrollCommand, GridScrollEdge},
};
use runmat_value::GraphicsGridChild;

pub(in super::super) const NAME: &str = "scroll";
pub(in super::super) const IN_VIEW: &str = "isInScrollView";

enum Target<'a> {
    View(GridScrollCommand),
    Reveal(&'a Value),
}

#[derive(Clone, Copy)]
enum AxisEdge {
    Horizontal(GridScrollEdge),
    Vertical(GridScrollEdge),
}

fn edge(value: &Value) -> BuiltinResult<AxisEdge> {
    use AxisEdge::{Horizontal, Vertical};
    use GridScrollEdge::{Leading, Trailing};
    match language::text(value, 6, NAME)?
        .to_ascii_lowercase()
        .as_str()
    {
        "left" => Ok(Horizontal(Leading)),
        "right" => Ok(Horizontal(Trailing)),
        "top" => Ok(Vertical(Leading)),
        "bottom" => Ok(Vertical(Trailing)),
        _ => Err(failure(NAME, "expected 'top', 'bottom', 'left' or 'right'")),
    }
}

fn is_text(value: &Value) -> bool {
    matches!(value, Value::CharArray(_) | Value::String(_))
}

fn target<'a>(args: FunctionArgumentView<'a>) -> BuiltinResult<Target<'a>> {
    use AxisEdge::{Horizontal, Vertical};
    let (first, tail) = args
        .split_first()
        .ok_or_else(|| failure(NAME, "requires a scroll location"))?;
    let command = match tail.split_first() {
        None if matches!(first, Value::HandleObject(_)) => return Ok(Target::Reveal(first)),
        None if is_text(first) => {
            let (horizontal, vertical) = match edge(first)? {
                Horizontal(edge) => (Some(edge), None),
                Vertical(edge) => (None, Some(edge)),
            };
            GridScrollCommand::Edges {
                horizontal,
                vertical,
            }
        }
        None => {
            let [x, y] = language::numeric_row(first, NAME)?;
            GridScrollCommand::Pixels { x, y }
        }
        Some((second, remaining))
            if remaining.is_empty() && (is_text(first) || is_text(second)) =>
        {
            let (horizontal, vertical) = match (edge(first)?, edge(second)?) {
                (Horizontal(horizontal), Vertical(vertical))
                | (Vertical(vertical), Horizontal(horizontal)) => {
                    (Some(horizontal), Some(vertical))
                }
                _ => {
                    return Err(failure(
                        NAME,
                        "a corner requires one horizontal and one vertical edge",
                    ))
                }
            };
            GridScrollCommand::Edges {
                horizontal,
                vertical,
            }
        }
        Some((second, remaining)) if remaining.is_empty() => GridScrollCommand::Pixels {
            x: language::number(first, NAME)?,
            y: language::number(second, NAME)?,
        },
        Some(_) => {
            return Err(failure(
                NAME,
                "expected one scroll target or two coordinates",
            ))
        }
    };
    if !command.is_valid() {
        return Err(failure(
            NAME,
            "scroll coordinates must be integers with nonnegative x",
        ));
    }
    Ok(Target::View(command))
}

fn control_current(
    state: &FigureState,
    owner: RuntimeContextLocalId,
    slot: u32,
    receiver: &GraphicsReceiverRef,
) -> bool {
    state.app_controls.get(&slot).is_some_and(|entry| {
        entry.owner == owner
            && entry.is_live_receiver(receiver)
            && matches!(entry.deletion, lifecycle::Deletion::Live)
    })
}

fn selected_grid(
    state: &FigureState,
    owner: RuntimeContextLocalId,
    slot: u32,
    receiver: &GraphicsReceiverRef,
    requires_scrolling: bool,
) -> bool {
    state.figure.visible
        && control_current(state, owner, slot, receiver)
        && state.figure.app_control_frames().iter().any(|frame| {
            frame.slot == slot
                && (frame
                    .grid
                    .as_ref()
                    .is_some_and(|grid| !requires_scrolling || grid.scrollable)
                    // A panel scrolls only with Scrollable 'on'.
                    || (frame.scrollable && frame.kind.has_panel_body()))
        })
}

fn live_component(
    runtime: &RuntimeContext,
    state: &FigureState,
    child: &GraphicsReceiverRef,
    name: &'static str,
) -> BuiltinResult<Option<(GraphicsGridChild, u32)>> {
    match child.kind() {
        GraphicsReceiverKind::AppControl { slot, .. } => {
            if !control_current(state, runtime.local_identity(), slot, child) {
                return Ok(None);
            }
            Ok(state
                .figure
                .app_control_frames()
                .iter()
                .find(|frame| frame.slot == slot)
                .and_then(|frame| frame.parent_slot)
                .map(|parent| (GraphicsGridChild::AppControl(slot), parent)))
        }
        GraphicsReceiverKind::UiTable { id, .. } => {
            super::super::app_table::require_owner(state, id, runtime, name)?;
            Ok(state
                .figure
                .ui_tables()
                .iter()
                .find(|table| table.id() == id)
                .and_then(|table| table.grid_placement())
                .map(|placement| (GraphicsGridChild::UiTable(id), placement.parent_slot)))
        }
        GraphicsReceiverKind::Axes { index, .. } => {
            let (receiver, _) =
                super::super::app_axes::grid_child_value(state, index, runtime, name)?;
            Ok(state
                .figure
                .axes_app_grid_placement(index)
                .filter(|_| receiver.shares_lease(child))
                .map(|placement| (GraphicsGridChild::UiAxes(index), placement.parent_slot)))
        }
        _ => Ok(None),
    }
}

fn reveal_key(
    runtime: &RuntimeContext,
    state: &FigureState,
    parent: u32,
    child: &GraphicsReceiverRef,
) -> BuiltinResult<GraphicsGridChild> {
    let result = live_component(runtime, state, child, NAME)?;
    result
        .filter(|(key, owner)| {
            *owner == parent
                && match key {
                    GraphicsGridChild::AppControl(slot) => state
                        .figure
                        .app_control_frames()
                        .iter()
                        .any(|frame| frame.slot == *slot && frame.grid_cell.is_some()),
                    _ => true,
                }
        })
        .map(|(key, _)| key)
        .ok_or_else(|| {
            failure(
                NAME,
                "requires a live direct child of the selected GridLayout",
            )
        })
}

pub(crate) async fn dispatch(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<()> {
    let work = CoordinateWork::admit(Some(runtime), NAME)?;
    let (container, args) = args
        .split_first()
        .ok_or_else(|| failure(NAME, "requires an exact selected GridLayout"))?;
    let (selection, command, reveal) = {
        let _scope = runtime.enter();
        let selection = select_graphics_property(container, NAME)?
            .ok_or_else(|| failure(NAME, "requires an exact selected GridLayout"))?;
        match target(args)? {
            Target::View(command) => (selection, Some(command), None),
            Target::Reveal(value) => {
                let child = select_graphics_property(value, NAME)?
                    .filter(|child| {
                        child
                            .figure_receiver()
                            .shares_lease(selection.figure_receiver())
                            && child.scene_lease().shares_lease(selection.scene_lease())
                    })
                    .ok_or_else(|| {
                        failure(
                            NAME,
                            "requires a live direct child of the selected GridLayout",
                        )
                    })?;
                (selection, None, Some(child))
            }
        }
    };
    let GraphicsReceiverKind::AppControl { slot, .. } = selection.receiver().kind() else {
        return Err(failure(NAME, "requires an exact selected GridLayout"));
    };
    let owner = runtime.local_identity();
    let command = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|error| map_figure_error(NAME, error))?;
        if !selected_grid(state, owner, slot, selection.receiver(), true) {
            return Err(failure(
                NAME,
                "requires a live GridLayout with Scrollable on",
            ));
        }
        if let Some(child) = &reveal {
            child
                .validate(&guard)
                .map_err(|error| map_figure_error(NAME, error))?;
            GridScrollCommand::Reveal(reveal_key(runtime, state, slot, child.receiver())?)
        } else {
            command.expect("target captures either coordinates or a component")
        }
    };
    let service = runtime
        .service_ports()
        .require_graphics_presentation(NAME)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
    if !service.supports_app_grid_scroll(runtime) {
        return Err(failure(NAME, "requires the selected Grid scroll presenter"));
    }
    let cancellation = runtime.cancellation();
    let request = GridScrollRequest::new(
        selection.figure_receiver().clone(),
        selection.scene_lease().clone(),
        selection.receiver().clone(),
        command,
        move || {
            if cancellation.is_cancelled() {
                return false;
            }
            let guard = registry();
            selection.validate(&guard).ok().is_some_and(|state| {
                selected_grid(state, owner, slot, selection.receiver(), true)
                    && reveal
                        .as_ref()
                        .is_none_or(|child| child.validate(&guard).is_ok())
            })
        },
    )
    .ok_or_else(|| failure(NAME, "could not capture the exact Grid scroll request"))?;
    work.check()?;
    let presented = service.prepare_grid_scroll(runtime, request)?.await?;
    work.check_invocation()?;
    if !presented {
        return Err(failure(
            NAME,
            "the selected host did not present the Grid scroll",
        ));
    }
    Ok(())
}

/// Read all requested descendants from one original acknowledged paint.
/// Valid-but-clipped and hidden components are false; an absent receipt
/// is a host error, never a vector of synthetic false values.
pub(crate) fn visibility(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    let work = CoordinateWork::admit(Some(runtime), IN_VIEW)?;
    let invalid = || {
        failure(
            IN_VIEW,
            "requires a selected GridLayout and a scalar or vector of its UI descendants",
        )
    };
    if args.len() != 2 {
        return Err(invalid());
    }
    let (values, shape) = match &args[1] {
        value @ Value::HandleObject(_) => (std::slice::from_ref(value), None),
        Value::ObjectArray(values)
            if values.len() <= MAX_APP_GRID_CHILDREN
                && matches!(values.shape(), [1, _] | [_, 1] | [0, 0]) =>
        {
            (values.data(), Some(values.shape()))
        }
        _ => return Err(invalid()),
    };
    let _scope = runtime.enter();
    let exact = |value: &Value| -> BuiltinResult<GraphicsPropertySelection> {
        if !matches!(value, Value::HandleObject(_)) {
            return Err(invalid());
        }
        select_graphics_property(value, IN_VIEW)?.ok_or_else(invalid)
    };
    let selection = exact(&args[0])?;
    let GraphicsReceiverKind::AppControl { slot, .. } = selection.receiver().kind() else {
        return Err(invalid());
    };
    let descendants = values
        .iter()
        .map(exact)
        .collect::<BuiltinResult<Vec<_>>>()?;
    let validate = |guard: &PlotRegistry, mut emit: Option<&mut Vec<GraphicsGridChild>>| {
        let state = selection
            .validate(guard)
            .map_err(|error| map_figure_error(IN_VIEW, error))?;
        if !selected_grid(
            state,
            runtime.local_identity(),
            slot,
            selection.receiver(),
            false,
        ) {
            return Err(invalid());
        }
        for descendant in &descendants {
            if !descendant
                .figure_receiver()
                .shares_lease(selection.figure_receiver())
                || !descendant
                    .scene_lease()
                    .shares_lease(selection.scene_lease())
            {
                return Err(invalid());
            }
            descendant
                .validate(guard)
                .map_err(|error| map_figure_error(IN_VIEW, error))?;
            let (key, parent) = live_component(runtime, state, descendant.receiver(), IN_VIEW)?
                .ok_or_else(invalid)?;
            if !is_in_subtree(state.figure.app_control_frames(), parent, slot) {
                return Err(invalid());
            }
            if let Some(output) = emit.as_mut() {
                output.push(key);
            }
        }
        Ok(())
    };
    let mut keys = Vec::with_capacity(descendants.len());
    validate(&registry(), Some(&mut keys))?;
    let service = runtime
        .service_ports()
        .require_graphics_presentation(IN_VIEW)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
    if !service.supports_app_grid_scroll(runtime) {
        return Err(failure(IN_VIEW, "requires a selected Grid viewport"));
    }
    work.check()?;
    let result = service
        .presented_grid_components_in_view(
            runtime,
            GridViewportRead {
                figure: selection.figure_receiver(),
                scene: selection.scene_lease(),
                grid: selection.receiver(),
                components: &keys,
            },
        )?
        .filter(|result| result.len() == keys.len() && result.iter().all(|flag| *flag <= 1))
        .ok_or_else(|| failure(IN_VIEW, "no matching acknowledged Grid viewport"))?;
    work.check_invocation()?;
    validate(&registry(), None)?;
    match shape {
        Some(shape) => runmat_value::LogicalArray::new(result, shape.to_vec())
            .map(Value::LogicalArray)
            .map_err(|_| failure(IN_VIEW, "could not materialize visibility result")),
        None => Ok(Value::Bool(result[0] != 0)),
    }
}
