//! Programmatic scroll on one live, measured selected GridLayout viewport.

use super::*;
use crate::builtins::plotting::properties::select_graphics_property;
use crate::call::FunctionArgumentView;
use runmat_plot::plots::{
    app_geometry::GridScrollRequest,
    app_grid::{GridScrollCommand, GridScrollEdge},
};
use runmat_value::GraphicsGridChild;

pub(in super::super) const NAME: &str = "scroll";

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
) -> bool {
    state.figure.visible
        && control_current(state, owner, slot, receiver)
        && state.figure.app_control_frames().iter().any(|frame| {
            frame.slot == slot && frame.grid.as_ref().is_some_and(|grid| grid.scrollable)
        })
}

fn reveal_key(
    runtime: &RuntimeContext,
    state: &FigureState,
    parent: u32,
    child: &GraphicsReceiverRef,
) -> BuiltinResult<GraphicsGridChild> {
    let refused = || {
        failure(
            NAME,
            "requires a live direct child of the selected GridLayout",
        )
    };
    match child.kind() {
        GraphicsReceiverKind::AppControl { slot, .. } => {
            if control_current(state, runtime.local_identity(), slot, child)
                && state.figure.app_control_frames().iter().any(|frame| {
                    frame.slot == slot
                        && frame.parent_slot == Some(parent)
                        && frame.grid_cell.is_some()
                })
            {
                return Ok(GraphicsGridChild::AppControl(slot));
            }
        }
        GraphicsReceiverKind::UiTable { id, .. } => {
            super::super::app_table::require_owner(state, id, runtime, NAME)?;
            if state.figure.ui_tables().iter().any(|table| {
                table.id() == id
                    && table
                        .grid_placement()
                        .is_some_and(|placement| placement.parent_slot == parent)
            }) {
                return Ok(GraphicsGridChild::UiTable(id));
            }
        }
        GraphicsReceiverKind::Axes { index, .. } => {
            let (receiver, _) =
                super::super::app_axes::grid_child_value(state, index, runtime, NAME)?;
            if receiver.shares_lease(child)
                && state
                    .figure
                    .axes_app_grid_placement(index)
                    .is_some_and(|placement| placement.parent_slot == parent)
            {
                return Ok(GraphicsGridChild::UiAxes(index));
            }
        }
        _ => {}
    }
    Err(refused())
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
        if !selected_grid(state, owner, slot, selection.receiver()) {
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
                selected_grid(state, owner, slot, selection.receiver())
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
