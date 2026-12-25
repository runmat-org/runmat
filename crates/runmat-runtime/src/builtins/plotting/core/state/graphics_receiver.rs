//! Live Figure/Axes object authority owned by the shared plot registry.
use super::*;
use runmat_value::{GraphicsReceiverIssuer, GraphicsReceiverOwner};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::LazyLock;

static NEXT_RECEIVER_GENERATION: AtomicU64 = AtomicU64::new(1);
static FIGURE_RECEIVER_ISSUER: LazyLock<GraphicsReceiverIssuer> =
    LazyLock::new(GraphicsReceiverIssuer::default);
static AXES_RECEIVER_ISSUER: LazyLock<GraphicsReceiverIssuer> =
    LazyLock::new(GraphicsReceiverIssuer::default);

#[derive(Debug, thiserror::Error)]
#[error("graphics receiver identity space exhausted")]
pub struct GraphicsReceiverIssueError;

fn issue_with(
    next_generation: &AtomicU64,
    kind: GraphicsReceiverKind,
) -> Result<GraphicsReceiverRef, GraphicsReceiverIssueError> {
    Ok(GraphicsReceiverRef::issued(
        kind,
        next_generation_from(next_generation)?,
    ))
}

fn next_generation_from(next_generation: &AtomicU64) -> Result<u64, GraphicsReceiverIssueError> {
    next_generation
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |next| {
            next.checked_add(1)
        })
        .map_err(|_| GraphicsReceiverIssueError)
}

pub(super) fn issue_figure_receiver(
    handle: FigureHandle,
) -> Result<(GraphicsReceiverRef, GraphicsReceiverOwner), GraphicsReceiverIssueError> {
    Ok(FIGURE_RECEIVER_ISSUER.issue(
        GraphicsReceiverKind::Figure {
            figure: handle.as_u32(),
        },
        next_generation_from(&NEXT_RECEIVER_GENERATION)?,
    ))
}

#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    runmat_surface_host
))]
pub(crate) fn figure_receiver_retired(receiver: &GraphicsReceiverRef) -> bool {
    FIGURE_RECEIVER_ISSUER.is_retired(receiver)
}

#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
pub(crate) fn axes_receiver_retired(receiver: &GraphicsReceiverRef) -> bool {
    AXES_RECEIVER_ISSUER.is_retired(receiver)
}

pub(super) fn issue_axes_receiver(
    handle: FigureHandle,
    index: usize,
) -> Result<(GraphicsReceiverRef, GraphicsReceiverOwner), GraphicsReceiverIssueError> {
    Ok(AXES_RECEIVER_ISSUER.issue(
        GraphicsReceiverKind::Axes {
            figure: handle.as_u32(),
            index,
        },
        next_generation_from(&NEXT_RECEIVER_GENERATION)?,
    ))
}

pub(super) fn issue_graphics_receiver(
    kind: GraphicsReceiverKind,
) -> Result<GraphicsReceiverRef, GraphicsReceiverIssueError> {
    issue_with(&NEXT_RECEIVER_GENERATION, kind)
}

#[cfg(any(test, feature = "app-ui"))]
pub(super) fn issue_menu_receiver(
    figure: FigureHandle,
) -> Result<
    (GraphicsReceiverRef, runmat_value::GraphicsMenuReceiverOwner),
    GraphicsReceiverIssueError,
> {
    Ok(FIGURE_RECEIVER_ISSUER.issue_menu(
        next_generation_from(&NEXT_RECEIVER_GENERATION)?,
        figure.as_u32(),
    ))
}

#[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
pub(super) fn issue_app_control_receiver(
    issuer: &GraphicsReceiverIssuer,
    handle: FigureHandle,
    slot: u32,
) -> Result<(GraphicsReceiverRef, GraphicsReceiverOwner), GraphicsReceiverIssueError> {
    Ok(issuer.issue(
        GraphicsReceiverKind::AppControl {
            figure: handle.as_u32(),
            slot,
        },
        next_generation_from(&NEXT_RECEIVER_GENERATION)?,
    ))
}

/// Resolve the exact object lease; numeric coordinates alone confer no authority.
pub fn graphics_receiver_valid(receiver: &GraphicsReceiverRef) -> bool {
    graphics_receiver_class(receiver).is_some()
}

/// Borrow the exact producer-issued identity of a live chart or decoration.
/// Lookup does not allocate an identity for an unissued numeric key.
pub fn plot_child_graphics_receiver(
    id: u64,
) -> Result<Option<GraphicsReceiverRef>, GraphicsReceiverIssueError> {
    Ok(existing_plot_child_graphics_receiver(id))
}

pub(crate) fn existing_plot_child_graphics_receiver(id: u64) -> Option<GraphicsReceiverRef> {
    let reg = registry();
    let receiver = reg.plot_children.entries.get(&id)?.receiver.as_ref()?;
    graphics_receiver_class_in_registry(&reg, receiver)?;
    Some(receiver.clone())
}

/// Look up an already-published numeric axes alias; never synthesize an
/// owner from an axis index or from the diagnostic coordinates.
pub(crate) fn axes_receiver_for_alias(id: u64) -> Option<GraphicsReceiverRef> {
    resolve_axes_alias(&registry(), id).map(|(_, receiver)| receiver.clone())
}

pub(super) fn resolve_axes_alias(
    reg: &PlotRegistry,
    id: u64,
) -> Option<((FigureHandle, usize), &GraphicsReceiverRef)> {
    let &(handle, index) = reg.axes_aliases.get(&id)?;
    let state = reg.figures.get(&handle)?;
    let entry = state.axes_receivers.get(&index)?;
    (entry.alias == Some(id) && state.figure.axes_is_live(index))
        .then_some(((handle, index), &entry.receiver))
}

pub(super) fn publish_axes_alias_in_registry(
    reg: &mut PlotRegistry,
    handle: FigureHandle,
    index: usize,
) -> Result<f64, FigureError> {
    let issued = axes_graphics_receiver_in_registry(reg, handle, index)?
        .ok_or(FigureError::InvalidAxesHandle)?;
    let entry = reg
        .figures
        .get_mut(&handle)
        .and_then(|state| state.axes_receivers.get_mut(&index))
        .ok_or(FigureError::InvalidAxesHandle)?;
    debug_assert!(entry.receiver.shares_lease(&issued));
    if let Some(id) = entry.alias {
        return Ok(id as f64);
    }
    let id = receiver_alias::next_axes_alias().ok_or(GraphicsReceiverIssueError)?;
    let previous = reg.axes_aliases.insert(id, (handle, index));
    debug_assert!(previous.is_none());
    entry.alias = Some(id);
    Ok(id as f64)
}

pub(super) fn forget_axes_aliases(reg: &mut PlotRegistry, retired: &FigureState) {
    for entry in retired.axes_receivers.values() {
        if let Some(id) = entry.alias {
            reg.axes_aliases.remove(&id);
        }
    }
}

pub fn figure_graphics_receiver(
    handle: FigureHandle,
) -> Result<Option<GraphicsReceiverRef>, GraphicsReceiverIssueError> {
    registry()
        .figures
        .get(&handle)
        .map(|state| {
            state
                .figure_receiver
                .clone()
                .ok_or(GraphicsReceiverIssueError)
        })
        .transpose()
}

pub fn axes_graphics_receiver(
    handle: FigureHandle,
    index: usize,
) -> Result<Option<GraphicsReceiverRef>, GraphicsReceiverIssueError> {
    let mut reg = registry();
    axes_graphics_receiver_in_registry(&mut reg, handle, index)
}

pub(super) fn axes_graphics_receiver_in_registry(
    reg: &mut PlotRegistry,
    handle: FigureHandle,
    index: usize,
) -> Result<Option<GraphicsReceiverRef>, GraphicsReceiverIssueError> {
    let Some(state) = reg.figures.get_mut(&handle) else {
        return Ok(None);
    };
    if !state.figure.axes_is_live(index) {
        return Ok(None);
    }
    if let Some(entry) = state.axes_receivers.get(&index) {
        return Ok(Some(entry.receiver.clone()));
    }
    let (receiver, owner) = issue_axes_receiver(handle, index)?;
    state
        .axes_receivers
        .insert(index, AxesReceiverEntry::new(receiver.clone(), owner));
    Ok(Some(receiver))
}

/// Resolve an axes object hit-tested against an immutable presented Figure.
/// The pinned scene lease and Figure receiver must both still be selected by
/// the same registry entry; a numeric revision or axes index alone cannot
/// retarget a callback after mutation, close, or handle reuse.
pub fn axes_graphics_receiver_for_scene(
    figure_receiver: &GraphicsReceiverRef,
    scene_lease: &GraphicsSceneLease,
    index: usize,
) -> Result<Option<GraphicsReceiverRef>, GraphicsReceiverIssueError> {
    let GraphicsReceiverKind::Figure { figure } = figure_receiver.kind() else {
        return Ok(None);
    };
    if scene_lease.figure() != figure {
        return Ok(None);
    }
    let mut reg = registry();
    let Some(state) = reg.figures.get_mut(&FigureHandle::from(figure)) else {
        return Ok(None);
    };
    if !state.scene_lease.shares_lease(scene_lease)
        || !state
            .figure_receiver
            .as_ref()
            .is_some_and(|owned| owned.shares_lease(figure_receiver))
        || !state.figure.axes_is_live(index)
    {
        return Ok(None);
    }
    if let Some(entry) = state.axes_receivers.get(&index) {
        return Ok(Some(entry.receiver.clone()));
    }
    let (receiver, owner) = issue_axes_receiver(FigureHandle::from(figure), index)?;
    state
        .axes_receivers
        .insert(index, AxesReceiverEntry::new(receiver.clone(), owner));
    Ok(Some(receiver))
}

/// Authenticate a pinned scene and receiver under the same registry guard.
#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    runmat_surface_host
))]
pub(crate) fn figure_scene_is_current(
    receiver: &GraphicsReceiverRef,
    scene: &GraphicsSceneLease,
) -> bool {
    figure_scene_matches(&registry(), receiver, scene)
}

#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    runmat_surface_host
))]
fn figure_scene_matches(
    registry: &PlotRegistry,
    receiver: &GraphicsReceiverRef,
    scene: &GraphicsSceneLease,
) -> bool {
    let GraphicsReceiverKind::Figure { figure } = receiver.kind() else {
        return false;
    };
    if scene.figure() != figure {
        return false;
    }
    registry
        .figures
        .get(&FigureHandle::from(figure))
        .is_some_and(|state| {
            state.scene_lease.shares_lease(scene)
                && state
                    .figure_receiver
                    .as_ref()
                    .is_some_and(|owned| owned.shares_lease(receiver))
        })
}

/// Admit the native effect while scene mutation is excluded. The supplied
/// claim is only the host ticket's atomic transition, never an OS call.
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(crate) fn claim_native_window_placement(
    receiver: &GraphicsReceiverRef,
    scene: &GraphicsSceneLease,
    cancellation: &runmat_execution::cancellation::CancellationToken,
    claim: &dyn Fn() -> bool,
) -> bool {
    let guard = registry();
    figure_scene_matches(&guard, receiver, scene)
        && !cancellation.is_cancelled()
        && claim()
        && !cancellation.is_cancelled()
}

/// Record an OS observation for the same window scene that was placed.
/// This is readback metadata: it must not retire the presented scene or
/// resubmit the position as a new graphics-property request.
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(crate) fn record_native_window_position(
    receiver: &GraphicsReceiverRef,
    scene: &GraphicsSceneLease,
    position: Option<[f64; 4]>,
) -> bool {
    let mut guard = registry();
    if !figure_scene_matches(&guard, receiver, scene) {
        return false;
    }
    let figure = FigureHandle::from(scene.figure());
    let Some(state) = guard.figures.get_mut(&figure) else {
        return false;
    };
    let before = super::receiver_wait::FigurePropertyWaitSnapshot::capture(figure, state);
    state.observed_native_position = position.filter(|position| {
        position.iter().all(|value| value.is_finite()) && position[2] > 0.0 && position[3] > 0.0
    });
    let waiters = super::receiver_wait::latch_figure_property_commit(figure, state, before);
    drop(guard);
    super::receiver_wait::wake_figure_property_waiters(waiters);
    true
}

/// Record a host window resize: the presented Figure viewport size replaces
/// the Position size, keeping the top edge where it was (a window resized by
/// its lower-right corner). Returns true when the readback changed.
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(crate) fn observe_presented_figure_size(
    receiver: &GraphicsReceiverRef,
    scene: &GraphicsSceneLease,
    [width, height]: [f64; 2],
) -> bool {
    if !(width.is_finite() && height.is_finite() && width >= 1.0 && height >= 1.0) {
        return false;
    }
    let current = {
        let guard = registry();
        if !figure_scene_matches(&guard, receiver, scene) {
            return false;
        }
        let Some(state) = guard.figures.get(&FigureHandle::from(scene.figure())) else {
            return false;
        };
        state.position_for_property()
    };
    let [x, y, old_width, old_height] = current;
    if (old_width - width).abs() < 0.5 && (old_height - height).abs() < 0.5 {
        return false;
    }
    record_native_window_position(
        receiver,
        scene,
        Some([x, y + old_height - height, width, height]),
    )
}

/// Return the retained language object for an exact live entry, or
/// materialize a handle from the lease for objects without a retained value.
/// Future operations revalidate the lease.
pub fn graphics_receiver_object(
    receiver: GraphicsReceiverRef,
) -> Result<Option<runmat_value::Value>, runmat_gc::GcError> {
    graphics_receiver_object_in_context(receiver, crate::context::legacy::active().as_ref())
}

pub(super) fn graphics_receiver_object_in_context(
    receiver: GraphicsReceiverRef,
    runtime: Option<&crate::context::RuntimeContext>,
) -> Result<Option<runmat_value::Value>, runmat_gc::GcError> {
    let (class, value) = {
        let registry = registry();
        let Some(class) = graphics_receiver_class_in_registry(&registry, &receiver) else {
            return Ok(None);
        };
        let value = match receiver.kind() {
            #[cfg(any(test, feature = "app-ui"))]
            GraphicsReceiverKind::Figure { figure } => registry
                .figures
                .get(&FigureHandle::from(figure))
                .and_then(|state| state.figure_value.clone()),
            #[cfg(any(test, feature = "app-ui"))]
            GraphicsReceiverKind::AppControl { figure, slot } => registry
                .figures
                .get(&FigureHandle::from(figure))
                .and_then(|state| state.app_controls.get(&slot))
                .filter(|entry| entry.receiver.shares_lease(&receiver))
                .map(|entry| entry.receiver_value.clone()),
            GraphicsReceiverKind::Axes { figure, index } => registry
                .figures
                .get(&FigureHandle::from(figure))
                .and_then(|state| state.axes_receivers.get(&index))
                .and_then(|entry| entry.value.clone()),
            GraphicsReceiverKind::UiTable { figure, id } => registry
                .figures
                .get(&FigureHandle::from(figure))
                .and_then(|state| state.ui_table_receivers.get(&id))
                .map(|entry| entry.receiver_value.clone()),
            GraphicsReceiverKind::Menu => receiver
                .menu_figure()
                .and_then(|figure| registry.figures.get(&FigureHandle::from(figure)))
                .and_then(|state| state.app_menus.entry(&receiver))
                .map(|entry| entry.value.clone()),
            GraphicsReceiverKind::PlotChild { id } => registry
                .plot_children
                .entries
                .get(&id)
                .and_then(|entry| entry.value.clone()),
            _ => None,
        };
        (class, value)
    };
    if let Some(value) = value {
        // This entry already has a language object. Its value (including its
        // GC identity) belongs to the issuing session and cannot be recreated
        // on a different owner lane.
        return Ok(value.resolve_in_context(runtime));
    }
    materialize_receiver_object(class, receiver).map(Some)
}

/// Construct an object before insertion when its exact issuance and class are
/// already held by the registry's creation path.
pub(super) fn materialize_receiver_object(
    class: runmat_types::StaticClassIdentity,
    receiver: GraphicsReceiverRef,
) -> Result<runmat_value::Value, runmat_gc::GcError> {
    let object = runmat_value::ObjectInstance::new(class).with_graphics_receiver(receiver);
    let target = runmat_gc::gc_allocate(runmat_value::Value::Object(object))?;
    Ok(runmat_value::Value::HandleObject(runmat_value::HandleRef {
        class_name: class.into(),
        target,
        valid: true,
    }))
}

/// Derive class only from the exact live typed registry entry, never Type text.
pub(crate) fn graphics_receiver_class(
    receiver: &GraphicsReceiverRef,
) -> Option<runmat_types::StaticClassIdentity> {
    graphics_receiver_class_in_registry(&registry(), receiver)
}

/// Authenticate the receiver while the caller holds the registry guard, so
/// an operation can use the same live selection for its subsequent access.
pub(super) fn graphics_receiver_class_in_registry(
    registry: &PlotRegistry,
    receiver: &GraphicsReceiverRef,
) -> Option<runmat_types::StaticClassIdentity> {
    match receiver.kind() {
        GraphicsReceiverKind::Figure { figure } => registry
            .figures
            .get(&FigureHandle::from(figure))
            .filter(|state| {
                state
                    .figure_receiver
                    .as_ref()
                    .is_some_and(|owned| owned.shares_lease(receiver))
            })
            .map(|_| runmat_types::standard::FIGURE),
        GraphicsReceiverKind::Axes { figure, index } => registry
            .figures
            .get(&FigureHandle::from(figure))
            .filter(|state| {
                state
                    .axes_receivers
                    .get(&index)
                    .is_some_and(|owned| owned.receiver.shares_lease(receiver))
            })
            .and_then(|state| state.figure.axes_metadata(index))
            .map(|metadata| match metadata.presentation {
                runmat_plot::plots::figure::AxesPresentation::Plot => runmat_types::standard::AXES,
                runmat_plot::plots::figure::AxesPresentation::Ui => runmat_types::standard::UI_AXES,
            }),
        GraphicsReceiverKind::UiTable { figure, id } => registry
            .figures
            .get(&FigureHandle::from(figure))
            .filter(|state| {
                state.ui_table_receivers.get(&id).is_some_and(|entry| {
                    entry.receiver.shares_lease(receiver)
                        && entry.receiver_value.is_live()
                        && entry.data.is_live()
                }) && state
                    .figure
                    .ui_tables()
                    .iter()
                    .any(|table| table.id() == id)
            })
            .map(|_| runmat_types::standard::UI_TABLE),
        GraphicsReceiverKind::AppControl { figure, slot } => registry
            .figures
            .get(&FigureHandle::from(figure))
            .and_then(|state| {
                let entry = state.app_controls.get(&slot)?;
                (entry.is_live_receiver(receiver)
                    && state
                        .figure
                        .app_control_frames()
                        .iter()
                        .any(|frame| frame.slot == slot))
                .then_some(entry.class)
            }),
        GraphicsReceiverKind::GridLayoutOptions { figure, child } => registry
            .figures
            .get(&FigureHandle::from(figure))
            .and_then(|state| super::app_control::layout_cell_in_state(state, child, receiver))
            .map(|_| runmat_types::standard::UI_GRID_LAYOUT_OPTIONS),
        GraphicsReceiverKind::Menu => receiver
            .menu_figure()
            .and_then(|figure| registry.figures.get(&FigureHandle::from(figure)))
            .and_then(|state| state.app_menus.entry(receiver))
            .map(|entry| entry.role.class()),
        GraphicsReceiverKind::PlotChild { id } => registry
            .plot_children
            .entries
            .get(&id)
            .filter(|entry| {
                entry
                    .receiver
                    .as_ref()
                    .is_some_and(|owned| owned.shares_lease(receiver))
                    && match entry.state.as_ref() {
                        PlotChildHandleState::Decoration(decoration) => {
                            decoration.is_live(registry)
                        }
                        _ => true,
                    }
            })
            .map(|entry| entry.state.class_identity()),
    }
}

#[cfg(test)]
#[path = "graphics_receiver_tests.rs"]
mod tests;
