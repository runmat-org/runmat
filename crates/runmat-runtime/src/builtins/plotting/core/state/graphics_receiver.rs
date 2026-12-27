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

/// Keep the same language identity for a chart returned by its constructor and rediscovered
/// through a later search. Never hold the registry mutex during GC work.
pub(crate) fn chart_objects(
    class: runmat_types::StaticClassIdentity,
    builtin: &'static str,
    ids: &[f64],
    runtime: Option<&crate::context::RuntimeContext>,
    publish: bool,
) -> crate::BuiltinResult<Option<runmat_value::Value>> {
    use crate::execution::RootedValue;
    use runmat_value::{ObjectArray, Value};
    if ids.is_empty() {
        return Ok(None);
    }
    let stale = || {
        crate::runtime_error::semantic_error(
            "graphics:ReceiverRetired",
            "Chart handle is no longer valid in this session",
        )
    };
    let entries = {
        let guard = registry();
        let mut entries = Vec::with_capacity(ids.len());
        for &raw in ids {
            if !raw.is_finite() || raw.fract() != 0. || raw < 0. {
                return Err(stale());
            }
            let id = raw as u64;
            let Some(child) = guard.plot_children.entries.get(&id) else {
                return if publish { Err(stale()) } else { Ok(None) };
            };
            if child.state.class_identity() != class || (!publish && child.value.is_none()) {
                return Ok(None);
            }
            entries.push((
                id,
                child.receiver.clone().ok_or_else(stale)?,
                child.value.clone(),
            ));
        }
        entries
    };
    let mut roots = Vec::with_capacity(entries.len());
    let mut pending = Vec::new();
    for (id, receiver, token) in &entries {
        let value = if let Some(token) = token {
            token.resolve_in_context(runtime).ok_or_else(stale)?
        } else {
            materialize_receiver_object(class, receiver.clone()).map_err(|e| {
                crate::builtins::plotting::plotting_error_with_source(builtin, e.to_string(), e)
            })?
        };
        let root = RootedValue::in_optional_context(value, runtime)?;
        if token.is_none() {
            pending.push((
                *id,
                callbacks::retain_value_in_context(runtime, root.value().clone(), builtin)?,
            ));
        }
        roots.push(root);
    }
    let result = if roots.len() == 1 {
        roots[0].value().clone()
    } else {
        let values = roots.iter().map(|r| r.value().clone()).collect();
        Value::ObjectArray(
            ObjectArray::new(class, values, vec![ids.len(), 1])
                .map_err(|msg| crate::builtins::plotting::plotting_error(builtin, msg))?,
        )
    };
    let mut guard = registry();
    for (id, receiver, token) in &entries {
        let child = guard.plot_children.entries.get(id).ok_or_else(stale)?;
        if !child
            .receiver
            .as_ref()
            .is_some_and(|r| r.shares_lease(receiver))
            || child.value.is_some() != token.is_some()
        {
            return Err(stale());
        }
    }
    for (id, token) in pending {
        guard
            .plot_children
            .entries
            .get_mut(&id)
            .expect("validated live chart")
            .value = Some(token);
    }
    Ok(Some(result))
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

/// Keep the same language object for repeated selections. Host observers may
/// close or replace the figure between allocation and publication.
pub(crate) fn retain_figure_object(
    receiver: GraphicsReceiverRef,
    runtime: Option<&crate::context::RuntimeContext>,
    builtin: &'static str,
) -> BuiltinResult<runmat_value::Value> {
    let stale = || {
        crate::runtime_error::semantic_error(
            "graphics:ReceiverRetired",
            "Figure is no longer available in this session",
        )
    };
    let GraphicsReceiverKind::Figure { figure } = receiver.kind() else {
        return Err(stale());
    };
    let handle = FigureHandle::from(figure);
    let token = {
        let reg = registry();
        graphics_receiver_class_in_registry(&reg, &receiver).ok_or_else(stale)?;
        reg.figures
            .get(&handle)
            .ok_or_else(stale)?
            .figure_value
            .clone()
    };
    if let Some(token) = token {
        return token.resolve_in_context(runtime).ok_or_else(stale);
    }
    let value = materialize_receiver_object(runmat_types::standard::FIGURE, receiver.clone())
        .map_err(|e| plotting_error_with_source(builtin, e.to_string(), e))?;
    let root = crate::execution::RootedValue::in_optional_context(value, runtime)?;
    let token = callbacks::retain_value_in_context(runtime, root.value().clone(), builtin)?;
    let mut reg = registry();
    graphics_receiver_class_in_registry(&reg, &receiver).ok_or_else(stale)?;
    let state = reg
        .figures
        .get_mut(&handle)
        .filter(|f| f.figure_value.is_none())
        .ok_or_else(stale)?;
    state.figure_value = Some(token);
    Ok(root.value().clone())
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
mod tests {
    use super::*;
    use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
    use runmat_value::Value;

    fn setup() -> super::PlotTestLockGuard {
        let guard = lock_plot_registry();
        ensure_plot_test_env();
        reset_plot_state();
        guard
    }

    #[test]
    fn generation_exhaustion_is_typed_and_never_wraps() {
        let issuer = AtomicU64::new(u64::MAX - 1);
        let kind = GraphicsReceiverKind::Figure { figure: 1 };
        let final_receiver = issue_with(&issuer, kind).expect("final identity");
        assert_eq!(final_receiver.generation(), u64::MAX - 1);
        assert!(issue_with(&issuer, kind).is_err());
        assert_eq!(issuer.load(Ordering::Acquire), u64::MAX);
    }

    #[test]
    fn figure_lease_retires_on_close_and_numeric_reuse() {
        let _guard = setup();
        let handle = FigureHandle::from(17);
        select_figure(handle);
        let original = figure_graphics_receiver(handle)
            .expect("issue receiver")
            .expect("selected figure");
        let selection = GraphicsPropertySelection::capture(original.clone()).unwrap();
        selection.ensure_current().unwrap();
        assert!(graphics_receiver_valid(&original));
        let forged = GraphicsReceiverRef::issued(original.kind(), original.generation());
        {
            let registry = registry();
            assert_eq!(
                graphics_receiver_class_in_registry(&registry, &original),
                Some(runmat_types::standard::FIGURE)
            );
            assert!(graphics_receiver_class_in_registry(&registry, &forged).is_none());
        }
        close_figure(Some(handle)).expect("close");
        assert!(!graphics_receiver_valid(&original));
        assert!(selection.ensure_current().is_err());
        select_figure(handle);
        let replacement = figure_graphics_receiver(handle)
            .expect("issue replacement")
            .expect("replacement");
        assert!(!original.shares_lease(&replacement));
        assert!(graphics_receiver_valid(&replacement));
        reset_plot_state();
        assert!(!graphics_receiver_valid(&replacement));
    }

    #[test]
    fn child_lease_is_exact_and_retires_on_clear_and_key_reuse() {
        let _guard = setup();
        let figure = FigureHandle::from(19);
        select_figure(figure);
        let id = register_line_handle(figure, 0, 0) as u64;
        let original = plot_child_graphics_receiver(id)
            .expect("issue child")
            .expect("registered child");
        let repeated = plot_child_graphics_receiver(id)
            .expect("borrow child")
            .expect("registered child");
        let selection = GraphicsPropertySelection::capture(original.clone()).unwrap();
        assert_eq!(
            graphics_receiver_class(&original),
            Some(runmat_types::standard::GRAPHICS_LINE)
        );
        selection.ensure_current().unwrap();
        assert!(original.shares_lease(&repeated));
        assert!(graphics_receiver_valid(&original));
        assert!(!graphics_receiver_valid(&GraphicsReceiverRef::issued(
            original.kind(),
            original.generation(),
        )));
        app_data::store(None, Some(&original), "data".into(), Value::Num(11.0)).unwrap();

        let other_id = register_line_handle(figure, 0, 1) as u64;
        let (original_state, other_state) = {
            let reg = registry();
            (
                reg.plot_children.entries[&id].state.clone(),
                reg.plot_children.entries[&other_id].state.clone(),
            )
        };
        {
            let mut reg = registry();
            let other = reg
                .plot_children
                .find_mut(|state| state.plot_index() == Some(1))
                .unwrap();
            let PlotChildHandleState::Line(other) = other else {
                panic!("line state");
            };
            other.plot_index = 2;
            assert!(
                Arc::ptr_eq(&original_state, &reg.plot_children.entries[&id].state),
                "borrowed predicates must not copy unrelated selected state"
            );
            assert!(!Arc::ptr_eq(
                &other_state,
                &reg.plot_children.entries[&other_id].state
            ));
        }
        assert_eq!(
            other_state.plot_index(),
            Some(1),
            "the retained snapshot is immutable"
        );
        selection.ensure_current().unwrap();
        {
            let mut reg = registry();
            let original = reg.plot_children.get_mut(&id).unwrap();
            let PlotChildHandleState::Line(original) = original else {
                panic!("line state");
            };
            original.plot_index = 3;
        }
        assert!(
            graphics_receiver_valid(&original),
            "metadata replacement does not forge a new receiver"
        );
        assert_eq!(
            app_data::load_named(None, Some(&original), "data").unwrap(),
            Some(Value::Num(11.0))
        );
        assert!(
            selection.ensure_current().is_err(),
            "backing identity fences metadata changes even without a scene revision"
        );

        clear_figure(Some(figure)).expect("clear figure");
        assert!(!graphics_receiver_valid(&original));
        assert!(selection.ensure_current().is_err());
        assert!(plot_child_graphics_receiver(id).expect("lookup").is_none());

        let mut reg = registry();
        reg.plot_children.insert(
            id,
            PlotChildHandleState::Line(SimplePlotHandleState {
                figure,
                axes_index: 0,
                plot_index: 0,
            }),
        );
        drop(reg);
        let replacement = plot_child_graphics_receiver(id)
            .expect("issue replacement")
            .expect("replacement child");
        assert!(!original.shares_lease(&replacement));
        assert!(!graphics_receiver_valid(&original));
        assert_eq!(
            app_data::load_named(None, Some(&replacement), "data").unwrap(),
            None
        );
        assert!(graphics_receiver_valid(&replacement));
    }

    #[test]
    fn copied_function_children_keep_callable_and_distinct_receiver_until_last_plot_retires() {
        let _guard = setup();
        let original_roots = callbacks::direct_root_count();

        for contour in [false, true] {
            let mut source_scene = Figure::new();
            let plot_index = if contour {
                source_scene.add_contour_plot_on_axes(
                    runmat_plot::plots::ContourPlot::from_vertices(
                        Vec::new(),
                        0.0,
                        runmat_plot::core::BoundingBox::default(),
                    ),
                    0,
                )
            } else {
                source_scene.add_surface_plot_on_axes(
                    runmat_plot::plots::SurfacePlot::new(vec![0.0], vec![0.0], vec![vec![0.0]])
                        .expect("minimal surface"),
                    0,
                )
            };
            let source_figure = import_figure(source_scene);
            let target_figure = import_figure(Figure::new());
            let token = callbacks::retain(Value::Num(31.0), "copyobj").expect("root callable");
            let source_handle = if contour {
                register_function_contour_handle(
                    source_figure,
                    0,
                    plot_index,
                    2,
                    (0.0, 1.0),
                    (0.0, 1.0),
                    FunctionSurfaceFunctionRef::OwnedCallable(token),
                    false,
                )
            } else {
                register_function_surface_handle(
                    source_figure,
                    0,
                    plot_index,
                    2,
                    (0.0, 1.0),
                    (0.0, 1.0),
                    FunctionSurfaceFunctionState::Explicit(
                        FunctionSurfaceFunctionRef::OwnedCallable(token),
                    ),
                )
            };
            let source_receiver = plot_child_graphics_receiver(source_handle as u64)
                .expect("source receiver")
                .expect("registered source");
            let copied_handle =
                copy_plot_child_to_parent(source_handle, CopyParentTarget::Axes(target_figure, 0))
                    .expect("copy plot child");
            let copied_receiver = plot_child_graphics_receiver(copied_handle as u64)
                .expect("copy receiver")
                .expect("registered copy");
            assert!(!source_receiver.shares_lease(&copied_receiver));

            close_figure(Some(source_figure)).expect("retire source");
            assert!(!graphics_receiver_valid(&source_receiver));
            assert!(graphics_receiver_valid(&copied_receiver));
            let copied_state = plot_child_handle_snapshot(copied_handle).expect("copied child");
            let copied_token = match &copied_state {
                PlotChildHandleState::FunctionSurface(state) => {
                    let FunctionSurfaceFunctionState::Explicit(
                        FunctionSurfaceFunctionRef::OwnedCallable(token),
                    ) = &state.function
                    else {
                        panic!("copied surface callable")
                    };
                    token
                }
                PlotChildHandleState::FunctionContour(state) => {
                    let FunctionSurfaceFunctionRef::OwnedCallable(token) = &state.function else {
                        panic!("copied contour callable")
                    };
                    token
                }
                _ => panic!("copied function child"),
            };
            assert_eq!(
                callbacks::resolve(copied_token, "copyobj").unwrap(),
                Value::Num(31.0)
            );
            drop(copied_state);
            close_figure(Some(target_figure)).expect("retire copied child");
            assert!(!graphics_receiver_valid(&copied_receiver));
            assert_eq!(callbacks::direct_root_count(), original_roots);
        }
    }

    #[test]
    fn pinned_scene_hit_test_rejects_mutation_and_numeric_handle_reuse() {
        let _guard = setup();
        let handle = FigureHandle::from(27);
        select_figure(handle);
        let receiver = figure_graphics_receiver(handle)
            .expect("issue receiver")
            .expect("selected figure");
        let snapshot = capture_figure_persistence_snapshot(&[handle], 1, usize::MAX)
            .expect("pin selected scene");
        let scene = &snapshot.entries[0].scene_lease;
        assert!(axes_graphics_receiver_for_scene(&receiver, scene, 0)
            .expect("issue axes")
            .is_some());

        set_figure_name(handle, "changed".into()).expect("mutate figure");
        assert!(axes_graphics_receiver_for_scene(&receiver, scene, 0)
            .expect("stale scene checked")
            .is_none());
        let current =
            capture_figure_persistence_snapshot(&[handle], 1, usize::MAX).expect("pin successor");
        assert!(
            axes_graphics_receiver_for_scene(&receiver, &current.entries[0].scene_lease, 0)
                .expect("current scene checked")
                .is_some()
        );

        clear_figure(Some(handle)).expect("clear figure contents");
        let cleared = figure_graphics_receiver(handle).unwrap().unwrap();
        assert!(receiver.shares_lease(&cleared));
        assert!(
            axes_graphics_receiver_for_scene(&receiver, &current.entries[0].scene_lease, 0)
                .expect("cleared scene checked")
                .is_none()
        );
        let after_clear = capture_figure_persistence_snapshot(&[handle], 1, usize::MAX)
            .expect("pin cleared scene");
        let cleared_scene = &after_clear.entries[0].scene_lease;
        assert!(
            axes_graphics_receiver_for_scene(&receiver, cleared_scene, 0)
                .expect("cleared figure remains a live receiver")
                .is_some()
        );

        close_figure(Some(handle)).expect("close figure");
        select_figure(handle);
        assert!(
            axes_graphics_receiver_for_scene(&receiver, cleared_scene, 0)
                .expect("reused numeric handle checked")
                .is_none()
        );
    }

    #[test]
    fn forged_coordinates_do_not_authenticate_axes() {
        let _guard = setup();
        let handle = FigureHandle::from(18);
        select_figure(handle);
        let selected = axes_graphics_receiver(handle, 0)
            .expect("issue axes")
            .expect("default axes");
        let figure = figure_graphics_receiver(handle).unwrap().unwrap();
        let scene = capture_figure_persistence_snapshot(&[handle], 1, usize::MAX)
            .unwrap()
            .entries[0]
            .scene_lease
            .clone();
        assert!(graphics_receiver_valid(&selected));
        let forged = GraphicsReceiverRef::issued(selected.kind(), selected.generation());
        assert!(!graphics_receiver_valid(&forged));
        app_data::store(None, Some(&figure), "data".into(), Value::Bool(true)).unwrap();
        app_data::store(None, Some(&selected), "data".into(), Value::Num(5.0)).unwrap();
        app_data::store(None, Some(&selected), "data".into(), Value::Num(7.0)).unwrap();
        assert!(app_data::load_named(None, Some(&forged), "data").is_err());
        assert_eq!(
            app_data::load_named(None, Some(&selected), "data").unwrap(),
            Some(Value::Num(7.0))
        );
        assert_eq!(
            app_data::load_all(None, Some(&figure))
                .unwrap()
                .fields
                .get("data"),
            Some(&Value::Bool(true))
        );
        assert!(axes_graphics_receiver_for_scene(&figure, &scene, 0)
            .unwrap()
            .is_some());
        clear_axes_target(handle, 0, true).expect("reset live axes");
        assert!(graphics_receiver_valid(&selected));
        clear_figure(Some(handle)).expect("clear");
        assert!(!graphics_receiver_valid(&selected));
        assert!(app_data::load_named(None, Some(&selected), "data").is_err());
        assert_eq!(
            app_data::load_named(None, Some(&figure), "data").unwrap(),
            Some(Value::Bool(true))
        );
        close_figure(Some(handle)).expect("retire owning figure");
        select_figure(handle);
        let replacement = figure_graphics_receiver(handle).unwrap().unwrap();
        assert_eq!(
            app_data::load_named(None, Some(&replacement), "data").unwrap(),
            None
        );
    }

    #[cfg_attr(runmat_surface_host, wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    #[allow(clippy::arc_with_non_send_sync)]
    fn receiver_object_has_canonical_class_and_retires_with_figure() {
        let _guard = setup();
        let figure = FigureHandle::from(19);
        select_figure(figure);
        let receiver = figure_graphics_receiver(figure)
            .expect("issue receiver")
            .expect("figure receiver");
        let value = graphics_receiver_object(receiver)
            .expect("allocate receiver")
            .expect("live receiver");
        let runmat_value::Value::HandleObject(handle) = value else {
            panic!("graphics receiver must be a handle object")
        };
        assert_eq!(handle.class_name, runmat_types::standard::FIGURE);
        assert_eq!(
            runmat_gc::gc_with_value(&handle.target, |value| match value {
                runmat_value::Value::Object(object) => object.persistence_payload_kind(),
                _ => panic!("receiver target is not an object"),
            })
            .expect("live target"),
            runmat_value::ObjectPersistencePayloadKind::GraphicsReceiver
        );
        assert!(crate::is_handle_valid(&handle));
        close_figure(Some(figure)).expect("close");
        assert!(!crate::is_handle_valid(&handle));

        runmat_gc::gc_test_context(|| {
            use crate::builtins::plotting::state::app_menu::{self, Role};
            use crate::call::{BuiltinArguments, FunctionArgumentView};
            use crate::context::{
                GraphicsCallbackHostEvent, GraphicsCallbackHostFailure, GraphicsCallbackKind,
                GraphicsCallbackResult, RuntimeContext,
            };
            use std::rc::Rc;

            let (runtime, queue, commands, opening_context, host) = menu_callback_runtime();
            let _scope = runtime.enter();
            let foreign =
                RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
            let create = |selected: &RuntimeContext, role, args: &[Value]| {
                futures::executor::block_on(app_menu::construct(
                    selected,
                    role,
                    FunctionArgumentView::from_slice(args),
                ))
            };
            let attach = |target: &Value, context: Option<&Value>| {
                futures::executor::block_on(app_menu::attach_context(&runtime, target, context))
            };
            let delete = |selection: &GraphicsPropertySelection| {
                let value = graphics_receiver_object(selection.receiver().clone())
                    .unwrap()
                    .unwrap();
                futures::executor::block_on(
                    crate::call_builtin_sequence_async_with_outputs_in_context(
                        &runtime,
                        "delete",
                        &[value],
                        0,
                    ),
                )
                .map(|outputs| assert!(outputs.value().is_empty()))
            };
            for role in [Role::Item, Role::Context] {
                let implicit = create(&runtime, role, &[]).expect("implicit ordinary Figure");
                let implicit_figure = current_figure_handle_if_exists().unwrap();
                assert_eq!(
                    clone_figure(implicit_figure).unwrap().kind(),
                    FigureKind::Plot
                );
                let object = super::super::super::properties::select_graphics_property(
                    implicit.value(),
                    "test",
                )
                .unwrap()
                .unwrap();
                assert_eq!(object.figure_handle(), implicit_figure);
                close_figure(Some(implicit_figure)).unwrap();
                assert!(!graphics_receiver_valid(object.receiver()));
            }
            let figure = new_figure_handle();
            let numeric = Value::Num(f64::from(figure.as_u32()));
            let figure_receiver = figure_graphics_receiver(figure).unwrap().unwrap();
            let menu = create(
                &runtime,
                Role::Item,
                &[Value::from("Text"), Value::from("&Tools")],
            )
            .unwrap();
            let context = create(
                &runtime,
                Role::Context,
                &[Value::from("Parent"), numeric.clone()],
            )
            .unwrap();
            let child = create(
                &runtime,
                Role::Item,
                &[
                    context.value().clone(),
                    Value::from("Checked"),
                    Value::Bool(true),
                ],
            )
            .unwrap();
            let nested = create(&runtime, Role::Item, &[child.value().clone()]).unwrap();
            let bar_child = create(
                &runtime,
                Role::Item,
                &[
                    menu.value().clone(),
                    Value::from("Text"),
                    Value::from("Open"),
                ],
            )
            .unwrap();
            let bar_sibling = create(
                &runtime,
                Role::Item,
                &[
                    menu.value().clone(),
                    Value::from("Text"),
                    Value::from("Inspect"),
                ],
            )
            .unwrap();
            let snapshot = || {
                GraphicsPropertySelection::capture(figure_receiver.clone())
                    .unwrap()
                    .scene_snapshot_entry()
                    .unwrap()
            };
            let first_bar = snapshot();
            let projected = first_bar.figure.app_menu_bar().unwrap();
            let items = projected.items();
            assert_eq!(
                items
                    .iter()
                    .map(|item| item.text.as_str())
                    .collect::<Vec<_>>(),
                ["&Tools", "Open", "Inspect"]
            );
            assert_eq!(items[0].parent_slot, None);
            assert_eq!(items[1].parent_slot, Some(items[0].slot));
            assert_eq!(items[2].parent_slot, Some(items[0].slot));
            let figure_selection =
                GraphicsPropertySelection::capture(figure_receiver.clone()).unwrap();
            assert!(create(&runtime, Role::Context, &[menu.value().clone()]).is_err());
            assert!(create(&foreign, Role::Item, std::slice::from_ref(context.value())).is_err());
            let select = |value: &Value| {
                super::super::super::properties::select_graphics_property(value, "test")
                    .unwrap()
                    .unwrap()
            };
            let context_selection = select(context.value());
            let child_selection = select(child.value());
            let bar_selection = || select(bar_sibling.value());
            let nested_receiver = select(nested.value()).receiver().clone();
            assert_eq!(
                graphics_receiver_class(context_selection.receiver()),
                Some(runmat_types::standard::UI_CONTEXT_MENU)
            );
            assert_eq!(
                graphics_receiver_class(child_selection.receiver()),
                Some(runmat_types::standard::UI_MENU)
            );
            let forged = GraphicsReceiverRef::issued(
                child_selection.receiver().kind(),
                child_selection.receiver().generation(),
            );
            assert!(!graphics_receiver_valid(&forged));
            let get = |selection: &GraphicsPropertySelection, key: &str| {
                app_menu::read(Some(&runtime), selection, Some(key), "test")
            };
            assert_eq!(
                get(&child_selection, "Parent").unwrap(),
                context.value().clone()
            );
            assert_eq!(
                get(&child_selection, "Checked").unwrap(),
                Value::CharArray(runmat_value::CharArray::new_row("on"))
            );
            assert_eq!(
                app_menu::child_receivers_in_paint_order(&runtime, &figure_selection).unwrap(),
                vec![
                    select(menu.value()).receiver().clone(),
                    context_selection.receiver().clone()
                ]
            );
            assert_eq!(
                app_menu::child_receivers_in_paint_order(&runtime, &context_selection).unwrap(),
                vec![child_selection.receiver().clone()]
            );
            attach(&numeric, Some(context.value())).unwrap();
            assert!(app_menu::selected_context(&runtime, &figure_selection).is_err());
            let current_figure =
                || GraphicsPropertySelection::capture(figure_receiver.clone()).unwrap();
            assert_eq!(
                app_menu::selected_context(&runtime, &current_figure())
                    .unwrap()
                    .as_ref(),
                Some(context_selection.receiver())
            );
            assert!(attach(&numeric, Some(menu.value())).is_err());
            let context_paint = app_menu::project_context(&runtime, &current_figure())
                .unwrap()
                .unwrap();
            assert!(context_paint.rows()[0].checked);
            assert_eq!(
                context_paint.rows()[1].parent_slot,
                Some(context_paint.rows()[0].slot)
            );
            attach(&numeric, Some(context.value())).unwrap();
            assert!(context_paint.is_current(&runtime));
            let set_children = |owner: &RuntimeContext, parent: &Value, children| {
                futures::executor::block_on(
                    super::super::super::properties::set_receiver_properties_with_runtime(
                        Some(owner),
                        parent,
                        FunctionArgumentView::from_slice(&[Value::from("Children"), children]),
                        "set",
                    ),
                )
            };
            let order = |items: &[&Value]| {
                Value::ObjectArray(
                    runmat_value::ObjectArray::new(
                        runmat_types::standard::UI_MENU,
                        items.iter().map(|&item| item.clone()).collect(),
                        vec![items.len(), 1],
                    )
                    .unwrap(),
                )
            };
            assert_eq!(
                get(&select(menu.value()), "Children").unwrap(),
                order(&[bar_sibling.value(), bar_child.value()]),
            );
            let old_bar = snapshot();
            let reordered_bar = order(&[bar_child.value(), bar_sibling.value()]);
            assert!(set_children(&foreign, menu.value(), reordered_bar.clone()).is_err());
            host.refuse_scene_updates(true);
            assert!(set_children(&runtime, menu.value(), reordered_bar.clone()).is_err());
            assert!(snapshot().scene_lease.shares_lease(&old_bar.scene_lease));
            assert_eq!(
                get(&select(menu.value()), "Children").unwrap(),
                order(&[bar_sibling.value(), bar_child.value()]),
            );
            host.refuse_scene_updates(false);
            set_children(&runtime, menu.value(), reordered_bar.clone()).unwrap();
            assert_eq!(
                get(&select(menu.value()), "Children").unwrap(),
                reordered_bar
            );
            let new_bar = snapshot();
            let new_menu_bar = new_bar.figure.app_menu_bar().unwrap();
            assert!(!new_menu_bar
                .revision()
                .shares_lease(old_bar.figure.app_menu_bar().unwrap().revision()));
            assert_eq!(new_menu_bar.items()[1].text, "Inspect");
            assert_eq!(new_menu_bar.items()[2].text, "Open");

            let hidden = create(
                &runtime,
                Role::Item,
                &[
                    context.value().clone(),
                    Value::from("Text"),
                    Value::from("Hidden handle"),
                    Value::from("HandleVisibility"),
                    Value::from("off"),
                ],
            )
            .unwrap();
            let other = create(
                &runtime,
                Role::Item,
                &[
                    context.value().clone(),
                    Value::from("Text"),
                    Value::from("Other"),
                ],
            )
            .unwrap();
            let old_popup = app_menu::project_context(&runtime, &current_figure())
                .unwrap()
                .unwrap();
            assert_eq!(
                get(&select(context.value()), "Children").unwrap(),
                order(&[other.value(), child.value()]),
            );
            for invalid in [
                order(&[child.value(), child.value()]),
                order(&[child.value(), hidden.value()]),
                order(&[child.value(), bar_child.value()]),
                child.value().clone(),
            ] {
                assert!(set_children(&runtime, context.value(), invalid).is_err());
                assert!(old_popup.is_current(&runtime));
            }
            let reordered_context = order(&[child.value(), other.value()]);
            set_children(&runtime, context.value(), reordered_context.clone()).unwrap();
            assert!(!old_popup.is_current(&runtime));
            assert_eq!(
                get(&select(context.value()), "Children").unwrap(),
                reordered_context
            );
            let sorted_popup = app_menu::project_context(&runtime, &current_figure())
                .unwrap()
                .unwrap();
            let rows = sorted_popup.rows();
            assert_eq!(rows[0].text, "Other");
            assert_eq!(rows[1].text, "Hidden handle");
            assert_eq!(rows[3].parent_slot, Some(rows[2].slot));
            set_children(&runtime, context.value(), reordered_context).unwrap();
            assert!(
                sorted_popup.is_current(&runtime),
                "exact no-op keeps the popup"
            );
            assert!(snapshot()
                .figure
                .app_menu_bar()
                .unwrap()
                .revision()
                .shares_lease(new_menu_bar.revision()));
            #[cfg(all(feature = "gui", feature = "app-ui", not(target_arch = "wasm32")))]
            let before_app_mount = {
                host.set_mount_explicit_figures(true);
                host.presented_scene_count()
            };
            let app =
                futures::executor::block_on(crate::builtins::plotting::uifigure::uifigure_builtin(
                    Some(runtime.clone()),
                    BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
                ))
                .unwrap();
            #[cfg(all(feature = "gui", feature = "app-ui", not(target_arch = "wasm32")))]
            {
                host.set_mount_explicit_figures(false);
                assert_eq!(host.presented_scene_count(), before_app_mount + 1);
                use crate::context::{
                    GraphicsCallbackRolePayload, GraphicsSelectedBoundCallbackResponder,
                };
                let figure =
                    super::super::super::properties::select_graphics_property(app.value(), "test")
                        .unwrap()
                        .unwrap();
                let never: Rc<GraphicsSelectedBoundCallbackResponder> = Rc::new(|_, _, _| {
                    panic!("a logical Figure payload cannot manufacture a native close");
                });
                let (_registration, ingress) = queue
                    .register_native_figure_close(runtime.clone(), figure.receiver().clone(), never)
                    .unwrap();
                let refused = ingress.request_bound(
                    GraphicsCallbackHostEvent {
                        figure: figure.scene_lease().figure(),
                        kind: GraphicsCallbackKind::NativeFigureClose,
                        position: None,
                    },
                    GraphicsCallbackRolePayload::NativeFigureClose {
                        figure: figure.receiver().clone(),
                        scene: figure.scene_lease().clone(),
                    },
                );
                assert!(matches!(refused, Err(error)
                    if error.failure == runmat_value::GraphicsCallbackIngressFailure::MismatchedScope));
            }
            // Without native app mounting the fixture must present the
            // selected figure before asking its host to open a popup.
            #[cfg(not(all(feature = "gui", feature = "app-ui", not(target_arch = "wasm32"))))]
            {
                use crate::context::{RuntimeGraphicsPresentationService, RuntimeGraphicsScene};
                let scene =
                    RuntimeGraphicsScene::capture_visible_figure(select(app.value()).receiver())
                        .unwrap();
                futures::executor::block_on(host.present_scene_update(scene).unwrap()).unwrap();
            }
            let app_context = create(
                &runtime,
                Role::Context,
                &[
                    app.value().clone(),
                    Value::from("ContextMenuOpeningFcn"),
                    Value::from("programmatic_open_must_not_run_this"),
                ],
            )
            .unwrap();
            assert!(attach(&numeric, Some(app_context.value())).is_err());
            let prepare_open =
                |runtime: &RuntimeContext, context: &Value, coordinates: &[Value]| {
                    app_menu::prepare_explicit_context_open(
                        runtime,
                        &select(context),
                        FunctionArgumentView::from_slice(coordinates),
                    )
                };
            let coordinates = [Value::Num(12.), Value::Num(23.)];
            assert!(
                prepare_open(&runtime, app_context.value(), &coordinates).is_ok(),
                "an unassigned context can prepare a programmatic open"
            );
            let vector = Value::Tensor(Tensor::new(vec![12., 23.], vec![1, 2]).unwrap());
            assert!(prepare_open(&runtime, app_context.value(), &[vector]).is_ok());
            let column = Value::Tensor(Tensor::new(vec![12., 23.], vec![2, 1]).unwrap());
            assert!(prepare_open(&runtime, app_context.value(), &[column]).is_err());
            assert!(prepare_open(&runtime, context.value(), &coordinates).is_err());
            assert!(prepare_open(&foreign, app_context.value(), &coordinates).is_err());
            // open(cm, x, y) presents pending changes first, as drawnow
            // nocallbacks does; this fixture's flush presents nothing.
            #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
            host.enable_callback_flush();
            let invoke_open = |selected: &RuntimeContext, args: &[Value], outputs| {
                futures::executor::block_on(
                    crate::call_builtin_sequence_async_with_outputs_in_context(
                        selected, "open", args, outputs,
                    ),
                )
            };
            let scalar_open = [
                app_context.value().clone(),
                Value::Num(12.),
                Value::Num(23.),
            ];
            let outside = Value::Tensor(Tensor::new(vec![112., 23.], vec![1, 2]).unwrap());
            let vector_open = [app_context.value().clone(), outside];
            assert!(
                invoke_open(&runtime, &scalar_open, 0)
                    .unwrap()
                    .value()
                    .is_empty(),
                "a menu without visible items returns no outputs"
            );
            assert!(
                invoke_open(&runtime, &vector_open, 0)
                    .unwrap()
                    .value()
                    .is_empty(),
                "an out-of-viewport request returns no outputs"
            );
            assert!(invoke_open(&runtime, &scalar_open, 1).is_err());
            assert!(invoke_open(&foreign, &scalar_open, 0).is_err());
            assert_eq!(host.explicit_popup_attempts(), 2);
            let explicit_item = create(
                &runtime,
                Role::Item,
                &[
                    app_context.value().clone(),
                    Value::from("Text"),
                    Value::from("Visible item"),
                ],
            )
            .unwrap();
            let later_item = create(
                &runtime,
                Role::Item,
                &[
                    app_context.value().clone(),
                    Value::from("Text"),
                    Value::from("Later item"),
                ],
            )
            .unwrap();
            assert!(
                invoke_open(&runtime, &scalar_open, 0).is_err(),
                "a fixture without a native or browser renderer cannot claim a popup paint"
            );
            assert_eq!(host.explicit_popup_attempts(), 3);
            futures::executor::block_on(queue.process()).unwrap();
            assert!(
                commands.borrow().is_empty(),
                "programmatic opening does not enqueue callbacks"
            );
            let set_menu = |target: &Value, edits: &[Value]| {
                futures::executor::block_on(
                    super::super::super::properties::set_receiver_properties_with_runtime(
                        Some(&runtime),
                        target,
                        FunctionArgumentView::from_slice(edits),
                        "set",
                    ),
                )
            };
            let scene = select(app.value()).scene_lease().clone();
            let old_popup = prepare_open(&runtime, app_context.value(), &coordinates).unwrap();
            assert!(old_popup.is_current());
            assert!(set_menu(
                explicit_item.value(),
                &[Value::from("Position"), Value::Num(3.)]
            )
            .is_err());
            assert!(
                old_popup.is_current(),
                "a rejected edit must retain the old order"
            );
            set_menu(
                explicit_item.value(),
                &[Value::from("Position"), Value::Num(1.)],
            )
            .unwrap();
            assert!(
                old_popup.is_current(),
                "setting the current rank does not retire the popup"
            );
            set_menu(
                explicit_item.value(),
                &[Value::from("Position"), Value::Num(2.)],
            )
            .unwrap();
            assert!(
                select(app.value()).scene_lease().shares_lease(&scene),
                "reordering the unassigned popup does not manufacture a Figure update"
            );
            assert!(!old_popup.is_current());
            assert_eq!(
                get(&select(explicit_item.value()), "Position").unwrap(),
                Value::Num(2.)
            );
            assert_eq!(
                get(&select(later_item.value()), "Position").unwrap(),
                Value::Num(1.)
            );
            assert_eq!(
                get(&select(app_context.value()), "Children").unwrap(),
                order(&[explicit_item.value(), later_item.value()]),
            );
            let ranked_popup = prepare_open(&runtime, app_context.value(), &coordinates).unwrap();
            assert!(ranked_popup.is_current());
            set_children(
                &runtime,
                app_context.value(),
                order(&[later_item.value(), explicit_item.value()]),
            )
            .unwrap();
            assert!(
                !ranked_popup.is_current(),
                "Children reordering retires the same order authority"
            );
            assert_eq!(
                get(&select(explicit_item.value()), "Position").unwrap(),
                Value::Num(1.)
            );
            assert_eq!(
                get(&select(later_item.value()), "Position").unwrap(),
                Value::Num(2.)
            );
            let start = snapshot();
            assert!(set_menu(
                bar_sibling.value(),
                &[
                    Value::from("Label"),
                    Value::from("Unpublished"),
                    Value::from("Type"),
                    Value::from("wrong"),
                ]
            )
            .is_err());
            assert!(snapshot().scene_lease.shares_lease(&start.scene_lease));
            assert_eq!(
                get(&bar_selection(), "Label").unwrap(),
                Value::CharArray(runmat_value::CharArray::new_row("Inspect")),
            );
            let before = host.presented_scene_count();
            host.refuse_scene_updates(true);
            assert!(set_menu(
                bar_sibling.value(),
                &[Value::from("Label"), Value::from("Rejected projection"),]
            )
            .is_err());
            assert_eq!(host.presented_scene_count(), before);
            assert!(snapshot().scene_lease.shares_lease(&start.scene_lease));
            assert_eq!(
                get(&bar_selection(), "Label").unwrap(),
                Value::CharArray(runmat_value::CharArray::new_row("Inspect")),
            );
            // Owner metadata can change without scheduling a paint.
            set_menu(
                bar_sibling.value(),
                &[Value::from("Tag"), Value::from("my-menu")],
            )
            .unwrap();
            assert_eq!(host.presented_scene_count(), before);
            assert!(snapshot().scene_lease.shares_lease(&start.scene_lease));
            host.refuse_scene_updates(false);
            let tooltip = Value::Cell(
                runmat_value::CellArray::new(
                    vec![
                        Value::CharArray(runmat_value::CharArray::new_row("Inspect this Figure")),
                        Value::CharArray(runmat_value::CharArray::new_row("Second line")),
                    ],
                    1,
                    2,
                )
                .unwrap(),
            );
            let user_data = Value::Int(runmat_value::IntValue::U8(42));
            set_menu(
                bar_sibling.value(),
                &[
                    Value::from("Label"),
                    Value::from("Paired label"),
                    Value::from("Enable"),
                    Value::Int(runmat_value::IntValue::U8(0)),
                    Value::from("Tooltip"),
                    tooltip.clone(),
                    Value::from("UserData"),
                    user_data.clone(),
                    Value::from("Accelerator"),
                    Value::from("Å"),
                    Value::from("ForegroundColor"),
                    Value::from("#F00"),
                ],
            )
            .unwrap();
            assert_eq!(host.presented_scene_count(), before + 1);
            let patched = snapshot();
            let row = &patched.figure.app_menu_bar().unwrap().items()[1];
            assert_eq!(row.text, "Paired label");
            assert_eq!(row.tooltip, "Inspect this Figure\nSecond line");
            assert_eq!(row.foreground, Some([255, 0, 0]));
            assert_eq!(
                get(&bar_selection(), "ForegroundColor").unwrap(),
                Value::Tensor(Tensor::new(vec![1., 0., 0.], vec![1, 3]).unwrap())
            );
            assert_eq!(get(&bar_selection(), "Tooltip").unwrap(), tooltip);
            assert_eq!(get(&bar_selection(), "UserData").unwrap(), user_data);
            assert_eq!(
                get(&bar_selection(), "Accelerator").unwrap(),
                Value::CharArray(runmat_value::CharArray::new_row("Å")),
            );
            assert!(!row.enabled);
            assert!(!patched.scene_lease.shares_lease(&start.scene_lease));
            set_menu(
                bar_sibling.value(),
                &[
                    Value::from("Text"),
                    Value::from("Inspect"),
                    Value::from("Enable"),
                    Value::Bool(true),
                ],
            )
            .unwrap();
            assert!(
                set_menu(
                    menu.value(),
                    &[Value::from("Parent"), bar_child.value().clone(),]
                )
                .is_err(),
                "moving to a descendant must not create a cycle"
            );
            let original = select(bar_child.value()).receiver().clone();
            let before_move = snapshot();
            host.refuse_scene_updates(true);
            assert!(set_menu(
                bar_child.value(),
                &[Value::from("Parent"), app.value().clone(),]
            )
            .is_err());
            assert!(snapshot()
                .scene_lease
                .shares_lease(&before_move.scene_lease));
            assert_eq!(
                get(&select(bar_child.value()), "Parent").unwrap(),
                menu.value().clone()
            );
            host.refuse_scene_updates(false);
            let presentations = host.presented_scene_count();
            set_menu(
                bar_child.value(),
                &[Value::from("Parent"), app.value().clone()],
            )
            .unwrap();
            assert_eq!(host.presented_scene_count(), presentations + 2);
            assert!(select(bar_child.value()).receiver().shares_lease(&original));
            assert!(snapshot()
                .figure
                .app_menu_bar()
                .unwrap()
                .items()
                .iter()
                .all(|row| row.text != "Open"));
            let destination_bar = select(app.value()).scene_snapshot_entry().unwrap();
            assert_eq!(
                destination_bar.figure.app_menu_bar().unwrap().items()[0].text,
                "Open"
            );
            set_menu(
                bar_child.value(),
                &[Value::from("Parent"), app_context.value().clone()],
            )
            .unwrap();
            assert!(select(app.value())
                .scene_snapshot_entry()
                .unwrap()
                .figure
                .app_menu_bar()
                .is_none());
            assert_eq!(
                get(&select(bar_child.value()), "Parent").unwrap(),
                app_context.value().clone()
            );
            assert!(select(bar_child.value()).receiver().shares_lease(&original));
            set_menu(
                bar_child.value(),
                &[Value::from("Parent"), context.value().clone()],
            )
            .unwrap();
            assert_eq!(
                get(&select(bar_child.value()), "Parent").unwrap(),
                context.value().clone()
            );
            assert!(select(bar_child.value()).receiver().shares_lease(&original));
            assert_eq!(
                get(&select(context.value()), "Children").unwrap(),
                order(&[bar_child.value(), child.value(), other.value()]),
                "a moved child follows the destination's original paint order",
            );
            set_menu(
                bar_child.value(),
                &[Value::from("Parent"), menu.value().clone()],
            )
            .unwrap();
            let before_constructor = snapshot();
            assert!(create(
                &runtime,
                Role::Item,
                &[
                    menu.value().clone(),
                    Value::from("MenuSelectedFcn"),
                    Value::Bool(true),
                ]
            )
            .is_err());
            assert!(snapshot()
                .scene_lease
                .shares_lease(&before_constructor.scene_lease));
            let constructor_action = Value::from("menu_from_constructor");
            let with_action = create(
                &runtime,
                Role::Item,
                &[
                    menu.value().clone(),
                    Value::from("Text"),
                    Value::from("New Action"),
                    Value::from("MenuSelectedFcn"),
                    constructor_action.clone(),
                ],
            )
            .unwrap();
            let with_action_selection = select(with_action.value());
            assert_eq!(
                get(&with_action_selection, "MenuSelectedFcn").unwrap(),
                constructor_action
            );
            assert!(
                commands.borrow().is_empty(),
                "authoring a callback does not run it"
            );
            let (ingress, payload) =
                app_menu::capture_bar_selection(&runtime, &with_action_selection)
                    .unwrap()
                    .unwrap();
            let ticket = ingress
                .request_menu_fixture(
                    GraphicsCallbackHostEvent {
                        figure: figure.as_u32(),
                        kind: GraphicsCallbackKind::MenuSelected,
                        position: None,
                    },
                    payload,
                )
                .unwrap();
            futures::executor::block_on(queue.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(ticket),
                Ok(GraphicsCallbackResult::Completed)
            );
            assert_eq!(commands.borrow().as_slice(), ["menu_from_constructor"]);
            commands.borrow_mut().clear();
            let presentations = host.presented_scene_count();
            let mixed_action = Value::from("menu_mixed_edit");
            set_menu(
                with_action.value(),
                &[
                    Value::from("Text"),
                    Value::from("Edited Action"),
                    Value::from("MenuSelectedFcn"),
                    mixed_action.clone(),
                ],
            )
            .unwrap();
            let edited = select(with_action.value());
            assert_eq!(host.presented_scene_count(), presentations + 1);
            assert_eq!(get(&edited, "MenuSelectedFcn").unwrap(), mixed_action);
            assert_eq!(
                get(&edited, "Text").unwrap(),
                Value::CharArray(runmat_value::CharArray::new_row("Edited Action"))
            );
            let before_rejected_delete = snapshot();
            let invalid_output = futures::executor::block_on(
                crate::call_builtin_sequence_async_with_outputs_in_context(
                    &runtime,
                    "delete",
                    &[with_action.value().clone()],
                    1,
                ),
            );
            assert!(matches!(invalid_output, Err(error)
                if error.identifier() == Some("RunMat:delete:TooManyOutputs")));
            assert!(graphics_receiver_valid(edited.receiver()));
            assert!(snapshot()
                .scene_lease
                .shares_lease(&before_rejected_delete.scene_lease));
            delete(&select(with_action.value())).unwrap();
            let command = Value::from("menu_first");
            let replacement_command = Value::from("menu_replacement");
            let set_on_select = |runtime: &RuntimeContext,
                                 selected: &GraphicsPropertySelection,
                                 callback: &Value| {
                futures::executor::block_on(app_menu::set_on_select(runtime, selected, callback))
            };
            let set_on_opening = |selected: &GraphicsPropertySelection, callback: &Value| {
                futures::executor::block_on(app_menu::set_on_opening(&runtime, selected, callback))
            };
            assert!(set_on_select(&foreign, &bar_selection(), &command).is_err());
            assert!(set_on_select(&runtime, &select(context.value()), &command).is_err());
            set_on_select(&runtime, &select(child.value()), &command).unwrap();
            assert!(app_menu::capture_bar_selection(&runtime, &select(child.value())).is_err());
            set_on_select(&runtime, &bar_selection(), &command).unwrap();
            let selected_bar = snapshot();
            let slot = selected_bar
                .figure
                .app_menu_bar()
                .unwrap()
                .active_accelerator('å')
                .unwrap();
            assert!(app_menu::matches_paint_slot(
                &figure_receiver,
                &selected_bar.scene_lease,
                bar_selection().receiver(),
                slot,
            ));
            assert!(set_on_select(&runtime, &bar_selection(), &Value::Bool(false)).is_err());
            assert_eq!(get(&bar_selection(), "MenuSelectedFcn").unwrap(), command);
            let project = || {
                app_menu::capture_bar_selection(&runtime, &bar_selection())
                    .unwrap()
                    .unwrap()
            };
            let event = GraphicsCallbackHostEvent {
                figure: figure.as_u32(),
                kind: GraphicsCallbackKind::MenuSelected,
                position: None,
            };
            let (previous_ingress, payload) = project();
            assert!(
                previous_ingress.request(event).is_err(),
                "no numeric-only selection"
            );
            assert!(
                previous_ingress
                    .request_bound(event, payload.clone())
                    .is_err(),
                "bound data alone is not a physical menu selection"
            );
            let old_ticket = previous_ingress
                .request_menu_fixture(event, payload)
                .unwrap();
            let old_action_scene = snapshot();
            host.refuse_scene_updates(true);
            assert!(set_menu(
                bar_sibling.value(),
                &[
                    Value::from("Text"),
                    Value::from("Rejected replacement"),
                    Value::from("MenuSelectedFcn"),
                    replacement_command.clone(),
                ]
            )
            .is_err());
            assert!(snapshot()
                .scene_lease
                .shares_lease(&old_action_scene.scene_lease));
            assert_eq!(get(&bar_selection(), "MenuSelectedFcn").unwrap(), command);
            assert_eq!(
                get(&bar_selection(), "Text").unwrap(),
                Value::CharArray(runmat_value::CharArray::new_row("Inspect"))
            );
            host.refuse_scene_updates(false);
            set_on_select(&runtime, &bar_selection(), &replacement_command).unwrap();
            let new_action_scene = snapshot();
            assert!(!old_action_scene
                .scene_lease
                .shares_lease(&new_action_scene.scene_lease));
            let old_action = old_action_scene.figure.app_menu_bar().unwrap();
            let new_action = new_action_scene.figure.app_menu_bar().unwrap();
            assert_eq!(old_action.items(), new_action.items());
            assert!(!old_action.revision().shares_lease(new_action.revision()));
            assert!(commands.borrow().is_empty(), "assignment never dispatches");
            futures::executor::block_on(queue.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(old_ticket),
                Err(GraphicsCallbackHostFailure::Retired)
            );
            let (ingress, payload) = project();
            let ticket = ingress
                .request_menu_fixture(event, payload.clone())
                .unwrap();
            futures::executor::block_on(queue.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(ticket),
                Ok(GraphicsCallbackResult::Completed)
            );
            assert_eq!(commands.borrow().as_slice(), ["menu_replacement"]);

            let _functions = crate::user_functions::test_support::install_exact_named_forwarders(
                &runtime,
                &[
                    ("menu_fixture_handle", 29_501),
                    ("menu_fixture_cell", 29_502),
                    ("menu_fixture_open", 29_503),
                    ("menu_fixture_ui_axes_open", 29_504),
                    ("menu_fixture_ui_axes_select", 29_505),
                    ("menu_fixture_label_open", 29_506),
                    ("menu_fixture_grid_open", 29_507),
                ],
            )
            .unwrap();
            let Value::HandleObject(expected_source) = bar_sibling.value() else {
                panic!("typed Menu source expected");
            };
            let expected_target = expected_source.target;
            let Value::HandleObject(opening_source) = context.value() else {
                panic!("typed ContextMenu source expected");
            };
            let expected_opening_target = opening_source.target;
            let app_opening = Value::FunctionHandle("menu_fixture_ui_axes_open".into());
            let app_open = create(
                &runtime,
                Role::Context,
                &[
                    app.value().clone(),
                    Value::from("ContextMenuOpeningFcn"),
                    app_opening.clone(),
                ],
            )
            .unwrap();
            let app_item = create(
                &runtime,
                Role::Item,
                &[
                    app_open.value().clone(),
                    Value::from("Text"),
                    Value::from("Select Axes"),
                ],
            )
            .unwrap();
            let Value::HandleObject(app_opening_source) = app_open.value() else {
                panic!("expected the selected app ContextMenu source");
            };
            let expected_app_opening_target = app_opening_source.target;
            let Value::HandleObject(app_item_source) = app_item.value() else {
                panic!("expected the selected app Menu item source");
            };
            let expected_app_item_target = app_item_source.target;
            let label_args = |parent: &Value, menu: &Value| {
                [
                    parent.clone(),
                    Value::from("Text"),
                    Value::from("Selected Label"),
                    Value::from("ContextMenu"),
                    menu.clone(),
                ]
            };
            #[cfg(all(feature = "app-ui", feature = "gui", not(target_arch = "wasm32")))]
            let create_label = |args: &[Value]| {
                futures::executor::block_on(crate::call_builtin_async_with_outputs_in_context(
                    &runtime, "uilabel", args, 1,
                ))
            };
            #[cfg(not(all(feature = "app-ui", feature = "gui", not(target_arch = "wasm32"))))]
            let create_label = |args: &[Value]| {
                futures::executor::block_on(super::super::app_control::create_label(
                    &runtime,
                    FunctionArgumentView::from_slice(args),
                ))
            };
            #[cfg(all(feature = "app-ui", feature = "gui", not(target_arch = "wasm32")))]
            {
                for name in ["uimenu", "uicontextmenu", "uilabel"] {
                    assert!(!crate::builtin::runtime_builtin_bindings_by_name(name).is_empty());
                    assert!(!runtime.admits_app_controls(name));
                }
                host.select_menu_owner(&runtime);
                let foreign = foreign
                    .clone()
                    .with_service_ports(runtime.service_ports().clone());
                for name in ["uimenu", "uicontextmenu", "uilabel"] {
                    assert!(!foreign.admits_app_controls(name));
                    assert!(runtime.admits_app_controls(name));
                }
                let before = select(app.value()).scene_snapshot_entry().unwrap();
                assert!(futures::executor::block_on(
                    crate::call_builtin_async_with_outputs_in_context(
                        &runtime,
                        "uilabel",
                        &label_args(app.value(), app_open.value()),
                        2,
                    ),
                )
                .is_err());
                assert!(select(app.value())
                    .scene_lease()
                    .shares_lease(&before.scene_lease));
            }
            let before = select(app.value()).scene_snapshot_entry().unwrap();
            assert!(create_label(&label_args(app.value(), context.value())).is_err());
            assert!(select(app.value())
                .scene_lease()
                .shares_lease(&before.scene_lease));
            let selected_label = create_label(&label_args(app.value(), app_open.value())).unwrap();
            assert_eq!(
                super::super::app_control::read(
                    Some(&runtime),
                    &select(selected_label.value()),
                    Some("Parent"),
                    "get",
                )
                .unwrap(),
                app.value().clone(),
            );
            let Value::HandleObject(label_handle) = selected_label.value() else {
                panic!("expected exact typed Label");
            };
            let label_target = label_handle.target;
            let create_grid = |menu: &Value| {
                let args = [
                    app.value().clone(),
                    Value::from("ContextMenu"),
                    menu.clone(),
                ];
                futures::executor::block_on(super::super::app_control::create_grid_layout(
                    &runtime,
                    FunctionArgumentView::from_slice(&args),
                ))
            };
            let before = select(app.value());
            assert!(create_grid(context.value()).is_err());
            assert!(
                before.ensure_current().is_ok(),
                "a foreign menu must not publish a Grid"
            );
            let selected_grid = create_grid(app_open.value()).unwrap();
            let Value::HandleObject(grid_handle) = selected_grid.value() else {
                panic!("expected exact typed GridLayout");
            };
            let grid_target = grid_handle.target;
            let label_calls = Arc::new(AtomicU64::new(0));
            let label_observed = Arc::clone(&label_calls);
            let grid_calls = Arc::new(AtomicU64::new(0));
            let grid_observed = Arc::clone(&grid_calls);
            let point = runmat_value::ContextInteractionCoordinates {
                location: [17., 24.],
                screen_location: [195., 360.],
                table: None,
            };
            let calls = Arc::new(AtomicU64::new(0));
            let observed = Arc::clone(&calls);
            let invoke = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
                move |function, args, outputs| {
                    let Value::HandleObject(source) = &args[0] else {
                        panic!("callback changed its exact selected Menu into a number");
                    };
                    assert_eq!(
                        source.target,
                        match function {
                            29_503 => expected_opening_target,
                            29_504 | 29_506 | 29_507 => expected_app_opening_target,
                            29_505 => expected_app_item_target,
                            _ => expected_target,
                        }
                    );
                    if matches!(function, 29_506 | 29_507) {
                        let Value::Object(event) = &args[1] else {
                            panic!("expected a typed component context opening event");
                        };
                        assert_eq!(
                            event.class_name().display_name(),
                            "matlab.ui.eventdata.ContextMenuOpeningData"
                        );
                        assert_eq!(event.property("Source"), Some(&args[0]));
                        assert_eq!(
                            event.property("EventName"),
                            Some(&Value::CharArray(runmat_value::CharArray::new_row(
                                "ContextMenuOpening"
                            )))
                        );
                        let Some(Value::HandleObject(target)) = event.property("ContextObject")
                        else {
                            panic!("context event should carry the real component");
                        };
                        assert_eq!(
                            target.target,
                            if function == 29_506 {
                                label_target
                            } else {
                                grid_target
                            }
                        );
                        let Some(Value::Struct(location)) =
                            event.property("InteractionInformation")
                        else {
                            panic!("context event should carry measured interaction");
                        };
                        for (field, value) in [
                            ("Location", point.location),
                            ("ScreenLocation", point.screen_location),
                        ] {
                            assert_eq!(
                                location.fields.get(field),
                                Some(&Value::Tensor(
                                    Tensor::new(value.to_vec(), vec![1, 2]).unwrap()
                                ))
                            );
                        }
                        assert_eq!(location.fields.len(), 2);
                        assert_eq!(outputs, 0);
                        if function == 29_506 {
                            assert_eq!(&args[2..], [Value::Num(11.)]);
                            label_observed.fetch_add(1, Ordering::SeqCst);
                        } else {
                            assert_eq!(args.len(), 2);
                            grid_observed.fetch_add(1, Ordering::SeqCst);
                        }
                        return Box::pin(async {
                            Ok(crate::execution::RootedValueSequence::empty())
                        });
                    }
                    // An ordinary menu selection gets R2026a ActionData
                    // (Source, EventName 'MenuSelected'), never context
                    // interaction data.
                    let Value::Object(event) = &args[1] else {
                        panic!("menu selection passes an ActionData event");
                    };
                    assert_eq!(
                        event.class_name().display_name(),
                        "matlab.ui.eventdata.ActionData"
                    );
                    assert_eq!(event.property("Source"), Some(&args[0]));
                    // A ContextMenuOpeningFcn run without an interaction
                    // target gets EventName 'ContextMenuOpening'.
                    let event_name = ["MenuSelected", "ContextMenuOpening"]
                        .map(|name| Value::CharArray(runmat_value::CharArray::new_row(name)));
                    assert!(event
                        .property("EventName")
                        .is_some_and(|name| event_name.contains(name)));
                    assert!(event.property("InteractionInformation").is_none());
                    assert_eq!(outputs, 0);
                    match function {
                        29_501 | 29_503 | 29_504 | 29_505 => assert_eq!(args.len(), 2),
                        29_502 => assert_eq!(&args[2..], [Value::Num(7.), Value::from("extra")]),
                        _ => panic!("wrong menu callback target"),
                    }
                    observed.fetch_add(1, Ordering::SeqCst);
                    Box::pin(async { Ok(crate::execution::RootedValueSequence::empty()) })
                },
            )))
            .unwrap();
            // Retained callbacks may run while the registering call is parked.
            // Give this fixture a session entrypoint, not just a call overlay.
            let session_invoker = crate::user_functions::current_semantic_function_invoker()
                .expect("selected fixture invoker");
            drop(invoke);
            runtime.state().call.borrow_mut().semantic_invoker = Some(session_invoker);
            // Registration captures the session invoker. The fixture needs
            // the constructed item's identity before it can install that invoker.
            set_on_select(
                &runtime,
                &select(app_item.value()),
                &Value::FunctionHandle("menu_fixture_ui_axes_select".into()),
            )
            .unwrap();
            let handle = Value::FunctionHandle("menu_fixture_handle".into());
            let cell = Value::Cell(
                runmat_value::CellArray::new(
                    vec![
                        Value::FunctionHandle("menu_fixture_cell".into()),
                        Value::Num(7.),
                        Value::from("extra"),
                    ],
                    1,
                    3,
                )
                .unwrap(),
            );
            let replaced_by_handle = ingress.request_menu_fixture(event, payload).unwrap();
            for (index, action) in [&handle, &cell].into_iter().enumerate() {
                set_on_select(&runtime, &bar_selection(), action).unwrap();
                assert_eq!(
                    calls.load(Ordering::SeqCst),
                    index as u64,
                    "assignment never invokes the handle"
                );
                let (ingress, payload) = project();
                let ticket = ingress.request_menu_fixture(event, payload).unwrap();
                futures::executor::block_on(queue.process()).unwrap();
                assert_eq!(
                    futures::executor::block_on(ticket),
                    Ok(GraphicsCallbackResult::Completed)
                );
                assert_eq!(calls.load(Ordering::SeqCst), (index + 1) as u64);
            }
            assert_eq!(
                futures::executor::block_on(replaced_by_handle),
                Err(GraphicsCallbackHostFailure::Retired)
            );
            set_menu(
                bar_sibling.value(),
                &[Value::from("Parent"), context.value().clone()],
            )
            .unwrap();
            let (ingress, payload) = app_menu::capture_context_selection(
                &runtime,
                &current_figure(),
                context_selection.receiver(),
                bar_selection().receiver(),
            )
            .unwrap();
            let ticket = ingress.request_menu_fixture(event, payload).unwrap();
            futures::executor::block_on(queue.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(ticket),
                Ok(GraphicsCallbackResult::Completed)
            );
            assert_eq!(calls.load(Ordering::SeqCst), 3);
            set_menu(
                bar_sibling.value(),
                &[Value::from("Parent"), menu.value().clone()],
            )
            .unwrap();
            let context_callback = || {
                app_menu::capture_context_selection(
                    &runtime,
                    &current_figure(),
                    context_selection.receiver(),
                    &nested_receiver,
                )
                .unwrap()
            };
            set_on_select(
                &runtime,
                &select(nested.value()),
                &Value::from("context_leaf"),
            )
            .unwrap();
            assert!(
                app_menu::capture_context_selection(
                    &runtime,
                    &current_figure(),
                    context_selection.receiver(),
                    child_selection.receiver(),
                )
                .is_err(),
                "a branch cannot masquerade as a leaf selection"
            );
            set_on_select(
                &runtime,
                &select(child.value()),
                &Value::from("context_branch"),
            )
            .unwrap();
            assert!(
                app_menu::capture_context_item(
                    &runtime,
                    &current_figure(),
                    context_selection.receiver(),
                    &nested_receiver,
                    true,
                )
                .is_err(),
                "a leaf cannot masquerade as a presented branch"
            );
            let (branch_ingress, branch_payload) = app_menu::capture_context_item(
                &runtime,
                &current_figure(),
                context_selection.receiver(),
                child_selection.receiver(),
                true,
            )
            .unwrap();
            let branch = branch_ingress
                .request_menu_fixture(event, branch_payload)
                .unwrap();
            futures::executor::block_on(queue.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(branch),
                Ok(GraphicsCallbackResult::Completed)
            );
            assert_eq!(
                commands.borrow_mut().pop().as_deref(),
                Some("context_branch")
            );
            let (ingress, payload) = context_callback();
            assert!(ingress.request_bound(event, payload.clone()).is_err());
            let leaf = ingress
                .request_menu_fixture(event, payload.clone())
                .unwrap();
            futures::executor::block_on(queue.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(leaf),
                Ok(GraphicsCallbackResult::Completed)
            );
            let stale_attachment = ingress.request_menu_fixture(event, payload).unwrap();
            attach(&numeric, None).unwrap();
            attach(&numeric, Some(context.value())).unwrap();
            futures::executor::block_on(queue.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(stale_attachment),
                Err(GraphicsCallbackHostFailure::Retired)
            );
            set_on_select(
                &runtime,
                &select(nested.value()),
                &Value::from("context_error"),
            )
            .unwrap();
            let (ingress, payload) = context_callback();
            let failed = ingress.request_menu_fixture(event, payload).unwrap();
            let error = futures::executor::block_on(queue.process()).unwrap_err();
            assert_eq!(
                error.identifier(),
                Some("RunMat:graphics:FixtureContextError")
            );
            assert_eq!(
                futures::executor::block_on(failed),
                Err(GraphicsCallbackHostFailure::CallbackFailed)
            );
            assert!(set_on_opening(&select(nested.value()), &command).is_err());
            let opening_handle = Value::FunctionHandle("menu_fixture_open".into());
            set_on_opening(&select(app_open.value()), &app_opening).unwrap();
            set_on_opening(&select(context.value()), &opening_handle).unwrap();
            let opening = GraphicsCallbackHostEvent {
                kind: GraphicsCallbackKind::ContextMenuOpening,
                ..event
            };
            let axes = axes_graphics_receiver(figure, 0).unwrap().unwrap();
            // In MATLAB mode gca takes no Figure argument. Select the existing
            // leased Figure under the fixture runtime before asking for gca.
            let focus = GraphicsPropertySelection::capture(figure_receiver.clone()).unwrap();
            let authority = PropertyMutationTarget::selected(focus).with_runtime(Some(&runtime));
            select_current_figure_if_exists_for_property(&authority, figure).unwrap();
            let axes_alias = futures::executor::block_on(
                crate::call_builtin_async_with_outputs_in_context(&runtime, "gca", &[], 1),
            )
            .unwrap();
            let Value::Num(axis_number) = axes_alias.value() else {
                panic!("ordinary gca must retain its published numeric alias");
            };
            assert!(axes_receiver_for_alias(*axis_number as u64)
                .unwrap()
                .shares_lease(&axes));
            let axes_value = graphics_receiver_object(axes.clone()).unwrap().unwrap();
            let set_axis_as = |owner: &RuntimeContext, property: &'static str, value: Value| {
                futures::executor::block_on(
                    crate::call_builtin_sequence_async_with_outputs_in_context(
                        owner,
                        "set",
                        &[axes_alias.value().clone(), Value::from(property), value],
                        0,
                    ),
                )
            };
            let set_axis = |property, value| set_axis_as(&runtime, property, value);
            let read_graphics = |owner: &RuntimeContext, value: &Value, property| {
                futures::executor::block_on(crate::call_builtin_async_with_outputs_in_context(
                    owner,
                    "get",
                    &[value.clone(), Value::from(property)],
                    1,
                ))
                .map(|result| result.value().clone())
            };
            let read_axes =
                |property| read_graphics(&runtime, axes_alias.value(), property).unwrap();
            assert!(
                matches!(read_axes("ContextMenu"), Value::ObjectArray(array) if array.is_empty())
            );
            let scene_before_refusal = select(&axes_value).scene_lease().clone();
            assert!(set_axis_as(&foreign, "ContextMenu", context.value().clone()).is_err());
            assert!(read_graphics(&foreign, axes_alias.value(), "ContextMenu").is_err());
            assert!(set_axis("ContextMenu", app_open.value().clone()).is_err());
            assert!(scene_before_refusal.shares_lease(select(&axes_value).scene_lease()));
            set_axis("ContextMenu", context.value().clone()).unwrap();
            assert_eq!(
                read_graphics(&runtime, &axes_value, "ContextMenu").unwrap(),
                *context.value()
            );
            let empty = Tensor::new(Vec::new(), vec![0, 0]).unwrap();
            set_axis("ContextMenu", Value::Tensor(empty)).unwrap();
            assert!(
                matches!(read_axes("UIContextMenu"), Value::ObjectArray(array) if array.is_empty())
            );
            set_axis("UIContextMenu", context.value().clone()).unwrap();
            let classic_children = futures::executor::block_on(
                crate::call_builtin_sequence_async_with_outputs_in_context(
                    &runtime,
                    "get",
                    &[numeric.clone(), Value::from("Children")],
                    1,
                ),
            )
            .unwrap();
            let [Value::ObjectArray(ordinary_children)] = classic_children.value().as_slice()
            else {
                panic!("an ordinary Figure can mix menu and axes handles");
            };
            assert!(ordinary_children.data().contains(context.value()));
            assert!(ordinary_children.data().contains(menu.value()));
            assert!(ordinary_children
                .data()
                .iter()
                .any(|child| select(child).receiver().shares_lease(&axes)));
            let recipient = || {
                app_menu::axes_context_recipient(registry().figures.get(&figure).unwrap(), 0)
                    .unwrap()
            };
            assert!(
                recipient().shares_lease(&axes),
                "the R2026a default captures the Axes itself"
            );
            assert_eq!(
                read_axes("PickableParts"),
                Value::CharArray(runmat_value::CharArray::new_row("all"))
            );
            assert_eq!(read_axes("ContextMenu"), context.value().clone());
            assert_eq!(read_axes("UIContextMenu"), context.value().clone());
            let (stale_ingress, stale_payload) = app_menu::capture_context_opening(
                &runtime,
                &select(&axes_value),
                context_selection.receiver(),
            )
            .unwrap();
            let stale_axis = stale_ingress
                .request_menu_fixture(opening, stale_payload)
                .unwrap();
            set_axis("HitTest", Value::from("off")).unwrap();
            assert_eq!(read_axes("HitTest"), Value::Bool(false));
            assert!(recipient().shares_lease(&figure_receiver));
            assert!(app_menu::capture_context_opening(
                &runtime,
                &select(&axes_value),
                context_selection.receiver(),
            )
            .is_err());
            futures::executor::block_on(queue.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(stale_axis),
                Err(GraphicsCallbackHostFailure::Retired)
            );
            set_axis("HitTest", Value::Bool(true)).unwrap();
            set_axis("PickableParts", Value::from("none")).unwrap();
            assert!(recipient().shares_lease(&figure_receiver));
            set_axis("PickableParts", Value::from("visible")).unwrap();
            let mut style = clone_figure(figure)
                .unwrap()
                .axes_metadata(0)
                .unwrap()
                .axes_style
                .clone();
            style.visible = false;
            set_axes_style_for_axes(figure, 0, style.clone()).unwrap();
            assert!(recipient().shares_lease(&figure_receiver));
            set_axis("PickableParts", Value::from("all")).unwrap();
            assert!(recipient().shares_lease(&axes));
            style.visible = true;
            set_axes_style_for_axes(figure, 0, style).unwrap();
            let (ingress, payload) = app_menu::capture_context_opening(
                &runtime,
                &select(&axes_value),
                context_selection.receiver(),
            )
            .unwrap();
            let ticket = ingress.request_menu_fixture(opening, payload).unwrap();
            futures::executor::block_on(queue.process()).unwrap();
            assert!(matches!(
                futures::executor::block_on(ticket),
                Ok(GraphicsCallbackResult::ContextMenuOpened(_))
            ));
            assert_eq!(calls.load(Ordering::SeqCst), 4);
            {
                use runmat_plot::core::{
                    FigureSeriesPrimitive, FigureSeriesPrimitiveKind::LineStroke,
                };
                let indices = {
                    let mut guard = registry();
                    let state = get_state_mut(&mut guard, figure);
                    [0., 1.].map(|offset| {
                        state.figure.add_line_plot_on_axes(
                            runmat_plot::plots::LinePlot::new(
                                vec![0., 1.],
                                vec![offset, offset + 1.],
                            )
                            .unwrap(),
                            0,
                        )
                    })
                };
                let line = indices.map(|index| {
                    let id = register_line_handle(figure, 0, index) as u64;
                    let receiver = plot_child_graphics_receiver(id).unwrap().unwrap();
                    (
                        graphics_receiver_object(receiver.clone()).unwrap().unwrap(),
                        receiver,
                    )
                });
                let properties = |slot: usize, property, value| {
                    futures::executor::block_on(
                        super::super::super::properties::set_receiver_properties_with_runtime(
                            Some(&runtime),
                            &line[slot].0,
                            FunctionArgumentView::from_slice(&[Value::from(property), value]),
                            "set",
                        ),
                    )
                };
                properties(0, "ContextMenu", context.value().clone()).unwrap();
                assert_eq!(
                    read_graphics(&runtime, &line[0].0, "ContextMenu").unwrap(),
                    context.value().clone()
                );
                let ordered = [indices[1], indices[0]].map(|plot_index| FigureSeriesPrimitive {
                    plot_index,
                    kind: LineStroke,
                });
                let hit = |drawn: &[FigureSeriesPrimitive]| {
                    let guard = registry();
                    app_menu::line_context_recipient(
                        &guard.plot_children,
                        guard.figures.get(&figure).unwrap(),
                        0,
                        drawn,
                    )
                };
                assert!(hit(&ordered).unwrap().shares_lease(&line[1].1));
                properties(1, "PickableParts", Value::from("none")).unwrap();
                assert!(hit(&ordered).unwrap().shares_lease(&line[0].1));
                properties(0, "HitTest", Value::Bool(false)).unwrap();
                assert!(
                    hit(&ordered).unwrap().shares_lease(&axes),
                    "HitTest goes to the ancestor"
                );
                properties(0, "HitTest", Value::Bool(true)).unwrap();
                properties(1, "PickableParts", Value::from("all")).unwrap();
                assert!(
                    hit(&ordered).is_none(),
                    "unpainted geometry cannot produce a color receipt"
                );
                properties(1, "PickableParts", Value::from("visible")).unwrap();
                assert!(
                    hit(&[]).unwrap().shares_lease(&axes),
                    "submitted miss may use the Axes"
                );
                assert!(hit(&[FigureSeriesPrimitive {
                    plot_index: usize::MAX,
                    kind: LineStroke
                }])
                .is_none());
            }
            *opening_context.borrow_mut() = Some(context_selection.receiver().clone());
            let opening_command = Value::from("context_opening");
            set_menu(
                context.value(),
                &[Value::from("Callback"), opening_command.clone()],
            )
            .unwrap();
            assert_eq!(
                get(&select(context.value()), "ContextMenuOpeningFcn").unwrap(),
                opening_command
            );
            let target = current_figure();
            let (ingress, payload) =
                app_menu::capture_context_opening(&runtime, &target, context_selection.receiver())
                    .unwrap();
            assert!(ingress.request_bound(opening, payload.clone()).is_err());
            assert!(!commands
                .borrow()
                .iter()
                .any(|command| command == "context_opening"));
            let ticket = ingress.request_menu_fixture(opening, payload).unwrap();
            futures::executor::block_on(queue.process()).unwrap();
            let GraphicsCallbackResult::ContextMenuOpened(scene) =
                futures::executor::block_on(ticket).unwrap()
            else {
                panic!("expected the actual opening command successor");
            };
            assert!(!target.scene_lease().shares_lease(&scene));
            assert!(current_figure().scene_lease().shares_lease(&scene));
            assert!(app_menu::project_context(&runtime, &current_figure())
                .unwrap()
                .unwrap()
                .rows()
                .iter()
                .any(|row| row.text == "Added during opening"));
            let (ingress, payload) = project();
            let cleared = ingress.request_menu_fixture(event, payload).unwrap();
            let empty_callback = Value::CharArray(runmat_value::CharArray::new_row(""));
            set_on_select(&runtime, &bar_selection(), &empty_callback).unwrap();
            assert!(snapshot()
                .figure
                .app_menu_bar()
                .unwrap()
                .active_accelerator('å')
                .is_none());
            assert_eq!(
                get(&bar_selection(), "MenuSelectedFcn").unwrap(),
                empty_callback
            );
            assert!(app_menu::capture_bar_selection(&runtime, &bar_selection())
                .unwrap()
                .is_none());
            futures::executor::block_on(queue.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(cleared),
                Err(GraphicsCallbackHostFailure::Retired)
            );
            set_on_select(&runtime, &bar_selection(), &replacement_command).unwrap();
            let before_context = snapshot();
            let attached = app_menu::project_context(&runtime, &current_figure())
                .unwrap()
                .unwrap();
            let delete_context = |selected: &RuntimeContext| {
                futures::executor::block_on(
                    crate::call_builtin_sequence_async_with_outputs_in_context(
                        selected,
                        "delete",
                        std::slice::from_ref(context.value()),
                        0,
                    ),
                )
            };
            assert!(delete_context(&foreign).is_err());
            assert!(attached.is_current(&runtime));
            host.refuse_scene_updates(true);
            assert!(delete(&select(context.value())).is_err());
            assert!(attached.is_current(&runtime));
            assert!(graphics_receiver_valid(context_selection.receiver()));
            host.refuse_scene_updates(false);
            delete(&select(context.value())).unwrap();
            assert!(delete_context(&runtime).is_err());
            assert!(
                matches!(read_axes("ContextMenu"), Value::ObjectArray(array) if array.is_empty())
            );
            let after_context = snapshot();
            assert!(!after_context
                .scene_lease
                .shares_lease(&before_context.scene_lease));
            assert!(after_context
                .figure
                .app_menu_bar()
                .unwrap()
                .revision()
                .shares_lease(before_context.figure.app_menu_bar().unwrap().revision()));
            assert!(!attached.is_current(&runtime));
            assert!(app_menu::selected_context(&runtime, &current_figure())
                .unwrap()
                .is_none());
            assert!(!graphics_receiver_valid(child_selection.receiver()));
            assert!(!graphics_receiver_valid(&nested_receiver));
            let successor = create(&runtime, Role::Context, &[numeric]).unwrap();
            let successor = select(successor.value());
            assert_eq!(
                successor.receiver().kind(),
                context_selection.receiver().kind()
            );
            assert!(!successor
                .receiver()
                .shares_lease(context_selection.receiver()));
            assert!(!graphics_receiver_valid(context_selection.receiver()));
            let (ingress, payload) = project();
            let stale_tree = ingress.request_menu_fixture(event, payload).unwrap();
            delete(&select(bar_child.value())).unwrap();
            let next_bar = snapshot();
            assert!(!next_bar
                .scene_lease
                .shares_lease(&after_context.scene_lease));
            let next = next_bar.figure.app_menu_bar().unwrap();
            assert!(!next.revision().shares_lease(projected.revision()));
            assert_eq!(next.items().len(), 2);
            assert_eq!(next.items()[1].text, "Inspect");
            assert!(graphics_receiver_valid(
                select(bar_sibling.value()).receiver()
            ));
            futures::executor::block_on(queue.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(stale_tree),
                Err(GraphicsCallbackHostFailure::Retired)
            );
            let (ingress, payload) = project();
            let closing = ingress.request_menu_fixture(event, payload).unwrap();
            close_figure(Some(figure)).unwrap();
            assert!(read_graphics(&runtime, axes_alias.value(), "ContextMenu").is_err());
            assert!(set_axis("ContextMenu", app_open.value().clone()).is_err());
            futures::executor::block_on(queue.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(closing),
                Err(GraphicsCallbackHostFailure::Retired)
            );
            assert_eq!(
                commands.borrow().as_slice(),
                ["menu_replacement", "context_leaf", "context_opening"]
            );
            assert_eq!(calls.load(Ordering::SeqCst), 4);
            assert!(!graphics_receiver_valid(successor.receiver()));
            assert!(graphics_receiver_valid(
                select(app_context.value()).receiver()
            ));

            attach(app.value(), Some(app_open.value())).unwrap();
            assert!(
                app_menu::capture_context_opening(
                    &runtime,
                    &select(app.value()),
                    select(app_open.value()).receiver(),
                )
                .is_err(),
                "an unproved UI interaction cannot take the ordinary event path"
            );
            let ui_axes =
                futures::executor::block_on(crate::builtins::plotting::uiaxes::uiaxes_builtin(
                    Some(runtime.clone()),
                    BuiltinArguments::from_borrowed(
                        std::slice::from_ref(app.value()),
                        Some(&runtime),
                    )
                    .unwrap(),
                ))
                .unwrap();
            attach(ui_axes.value(), Some(app_open.value())).unwrap();
            let app_axes = select(ui_axes.value());
            let (ingress, payload) = app_menu::capture_context_opening(
                &runtime,
                &app_axes,
                select(app_open.value()).receiver(),
            )
            .unwrap();
            let ticket = ingress
                .request_menu_fixture(
                    GraphicsCallbackHostEvent {
                        figure: app_axes.scene_lease().figure(),
                        ..opening
                    },
                    payload,
                )
                .unwrap();
            futures::executor::block_on(queue.process()).unwrap();
            assert!(matches!(
                futures::executor::block_on(ticket),
                Ok(GraphicsCallbackResult::ContextMenuOpened(_))
            ));
            let app_axes = select(ui_axes.value());
            let (ingress, payload) = app_menu::capture_context_selection(
                &runtime,
                &app_axes,
                select(app_open.value()).receiver(),
                select(app_item.value()).receiver(),
            )
            .unwrap();
            let ticket = ingress
                .request_menu_fixture(
                    GraphicsCallbackHostEvent {
                        figure: app_axes.scene_lease().figure(),
                        ..event
                    },
                    payload,
                )
                .unwrap();
            futures::executor::block_on(queue.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(ticket),
                Ok(GraphicsCallbackResult::Completed)
            );
            assert_eq!(
                calls.load(Ordering::SeqCst),
                6,
                "UIAxes opening and selection use ordinary empty events"
            );

            let label_cell = Value::Cell(
                runmat_value::CellArray::new(
                    vec![
                        Value::FunctionHandle("menu_fixture_label_open".into()),
                        Value::Num(11.),
                    ],
                    1,
                    2,
                )
                .unwrap(),
            );
            set_on_opening(&select(app_open.value()), &label_cell).unwrap();
            let label = select(selected_label.value());
            let label_context = select(app_open.value());
            assert_eq!(
                app_menu::selected_context(&runtime, &label).unwrap(),
                Some(label_context.receiver().clone())
            );
            assert!(
                app_menu::capture_context_opening(&runtime, &label, label_context.receiver())
                    .is_err(),
                "unmeasured screen data must not select a typed Label callback",
            );
            let (ingress, payload) = app_menu::capture_context_opening_at(
                &runtime,
                &label,
                label_context.receiver(),
                Some(point),
            )
            .unwrap();
            let ticket = ingress
                .request_menu_fixture(
                    GraphicsCallbackHostEvent {
                        figure: label.scene_lease().figure(),
                        ..opening
                    },
                    payload,
                )
                .unwrap();
            futures::executor::block_on(queue.process()).unwrap();
            assert!(matches!(
                futures::executor::block_on(ticket),
                Ok(GraphicsCallbackResult::ContextMenuOpened(_)),
            ));
            assert_eq!(label_calls.load(Ordering::SeqCst), 1);
            let label = select(selected_label.value());
            let (ingress, payload) = app_menu::capture_context_opening_at(
                &runtime,
                &label,
                select(app_open.value()).receiver(),
                Some(point),
            )
            .unwrap();
            let stale = ingress
                .request_menu_fixture(
                    GraphicsCallbackHostEvent {
                        figure: label.scene_lease().figure(),
                        ..opening
                    },
                    payload,
                )
                .unwrap();
            attach(selected_label.value(), None).unwrap();
            futures::executor::block_on(queue.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(stale),
                Err(GraphicsCallbackHostFailure::Retired)
            );
            assert_eq!(label_calls.load(Ordering::SeqCst), 1);

            set_on_opening(
                &select(app_open.value()),
                &Value::FunctionHandle("menu_fixture_grid_open".into()),
            )
            .unwrap();
            attach(app.value(), None).unwrap();
            attach(ui_axes.value(), None).unwrap();
            let grid = select(selected_grid.value());
            let grid_context = select(app_open.value());
            assert_eq!(
                app_menu::selected_context(&runtime, &grid).unwrap(),
                Some(grid_context.receiver().clone()),
            );
            assert!(app_menu::needs_selected_context_input(
                grid.figure_receiver(),
                grid.scene_lease()
            ));
            assert!(
                app_menu::capture_context_opening(&runtime, &grid, grid_context.receiver())
                    .is_err()
            );
            let (ingress, payload) = app_menu::capture_context_opening_at(
                &runtime,
                &grid,
                grid_context.receiver(),
                Some(point),
            )
            .unwrap();
            let ticket = ingress
                .request_menu_fixture(
                    GraphicsCallbackHostEvent {
                        figure: grid.scene_lease().figure(),
                        ..opening
                    },
                    payload,
                )
                .unwrap();
            futures::executor::block_on(queue.process()).unwrap();
            assert!(matches!(
                futures::executor::block_on(ticket),
                Ok(GraphicsCallbackResult::ContextMenuOpened(_)),
            ));
            assert_eq!(grid_calls.load(Ordering::SeqCst), 1);
            attach(selected_grid.value(), None).unwrap();
            let grid = select(selected_grid.value());
            assert!(!app_menu::needs_selected_context_input(
                grid.figure_receiver(),
                grid.scene_lease()
            ));

            let original = new_figure_handle();
            let destination = new_figure_handle();
            let figure_alias = |handle: FigureHandle| Value::Num(f64::from(handle.as_u32()));
            let original_value = figure_alias(original);
            let destination_value = figure_alias(destination);
            let selected_figure = |handle| {
                GraphicsPropertySelection::capture(
                    figure_graphics_receiver(handle).unwrap().unwrap(),
                )
                .unwrap()
            };
            let moving = create(
                &runtime,
                Role::Context,
                std::slice::from_ref(&original_value),
            )
            .unwrap();
            let moving_leaf = create(
                &runtime,
                Role::Item,
                &[
                    moving.value().clone(),
                    Value::from("MenuSelectedFcn"),
                    Value::from("moved_leaf"),
                ],
            )
            .unwrap();
            let occupied = create(
                &runtime,
                Role::Item,
                &[
                    destination_value.clone(),
                    Value::from("Text"),
                    Value::from("Destination"),
                ],
            )
            .unwrap();
            let occupied_slot = selected_figure(destination)
                .scene_snapshot_entry()
                .unwrap()
                .figure
                .app_menu_bar()
                .unwrap()
                .items()[0]
                .slot;
            let needs_context_input = |figure| {
                let selected = selected_figure(figure);
                app_menu::needs_selected_context_input(selected.receiver(), selected.scene_lease())
            };
            assert!(!needs_context_input(original));
            attach(&original_value, Some(moving.value())).unwrap();
            assert!(needs_context_input(original), "ordinary Figures with only an attached context menu require selected pointer input");
            let old_frame = selected_figure(original);
            assert!(old_frame
                .scene_snapshot_entry()
                .unwrap()
                .figure
                .app_menu_bar()
                .is_none());
            let original_selection = select(moving.value());
            let menu_lease = original_selection.receiver().clone();
            let leaf_lease = select(moving_leaf.value()).receiver().clone();
            let event = |figure: FigureHandle| GraphicsCallbackHostEvent {
                figure: figure.as_u32(),
                kind: GraphicsCallbackKind::MenuSelected,
                position: None,
            };
            let capture = |figure| {
                app_menu::capture_context_selection(
                    &runtime,
                    &selected_figure(figure),
                    &menu_lease,
                    &leaf_lease,
                )
                .unwrap()
            };
            let (original_ingress, original_payload) = capture(original);
            let original_ticket = original_ingress
                .request_menu_fixture(event(original), original_payload.clone())
                .unwrap();
            let move_menu = |parent: &Value| {
                set_menu(
                    moving.value(),
                    &[
                        Value::from("Parent"),
                        parent.clone(),
                        Value::from("Tag"),
                        Value::from("moved"),
                    ],
                )
            };
            let foreign_figure = {
                let _foreign = foreign.enter();
                new_figure_handle()
            };
            assert!(move_menu(&figure_alias(foreign_figure)).is_err());
            close_figure(Some(foreign_figure)).unwrap();
            host.refuse_scene_updates(true);
            assert!(move_menu(&destination_value).is_err());
            assert_eq!(select(moving.value()).figure_handle(), original);
            assert_eq!(
                app_menu::selected_context(&runtime, &selected_figure(original))
                    .unwrap()
                    .as_ref(),
                Some(&menu_lease)
            );
            assert_eq!(
                get(&select(moving.value()), "Tag").unwrap(),
                Value::CharArray(runmat_value::CharArray::new_row(""))
            );
            host.refuse_scene_updates(false);
            move_menu(&destination_value).unwrap();
            assert!(!needs_context_input(original));
            assert!(!app_menu::needs_selected_context_input(
                old_frame.receiver(),
                old_frame.scene_lease()
            ));
            assert!(original_selection.ensure_current().is_err());
            let moved_menu = select(moving.value());
            assert!(moved_menu.receiver().shares_lease(&menu_lease));
            assert_eq!(moved_menu.figure_handle(), destination);
            assert!(select(moving_leaf.value())
                .receiver()
                .shares_lease(&leaf_lease));
            assert_eq!(
                get(&select(moving_leaf.value()), "Parent").unwrap(),
                moving.value().clone()
            );
            assert_eq!(
                get(&moved_menu, "Tag").unwrap(),
                Value::CharArray(runmat_value::CharArray::new_row("moved"))
            );
            let parent = get(&moved_menu, "Parent").unwrap();
            assert!(select(&parent)
                .receiver()
                .shares_lease(selected_figure(destination).receiver()));
            assert!(
                app_menu::selected_context(&runtime, &selected_figure(original))
                    .unwrap()
                    .is_none()
            );
            assert!(
                app_menu::selected_context(&runtime, &selected_figure(destination))
                    .unwrap()
                    .is_none()
            );
            assert!(original_ingress
                .request_menu_fixture(event(original), original_payload.clone())
                .is_err());

            attach(&destination_value, Some(moving.value())).unwrap();
            let target = selected_figure(destination);
            let popup = app_menu::project_context(&runtime, &target)
                .unwrap()
                .unwrap();
            assert_ne!(
                popup.rows()[0].slot,
                occupied_slot,
                "paint slots are local to the destination tree"
            );
            assert!(app_menu::matches_paint_slot(
                target.receiver(),
                target.scene_lease(),
                &leaf_lease,
                popup.rows()[0].slot
            ));
            assert!(graphics_receiver_valid(select(occupied.value()).receiver()));
            let (dest_ingress, dest_payload) = capture(destination);
            let fresh = dest_ingress
                .request_menu_fixture(event(destination), dest_payload)
                .unwrap();
            futures::executor::block_on(queue.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(original_ticket),
                Err(GraphicsCallbackHostFailure::Retired)
            );
            assert_eq!(
                futures::executor::block_on(fresh),
                Ok(GraphicsCallbackResult::Completed)
            );
            assert_eq!(
                commands.borrow().last().map(String::as_str),
                Some("moved_leaf")
            );

            move_menu(&original_value).unwrap();
            attach(&original_value, Some(moving.value())).unwrap();
            let old_again = original_ingress
                .request_menu_fixture(event(original), original_payload)
                .unwrap();
            futures::executor::block_on(queue.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(old_again),
                Err(GraphicsCallbackHostFailure::Retired),
                "a round-trip move must not revive the original input scene"
            );
            let ranked_move = create(
                &runtime,
                Role::Item,
                &[
                    original_value.clone(),
                    Value::from("Text"),
                    Value::from("Moves to first"),
                ],
            )
            .unwrap();
            let before_move = select(ranked_move.value()).receiver().clone();
            host.refuse_scene_updates(true);
            assert!(set_menu(
                ranked_move.value(),
                &[
                    Value::from("Parent"),
                    destination_value.clone(),
                    Value::from("Position"),
                    Value::Num(1.),
                ]
            )
            .is_err());
            assert_eq!(select(ranked_move.value()).figure_handle(), original);
            host.refuse_scene_updates(false);
            set_menu(
                ranked_move.value(),
                &[
                    Value::from("Parent"),
                    destination_value.clone(),
                    Value::from("Position"),
                    Value::Num(1.),
                ],
            )
            .unwrap();
            let selected = select(ranked_move.value());
            assert!(selected.receiver().shares_lease(&before_move));
            assert_eq!(selected.figure_handle(), destination);
            assert_eq!(get(&selected, "Position").unwrap(), Value::Num(1.));
            assert_eq!(
                get(&select(occupied.value()), "Position").unwrap(),
                Value::Num(2.)
            );
            let scene = selected.scene_snapshot_entry().unwrap();
            let rows = scene.figure.app_menu_bar().unwrap().items();
            assert_eq!(rows[0].text, "Moves to first");
            assert_eq!(rows[1].text, "Destination");
            close_figure(Some(destination)).unwrap();
            assert!(graphics_receiver_valid(&menu_lease));
            assert!(graphics_receiver_valid(&leaf_lease));
            close_figure(Some(original)).unwrap();
            assert!(menu_lease.menu_figure().is_none());
            assert!(leaf_lease.menu_figure().is_none());

            let lifecycle = create(
                &runtime,
                Role::Item,
                &[
                    app.value().clone(),
                    Value::from("Text"),
                    Value::from("Lifecycle"),
                    Value::from("Tag"),
                    Value::from("initialized"),
                    Value::from("CreateFcn"),
                    Value::from("lifecycle_create"),
                    Value::from("DeleteFcn"),
                    Value::from("lifecycle_delete"),
                ],
            )
            .unwrap();
            let lifecycle_selection = select(lifecycle.value());
            assert_eq!(
                commands.borrow().last().map(String::as_str),
                Some("lifecycle_create")
            );
            assert_eq!(
                get(&lifecycle_selection, "BeingDeleted").unwrap(),
                Value::Bool(false)
            );
            set_menu(
                lifecycle.value(),
                &[Value::from("CreateFcn"), Value::from("never_repeat_create")],
            )
            .unwrap();
            assert_eq!(
                commands.borrow().last().map(String::as_str),
                Some("lifecycle_create")
            );
            assert_eq!(
                get(&select(lifecycle.value()), "CreateFcn").unwrap(),
                Value::from("never_repeat_create")
            );
            *opening_context.borrow_mut() = Some(lifecycle_selection.receiver().clone());
            host.refuse_scene_updates(true);
            assert!(delete(&select(lifecycle.value())).is_err());
            assert_eq!(
                commands.borrow().last().map(String::as_str),
                Some("lifecycle_create")
            );
            host.refuse_scene_updates(false);
            delete(&select(lifecycle.value())).unwrap();
            assert_eq!(
                commands.borrow().last().map(String::as_str),
                Some("lifecycle_delete")
            );
            assert!(!graphics_receiver_valid(lifecycle_selection.receiver()));

            // Legacy rank, modern enumeration, and deletion protection share
            // the same selected tree. Hidden siblings are still paint siblings.
            let legacy_parent = create(
                &runtime,
                Role::Context,
                &[
                    app.value().clone(),
                    Value::from("Callback"),
                    Value::from("legacy_open"),
                    Value::from("DeleteFcn"),
                    Value::from("lifecycle_legacy_order"),
                ],
            )
            .unwrap();
            let legacy_hidden = create(
                &runtime,
                Role::Item,
                &[
                    legacy_parent.value().clone(),
                    Value::from("Label"),
                    Value::from("Legacy hidden"),
                    Value::from("HandleVisibility"),
                    Value::from("off"),
                ],
            )
            .unwrap();
            let legacy_head = create(
                &runtime,
                Role::Item,
                &[
                    legacy_parent.value().clone(),
                    Value::from("Position"),
                    Value::Num(1.),
                    Value::from("Label"),
                    Value::from("Legacy head"),
                    Value::from("Callback"),
                    Value::from("legacy_select"),
                    Value::from("ContextMenu"),
                    legacy_parent.value().clone(),
                ],
            )
            .unwrap();
            let legacy_tail =
                create(&runtime, Role::Item, &[legacy_parent.value().clone()]).unwrap();
            let rank = |value: &Value| get(&select(value), "Position").unwrap();
            assert_eq!(rank(legacy_head.value()), Value::Num(1.));
            assert_eq!(rank(legacy_hidden.value()), Value::Num(2.));
            assert_eq!(rank(legacy_tail.value()), Value::Num(3.));
            assert_eq!(
                get(&select(legacy_parent.value()), "Children").unwrap(),
                order(&[legacy_tail.value(), legacy_head.value()])
            );
            assert!(set_menu(
                legacy_head.value(),
                &[
                    Value::from("Position"),
                    Value::Num(4.),
                    Value::from("Callback"),
                    Value::from("not_installed"),
                ]
            )
            .is_err());
            assert_eq!(rank(legacy_head.value()), Value::Num(1.));
            assert_eq!(
                get(&select(legacy_head.value()), "MenuSelectedFcn").unwrap(),
                Value::from("legacy_select")
            );
            set_menu(
                legacy_tail.value(),
                &[
                    Value::from("Position"),
                    Value::Int(runmat_value::IntValue::U8(1)),
                    Value::from("Label"),
                    Value::from("Now first"),
                ],
            )
            .unwrap();
            assert_eq!(rank(legacy_tail.value()), Value::Num(1.));
            assert_eq!(rank(legacy_head.value()), Value::Num(2.));
            assert_eq!(rank(legacy_hidden.value()), Value::Num(3.));
            assert_eq!(
                get(&select(legacy_parent.value()), "Children").unwrap(),
                order(&[legacy_head.value(), legacy_tail.value()])
            );
            let get_all = |value: &Value| {
                futures::executor::block_on(
                    crate::call_builtin_sequence_async_with_outputs_in_context(
                        &runtime,
                        "get",
                        std::slice::from_ref(value),
                        1,
                    ),
                )
                .unwrap()
            };
            let listed = get_all(legacy_head.value());
            let [Value::Struct(menu_fields)] = listed.value().as_slice() else {
                panic!("ordinary get(Menu) should return one property struct");
            };
            assert_eq!(
                menu_fields.fields.get("Text"),
                Some(&Value::CharArray(runmat_value::CharArray::new_row(
                    "Legacy head"
                ),))
            );
            assert_eq!(
                menu_fields.fields.get("MenuSelectedFcn"),
                Some(&Value::from("legacy_select"))
            );
            assert!(matches!(menu_fields.fields.get("ContextMenu"),
                Some(Value::ObjectArray(array)) if array.is_empty()));
            for alias in ["Label", "Callback", "Position", "UIContextMenu"] {
                assert!(!menu_fields.field_names().any(|name| name == alias));
            }
            let listed = get_all(legacy_parent.value());
            let [Value::Struct(context_fields)] = listed.value().as_slice() else {
                panic!("ordinary get(ContextMenu) should return one property struct");
            };
            assert_eq!(
                context_fields.fields.get("ContextMenuOpeningFcn"),
                Some(&Value::from("legacy_open"))
            );
            for alias in ["Callback", "Position", "Visible"] {
                assert!(!context_fields.field_names().any(|name| name == alias));
            }
            delete(&select(legacy_tail.value())).unwrap();
            assert_eq!(rank(legacy_head.value()), Value::Num(1.));
            assert_eq!(rank(legacy_hidden.value()), Value::Num(2.));
            // A second discoverable child makes a real reorder attempt during
            // the reserved parent's DeleteFcn, rather than an invalid vector.
            let legacy_last =
                create(&runtime, Role::Item, &[legacy_parent.value().clone()]).unwrap();
            *opening_context.borrow_mut() = Some(select(legacy_parent.value()).receiver().clone());
            delete(&select(legacy_parent.value())).unwrap();
            for removed in [
                legacy_head.value(),
                legacy_hidden.value(),
                legacy_last.value(),
            ] {
                let _scope = runtime.enter();
                assert!(
                    super::super::super::properties::select_graphics_property(removed, "test")
                        .is_err()
                );
            }

            let clear_figure =
                futures::executor::block_on(crate::builtins::plotting::uifigure::uifigure_builtin(
                    Some(runtime.clone()),
                    BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
                ))
                .unwrap();
            let retained_context = create(
                &runtime,
                Role::Context,
                &[
                    clear_figure.value().clone(),
                    Value::from("HandleVisibility"),
                    Value::from("callback"),
                    Value::from("Tag"),
                    Value::from("callback_discoverable"),
                    Value::from("DeleteFcn"),
                    Value::from("lifecycle_delete"),
                ],
            )
            .unwrap();
            let other_callback_context = create(
                &runtime,
                Role::Context,
                &[
                    app.value().clone(),
                    Value::from("HandleVisibility"),
                    Value::from("callback"),
                    Value::from("Tag"),
                    Value::from("callback_discoverable"),
                ],
            )
            .unwrap();
            let retained_child = create(
                &runtime,
                Role::Item,
                &[
                    retained_context.value().clone(),
                    Value::from("HandleVisibility"),
                    Value::from("callback"),
                    Value::from("Tag"),
                    Value::from("callback_child"),
                ],
            )
            .unwrap();
            let retained_menu = create(
                &runtime,
                Role::Item,
                &[
                    clear_figure.value().clone(),
                    Value::from("HandleVisibility"),
                    Value::from("off"),
                    Value::from("Text"),
                    Value::from("Protected bar"),
                    Value::from("Tag"),
                    Value::from("clear_survivor"),
                ],
            )
            .unwrap();
            let visible_menu = create(
                &runtime,
                Role::Item,
                &[
                    clear_figure.value().clone(),
                    Value::from("Text"),
                    Value::from("Visible bar"),
                ],
            )
            .unwrap();
            let hidden_child = create(
                &runtime,
                Role::Item,
                &[
                    visible_menu.value().clone(),
                    Value::from("HandleVisibility"),
                    Value::from("off"),
                    Value::from("DeleteFcn"),
                    Value::from("lifecycle_clear_delete"),
                ],
            )
            .unwrap();
            let visible_context = create(
                &runtime,
                Role::Context,
                &[
                    clear_figure.value().clone(),
                    Value::from("Tag"),
                    Value::from("mixed_find_context"),
                ],
            )
            .unwrap();
            let context_leaf = create(
                &runtime,
                Role::Item,
                &[
                    visible_context.value().clone(),
                    Value::from("Tag"),
                    Value::from("mixed_find_leaf"),
                ],
            )
            .unwrap();
            let mixed_axes =
                futures::executor::block_on(crate::builtins::plotting::uiaxes::uiaxes_builtin(
                    Some(runtime.clone()),
                    BuiltinArguments::from_borrowed(
                        std::slice::from_ref(clear_figure.value()),
                        Some(&runtime),
                    )
                    .unwrap(),
                ))
                .unwrap();
            attach(mixed_axes.value(), Some(visible_context.value())).unwrap();
            attach(clear_figure.value(), Some(retained_context.value())).unwrap();
            let mixed_children = read_graphics(&runtime, clear_figure.value(), "Children").unwrap();
            let Value::ObjectArray(mixed_children) = mixed_children else {
                panic!("three direct children of distinct exact graphics classes");
            };
            assert!(mixed_children
                .class_name()
                .is(runmat_types::standard::GRAPHICS_HANDLE));
            assert_eq!(
                mixed_children.data(),
                &[
                    visible_context.value().clone(),
                    visible_menu.value().clone(),
                    mixed_axes.value().clone(),
                ]
            );
            let find = |args: &[Value]| {
                futures::executor::block_on(
                    crate::call_builtin_sequence_async_with_outputs_in_context(
                        &runtime, "findobj", args, 1,
                    ),
                )
                .unwrap()
                .value()
                .as_slice()[0]
                    .clone()
            };
            let depth_one = find(&[
                clear_figure.value().clone(),
                Value::from("-depth"),
                Value::Num(1.),
            ]);
            let Value::ObjectArray(found) = depth_one else {
                panic!("mixed Figure and its direct children");
            };
            assert_eq!(
                found.data(),
                &[
                    clear_figure.value().clone(),
                    visible_context.value().clone(),
                    visible_menu.value().clone(),
                    mixed_axes.value().clone(),
                ]
            );
            assert_eq!(
                find(&[
                    visible_context.value().clone(),
                    Value::from("Type"),
                    Value::from("uimenu"),
                ]),
                context_leaf.value().clone()
            );
            assert_eq!(
                find(&[
                    Value::from("Type"),
                    Value::from("uicontextmenu"),
                    Value::from("Tag"),
                    Value::from("mixed_find_context"),
                ]),
                visible_context.value().clone(),
                "the real attachment is not a second parent"
            );
            let hidden_find = find(&[retained_context.value().clone()]);
            assert!(matches!(hidden_find, Value::ObjectArray(array) if array.is_empty()));
            assert!(
                matches!(get(&select(retained_context.value()), "Children").unwrap(),
                Value::ObjectArray(array) if array.is_empty())
            );
            assert!(matches!(find(&[
                Value::from("Type"), Value::from("uicontextmenu"), Value::from("Tag"),
                Value::from("callback_discoverable"),
            ]), Value::ObjectArray(array) if array.is_empty()));
            let exact = select(clear_figure.value());
            let kept = [
                retained_context.value(),
                retained_child.value(),
                retained_menu.value(),
            ]
            .map(|value| select(value).receiver().clone());
            let removed = [visible_menu.value(), hidden_child.value()]
                .map(|value| select(value).receiver().clone());
            let clear = |reset: bool| {
                let mut args = vec![clear_figure.value().clone()];
                if reset {
                    args.push(Value::from("reset"));
                }
                futures::executor::block_on(
                    crate::call_builtin_sequence_async_with_outputs_in_context(
                        &runtime, "clf", &args, 1,
                    ),
                )
            };
            *opening_context.borrow_mut() = Some(removed[1].clone());
            let before_clear = commands.borrow().len();
            host.refuse_scene_updates(true);
            assert!(clear(false).is_err());
            assert_eq!(commands.borrow().len(), before_clear);
            assert!(exact.ensure_current().is_ok());
            assert!(removed.iter().all(graphics_receiver_valid));
            host.refuse_scene_updates(false);
            assert_eq!(
                clear(false).unwrap().value().as_slice(),
                &[clear_figure.value().clone()]
            );
            assert_eq!(
                &commands.borrow()[before_clear..],
                ["lifecycle_clear_delete"]
            );
            assert!(kept.iter().all(graphics_receiver_valid));
            assert!(removed
                .iter()
                .all(|receiver| !graphics_receiver_valid(receiver)));
            assert!(graphics_receiver_valid(
                select(other_callback_context.value()).receiver()
            ));
            assert!(matches!(find(&[
                Value::Num(f64::from(exact.figure_handle().as_u32())),
                Value::from("Type"), Value::from("uicontextmenu"),
                Value::from("Tag"), Value::from("callback_discoverable"),
            ]), Value::ObjectArray(array) if array.is_empty()));
            assert!(matches!(find(&[
                Value::from("Type"), Value::from("uimenu"), Value::from("Tag"),
                Value::from("mixed_find_leaf"),
            ]), Value::ObjectArray(array) if array.is_empty()));
            let successor = select(clear_figure.value());
            assert!(successor.receiver().shares_lease(exact.receiver()));
            assert!(exact.ensure_current().is_err());
            assert_eq!(
                app_menu::selected_context(&runtime, &successor)
                    .unwrap()
                    .as_ref(),
                Some(&kept[0])
            );
            let scene = successor.scene_snapshot_entry().unwrap();
            let rows = scene.figure.app_menu_bar().unwrap().items();
            assert_eq!(
                rows.iter().map(|row| row.text.as_str()).collect::<Vec<_>>(),
                ["Edited during clear"]
            );

            *opening_context.borrow_mut() = Some(kept[0].clone());
            let before_reset = commands.borrow().len();
            assert_eq!(
                clear(true).unwrap().value().as_slice(),
                &[clear_figure.value().clone()]
            );
            assert_eq!(&commands.borrow()[before_reset..], ["lifecycle_delete"]);
            assert!(kept
                .iter()
                .all(|receiver| !graphics_receiver_valid(receiver)));
            let successor = select(clear_figure.value());
            assert!(successor.receiver().shares_lease(exact.receiver()));
            assert!(app_menu::selected_context(&runtime, &successor)
                .unwrap()
                .is_none());
            assert!(successor
                .scene_snapshot_entry()
                .unwrap()
                .figure
                .app_menu_bar()
                .is_none());
            close_figure(Some(exact.figure_handle())).unwrap();

            let closes_with_menu = create(
                &runtime,
                Role::Context,
                &[
                    app.value().clone(),
                    Value::from("DeleteFcn"),
                    Value::from("lifecycle_delete"),
                ],
            )
            .unwrap();
            let closing_menu = select(closes_with_menu.value()).receiver().clone();
            let closing_figure = select(app.value()).receiver().clone();
            *opening_context.borrow_mut() = Some(closing_menu.clone());
            let standalone = create_label(&[
                app.value().clone(),
                Value::from("Text"),
                Value::from("Direct lifecycle Label"),
                Value::from("DeleteFcn"),
                Value::from("label_direct_delete"),
            ])
            .unwrap();
            let standalone_receiver = select(standalone.value()).receiver().clone();
            let before_direct = commands.borrow().len();
            assert!(
                futures::executor::block_on(super::super::app_control::try_delete(
                    Some(&runtime),
                    standalone.value(),
                ))
                .unwrap()
            );
            assert_eq!(&commands.borrow()[before_direct..], ["label_direct_delete"]);
            assert!(!graphics_receiver_valid(&standalone_receiver));
            assert!(graphics_receiver_valid(&closing_figure));
            let before_label = commands.borrow().len();
            let closing_label = create_label(&[
                app.value().clone(),
                Value::from("Text"),
                Value::from("Retained lifecycle Label"),
                Value::from("CreateFcn"),
                Value::from("label_create"),
                Value::from("DeleteFcn"),
                Value::from("label_delete"),
            ])
            .unwrap();
            let closing_label = select(closing_label.value()).receiver().clone();
            assert_eq!(&commands.borrow()[before_label..], ["label_create"]);
            let before_close = commands.borrow().len();
            // A call at nargout 0 returns no outputs (call statements run at
            // nargout 0); the status appears only when requested.
            let status = futures::executor::block_on(
                crate::call_builtin_sequence_async_with_outputs_in_context(
                    &runtime,
                    "close",
                    std::slice::from_ref(app.value()),
                    0,
                ),
            )
            .unwrap();
            assert!(status.value().is_empty());
            assert_eq!(
                &commands.borrow()[before_close..],
                ["lifecycle_delete", "label_delete"]
            );
            assert!(!graphics_receiver_valid(&closing_label));
            assert!(!graphics_receiver_valid(&closing_menu));
            assert!(!graphics_receiver_valid(&closing_figure));
            let teardown_figure = new_figure_handle();
            let teardown_menu = create(
                &runtime,
                Role::Context,
                &[
                    Value::Num(f64::from(teardown_figure.as_u32())),
                    Value::from("DeleteFcn"),
                    Value::from("must_not_run_in_raw_teardown"),
                ],
            )
            .unwrap();
            let tear_down_lease = select(teardown_menu.value()).receiver().clone();
            let before_teardown = commands.borrow().len();
            close_figure(Some(teardown_figure)).unwrap();
            assert_eq!(commands.borrow().len(), before_teardown);
            assert!(!graphics_receiver_valid(&tear_down_lease));
            let copied = import_figure(first_bar.figure.as_ref().clone());
            let copy = figure_graphics_receiver(copied).unwrap().unwrap();
            assert!(GraphicsPropertySelection::capture(copy)
                .unwrap()
                .scene_snapshot_entry()
                .unwrap()
                .figure
                .app_menu_bar()
                .is_none());
            close_figure(Some(copied)).unwrap();

            #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
            {
                host.enable_callback_flush();
                let figure = new_figure_handle();
                let parent = create(
                    &runtime,
                    Role::Item,
                    &[
                        Value::Num(f64::from(figure.as_u32())),
                        Value::from("Text"),
                        Value::from("Callback policy"),
                    ],
                )
                .unwrap();
                let item = |command, busy| {
                    create(
                        &runtime,
                        Role::Item,
                        &[
                            parent.value().clone(),
                            Value::from("Text"),
                            Value::from(command),
                            Value::from("MenuSelectedFcn"),
                            Value::from(command),
                            Value::from("BusyAction"),
                            Value::from(busy),
                        ],
                    )
                    .unwrap()
                };
                let running = item("selected_drawnow", "queue");
                let queued = item("queued_after_drawnow", "queue");
                let cancelled = item("busy_action_incoming", "cancel");
                let before = commands.borrow().len();
                set_menu(
                    running.value(),
                    &[Value::from("Interruptible"), Value::Bool(false)],
                )
                .unwrap();
                assert_eq!(
                    get(&select(running.value()), "Interruptible").unwrap(),
                    Value::CharArray(runmat_value::CharArray::new_row("off"))
                );
                assert_eq!(
                    get(&select(cancelled.value()), "BusyAction").unwrap(),
                    Value::CharArray(runmat_value::CharArray::new_row("cancel"))
                );
                let submit = |value: &Value| {
                    let (ingress, payload) =
                        app_menu::capture_bar_selection(&runtime, &select(value))
                            .unwrap()
                            .unwrap();
                    ingress
                        .request_menu_fixture(
                            GraphicsCallbackHostEvent {
                                figure: figure.as_u32(),
                                kind: GraphicsCallbackKind::MenuSelected,
                                position: None,
                            },
                            payload,
                        )
                        .unwrap()
                };

                let tickets = [
                    submit(running.value()),
                    submit(queued.value()),
                    submit(cancelled.value()),
                ];
                futures::executor::block_on(queue.process()).unwrap();
                let results = tickets.map(futures::executor::block_on);
                assert_eq!(
                    results,
                    [
                        Ok(GraphicsCallbackResult::Completed),
                        Ok(GraphicsCallbackResult::Completed),
                        Err(GraphicsCallbackHostFailure::BusyActionCancelled),
                    ]
                );
                assert_eq!(
                    &commands.borrow()[before..],
                    ["drawnow_start", "drawnow_end", "queued_after_drawnow"]
                );

                set_menu(
                    running.value(),
                    &[Value::from("Interruptible"), Value::from("on")],
                )
                .unwrap();
                let before = commands.borrow().len();
                let tickets = [
                    submit(running.value()),
                    submit(queued.value()),
                    submit(cancelled.value()),
                ];
                futures::executor::block_on(queue.process()).unwrap();
                assert_eq!(
                    tickets.map(futures::executor::block_on),
                    [
                        Ok(GraphicsCallbackResult::Completed),
                        Ok(GraphicsCallbackResult::Completed),
                        Ok(GraphicsCallbackResult::Completed),
                    ]
                );
                assert_eq!(
                    &commands.borrow()[before..],
                    [
                        "drawnow_start",
                        "queued_after_drawnow",
                        "busy_action_incoming",
                        "drawnow_end"
                    ]
                );

                set_menu(
                    running.value(),
                    &[
                        Value::from("Interruptible"),
                        Value::from("off"),
                        Value::from("MenuSelectedFcn"),
                        Value::from("selected_drawnow_nocallbacks"),
                    ],
                )
                .unwrap();
                let before = commands.borrow().len();
                let tickets = [submit(running.value()), submit(cancelled.value())];
                futures::executor::block_on(queue.process()).unwrap();
                assert_eq!(
                    tickets.map(futures::executor::block_on),
                    [
                        Ok(GraphicsCallbackResult::Completed),
                        Ok(GraphicsCallbackResult::Completed),
                    ]
                );
                assert_eq!(
                    &commands.borrow()[before..],
                    ["drawnow_start", "drawnow_end", "busy_action_incoming"]
                );

                // A callback that deletes its own item keeps running: its
                // drawnow processes the queue and its event completes. A
                // click captured on the menu tree before the deletion names
                // a tree that no longer exists, so it retires (as any stale
                // menu tree selection does) instead of running.
                let doomed = item("self_delete_drawnow", "queue");
                let doomed_receiver = select(doomed.value()).receiver().clone();
                *opening_context.borrow_mut() = Some(doomed_receiver.clone());
                let before = commands.borrow().len();
                let tickets = [submit(doomed.value()), submit(queued.value())];
                futures::executor::block_on(queue.process()).unwrap();
                assert_eq!(
                    tickets.map(futures::executor::block_on),
                    [
                        Ok(GraphicsCallbackResult::Completed),
                        Err(GraphicsCallbackHostFailure::Retired),
                    ]
                );
                assert_eq!(
                    &commands.borrow()[before..],
                    ["self_deleted", "drawnow_end"]
                );
                // The surviving item still runs on a fresh click.
                let ticket = submit(queued.value());
                futures::executor::block_on(queue.process()).unwrap();
                assert_eq!(
                    futures::executor::block_on(ticket),
                    Ok(GraphicsCallbackResult::Completed)
                );
                assert!(!graphics_receiver_valid(&doomed_receiver));

                // The self-deleted item keeps the Interruptible it had when
                // deleted: with 'off', its drawnow does not run queued input,
                // and a queued BusyAction 'cancel' click is discarded. The
                // queued click is on another Figure's menu bar, which the
                // deletion leaves current.
                let other_figure = new_figure_handle();
                let other_parent = create(
                    &runtime,
                    Role::Item,
                    &[
                        Value::Num(f64::from(other_figure.as_u32())),
                        Value::from("Text"),
                        Value::from("Other policy"),
                    ],
                )
                .unwrap();
                let other_cancelled = create(
                    &runtime,
                    Role::Item,
                    &[
                        other_parent.value().clone(),
                        Value::from("Text"),
                        Value::from("busy_action_incoming"),
                        Value::from("MenuSelectedFcn"),
                        Value::from("busy_action_incoming"),
                        Value::from("BusyAction"),
                        Value::from("cancel"),
                    ],
                )
                .unwrap();
                let submit_other = || {
                    let (ingress, payload) =
                        app_menu::capture_bar_selection(&runtime, &select(other_cancelled.value()))
                            .unwrap()
                            .unwrap();
                    ingress
                        .request_menu_fixture(
                            GraphicsCallbackHostEvent {
                                figure: other_figure.as_u32(),
                                kind: GraphicsCallbackKind::MenuSelected,
                                position: None,
                            },
                            payload,
                        )
                        .unwrap()
                };
                let doomed = item("self_delete_drawnow", "queue");
                set_menu(
                    doomed.value(),
                    &[Value::from("Interruptible"), Value::from("off")],
                )
                .unwrap();
                let doomed_receiver = select(doomed.value()).receiver().clone();
                *opening_context.borrow_mut() = Some(doomed_receiver.clone());
                let before = commands.borrow().len();
                let tickets = [submit(doomed.value()), submit_other()];
                futures::executor::block_on(queue.process()).unwrap();
                assert_eq!(
                    tickets.map(futures::executor::block_on),
                    [
                        Ok(GraphicsCallbackResult::Completed),
                        Err(GraphicsCallbackHostFailure::BusyActionCancelled),
                    ]
                );
                assert_eq!(
                    &commands.borrow()[before..],
                    ["self_deleted", "drawnow_end"]
                );
                assert!(!graphics_receiver_valid(&doomed_receiver));
                *opening_context.borrow_mut() = None;

                #[cfg(feature = "app-ui")]
                let check_lifecycle_yield = |before, interruptible, [first, second]: [_; 2]| {
                    assert_eq!(first, Ok(GraphicsCallbackResult::Completed));
                    if interruptible {
                        assert_eq!(second, Ok(GraphicsCallbackResult::Completed));
                        assert_eq!(
                            &commands.borrow()[before..],
                            [
                                "drawnow_start",
                                "queued_after_drawnow",
                                "busy_action_incoming",
                                "drawnow_end"
                            ]
                        );
                    } else {
                        assert_eq!(
                            second,
                            Err(GraphicsCallbackHostFailure::BusyActionCancelled)
                        );
                        assert_eq!(
                            &commands.borrow()[before..],
                            ["drawnow_start", "drawnow_end", "queued_after_drawnow"]
                        );
                    }
                };

                #[cfg(feature = "app-ui")]
                for (constructor, callback, interruptible) in [
                    ("uigridlayout", "grid_selected_drawnow", Some(false)),
                    ("uigridlayout", "grid_selected_drawnow", Some(true)),
                    ("uilabel", "label_selected_drawnow", None),
                ] {
                    let before = commands.borrow().len();
                    // Creating the control publishes a new scene. Keep these
                    // already-admitted menu events on their own Figure.
                    let control_figure = new_figure_handle();
                    let pending = [submit(queued.value()), submit(cancelled.value())];
                    let mut args = vec![
                        Value::Num(f64::from(control_figure.as_u32())),
                        Value::from("CreateFcn"),
                        Value::from(callback),
                    ];
                    if let Some(setting) = interruptible {
                        args.extend([Value::from("Interruptible"), Value::Bool(setting)]);
                    }
                    let control =
                        futures::executor::block_on(queue.drive_execution_with_host_callbacks(
                            crate::call_builtin_async_with_outputs_in_context(
                                &runtime,
                                constructor,
                                &args,
                                1,
                            ),
                        ))
                        .unwrap()
                        .unwrap();
                    if let Some(setting) = interruptible {
                        assert_eq!(
                            super::super::app_control::read(
                                Some(&runtime),
                                &select(control.value()),
                                Some("Interruptible"),
                                "get",
                            )
                            .unwrap(),
                            Value::Bool(setting)
                        );
                    }
                    futures::executor::block_on(queue.process()).unwrap();
                    check_lifecycle_yield(
                        before,
                        interruptible.unwrap_or(true),
                        pending.map(futures::executor::block_on),
                    );
                    close_figure(Some(control_figure)).unwrap();
                }
                #[cfg(feature = "app-ui")]
                for (constructor, callback, interruptible, close_parent) in [
                    ("uigridlayout", "grid_delete_drawnow", Some(false), false),
                    ("uigridlayout", "grid_delete_drawnow", Some(true), false),
                    ("uigridlayout", "grid_delete_drawnow", Some(false), true),
                    ("uigridlayout", "grid_delete_drawnow", Some(true), true),
                    ("uilabel", "label_delete_drawnow", None, false),
                    ("uilabel", "label_delete_drawnow", None, true),
                ] {
                    let app = futures::executor::block_on(
                        crate::builtins::plotting::uifigure::uifigure_builtin(
                            Some(runtime.clone()),
                            BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
                        ),
                    )
                    .unwrap();
                    let app_selection = select(app.value());
                    let mut args = vec![
                        app.value().clone(),
                        Value::from("DeleteFcn"),
                        Value::from(callback),
                    ];
                    if let Some(setting) = interruptible {
                        args.extend([Value::from("Interruptible"), Value::Bool(setting)]);
                    }
                    let control = futures::executor::block_on(
                        crate::call_builtin_async_with_outputs_in_context(
                            &runtime,
                            constructor,
                            &args,
                            1,
                        ),
                    )
                    .unwrap();
                    let control_selection = select(control.value());
                    assert!(control_selection
                        .figure_receiver()
                        .shares_lease(app_selection.receiver()));
                    assert_eq!(
                        super::super::app_control::read(
                            Some(&runtime),
                            &control_selection,
                            Some("BeingDeleted"),
                            "get",
                        )
                        .unwrap(),
                        Value::Bool(false)
                    );
                    *opening_context.borrow_mut() = Some(control_selection.receiver().clone());

                    // These are real Menu activations on a separate live Figure.
                    // Retiring the control scene must not retire that input.
                    let pending = [submit(queued.value()), submit(cancelled.value())];
                    let before = commands.borrow().len();
                    let (command, target) = if close_parent {
                        ("close", app.value())
                    } else {
                        ("delete", control.value())
                    };
                    let output =
                        futures::executor::block_on(queue.drive_execution_with_host_callbacks(
                            crate::call_builtin_sequence_async_with_outputs_in_context(
                                &runtime,
                                command,
                                std::slice::from_ref(target),
                                0,
                            ),
                        ))
                        .unwrap()
                        .unwrap();
                    // Called at nargout 0, close and delete both return no
                    // outputs; close's status appears only when requested.
                    assert!(output.value().is_empty());
                    futures::executor::block_on(queue.process()).unwrap();
                    check_lifecycle_yield(
                        before,
                        interruptible.unwrap_or(true),
                        pending.map(futures::executor::block_on),
                    );
                    assert!(!graphics_receiver_valid(control_selection.receiver()));
                    assert_eq!(
                        graphics_receiver_valid(app_selection.receiver()),
                        !close_parent
                    );
                    assert!(graphics_receiver_valid(
                        select(parent.value()).figure_receiver()
                    ));
                    if !close_parent {
                        close_figure(Some(app_selection.figure_handle())).unwrap();
                    }
                    *opening_context.borrow_mut() = None;
                }
                close_figure(Some(figure)).unwrap();
            }
        });
    }

    #[allow(clippy::type_complexity)]
    fn menu_callback_runtime() -> (
        crate::context::RuntimeContext,
        crate::context::RuntimeGraphicsCallbackQueue,
        std::rc::Rc<RefCell<Vec<String>>>,
        std::rc::Rc<RefCell<Option<GraphicsReceiverRef>>>,
        std::rc::Rc<super::super::app_control::AppControlTestHost>,
    ) {
        use crate::context::{
            RuntimeContext, RuntimeGraphicsCallbackQueue, RuntimeServiceFuture,
            RuntimeServicePorts, RuntimeSourceEvaluationService, SessionSourceEvaluation,
            SourceEvaluationProvenance,
        };
        use std::{num::NonZeroUsize, rc::Rc};

        #[derive(Debug)]
        struct MenuSource;
        impl SourceEvaluationProvenance for MenuSource {
            fn source_id(&self) -> runmat_types::SourceId {
                runmat_types::SourceId(79)
            }
        }
        #[derive(Clone)]
        struct EvaluateMenu {
            commands: Rc<RefCell<Vec<String>>>,
            opening_context: Rc<RefCell<Option<GraphicsReceiverRef>>>,
        }
        impl RuntimeSourceEvaluationService for EvaluateMenu {
            fn bind_background_authority(
                &self,
            ) -> BuiltinResult<Rc<dyn RuntimeSourceEvaluationService>> {
                Ok(Rc::new(self.clone()))
            }
            fn capture_session_source(
                &self,
                runtime: &RuntimeContext,
                source: Arc<str>,
                label: Arc<str>,
                outputs: usize,
            ) -> BuiltinResult<SessionSourceEvaluation> {
                Ok(SessionSourceEvaluation::capture(
                    runtime,
                    source,
                    Rc::new(MenuSource),
                    label,
                    outputs,
                ))
            }
            fn evaluate_session_source(
                &self,
                runtime: RuntimeContext,
                request: SessionSourceEvaluation,
            ) -> RuntimeServiceFuture<BuiltinResult<crate::execution::RootedValueSequence>>
            {
                if matches!(
                    request.source(),
                    "label_create" | "label_delete" | "label_direct_delete"
                ) {
                    let direct = request.source() == "label_direct_delete";
                    let deleting = request.source() != "label_create";
                    let expected_text = if direct {
                        "Direct lifecycle Label"
                    } else {
                        "Retained lifecycle Label"
                    };
                    assert_eq!(
                        request.source_label(),
                        if deleting {
                            "<label DeleteFcn>"
                        } else {
                            "<label CreateFcn>"
                        },
                    );
                    self.commands.borrow_mut().push(request.source().to_owned());
                    return Box::pin(async move {
                        let receivers = {
                            let guard = registry();
                            guard
                                .figures
                                .values()
                                .filter(|state| {
                                    state.control_owner == Some(runtime.local_identity())
                                })
                                .flat_map(|state| state.app_controls.values())
                                .filter(|entry| entry.class == runmat_types::standard::UI_LABEL)
                                .map(|entry| entry.receiver.clone())
                                .collect::<Vec<_>>()
                        };
                        let current = receivers
                            .into_iter()
                            .find_map(|receiver| {
                                let selected = GraphicsPropertySelection::capture(receiver).ok()?;
                                let text = super::super::app_control::read(
                                    Some(&runtime),
                                    &selected,
                                    Some("Text"),
                                    "get",
                                )
                                .ok()?;
                                (text == Value::from(expected_text)).then_some(selected)
                            })
                            .expect("the original Label is live throughout its callback");
                        assert_eq!(
                            super::super::app_control::read(
                                Some(&runtime),
                                &current,
                                Some("BeingDeleted"),
                                "get",
                            )?,
                            Value::Bool(deleting),
                        );
                        if deleting {
                            let target = if direct {
                                current.receiver()
                            } else {
                                current.figure_receiver()
                            };
                            let target = graphics_receiver_object(target.clone()).unwrap().unwrap();
                            assert!(
                                super::super::app_control::try_delete(Some(&runtime), &target)
                                    .await?
                            );
                            assert!(graphics_receiver_valid(current.receiver()));
                        }
                        Ok(crate::execution::RootedValueSequence::empty())
                    });
                }
                if request.source() == "lifecycle_create" {
                    assert_eq!(request.source_label(), "<menu CreateFcn>");
                    self.commands.borrow_mut().push(request.source().to_owned());
                    // The normal source owner observes the initialized menu
                    // through its exact selected Figure and scene.
                    let receivers = {
                        let guard = registry();
                        guard
                            .figures
                            .values()
                            .filter(|state| state.control_owner == Some(runtime.local_identity()))
                            .filter_map(|state| state.figure_receiver.clone())
                            .collect::<Vec<_>>()
                    };
                    return Box::pin(async move {
                        let _scope = runtime.enter();
                        let found = receivers.iter().any(|receiver| {
                            let figure =
                                GraphicsPropertySelection::capture(receiver.clone()).unwrap();
                            app_menu::child_receivers_in_paint_order(&runtime, &figure)
                                .unwrap()
                                .iter()
                                .any(|receiver| {
                                    let selection =
                                        GraphicsPropertySelection::capture(receiver.clone())
                                            .unwrap();
                                    app_menu::read(Some(&runtime), &selection, Some("Tag"), "test")
                                        .is_ok_and(|tag| {
                                            tag == Value::CharArray(
                                                runmat_value::CharArray::new_row("initialized"),
                                            )
                                        })
                                })
                        });
                        assert!(found, "CreateFcn runs after initialized properties publish");
                        Ok(crate::execution::RootedValueSequence::empty())
                    });
                }
                if matches!(
                    request.source(),
                    "lifecycle_delete" | "lifecycle_clear_delete" | "lifecycle_legacy_order"
                ) {
                    let edit_survivor = request.source() == "lifecycle_clear_delete";
                    let reorder_reserved = request.source() == "lifecycle_legacy_order";
                    assert_eq!(request.source_label(), "<menu DeleteFcn>");
                    self.commands.borrow_mut().push(request.source().to_owned());
                    let receiver = self.opening_context.borrow().clone().unwrap();
                    return Box::pin(async move {
                        let selection =
                            GraphicsPropertySelection::capture(receiver.clone()).unwrap();
                        assert_eq!(
                            app_menu::read(
                                Some(&runtime),
                                &selection,
                                Some("BeingDeleted"),
                                "test"
                            )
                            .unwrap(),
                            Value::Bool(true)
                        );
                        assert!(graphics_receiver_valid(&receiver));
                        let value = graphics_receiver_object(receiver.clone()).unwrap().unwrap();
                        assert!(app_menu::try_delete(Some(&runtime), &value).await?);
                        assert!(
                            graphics_receiver_valid(&receiver),
                            "outer delete still owns retirement"
                        );
                        if reorder_reserved {
                            let original = app_menu::read(
                                Some(&runtime),
                                &selection,
                                Some("Children"),
                                "test",
                            )?;
                            let Value::ObjectArray(children) = &original else {
                                panic!("expected discoverable reserved Menu children");
                            };
                            assert_eq!(children.len(), 2);
                            let reversed = Value::ObjectArray(
                                runmat_value::ObjectArray::new(
                                    runmat_types::standard::UI_MENU,
                                    children.data().iter().rev().cloned().collect(),
                                    vec![2, 1],
                                )
                                .unwrap(),
                            );
                            for (selected, key, value) in [
                                (selection.clone(), "Children", reversed),
                                (
                                    super::super::super::properties::select_graphics_property(
                                        &children.data()[0],
                                        "test",
                                    )?
                                    .unwrap(),
                                    "Position",
                                    Value::Num(1.),
                                ),
                            ] {
                                let args = [Value::from(key), value];
                                assert!(app_menu::set(
                                    Some(&runtime),
                                    &selected,
                                    crate::call::FunctionArgumentView::from_slice(&args),
                                    "test"
                                )
                                .await
                                .is_err());
                            }
                            assert_eq!(
                                app_menu::read(
                                    Some(&runtime),
                                    &selection,
                                    Some("Children"),
                                    "test"
                                )?,
                                original
                            );
                        }
                        if edit_survivor {
                            assert!(
                                runtime.graphics_callback_mutation().is_none(),
                                "lifecycle discovery must not install mutation authority"
                            );
                            let figure = GraphicsPropertySelection::capture(
                                selection.figure_receiver().clone(),
                            )
                            .unwrap();
                            let discover = [
                                Value::Num(f64::from(figure.figure_handle().as_u32())),
                                Value::from("Type"),
                                Value::from("uicontextmenu"),
                                Value::from("Tag"),
                                Value::from("callback_discoverable"),
                            ];
                            let discovered =
                                crate::call_builtin_sequence_async_with_outputs_in_context(
                                    &runtime, "findobj", &discover, 1,
                                )
                                .await?;
                            let [found @ Value::HandleObject(_)] = discovered.value().as_slice()
                            else {
                                panic!("the exact callback can discover its hidden ContextMenu sibling");
                            };
                            let tag = super::super::super::properties::get_receiver_properties(
                                found,
                                Some("Tag"),
                                "test",
                            )
                            .await?
                            .unwrap();
                            assert_eq!(
                                tag,
                                Value::CharArray(runmat_value::CharArray::new_row(
                                    "callback_discoverable"
                                ))
                            );
                            let all_figures =
                                crate::call_builtin_sequence_async_with_outputs_in_context(
                                    &runtime,
                                    "findobj",
                                    &discover[1..],
                                    1,
                                )
                                .await?;
                            assert_eq!(
                                all_figures.value().as_slice(),
                                std::slice::from_ref(found),
                                "another Figure's callback-only ContextMenu stays hidden"
                            );
                            let menu = super::super::super::properties::select_graphics_property(
                                found, "test",
                            )?
                            .unwrap();
                            let child =
                                app_menu::read(Some(&runtime), &menu, Some("Children"), "test")?;
                            let tag = super::super::super::properties::get_receiver_properties(
                                &child,
                                Some("Tag"),
                                "test",
                            )
                            .await?
                            .unwrap();
                            assert_eq!(
                                tag,
                                Value::CharArray(runmat_value::CharArray::new_row(
                                    "callback_child"
                                ))
                            );
                            let background =
                                runtime.background_callback_runtime(false, "findobj")?;
                            let detached =
                                crate::call_builtin_sequence_async_with_outputs_in_context(
                                    &background,
                                    "findobj",
                                    &discover,
                                    1,
                                )
                                .await?;
                            assert!(matches!(detached.value().as_slice(),
                                [Value::ObjectArray(array)] if array.is_empty()),
                                "a retained background projection cannot borrow lifecycle discovery");
                            let sibling =
                                app_menu::child_receivers_in_paint_order(&runtime, &figure)?
                                    .into_iter()
                                    .find_map(|receiver| {
                                        let selected =
                                            GraphicsPropertySelection::capture(receiver).ok()?;
                                        match app_menu::read(
                                            Some(&runtime),
                                            &selected,
                                            Some("Tag"),
                                            "test",
                                        )
                                        .ok()?
                                        {
                                            Value::CharArray(tag)
                                                if tag
                                                    .try_row_string()
                                                    .ok()
                                                    .flatten()
                                                    .as_deref()
                                                    == Some("clear_survivor") =>
                                            {
                                                Some(selected)
                                            }
                                            _ => None,
                                        }
                                    })
                                    .expect("the protected menu is still live during clear");
                            app_menu::set(
                                Some(&runtime),
                                &sibling,
                                crate::call::FunctionArgumentView::from_slice(&[
                                    Value::from("Text"),
                                    Value::from("Edited during clear"),
                                ]),
                                "test",
                            )
                            .await?;
                        }
                        Ok(crate::execution::RootedValueSequence::empty())
                    });
                }
                if request.source() == "context_opening" {
                    assert_eq!(request.source_label(), "<context menu opening callback>");
                    self.commands.borrow_mut().push(request.source().to_owned());
                    let context = self.opening_context.borrow().clone().unwrap();
                    return Box::pin(async move {
                        use crate::builtins::plotting::state::app_menu::{self, Role};
                        use crate::call::FunctionArgumentView;
                        let parent = graphics_receiver_object(context)
                            .expect("materialize fixture ContextMenu")
                            .expect("live fixture ContextMenu");
                        app_menu::construct(
                            &runtime,
                            Role::Item,
                            FunctionArgumentView::from_slice(&[
                                parent,
                                Value::from("Text"),
                                Value::from("Added during opening"),
                            ]),
                        )
                        .await?;
                        Ok(crate::execution::RootedValueSequence::empty())
                    });
                }
                assert_eq!(
                    request.source_label(),
                    match request.source() {
                        "grid_selected_drawnow" => "<grid CreateFcn>",
                        "grid_delete_drawnow" => "<grid DeleteFcn>",
                        "label_selected_drawnow" => "<label CreateFcn>",
                        "label_delete_drawnow" => "<label DeleteFcn>",
                        _ => "<menu callback>",
                    }
                );
                #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
                if request.source() == "self_delete_drawnow" {
                    // The running item deletes itself, then processes queued
                    // input and finishes, as a MATLAB callback does.
                    let own = self
                        .opening_context
                        .borrow()
                        .clone()
                        .expect("exact running menu item");
                    let commands = self.commands.clone();
                    return Box::pin(async move {
                        let target = graphics_receiver_object(own.clone()).unwrap().unwrap();
                        assert!(
                            crate::builtins::plotting::state::app_menu::try_delete(
                                Some(&runtime),
                                &target,
                            )
                            .await?
                        );
                        assert!(!graphics_receiver_valid(&own));
                        commands.borrow_mut().push("self_deleted".into());
                        crate::call_builtin_sequence_async_with_outputs_in_context(
                            &runtime,
                            "drawnow",
                            &[],
                            0,
                        )
                        .await?;
                        commands.borrow_mut().push("drawnow_end".into());
                        Ok(crate::execution::RootedValueSequence::empty())
                    });
                }
                #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
                if matches!(
                    request.source(),
                    "selected_drawnow"
                        | "selected_drawnow_nocallbacks"
                        | "grid_selected_drawnow"
                        | "grid_delete_drawnow"
                        | "label_selected_drawnow"
                        | "label_delete_drawnow"
                ) {
                    let control = (request.source() == "selected_drawnow_nocallbacks")
                        .then(|| Value::from("nocallbacks"));
                    let deleting = matches!(
                        request.source(),
                        "grid_delete_drawnow" | "label_delete_drawnow"
                    )
                    .then(|| {
                        self.opening_context
                            .borrow()
                            .clone()
                            .expect("exact deleting control")
                    });
                    let commands = self.commands.clone();
                    return Box::pin(async move {
                        let check_deletion = |receiver: &GraphicsReceiverRef| {
                            let selection =
                                GraphicsPropertySelection::capture(receiver.clone()).unwrap();
                            assert!(graphics_receiver_valid(selection.figure_receiver()));
                            assert_eq!(
                                super::super::app_control::read(
                                    Some(&runtime),
                                    &selection,
                                    Some("BeingDeleted"),
                                    "get",
                                )
                                .unwrap(),
                                Value::Bool(true)
                            );
                        };
                        if let Some(receiver) = &deleting {
                            check_deletion(receiver);
                            let selected_queue = runtime
                                .service_ports()
                                .graphics_callback_queue()
                                .and_then(crate::context::WeakRuntimeGraphicsCallbackQueue::upgrade)
                                .expect("selected graphics callback queue");
                            let other_invocation =
                                runmat_execution::cancellation::CancellationSource::new();
                            let foreign = runtime
                                .clone()
                                .with_cancellation_token(other_invocation.token());
                            let denied = selected_queue
                                .process_selected_drawnow(&foreign)
                                .await
                                .unwrap_err()
                                .into_runtime_error();
                            assert_eq!(
                                denied.identifier(),
                                Some("RunMat:graphics:CallbackFrameMismatch")
                            );
                            let target =
                                graphics_receiver_object(receiver.clone()).unwrap().unwrap();
                            assert!(
                                super::super::app_control::try_delete(Some(&runtime), &target)
                                    .await?
                            );
                            check_deletion(receiver);
                        }
                        commands.borrow_mut().push("drawnow_start".into());
                        let value = crate::call_builtin_sequence_async_with_outputs_in_context(
                            &runtime,
                            "drawnow",
                            control.as_slice(),
                            0,
                        )
                        .await?;
                        assert!(value.value().is_empty());
                        if let Some(receiver) = &deleting {
                            check_deletion(receiver);
                        }
                        commands.borrow_mut().push("drawnow_end".into());
                        Ok(crate::execution::RootedValueSequence::empty())
                    });
                }
                if let Some(property) = request
                    .source()
                    .strip_prefix("menu_redraw_then_set_")
                    .map(str::to_owned)
                {
                    // impeller-viewer.m's View items: the callback plots into
                    // its Figure (a registry transaction that mints the next
                    // scene), then writes a property.
                    self.commands.borrow_mut().push(request.source().to_owned());
                    let menu = self.opening_context.borrow().clone().unwrap();
                    return Box::pin(async move {
                        use crate::builtins::plotting::state::app_menu;
                        let figure = GraphicsPropertySelection::capture(menu.clone())
                            .unwrap()
                            .figure_handle();
                        {
                            let mut guard = registry();
                            let _ = get_state_mut(&mut guard, figure);
                        }
                        // A property write resolves its target afresh, as
                        // `ui.az.Value = az` does.
                        let selection = GraphicsPropertySelection::capture(menu).unwrap();
                        let value = match property.as_str() {
                            "Checked" => Value::Bool(true),
                            _ => Value::from("redrawn"),
                        };
                        app_menu::set(
                            Some(&runtime),
                            &selection,
                            crate::call::FunctionArgumentView::from_slice(&[
                                Value::from(property.as_str()),
                                value,
                            ]),
                            "test",
                        )
                        .await?;
                        Ok(crate::execution::RootedValueSequence::empty())
                    });
                }
                if request.source() == "context_error" {
                    return Box::pin(async {
                        Err(crate::build_runtime_error("context command failed")
                            .with_identifier("RunMat:graphics:FixtureContextError")
                            .build())
                    });
                }
                self.commands.borrow_mut().push(request.source().to_owned());
                Box::pin(async { Ok(crate::execution::RootedValueSequence::empty()) })
            }
        }

        let runtime = crate::user_functions::test_support::exact_fixture_runtime();
        let limit = NonZeroUsize::new(8).unwrap();
        let queue = RuntimeGraphicsCallbackQueue::new_for_selected(&runtime, limit, limit);
        let commands = Rc::new(RefCell::new(Vec::new()));
        let opening_context = Rc::new(RefCell::new(None));
        let host = Rc::new(super::super::app_control::AppControlTestHost::default());
        let runtime = runtime.with_service_ports(
            RuntimeServicePorts::default()
                .with_graphics_callback_queue(queue.downgrade())
                .with_graphics_presentation(host.clone())
                .with_source_evaluation(Rc::new(EvaluateMenu {
                    commands: commands.clone(),
                    opening_context: opening_context.clone(),
                })),
        );
        (runtime, queue, commands, opening_context, host)
    }

    /// A menu bar item whose callback plots into its own Figure and then
    /// writes a property (impeller-viewer.m: View > Isometric runs
    /// `setView`) completes on every selection, and the session keeps
    /// accepting app input afterwards. A callback that changes its own
    /// item's presentation (`Checked`) completes too.
    #[test]
    fn menu_items_that_redraw_their_figure_complete_on_every_selection() {
        let _guard = setup();
        runmat_gc::gc_test_context(|| {
            use crate::builtins::plotting::state::app_menu::{self, Role};
            use crate::call::FunctionArgumentView;
            use crate::context::{
                GraphicsCallbackHostEvent, GraphicsCallbackKind, GraphicsCallbackResult,
            };

            let (runtime, queue, commands, opening_context, _host) = menu_callback_runtime();
            let _scope = runtime.enter();
            let create = |args: &[Value]| {
                futures::executor::block_on(app_menu::construct(
                    &runtime,
                    Role::Item,
                    FunctionArgumentView::from_slice(args),
                ))
                .unwrap()
            };
            let figure = new_figure_handle();
            let numeric = Value::Num(f64::from(figure.as_u32()));
            let view = create(&[numeric, Value::from("Text"), Value::from("View")]);
            for property in ["Tag", "Checked"] {
                let command = format!("menu_redraw_then_set_{property}");
                let item = create(&[
                    view.value().clone(),
                    Value::from("Text"),
                    Value::from(property),
                    Value::from("MenuSelectedFcn"),
                    Value::from(command.as_str()),
                ]);
                // Each selection resolves the item against the Figure's
                // current scene, as the presented bar does.
                let select = || {
                    super::super::super::properties::select_graphics_property(item.value(), "test")
                        .unwrap()
                        .unwrap()
                };
                *opening_context.borrow_mut() = Some(select().receiver().clone());
                for selected in 1..=3_usize {
                    let selection = select();
                    let (ingress, payload) = app_menu::capture_bar_selection(&runtime, &selection)
                        .unwrap()
                        .expect("the item has a callback");
                    let ticket = ingress
                        .request_menu_fixture(
                            GraphicsCallbackHostEvent {
                                figure: figure.as_u32(),
                                kind: GraphicsCallbackKind::MenuSelected,
                                position: None,
                            },
                            payload,
                        )
                        .unwrap();
                    futures::executor::block_on(queue.process()).unwrap_or_else(|error| {
                        panic!("{property} selection {selected}: {error:?}")
                    });
                    assert_eq!(
                        futures::executor::block_on(ticket),
                        Ok(GraphicsCallbackResult::Completed),
                        "{property} selection {selected}"
                    );
                    assert!(ingress.is_live(), "{property} selection {selected}");
                }
                assert_eq!(
                    std::mem::take(&mut *commands.borrow_mut()),
                    vec![command; 3]
                );
                // The session still admits new callback registrations.
                futures::executor::block_on(app_menu::set_on_select(
                    &runtime,
                    &select(),
                    &Value::from("menu_after"),
                ))
                .expect("the session keeps accepting callbacks");
            }
            close_figure(Some(figure)).unwrap();
        });
    }

    #[test]
    fn live_object_property_routes_do_not_erase_lease_to_numeric_authority() {
        let _guard = setup();
        let figure = FigureHandle::from(20);
        select_figure(figure);
        let value = graphics_receiver_object(
            figure_graphics_receiver(figure)
                .expect("issue receiver")
                .expect("figure receiver"),
        )
        .expect("allocate")
        .expect("live");
        let denied_set = crate::builtins::plotting::set::set_builtin(vec![
            value.clone(),
            runmat_value::Value::String("Name".into()),
            runmat_value::Value::String("selected".into()),
        ])
        .expect_err("object setter must retain lease through registry mutation");
        assert_eq!(
            denied_set.identifier(),
            Some("RunMat:graphics:ReceiverPropertyUnavailable")
        );
        let selected_get = crate::builtins::plotting::get::get_builtin(vec![
            value.clone(),
            runmat_value::Value::String("Name".into()),
        ])
        .expect("object getter retains lease through registry read");
        assert_eq!(
            selected_get,
            Value::String(
                clone_figure(figure)
                    .unwrap()
                    .name
                    .unwrap_or_default()
                    .into()
            )
        );
        let selected_dot = futures::executor::block_on(crate::object::resolve::load_member(
            value.clone(),
            "Name".into(),
            false,
            None,
        ))
        .expect("dot read uses the exact property owner");
        assert_eq!(selected_dot, selected_get);
        assert_ne!(
            crate::builtins::plotting::get::get_builtin(vec![
                runmat_value::Value::Num(f64::from(figure.as_u32())),
                runmat_value::Value::String("Name".into()),
            ])
            .expect("ordinary numeric route unchanged"),
            runmat_value::Value::String("selected".into())
        );
        let runmat_value::Value::HandleObject(handle) = value else {
            panic!("object carrier")
        };
        assert!(crate::is_handle_valid(&handle));
        assert!(super::super::figure_handle_exists(figure));
        close_figure(Some(figure)).expect("close");
        assert!(!crate::is_handle_valid(&handle));
    }
}
