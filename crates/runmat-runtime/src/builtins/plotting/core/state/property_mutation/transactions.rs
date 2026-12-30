//! Existing property algorithms at the selected registry transaction boundary.

use super::super::*;

pub(in super::super) fn with_axes_target_mut_for_property<R>(
    property: &PropertyMutationTarget,

    handle: FigureHandle,
    axes_index: usize,
    f: impl FnOnce(&mut FigureState) -> R,
) -> Result<(R, Figure), FigureError> {
    with_axes_target_mut_at(
        property,
        handle,
        axes_index,
        PropertyLocation::Axes(handle, axes_index),
        f,
    )
}

pub(in super::super) fn with_annotation_target_mut_for_property<R>(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    axes_index: usize,
    annotation_index: usize,
    f: impl FnOnce(&mut FigureState) -> R,
) -> Result<(R, Figure), FigureError> {
    with_axes_target_mut_at(
        property,
        handle,
        axes_index,
        PropertyLocation::Annotation(handle, axes_index, annotation_index),
        f,
    )
}

pub(in super::super) fn with_figure_mut_for_property<R>(
    property: &PropertyMutationTarget,

    handle: impl Into<FigureTarget>,
    f: impl FnOnce(&mut FigureState) -> R,
) -> Result<(R, Figure), FigureError> {
    with_prepared_figure_mut_for_property(
        property,
        handle,
        |_| Ok(()),
        |state, ()| {
            // The transaction advances the scene revision even for changes to
            // the window alone. Preserve eligibility only while still pristine.
            if state.revision == state.unclaimed_axes_revision {
                state.unclaimed_axes_revision = state.revision.wrapping_add(1);
            }
            f(state)
        },
    )
}

/// Validate every additional receiver before issuing the scene successor.
/// The application step receives the prepared values and cannot fail partway.
pub(super) fn with_prepared_figure_mut_for_property<P, R>(
    property: &PropertyMutationTarget,
    handle: impl Into<FigureTarget>,
    prepare: impl FnOnce(&PlotRegistry) -> Result<P, FigureError>,
    apply: impl FnOnce(&mut FigureState, P) -> R,
) -> Result<(R, Figure), FigureError> {
    with_figure_target_mut(
        property,
        handle,
        |reg, _| prepare(reg),
        |state, prepared| ((), apply(state, prepared)),
        |_, (), result| result,
    )
}

fn with_figure_target_mut<P, Q, R, O>(
    property: &PropertyMutationTarget,
    handle: impl Into<FigureTarget>,
    prepare: impl FnOnce(&mut PlotRegistry, FigureHandle) -> Result<P, FigureError>,
    apply: impl FnOnce(&mut FigureState, P) -> (Q, R),
    finish: impl FnOnce(&mut PlotRegistry, Q, R) -> O,
) -> Result<(O, Figure), FigureError> {
    let target = handle.into();
    let handle = target.coordinate();
    let mut reg = property.registry(PropertyLocation::Figure(handle))?;
    target.validate(&reg)?;
    let prepared = prepare(&mut reg, handle)?;
    let state = get_state_mut(&mut reg, handle);
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        runmat_surface_host
    ))]
    let before = receiver_wait::FigurePropertyWaitSnapshot::capture(handle, state);
    let (prepared, result) = apply(state, prepared);
    state.revision = state.revision.wrapping_add(1);
    let figure = state.figure.owned_clone();
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        runmat_surface_host
    ))]
    let waiters = receiver_wait::latch_figure_property_commit(handle, state, before);
    let result = finish(&mut reg, prepared, result);
    drop(reg);
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        runmat_surface_host
    ))]
    receiver_wait::wake_figure_property_waiters(waiters);
    Ok((result, figure))
}

pub(in super::super) fn with_axes_target_mut_at<R>(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    axes_index: usize,
    location: PropertyLocation,
    f: impl FnOnce(&mut FigureState) -> R,
) -> Result<(R, Figure), FigureError> {
    with_axes_target_mut(
        property,
        handle,
        axes_index,
        location,
        |_| Ok(()),
        f,
        |_, _, result| result,
    )
}

fn with_axes_target_mut<P, R, O>(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    axes_index: usize,
    location: PropertyLocation,
    prepare: impl FnOnce(&mut PlotRegistry) -> Result<P, FigureError>,
    f: impl FnOnce(&mut FigureState) -> R,
    finish: impl FnOnce(&mut PlotRegistry, P, R) -> O,
) -> Result<(O, Figure), FigureError> {
    let mut reg = property.registry(location)?;
    // Invalid axes do not acquire a new scene lease or mutate Figure state.
    let state = reg
        .figures
        .entry(handle)
        .or_insert_with(|| FigureState::new(handle));
    let total_axes = axes_count(state);
    if axes_index >= total_axes {
        return Err(FigureError::InvalidSubplotIndex {
            rows: state.figure.axes_rows.max(1),
            cols: state.figure.axes_cols.max(1),
            index: axes_index,
        });
    }
    let prepared = prepare(&mut reg)?;
    let state = get_state_mut(&mut reg, handle);
    state.active_axes = axes_index;
    state.figure.set_active_axes_index(axes_index);
    let result = f(state);
    state.revision = state.revision.wrapping_add(1);
    let figure = state.figure.owned_clone();
    let result = finish(&mut reg, prepared, result);
    drop(reg);
    Ok((result, figure))
}

pub(super) enum DecorationTransition {
    CreateOrUpdate,
    UpdateIfLive,
    Remove,
}

pub(super) fn with_decoration_mut(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    axes: usize,
    kind: PlotObjectKind,
    transition: DecorationTransition,
    f: impl FnOnce(&mut FigureState),
) -> Result<(f64, Figure), FigureError> {
    let runtime = crate::context::legacy::active();
    let mut retirement = callbacks::retire_revoked_values_on_exit(runtime.as_ref());
    let prepare = |reg: &mut PlotRegistry| match transition {
        DecorationTransition::Remove => Ok(None),
        DecorationTransition::CreateOrUpdate => {
            decoration::prepare_decoration(reg, handle, axes, kind, true)
        }
        DecorationTransition::UpdateIfLive => {
            decoration::prepare_decoration(reg, handle, axes, kind, false)
        }
    };
    let finish = |reg: &mut PlotRegistry, pending: Option<decoration::PreparedDecoration>, ()| {
        if matches!(transition, DecorationTransition::Remove) {
            decoration::retire_decoration(reg, handle, axes, kind);
        }
        pending.map(|alias| alias.publish(reg)).unwrap_or(f64::NAN)
    };
    // A failed preflight can still discard an already stale entry.
    retirement.arm();
    if kind == PlotObjectKind::SuperTitle {
        with_figure_target_mut(
            property,
            handle,
            |reg, coordinate| {
                reg.figures
                    .entry(coordinate)
                    .or_insert_with(|| FigureState::new(coordinate));
                prepare(reg)
            },
            |state, prepared| (prepared, f(state)),
            finish,
        )
    } else {
        with_axes_target_mut(
            property,
            handle,
            axes,
            PropertyLocation::Axes(handle, axes),
            prepare,
            f,
            finish,
        )
    }
}
