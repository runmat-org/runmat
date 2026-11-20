//! Exact app-Figure clearing. App control entries and scene frames commit together.
use super::*;

#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) enum AppClearMode {
    Ordinary,
    Reset,
}

fn slot_mask(slot: u32, name: &'static str) -> BuiltinResult<u64> {
    1_u64
        .checked_shl(slot)
        .ok_or_else(|| failure(name, "app control slot is out of bounds"))
}

fn kept_subtrees(
    runtime: &RuntimeContext,
    state: &FigureState,
    mode: AppClearMode,
    name: &'static str,
) -> BuiltinResult<u64> {
    let frames = state.figure.app_control_frames();
    if frames.len() != state.app_controls.len() {
        return Err(failure(name, "app Figure children do not have live owners"));
    }
    let mut kept = 0;
    for frame in frames {
        let selected = HierarchyControl::from_frame(state, runtime.local_identity(), frame, name)?;
        if mode == AppClearMode::Ordinary {
            // Only direct children are selected for clearing. A retained
            // parent retains its whole subtree; a deleted parent retires even
            // protected descendants. The owner stores parent before child.
            let preserve = match frame.parent_slot {
                Some(parent) => kept & slot_mask(parent, name)? != 0,
                // Unlike discovery, clf retains callback-only handles even
                // when the current invocation is itself a callback.
                None => {
                    selected.entry.properties.handle_visibility() != GraphicsHandleVisibility::On
                }
            };
            if preserve {
                kept |= slot_mask(frame.slot, name)?;
            }
        }
    }
    Ok(kept)
}

fn replacement_figure(
    source: &Figure,
    kept: u64,
    mode: AppClearMode,
    name: &'static str,
) -> BuiltinResult<Figure> {
    // Start with blank axes instead of cloning plot data that will retire.
    let mut figure = FigureState::blank(source.kind());
    // Figure position stays fixed across both clear modes.
    figure.position = source.position;
    if mode == AppClearMode::Ordinary {
        figure.name.clone_from(&source.name);
        figure.number_title = source.number_title;
        figure.visible = source.visible;
        figure.background_color = source.background_color;
        figure.theme_mode = source.theme_mode;
        figure.default_colormap.clone_from(&source.default_colormap);
        figure.default_colormap_length = source.default_colormap_length;
        figure.colormap.clone_from(&source.default_colormap);
    }
    let frames = source
        .app_control_frames()
        .iter()
        .filter(|frame| {
            1_u64
                .checked_shl(frame.slot)
                .is_some_and(|bit| kept & bit != 0)
        })
        .cloned()
        .collect();
    figure
        .replace_app_control_frames(frames)
        .map_err(|detail| failure(name, detail))?;
    Ok(figure)
}

pub(crate) fn clear_selected_figure(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    mode: AppClearMode,
    name: &'static str,
) -> BuiltinResult<()> {
    work.check()?;
    if !matches!(
        selection.receiver().kind(),
        GraphicsReceiverKind::Figure { .. }
    ) {
        return Err(failure(name, "clear target must be a live app Figure"));
    }
    let (source, kept) = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|source| map_figure_error(name, source))?;
        if state.figure.kind() != FigureKind::Ui
            && (state.ordinary_control_owner != Some(runtime.local_identity())
                || state.figure.app_control_frames().is_empty())
        {
            return Err(failure(
                name,
                "typed clear requires its original app Figure owner",
            ));
        }
        (
            state.figure.snapshot(),
            kept_subtrees(runtime, state, mode, name)?,
        )
    };
    let service = runtime
        .service_ports()
        .require_graphics_presentation(name)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
    let candidate = replacement_figure(&source, kept, mode, name)?;
    let bytes = candidate
        .retained_snapshot_bytes()
        .ok_or_else(|| failure(name, "clear scene retention overflowed"))?;
    let proposal = RuntimeGraphicsSceneProposal::from_property(selection, &source, bytes)?;
    let _scope = runtime.enter();
    service.admit_scene_update(&proposal)?;
    stage_successor_for_flush(runtime, work, service.as_ref(), selection, name)?;

    let handle = selection.figure_handle();
    let receiver = selection.figure_receiver();
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    #[cfg(any(test, all(feature = "gui", not(target_arch = "wasm32"))))]
    let waiters;
    let (mut retired, scene) = {
        let mut guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|source| map_figure_error(name, source))?;
        if !FigureOwner::ptr_eq(&source, &state.figure.snapshot())
            || kept_subtrees(runtime, state, mode, name)? != kept
        {
            return Err(failure(name, "app Figure changed during clear"));
        }
        let mutation = admitted_mutation(runtime, selection, state, name)?;
        work.check()?;
        let state = guard.figures.get_mut(&handle).expect("selected app Figure");
        #[cfg(any(test, all(feature = "gui", not(target_arch = "wasm32"))))]
        let before = receiver_wait::FigureScalarSnapshot::capture(handle, state);
        let mut successor =
            FigureState::new_unowned(handle, state.take_figure_receiver(), candidate);
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        {
            successor.observed_native_position = state.observed_native_position;
        }
        successor.revision = state.revision.wrapping_add(1);
        successor.figure_app_data = std::mem::take(&mut state.figure_app_data);
        successor.ordinary_control_owner = state.ordinary_control_owner;
        #[cfg(target_arch = "wasm32")]
        {
            successor.invocation_owner = state.invocation_owner.take();
        }
        if mode == AppClearMode::Ordinary {
            successor.tag = std::mem::take(&mut state.tag);
            successor.figure_color_order = state.figure_color_order.take();
            successor.app_controls.extend(
                state.app_controls.extract_if(|slot, _| {
                    1_u64.checked_shl(*slot).is_some_and(|bit| kept & bit != 0)
                }),
            );
        }
        let retired = std::mem::replace(state, successor);
        if let Some(mutation) = mutation {
            let recorded =
                mutation.record_successor(receiver, &retired.scene_lease, &state.scene_lease);
            debug_assert!(recorded);
        }
        let scene = RuntimeGraphicsScene {
            receiver: receiver.clone(),
            snapshot: FigureSnapshotEntry {
                handle,
                revision: state.revision,
                scene_lease: state.scene_lease.clone(),
                figure: state.figure.snapshot(),
            },
        };
        #[cfg(any(test, all(feature = "gui", not(target_arch = "wasm32"))))]
        {
            waiters = receiver_wait::latch_figure_property_commit(handle, state, before);
        }
        purge_link_axes_for_figure(&mut guard, handle);
        purge_plot_children_for_figure(&mut guard, handle);
        (retired, scene)
    };
    retirement.arm();
    release_entries(
        runtime,
        retired
            .app_controls
            .drain()
            .map(|(_, entry)| entry)
            .collect(),
    );
    drop(retired);
    #[cfg(any(test, all(feature = "gui", not(target_arch = "wasm32"))))]
    receiver_wait::wake_figure_property_waiters(waiters);
    notify_current_with_kind(&scene, FigureEventKind::Cleared);
    Ok(())
}
