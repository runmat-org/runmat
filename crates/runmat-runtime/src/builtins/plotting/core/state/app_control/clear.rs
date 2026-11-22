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
    if mode == AppClearMode::Ordinary {
        if source.app_grid_axes().any(|(_, placement)| {
            1_u64.checked_shl(placement.parent_slot).is_some_and(|bit| kept & bit != 0)
        }) {
            return Err(failure(name, "selected clear cannot yet preserve chart data inside a protected grid subtree"));
        }
        for table in source.ui_tables().iter().filter(|table| {
            table.grid_placement().is_some_and(|placement| {
                1_u64.checked_shl(placement.parent_slot).is_some_and(|bit| kept & bit != 0)
            })
        }) {
            figure.insert_ui_table(table.clone()).map_err(|detail| failure(name, detail))?;
        }
    }
    Ok(figure)
}

struct ClearCandidate {
    source: FigureOwner,
    kept: u64,
    figure: Figure,
    #[cfg(any(test, feature = "menu-qualification"))]
    menus: app_menu::ClearMenuPlan,
}

fn prepare_clear(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    mode: AppClearMode,
    name: &'static str,
    #[cfg(any(test, feature = "menu-qualification"))] retained_reservation: Option<
        app_menu::ClearMenuPlan,
    >,
) -> BuiltinResult<ClearCandidate> {
    if !matches!(
        selection.receiver().kind(),
        GraphicsReceiverKind::Figure { .. }
    ) {
        return Err(failure(name, "clear target must be a live app Figure"));
    }
    let (source, kept, menus) = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|source| map_figure_error(name, source))?;
        if state.figure.kind() != FigureKind::Ui
            && (state.control_owner != Some(runtime.local_identity())
                || state.figure.app_control_frames().is_empty())
        {
            return Err(failure(
                name,
                "typed clear requires its original app Figure owner",
            ));
        }
        #[cfg(any(test, feature = "menu-qualification"))]
        let menus = if let Some(mut menus) = retained_reservation {
            menus.refresh(runtime, &guard, selection, name)?;
            menus
        } else {
            app_menu::ClearMenuPlan::capture(
                runtime,
                &guard,
                state,
                selection,
                mode == AppClearMode::Reset,
                name,
            )?
        };
        #[cfg(not(any(test, feature = "menu-qualification")))]
        let menus = ();
        let kept = kept_subtrees(runtime, state, mode, name)?;
        #[cfg(any(test, feature = "menu-qualification"))]
        super::lifecycle::require_synchronous_clear_safe(state, kept, name)?;
        (
            state.figure.snapshot(),
            kept,
            menus,
        )
    };
    let figure = replacement_figure(&source, kept, mode, name)?;
    #[cfg(any(test, feature = "menu-qualification"))]
    let figure = {
        let mut figure = figure;
        menus.project_into(&mut figure);
        figure
    };
    #[cfg(not(any(test, feature = "menu-qualification")))]
    let () = menus;
    Ok(ClearCandidate {
        source,
        kept,
        figure,
        #[cfg(any(test, feature = "menu-qualification"))]
        menus,
    })
}

fn admit_clear(
    runtime: &RuntimeContext,
    service: &dyn RuntimeGraphicsPresentationService,
    selection: &GraphicsPropertySelection,
    candidate: &ClearCandidate,
    name: &'static str,
) -> BuiltinResult<()> {
    let bytes = candidate
        .figure
        .retained_snapshot_bytes()
        .ok_or_else(|| failure(name, "clear scene retention overflowed"))?;
    let proposal =
        RuntimeGraphicsSceneProposal::from_property(selection, &candidate.source, bytes)?;
    let _scope = runtime.enter();
    service.admit_scene_update(&proposal)
}

pub(crate) async fn clear_selected_figure(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    mode: AppClearMode,
    name: &'static str,
) -> BuiltinResult<()> {
    work.check()?;
    let candidate = prepare_clear(
        runtime,
        selection,
        mode,
        name,
        #[cfg(any(test, feature = "menu-qualification"))]
        None,
    )?;
    let service = runtime
        .service_ports()
        .require_graphics_presentation(name)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
    admit_clear(runtime, service.as_ref(), selection, &candidate, name)?;
    stage_successor_for_flush(runtime, work, service.as_ref(), selection, name)?;
    #[cfg(any(test, feature = "menu-qualification"))]
    let mut reservation = candidate
        .menus
        .reserve_callbacks(runtime, work, selection, name)?;
    #[cfg(any(test, feature = "menu-qualification"))]
    let (refresh, candidate, first_error) = if let Some(reservation) = reservation.as_mut() {
        let first_error = reservation.run(runtime, work, name).await?;
        let selected = GraphicsPropertySelection::capture(selection.receiver().clone())
            .map_err(|source| map_figure_error(name, source))?;
        let latest = prepare_clear(runtime, &selected, mode, name, Some(candidate.menus))?;
        admit_clear(runtime, service.as_ref(), &selected, &latest, name)?;
        stage_successor_for_flush(runtime, work, service.as_ref(), &selected, name)?;
        (Some(selected), latest, first_error)
    } else {
        (None, candidate, None)
    };
    #[cfg(any(test, feature = "menu-qualification"))]
    let selection = refresh.as_ref().unwrap_or(selection);
    let _scope = runtime.enter();
    let ClearCandidate {
        source,
        kept,
        figure: candidate,
        #[cfg(any(test, feature = "menu-qualification"))]
        menus,
    } = candidate;
    let handle = selection.figure_handle();
    let receiver = selection.figure_receiver();
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    #[cfg(any(test, all(feature = "gui", not(target_arch = "wasm32"))))]
    let waiters;
    #[cfg(any(test, feature = "menu-qualification"))]
    let retired_menus;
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
        #[cfg(any(test, feature = "menu-qualification"))]
        if !menus.is_current(state) {
            return Err(failure(
                name,
                "menu tree changed during selected Figure clear",
            ));
        }
        let mutation = admitted_mutation(runtime, selection, state, name)?;
        work.check()?;
        let PlotRegistry {
            figures,
            plot_children: _plot_children,
            ..
        } = &mut *guard;
        let state = figures.get_mut(&handle).expect("selected app Figure");
        #[cfg(any(test, all(feature = "gui", not(target_arch = "wasm32"))))]
        let before = receiver_wait::FigurePropertyWaitSnapshot::capture(handle, state);
        let mut successor =
            FigureState::new_unowned(handle, state.take_figure_receiver(), candidate);
        #[cfg(any(test, feature = "menu-qualification"))]
        {
            successor.figure_value = state.figure_value.take();
        }
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        {
            successor.observed_native_position = state.observed_native_position;
        }
        successor.revision = state.revision.wrapping_add(1);
        successor.figure_app_data = std::mem::take(&mut state.figure_app_data);
        successor.control_owner = state.control_owner;
        #[cfg(any(test, feature = "menu-qualification"))]
        {
            retired_menus = menus.transfer(_plot_children, state, &mut successor);
        }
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
            let figure = &successor.figure;
            successor.ui_table_receivers.extend(
                state.ui_table_receivers.extract_if(|id, _| {
                    figure.ui_tables().iter().any(|table| table.id() == *id)
                }),
            );
            #[cfg(all(
                not(any(test, feature = "menu-qualification")),
                any(
                    all(feature = "gui", not(target_arch = "wasm32")),
                    all(feature = "plot-web", target_arch = "wasm32")
                )
            ))]
            for entry in successor.app_controls.values_mut() {
                // Retained controls cannot keep an assignment into the
                // retired menu tree of the previous Figure scene.
                entry.context_menu = None;
            }
        }
        state.retire_app_control_receivers();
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
    #[cfg(any(test, feature = "menu-qualification"))]
    {
        if let Some(reservation) = reservation {
            reservation.committed();
        }
        retired_menus.release(runtime);
    }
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
    #[cfg(any(test, feature = "menu-qualification"))]
    if let Some(error) = first_error {
        return Err(error);
    }
    Ok(())
}
