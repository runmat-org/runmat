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

fn kept_slot(kept: u64, slot: u32) -> bool {
    1_u64.checked_shl(slot).is_some_and(|bit| kept & bit != 0)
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
    figure.position_explicit = source.position_explicit;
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
        .filter(|frame| kept_slot(kept, frame.slot))
        .cloned()
        .collect();
    figure
        .replace_app_control_frames(frames)
        .map_err(|detail| failure(name, detail))?;
    if mode == AppClearMode::Ordinary {
        for table in source.ui_tables().iter().filter(|table| {
            table
                .grid_placement()
                .is_some_and(|placement| kept_slot(kept, placement.parent_slot))
        }) {
            figure
                .insert_ui_table(table.clone())
                .map_err(|detail| failure(name, detail))?;
        }
    }
    Ok(figure)
}

struct ClearSource {
    source: FigureOwner,
    kept: u64,
    grid_axes: Vec<usize>,
    active_axes: usize,
    #[cfg(any(test, feature = "app-ui"))]
    menus: app_menu::ClearMenuPlan,
}

struct ClearCandidate {
    source: ClearSource,
    figure: Figure,
    retained_plot_remap: Option<Vec<Option<usize>>>,
}

#[cfg(any(test, feature = "app-ui"))]
struct ClearRefresh<'a> {
    menus: app_menu::ClearMenuPlan,
    menus_reserved: bool,
    controls: &'a lifecycle::ClearReservation,
}

fn validate_retained_axes(
    state: &FigureState,
    runtime: &RuntimeContext,
    axes: &[usize],
    name: &'static str,
) -> BuiltinResult<()> {
    for &index in axes {
        app_axes::grid_child_value(state, index, runtime, name)?;
        let layout = state.axes_receivers[&index]
            .layout
            .as_ref()
            .expect("retained grid axes");
        if app_axes::layout_cell_in_state(state, index, &layout.receiver).is_none() {
            return Err(failure(name, "protected grid axes lost their exact layout"));
        }
    }
    Ok(())
}

fn transfer_retained_axes(axes: &[usize], previous: &mut FigureState, successor: &mut FigureState) {
    let retained = |index: &usize| axes.contains(index);
    successor.active_axes = successor.figure.active_axes_index;
    successor.axes_receivers.extend(
        previous
            .axes_receivers
            .extract_if(|index, _| retained(index)),
    );
    successor.line_style_cycles.extend(
        previous
            .line_style_cycles
            .extract_if(|index, _| retained(index)),
    );
    successor.line_color_cycles.extend(
        previous
            .line_color_cycles
            .extract_if(|index, _| retained(index)),
    );
    successor.zoom_axes_modes.extend(
        previous
            .zoom_axes_modes
            .extract_if(|index, _| retained(index)),
    );
    successor.zoom_baselines.extend(
        previous
            .zoom_baselines
            .extract_if(|index, _| retained(index)),
    );
    successor.pan_axes_modes.extend(
        previous
            .pan_axes_modes
            .extract_if(|index, _| retained(index)),
    );
    successor.optimization_plots.extend(
        previous
            .optimization_plots
            .extract_if(|(index, _), _| retained(index)),
    );
}

fn capture_clear(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
    mode: AppClearMode,
    name: &'static str,
    #[cfg(any(test, feature = "app-ui"))] refresh: Option<ClearRefresh<'_>>,
) -> BuiltinResult<ClearSource> {
    if !matches!(
        selection.receiver().kind(),
        GraphicsReceiverKind::Figure { .. }
    ) {
        return Err(failure(name, "clear target must be a live app Figure"));
    }
    let (source, kept, grid_axes, active_axes, menus) = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|source| map_figure_error(name, source))?;
        if !state
            .figure_value
            .as_ref()
            .is_some_and(|token| token.is_visible_to(Some(runtime)))
            && state.figure.kind() != FigureKind::Ui
            && (state.control_owner != Some(runtime.local_identity())
                || state.figure.app_control_frames().is_empty())
        {
            return Err(failure(
                name,
                "clear requires the session that owns the Figure",
            ));
        }
        #[cfg(any(test, feature = "app-ui"))]
        let (menus, kept) = match refresh {
            Some(ClearRefresh {
                mut menus,
                menus_reserved,
                controls,
            }) => {
                menus.refresh(runtime, &guard, selection, menus_reserved, name)?;
                (menus, controls.kept(state, runtime, name)?)
            }
            None => (
                app_menu::ClearMenuPlan::capture(
                    runtime,
                    &guard,
                    state,
                    selection,
                    mode == AppClearMode::Reset,
                    name,
                )?,
                kept_subtrees(runtime, state, mode, name)?,
            ),
        };
        #[cfg(not(any(test, feature = "app-ui")))]
        let (menus, kept) = ((), kept_subtrees(runtime, state, mode, name)?);
        let grid_axes: Vec<_> = state
            .figure
            .app_grid_axes()
            .filter_map(|(index, placement)| {
                kept_slot(kept, placement.parent_slot).then_some(index)
            })
            .collect();
        validate_retained_axes(state, runtime, &grid_axes, name)?;
        (
            state.figure.snapshot(),
            kept,
            grid_axes,
            state.active_axes,
            menus,
        )
    };
    #[cfg(not(any(test, feature = "app-ui")))]
    let () = menus;
    Ok(ClearSource {
        source,
        kept,
        grid_axes,
        active_axes,
        #[cfg(any(test, feature = "app-ui"))]
        menus,
    })
}

fn admit_clear_scene(
    runtime: &RuntimeContext,
    service: &dyn RuntimeGraphicsPresentationService,
    selection: &GraphicsPropertySelection,
    source: &FigureOwner,
    bytes: usize,
) -> BuiltinResult<()> {
    let proposal = RuntimeGraphicsSceneProposal::from_property(selection, source, bytes)?;
    let _scope = runtime.enter();
    service.admit_scene_update(&proposal)
}

fn staged_clear(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    source: ClearSource,
    mode: AppClearMode,
    name: &'static str,
) -> BuiltinResult<ClearCandidate> {
    let original = &source.source;
    // A headless session retains ordinary plots in its registry. Clearing
    // them still uses the same ownership, retirement and commit checks.
    let ports = runtime.service_ports();
    let service = if original.kind() == FigureKind::Ui
        || !original.app_control_frames().is_empty()
        || original.app_menu_bar().is_some()
    {
        Some(
            ports
                .require_graphics_presentation(name)
                .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?,
        )
    } else {
        ports.graphics_presentation()
    };
    let (figure, retained_plot_remap, prior_admission) = if source.grid_axes.is_empty() {
        (
            replacement_figure(original, source.kept, mode, name)?,
            None,
            None,
        )
    } else {
        // Plot payloads can be large. Quote the immutable source before
        // cloning it, then compact only the admitted candidate.
        let active = if source.grid_axes.contains(&source.active_axes) {
            source.active_axes
        } else {
            source.grid_axes[0]
        };
        let remove: Vec<_> = original
            .app_grid_axes()
            .map(|(index, _)| index)
            .filter(|index| !source.grid_axes.contains(index))
            .collect();
        let bytes = original
            .grid_clear_retention_upper_bound(active, remove.len())
            .ok_or_else(|| failure(name, "clear scene retention overflowed"))?;
        if let Some(service) = service {
            admit_clear_scene(runtime, service.as_ref(), selection, original, bytes)?;
        }
        work.check()?;
        let mut figure = original.as_ref().clone();
        if figure.active_axes_index != active {
            figure.set_active_axes_index(active);
        }
        let remap = figure.clear_axes_children(&remove, true, |_, _| false);
        for index in remove {
            figure.retire_axes(index);
        }
        let mut frames: Vec<_> = figure
            .app_control_frames()
            .iter()
            .filter(|frame| kept_slot(source.kept, frame.slot))
            .cloned()
            .collect();
        figure.prune_ui_table_grid_children(&frames);
        // Direct Figure Tables are unprotected, even if an unrelated Grid
        // remains. Their displayed frames and live handles retire together.
        figure.remove_direct_ui_tables();
        figure.reconcile_app_grid_order(&mut frames);
        figure
            .replace_app_control_frames(frames)
            .map_err(|detail| failure(name, detail))?;
        figure.clear_sg_title();
        figure.set_sg_title_style(Default::default());
        figure.replace_app_menu_bar(None);
        (figure, Some(remap.plots), Some(bytes))
    };
    #[cfg(any(test, feature = "app-ui"))]
    let figure = {
        let mut figure = figure;
        source.menus.project_into(&mut figure);
        figure
    };
    let bytes = figure
        .retained_snapshot_bytes()
        .ok_or_else(|| failure(name, "clear scene retention overflowed"))?;
    if let Some(admitted) = prior_admission {
        if bytes > admitted {
            return Err(failure(
                name,
                "retained grid scene exceeds the admitted clear bound",
            ));
        }
    } else if let Some(service) = service {
        admit_clear_scene(runtime, service.as_ref(), selection, original, bytes)?;
    }
    if let Some(service) = service {
        stage_successor_for_flush(runtime, work, service.as_ref(), selection, name)?;
    }
    Ok(ClearCandidate {
        source,
        figure,
        retained_plot_remap,
    })
}

pub(crate) async fn clear_selected_figure(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    mode: AppClearMode,
    name: &'static str,
) -> BuiltinResult<()> {
    work.check()?;
    let source = capture_clear(
        runtime,
        selection,
        mode,
        name,
        #[cfg(any(test, feature = "app-ui"))]
        None,
    )?;
    let candidate = staged_clear(runtime, work, selection, source, mode, name)?;
    #[cfg(any(test, feature = "app-ui"))]
    let (mut menu_reservation, mut control_reservation) = {
        let mut guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|source| map_figure_error(name, source))?;
        if !FigureOwner::ptr_eq(&candidate.source.source, &state.figure.snapshot())
            || kept_subtrees(runtime, state, mode, name)? != candidate.source.kept
            || !candidate.source.menus.is_current(state)
        {
            return Err(failure(name, "Figure changed before clear callbacks"));
        }
        let controls = lifecycle::FigureDeletion::capture_removing(
            runtime,
            selection,
            state,
            |slot| !kept_slot(candidate.source.kept, slot),
            name,
        )?;
        work.check_invocation()?;
        let menus = candidate
            .source
            .menus
            .reserve_callbacks(runtime, &mut guard, selection, name)?;
        let controls = (menus.is_some() || controls.has_callbacks()).then(|| {
            let state = guard
                .figures
                .get_mut(&selection.figure_handle())
                .expect("selected Figure");
            controls.reserve_for_clear(state, selection.figure_receiver())
        });
        (menus, controls)
    };
    #[cfg(any(test, feature = "app-ui"))]
    let (refresh, candidate, first_error) = if let Some(controls) = control_reservation.as_mut() {
        let menu_error = if let Some(menus) = menu_reservation.as_mut() {
            menus.run(runtime, work, name).await?
        } else {
            None
        };
        let control_error = controls.run(runtime, work, name).await?;
        let selected = GraphicsPropertySelection::capture(selection.receiver().clone())
            .map_err(|source| map_figure_error(name, source))?;
        let latest = capture_clear(
            runtime,
            &selected,
            mode,
            name,
            Some(ClearRefresh {
                menus: candidate.source.menus,
                menus_reserved: menu_reservation.is_some(),
                controls,
            }),
        )?;
        let latest = staged_clear(runtime, work, &selected, latest, mode, name)?;
        (Some(selected), latest, menu_error.or(control_error))
    } else {
        (None, candidate, None)
    };
    #[cfg(any(test, feature = "app-ui"))]
    let selection = refresh.as_ref().unwrap_or(selection);
    let _scope = runtime.enter();
    let ClearCandidate {
        source:
            ClearSource {
                source,
                kept,
                grid_axes,
                active_axes,
                #[cfg(any(test, feature = "app-ui"))]
                menus,
            },
        figure: candidate,
        retained_plot_remap,
    } = candidate;
    let handle = selection.figure_handle();
    let receiver = selection.figure_receiver();
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    #[cfg(any(test, all(feature = "gui", not(target_arch = "wasm32"))))]
    let waiters;
    #[cfg(any(test, feature = "app-ui"))]
    let retired_menus;
    work.check()?;
    let (mut retired, scene) = {
        let mut guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|source| map_figure_error(name, source))?;
        let check_kept = || kept_subtrees(runtime, state, mode, name);
        #[cfg(any(test, feature = "app-ui"))]
        let current_kept = control_reservation
            .as_ref()
            .map_or_else(check_kept, |controls| controls.kept(state, runtime, name))?;
        #[cfg(not(any(test, feature = "app-ui")))]
        let current_kept = check_kept()?;
        if !FigureOwner::ptr_eq(&source, &state.figure.snapshot())
            || current_kept != kept
            || (!grid_axes.is_empty() && active_axes != state.active_axes)
        {
            return Err(failure(name, "app Figure changed during clear"));
        }
        #[cfg(any(test, feature = "app-ui"))]
        if !menus.is_current(state) {
            return Err(failure(
                name,
                "menu tree changed during selected Figure clear",
            ));
        }
        validate_retained_axes(state, runtime, &grid_axes, name)?;
        let mutation = admitted_mutation(runtime, selection, state, name)?;
        work.check_invocation()?;
        let PlotRegistry {
            figures,
            plot_children,
            ..
        } = &mut *guard;
        let state = figures.get_mut(&handle).expect("selected app Figure");
        #[cfg(any(test, all(feature = "gui", not(target_arch = "wasm32"))))]
        let before = receiver_wait::FigurePropertyWaitSnapshot::capture(handle, state);
        let mut successor =
            FigureState::new_with_prepared_scene(handle, state.take_figure_receiver(), candidate);
        successor.figure_value = state.figure_value.take();
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        {
            successor.observed_native_position = state.observed_native_position;
        }
        successor.revision = state.revision.wrapping_add(1);
        successor.figure_app_data = std::mem::take(&mut state.figure_app_data);
        successor.user_data = state.user_data.take();
        successor.units = state.units;
        successor.control_owner = state.control_owner;
        successor.session_owner = state.session_owner;
        #[cfg(any(test, feature = "app-ui"))]
        {
            retired_menus = menus.transfer(plot_children, state, &mut successor);
        }
        #[cfg(target_arch = "wasm32")]
        {
            successor.invocation_owner = state.invocation_owner.take();
        }
        if mode == AppClearMode::Ordinary {
            successor.tag = std::mem::take(&mut state.tag);
            successor.figure_color_order = state.figure_color_order.take();
            successor.app_controls.extend(
                state
                    .app_controls
                    .extract_if(|slot, _| kept_slot(kept, *slot)),
            );
            let figure = &successor.figure;
            successor.ui_table_receivers.extend(
                state
                    .ui_table_receivers
                    .extract_if(|id, _| figure.ui_tables().iter().any(|table| table.id() == *id)),
            );
            #[cfg(all(
                not(any(test, feature = "app-ui")),
                any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host)
            ))]
            for entry in successor.app_controls.values_mut() {
                // Retained controls cannot keep an assignment into the
                // retired menu tree of the previous Figure scene.
                entry.context_menu = None;
            }
        }
        if let Some(remap) = &retained_plot_remap {
            transfer_retained_axes(&grid_axes, state, &mut successor);
            clear_axes::retain_registered_axes_children(plot_children, handle, &grid_axes, remap);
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
        graphics_receiver::forget_axes_aliases(&mut guard, &retired);
        if retained_plot_remap.is_some() {
            retain_figure_link_axes(&mut guard, handle, |index| grid_axes.contains(&index));
        } else {
            purge_link_axes_for_figure(&mut guard, handle);
            purge_plot_children_for_figure(&mut guard, handle);
        }
        (retired, scene)
    };
    retirement.arm();
    #[cfg(any(test, feature = "app-ui"))]
    {
        if let Some(reservation) = menu_reservation {
            reservation.committed();
        }
        if let Some(reservation) = control_reservation {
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
    #[cfg(any(test, feature = "app-ui"))]
    if let Some(error) = first_error {
        return Err(error);
    }
    Ok(())
}
