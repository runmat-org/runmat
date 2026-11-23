//! Cross-Figure moves retain the original menu root and its descendants.

use super::super::projection::project_rows_with_slots;
use super::*;

pub(super) struct MoveEdit {
    pub(super) fields: Fields,
    pub(super) roots: UserProperties,
    pub(super) action: ActionEdit,
    pub(super) position: Option<usize>,
}

struct PreparedMove {
    subtree: MenuSubtree,
    slots: Vec<u32>,
    destination: PreparedStructure,
    source: PreparedStructure,
    insertion: usize,
}

pub(super) async fn move_menu(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    source: &GraphicsPropertySelection,
    destination: &GraphicsPropertySelection,
    captured: &CapturedEdit,
    edit: MoveEdit,
    name: &'static str,
) -> BuiltinResult<()> {
    let prepared = {
        let guard = registry();
        work.check()?;
        let old = owned_figure(&guard, runtime, source, name)?;
        let root = unchanged_edited_entry(old, source, captured, name)?;
        let new = check_parent(&guard, runtime, destination, captured.role, name)?;
        let subtree = MenuSubtree::capture(old, source.receiver());
        let slots = (0..MAX_MENU_ITEMS)
            .filter(|&slot| !new.app_menus.uses_slot(slot))
            .take(subtree.0.len())
            .collect::<Vec<_>>();
        if slots.len() != subtree.0.len() {
            return Err(error(name, "destination Figure menu limit reached"));
        }
        let insertion = position_insertion(new, destination.receiver(), edit.position, None, name)?
            .unwrap_or(new.app_menus.entries.len());
        let (before, after) = new.app_menus.entries.split_at(insertion);
        let source_bar = prepare_bar(old, source, subtree.remaining(old), name)?;
        let destination_rows = project_rows_with_slots(
            destination.figure_receiver(),
            before
                .iter()
                .map(|entry| (entry, entry.slot))
                .chain(
                    old.app_menus
                        .entries
                        .iter()
                        .filter(|entry| subtree.contains(&entry.receiver))
                        .zip(slots.iter().copied()),
                )
                .chain(after.iter().map(|entry| (entry, entry.slot))),
            Some(ProjectedEdit {
                receiver: source.receiver(),
                parent: destination.receiver(),
                fields: &edit.fields,
                has_callback: edit.action.changed_visibility(root.callback.is_some()),
            }),
            name,
        )?;
        let destination_bar = finish_bar(new, destination, destination_rows, name)?;
        PreparedMove {
            subtree,
            slots,
            insertion,
            destination: PreparedStructure::capture(
                new,
                destination_bar,
                super::super::context::assigned_ancestor(
                    &guard.plot_children,
                    new,
                    destination.receiver(),
                ),
            ),
            // Even an unattached menu might have been opened programmatically.
            // The source scene is always retired in the commit below.
            source: PreparedStructure::capture(
                old,
                source_bar,
                super::super::context::assigned_ancestor(
                    &guard.plot_children,
                    old,
                    source.receiver(),
                ) && runtime.service_ports().graphics_presentation().is_some(),
            ),
        }
    };
    let PreparedMove {
        subtree,
        slots,
        destination: prepared_destination,
        source: prepared_source,
        insertion,
    } = prepared;
    let admitted_source = admit_structure(runtime, work, source, prepared_source, name)?;
    let admitted_destination =
        admit_structure(runtime, work, destination, prepared_destination, name)?;
    let MoveEdit {
        fields,
        roots,
        action,
        ..
    } = edit;
    let clear = matches!(&action, ActionEdit::Clear);
    let apply = |callback: Option<Option<activation::MenuCallback>>| {
        let mut moved = Vec::new();
        moved
            .try_reserve_exact(slots.len())
            .map_err(|_| error(name, "cannot reserve the selected menu subtree"))?;
        let mut guard = registry();
        work.check()?;
        let old = owned_figure(&guard, runtime, source, name)?;
        if !FigureOwner::ptr_eq(&old.figure.snapshot(), &admitted_source.source)
            || !old
                .app_menus
                .unchanged_since(admitted_source.generation.as_ref())
        {
            return Err(error(
                name,
                "source Figure or menu tree changed before reparenting",
            ));
        }
        let predecessor = old.scene_lease.clone();
        let new = check_parent(&guard, runtime, destination, captured.role, name)?;
        if !FigureOwner::ptr_eq(&new.figure.snapshot(), &admitted_destination.source)
            || !new
                .app_menus
                .unchanged_since(admitted_destination.generation.as_ref())
        {
            return Err(error(
                name,
                "destination Figure or menu tree changed before reparenting",
            ));
        }
        guard
            .figures
            .get_mut(&destination.figure_handle())
            .expect("admitted destination")
            .app_menus
            .entries
            .try_reserve(slots.len())
            .map_err(|_| error(name, "cannot reserve the destination menu tree"))?;

        // Keep both trees under the same registry write. There is no await,
        // host operation, or fallible action after extracting the subtree.
        get_state_mut(&mut guard, source.figure_handle());
        let PlotRegistry {
            figures,
            plot_children,
            ..
        } = &mut *guard;
        let old = figures
            .get_mut(&source.figure_handle())
            .expect("admitted source");
        old.app_menus.bump_edit_generation();
        super::super::context::detach_removed(plot_children, old, |receiver| {
            subtree.contains(receiver)
        });
        moved.extend(
            old.app_menus
                .entries
                .extract_if(.., |entry| subtree.contains(&entry.receiver)),
        );
        let (service, old_scene) = if let Some((service, candidate)) = admitted_source.presentation
        {
            (
                Some(service),
                app_control::publish_with_successor(
                    old,
                    candidate,
                    source.figure_handle(),
                    source.figure_receiver(),
                    None,
                    &predecessor,
                ),
            )
        } else {
            old.revision = old.revision.wrapping_add(1);
            (
                None,
                crate::context::RuntimeGraphicsScene {
                    receiver: source.figure_receiver().clone(),
                    snapshot: FigureSnapshotEntry {
                        handle: source.figure_handle(),
                        revision: old.revision,
                        scene_lease: old.scene_lease.clone(),
                        figure: old.figure.snapshot(),
                    },
                },
            )
        };
        let predecessor = destination.scene_lease();
        let new = if admitted_destination.presentation.is_some() {
            get_state_mut(&mut guard, destination.figure_handle())
        } else {
            guard
                .figures
                .get_mut(&destination.figure_handle())
                .expect("admitted destination")
        };
        new.app_menus.bump_edit_generation();
        let mut old_roots = UserProperties::default();
        let mut old_callback = None;
        let mut edit = Some((fields, roots, callback));
        for (entry, slot) in moved.iter_mut().zip(slots) {
            entry.slot = slot;
            if entry.receiver.shares_lease(source.receiver()) {
                let (fields, roots, callback) = edit.take().expect("one selected menu root");
                entry.parent = destination.receiver().clone();
                entry.fields = fields;
                old_roots = roots.replace_present(&mut entry.properties);
                old_callback =
                    callback.and_then(|next| std::mem::replace(&mut entry.callback, next));
            }
            entry
                .lifetime
                .move_menu(destination.figure_handle().as_u32());
        }
        drop(new.app_menus.entries.splice(insertion..insertion, moved));
        let new_update = admitted_destination.presentation.map(|(service, figure)| {
            let scene = app_control::publish_with_successor(
                new,
                figure,
                destination.figure_handle(),
                destination.figure_receiver(),
                None,
                predecessor,
            );
            (service, scene)
        });
        Ok((old_roots, old_callback, service, old_scene, new_update))
    };

    let (old_roots, old_callback, service, old_scene, new_update) = match action {
        ActionEdit::Replace(action) => {
            action.install(source.receiver(), |callback| apply(Some(Some(callback))))?
        }
        ActionEdit::Unchanged | ActionEdit::Clear => apply(clear.then_some(None))?,
    };
    drop(old_roots);
    if clear && old_callback.is_some() {
        if let Some(queue) = runtime
            .service_ports()
            .graphics_callback_queue()
            .and_then(|queue| queue.upgrade())
        {
            queue.clear_graphics_property_response(
                source.receiver(),
                activation::callback_property(captured.role).1,
            );
        }
    }
    drop(old_callback);
    let old_result = if let Some(service) = service {
        app_control::complete_update(runtime, work, Some((service, old_scene)), false).await
    } else {
        app_control::notify_current(&old_scene);
        Ok(())
    };
    // Both trees are already committed; give each admitted surface its real
    // presentation result. A canceled invocation cannot present new effects.
    let new_result = app_control::complete_update(runtime, work, new_update, false).await;
    old_result.and(new_result)
}
