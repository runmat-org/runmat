//! Menu retirement shares the selected Figure's clear transaction.

use super::*;

pub(in super::super::super) struct ClearMenuPlan {
    removal: MenuSubtree,
    roots: Vec<GraphicsReceiverRef>,
    generation: Option<Arc<std::sync::atomic::AtomicBool>>,
    bar: Option<MenuBarFrame>,
}

impl ClearMenuPlan {
    pub(in super::super::super) fn capture(
        runtime: &RuntimeContext,
        guard: &PlotRegistry,
        state: &FigureState,
        figure: &GraphicsPropertySelection,
        remove_hidden: bool,
        name: &'static str,
    ) -> BuiltinResult<Self> {
        if !state.app_menus.entries.is_empty() {
            owned_figure(guard, runtime, figure, name)?;
        }
        if state.app_menus.closing
            || state
                .app_menus
                .entries
                .iter()
                .any(|entry| entry.deletion_reserved)
        {
            return Err(error(
                name,
                "a menu deletion is already active in this Figure",
            ));
        }
        let roots: Vec<_> = state
            .app_menus
            .entries
            .iter()
            .filter(|entry| {
                entry.parent.shares_lease(figure.figure_receiver())
                    && (remove_hidden || entry.fields.visibility == GraphicsHandleVisibility::On)
            })
            .map(|entry| entry.receiver.clone())
            .collect();
        let removal = MenuSubtree(
            roots
                .iter()
                .flat_map(|root| MenuSubtree::capture(state, root).0)
                .collect(),
        );
        let bar = Self::project_bar(state, figure, &removal, name)?;
        Ok(Self {
            removal,
            roots,
            generation: state.app_menus.edit_generation(),
            bar,
        })
    }

    fn project_bar(
        state: &FigureState,
        figure: &GraphicsPropertySelection,
        removal: &MenuSubtree,
        name: &'static str,
    ) -> BuiltinResult<Option<MenuBarFrame>> {
        match prepare_bar(state, figure, removal.remaining(state), name)? {
            MenuBarUpdate::Unchanged => Ok(state.figure.app_menu_bar().cloned()),
            MenuBarUpdate::Replace(bar) => Ok(bar),
        }
    }

    pub(in super::super::super) fn project_into(&self, candidate: &mut Figure) {
        candidate.replace_app_menu_bar(self.bar.clone());
    }

    pub(in super::super::super) fn is_current(&self, state: &FigureState) -> bool {
        !state.app_menus.closing && state.app_menus.unchanged_since(self.generation.as_ref())
    }

    /// A callback can edit an unrelated retained menu. Reproject that tree,
    /// but never expand retirement beyond the original reserved subtrees.
    pub(in super::super::super) fn refresh(
        &mut self,
        runtime: &RuntimeContext,
        guard: &PlotRegistry,
        figure: &GraphicsPropertySelection,
        name: &'static str,
    ) -> BuiltinResult<()> {
        let state = owned_figure(guard, runtime, figure, name)?;
        if state.app_menus.closing
            || self.removal.0.iter().any(|receiver| {
                !state
                    .app_menus
                    .entry(receiver)
                    .is_some_and(|entry| entry.deletion_reserved)
            })
        {
            return Err(error(
                name,
                "the reserved menu clear changed during its callbacks",
            ));
        }
        self.bar = Self::project_bar(state, figure, &self.removal, name)?;
        self.generation = state.app_menus.edit_generation();
        Ok(())
    }

    pub(in super::super::super) fn reserve_callbacks<'a>(
        &self,
        runtime: &'a RuntimeContext,
        work: &CoordinateWork<'_>,
        figure: &GraphicsPropertySelection,
        name: &'static str,
    ) -> BuiltinResult<Option<ReservedMenuClear<'a>>> {
        if self.removal.0.is_empty() {
            return Ok(None);
        }
        let mut guard = registry();
        let state = owned_figure(&guard, runtime, figure, name)?;
        work.check()?;
        if !self.is_current(state) {
            return Err(error(name, "menu tree changed before clear callbacks"));
        }
        let mut callbacks = Vec::new();
        for receiver in &self.removal.0 {
            let entry = state
                .app_menus
                .entry(receiver)
                .filter(|entry| !entry.deletion_reserved)
                .ok_or_else(|| error(name, "menu clear target changed"))?;
            if let Some(action) = entry
                .properties
                .delete
                .as_ref()
                .filter(|action| action.is_callable())
            {
                callbacks.push((receiver.clone(), action.clone()));
            }
        }
        if callbacks.is_empty() {
            return Ok(None);
        }
        let cleanup = self
            .roots
            .iter()
            .cloned()
            .map(|receiver| UnreturnedMenu {
                runtime,
                receiver: Some(receiver),
            })
            .collect();
        let state = guard
            .figures
            .get_mut(&figure.figure_handle())
            .expect("admitted menu Figure");
        state.app_menus.bump_edit_generation();
        for entry in &mut state.app_menus.entries {
            if self.removal.contains(&entry.receiver) {
                entry.deletion_reserved = true;
            }
        }
        Ok(Some(ReservedMenuClear { cleanup, callbacks }))
    }

    pub(in super::super::super) fn transfer(
        self,
        children: &mut PlotChildRegistry,
        previous: &mut FigureState,
        successor: &mut FigureState,
    ) -> ClearedMenuEntries {
        let retired = self.removal.retire(children, previous);
        successor.app_menus = std::mem::take(&mut previous.app_menus);
        successor.app_menus.bump_edit_generation();
        ClearedMenuEntries(retired)
    }
}

pub(in super::super::super) struct ReservedMenuClear<'a> {
    // The existing exact-subtree cleanup also handles a callback error or
    // a dropped invocation. No user callback is retried from Drop.
    cleanup: Vec<UnreturnedMenu<'a>>,
    callbacks: DeletionCallbacks,
}

impl ReservedMenuClear<'_> {
    pub(in super::super::super) async fn run(
        &mut self,
        runtime: &RuntimeContext,
        work: &CoordinateWork<'_>,
        name: &'static str,
    ) -> BuiltinResult<Option<crate::RuntimeError>> {
        run_deletion_callbacks(runtime, work, std::mem::take(&mut self.callbacks), name).await
    }

    pub(in super::super::super) fn committed(mut self) {
        for cleanup in &mut self.cleanup {
            cleanup.receiver = None;
        }
    }
}

pub(in super::super::super) struct ClearedMenuEntries(Vec<Entry>);

impl ClearedMenuEntries {
    pub(in super::super::super) fn release(self, runtime: &RuntimeContext) {
        release_retired_entries(runtime, self.0)
    }
}
