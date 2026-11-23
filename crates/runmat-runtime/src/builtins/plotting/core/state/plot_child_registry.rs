//! One owning registry for compatibility child state and exact object leases.

use super::{decoration::DecorationLocation, AppData, PlotChildHandleState, PlotDecoration};
use runmat_value::GraphicsReceiverRef;
use std::collections::HashMap;
use std::sync::Arc;

/// The state and optional exact receiver have one lifecycle. A numeric key
/// alone cannot authenticate either the chart or a callback Target.
#[derive(Debug)]
pub(super) struct PlotChildEntry {
    pub(super) state: Arc<PlotChildHandleState>,
    pub(super) receiver: Option<GraphicsReceiverRef>,
    pub(super) value: Option<super::callbacks::GraphicsValueToken>,
    pub(super) app_data: AppData,
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    pub(super) context: super::app_menu::LineContextState,
}

impl PlotChildEntry {
    fn new(state: PlotChildHandleState) -> Self {
        Self {
            state: Arc::new(state),
            receiver: None,
            value: None,
            app_data: AppData::default(),
            #[cfg(any(
                test,
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            context: Default::default(),
        }
    }
}

#[allow(clippy::large_enum_variant)]
pub(super) enum PlotChildEdit {
    Keep,
    Remove,
    Replace(PlotChildHandleState),
}

enum PreparedPlotChildEdit {
    Remove(u64),
    Replace(u64, Arc<PlotChildHandleState>),
}

/// The exclusive borrow binds these edits to this registry occurrence and
/// prevents intervening publication or revocation before commit.
pub(super) struct PreparedPlotChildEdits<'a> {
    registry: &'a mut PlotChildRegistry,
    edits: Vec<PreparedPlotChildEdit>,
}

impl PreparedPlotChildEdits<'_> {
    /// State and retirement storage were prepared before any scene mutation.
    /// Surviving entries retain their exact receiver and application data.
    pub(super) fn commit(mut self) {
        for edit in self.edits.drain(..) {
            match edit {
                PreparedPlotChildEdit::Remove(id) => {
                    self.registry.remove(id);
                }
                PreparedPlotChildEdit::Replace(id, replacement) => {
                    let entry = self
                        .registry
                        .entries
                        .get_mut(&id)
                        .expect("exclusively prepared child");
                    let previous = std::mem::replace(&mut entry.state, replacement);
                    self.registry.retired.push(PlotChildEntry {
                        state: previous,
                        receiver: None,
                        value: None,
                        app_data: AppData::default(),
                        #[cfg(any(
                            test,
                            all(feature = "gui", not(target_arch = "wasm32")),
                            all(feature = "plot-web", target_arch = "wasm32")
                        ))]
                        context: Default::default(),
                    });
                }
            }
        }
    }
}

impl Drop for PreparedPlotChildEdits<'_> {
    fn drop(&mut self) {
        // Rejected/cancelled replacement payloads follow the same deferred
        // destruction owner as displaced states, outside the registry lock.
        for edit in self.edits.drain(..) {
            if let PreparedPlotChildEdit::Replace(_, state) = edit {
                self.registry.retired.push(PlotChildEntry {
                    state,
                    receiver: None,
                    value: None,
                    app_data: AppData::default(),
                    #[cfg(any(
                        test,
                        all(feature = "gui", not(target_arch = "wasm32")),
                        all(feature = "plot-web", target_arch = "wasm32")
                    ))]
                    context: Default::default(),
                });
            }
        }
    }
}

/// Removed entries are parked until the outer plot registry guard has retired.
#[derive(Default)]
pub(super) struct PlotChildRegistry {
    pub(super) entries: HashMap<u64, PlotChildEntry>,
    pub(super) retired: Vec<PlotChildEntry>,
    decoration_ids: HashMap<DecorationLocation, u64>,
}

impl PlotChildRegistry {
    /// Stage a complete edit set without changing live entries. Dropping the
    /// preparation, or rejecting any child, leaves every entry unchanged.
    /// Ordinary host allocation and payload copying finish here; this does
    /// not provide finite-resource admission.
    pub(super) fn prepare_edits<E>(
        &mut self,
        mut prepare: impl FnMut(&PlotChildHandleState) -> Result<PlotChildEdit, E>,
    ) -> Result<PreparedPlotChildEdits<'_>, E> {
        let mut prepared = PreparedPlotChildEdits {
            registry: self,
            edits: Vec::new(),
        };
        for (&id, entry) in &prepared.registry.entries {
            match prepare(entry.state.as_ref())? {
                PlotChildEdit::Keep => {}
                PlotChildEdit::Remove => {
                    prepared.registry.retired.reserve(prepared.edits.len() + 1);
                    prepared.edits.push(PreparedPlotChildEdit::Remove(id));
                }
                PlotChildEdit::Replace(state) => {
                    prepared.registry.retired.reserve(prepared.edits.len() + 1);
                    prepared
                        .edits
                        .push(PreparedPlotChildEdit::Replace(id, Arc::new(state)));
                }
            }
        }
        Ok(prepared)
    }
    pub(super) fn insert(&mut self, id: u64, state: PlotChildHandleState) {
        let receiver = super::graphics_receiver::issue_graphics_receiver(
            runmat_value::GraphicsReceiverKind::PlotChild { id },
        )
        .expect("native chart receiver identity space exhausted");
        self.insert_issued(id, state, receiver);
    }

    pub(super) fn insert_issued(
        &mut self,
        id: u64,
        state: PlotChildHandleState,
        receiver: GraphicsReceiverRef,
    ) {
        assert!(
            super::receiver_alias::is_chart_alias(id),
            "invalid native chart alias"
        );
        assert_eq!(
            receiver.kind(),
            runmat_value::GraphicsReceiverKind::PlotChild { id }
        );
        let mut entry = PlotChildEntry::new(state);
        entry.receiver = Some(receiver);
        if let Some(previous) = self.entries.insert(id, entry) {
            self.retired.push(previous);
        }
    }

    pub(super) fn insert_decoration(
        &mut self,
        id: u64,
        decoration: PlotDecoration,
        receiver: GraphicsReceiverRef,
    ) {
        let location = decoration.location();
        let mut entry = PlotChildEntry::new(PlotChildHandleState::Decoration(decoration));
        entry.receiver = Some(receiver);
        let previous = self.entries.insert(id, entry);
        debug_assert!(previous.is_none());
        self.decoration_ids.insert(location, id);
    }

    pub(super) fn decoration_id(&self, location: &DecorationLocation) -> Option<u64> {
        self.decoration_ids.get(location).copied()
    }

    pub(super) fn remove(&mut self, id: u64) {
        if let Some(entry) = self.entries.remove(&id) {
            forget_decoration(&mut self.decoration_ids, &entry);
            self.retired.push(entry);
        }
    }

    pub(super) fn get(&self, id: &u64) -> Option<&PlotChildHandleState> {
        self.entries.get(id).map(|entry| entry.state.as_ref())
    }

    pub(super) fn get_mut(&mut self, id: &u64) -> Option<&mut PlotChildHandleState> {
        self.entries
            .get_mut(id)
            .map(|entry| Arc::make_mut(&mut entry.state))
    }

    /// Publish a prepared complete state without copying the old payload only
    /// to overwrite it. The exact receiver stays on the live entry.
    pub(super) fn replace_if(
        &mut self,
        id: u64,
        predicate: impl FnOnce(&PlotChildHandleState) -> bool,
        replacement: PlotChildHandleState,
    ) -> bool {
        let Some(entry) = self
            .entries
            .get_mut(&id)
            .filter(|entry| predicate(entry.state.as_ref()))
        else {
            return false;
        };
        let previous = std::mem::replace(&mut entry.state, Arc::new(replacement));
        // Park only the displaced payload; no receiver is retired or minted.
        self.retired.push(PlotChildEntry {
            state: previous,
            receiver: None,
            value: None,
            app_data: AppData::default(),
            #[cfg(any(
                test,
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            context: Default::default(),
        });
        true
    }

    pub(super) fn values(&self) -> impl Iterator<Item = &PlotChildHandleState> {
        self.entries.values().map(|entry| entry.state.as_ref())
    }

    /// Inspect borrowed state before making only the selected entry writable.
    pub(super) fn find_mut(
        &mut self,
        mut predicate: impl FnMut(&PlotChildHandleState) -> bool,
    ) -> Option<&mut PlotChildHandleState> {
        self.entries
            .values_mut()
            .find(|entry| predicate(entry.state.as_ref()))
            .map(|entry| Arc::make_mut(&mut entry.state))
    }

    pub(super) fn for_each_mut_where(
        &mut self,
        mut predicate: impl FnMut(&PlotChildHandleState) -> bool,
        mut update: impl FnMut(&mut PlotChildHandleState),
    ) {
        for entry in self.entries.values_mut() {
            if predicate(entry.state.as_ref()) {
                update(Arc::make_mut(&mut entry.state));
            }
        }
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (&u64, &PlotChildHandleState)> {
        self.entries
            .iter()
            .map(|(id, entry)| (id, entry.state.as_ref()))
    }

    pub(super) fn retain(&mut self, mut keep: impl FnMut(&u64, &PlotChildHandleState) -> bool) {
        for (_, entry) in self
            .entries
            .extract_if(|id, entry| !keep(id, entry.state.as_ref()))
        {
            forget_decoration(&mut self.decoration_ids, &entry);
            self.retired.push(entry);
        }
    }

    /// Only selected entries may copy retained state. Other charts are inspected
    /// by reference, including when an immutable property snapshot is pending.
    pub(super) fn retain_mut_where(
        &mut self,
        mut predicate: impl FnMut(&PlotChildHandleState) -> bool,
        mut keep: impl FnMut(&u64, &mut PlotChildHandleState) -> bool,
    ) {
        for (_, entry) in self.entries.extract_if(|id, entry| {
            predicate(entry.state.as_ref()) && !keep(id, Arc::make_mut(&mut entry.state))
        }) {
            forget_decoration(&mut self.decoration_ids, &entry);
            self.retired.push(entry);
        }
    }

    #[cfg(test)]
    pub(super) fn clear(&mut self) {
        self.decoration_ids.clear();
        self.retired
            .extend(self.entries.drain().map(|(_, entry)| entry));
    }
}

fn forget_decoration(ids: &mut HashMap<DecorationLocation, u64>, entry: &PlotChildEntry) {
    if let PlotChildHandleState::Decoration(decoration) = entry.state.as_ref() {
        ids.remove(&decoration.location());
    }
}
