//! Constrained insertion uses the shared insertion owner. Its checked edit
//! trace supplies the exact changed quality inventory, including legalization.
use super::*;

impl WorkingTrial<'_, '_> {
    pub(in crate::cdt) fn insert_constrained(
        &mut self,
        node: DelaunayVolumeNode,
        options: impl Into<VolumeStateOptions>,
        cancellation: &dyn MeshingCancellationSignal,
    ) -> Result<(), VolumeStateError> {
        let options = options.into();
        let trace_start = self.topology.active_edits().len();
        crate::cdt::insertion::insert_delaunay_volume_node_into_mutation_with_prepared_barriers_from_hint(
            &mut self.topology, node, self.prepared.protected_facets(), false,
            None, options.insertion, cancellation,
        ).map_err(insertion_error)?;
        self.update_insertion_quality(trace_start, cancellation)
    }

    pub(in crate::cdt) fn insert_prepared(
        &mut self,
        insertion: crate::cdt::insertion::PreparedInsertion,
        options: impl Into<VolumeStateOptions>,
        cancellation: &dyn MeshingCancellationSignal,
    ) -> Result<(), VolumeStateError> {
        let options = options.into();
        let trace_start = self.topology.active_edits().len();
        crate::cdt::insertion::apply_prepared_delaunay_volume_node_insertion(
            &mut self.topology,
            insertion,
            self.prepared.protected_facets(),
            true,
            options.insertion,
            cancellation,
        )
        .map_err(insertion_error)?;
        self.update_insertion_quality(trace_start, cancellation)
    }

    /// The progress facts [`Self::insert_prepared`] would leave for `insertion`, computed from the
    /// planned cavity replacement and the planned quality records without changing a cell or a
    /// quality record. `None` when the plan is not exact (a legalization flip may follow, the
    /// admitted-repair step would run, or the application or quality update would fail or has
    /// no comparison target); the caller then applies the trial. The node is appended inside a
    /// nested trial for the planned topology to read, and removed again.
    pub(in crate::cdt) fn plan_prepared(
        &mut self,
        insertion: &crate::cdt::insertion::PreparedInsertion,
        options: impl Into<VolumeStateOptions>,
        cancellation: &dyn MeshingCancellationSignal,
    ) -> Option<crate::cdt::volume_quality::working::PlannedProgress> {
        let options = options.into();
        let protected = self.prepared.protected_facets();
        crate::cdt::insertion::check_prepared_delaunay_volume_node_insertion(
            &self.topology,
            insertion,
            protected,
            options.insertion,
        )
        .ok()?;
        let mut probe = self.topology.cavity_trial();
        let inserted = probe.append_node(insertion.node).ok()?;
        let planned = crate::cdt::insertion::plan_prepared_delaunay_volume_node_insertion(
            &probe,
            insertion,
            inserted,
            protected,
            true,
            options.insertion,
            cancellation,
        )
        .ok()??;
        let view = crate::cdt::mutation::PlannedTopology::new(&probe, &planned);
        // The keys and slot order `update_insertion_quality` reads from the edit trace of the
        // same single cavity replacement: sorted removed keys, created slots by sorted key.
        let removed = planned
            .removed()
            .iter()
            .map(|slot| probe.cell_key(*slot))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let created = planned
            .created()
            .iter()
            .map(|slot| (view.cell_key(*slot), *slot))
            .collect::<std::collections::BTreeMap<_, _>>()
            .into_values()
            .collect::<Vec<_>>();
        let plan = self
            .prepared
            .plan_quality(&self.quality, &removed, &created, &view, cancellation)
            .ok()?;
        self.quality.planned_progress(&plan)
    }

    fn update_insertion_quality(
        &mut self,
        trace_start: usize,
        cancellation: &dyn MeshingCancellationSignal,
    ) -> Result<(), VolumeStateError> {
        let edits = self.topology.active_edits();
        let mut removed = BTreeSet::new();
        let mut created = BTreeSet::new();
        for edit in edits.iter().skip(trace_start) {
            if let TopologyEdit::ReplaceCavity {
                removed: old,
                created: new,
            } = edit
            {
                for mut key in old.iter().copied() {
                    key.sort_unstable();
                    if !created.remove(&key) {
                        removed.insert(key);
                    }
                }
                for (mut key, _) in new.iter().cloned() {
                    key.sort_unstable();
                    if !removed.remove(&key) {
                        created.insert(key);
                    }
                }
            }
        }
        let created = created
            .into_iter()
            .map(|identities| {
                let vertices = identities.map(|identity| {
                    self.topology
                        .node_index(identity)
                        .expect("checked insertion corner")
                });
                self.topology.tetrahedron_index(vertices).ok_or_else(|| {
                    error(
                        VolumeStateErrorKind::InvalidTopology,
                        "checked insertion result cell is absent",
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.prepared
            .replace_quality(
                &mut self.quality,
                &removed.into_iter().collect::<Vec<_>>(),
                &created,
                &*self.topology,
                cancellation,
            )
            .map_err(quality_error)
    }
}
