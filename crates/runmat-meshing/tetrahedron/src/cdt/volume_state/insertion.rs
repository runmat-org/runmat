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

    /// [`Self::insert_prepared`] with the quality records [`Self::plan_prepared`] already built
    /// for the same insertion against this unchanged state. The applied cavity is checked against
    /// the planned one; a different cavity recomputes its quality as `insert_prepared` does.
    pub(in crate::cdt) fn insert_planned(
        &mut self,
        insertion: crate::cdt::insertion::PreparedInsertion,
        planned: PlannedInsertion,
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
        let (removed, created) = self.insertion_changes(trace_start)?;
        // The plan follows the applied legalization exactly; a test build requires that.
        #[cfg(test)]
        assert!(
            removed == planned.removed && created == planned.created,
            "planned and applied insertion changes differ"
        );
        if removed == planned.removed && created == planned.created {
            #[cfg(test)]
            {
                let rebuilt = self
                    .prepared
                    .plan_quality(
                        &self.quality,
                        &removed,
                        &created,
                        &*self.topology,
                        cancellation,
                    )
                    .expect("a planned cavity's quality rebuilds");
                assert!(
                    rebuilt.same_records(&planned.quality),
                    "planned and rebuilt quality records differ"
                );
            }
            self.quality.apply_planned(planned.quality);
            return Ok(());
        }
        self.prepared
            .replace_quality(
                &mut self.quality,
                &removed,
                &created,
                &*self.topology,
                cancellation,
            )
            .map_err(quality_error)
    }

    /// [`Self::insert_prepared`], except that when a created cell's refinement violation ratio
    /// exceeds `ceiling` (see `PreparedLocalQuality::refinement_exceeds`) it returns `false`
    /// before the quality update. The topology is then changed and its quality is not, so the
    /// caller drops the trial. Test builds complete the update either way, so the caller can
    /// check the decision it skipped.
    pub(in crate::cdt) fn insert_prepared_within(
        &mut self,
        insertion: crate::cdt::insertion::PreparedInsertion,
        options: impl Into<VolumeStateOptions>,
        ceiling: f64,
        cancellation: &dyn MeshingCancellationSignal,
    ) -> Result<bool, VolumeStateError> {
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
        let (removed, created) = self.insertion_changes(trace_start)?;
        let exceeds = ceiling.is_finite()
            && self
                .prepared
                .refinement_exceeds(&*self.topology, &created, ceiling, cancellation)
                .map_err(quality_error)?;
        if exceeds && !cfg!(test) {
            return Ok(false);
        }
        self.prepared
            .replace_quality(
                &mut self.quality,
                &removed,
                &created,
                &*self.topology,
                cancellation,
            )
            .map_err(quality_error)?;
        Ok(!exceeds)
    }

    /// The progress facts [`Self::insert_prepared`] would leave for `insertion`, computed from the
    /// planned cavity replacement and the planned quality records without changing a cell or a
    /// quality record, including the legalization flips that follow the cavity replacement.
    /// `Unplanned` when the plan is not exact (the admitted-repair step would run, a flip limit
    /// would be reached, or the application or quality update would fail or has no comparison
    /// target); the caller then applies the trial. `AboveCeiling` when a planned
    /// created cell's refinement violation ratio exceeds `ceiling`, decided before the
    /// grading-cap closure (see `PreparedLocalQuality::refinement_exceeds`). The node is appended
    /// inside a nested trial for the planned topology to read, and removed again.
    pub(in crate::cdt) fn plan_prepared(
        &mut self,
        insertion: &crate::cdt::insertion::PreparedInsertion,
        options: impl Into<VolumeStateOptions>,
        ceiling: f64,
        cancellation: &dyn MeshingCancellationSignal,
    ) -> InsertionPlan {
        self.plan_prepared_within(insertion, options, ceiling, cancellation)
            .unwrap_or(InsertionPlan::Unplanned)
    }

    fn plan_prepared_within(
        &mut self,
        insertion: &crate::cdt::insertion::PreparedInsertion,
        options: impl Into<VolumeStateOptions>,
        ceiling: f64,
        cancellation: &dyn MeshingCancellationSignal,
    ) -> Option<InsertionPlan> {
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
        if ceiling.is_finite()
            && self
                .prepared
                .refinement_exceeds(&view, &created, ceiling, cancellation)
                .ok()?
        {
            return Some(InsertionPlan::AboveCeiling);
        }
        let quality = self
            .prepared
            .plan_quality(&self.quality, &removed, &created, &view, cancellation)
            .ok()?;
        let progress = self.quality.planned_progress(&quality)?;
        Some(InsertionPlan::Planned(PlannedInsertion {
            progress,
            removed,
            created,
            quality,
        }))
    }

    fn update_insertion_quality(
        &mut self,
        trace_start: usize,
        cancellation: &dyn MeshingCancellationSignal,
    ) -> Result<(), VolumeStateError> {
        let (removed, created) = self.insertion_changes(trace_start)?;
        self.prepared
            .replace_quality(
                &mut self.quality,
                &removed,
                &created,
                &*self.topology,
                cancellation,
            )
            .map_err(quality_error)
    }

    /// Sorted removed cell keys and created slots (by sorted key) of the edit trace since
    /// `trace_start`.
    fn insertion_changes(
        &self,
        trace_start: usize,
    ) -> Result<(Vec<[StableDigest; 4]>, Vec<u32>), VolumeStateError> {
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
        Ok((removed.into_iter().collect(), created))
    }
}

/// The outcome of [`WorkingTrial::plan_prepared`].
pub(in crate::cdt) enum InsertionPlan {
    Planned(PlannedInsertion),
    /// A planned created cell's refinement violation ratio exceeds the ceiling.
    AboveCeiling,
    /// The plan would not be exact; apply the trial instead.
    Unplanned,
}

/// A planned insertion's progress facts, and the quality records and cavity they were read from.
pub(in crate::cdt) struct PlannedInsertion {
    pub(in crate::cdt) progress: crate::cdt::volume_quality::working::PlannedProgress,
    removed: Vec<[StableDigest; 4]>,
    created: Vec<u32>,
    quality: crate::cdt::volume_quality::working::QualityPlan,
}
