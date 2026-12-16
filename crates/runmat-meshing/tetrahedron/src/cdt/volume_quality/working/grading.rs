//! Scoped grading state follows the quality journal. Only changed graph support
//! and its exact cap dependency closure participate in a speculative update.
use super::*;
use runmat_meshing_size::grading::{plan_metric_cap_update, MetricCapGraph, MetricCapUpdateError};

#[derive(Clone, PartialEq)]
pub(super) struct Dependency {
    pub slot: u32,
    pub neighbors: [Option<u32>; 4],
    pub raw_length: f64,
    pub cap: f64,
}
struct Graph<'a, T: VolumeTopologyRead + ?Sized> {
    owner: &'a WorkingVolumeQuality,
    /// Raw lengths of the created cells.
    created: &'a BTreeMap<u32, f64>,
    removed: &'a BTreeMap<u32, CellKey>,
    topology: &'a T,
    /// Previous caps are an accepted grading (false while preparation seeds raw lengths).
    graded: bool,
}
impl<T: VolumeTopologyRead + ?Sized> Graph<'_, T> {
    fn previous(&self, slot: u32) -> Option<&Entry> {
        // Changed slots carry their old identity in the bounded cavity overlay.
        // Every other slot still resolves through the shared current topology.
        // No second mesh-sized slot-to-identity inventory is retained.
        let key = self.removed.get(&slot).copied().or_else(|| {
            self.topology
                .contains_cell(slot)
                .then(|| self.topology.cell_key(slot))
        })?;
        self.owner.cells.get(&key)
    }
}
impl<T: VolumeTopologyRead + ?Sized> MetricCapGraph<u32> for Graph<'_, T> {
    // The slot index holds the accepted owner's record at each slot, which is the previous
    // graph's vertex there (a removed cell before the owner applies the change). An empty slot
    // resolves through the cell map as before.
    fn previous_cap(&self, slot: u32) -> Option<f64> {
        if let Some(record) = self.owner.slot_grading(slot) {
            return Some(record.cap);
        }
        self.previous(slot)
            .map(|entry| entry.grading.as_ref().unwrap().cap)
    }
    fn raw_length(&self, slot: u32) -> Result<Option<f64>, MetricContractError> {
        if let Some(raw_length) = self.created.get(&slot) {
            return Ok(Some(*raw_length));
        }
        if self.removed.contains_key(&slot) {
            return Ok(None);
        }
        if let Some(record) = self.owner.slot_grading(slot) {
            return Ok(Some(record.raw_length));
        }
        Ok(self
            .previous(slot)
            .map(|entry| entry.grading.as_ref().unwrap().raw_length))
    }
    fn retained(&self, slot: u32) -> bool {
        self.graded && !self.created.contains_key(&slot) && !self.removed.contains_key(&slot)
    }
    fn neighbors(&self, slot: u32, previous: bool) -> Vec<u32> {
        if previous {
            if let Some(record) = self.owner.slot_grading(slot) {
                return record.neighbors().collect();
            }
            self.previous(slot)
                .into_iter()
                .flat_map(|entry| {
                    entry
                        .grading
                        .as_ref()
                        .unwrap()
                        .neighbors
                        .into_iter()
                        .flatten()
                })
                .collect()
        } else {
            self.topology
                .tetrahedron(slot)
                .into_iter()
                .flat_map(|cell| cell.neighbors.into_iter().flatten())
                .collect()
        }
    }
}

impl PreparedLocalQuality<'_> {
    pub(in crate::cdt) fn initialize_scoped(
        &self,
        owner: &mut WorkingVolumeQuality,
        topology: &(impl VolumeTopologyRead + ?Sized),
        cancellation: &dyn MeshingCancellationSignal,
    ) -> Result<(), DelaunayVolumeQualityError> {
        if self.request().contributions.is_empty() {
            return Ok(());
        }
        assert!(
            owner.journals.is_empty() && owner.baseline_originals.is_empty(),
            "scoped preparation requires an unedited owner"
        );
        owner.comparison_ready = false;
        let mut changed = Vec::with_capacity(owner.cells.len());
        for (position, slot) in (0..topology.tetrahedron_slot_count() as u32)
            .filter(|slot| topology.contains_cell(*slot))
            .enumerate()
        {
            checkpoint(position as u64, self.options(), cancellation)?;
            let key = topology.cell_key(slot);
            let entry = owner.cells.get_mut(&key).expect("admitted working cell");
            let raw = self.resolve_raw(&entry.quality.incident_metric_entity_ids)?;
            let length = raw
                .metric
                .conservative_minimum_length_m()
                .map_err(metric_error)?;
            entry.grading = Some(Dependency {
                slot,
                neighbors: topology.cell(slot).neighbors,
                raw_length: length,
                cap: length,
            });
            changed.push(slot);
        }
        let update = plan_metric_cap_update(
            self.request().maximum_grading_ratio,
            &Graph {
                owner,
                created: &BTreeMap::new(),
                removed: &BTreeMap::new(),
                topology,
                graded: false,
            },
            changed,
            || cancellation.is_cancelled(),
        )
        .map_err(update_error)?;
        for (slot, cap) in update.caps {
            let key = topology.cell_key(slot);
            let entry = owner.cells.get_mut(&key).expect("admitted working cell");
            let mut raw = self.resolve_raw(&entry.quality.incident_metric_entity_ids)?;
            if cap < entry.grading.as_ref().unwrap().raw_length {
                runmat_meshing_size::grading::apply_metric_grading_cap(&mut raw, cap)
                    .map_err(metric_error)?;
            }
            if !metric_identity(&entry.quality, &raw) {
                return Err(error(
                    DelaunayVolumeQualityErrorKind::InvalidQuality,
                    Some(slot as usize),
                    "initial scoped quality differs from exact raw-metric graph grading",
                ));
            }
            entry.grading.as_mut().unwrap().cap = cap;
        }
        owner.reindex_grading();
        owner.reset_comparison();
        Ok(())
    }

    pub(super) fn plan_scoped(
        &self,
        owner: &WorkingVolumeQuality,
        removed: &[CellKey],
        created: &[u32],
        topology: &(impl VolumeTopologyRead + ?Sized),
        cancellation: &dyn MeshingCancellationSignal,
    ) -> Result<super::QualityPlan, DelaunayVolumeQualityError> {
        let removed_slots = removed
            .iter()
            .map(|key| {
                owner.cells[key]
                    .grading
                    .as_ref()
                    .expect("initialized scoped quality")
                    .slot
            })
            .zip(removed.iter().copied())
            .collect::<BTreeMap<_, _>>();
        let mut entries = BTreeMap::new();
        let mut changed = removed_slots.keys().copied().collect::<BTreeSet<_>>();
        for &key in removed_slots.values() {
            changed.extend(
                owner.cells[&key]
                    .grading
                    .as_ref()
                    .unwrap()
                    .neighbors
                    .into_iter()
                    .flatten(),
            );
        }
        // Created cells are evaluated once, under their planned cap, below.
        let mut pending = BTreeMap::new();
        let mut created_raw = BTreeMap::new();
        for (position, &slot) in created.iter().enumerate() {
            checkpoint(position as u64, self.options(), cancellation)?;
            let cell = self.prepare_cell(topology, slot)?;
            changed.insert(slot);
            changed.extend(topology.cell(slot).neighbors.into_iter().flatten());
            let key = cell.key;
            created_raw.insert(slot, cell.raw_length);
            if (owner.cells.contains_key(&key) && !removed.contains(&key))
                || pending.insert(slot, cell).is_some()
            {
                return Err(error(
                    DelaunayVolumeQualityErrorKind::InvalidQuality,
                    Some(slot as usize),
                    "scoped cavity duplicates retained quality",
                ));
            }
        }
        let update = plan_metric_cap_update(
            self.request().maximum_grading_ratio,
            &Graph {
                owner,
                created: &created_raw,
                removed: &removed_slots,
                topology,
                graded: true,
            },
            changed.iter().copied(),
            || cancellation.is_cancelled(),
        )
        .map_err(update_error)?;
        let scoped_update = (update.invalidated_vertices, update.neighbor_reads);
        tracing::debug!(
            invalidated_vertices = update.invalidated_vertices,
            neighbor_reads = update.neighbor_reads,
            created_cells = created.len(),
            "scoped quality dependency closure planned"
        );
        // Construct all replacement evidence before changing the quality owner.
        // Its surrounding journal supplies atomic nested rollback with topology.
        for (position, (slot, cap)) in update.caps.into_iter().enumerate() {
            checkpoint(position as u64, self.options(), cancellation)?;
            if let Some(cell) = pending.remove(&slot) {
                let mut raw = cell.raw;
                if cap < cell.raw_length {
                    runmat_meshing_size::grading::apply_metric_grading_cap(&mut raw, cap)
                        .map_err(metric_error)?;
                }
                let quality = self.evaluate_metric(topology, slot, cell.entities, raw)?;
                entries.insert(
                    slot,
                    Entry {
                        quality,
                        geometry: cell.geometry,
                        grading: Some(Dependency {
                            slot,
                            neighbors: topology.cell(slot).neighbors,
                            raw_length: cell.raw_length,
                            cap,
                        }),
                    },
                );
                continue;
            }
            let mut entry = match entries.remove(&slot) {
                Some(entry) => entry,
                None => {
                    if owner
                        .slot_grading(slot)
                        .is_some_and(|record| record.cap.to_bits() == cap.to_bits())
                    {
                        continue;
                    }
                    let retained = &owner.cells[&topology.cell_key(slot)];
                    // A retained cell whose cap is unchanged keeps its quality: its stored
                    // quality is the evaluation of the same raw metric under the same cap. Only
                    // its adjacency may change, which the loop over `changed` below records.
                    if retained.grading.as_ref().unwrap().cap.to_bits() == cap.to_bits() {
                        continue;
                    }
                    retained.clone()
                }
            };
            let mut raw = self.resolve_raw(&entry.quality.incident_metric_entity_ids)?;
            let dependency = entry.grading.as_mut().unwrap();
            if cap < dependency.raw_length {
                runmat_meshing_size::grading::apply_metric_grading_cap(&mut raw, cap)
                    .map_err(metric_error)?;
            }
            dependency.cap = cap;
            dependency.neighbors = topology.cell(slot).neighbors;
            if !metric_identity(&entry.quality, &raw) {
                entry.quality = self.evaluate_metric(
                    topology,
                    slot,
                    entry.quality.incident_metric_entity_ids.clone(),
                    raw,
                )?;
            }
            entries.insert(slot, entry);
        }
        // Every created cell is invalidated and so capped above; keep the raw cap otherwise.
        for (slot, cell) in pending {
            let quality = self.evaluate_metric(topology, slot, cell.entities, cell.raw)?;
            entries.insert(
                slot,
                Entry {
                    quality,
                    geometry: cell.geometry,
                    grading: Some(Dependency {
                        slot,
                        neighbors: topology.cell(slot).neighbors,
                        raw_length: cell.raw_length,
                        cap: cell.raw_length,
                    }),
                },
            );
        }
        // Edge endpoints may retain their cap but still need current adjacency.
        for slot in changed {
            if !topology.contains_cell(slot) || entries.contains_key(&slot) {
                continue;
            }
            let neighbors = topology.cell(slot).neighbors;
            // A retained slot's indexed record is that cell's; current adjacency needs no write.
            if owner
                .slot_grading(slot)
                .is_some_and(|record| record.neighbor_array() == neighbors)
            {
                continue;
            }
            let key = topology.cell_key(slot);
            let Some(entry) = owner.cells.get(&key) else {
                continue;
            };
            if entry.grading.as_ref().unwrap().neighbors == neighbors {
                continue;
            }
            let mut entry = entry.clone();
            entry.grading.as_mut().unwrap().neighbors = neighbors;
            entries.insert(slot, entry);
        }
        #[cfg(test)]
        let identical_writes = entries
            .values()
            .filter(|entry| {
                owner.cells.get(&cell_key(entry.quality.node_identities)) == Some(*entry)
            })
            .count();
        Ok(super::QualityPlan {
            removed: removed.to_vec(),
            entries: entries
                .into_values()
                .map(|entry| (cell_key(entry.quality.node_identities), entry))
                .collect(),
            scoped_update: Some(super::ScopedUpdate {
                work: scoped_update,
                #[cfg(test)]
                identical_writes,
            }),
        })
    }
}
fn metric_identity(
    quality: &DelaunayTetrahedronQuality,
    raw: &runmat_meshing_size::metric::ResolvedMetricEvaluation,
) -> bool {
    [
        quality.resolved_metric.xx,
        quality.resolved_metric.yy,
        quality.resolved_metric.zz,
        quality.resolved_metric.xy,
        quality.resolved_metric.xz,
        quality.resolved_metric.yz,
    ]
    .map(f64::to_bits)
        == [
            raw.metric.xx,
            raw.metric.yy,
            raw.metric.zz,
            raw.metric.xy,
            raw.metric.xz,
            raw.metric.yz,
        ]
        .map(f64::to_bits)
        && quality.active_metric_sources == raw.active_sources
        && quality.applied_metric_contribution_count == raw.applied_contribution_count
        && quality.clipped_metric_contribution_count == raw.clipped_contribution_count
        && quality.rejected_metric_contribution_count == raw.rejected_contribution_count
}
fn update_error(error_value: MetricCapUpdateError) -> DelaunayVolumeQualityError {
    match error_value {
        MetricCapUpdateError::InvalidMetric(failure) => metric_error(failure),
        MetricCapUpdateError::Cancelled => error(
            DelaunayVolumeQualityErrorKind::Cancelled,
            None,
            "scoped metric grading was cancelled",
        ),
    }
}
