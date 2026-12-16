//! Checked immutable snapshots of the shared plot registry.

use super::{registry, shared_figure::FigureOwner, FigureHandle, GraphicsSceneLease, PlotRegistry};
#[cfg(any(feature = "plot-core", test))]
use super::{GraphicsPropertySelection, GraphicsReceiverKind, GraphicsReceiverRef};
use runmat_plot::plots::Figure;
use std::collections::HashMap;
use thiserror::Error;

fn figure_owner_allocation_upper_bound(payload_bytes: usize) -> Option<usize> {
    // Both platform owners retain two counters before the payload. Include
    // worst-case alignment padding without relying on their private layouts.
    let header_and_padding = (2 * std::mem::size_of::<usize>())
        .checked_add(std::mem::align_of::<Figure>().saturating_sub(1))?;
    header_and_padding
        .checked_add(std::mem::size_of::<Figure>())?
        .checked_add(payload_bytes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FigureSnapshotScope {
    SharedGlobalRegistry,
    SelectedFigureReceiver,
}

#[derive(Clone, Debug)]
pub struct FigureSnapshotEntry {
    pub handle: FigureHandle,
    pub revision: u64,
    /// Exact runtime-only scene authority captured under the same registry
    /// guard as `figure`; `revision` remains only a presentation cache hint.
    pub scene_lease: GraphicsSceneLease,
    pub figure: FigureOwner,
}

impl FigureSnapshotEntry {
    pub(crate) fn retained_byte_upper_bound(&self) -> Option<usize> {
        Self::retained_byte_upper_bound_for_payload(self.figure.retained_snapshot_bytes()?)
    }

    pub(crate) fn retained_byte_upper_bound_for_payload(payload_bytes: usize) -> Option<usize> {
        std::mem::size_of::<Self>().checked_add(figure_owner_allocation_upper_bound(payload_bytes)?)
    }
}

#[derive(Clone, Debug)]
pub struct FigurePersistenceSnapshot {
    pub scope: FigureSnapshotScope,
    pub entries: Vec<FigureSnapshotEntry>,
    pub retained_bytes: usize,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum FigurePersistenceSnapshotError {
    #[error("figure handle {0} does not exist")]
    MissingFigure(u32),
    #[error("the selected Figure receiver is no longer live")]
    SelectedFigureRetired,
    #[error("the selected graphics receiver is not a Figure")]
    ExpectedFigureReceiver,
    #[error("figure snapshot requested {requested} roots, exceeding limit {maximum}")]
    TooManyRoots { requested: usize, maximum: usize },
    #[error("figure snapshot size overflowed")]
    SizeOverflow,
    #[error("figure snapshot retains {retained_bytes} bytes, exceeding limit {maximum_bytes}")]
    BudgetExceeded {
        retained_bytes: usize,
        maximum_bytes: usize,
    },
}

pub fn capture_figure_persistence_snapshot(
    handles: &[FigureHandle],
    maximum_roots: usize,
    maximum_bytes: usize,
) -> Result<FigurePersistenceSnapshot, FigurePersistenceSnapshotError> {
    if handles.len() > maximum_roots {
        return Err(FigurePersistenceSnapshotError::TooManyRoots {
            requested: handles.len(),
            maximum: maximum_roots,
        });
    }
    let registry = registry();
    capture_under_registry(
        &registry,
        handles,
        maximum_bytes,
        FigureSnapshotScope::SharedGlobalRegistry,
    )
}

/// Snapshot the exact retained Figure, even if its numeric slot has since
/// been reused. Receiver validation and scene capture share one registry guard.
#[cfg(any(feature = "plot-core", test))]
pub(crate) fn capture_selected_figure_persistence_snapshot(
    receiver: &GraphicsReceiverRef,
    maximum_bytes: usize,
) -> Result<FigurePersistenceSnapshot, FigurePersistenceSnapshotError> {
    if !matches!(receiver.kind(), GraphicsReceiverKind::Figure { .. }) {
        return Err(FigurePersistenceSnapshotError::ExpectedFigureReceiver);
    }
    let registry = registry();
    let selected = GraphicsPropertySelection::capture_in_registry(receiver.clone(), &registry)
        .map_err(|_| FigurePersistenceSnapshotError::SelectedFigureRetired)?;
    capture_under_registry(
        &registry,
        &[selected.figure_handle()],
        maximum_bytes,
        FigureSnapshotScope::SelectedFigureReceiver,
    )
}

fn capture_under_registry(
    registry: &PlotRegistry,
    handles: &[FigureHandle],
    maximum_bytes: usize,
    scope: FigureSnapshotScope,
) -> Result<FigurePersistenceSnapshot, FigurePersistenceSnapshotError> {
    let mut entries = Vec::with_capacity(handles.len());
    let mut retained_bytes = std::mem::size_of::<FigureSnapshotEntry>()
        .checked_mul(entries.capacity())
        .ok_or(FigurePersistenceSnapshotError::SizeOverflow)?;
    if retained_bytes > maximum_bytes {
        return Err(FigurePersistenceSnapshotError::BudgetExceeded {
            retained_bytes,
            maximum_bytes,
        });
    }
    let mut selected = HashMap::<FigureHandle, (u64, GraphicsSceneLease)>::new();

    for handle in handles {
        let state = registry
            .figures
            .get(handle)
            .ok_or_else(|| FigurePersistenceSnapshotError::MissingFigure(handle.as_u32()))?;
        if let std::collections::hash_map::Entry::Vacant(entry) = selected.entry(*handle) {
            let figure_bytes = figure_owner_allocation_upper_bound(
                state
                    .figure
                    .retained_snapshot_bytes()
                    .ok_or(FigurePersistenceSnapshotError::SizeOverflow)?,
            )
            .ok_or(FigurePersistenceSnapshotError::SizeOverflow)?;
            retained_bytes = retained_bytes
                .checked_add(figure_bytes)
                .ok_or(FigurePersistenceSnapshotError::SizeOverflow)?;
            if retained_bytes > maximum_bytes {
                return Err(FigurePersistenceSnapshotError::BudgetExceeded {
                    retained_bytes,
                    maximum_bytes,
                });
            }
            entry.insert((state.revision, state.scene_lease.clone()));
        }
    }

    let mut snapshots = HashMap::<FigureHandle, FigureOwner>::with_capacity(selected.len());
    for handle in selected.keys() {
        let state = registry
            .figures
            .get(handle)
            .expect("all figure handles were validated during snapshot admission");
        snapshots.insert(*handle, state.figure.snapshot());
    }

    for handle in handles {
        let (revision, scene_lease) = &selected[handle];
        entries.push(FigureSnapshotEntry {
            handle: *handle,
            revision: *revision,
            scene_lease: scene_lease.clone(),
            figure: snapshots[handle].clone(),
        });
    }

    Ok(FigurePersistenceSnapshot {
        scope,
        entries,
        retained_bytes,
    })
}

#[cfg(test)]
#[path = "persistence_snapshot_tests.rs"]
mod tests;
