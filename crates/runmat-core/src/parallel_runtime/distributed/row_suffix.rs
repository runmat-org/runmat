use super::{DistributedObjectId, DistributedStore, DistributionScheme, OwnedPartition};
use runmat_execution::value::ValuePayload;
use runmat_execution::{
    CancellationToken, DistributedPartitionLayout, DistributedValueHandle, PartitionRange,
    PartitionSelection,
};
use runmat_runtime::context::{
    host_allocation::require_unbounded_workspace, RuntimeContext, RuntimeDistributedService,
};
use runmat_runtime::execution::{
    await_fenced_operation, value_codec, ExecutionServiceError, RootedValue,
};
use runmat_runtime::parallel::{distribution, lease};
use runmat_runtime::RuntimeError;
use runmat_types::{LabRank, ShapeFact, ValueKindFact};
use runmat_value::SharedDistributedHandle;
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

pub(super) struct Invocation<'a> {
    pub(super) runtime: &'a RuntimeContext,
    pub(super) cancellation: &'a CancellationToken,
    pub(super) selected: Option<&'a Rc<dyn RuntimeDistributedService>>,
}

impl Invocation<'_> {
    fn check_current(&self) -> Result<(), RuntimeError> {
        let runtime = self.runtime;
        let cancellation = self.cancellation;
        if cancellation.is_cancelled() {
            return Err(
                ExecutionServiceError::Cancelled.into_runtime_error_in_context(Some(runtime))
            );
        }
        let current = runtime.cancellation();
        if !cancellation.same_generation(&current) {
            return Err(runmat_runtime::build_runtime_error(
                "tail: the distributed row selection belongs to a previous invocation",
            )
            .with_identifier("RunMat:parallel:StaleDistributedLease")
            .build());
        }
        if current.is_cancelled() {
            return Err(
                ExecutionServiceError::Cancelled.into_runtime_error_in_context(Some(runtime))
            );
        }
        if !self
            .selected
            .zip(runtime.service_ports().distributed())
            .is_some_and(|(original, current)| Rc::ptr_eq(original, current))
        {
            return Err(unavailable(
                "the selected execution context does not own this value",
            ));
        }
        Ok(())
    }

    fn check_admission(&self, source: &SharedDistributedHandle) -> Result<(), RuntimeError> {
        self.check_current()?;
        require_unbounded_workspace(
            Some(self.runtime),
            "tail",
            "distributed row selection requires an unrestricted workspace",
        )?;
        self.check_current()?;
        lease::validate_distributed(self.runtime, source)?;
        self.check_current()
    }
}

pub(super) async fn select(
    owner_store: Rc<RefCell<DistributedStore>>,
    invocation: Invocation<'_>,
    next_generation: &Cell<u64>,
    source: SharedDistributedHandle,
    rows: usize,
) -> Result<SharedDistributedHandle, RuntimeError> {
    let projected = project(&owner_store, &invocation, &source, rows, false)?;
    invocation.check_admission(&source)?;
    let Some((mut result, parts)) = projected else {
        owner_store.borrow().handle(&source).map_err(super::error)?;
        invocation.check_current()?;
        return Ok(source);
    };
    let parts = if matches!(
        result.scheme,
        DistributionScheme::TwoDimensionalBlockCyclic { .. }
    ) {
        await_fenced_operation(
            invocation.runtime,
            invocation.cancellation.clone(),
            || {
                invocation.check_admission(&source)?;
                owner_store.borrow().handle(&source).map_err(super::error)?;
                invocation.check_current()
            },
            repartition_grid(&invocation, &result, parts),
        )
        .await?
    } else {
        parts
    };
    let generation = super::reserve_generation(next_generation)?;
    result.id = DistributedObjectId::derive(&[
        b"distributed-row-suffix-v1",
        source.scope_id.bytes(),
        source.id.bytes(),
        &generation.to_be_bytes(),
    ]);
    result.generation = generation;
    let mut store = owner_store.borrow_mut();
    store.handle(&source).map_err(super::error)?;
    let result = SharedDistributedHandle::new(result);
    let mut rejection = None;
    let committed = store
        .insert_with_commit_check((*result).clone(), parts, || {
            match invocation.check_current() {
                Ok(()) => true,
                Err(error) => {
                    rejection = Some(error);
                    false
                }
            }
        })
        .map_err(super::error)?;
    if !committed {
        return Err(rejection.expect("a declined commit records its invocation failure"));
    }
    Ok(result)
}

pub(super) async fn preview(
    owner_store: Rc<RefCell<DistributedStore>>,
    invocation: Invocation<'_>,
    source: SharedDistributedHandle,
    rows: usize,
) -> Result<RootedValue, RuntimeError> {
    let projected = project(&owner_store, &invocation, &source, rows, true)?;
    invocation.check_admission(&source)?;
    let (shape, scheme, parts) = match projected {
        Some((value, parts)) => (value.global_shape, value.scheme, parts),
        None => (
            source.global_shape.clone(),
            source.scheme.clone(),
            owner_store
                .borrow()
                .cloned_parts(&source)
                .map_err(super::error)?,
        ),
    };
    invocation.check_current()?;
    let values = await_fenced_operation(
        invocation.runtime,
        invocation.cancellation.clone(),
        || {
            invocation.check_admission(&source)?;
            owner_store.borrow().handle(&source).map_err(super::error)?;
            invocation.check_current()
        },
        super::materialize_parts(&shape, &scheme, Ok(parts)),
    )
    .await?;
    invocation.check_admission(&source)?;
    owner_store.borrow().handle(&source).map_err(super::error)?;
    invocation.check_current()?;
    Ok(values)
}

type ProjectedSuffix = (DistributedValueHandle, Vec<OwnedPartition>);

fn project(
    owner_store: &RefCell<DistributedStore>,
    invocation: &Invocation<'_>,
    source: &SharedDistributedHandle,
    rows: usize,
    preview: bool,
) -> Result<Option<ProjectedSuffix>, RuntimeError> {
    let runtime = invocation.runtime;
    invocation.check_admission(source)?;
    if runtime.service_ports().collective().is_some() {
        return Err(unavailable(
            "global row selection is available only from the client",
        ));
    }
    if preview && !source.materializable {
        return Err(preview_unavailable(
            "this distributed value contract forbids client materialization",
        ));
    }
    // The synchronous codec still uses the legacy scope for its construction
    // roots. Bind it to the same invocation as the explicit selection owner.
    let _scope = runtime.enter();
    if rows == 0 {
        return Err(unavailable(
            "global row selection requires a positive row count",
        ));
    }
    if !matches!(
        &source.value.kind,
        ValueKindFact::Numeric(_) | ValueKindFact::Logical
    ) {
        return Err(unavailable(
            "distributed row selection requires a numeric or logical array",
        ));
    }
    let extent = *source
        .global_shape
        .first()
        .ok_or_else(|| unavailable("missing row extent"))?;
    let keep = extent.min(u64::try_from(rows).unwrap_or(u64::MAX));
    if preview {
        distribution::check_row_preview_geometry(keep, &source.global_shape[1..])?;
    }
    let start = extent - keep;
    let row_blocks = matches!(
        &source.scheme,
        DistributionScheme::Block { dimension: 1 }
            | DistributionScheme::OneDimensional { dimension: 1, .. }
    );
    let row_cyclic = matches!(&source.scheme, DistributionScheme::Cyclic { dimension: 1 });
    let grid = matches!(
        &source.scheme,
        DistributionScheme::TwoDimensionalBlockCyclic { .. }
    );
    let row_shards = row_blocks || row_cyclic;
    let stride = u64::from(source.partition_count.0);
    match &source.scheme {
        DistributionScheme::Block { .. }
        | DistributionScheme::OneDimensional { .. }
        | DistributionScheme::Replicated
        | DistributionScheme::Cyclic { .. }
        | DistributionScheme::TwoDimensionalBlockCyclic { .. } => {}
        _ => {
            return Err(unavailable(
                "this distribution does not support a client row suffix",
            ))
        }
    }
    let store = owner_store.borrow();
    let layouts = store.layouts(source).map_err(super::error)?;
    // A single local execution owner must retain the entire partition directory
    // and every payload. A metadata-only handle cannot authorize a remote read.
    for layout in &layouts {
        invocation.check_current()?;
        store.local_part(source, layout.rank).map_err(|_| {
            unavailable("the selected owner does not retain every partition on this node")
        })?;
        if row_shards && !retains_trailing_axes(layout, &source.global_shape[1..]) {
            return Err(unavailable("a row shard must retain every trailing axis"));
        }
        if row_cyclic && start == 0 {
            cyclic_row_span(layout, extent, start, stride)?;
        }
    }
    if start == 0 {
        return Ok(None);
    }
    let mut result: DistributedValueHandle = (**source).clone();
    result.global_shape[0] = keep;
    result.value.shape = ShapeFact::from(
        result
            .global_shape
            .iter()
            .map(|&extent| usize::try_from(extent).map(Some).map_err(super::error))
            .collect::<Result<Vec<_>, _>>()?,
    );
    let mut parts = Vec::with_capacity(layouts.len());
    let mut result_counts = Vec::new();
    let mut empty: Option<ValuePayload> = None;
    for mut layout in layouts {
        invocation.check_current()?;
        let part = store
            .local_part(source, layout.rank)
            .map_err(super::error)?;
        let (local_start, local_end, selection, rank) = if row_cyclic {
            cyclic_row_span(&layout, extent, start, stride)?
        } else if grid {
            let (rows, _) = grid_indices(&layout)?;
            let first = rows.partition_point(|&row| row < start);
            (
                first as u64,
                rows.len() as u64,
                PartitionSelection::Indices {
                    dimension: 1,
                    indices: rows[first..].iter().map(|row| row - start).collect(),
                },
                layout.rank,
            )
        } else {
            contiguous_row_span(&layout, extent, start, row_blocks)?
        };
        let selected = local_end - local_start;
        layout.local_shape[0] = selected;
        layout.selections[0] = selection;
        layout.rank = rank;
        if row_blocks {
            result_counts.push(selected);
        }
        let payload = if local_start == 0 {
            part.value.clone()
        } else if let Some(payload) = empty.as_ref().filter(|_| row_shards && selected == 0) {
            // Row shards have identical trailing dimensions. Reuse the
            // first typed empty slice for other discarded ranks.
            payload.clone()
        } else {
            let decoded =
                value_codec::decode_inline_value_owned(&part.value).map_err(super::error)?;
            let value = distribution::select_partition_row_span(
                runtime,
                (*decoded).clone(),
                usize::try_from(local_start).map_err(super::error)?
                    ..usize::try_from(local_end).map_err(super::error)?,
            )?;
            let payload = value_codec::encode_inline_value(&value).map_err(super::error)?;
            if row_shards && selected == 0 {
                empty = Some(payload.clone());
            }
            payload
        };
        parts.push(OwnedPartition {
            layout,
            value: payload,
        });
    }
    if row_blocks {
        result.scheme = DistributionScheme::OneDimensional {
            dimension: 1,
            partition: result_counts,
        };
    } else if row_cyclic {
        parts.sort_unstable_by_key(|part| part.layout.rank.0);
    }
    Ok(Some((result, parts)))
}

fn grid_indices(layout: &DistributedPartitionLayout) -> Result<(&[u64], &[u64]), RuntimeError> {
    match layout.selections.as_slice() {
        [PartitionSelection::Indices {
            dimension: 1,
            indices: rows,
        }, PartitionSelection::Indices {
            dimension: 2,
            indices: columns,
        }] => Ok((rows, columns)),
        _ => Err(unavailable("invalid two-dimensional partition axes")),
    }
}

/// A suffix can start partway through a block. The clipped source layouts
/// still describe the right values, but no longer necessarily belong to the
/// same ranks. Assemble each canonical destination separately; never gather
/// the global value to redistribute these rows.
async fn repartition_grid(
    invocation: &Invocation<'_>,
    result: &DistributedValueHandle,
    parts: Vec<OwnedPartition>,
) -> Result<Vec<OwnedPartition>, RuntimeError> {
    use distribution::DistributedPartitionValue;

    let layouts = distribution::partition_layouts(
        &result.global_shape,
        &result.scheme,
        result.partition_count,
    )?;
    let decoded = super::decoded::decode_parts(parts)?;
    decoded
        .with_owned_async(async |source| {
            let prototype = &source
                .0
                .first()
                .ok_or_else(|| unavailable("a grid suffix needs an exact source class"))?
                .value;
            let mut output = Vec::with_capacity(layouts.len());
            for layout in layouts {
                invocation.check_current()?;
                let (rows, columns) = grid_indices(&layout)?;
                let mut fragments = Vec::new();
                if !rows.is_empty() && !columns.is_empty() {
                    let mut covered = 0;
                    for part in &source.0 {
                        invocation.check_current()?;
                        let (source_rows, source_columns) = grid_indices(&part.layout)?;
                        if source_columns != columns {
                            continue;
                        }
                        let (local, destination): (Vec<_>, Vec<_>) = rows
                            .iter()
                            .enumerate()
                            .filter_map(|(index, row)| {
                                source_rows
                                    .binary_search(row)
                                    .ok()
                                    .map(|local| (local, index as u64))
                            })
                            .unzip();
                        if local.is_empty() {
                            continue;
                        }
                        covered += local.len();
                        let value = distribution::select_partition_rows(
                            invocation.runtime,
                            &part.value,
                            &local,
                        )?;
                        fragments.push(DistributedPartitionValue {
                            layout: DistributedPartitionLayout {
                                rank: part.layout.rank,
                                local_shape: vec![local.len() as u64, columns.len() as u64],
                                selections: vec![
                                    PartitionSelection::Indices {
                                        dimension: 1,
                                        indices: destination,
                                    },
                                    PartitionSelection::Range(PartitionRange {
                                        dimension: 2,
                                        start: 0,
                                        end: columns.len() as u64,
                                    }),
                                ],
                            },
                            value,
                        });
                    }
                    // Source rows of this block-column are disjoint under
                    // the validated grid contract. Check complete coverage.
                    if covered != rows.len() {
                        return Err(unavailable(
                            "grid suffix did not cover the destination rows",
                        ));
                    }
                }
                let value = distribution::materialize_partition_fragments(
                    prototype,
                    &[rows.len(), columns.len()],
                    &fragments,
                )
                .await?;
                invocation.check_current()?;
                let value = value_codec::encode_inline_value(&value).map_err(super::error)?;
                output.push(OwnedPartition { layout, value });
            }
            Ok(output)
        })
        .await
}

fn retains_trailing_axes(layout: &DistributedPartitionLayout, extents: &[u64]) -> bool {
    layout.selections.iter().skip(1).zip(extents).all(
        |(selection, &extent)| {
            matches!(selection, PartitionSelection::Range(range) if range.start == 0 && range.end == extent)
        },
    )
}

/// Local half-open row span, its new global selection, and its result rank.
type RowSpan = (u64, u64, PartitionSelection, LabRank);

fn contiguous_row_span(
    layout: &DistributedPartitionLayout,
    extent: u64,
    cut: u64,
    row_blocks: bool,
) -> Result<RowSpan, RuntimeError> {
    let Some(PartitionSelection::Range(row)) = layout.selections.first() else {
        return Err(unavailable(
            "global row selection requires contiguous row shards",
        ));
    };
    if !row_blocks && (row.start != 0 || row.end != extent) {
        return Err(unavailable(
            "a non-row partition must retain the complete row axis",
        ));
    }
    let first = row.start.max(cut).min(row.end);
    Ok((
        first - row.start,
        row.end - row.start,
        PartitionSelection::Range(PartitionRange {
            dimension: 1,
            start: first.saturating_sub(cut),
            end: row.end.saturating_sub(cut),
        }),
        layout.rank,
    ))
}

fn cyclic_row_span(
    layout: &DistributedPartitionLayout,
    extent: u64,
    cut: u64,
    stride: u64,
) -> Result<RowSpan, RuntimeError> {
    let Some(&PartitionSelection::Strided {
        dimension: 1,
        start,
        step,
        count,
    }) = layout.selections.first()
    else {
        return Err(unavailable(
            "row-cyclic selection requires strided row shards",
        ));
    };
    if step == 0
        || step != stride
        || start >= stride
        || Some(start) != layout.rank.0.checked_sub(1).map(u64::from)
        || count != extent.saturating_sub(start).div_ceil(step)
    {
        return Err(unavailable(
            "row-cyclic shard has noncanonical row geometry",
        ));
    }

    let skipped = cut.saturating_sub(start).div_ceil(step).min(count);
    // Each shard still holds a contiguous suffix of its local rows. Relabel
    // that payload with its canonical rank in the rebased result directory,
    // including zero-row ranks whose start can lie outside the new extent.
    let rebased_start = (start + stride - cut % stride) % stride;
    Ok((
        skipped,
        count,
        PartitionSelection::Strided {
            dimension: 1,
            start: rebased_start,
            step,
            count: count - skipped,
        },
        LabRank(u32::try_from(rebased_start + 1).map_err(super::error)?),
    ))
}

fn unavailable(reason: &str) -> RuntimeError {
    runmat_runtime::build_runtime_error(format!("tail: {reason}"))
        .with_identifier("RunMat:tail:DistributedPlacementUnavailable")
        .build()
}

fn preview_unavailable(reason: &str) -> RuntimeError {
    runmat_runtime::build_runtime_error(format!("tail: {reason}"))
        .with_identifier("RunMat:tail:DistributedDisplayUnavailable")
        .build()
}
