use super::{DistributedObjectId, DistributedStore, DistributionScheme, OwnedPartition};
use runmat_execution::value::ValuePayload;
use runmat_execution::{
    CancellationToken, DistributedValueHandle, PartitionRange, PartitionSelection,
};
use runmat_runtime::context::{
    host_allocation::require_unbounded_workspace, RuntimeContext, RuntimeDistributedService,
};
use runmat_runtime::execution::{value_codec, ExecutionServiceError};
use runmat_runtime::parallel::{distribution, lease};
use runmat_runtime::RuntimeError;
use runmat_types::{ShapeFact, ValueKindFact};
use runmat_value::SharedDistributedHandle;
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

pub(super) fn select(
    owner_store: Rc<RefCell<DistributedStore>>,
    runtime: &RuntimeContext,
    cancellation: &CancellationToken,
    selected: Option<&Rc<dyn RuntimeDistributedService>>,
    next_generation: &Cell<u64>,
    source: SharedDistributedHandle,
    rows: usize,
) -> Result<SharedDistributedHandle, RuntimeError> {
    if runtime.service_ports().collective().is_some() {
        return Err(unavailable(
            "global row selection is available only from the client",
        ));
    }
    let cancelled =
        || ExecutionServiceError::Cancelled.into_runtime_error_in_context(Some(runtime));
    let check_invocation = || {
        if cancellation.is_cancelled() {
            return Err(cancelled());
        }
        let current_cancellation = runtime.cancellation();
        if !cancellation.same_generation(&current_cancellation) {
            return Err(runmat_runtime::build_runtime_error(
                "tail: the distributed row selection belongs to a previous invocation",
            )
            .with_identifier("RunMat:parallel:StaleDistributedLease")
            .build());
        }
        if current_cancellation.is_cancelled() {
            return Err(cancelled());
        }
        if !selected
            .zip(runtime.service_ports().distributed())
            .is_some_and(|(original, current)| Rc::ptr_eq(original, current))
        {
            return Err(unavailable(
                "the selected execution context does not own this value",
            ));
        }
        Ok(())
    };
    let check_admission = || {
        check_invocation()?;
        require_unbounded_workspace(
            Some(runtime),
            "tail",
            "distributed row selection requires an unrestricted workspace",
        )?;
        check_invocation()?;
        lease::validate_distributed(runtime, &source)?;
        check_invocation()
    };
    check_admission()?;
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
    let store = owner_store.borrow();
    let layouts = store.layouts(&source).map_err(super::error)?;
    let extent = *source
        .global_shape
        .first()
        .ok_or_else(|| unavailable("missing row extent"))?;
    let keep = extent.min(u64::try_from(rows).unwrap_or(u64::MAX));
    let start = extent - keep;
    let row_blocks = matches!(
        &source.scheme,
        DistributionScheme::Block { dimension: 1 }
            | DistributionScheme::OneDimensional { dimension: 1, .. }
    );
    match &source.scheme {
        DistributionScheme::Block { .. }
        | DistributionScheme::OneDimensional { .. }
        | DistributionScheme::Replicated => {}
        DistributionScheme::Cyclic { dimension } if *dimension != 1 => {}
        _ => {
            return Err(unavailable(
                "this distribution does not support a client row suffix",
            ))
        }
    }
    // A single local execution owner must retain the entire partition directory
    // and every payload. A metadata-only handle cannot authorize a remote read.
    for layout in &layouts {
        check_invocation()?;
        store.local_part(&source, layout.rank).map_err(|_| {
            unavailable("the selected owner does not retain every partition on this node")
        })?;
    }
    if start == 0 {
        drop(store);
        check_admission()?;
        owner_store.borrow().handle(&source).map_err(super::error)?;
        check_invocation()?;
        return Ok(source);
    }
    let mut result: DistributedValueHandle = (*source).clone();
    result.global_shape[0] = keep;
    result.value.shape = ShapeFact::from(
        result
            .global_shape
            .iter()
            .map(|&extent| usize::try_from(extent).map(Some).map_err(super::error))
            .collect::<Result<Vec<_>, _>>()?,
    );
    let mut parts = Vec::with_capacity(layouts.len());
    let mut result_counts = Vec::with_capacity(layouts.len());
    let mut empty: Option<ValuePayload> = None;
    for mut layout in layouts {
        check_invocation()?;
        let part = store
            .local_part(&source, layout.rank)
            .map_err(super::error)?;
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
        if row_blocks && !layout.selections.iter().skip(1).zip(&source.global_shape[1..]).all(
            |(selection, &extent)| {
                matches!(selection, PartitionSelection::Range(range) if range.start == 0 && range.end == extent)
            },
        ) {
            return Err(unavailable("a row block must retain every trailing axis"));
        }
        let first = row.start.max(start).min(row.end);
        let rebase = |offset: u64| offset.saturating_sub(start);
        let local_start = usize::try_from(first - row.start).map_err(super::error)?;
        let local_end = usize::try_from(row.end - row.start).map_err(super::error)?;
        let selected = row.end - first;
        layout.local_shape[0] = selected;
        layout.selections[0] = PartitionSelection::Range(PartitionRange {
            dimension: 1,
            start: rebase(first),
            end: rebase(row.end),
        });
        result_counts.push(selected);
        let payload = if local_start == 0 {
            part.value.clone()
        } else if let Some(payload) = empty.as_ref().filter(|_| row_blocks && selected == 0) {
            // Row-block ranks have identical trailing dimensions. Reuse the
            // first typed empty slice for other discarded ranks.
            payload.clone()
        } else {
            let decoded =
                value_codec::decode_inline_value_owned(&part.value).map_err(super::error)?;
            let value = distribution::select_partition_row_span(
                runtime,
                (*decoded).clone(),
                local_start..local_end,
            )?;
            let payload = value_codec::encode_inline_value(&value).map_err(super::error)?;
            if row_blocks && selected == 0 {
                empty = Some(payload.clone());
            }
            payload
        };
        parts.push(OwnedPartition {
            layout,
            value: payload,
        });
    }
    drop(store);
    if row_blocks {
        result.scheme = DistributionScheme::OneDimensional {
            dimension: 1,
            partition: result_counts,
        };
    }
    check_admission()?;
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
        .insert_with_commit_check((*result).clone(), parts, || match check_invocation() {
            Ok(()) => true,
            Err(error) => {
                rejection = Some(error);
                false
            }
        })
        .map_err(super::error)?;
    if !committed {
        return Err(rejection.expect("a declined commit records its invocation failure"));
    }
    Ok(result)
}

fn unavailable(reason: &str) -> RuntimeError {
    runmat_runtime::build_runtime_error(format!("tail: {reason}"))
        .with_identifier("RunMat:tail:DistributedPlacementUnavailable")
        .build()
}
