use runmat_types::LabRank;
use runmat_value::Value;

use crate::context::RuntimeContext;
use crate::indexing::selectors::index_scalar_from_value;
use crate::runtime_error::semantic_error;
use crate::RuntimeError;

/// Read one retained lab value through the selected runtime's Composite lease.
pub async fn read_composite_entry(
    runtime: &RuntimeContext,
    handle: runmat_value::SharedCompositeHandle,
    raw_indices: &[Value],
) -> Result<crate::execution::RootedValue, RuntimeError> {
    super::lease::validate_composite(runtime, &handle)?;
    let rank = selected_rank(&handle, raw_indices).await?;
    runtime
        .service_ports()
        .require_distributed("Composite brace indexing")
        .map_err(|error| semantic_error("RunMat:RuntimeCapabilityUnavailable", error.to_string()))?
        .composite_entry(handle, rank)
        .await?
        .ok_or_else(|| {
            semantic_error(
                "CompositeEntryUnavailable",
                "the selected lab did not assign this Composite value",
            )
        })
}

async fn selected_rank(
    handle: &runmat_execution::CompositeHandle,
    raw_indices: &[Value],
) -> Result<LabRank, RuntimeError> {
    if raw_indices.len() != 1 {
        return Err(semantic_error(
            "CompositeIndexArity",
            "Composite brace indexing requires one lab index",
        ));
    }
    let rank = index_scalar_from_value(&raw_indices[0])
        .await?
        .and_then(|index| index.positive_usize())
        .and_then(|index| u32::try_from(index).ok())
        .filter(|rank| *rank <= handle.gang.labs.0)
        .map(LabRank)
        .ok_or_else(|| {
            semantic_error(
                "CompositeIndexOutOfBounds",
                "Composite lab index must be a positive integer within the SPMD gang",
            )
        })?;
    Ok(rank)
}

pub async fn write_composite_entry(
    runtime: &RuntimeContext,
    handle: runmat_value::SharedCompositeHandle,
    raw_indices: &[Value],
    rhs: &Value,
) -> Result<(), RuntimeError> {
    super::lease::validate_composite(runtime, &handle)?;
    let rank = selected_rank(&handle, raw_indices).await?;
    let payload = crate::execution::value_codec::encode_inline_value_in_context(rhs, runtime)
        .map_err(|e| semantic_error("CompositeInvalidValue", e.to_string()))?;
    runtime
        .service_ports()
        .require_distributed("Composite assignment")
        .map_err(|e| semantic_error("RunMat:RuntimeCapabilityUnavailable", e.to_string()))?
        .set_composite_entry(handle, rank, payload)
        .await
}

/// A worker receives its own entry. A driver lease cannot be resolved by an isolated process.
pub async fn rank_capture(
    runtime: &RuntimeContext,
    handle: runmat_value::SharedCompositeHandle,
    gang: &runmat_execution::GangHandle,
    rank: LabRank,
) -> Result<crate::execution::RootedValue, RuntimeError> {
    if handle.gang.pool != gang.pool || handle.gang.labs != gang.labs {
        return Err(semantic_error(
            "CompositeGangMismatch",
            "Composite and SPMD workers must use the same pool and lab count",
        ));
    }
    read_composite_entry(runtime, handle, &[Value::Num(f64::from(rank.0))]).await
}

pub(crate) async fn create(
    runtime: &RuntimeContext,
    arguments: crate::call::BuiltinArguments,
) -> Result<Value, RuntimeError> {
    use crate::context::{RuntimeSpmdOutput, RuntimeSpmdRetainedOutput};
    use runmat_execution::{GangRequest, PoolRequest};
    use runmat_types::{
        DynamicReason, LabCount, ParallelRegionId, ProgramFunctionId, RegionId, RegionValueId,
        SpmdLabRequirement, ValueFact,
    };
    use runmat_value::NumericScalar;
    let invalid = || {
        semantic_error(
            "CompositeInvalidInput",
            "Composite expects an optional active pool and a positive worker count or range",
        )
    };
    if runtime.service_ports().collective().is_some() {
        return Err(semantic_error(
            "CompositeWorker",
            "Create Composite objects outside spmd",
        ));
    }
    let mut args = arguments.iter().peekable();
    let pool = if let Some(Value::Pool(handle)) = args.peek() {
        let p = handle.handle.clone();
        args.next();
        Some(p)
    } else {
        None
    };
    let count = args.next();
    if args.next().is_some() {
        return Err(invalid());
    }
    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum Limit {
        Count(u32),
        All,
    }
    let bounds = count
        .map(|value| {
            super::pool::worker_bounds(value, |x| match x {
                NumericScalar::F64(v) if v == f64::INFINITY => Some(Limit::All),
                NumericScalar::F32(v) if v == f32::INFINITY => Some(Limit::All),
                _ => super::pool::numeric_worker_count(x).map(Limit::Count),
            })
            .ok_or_else(invalid)
        })
        .transpose()?;
    let service = runtime
        .service_ports()
        .require_spmd("Composite")
        .map_err(|e| semantic_error("RuntimeCapabilityUnavailable", e.to_string()))?
        .clone();
    let failure =
        |e: crate::execution::ExecutionServiceError| semantic_error("CompositePool", e.to_string());
    let snapshot = match runtime.execution().current_pool().map_err(failure)? {
        Some(active) if pool.as_ref().is_none_or(|p| p == &active.handle) => active,
        None if pool.is_none() => {
            let mut request = PoolRequest::automatic();
            request.workers = bounds.and_then(|(_, max)| match max {
                Limit::Count(n) => Some(n),
                Limit::All => None,
            });
            match bounds {
                Some((Some(Limit::Count(min)), Limit::Count(max))) => {
                    runtime.execution().ensure_pool_range(None, min, max, None)
                }
                _ => runtime.execution().ensure_pool(request),
            }
            .map_err(failure)?
        }
        _ => return Err(invalid()),
    };
    let available = LabCount(snapshot.workers);
    let exact = |n| match n {
        Limit::All => available,
        Limit::Count(n) => LabCount(n),
    };
    let labs = match bounds {
        None => SpmdLabRequirement::Default,
        Some((None, n)) => SpmdLabRequirement::Exact { labs: exact(n) },
        Some((Some(lo), hi)) => SpmdLabRequirement::Range {
            minimum: exact(lo),
            maximum: exact(hi),
        },
    };
    // An explicit driver allocation has no compiled source region. Its lease
    // still has a unique generation from the same gang coordinator as spmd.
    let function = ProgramFunctionId(u32::MAX);
    let region = ParallelRegionId(RegionId {
        function,
        ordinal: 0,
    });
    let admission = service
        .admit(
            GangRequest {
                pool: snapshot.handle,
                labs,
            },
            available,
            region,
        )
        .await?;
    admission.validate()?;
    let gang = admission.gang.handle.clone();
    let output = RuntimeSpmdOutput {
        value: RegionValueId { function, local: 0 },
        fact: ValueFact::unknown(DynamicReason::RuntimeValue),
        entries: vec![None; gang.labs.0 as usize],
    };
    let mut result = service.retain_outputs(gang, region, vec![output]).await?;
    admission.lifetime.retire()?;
    match result.pop() {
        Some(RuntimeSpmdRetainedOutput::Composite(handle)) if result.is_empty() => {
            Ok(Value::Composite(handle.into()))
        }
        _ => Err(semantic_error(
            "CompositeAllocation",
            "expected one retained Composite",
        )),
    }
}
