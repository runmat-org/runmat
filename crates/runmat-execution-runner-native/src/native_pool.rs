//! Register and reconcile independently configured native worker capacity.
use crate::{NativeExecutionConfig, NativeExecutionError, NativeExecutionResult};
use runmat_execution::{
    identity::WorkerId, resource::ResourceInventory, state::PoolState, ExecutionScopeId, PoolId,
};
use runmat_execution_runner::{
    pool::{ResizeRequest, WorkerLifecycle},
    Driver, DriverAction, DriverCommand, PoolSpec, WorkerSpec,
};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn register(
    driver: &mut Driver,
    config: &NativeExecutionConfig,
    scope_id: ExecutionScopeId,
) -> NativeExecutionResult<PoolId> {
    register_with_inventory(driver, config, scope_id, None)
}

/// A signed remote allocation replaces the local machine inventory for its
/// single owned worker; otherwise each slot receives the configured capacity.
pub(crate) fn register_with_inventory(
    driver: &mut Driver,
    config: &NativeExecutionConfig,
    scope_id: ExecutionScopeId,
    remote_inventory: Option<&ResourceInventory>,
) -> NativeExecutionResult<PoolId> {
    config.validate().map_err(invalid)?;
    let pool_id = PoolId::derive(&[scope_id.bytes(), b"local"]);
    let cpu = config
        .max_workers
        .checked_mul(config.worker_cpu_millicores)
        .ok_or_else(|| invalid("native pool CPU inventory overflowed"))?;
    let memory = u64::from(config.max_workers)
        .checked_mul(config.worker_memory_bytes)
        .ok_or_else(|| invalid("native pool memory inventory overflowed"))?;
    let scratch = u64::from(config.max_workers)
        .checked_mul(config.worker_scratch_bytes)
        .ok_or_else(|| invalid("native pool scratch inventory overflowed"))?;
    let mut local_capabilities = config.worker_capabilities.clone();
    local_capabilities.insert(runmat_execution_runner::scheduler::local_thread_slot());
    let resources = remote_inventory
        .cloned()
        .unwrap_or_else(|| ResourceInventory {
            cpu_millicores: config
                .local_cpu_capacity_millicores
                .map_or(cpu, |capacity| cpu.min(capacity)),
            memory_bytes: config
                .local_memory_capacity_bytes
                .map_or(memory, |capacity| memory.min(capacity)),
            scratch_bytes: scratch,
            accelerators: config.accelerator_devices.clone(),
            capabilities: local_capabilities.clone(),
        });
    driver.handle(DriverCommand::RegisterScope {
        scope_id,
        parent: None,
    })?;
    driver.handle(DriverCommand::CreatePool(PoolSpec {
        id: pool_id,
        min_workers: 1,
        max_workers: config.max_workers,
        max_in_flight: config.max_workers,
        resource_limit: resources.clone(),
    }))?;
    driver.handle(DriverCommand::SetPoolState {
        pool_id,
        state: PoolState::Ready,
    })?;
    for index in 0..config.max_workers {
        let index_bytes = index.to_be_bytes();
        let worker_id = WorkerId::derive(&[pool_id.bytes().as_slice(), &index_bytes]);
        driver.handle(DriverCommand::RegisterWorker(WorkerSpec {
            id: worker_id,
            pool_id,
            resources: remote_inventory
                .cloned()
                .unwrap_or_else(|| ResourceInventory {
                    cpu_millicores: config.worker_cpu_millicores,
                    memory_bytes: config.worker_memory_bytes,
                    scratch_bytes: config.worker_scratch_bytes,
                    // Each physical device is leased exactly once: only the
                    // first slot advertises the local accelerator inventory.
                    accelerators: if index == 0 {
                        config.accelerator_devices.clone()
                    } else {
                        Vec::new()
                    },
                    capabilities: local_capabilities.clone(),
                }),
            host: config.host_inventory.clone(),
        }))?;
    }
    Ok(pool_id)
}

/// The native local driver launches a fresh process tree for each placement.
/// A Lost slot must still hold its original fence while retirement is unknown.
/// An explicit resize may register the same configured slot once the original
/// local process owner has certified retirement. This is not worker recovery
/// for a remote transport, which must re-admit its actual provider route.
pub(crate) fn resize_local(
    driver: &mut Driver,
    pool_id: PoolId,
    requested_workers: Option<u32>,
) -> NativeExecutionResult<Vec<DriverAction>> {
    let pool = driver.pool_record(pool_id)?;
    let desired_workers = requested_workers.unwrap_or(pool.spec.max_workers);
    let reusable = pool
        .workers
        .values()
        .filter(|worker| worker.lifecycle != WorkerLifecycle::Lost)
        .count();
    let reusable = u32::try_from(reusable)
        .map_err(|_| invalid("native pool worker count exceeds the supported range"))?;
    // Validate both pool bounds before changing the registered inventory.
    ResizeRequest { desired_workers }.decide(&pool.spec, reusable)?;
    let missing = usize::try_from(desired_workers.saturating_sub(reusable))
        .map_err(|_| invalid("native pool resize count exceeds the supported range"))?;
    if missing == 0 {
        return Ok(driver.resize_registered_pool(pool_id, desired_workers)?);
    }
    if requested_workers.is_none() {
        // An automatic open can use healthy registered capacity. Filling a
        // shortfall with previously Lost slots requires an explicit count.
        // Refuse before entering Resizing so healthy slots keep serving work.
        return Err(runmat_execution_runner::RunnerError::Invalid(format!(
            "pool {pool_id} does not have enough registered workers to reach {desired_workers}"
        ))
        .into());
    }

    let lost = pool
        .workers
        .values()
        .filter(|worker| worker.lifecycle == WorkerLifecycle::Lost)
        .map(|worker| (worker.spec.id, worker))
        .collect::<BTreeMap<_, _>>();
    let mut active = BTreeSet::new();
    let mut last_loss = BTreeMap::new();
    for attempt in driver.snapshot_ref().attempts.values() {
        let worker = attempt.request.worker_id;
        if attempt.request.task.pool_id != pool_id || !lost.contains_key(&worker) {
            continue;
        }
        if attempt.terminal.is_none() {
            active.insert(worker);
        }
        if let Some(loss) = &attempt.unverified_retirement {
            if loss.retired_at_driver_millis.is_none() {
                active.insert(worker);
            }
            let last = last_loss.entry(worker).or_insert(attempt);
            if last.assigned_at_millis < attempt.assigned_at_millis {
                *last = attempt;
            }
        }
    }
    let replacements = lost
        .values()
        .filter(|worker| {
            worker.active_attempts == 0
                && last_loss.contains_key(&worker.spec.id)
                && !active.contains(&worker.spec.id)
        })
        .take(missing)
        .map(|worker| worker.spec.clone())
        .collect::<Vec<_>>();
    if replacements.len() != missing {
        let unavailable = lost
            .keys()
            .map(|worker| match last_loss.get(worker) {
                Some(attempt) => {
                    let loss = attempt.unverified_retirement.as_ref().expect("recorded loss");
                    format!(
                        "worker {worker}, attempt {}: retirement certified={}, observed exit={:?}; {}",
                        attempt.request.id,
                        loss.retired_at_driver_millis.is_some(),
                        loss.execution.as_ref().map(|execution| execution.termination),
                        loss.diagnostic,
                    )
                }
                None => format!("worker {worker}: no original retirement evidence"),
            })
            .collect::<Vec<_>>()
            .join("; ");
        return Err(NativeExecutionError::Protocol(format!(
            "local pool {pool_id} cannot reach {desired_workers} workers: {unavailable}"
        )));
    }

    let mut actions = Vec::new();
    for spec in replacements {
        actions.extend(driver.handle(DriverCommand::RegisterWorker(spec))?);
    }
    actions.extend(driver.resize_registered_pool(pool_id, desired_workers)?);
    Ok(actions)
}

fn invalid(message: impl Into<String>) -> NativeExecutionError {
    NativeExecutionError::Configuration(message.into())
}

#[cfg(test)]
mod tests;
