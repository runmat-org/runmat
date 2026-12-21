use runmat_execution::identity::WorkerId;
use runmat_execution::resource::AcceleratorDevice;
use runmat_execution::resource::Capability;
use runmat_execution::task::TaskRequest;

use crate::pool::WorkerRecord;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlacementCandidate {
    pub worker_id: WorkerId,
    pub remaining_cpu_millicores: u32,
    pub remaining_memory_bytes: u64,
    pub accelerator_devices: Vec<AcceleratorDevice>,
}

/// Each reusable local interpreter runs one task at a time. Two ranks
/// sharing that interpreter cannot rendezvous at a collective.
pub fn local_thread_slot() -> Capability {
    Capability::Custom("runmat.local-thread-slot.v1".into())
}

pub fn choose_worker<'a>(
    workers: impl IntoIterator<Item = &'a WorkerRecord>,
    task: &TaskRequest,
) -> Option<PlacementCandidate> {
    let request = &task.resources;
    let needs_slot = request.required_capabilities.contains(&local_thread_slot());
    let mut candidates = workers
        .into_iter()
        .filter(|worker| worker.accepts_work() && (!needs_slot || worker.active_attempts == 0))
        .filter(|worker| task.host.is_satisfied_by(&worker.spec.host).is_ok())
        .filter_map(|worker| {
            let accelerator_devices =
                super::select_devices(&worker.spec.resources, &worker.allocated, request)?;
            if !super::fits(&worker.spec.resources, &worker.allocated, request) {
                return None;
            }
            Some(PlacementCandidate {
                worker_id: worker.spec.id,
                remaining_cpu_millicores: worker
                    .spec
                    .resources
                    .cpu_millicores
                    .saturating_sub(worker.allocated.cpu_millicores)
                    .saturating_sub(request.cpu_millicores),
                remaining_memory_bytes: worker
                    .spec
                    .resources
                    .memory_bytes
                    .saturating_sub(worker.allocated.memory_bytes)
                    .saturating_sub(request.memory_bytes),
                accelerator_devices,
            })
        })
        .collect::<Vec<_>>();
    candidates.sort_by_key(|candidate| {
        (
            candidate.remaining_cpu_millicores,
            candidate.remaining_memory_bytes,
            candidate.worker_id,
        )
    });
    candidates.into_iter().next()
}
