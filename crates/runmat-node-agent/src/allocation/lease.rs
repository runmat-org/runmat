use std::collections::BTreeSet;

use runmat_execution::resource::{
    accelerator_devices_exactly_satisfy, AcceleratorAllocationDomainId,
};
use runmat_execution_transport_native::control::{NodeAllocation, NodeInventory};

use crate::{AgentError, AgentResult};

pub fn validate_offer(
    allocation: &NodeAllocation,
    inventory: &NodeInventory,
    now_millis: i64,
) -> AgentResult<()> {
    if allocation.state != "offered"
        || allocation.fencing_token == 0
        || allocation.expires_at_millis <= now_millis
    {
        return Err(AgentError::AllocationRejected(
            "lease is stale, expired, or not offered".to_string(),
        ));
    }
    validate_resources(allocation, inventory)
}

pub fn validate_active(
    allocation: &NodeAllocation,
    inventory: &NodeInventory,
    now_millis: i64,
) -> AgentResult<()> {
    if allocation.state != "active"
        || allocation.fencing_token == 0
        || allocation.expires_at_millis <= now_millis
    {
        return Err(AgentError::AllocationRejected(
            "lease is stale, expired, or not active".to_string(),
        ));
    }
    validate_resources(allocation, inventory)
}

/// The new allocations that fit a node, and those that do not, with the reason.
pub type Fitting<'a> = (
    Vec<&'a NodeAllocation>,
    Vec<(&'a NodeAllocation, AgentError)>,
);

/// Separates the live allocations that do not run yet into those that fit this node beside the
/// running ones, in the order of the server, and those that do not.
///
/// What runs is never questioned here: it fitted when it was started, and nothing is started in
/// its place while it runs.
pub fn fitting<'a>(
    allocations: &'a [NodeAllocation],
    runs: impl Fn(&NodeAllocation) -> bool,
    inventory: &NodeInventory,
    now_millis: i64,
) -> Fitting<'a> {
    let mut held = Held::default();
    let (mut fitting, mut refused) = (Vec::new(), Vec::new());
    for allocation in allocations.iter().filter(|allocation| runs(allocation)) {
        if held.ids.insert(&allocation.id) {
            held.add(allocation);
        }
    }
    for allocation in allocations.iter().filter(|allocation| {
        matches!(allocation.state.as_str(), "offered" | "active")
            && allocation.expires_at_millis > now_millis
    }) {
        // The server listed it twice; returning the second would return the first as well.
        if !held.ids.insert(&allocation.id) {
            continue;
        }
        match held.admit(allocation, inventory, now_millis) {
            Ok(()) => {
                held.add(allocation);
                fitting.push(allocation);
            }
            Err(error) => refused.push((allocation, error)),
        }
    }
    (fitting, refused)
}

/// What the allocations of a node hold together.
#[derive(Default)]
struct Held<'a> {
    ids: BTreeSet<&'a str>,
    cpu_millicores: u64,
    memory_bytes: u64,
    scratch_bytes: u64,
    /// The physical devices, of which two allocations may see different views.
    devices: BTreeSet<&'a AcceleratorAllocationDomainId>,
}

impl<'a> Held<'a> {
    fn add(&mut self, allocation: &'a NodeAllocation) {
        let resources = &allocation.resources;
        self.cpu_millicores = self.cpu_millicores.saturating_add(resources.cpu_millicores);
        self.memory_bytes = self.memory_bytes.saturating_add(resources.memory_bytes);
        self.scratch_bytes = self.scratch_bytes.saturating_add(resources.scratch_bytes);
        for device in &allocation.accelerator_devices {
            self.devices.insert(&device.allocation_domain);
        }
    }

    fn admit(
        &self,
        allocation: &NodeAllocation,
        inventory: &NodeInventory,
        now_millis: i64,
    ) -> AgentResult<()> {
        const GIB: f64 = (1_u64 << 30) as f64;
        let resources = &allocation.resources;
        let mut missing = [
            (
                resources.cpu_millicores,
                self.cpu_millicores,
                inventory.cpu_millicores,
                1e3,
                "cores",
            ),
            (
                resources.memory_bytes,
                self.memory_bytes,
                inventory.memory_bytes,
                GIB,
                "GiB of memory",
            ),
        ]
        .into_iter()
        .filter(|(asked, held, available, ..)| asked.saturating_add(*held) > *available)
        .map(|(asked, held, available, unit, name)| {
            format!(
                "it asks for {:.1} {name}, others hold {:.1}, and this node has {:.1}",
                asked as f64 / unit,
                held as f64 / unit,
                available as f64 / unit
            )
        })
        .collect::<Vec<_>>();
        let disk = resources.scratch_bytes;
        if disk.saturating_add(self.scratch_bytes) > inventory.scratch_bytes {
            let gigabytes = |bytes: u64| format!("{:.1} GB", bytes as f64 / 1e9);
            let mut text = format!(
                "it needs {} of disk, {} free",
                gigabytes(disk),
                gigabytes(inventory.scratch_bytes)
            );
            if self.scratch_bytes > 0 {
                text += &format!(", of which others hold {}", gigabytes(self.scratch_bytes));
            }
            missing.push(text);
        }
        let asked = allocation.accelerator_devices.len();
        let taken = allocation
            .accelerator_devices
            .iter()
            .filter(|device| self.devices.contains(&device.allocation_domain))
            .count();
        if taken > 0 {
            missing.push(format!(
                "it asks for {asked} GPU(s), and others hold {taken} of them"
            ));
        }
        // Disk that is taken now can become free again, unlike cores or memory the node never had.
        let empty = NodeInventory {
            scratch_bytes: u64::MAX,
            ..inventory.clone()
        };
        let valid = match allocation.state.as_str() {
            "offered" => validate_offer(allocation, &empty, now_millis),
            _ => validate_active(allocation, &empty, now_millis),
        };
        match (missing.is_empty(), valid) {
            (true, valid) => valid,
            (false, Ok(())) => Err(AgentError::NoRoom(missing.join("; "))),
            (false, Err(_)) => Err(AgentError::AllocationRejected(missing.join("; "))),
        }
    }
}

fn validate_resources(allocation: &NodeAllocation, inventory: &NodeInventory) -> AgentResult<()> {
    let request = &allocation.resources;
    if request.cpu_millicores > inventory.cpu_millicores
        || request.memory_bytes > inventory.memory_bytes
        || request.scratch_bytes > inventory.scratch_bytes
        || !accelerator_devices_exactly_satisfy(
            &allocation.accelerator_devices,
            &request.accelerators,
        )
        || allocation.accelerator_devices.iter().any(|assigned| {
            inventory
                .accelerators
                .iter()
                .find(|available| available.id == assigned.id)
                != Some(assigned)
        })
    {
        return Err(AgentError::AllocationRejected(
            "its cores, memory, disk or GPUs are not those of this node".to_string(),
        ));
    }
    Ok(())
}
