use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use super::{
    matching::accelerator_leases_exactly_satisfy, AcceleratorDevice, AcceleratorDeviceLease,
    AcceleratorRequest, Capability,
};
use crate::ContractError;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceRequest {
    pub cpu_millicores: u32,
    pub memory_bytes: u64,
    pub scratch_bytes: u64,
    pub max_wall_millis: u64,
    pub max_artifact_bytes: u64,
    pub max_egress_bytes: u64,
    pub max_relay_bytes: u64,
    pub accelerators: Vec<AcceleratorRequest>,
    pub required_capabilities: BTreeSet<Capability>,
}

impl ResourceRequest {
    /// The time after which this task is stopped, or `None` when nobody chose a limit.
    ///
    /// `max_wall_millis` is always present because plans and reservations are compared by it. Code
    /// that stops a task, or rejects its result for the time it took, uses this method.
    pub const fn wall_limit_millis(&self) -> Option<u64> {
        runmat_types::planned_duration::wall_limit_millis(self.max_wall_millis)
    }

    /// The absolute time at which a task started at `started_millis` reaches its limit.
    pub const fn wall_deadline_millis(&self, started_millis: u64) -> Option<u64> {
        match self.wall_limit_millis() {
            Some(limit) => Some(started_millis.saturating_add(limit)),
            None => None,
        }
    }

    /// The task deadline that a granted duration needs to stay a limit.
    ///
    /// A host that grants a fixed time, such as a cluster allocation, may grant exactly the
    /// standing duration, which stops nothing by itself. The task then has to carry this deadline.
    /// Any other granted duration is already a limit and needs none.
    pub const fn granted_deadline_millis(&self, granted_at_millis: u64) -> Option<u64> {
        match self.wall_limit_millis() {
            Some(_) => None,
            None => Some(granted_at_millis.saturating_add(self.max_wall_millis)),
        }
    }

    pub fn validate(&self) -> Result<(), ContractError> {
        if self.cpu_millicores == 0 {
            return Err(ContractError::invalid(
                "cpu_millicores",
                "must be greater than zero",
            ));
        }
        if self.memory_bytes == 0 || self.max_wall_millis == 0 {
            return Err(ContractError::invalid(
                "resource request",
                "memory and maximum duration must be greater than zero",
            ));
        }
        let accelerator_count = self.accelerators.iter().try_fold(0usize, |total, request| {
            total.checked_add(usize::from(request.count))
        });
        if self.accelerators.len() > 16 || accelerator_count.is_none_or(|count| count > 16) {
            return Err(ContractError::Limit {
                field: "accelerators",
                limit: 16,
            });
        }
        for accelerator in &self.accelerators {
            accelerator.validate()?;
        }
        Ok(())
    }

    /// States why results of this size are refused, when they are larger than the request allows.
    pub fn refuse_results(&self, artifact_bytes: u64, egress_bytes: u64) -> Option<String> {
        let (required, maximum) = [
            (artifact_bytes, self.max_artifact_bytes),
            (egress_bytes, self.max_egress_bytes),
        ]
        .into_iter()
        .find(|(required, maximum)| required > maximum)?;
        let (results, limit) = distinct_sizes(required, maximum);
        Some(if maximum == self.memory_bytes {
            format!(
                "The results of this step are {results}; its memory allows {limit}. \
                 Request more memory for the run."
            )
        } else {
            format!("The results of this step are {results}; its plan allows {limit}.")
        })
    }
}

/// Two sizes in one unit, with as many decimals as different figures need to read differently.
pub fn distinct_sizes(first: u64, second: u64) -> (String, String) {
    let (unit, name) = if first.max(second) < 1_000_000_000 {
        (1e6, "MB")
    } else {
        (1e9, "GB")
    };
    let text = |bytes: u64, decimals: usize| format!("{:.decimals$} {name}", bytes as f64 / unit);
    let decimals = (1..9)
        .find(|decimals| text(first, *decimals) != text(second, *decimals))
        .unwrap_or(9);
    (text(first, decimals), text(second, decimals))
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceInventory {
    pub cpu_millicores: u32,
    pub memory_bytes: u64,
    pub scratch_bytes: u64,
    pub accelerators: Vec<AcceleratorDevice>,
    pub capabilities: BTreeSet<Capability>,
}

impl ResourceInventory {
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.cpu_millicores == 0 || self.memory_bytes == 0 {
            return Err(ContractError::invalid(
                "resource inventory",
                "CPU and memory must be non-zero",
            ));
        }
        if self
            .accelerators
            .windows(2)
            .any(|pair| pair[0].id >= pair[1].id)
        {
            return Err(ContractError::invalid(
                "resource inventory accelerators",
                "devices must be sorted and unique by identity",
            ));
        }
        for accelerator in &self.accelerators {
            accelerator.validate()?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceAssignment {
    pub accelerator_leases: Vec<AcceleratorDeviceLease>,
}

impl ResourceAssignment {
    pub fn validate(&self) -> Result<(), ContractError> {
        if self
            .accelerator_leases
            .windows(2)
            .any(|pair| pair[0].device_id >= pair[1].device_id)
        {
            return Err(ContractError::invalid(
                "resource assignment accelerator leases",
                "leases must be sorted and unique by device identity",
            ));
        }
        if self
            .accelerator_leases
            .iter()
            .map(|lease| &lease.allocation_domain)
            .collect::<BTreeSet<_>>()
            .len()
            != self.accelerator_leases.len()
        {
            return Err(ContractError::invalid(
                "resource assignment accelerator leases",
                "leases must be unique by physical allocation domain",
            ));
        }
        for lease in &self.accelerator_leases {
            lease.validate()?;
        }
        Ok(())
    }

    pub fn validate_for_request(&self, request: &ResourceRequest) -> Result<(), ContractError> {
        self.validate()?;
        request.validate()?;
        if !accelerator_leases_exactly_satisfy(&self.accelerator_leases, &request.accelerators) {
            return Err(ContractError::invalid(
                "resource assignment",
                "accelerator leases do not exactly satisfy the request",
            ));
        }
        Ok(())
    }
}
