//! Driver detection is distinct from provider support, execution leases and
//! session selection. One retained driver catalog owns all public GPU indices.
use crate::{AccelProvider, AccelProviderFuture, AcceleratorThreadBound};
#[cfg(not(target_arch = "wasm32"))]
use once_cell::sync::OnceCell;

pub const MAX_GPU_INVENTORY_DEVICES: usize = 256;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GpuInventoryQuery {
    /// Physical detection only. This must include unsupported/unavailable rows.
    Detected,
    /// Probe the selected computation backend without changing ambient selection.
    Computation,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GpuComputeCapability {
    pub major: u32,
    pub minor: u32,
}

#[derive(Clone)]
pub enum GpuDeviceSupport {
    NotQueried,
    Unsupported { reason: String },
    Supported(&'static dyn AccelProvider),
}

impl std::fmt::Debug for GpuDeviceSupport {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotQueried => formatter.write_str("NotQueried"),
            Self::Unsupported { reason } => formatter
                .debug_struct("Unsupported")
                .field("reason", reason)
                .finish(),
            Self::Supported(provider) => formatter
                .debug_tuple("Supported")
                .field(&provider.device_id())
                .finish(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct GpuDeviceInventoryRow {
    /// Stable one-based index into this retained driver catalog, also used by gpuDevice.
    pub index: u32,
    /// Driver-scoped identity. This is not a guessed cross-driver hardware UUID.
    pub driver: String,
    pub selector: String,
    pub name: String,
    /// An actual NVIDIA driver query only; never a Vulkan/Metal feature version.
    pub compute_capability: Option<GpuComputeCapability>,
    pub support: GpuDeviceSupport,
}

#[derive(Clone, Debug)]
pub struct GpuDeviceInventorySnapshot {
    pub rows: Vec<GpuDeviceInventoryRow>,
}

impl GpuDeviceInventorySnapshot {
    pub fn validate(&self, query: GpuInventoryQuery) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.rows.len() <= MAX_GPU_INVENTORY_DEVICES,
            "GPU driver inventory exceeds its device bound"
        );
        let mut identities = std::collections::BTreeSet::new();
        let mut owners = std::collections::BTreeSet::new();
        for (offset, row) in self.rows.iter().enumerate() {
            anyhow::ensure!(
                row.index as usize == offset + 1,
                "GPU inventory indices are not contiguous and one-based"
            );
            anyhow::ensure!(
                !row.driver.is_empty() && !row.selector.is_empty() && !row.name.is_empty(),
                "GPU inventory identity/name is empty"
            );
            anyhow::ensure!(
                row.driver.len() <= 256 && row.selector.len() <= 256 && row.name.len() <= 4096,
                "GPU inventory text exceeds its bound"
            );
            anyhow::ensure!(
                identities.insert((&row.driver, &row.selector)),
                "GPU inventory repeats a driver identity"
            );
            match &row.support {
                GpuDeviceSupport::NotQueried => anyhow::ensure!(
                    query == GpuInventoryQuery::Detected,
                    "GPU computation inventory did not query support"
                ),
                GpuDeviceSupport::Supported(provider) => {
                    anyhow::ensure!(
                        provider.gpu_device_control().is_some(),
                        "GPU inventory owner has no device-control contract"
                    );
                    anyhow::ensure!(
                        owners.insert(provider.device_id()),
                        "GPU inventory repeats a computation owner"
                    );
                }
                GpuDeviceSupport::Unsupported { reason } => {
                    anyhow::ensure!(!reason.is_empty(), "unsupported GPU row has no reason")
                }
            }
        }
        Ok(())
    }
}

pub trait GpuDeviceInventorySource: AcceleratorThreadBound {
    fn snapshot(
        &self,
        query: GpuInventoryQuery,
    ) -> AccelProviderFuture<'_, GpuDeviceInventorySnapshot>;
    /// Allocation-free lookup of retained owners; no discovery or authorization.
    fn registered_provider(&self, _index: u32) -> Option<&'static dyn AccelProvider> {
        None
    }
    fn registered_index(&self, _provider: &dyn AccelProvider) -> Option<u32> {
        None
    }
}

#[cfg(not(target_arch = "wasm32"))]
static SOURCE: OnceCell<&'static dyn GpuDeviceInventorySource> = OnceCell::new();

/// Install one physical driver owner. Queries do not infer inventory from the
/// set of compute providers, which omits unsupported/unavailable hardware.
#[cfg(not(target_arch = "wasm32"))]
pub fn register_gpu_device_inventory_source(
    source: &'static dyn GpuDeviceInventorySource,
) -> anyhow::Result<()> {
    if let Some(existing) = SOURCE.get() {
        anyhow::ensure!(
            std::ptr::eq(*existing, source),
            "a different GPU inventory driver is already installed"
        );
        return Ok(());
    }
    if SOURCE.set(source).is_err() {
        return register_gpu_device_inventory_source(source);
    }
    Ok(())
}

pub fn gpu_device_inventory_snapshot(
    query: GpuInventoryQuery,
) -> AccelProviderFuture<'static, GpuDeviceInventorySnapshot> {
    Box::pin(async move {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let source = SOURCE.get().ok_or_else(|| {
                anyhow::anyhow!("physical GPU driver inventory is unavailable in this host")
            })?;
            let snapshot = source.snapshot(query).await?;
            snapshot.validate(query)?;
            Ok(snapshot)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let snapshot = browser_inventory();
            snapshot.validate(query)?;
            Ok(snapshot)
        }
    })
}

/// A browser cannot enumerate physical adapters. The only devices it can
/// report are the WebGPU adapters RunMat registered as device-control owners,
/// in the same order `gpuDevice(index)` selects them on this host. With none
/// registered the inventory is empty, so `gpuDeviceCount` returns 0.
#[cfg(target_arch = "wasm32")]
fn browser_inventory() -> GpuDeviceInventorySnapshot {
    let mut rows = Vec::new();
    let mut after = None;
    while let Some((id, provider)) = crate::next_registered_provider(after) {
        after = Some(id);
        if rows.len() >= MAX_GPU_INVENTORY_DEVICES
            || !crate::device_control_provider_is_authorized(provider)
        {
            continue;
        }
        let Some(control) = provider.gpu_device_control() else {
            continue;
        };
        let facts = control.gpu_device_facts();
        let name = if facts.name.is_empty() {
            "WebGPU adapter".to_string()
        } else {
            facts.name.chars().take(4096).collect()
        };
        rows.push(GpuDeviceInventoryRow {
            index: rows.len() as u32 + 1,
            driver: "webgpu".into(),
            selector: format!("provider-{id}"),
            name,
            compute_capability: None,
            support: GpuDeviceSupport::Supported(provider),
        });
    }
    GpuDeviceInventorySnapshot { rows }
}

pub fn gpu_device_inventory_is_installed() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        SOURCE.get().is_some()
    }
    #[cfg(target_arch = "wasm32")]
    {
        false
    }
}

pub fn gpu_inventory_registered_provider(index: u32) -> Option<&'static dyn AccelProvider> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        SOURCE.get()?.registered_provider(index)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = index;
        None
    }
}
pub fn gpu_inventory_registered_index(provider: &dyn AccelProvider) -> Option<u32> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        SOURCE.get()?.registered_index(provider)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = provider;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn detection_rows_do_not_acquire_computation_support_or_drop_unsupported_devices() {
        let mut inventory = GpuDeviceInventorySnapshot {
            rows: vec![GpuDeviceInventoryRow {
                index: 1,
                driver: "fixture".into(),
                selector: "physical-0".into(),
                name: "detected hardware".into(),
                compute_capability: None,
                support: GpuDeviceSupport::NotQueried,
            }],
        };
        inventory.validate(GpuInventoryQuery::Detected).unwrap();
        assert!(inventory.validate(GpuInventoryQuery::Computation).is_err());
        inventory.rows[0].support = GpuDeviceSupport::Unsupported {
            reason: "no computation backend".into(),
        };
        inventory.validate(GpuInventoryQuery::Computation).unwrap();
        assert_eq!(inventory.rows.len(), 1);
        inventory.rows[0].index = 2;
        assert!(inventory.validate(GpuInventoryQuery::Detected).is_err());
    }
}
