//! The selected native driver owns one consistent physical index space.
use runmat_accelerate_api::{
    AccelProviderFuture, GpuDeviceInventorySnapshot, GpuDeviceInventorySource, GpuInventoryQuery,
};

struct NativeInventory;
static INVENTORY: NativeInventory = NativeInventory;

pub(crate) fn install() {
    if let Err(error) = runmat_accelerate_api::register_gpu_device_inventory_source(&INVENTORY) {
        log::warn!("GPU driver inventory installation refused: {error}");
    }
}

impl GpuDeviceInventorySource for NativeInventory {
    fn registered_provider(
        &self,
        index: u32,
    ) -> Option<&'static dyn runmat_accelerate_api::AccelProvider> {
        #[cfg(feature = "wgpu")]
        {
            return crate::backend::wgpu::provider::inventory_registered_provider(index);
        }
        #[cfg(not(feature = "wgpu"))]
        {
            let _ = index;
            None
        }
    }
    fn registered_index(&self, provider: &dyn runmat_accelerate_api::AccelProvider) -> Option<u32> {
        #[cfg(feature = "wgpu")]
        {
            return crate::backend::wgpu::provider::inventory_registered_index(provider);
        }
        #[cfg(not(feature = "wgpu"))]
        {
            let _ = provider;
            None
        }
    }
    fn snapshot(
        &self,
        query: GpuInventoryQuery,
    ) -> AccelProviderFuture<'_, GpuDeviceInventorySnapshot> {
        Box::pin(async move {
            #[cfg(feature = "wgpu")]
            {
                let snapshot = crate::backend::wgpu::provider::device_inventory(query).await?;
                if !snapshot.rows.is_empty() {
                    return Ok(snapshot);
                }
                #[cfg(not(feature = "cuda"))]
                {
                    return Ok(snapshot);
                }
            }
            #[cfg(feature = "cuda")]
            {
                return crate::backend::cuda::device_inventory(query);
            }
            #[cfg(not(any(feature = "wgpu", feature = "cuda")))]
            {
                let _ = query;
                anyhow::bail!("this build has no physical GPU driver inventory backend")
            }
        })
    }
}
