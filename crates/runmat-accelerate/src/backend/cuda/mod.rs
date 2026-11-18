mod allocation_state;
mod driver;
mod provider;
mod transfer;

pub use provider::{register_cuda_provider, CudaProvider};

pub(crate) fn device_inventory(
    query: runmat_accelerate_api::GpuInventoryQuery,
) -> anyhow::Result<runmat_accelerate_api::GpuDeviceInventorySnapshot> {
    use runmat_accelerate_api::{
        GpuDeviceInventoryRow, GpuDeviceInventorySnapshot, GpuDeviceSupport, GpuInventoryQuery,
    };
    static DETECTED: once_cell::sync::OnceCell<
        Vec<(String, Option<runmat_accelerate_api::GpuComputeCapability>)>,
    > = once_cell::sync::OnceCell::new();
    let detected = DETECTED.get_or_try_init(|| match driver::CudaDriver::load()? {
        Some(driver) => driver.detected_devices(),
        None => Ok(Vec::new()),
    })?;
    let rows = detected.iter().enumerate().map(|(offset, (name, capability))| GpuDeviceInventoryRow {
        index: (offset + 1) as u32, driver: "cuda-driver".into(), selector: format!("cuda-ordinal-{offset}"), name: name.clone(), compute_capability: *capability,
        support: match query { GpuInventoryQuery::Detected => GpuDeviceSupport::NotQueried, GpuInventoryQuery::Computation => GpuDeviceSupport::Unsupported { reason: "the CUDA extension provider does not implement the general GPUDevice computation/control contract".into() } },
    }).collect();
    Ok(GpuDeviceInventorySnapshot { rows })
}
