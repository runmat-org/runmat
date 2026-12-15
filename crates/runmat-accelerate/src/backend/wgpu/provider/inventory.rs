//! Retain adapter identities once. Default creation, indexed selection and
//! physical inventory share these exact adapter objects rather than names.
use super::*;
use runmat_accelerate_api::{
    GpuDeviceInventoryRow, GpuDeviceInventorySnapshot, GpuDeviceSupport, GpuInventoryQuery,
};

struct Entry {
    adapter: Arc<wgpu::Adapter>,
    info: wgpu::AdapterInfo,
    owner: OnceCell<Result<&'static WgpuProvider, String>>,
    initialization: futures::lock::Mutex<()>,
}
struct Catalog {
    instance: Arc<wgpu::Instance>,
    entries: Vec<Entry>,
}
static CATALOG: OnceCell<Catalog> = OnceCell::new();

pub(in crate::backend::wgpu::provider) fn registered_provider(
    index: u32,
) -> Option<&'static dyn AccelProvider> {
    let entry = CATALOG.get()?.entries.get(index.checked_sub(1)? as usize)?;
    match entry.owner.get()? {
        Ok(provider) => Some(*provider),
        Err(_) => None,
    }
}
pub(in crate::backend::wgpu::provider) fn registered_index(
    provider: &dyn AccelProvider,
) -> Option<u32> {
    CATALOG.get()?.entries.iter().position(|entry| matches!(entry.owner.get(), Some(Ok(owner)) if runmat_accelerate_api::same_provider_instance(*owner, provider))).map(|offset| (offset + 1) as u32)
}

// A headless Linux host with a usable software Vulkan adapter and no
// graphics devices cannot add a physical adapter via the automatic EGL
// fallback. Explicit backend requests still go directly to that backend.
fn secondary_probe_needed(software_primary: bool) -> bool {
    !cfg!(target_os = "linux")
        || !software_primary
        || ["DISPLAY", "WAYLAND_DISPLAY", "WAYLAND_SOCKET"]
            .iter()
            .any(|key| std::env::var_os(key).is_some())
        || ["/dev/dri", "/dev/nvidiactl", "/dev/dxg"]
            .iter()
            .any(|path| std::path::Path::new(path).try_exists().unwrap_or(true))
}

fn catalog(mut descriptor: wgpu::InstanceDescriptor) -> Result<&'static Catalog> {
    CATALOG.get_or_try_init(move || {
        #[cfg(not(target_os = "windows"))]
        let (primary, secondary) =
            super::init::adapter::backend_candidates(wgpu::Backends::from_env());
        #[cfg(target_os = "windows")]
        let (primary, secondary): (_, Option<wgpu::Backends>) = (descriptor.backends, None);
        descriptor.backends = primary;
        let mut instance = Arc::new(crate::backend::wgpu::compat::instance_new(
            descriptor.clone(),
        ));
        let mut adapters = detected(&instance, primary);
        if adapters.is_empty() {
            let primary_has_software = !instance.enumerate_adapters(primary).is_empty();
            if let Some(secondary) =
                secondary.filter(|_| secondary_probe_needed(primary_has_software))
            {
                // A primary driver with only a software adapter (a Vulkan CPU
                // rasterizer) stays the instance for the no-hardware fallback
                // request: plots render there completely, while the secondary
                // GL driver cannot build their depth-reading pipelines and
                // drops every GPU-drawn layer ("FBO incomplete").
                let secondary_instance = Arc::new(crate::backend::wgpu::compat::instance_new(
                    wgpu::InstanceDescriptor {
                        backends: secondary,
                        ..descriptor.clone()
                    },
                ));
                let secondary_adapters = detected(&secondary_instance, secondary);
                if !secondary_adapters.is_empty() || !primary_has_software {
                    // Retire the primary before keeping the secondary driver.
                    drop(instance);
                    instance = secondary_instance;
                    adapters = secondary_adapters;
                }
            }
        }
        anyhow::ensure!(
            adapters.len() <= runmat_accelerate_api::MAX_GPU_INVENTORY_DEVICES,
            "WGPU adapter inventory exceeds its bound"
        );
        let entries = adapters
            .into_iter()
            .map(|adapter| {
                let info = adapter.get_info();
                Entry {
                    adapter: Arc::new(adapter),
                    info,
                    owner: OnceCell::new(),
                    initialization: futures::lock::Mutex::new(()),
                }
            })
            .collect();
        Ok(Catalog { instance, entries })
    })
}

fn detected(instance: &wgpu::Instance, backends: wgpu::Backends) -> Vec<wgpu::Adapter> {
    instance
        .enumerate_adapters(backends)
        .into_iter()
        .filter(|adapter| adapter.get_info().device_type != wgpu::DeviceType::Cpu)
        .collect()
}

fn preferred<'a>(catalog: &'a Catalog, options: &WgpuProviderOptions) -> Option<&'a Entry> {
    catalog
        .entries
        .iter()
        .min_by_key(|entry| preference_score(options.power_preference, entry.info.device_type))
}

fn preference_score(preference: wgpu::PowerPreference, kind: wgpu::DeviceType) -> u8 {
    match (preference, kind) {
        (wgpu::PowerPreference::HighPerformance, wgpu::DeviceType::DiscreteGpu) => 0,
        (wgpu::PowerPreference::LowPower, wgpu::DeviceType::IntegratedGpu) => 0,
        (_, wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu) => 1,
        _ => 2,
    }
}

pub(super) async fn request(
    descriptor: wgpu::InstanceDescriptor,
    options: &WgpuProviderOptions,
) -> Result<(Arc<wgpu::Instance>, Arc<wgpu::Adapter>)> {
    let catalog = catalog(descriptor)?;
    if !options.force_fallback_adapter {
        if let Some(entry) = preferred(catalog, options) {
            return Ok((catalog.instance.clone(), entry.adapter.clone()));
        }
    }
    let adapter = catalog
        .instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: options.power_preference,
            force_fallback_adapter: options.force_fallback_adapter,
            compatible_surface: None,
        })
        .await
        .ok_or_else(|| anyhow!("wgpu: no compatible adapter found"))?;
    Ok((catalog.instance.clone(), Arc::new(adapter)))
}

async fn probe(
    catalog: &'static Catalog,
    entry: &'static Entry,
    options: WgpuProviderOptions,
) -> Result<&'static WgpuProvider> {
    let _initialization = entry.initialization.lock().await;
    if let Some(result) = entry.owner.get() {
        let provider = result
            .as_ref()
            .copied()
            .map_err(|error| anyhow!(error.clone()))?;
        anyhow::ensure!(
            match options.precision {
                WgpuPrecisionPolicy::Automatic => true,
                WgpuPrecisionPolicy::RequireF32 => provider.precision() == ProviderPrecision::F32,
                WgpuPrecisionPolicy::RequireF64 => provider.precision() == ProviderPrecision::F64,
            },
            "retained WGPU adapter owner does not satisfy the requested precision policy"
        );
        return Ok(provider);
    }
    let result = WgpuProvider::from_retained_adapter(
        options,
        catalog.instance.clone(),
        entry.adapter.clone(),
    )
    .await
    .map(|provider| {
        // Registry fallback participates in ambient gpuArray/canUseGPU
        // selection. A read-only support probe retains the owner here only;
        // default initialization or explicit gpuDevice selection registers it.
        let retained: &'static WgpuProvider = Box::leak(Box::new(provider));
        retained
    })
    .map_err(|error| error.to_string());
    let output = result
        .as_ref()
        .copied()
        .map_err(|error| anyhow!(error.clone()));
    let _ = entry.owner.set(result);
    output
}

pub(in crate::backend::wgpu::provider) async fn preferred_provider(
    options: WgpuProviderOptions,
) -> Result<&'static WgpuProvider> {
    let catalog = catalog(WgpuProvider::instance_descriptor()?)?;
    if !options.force_fallback_adapter {
        if let Some(entry) = preferred(catalog, &options) {
            return probe(catalog, entry, options).await;
        }
    }
    // Software fallback remains an explicit computation option but is not
    // advertised as detected physical GPU hardware.
    let provider = WgpuProvider::new_async(options).await?;
    Ok(Box::leak(Box::new(provider)))
}

pub(in crate::backend::wgpu::provider) async fn snapshot(
    query: GpuInventoryQuery,
) -> Result<GpuDeviceInventorySnapshot> {
    let catalog = catalog(WgpuProvider::instance_descriptor()?)?;
    let mut rows = Vec::with_capacity(catalog.entries.len());
    for (offset, entry) in catalog.entries.iter().enumerate() {
        let support = match query {
            GpuInventoryQuery::Detected => match entry.owner.get() {
                Some(Ok(provider)) => GpuDeviceSupport::Supported(*provider),
                Some(Err(reason)) => GpuDeviceSupport::Unsupported {
                    reason: reason.clone(),
                },
                None => GpuDeviceSupport::NotQueried,
            },
            GpuInventoryQuery::Computation => {
                match probe(catalog, entry, WgpuProviderOptions::default()).await {
                    Ok(provider) => GpuDeviceSupport::Supported(provider),
                    Err(error) => GpuDeviceSupport::Unsupported {
                        reason: error.to_string(),
                    },
                }
            }
        };
        rows.push(GpuDeviceInventoryRow {
            index: (offset + 1) as u32,
            driver: format!("wgpu:{:?}", entry.info.backend),
            selector: format!("retained-adapter-{offset}"),
            name: entry.info.name.clone(),
            compute_capability: None,
            support,
        });
    }
    Ok(GpuDeviceInventorySnapshot { rows })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn adapter_preference_selects_an_owner_without_reordering_physical_indices() {
        assert!(
            preference_score(
                wgpu::PowerPreference::HighPerformance,
                wgpu::DeviceType::DiscreteGpu
            ) < preference_score(
                wgpu::PowerPreference::HighPerformance,
                wgpu::DeviceType::IntegratedGpu
            )
        );
        assert!(
            preference_score(
                wgpu::PowerPreference::LowPower,
                wgpu::DeviceType::IntegratedGpu
            ) < preference_score(
                wgpu::PowerPreference::LowPower,
                wgpu::DeviceType::DiscreteGpu
            )
        );
    }

    #[test]
    #[ignore = "requires coordinator-scheduled physical WGPU hardware; not software or fixture evidence"]
    fn native_driver_inventory_and_default_provider_share_exact_retained_adapter_indices() {
        pollster::block_on(async {
            let before = runmat_accelerate_api::provider_without_registry_allocation();
            let selected = preferred_provider(WgpuProviderOptions::default())
                .await
                .unwrap();
            let detected = snapshot(GpuInventoryQuery::Detected).await.unwrap();
            assert!(!detected.rows.is_empty(), "physical GPU catalog required");
            let computed = snapshot(GpuInventoryQuery::Computation).await.unwrap();
            assert_eq!(detected.rows.len(), computed.rows.len());
            let index =
                registered_index(selected).expect("default owner has a physical driver index");
            assert!(runmat_accelerate_api::same_provider_instance(
                registered_provider(index).unwrap(),
                selected
            ));
            for (offset, row) in computed.rows.iter().enumerate() {
                assert_eq!(row.index as usize, offset + 1);
                assert_eq!(row.selector, detected.rows[offset].selector);
                if let GpuDeviceSupport::Supported(owner) = &row.support {
                    assert_eq!(registered_index(*owner), Some(row.index));
                    assert!(runmat_accelerate_api::same_provider_instance(
                        *owner,
                        registered_provider(row.index).unwrap()
                    ));
                }
            }
            let after = runmat_accelerate_api::provider_without_registry_allocation();
            assert!(
                match (before, after) {
                    (Some(before), Some(after)) =>
                        runmat_accelerate_api::same_provider_instance(before, after),
                    (None, None) => true,
                    _ => false,
                },
                "inventory must not change ambient selection"
            );
        });
    }
}
