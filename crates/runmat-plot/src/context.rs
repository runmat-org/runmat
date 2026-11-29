#[cfg(target_arch = "wasm32")]
use runmat_thread_local::runmat_thread_local;
#[cfg(target_arch = "wasm32")]
use std::cell::RefCell;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{OnceLock, RwLock};

/// Shared WGPU instance/device/queue triple exported by a host acceleration provider.
#[derive(Clone)]
pub struct SharedWgpuContext {
    pub instance: Arc<wgpu::Instance>,
    pub access: runmat_accelerate_api::WgpuDeviceAccess,
    pub adapter: Arc<wgpu::Adapter>,
    pub adapter_info: wgpu::AdapterInfo,
    pub limits: wgpu::Limits,
    pub features: wgpu::Features,
}

#[cfg(not(target_arch = "wasm32"))]
static GLOBAL_CONTEXT: OnceLock<RwLock<Option<SharedWgpuContext>>> = OnceLock::new();

#[cfg(target_arch = "wasm32")]
runmat_thread_local! {
    static GLOBAL_CONTEXT: RefCell<Option<SharedWgpuContext>> = RefCell::new(None);
}

#[cfg(not(target_arch = "wasm32"))]
fn global_context() -> &'static RwLock<Option<SharedWgpuContext>> {
    GLOBAL_CONTEXT.get_or_init(|| RwLock::new(None))
}

/// The shared context when its device can run the plot render pipelines.
///
/// The plot shaders read depth textures with `textureLoad`, which the GL
/// backend cannot translate, so a provider that settled on a GL adapter (for
/// example a headless Linux host whose only Vulkan driver is a software
/// rasterizer) would build no plot pipelines and draw empty axes. Windows and
/// exporters then open their own device on a primary backend instead, and
/// GPU-resident plot data still draws through the foreign-device path.
pub fn shared_plot_render_context() -> Option<SharedWgpuContext> {
    shared_wgpu_context().filter(|ctx| plot_pipelines_supported(ctx.adapter_info.backend))
}

/// Whether the plot render pipelines build on adapters of this backend.
pub fn plot_pipelines_supported(backend: wgpu::Backend) -> bool {
    backend != wgpu::Backend::Gl
}

/// Backends a dedicated plot device may open: the `WGPU_BACKEND` choice when set,
/// otherwise the primary backends (every one except GL). The browser opens
/// WebGPU.
pub fn plot_render_backends() -> wgpu::Backends {
    #[cfg(target_arch = "wasm32")]
    {
        wgpu::Backends::BROWSER_WEBGPU
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY)
    }
}

/// Install a shared context that other subsystems (GUI, exporters, web) can reuse.
pub fn install_shared_wgpu_context(context: SharedWgpuContext) {
    #[cfg(not(target_arch = "wasm32"))]
    if let Ok(mut slot) = global_context().write() {
        *slot = Some(context);
    }
    #[cfg(target_arch = "wasm32")]
    GLOBAL_CONTEXT.with(|cell| {
        *cell.borrow_mut() = Some(context);
    });
}

/// Retrieve the shared context if one has been installed.
pub fn shared_wgpu_context() -> Option<SharedWgpuContext> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        global_context()
            .read()
            .ok()
            .and_then(|context| context.clone())
    }
    #[cfg(target_arch = "wasm32")]
    {
        GLOBAL_CONTEXT.with(|cell| cell.borrow().clone())
    }
}
