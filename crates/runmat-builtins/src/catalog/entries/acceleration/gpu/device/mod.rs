use crate::*;
use runmat_types::{CapabilityRequirement, EffectKind, ExecutionStackRequirement};

mod contract;
mod documentation;
mod inference;
mod selector;
mod properties;
mod methods;
mod inventory;
pub use properties::{GpuDeviceProperty, GPU_DEVICE_CLASS};
#[cfg(test)]
mod tests;

pub use contract::*;
pub use methods::LIFECYCLE_ERROR as GPU_DEVICE_ERROR_LIFECYCLE;
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &inventory::COUNT,
    &inventory::TABLE,
    &GPU_DEVICE_CATALOG_ENTRY,
    &methods::PROPERTY_NAME,
    &methods::PROPERTY_INDEX,
    &methods::PROPERTY_UUID,
    &methods::PROPERTY_SELECTED,
    &methods::PROPERTY_AVAILABLE,
    &methods::PROPERTY_SUPPORTED,
    &methods::PROPERTY_LAST_ACCESSED,
    &methods::PROPERTY_TOTAL_MEMORY,
    &methods::PROPERTY_AVAILABLE_MEMORY,
    &methods::PROPERTY_CACHE_POLICY,
    &methods::PROPERTY_GRAPHICS_DRIVER_VERSION,
    &methods::PROPERTY_DRIVER_MODEL,
    &methods::PROPERTY_COMPUTE_MODE,
    &methods::PROPERTY_KERNEL_EXECUTION_TIMEOUT,
    &methods::PROPERTY_COMPUTE_CAPABILITY,
    &methods::PROPERTY_SUPPORTS_DOUBLE,
    &methods::PROPERTY_MULTIPROCESSOR_COUNT,
    &methods::PROPERTY_CLOCK_RATE_KHZ,
    &methods::PROPERTY_SINGLE_DOUBLE_RATIO,
    &methods::PROPERTY_MAX_THREADS_PER_BLOCK,
    &methods::PROPERTY_MAX_SHMEM_PER_BLOCK,
    &methods::PROPERTY_MAX_THREAD_BLOCK_SIZE,
    &methods::PROPERTY_MAX_GRID_SIZE,
    &methods::PROPERTY_SIMD_WIDTH,
    &methods::PROPERTY_TOOLKIT_VERSION,
    &methods::RESET,
    &methods::WAIT,
    &methods::SET_CACHE_POLICY,
];
pub use selector::{
    gpu_device_index_from_float, gpu_device_index_from_integer, GpuDeviceIndexError,
    GPU_DEVICE_ACTIVE_INDEX,
};

pub const GPU_DEVICE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "gpuDevice" },
    category: "acceleration/gpu",
    documentation: documentation::DOCUMENTATION,
    descriptor: &GPU_DEVICE_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::infer,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            EffectKind::EnvironmentRead,
            EffectKind::EnvironmentWrite,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        capabilities: &[CapabilityRequirement::Accelerator],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        // Provider capability is required by the call contract above. Device
        // inspection and lifecycle control execute on the host, not a kernel.
        accelerator: BuiltinAcceleratorPolicy::Forbidden,
        residency: BuiltinResidencyPolicy::Host,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::Unsupported,
    },
    link: BuiltinLinkContract {
        reachability: BuiltinReachability::Always,
        policy: BuiltinLinkPolicy::PortableRuntime,
        execution_stack: ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &GPU_DEVICE_EXTENSIONS,
    integer_capabilities: &GPU_DEVICE_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: false,
};
