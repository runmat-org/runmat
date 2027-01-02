//! Canonical GPUDevice class/member identities. Executable property dispatch
//! carries this enum; display spelling is never its semantic authority.
//! The property set and order follow the MATLAB R2026a `parallel.gpu.GPUDevice`
//! reference page (Identity, State, Memory, Driver, Capabilities, Kernel
//! Programming).
pub const GPU_DEVICE_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("parallel.gpu.GPUDevice");

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GpuDeviceProperty {
    Name,
    Index,
    Uuid,
    DeviceSelected,
    DeviceAvailable,
    DeviceSupported,
    LastAccessed,
    TotalMemory,
    AvailableMemory,
    CachePolicy,
    GraphicsDriverVersion,
    DriverModel,
    ComputeMode,
    KernelExecutionTimeout,
    ComputeCapability,
    SupportsDouble,
    MultiprocessorCount,
    ClockRateKHz,
    SingleDoubleRatio,
    MaxThreadsPerBlock,
    MaxShmemPerBlock,
    MaxThreadBlockSize,
    MaxGridSize,
    SIMDWidth,
    ToolkitVersion,
}
impl GpuDeviceProperty {
    pub const ALL: [Self; 25] = [
        Self::Name,
        Self::Index,
        Self::Uuid,
        Self::DeviceSelected,
        Self::DeviceAvailable,
        Self::DeviceSupported,
        Self::LastAccessed,
        Self::TotalMemory,
        Self::AvailableMemory,
        Self::CachePolicy,
        Self::GraphicsDriverVersion,
        Self::DriverModel,
        Self::ComputeMode,
        Self::KernelExecutionTimeout,
        Self::ComputeCapability,
        Self::SupportsDouble,
        Self::MultiprocessorCount,
        Self::ClockRateKHz,
        Self::SingleDoubleRatio,
        Self::MaxThreadsPerBlock,
        Self::MaxShmemPerBlock,
        Self::MaxThreadBlockSize,
        Self::MaxGridSize,
        Self::SIMDWidth,
        Self::ToolkitVersion,
    ];
    pub const fn name(self) -> &'static str {
        match self {
            Self::Name => "Name",
            Self::Index => "Index",
            Self::Uuid => "UUID",
            Self::DeviceSelected => "DeviceSelected",
            Self::DeviceAvailable => "DeviceAvailable",
            Self::DeviceSupported => "DeviceSupported",
            Self::LastAccessed => "LastAccessed",
            Self::TotalMemory => "TotalMemory",
            Self::AvailableMemory => "AvailableMemory",
            Self::CachePolicy => "CachePolicy",
            Self::GraphicsDriverVersion => "GraphicsDriverVersion",
            Self::DriverModel => "DriverModel",
            Self::ComputeMode => "ComputeMode",
            Self::KernelExecutionTimeout => "KernelExecutionTimeout",
            Self::ComputeCapability => "ComputeCapability",
            Self::SupportsDouble => "SupportsDouble",
            Self::MultiprocessorCount => "MultiprocessorCount",
            Self::ClockRateKHz => "ClockRateKHz",
            Self::SingleDoubleRatio => "SingleDoubleRatio",
            Self::MaxThreadsPerBlock => "MaxThreadsPerBlock",
            Self::MaxShmemPerBlock => "MaxShmemPerBlock",
            Self::MaxThreadBlockSize => "MaxThreadBlockSize",
            Self::MaxGridSize => "MaxGridSize",
            Self::SIMDWidth => "SIMDWidth",
            Self::ToolkitVersion => "ToolkitVersion",
        }
    }
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|property| property.name() == name)
    }
    pub const fn binding(self) -> &'static str {
        match self {
            Self::Name => "__runmat_gpudevice_name",
            Self::Index => "__runmat_gpudevice_index",
            Self::Uuid => "__runmat_gpudevice_uuid",
            Self::DeviceSelected => "__runmat_gpudevice_selected",
            Self::DeviceAvailable => "__runmat_gpudevice_available",
            Self::DeviceSupported => "__runmat_gpudevice_supported",
            Self::LastAccessed => "__runmat_gpudevice_last_accessed",
            Self::TotalMemory => "__runmat_gpudevice_total_memory",
            Self::AvailableMemory => "__runmat_gpudevice_available_memory",
            Self::CachePolicy => "__runmat_gpudevice_cache_policy",
            Self::GraphicsDriverVersion => "__runmat_gpudevice_graphics_driver_version",
            Self::DriverModel => "__runmat_gpudevice_driver_model",
            Self::ComputeMode => "__runmat_gpudevice_compute_mode",
            Self::KernelExecutionTimeout => "__runmat_gpudevice_kernel_execution_timeout",
            Self::ComputeCapability => "__runmat_gpudevice_compute_capability",
            Self::SupportsDouble => "__runmat_gpudevice_supports_double",
            Self::MultiprocessorCount => "__runmat_gpudevice_multiprocessor_count",
            Self::ClockRateKHz => "__runmat_gpudevice_clock_rate_khz",
            Self::SingleDoubleRatio => "__runmat_gpudevice_single_double_ratio",
            Self::MaxThreadsPerBlock => "__runmat_gpudevice_max_threads_per_block",
            Self::MaxShmemPerBlock => "__runmat_gpudevice_max_shmem_per_block",
            Self::MaxThreadBlockSize => "__runmat_gpudevice_max_thread_block_size",
            Self::MaxGridSize => "__runmat_gpudevice_max_grid_size",
            Self::SIMDWidth => "__runmat_gpudevice_simd_width",
            Self::ToolkitVersion => "__runmat_gpudevice_toolkit_version",
        }
    }
    pub fn fact(self) -> runmat_types::ValueFact {
        use runmat_types::*;
        let double = || {
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            })
        };
        let mut fact = match self {
            Self::Name
            | Self::Uuid
            | Self::CachePolicy
            | Self::GraphicsDriverVersion
            | Self::DriverModel
            | Self::ComputeMode
            | Self::ComputeCapability => ValueFact::proven(
                ValueKindFact::Character,
                ShapeFact::from(vec![Some(1), None]),
                StorageFact::Dense,
            ),
            Self::DeviceSelected
            | Self::DeviceAvailable
            | Self::DeviceSupported
            | Self::KernelExecutionTimeout
            | Self::SupportsDouble => ValueFact::scalar(ValueKindFact::Logical),
            Self::MaxThreadBlockSize | Self::MaxGridSize => ValueFact::proven(
                double(),
                ShapeFact::from(vec![Some(1), Some(3)]),
                StorageFact::Dense,
            ),
            Self::LastAccessed => ValueFact::proven(
                ValueKindFact::Object(ObjectFact {
                    class: None,
                    runtime_class: Some(runmat_types::standard::DATETIME.owned()),
                    properties: Default::default(),
                    properties_complete: false,
                    handle_semantics: Some(false),
                }),
                ShapeFact::Scalar,
                StorageFact::Opaque,
            ),
            _ => ValueFact::scalar(double()),
        };
        fact.residency = ResidencyFact::Host;
        fact
    }
}
