//! Initial selected RNG streams; ordinary `rng` mutation remains the same
//! context-owned language and GPU stream implementation.

impl super::RuntimeContext {
    pub fn install_selected_random_inputs(
        &self,
        inputs: &runmat_execution::host::NativeRandomInputs,
    ) -> Result<(), crate::RuntimeError> {
        self.service_ports()
            .require_selected_local_effect(runmat_types::EffectKind::Randomness)?;
        let mut language = self.state().random.try_borrow_mut().map_err(|source| {
            crate::build_runtime_error("selected language random stream is in use")
                .with_source(source)
                .build()
        })?;
        let mut gpu = self.state().gpu_random.try_borrow_mut().map_err(|source| {
            crate::build_runtime_error("selected GPU random stream is in use")
                .with_source(source)
                .build()
        })?;
        let language_state = crate::builtins::common::random::RngSnapshot::new(
            crate::builtins::common::random::RandomState::seeded(inputs.language_seed),
            Some(inputs.language_seed),
        );
        let gpu_state = crate::builtins::common::random::gpu::GpuRandomSnapshot {
            algorithm: runmat_accelerate_api::random::GpuRandomAlgorithm::Threefry4x64_20,
            seed: inputs.gpu_seed,
            position: 0,
            normal_transform: runmat_accelerate_api::random::GpuNormalTransform::BoxMuller,
        };
        *language = language_state.into();
        gpu.replace(gpu_state);
        Ok(())
    }
}

use crate::builtins::common::random::{gpu::GpuRandomStream, RandomState, RngSnapshot, RuntimeRng};

/// Only the stream state outlives a local worker invocation. Parallel loops
/// still install their iteration-specific streams above this parent state.
pub struct WorkerRandomStreams {
    language: RuntimeRng,
    gpu: GpuRandomStream,
}
impl WorkerRandomStreams {
    pub fn new(seed: u32) -> Self {
        let seed = u64::from(seed);
        let mut gpu = GpuRandomStream::new();
        gpu.replace(crate::builtins::common::random::gpu::GpuRandomSnapshot {
            seed,
            ..Default::default()
        });
        Self {
            language: RngSnapshot::new(RandomState::seeded(seed), Some(seed)).into(),
            gpu,
        }
    }

    /// Exchange at host boundaries only, outside the execution of user code.
    pub fn swap_with(&mut self, runtime: &super::RuntimeContext) {
        let state = runtime.state();
        let mut language = state.random.borrow_mut();
        let mut gpu = state.gpu_random.borrow_mut();
        std::mem::swap(&mut self.language, &mut *language);
        std::mem::swap(&mut self.gpu, &mut *gpu);
    }
}
