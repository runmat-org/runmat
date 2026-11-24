use super::*;
use runmat_native_codegen::{NativeFunction, NativeOrderedFunctionInputs};
use runmat_runtime::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationPolicy, HostAllocationReceipt,
};

impl NativeExecutor {
    pub(crate) fn is_transient_ordered(&self) -> bool {
        !self.ordered_inputs.is_empty()
    }

    pub(in crate::execute) fn verify_ordered_mir(
        functions: &[NativeFunction],
        canonical_mir: &runmat_mir::MirAssembly,
    ) -> NativeExecutorResult<BTreeMap<FunctionId, Arc<NativeOrderedFunctionInputs>>> {
        let ordered = Self::project_ordered_mir(functions, canonical_mir)?;
        if ordered.is_empty() {
            return Err(NativeExecutorError::Executable(
                "selected native compiler product has no ordered MIR declarations".into(),
            ));
        }
        Ok(ordered)
    }

    /// Project every ignored `~` input declaration of the exact canonical MIR
    /// onto its Native function. Named-only products project to an empty map.
    fn project_ordered_mir(
        functions: &[NativeFunction],
        canonical_mir: &runmat_mir::MirAssembly,
    ) -> NativeExecutorResult<BTreeMap<FunctionId, Arc<NativeOrderedFunctionInputs>>> {
        if functions.len() != canonical_mir.bodies.len()
            || functions.len() != canonical_mir.functions.len()
        {
            return Err(NativeExecutorError::Executable(
                "ordered native inputs require the complete exact MIR function set".into(),
            ));
        }
        let mut ordered = BTreeMap::new();
        for function in functions {
            if let Some(projection) =
                NativeOrderedFunctionInputs::project_retained(canonical_mir, function)?
            {
                ordered.insert(function.id, Arc::new(projection));
            }
        }
        Ok(ordered)
    }

    /// Admit the ignored `~` input positions of an in-process compiler
    /// product from the exact canonical MIR it was lowered from. Functions
    /// with ordered inputs then bind callers by original position. Such a
    /// product keeps the ordered entry contract: rooted entry only, and no
    /// OSR or deoptimization transfer. Named-only products are unchanged.
    pub fn admit_ordered_inputs(
        mut self,
        canonical_mir: &runmat_mir::MirAssembly,
    ) -> NativeExecutorResult<Self> {
        if !canonical_mir
            .bodies
            .values()
            .any(|body| body.abi.ordered_inputs.is_some())
        {
            return Ok(self);
        }
        if !self.ordered_inputs.is_empty() {
            return Err(NativeExecutorError::Executable(
                "native ordered inputs were admitted twice".into(),
            ));
        }
        self.ordered_inputs = Self::project_ordered_mir(self.functions.as_slice(), canonical_mir)?;
        Ok(self)
    }

    pub(super) fn require_ordered_rooted_entry(
        &self,
        runtime: &RuntimeContext,
        deoptimization: &DeoptimizationPolicy,
        osr: bool,
        workspace: bool,
    ) -> NativeExecutorResult<()> {
        if runtime.program_revision() != Some(&self.program_revision) {
            return Err(NativeExecutorError::Executable(
                "ordered native inputs do not belong to the selected program revision".into(),
            ));
        }
        // The deoptimization target may name the interpreter: an ordered
        // frame refuses every transfer at the exit itself, so the request
        // fails closed rather than resuming a frame with different slots.
        if osr || workspace || deoptimization.inject.is_some() {
            return Err(NativeExecutorError::Executable(
                "ordered native entry does not admit workspace, OSR or interpreter transfers"
                    .into(),
            ));
        }
        // The ordered direct ABI retains an extra shared argument owner.
        // Its bounded managed allocation contract is not admitted yet.
        if HostAllocationReceipt::policy(Some(runtime)).map_err(|error| {
            host_allocation_runtime_error(
                Some(runtime),
                "NativeOrderedInputAllocation",
                "could not check ordered native input allocation policy",
                error,
            )
        })? != HostAllocationPolicy::Unbounded
        {
            return Err(NativeExecutorError::Executable(
                "ordered native entry is unavailable under a managed allocation policy".into(),
            ));
        }
        Ok(())
    }
}
