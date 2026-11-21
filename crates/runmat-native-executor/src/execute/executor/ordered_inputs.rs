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
        if ordered.is_empty() {
            return Err(NativeExecutorError::Executable(
                "selected native compiler product has no ordered MIR declarations".into(),
            ));
        }
        Ok(ordered)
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
        if osr
            || workspace
            || deoptimization.target != crate::deopt::ResumeTarget::GenericNative
            || deoptimization.inject.is_some()
        {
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
