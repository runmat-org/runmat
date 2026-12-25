//! Explicit frontier for legacy tabular metadata/serialization scratch.
//! This is not a finite allocation grant or a substitute output owner.
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, HostAllocationError, HostAllocationPolicy,
        HostAllocationReceipt,
    },
    RuntimeContext,
};
use crate::BuiltinResult;
pub(in crate::builtins::table) struct UnboundedTabularWork<'a> {
    runtime: Option<&'a RuntimeContext>,
    builtin: &'static str,
}
impl<'a> UnboundedTabularWork<'a> {
    pub fn admit(
        runtime: Option<&'a RuntimeContext>,
        builtin: &'static str,
    ) -> BuiltinResult<Self> {
        let work = Self { runtime, builtin };
        work.check()?;
        Ok(work)
    }
    pub fn check(&self) -> BuiltinResult<()> {
        let source = match HostAllocationReceipt::policy(self.runtime) {
            Ok(HostAllocationPolicy::Unbounded) => return Ok(()),
            Ok(HostAllocationPolicy::Managed) => HostAllocationError::MissingManagedOwner,
            Err(source) => source,
        };
        let mut error=host_allocation_runtime_error(self.runtime,"RunMat:table:MetadataWorkspace",
            format!("{}: tabular metadata/serialization workspace requires unrestricted allocation; {source}",self.builtin),source);
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        Err(error)
    }
    pub fn finish<T>(&self, result: BuiltinResult<T>) -> BuiltinResult<T> {
        let output = result?;
        self.check()?;
        Ok(output)
    }
}

#[cfg(test)]
mod tests;
