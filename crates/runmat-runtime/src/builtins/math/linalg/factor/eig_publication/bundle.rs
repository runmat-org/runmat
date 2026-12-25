//! Closed role owner, without a variable-capacity publication ledger.
use super::*;
#[derive(Clone, Copy)]
pub(super) enum FactorRole {
    Eigenvalues,
    Diagonal,
    Right,
    Left,
}
pub(super) struct PublishedFactors {
    handles: [Option<GpuTensorHandle>; 4],
}
impl PublishedFactors {
    pub(super) fn new() -> Self {
        Self {
            handles: [None, None, None, None],
        }
    }
    pub(super) fn handles(&self) -> impl Iterator<Item = &GpuTensorHandle> {
        self.handles.iter().flatten()
    }
    pub(super) fn insert(&mut self, role: FactorRole, handle: GpuTensorHandle) {
        assert!(self.handles[role as usize].replace(handle).is_none());
    }
    pub(super) fn reject(self, error: crate::RuntimeError) -> crate::RuntimeError {
        gpu_helpers::reject_gpu_outputs(self.handles.into_iter().flatten(), error)
    }
    pub(super) fn retire(self) -> BuiltinResult<()> {
        let mut result = Ok(());
        for handle in self.handles.into_iter().flatten() {
            let retired = handle.release().map(|_| ()).map_err(|cause| {
                build_runtime_error("eig: partial factor retirement failed")
                    .with_builtin(BUILTIN_NAME)
                    .with_source(cause)
                    .build()
            });
            result = crate::runtime_error::complete_with_cleanup(result, retired);
        }
        result
    }
    pub(super) fn finish(self, vector_output: bool) -> EigEval {
        let [eigenvalues, diagonal, right, left] = self.handles;
        let eigenvalues = Value::GpuTensor(eigenvalues.expect("eigenvalue role published"));
        let diagonal_matrix = Value::GpuTensor(diagonal.expect("diagonal role published"));
        let diagonal_output = if vector_output {
            eigenvalues.clone()
        } else {
            diagonal_matrix.clone()
        };
        EigEval {
            eigenvalues,
            diagonal_matrix,
            diagonal_output,
            right: Value::GpuTensor(right.expect("right role published")),
            left: left.map(Value::GpuTensor),
        }
    }
}

#[cfg(test)]
#[path = "bundle_tests.rs"]
mod tests;
