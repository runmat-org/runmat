//! Complete a domain-selected residency barrier without retiring input storage.
use runmat_accelerate_api::{GpuTensorHandle, ResidencyCleanupError};

pub(crate) fn clear_input_residency(
    handles: &[GpuTensorHandle],
    builtin: &str,
) -> crate::BuiltinResult<()> {
    clear_with(handles, builtin, runmat_accelerate_api::clear_residency)
}

fn clear_with(
    handles: &[GpuTensorHandle],
    builtin: &str,
    mut clear: impl FnMut(&GpuTensorHandle) -> Result<(), ResidencyCleanupError>,
) -> crate::BuiltinResult<()> {
    let mut result = Ok(());
    for handle in handles {
        let cleanup = clear(handle).map_err(|source| {
            crate::build_runtime_error(format!("{builtin}: input residency cleanup failed"))
                .with_builtin(builtin)
                .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                .with_source(source)
                .build()
        });
        result = crate::runtime_error::complete_with_cleanup(result, cleanup);
    }
    result
}

#[cfg(test)]
mod tests;
