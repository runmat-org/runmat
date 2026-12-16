//! Shape-only views retain their authentic allocation; lazy layouts materialize
//! through the exact source provider before changing logical geometry.
use runmat_accelerate_api::{GpuTensorHandle, GpuTensorLayout};

use crate::builtins::common::gpu_helpers;

fn elements(shape: &[usize]) -> Option<usize> {
    if shape.contains(&0) {
        Some(0)
    } else {
        shape.iter().try_fold(1_usize, |n, &dim| n.checked_mul(dim))
    }
}

pub(super) fn reshape(
    source: GpuTensorHandle,
    shape: &[usize],
    builtin: &'static str,
) -> crate::BuiltinResult<GpuTensorHandle> {
    let error = |message: &str| {
        crate::build_runtime_error(format!("{builtin}: {message}"))
            .with_builtin(builtin)
            .build()
    };
    let count = elements(source.shape()).ok_or_else(|| error("input dimensions overflow"))?;
    if elements(shape) != Some(count) {
        return Err(error(
            "reshape dimensions must preserve the number of elements",
        ));
    }
    if source.shape() == shape {
        return Ok(source);
    }
    if source.view().layout() == GpuTensorLayout::Contiguous {
        return source
            .with_view(source.view().clone().with_shape(shape.to_vec()))
            .map_err(|cause| {
                crate::build_runtime_error(format!(
                    "{builtin}: cannot create reshaped view: {cause}"
                ))
                .with_builtin(builtin)
                .with_source(cause)
                .build()
            });
    }

    let provider = gpu_helpers::require_resident_compute_owner(&source, || {
        error("no acceleration provider owns the lazy-layout input")
    })?;
    let mut output = provider.reshape(&source, shape).map_err(|cause| {
        crate::build_runtime_error(format!("{builtin}: layout materialization failed: {cause}"))
            .with_builtin(builtin)
            .with_source(runmat_accelerate_api::ProviderExecutionError::from(cause))
            .build()
    })?;
    if output.shape() != shape
        || output.device_id() != source.device_id()
        || !gpu_helpers::exact_provider_for_handle(&output)
            .is_some_and(|owner| runmat_accelerate_api::same_provider_instance(owner, provider))
        || output.physical().element_type() != source.physical().element_type()
        || output.physical().storage() != source.physical().storage()
        || output.view().is_logical() != source.view().is_logical()
        || output.view().layout() != GpuTensorLayout::Contiguous
        || output.shares_allocation_with(&source)
    {
        return Err(gpu_helpers::reject_gpu_output(
            output,
            error("provider returned an invalid materialized reshape"),
        ));
    }
    output = gpu_helpers::propagate_owned_output_provenance(output, [&source])?;
    Ok(output)
}

#[cfg(test)]
mod tests;
