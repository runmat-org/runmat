use std::collections::HashSet;

use runmat_accelerate_api::GpuTensorHandle;
use runmat_value::Value;

use crate::RuntimeError;

/// Validate values captured by a lazy future before they can cross a spawn boundary.
pub fn validate_spawn_capture(value: &Value) -> Result<(), RuntimeError> {
    super::storable::validate_storable_value(value)?;
    for_each_gpu_handle(value, &mut |handle| {
        let provider = runmat_accelerate_api::provider_for_handle(handle).ok_or_else(|| {
            crate::runtime_error::semantic_error(
                "SpawnProviderUnavailable",
                format!(
                    "spawn cannot capture GPU handle buffer {} (device {}) without an active provider",
                    handle.buffer_id(), handle.device_id()
                ),
            )
        })?;
        let policy = provider.spawn_handle_concurrency();
        if matches!(
            policy,
            runmat_accelerate_api::SpawnHandleConcurrency::Reject
        ) {
            return Err(crate::runtime_error::semantic_error(
                "SpawnGpuHandleUnsupported",
                format!(
                    "spawn cannot capture GPU handle buffer {} on provider '{}' (spawn_handle_concurrency={})",
                    handle.buffer_id(),
                    provider.device_info(),
                    policy.as_str()
                ),
            ));
        }
        Ok(())
    })
}

/// Validate an aggregate capture without manufacturing a language value to
/// represent the executor-owned collection.
pub fn validate_spawn_captures(values: &[Value]) -> Result<(), RuntimeError> {
    for value in values {
        validate_spawn_capture(value)?;
    }
    Ok(())
}

fn for_each_gpu_handle(
    value: &Value,
    operation: &mut impl FnMut(&GpuTensorHandle) -> Result<(), RuntimeError>,
) -> Result<(), RuntimeError> {
    visit_gpu_handles(value, operation, &mut HashSet::new())
}

fn visit_gpu_handles(
    value: &Value,
    operation: &mut impl FnMut(&GpuTensorHandle) -> Result<(), RuntimeError>,
    visited_handles: &mut HashSet<usize>,
) -> Result<(), RuntimeError> {
    match value {
        Value::ScopedFunctionHandle(_) => Err(crate::build_runtime_error(
            "invocation-scoped callables cannot cross a spawn boundary",
        )
        .with_identifier("RunMat:ScopedCallable:NotPortable")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()),
        Value::GpuTensor(handle) => operation(handle),
        Value::Cell(cell) => visit_values(cell.data(), operation, visited_handles),
        Value::Struct(value) => {
            for value in value.fields.values() {
                visit_gpu_handles(value, operation, visited_handles)?;
            }
            Ok(())
        }
        Value::StructArray(array) => {
            let mut result = Ok(());
            array.for_each_value(|value| {
                if result.is_ok() {
                    result = visit_gpu_handles(value, operation, visited_handles);
                }
            });
            result
        }
        Value::Object(value) => {
            for value in value.properties().values() {
                visit_gpu_handles(value, operation, visited_handles)?;
            }
            Ok(())
        }
        Value::ObjectArray(value) => visit_values(value.data(), operation, visited_handles),
        Value::Closure(value) => visit_values(&value.captures, operation, visited_handles),
        Value::OutputList(_) => unreachable!("storable validation rejects transient sequences"),
        Value::HandleObject(handle) => {
            let address = runmat_gc::gc_handle_addr(&handle.target);
            if visited_handles.insert(address) {
                runmat_gc::gc_with_value(&handle.target, |value| {
                    visit_gpu_handles(value, operation, visited_handles)
                })
                .map_err(|error| RuntimeError::new(format!("invalid handle target: {error}")))??;
            }
            Ok(())
        }
        Value::Int(_)
        | Value::Num(_)
        | Value::Complex(_, _)
        | Value::Bool(_)
        | Value::LogicalArray(_)
        | Value::String(_)
        | Value::StringArray(_)
        | Value::CharArray(_)
        | Value::Symbolic(_)
        | Value::SymbolicArray(_)
        | Value::Tensor(_)
        | Value::SparseTensor(_)
        | Value::ComplexTensor(_)
        | Value::Listener(_)
        | Value::FunctionHandle(_)
        | Value::ExternalFunctionHandle(_)
        | Value::MethodFunctionHandle(_)
        | Value::BoundFunctionHandle(_)
        | Value::ClassRef(_)
        | Value::MException(_)
        | Value::Future(_)
        | Value::Task(_)
        | Value::Pool(_)
        | Value::Job(_)
        | Value::Distributed(_)
        | Value::Composite(_)
        | Value::Foreign(_) => Ok(()),
    }
}

fn visit_values(
    values: &[Value],
    operation: &mut impl FnMut(&GpuTensorHandle) -> Result<(), RuntimeError>,
    visited_handles: &mut HashSet<usize>,
) -> Result<(), RuntimeError> {
    for value in values {
        visit_gpu_handles(value, operation, visited_handles)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
