//! Host evaluation is a domain decision, not a consequence of a missing hook.
use runmat_accelerate_api::{
    class_preserving_upload_query, GpuTensorHandle, ProviderElementType, ProviderFeasibility,
    ProviderLayout, ProviderPrecision, ProviderRepresentation, ProviderResidency, ProviderStorage,
};
use runmat_builtins::{BuiltinCatalogEntry, BuiltinIntegerClass};
use runmat_value::Value;

use crate::builtins::common::{gpu_helpers, tensor};
use crate::{build_runtime_error, BuiltinResult, GpuGatherRetry};

mod integer;
use integer::{integer_class_from_catalog, integer_materialization};

/// A pre-effect decline may leave automatically placed operands on the host.
/// An explicit operand needs a certified canonical materialization form and an
/// exact resident result; an unsupported provider hook alone proves neither.
pub(in crate::builtins::math::elementwise::binary_arithmetic) struct HostFallbackAdmission {
    borrowed: Vec<GpuTensorHandle>,
    restore_source: Option<GpuTensorHandle>,
    expected: Option<(Publication, Vec<usize>)>,
    builtin: &'static str,
}

impl HostFallbackAdmission {
    pub(in crate::builtins::math::elementwise::binary_arithmetic) fn new(
        runtime: Option<&crate::context::RuntimeContext>,
        entry: &'static BuiltinCatalogEntry,
        left: &Value,
        right: &Value,
    ) -> BuiltinResult<Self> {
        // A provider decline is not authority to allocate a host result.
        // Selected finite host execution consumes its prepared output before
        // reaching this legacy continuation. Otherwise refuse before gather,
        // source copying or ordinary arithmetic can allocate unowned storage.
        if matches!(left, Value::GpuTensor(_)) || matches!(right, Value::GpuTensor(_)) {
            if let Some(runtime) = runtime {
                super::super::preparation::managed::require_unbounded_host_output(runtime)?;
            }
        }
        let builtin = entry.identity.name;
        let resident = [left, right]
            .into_iter()
            .filter_map(|value| match value {
                Value::GpuTensor(handle) => Some(handle),
                _ => None,
            })
            .collect::<Vec<_>>();
        let borrowed = resident
            .iter()
            .map(|handle| (*handle).clone())
            .collect::<Vec<_>>();
        let explicit = resident
            .iter()
            .any(|handle| runmat_accelerate_api::handle_is_explicit(handle));
        let certified_integer = integer_materialization(entry, left, right).map_err(|detail| {
            build_runtime_error(detail)
                .with_builtin(builtin)
                .with_gpu_gather_retry(GpuGatherRetry::Never)
                .build()
        })?;
        if explicit {
            for handle in &resident {
                handle.allocation_lease().validate_live().map_err(|error| {
                    build_runtime_error(format!("{builtin}: resident source lease is unavailable"))
                        .with_builtin(builtin)
                        .with_gpu_gather_retry(GpuGatherRetry::Never)
                        .with_source(error)
                        .build()
                })?;
            }
        }
        // Establish an eligible arithmetic form before choosing an output
        // owner. An unsupported form cannot authorize any provider transfer.
        let (restore_source, expected) = if explicit {
            let (publication, shape) = certified_integer
                .map(|(class, shape)| (Publication::Integer(class), shape))
                .or_else(|| precision_fallback(builtin, left, right))
                .ok_or_else(|| explicit_provider_required(builtin))?;
            if !matches!(publication, Publication::Integer(_))
                && !resident.iter().all(|handle| {
                    gpu_helpers::exact_provider_for_handle(handle)
                        .is_some_and(|p| p.precision() == ProviderPrecision::F32)
                })
            {
                return Err(explicit_provider_required(builtin));
            }
            let source =
                gpu_helpers::select_resident_output_source(borrowed.iter().cloned(), builtin)?
                    .ok_or_else(|| explicit_provider_required(builtin))?;
            let element = match publication {
                Publication::Integer(class) => integer::provider_element_type(class),
                Publication::Single => ProviderElementType::F32,
                Publication::Double => ProviderElementType::F64,
            };
            certify_publication(&source, element, &shape, builtin)?;
            (Some(source), Some((publication, shape)))
        } else {
            (None, None)
        };
        Ok(Self {
            borrowed,
            restore_source,
            expected,
            builtin,
        })
    }

    pub(in crate::builtins::math::elementwise::binary_arithmetic) fn finish(
        self,
        host: Value,
    ) -> BuiltinResult<Value> {
        let Some(source) = &self.restore_source else {
            return Ok(host);
        };
        let host = match host {
            value @ Value::Int(_) => Value::Tensor(
                tensor::value_into_tensor_for(self.builtin, value).map_err(|error| {
                    build_runtime_error(error)
                        .with_builtin(self.builtin)
                        .with_gpu_gather_retry(GpuGatherRetry::Never)
                        .build()
                })?,
            ),
            other => other,
        };
        if let Some((class, shape)) = &self.expected {
            let valid = match &host {
                Value::Num(_) => matches!(class, Publication::Double) && shape == &[1, 1],
                Value::Tensor(result) if result.shape() == shape => match class {
                    Publication::Integer(class) => {
                        result
                            .integer_storage()
                            .map(|storage| storage.integer_class())
                            == Some(integer_class_from_catalog(*class))
                    }
                    Publication::Single => result.as_f32_slice().is_some(),
                    Publication::Double => result.as_f64_slice().is_some(),
                },
                _ => false,
            };
            if !valid {
                return Err(explicit_provider_required(self.builtin));
            }
        }
        let protected = self.borrowed.iter().collect::<Vec<_>>();
        let output = gpu_helpers::restore_class_preserving_value_with_operands(
            source,
            host,
            self.builtin,
            gpu_helpers::RestoreOperandContext::new(&protected, &protected),
        )?;
        if !matches!(output, Value::GpuTensor(_)) {
            return Err(explicit_provider_required(self.builtin));
        }
        Ok(output)
    }
}

#[derive(Clone, Copy)]
enum Publication {
    Integer(BuiltinIntegerClass),
    Single,
    Double,
}

// A single-only provider can retain double storage but cannot evaluate a
// double intermediate. Use the same computation and output classes as the
// real host kernels. Other provider declines remain errors.
fn precision_fallback(
    builtin: &str,
    left: &Value,
    right: &Value,
) -> Option<(Publication, Vec<usize>)> {
    use runmat_types::{NumericClass, OperatorKind, RealFloatingRecipe};
    let operator = match builtin {
        "plus" => OperatorKind::Add,
        "minus" => OperatorKind::Subtract,
        "times" => OperatorKind::ElementwiseMultiply,
        "rdivide" => OperatorKind::ElementwiseDivide,
        "ldivide" => OperatorKind::ElementwiseLeftDivide,
        _ => return None,
    };
    fn operand(value: &Value) -> Option<(NumericClass, &[usize])> {
        match value {
            Value::Num(_) => Some((NumericClass::Double, &[1, 1])),
            Value::Tensor(t) if t.as_f32_slice().is_some() => {
                Some((NumericClass::Single, t.shape()))
            }
            Value::Tensor(t) if t.as_f64_slice().is_some() => {
                Some((NumericClass::Double, t.shape()))
            }
            Value::GpuTensor(h) => {
                let class = match super::floating_pair::representation(h)?.element_type {
                    ProviderElementType::F32 => NumericClass::Single,
                    ProviderElementType::F64 => NumericClass::Double,
                    _ => return None,
                };
                Some((class, h.shape()))
            }
            _ => None,
        }
    }
    let (a, sa) = operand(left)?;
    let (b, sb) = operand(right)?;
    let recipe = RealFloatingRecipe::for_classes(operator, a, b)?;
    if recipe.computation_class() != NumericClass::Double {
        return None;
    }
    let class = match recipe.result_class() {
        NumericClass::Single => Publication::Single,
        NumericClass::Double => Publication::Double,
        _ => return None,
    };
    let shape = crate::builtins::common::broadcast::BroadcastPlan::new(sa, sb).ok()?;
    Some((class, shape.output_shape().to_vec()))
}

fn certify_publication(
    source: &GpuTensorHandle,
    element_type: ProviderElementType,
    shape: &[usize],
    builtin: &'static str,
) -> BuiltinResult<()> {
    let provider = gpu_helpers::exact_provider_for_handle(source)
        .ok_or_else(|| explicit_provider_required(builtin))?;
    let representation = ProviderRepresentation {
        element_type,
        storage: ProviderStorage::DenseReal,
        layout: ProviderLayout::ColumnMajorContiguous,
        shape: shape
            .iter()
            .map(|&extent| u64::try_from(extent))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| explicit_provider_required(builtin))?,
        residency: ProviderResidency::Device,
    };
    let query = class_preserving_upload_query(vec![representation])
        .ok_or_else(|| explicit_provider_required(builtin))?;
    let ProviderFeasibility::Supported { estimate } = provider.query_feasibility(&query) else {
        return Err(explicit_provider_required(builtin));
    };
    let Some(physical) = provider.upload_physical_evidence(&query) else {
        return Err(explicit_provider_required(builtin));
    };
    if estimate.output_bytes != Some(physical.output_requested_bytes) {
        return Err(explicit_provider_required(builtin));
    }
    Ok(())
}

fn explicit_provider_required(builtin: &'static str) -> crate::RuntimeError {
    build_runtime_error(format!(
        "{builtin}: explicit GPU input requires an admitted provider route"
    ))
    .with_builtin(builtin)
    .with_identifier("RunMat:gpu:ExplicitProviderRequired")
    .with_gpu_gather_retry(GpuGatherRetry::Never)
    .build()
}

#[cfg(test)]
#[path = "fallback_tests.rs"]
mod tests;
