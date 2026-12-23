//! Output precision shared by the covariance and correlation families.
//! Options and observation weights do not promote the observation data class.

use runmat_accelerate_api::{
    AccelProvider, GpuTensorHandle, GpuTensorStorage, ProviderExecutionError, ProviderPrecision,
};
use runmat_value::{ComplexTensor, NumericDType, Tensor, Value};

use crate::builtins::common::gpu_helpers::{self, GpuOutputAliasPolicy, UnaryGpuOutputContract};
use crate::{build_runtime_error, BuiltinResult, GpuGatherRetry, RuntimeError};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CovariancePrecision {
    Single,
    Double,
}

#[derive(Debug)]
pub(super) enum AlignedCovarianceOutput {
    Resident(GpuTensorHandle),
    Materialized(Value),
}

/// The selected call's output geometry, borrowed allocations, and error owner.
/// Keeping these together makes a class conversion use the same protection and
/// public builtin identity as the producer whose result it adapts.
pub(super) struct CovarianceAlignmentContract<'a, 'b> {
    pub(super) expected_shape: &'a [usize],
    pub(super) protected: &'a [&'b GpuTensorHandle],
    pub(super) builtin: &'static str,
}

impl CovariancePrecision {
    pub(super) fn observations(first: &Value, second: Option<&Value>) -> Self {
        if Self::class_of(first) == Self::Single
            && second.is_none_or(|value| Self::class_of(value) == Self::Single)
        {
            Self::Single
        } else {
            Self::Double
        }
    }

    fn class_of(value: &Value) -> Self {
        match value {
            Value::Tensor(tensor) if tensor.numeric_dtype() == NumericDType::F32 => Self::Single,
            Value::ComplexTensor(tensor) if tensor.numeric_dtype() == NumericDType::F32 => {
                Self::Single
            }
            Value::GpuTensor(handle)
                if runmat_accelerate_api::handle_integer_type(handle).is_none()
                    && !runmat_accelerate_api::handle_is_logical(handle)
                    && runmat_accelerate_api::handle_precision(handle)
                        == Some(ProviderPrecision::F32) =>
            {
                Self::Single
            }
            _ => Self::Double,
        }
    }

    pub(super) fn dtype(self) -> NumericDType {
        match self {
            Self::Single => NumericDType::F32,
            Self::Double => NumericDType::F64,
        }
    }

    pub(super) fn provider_precision(self) -> ProviderPrecision {
        match self {
            Self::Single => ProviderPrecision::F32,
            Self::Double => ProviderPrecision::F64,
        }
    }

    pub(super) fn cast_host(self, value: Value, builtin: &'static str) -> BuiltinResult<Value> {
        let error = |detail: String| {
            build_runtime_error(format!("{builtin}: {detail}"))
                .with_builtin(builtin)
                .build()
        };
        match value {
            Value::Tensor(tensor) if tensor.numeric_dtype() != self.dtype() => {
                Tensor::new_with_dtype(
                    tensor.materialize_f64(),
                    tensor.shape().to_vec(),
                    self.dtype(),
                )
                .map(Value::Tensor)
                .map_err(error)
            }
            Value::ComplexTensor(tensor) if tensor.numeric_dtype() != self.dtype() => {
                ComplexTensor::from_f64_values_with_dtype(
                    tensor.materialize_f64(),
                    tensor.shape().to_vec(),
                    self.dtype(),
                )
                .map(Value::ComplexTensor)
                .map_err(error)
            }
            Value::OutputList(values) => runmat_value::ValueSequence::from_output_storage(values)
                .map_err(crate::sequence::sequence_error_to_runtime)?
                .try_map(
                    |value| self.cast_host(value, builtin),
                    crate::sequence::sequence_error_to_runtime,
                )
                .map(|sequence| Value::OutputList(sequence.into_output_storage())),
            other => Ok(other),
        }
    }

    /// Validate a provider result before letting a cast hook read it. Both the
    /// raw result and any converted result must retain the expected geometry,
    /// real floating class, exact owner, live allocation, and distinct storage.
    /// The upstream provider result is already produced. Cast failures must
    /// retain that effect and cannot replay the whole covariance operation.
    pub(super) async fn align_provider(
        self,
        provider: &'static dyn AccelProvider,
        result: GpuTensorHandle,
        contract: CovarianceAlignmentContract<'_, '_>,
        invalid_output: impl Fn(&str) -> RuntimeError,
        provider_error: impl Fn(ProviderExecutionError) -> RuntimeError,
    ) -> BuiltinResult<AlignedCovarianceOutput> {
        let CovarianceAlignmentContract {
            expected_shape,
            protected,
            builtin,
        } = contract;
        let validate = |output: &GpuTensorHandle, precision: ProviderPrecision| {
            protected.first().is_some_and(|first| {
                gpu_helpers::unary_gpu_output_matches_shape(
                    output,
                    first,
                    provider,
                    expected_shape,
                    UnaryGpuOutputContract {
                        storage: GpuTensorStorage::Real,
                        precision: Some(precision),
                        integer: None,
                        logical: false,
                        alias: GpuOutputAliasPolicy::RequireDistinctAllocation,
                    },
                )
            }) && protected
                .iter()
                .all(|input| !output.shares_allocation_with(input))
        };
        if let Err(source) = result.allocation_lease().validate_live() {
            let mut error = provider_error(ProviderExecutionError::from_source(source));
            error.gpu_gather_retry = GpuGatherRetry::Never;
            return Err(gpu_helpers::reject_gpu_output(result, error));
        }
        let raw_precision = match runmat_accelerate_api::handle_precision(&result) {
            Some(ProviderPrecision::F32) => ProviderPrecision::F32,
            Some(ProviderPrecision::F64) => ProviderPrecision::F64,
            _ => {
                let mut error = invalid_output("invalid raw provider result");
                error.gpu_gather_retry = GpuGatherRetry::Never;
                return Err(gpu_helpers::reject_gpu_output(result, error));
            }
        };
        if !validate(&result, raw_precision) {
            let mut error = invalid_output("invalid raw provider result");
            error.gpu_gather_retry = GpuGatherRetry::Never;
            return Err(gpu_helpers::reject_gpu_output(result, error));
        }
        if runmat_accelerate_api::handle_precision(&result) == Some(self.provider_precision()) {
            return Ok(AlignedCovarianceOutput::Resident(result));
        }
        let cast = match self {
            Self::Single => provider.unary_single(&result).await,
            Self::Double => provider.unary_double(&result).await,
        };
        match cast {
            Ok(output) => {
                if let Err(source) = output.allocation_lease().validate_live() {
                    let mut error = provider_error(ProviderExecutionError::from_source(source));
                    error.gpu_gather_retry = GpuGatherRetry::Never;
                    return Err(gpu_helpers::reject_gpu_output(output, error));
                }
                if !validate(&output, self.provider_precision())
                    || output.shares_allocation_with(&result)
                {
                    let mut error = invalid_output("invalid converted provider result");
                    error.gpu_gather_retry = GpuGatherRetry::Never;
                    return Err(gpu_helpers::reject_gpu_output(output, error));
                }
                Ok(AlignedCovarianceOutput::Resident(output))
            }
            Err(error) if error.is_unsupported() => {
                // The covariance/correlation result is already computed. A
                // pre-effect cast refusal may change only its representation;
                // it must never restart the numerical operation on the input.
                let downloaded =
                    gpu_helpers::download_value_preserving_residency_async(provider, &result)
                        .await
                        .map_err(|mut failure| {
                            failure.gpu_gather_retry = GpuGatherRetry::Never;
                            failure
                        })?;
                let materialized = self.cast_host(downloaded, builtin).map_err(|mut failure| {
                    failure.gpu_gather_retry = GpuGatherRetry::Never;
                    failure
                })?;
                Ok(AlignedCovarianceOutput::Materialized(materialized))
            }
            Err(error) => {
                let mut failure = provider_error(error.after_effect());
                failure.gpu_gather_retry = GpuGatherRetry::Never;
                Err(failure)
            }
        }
    }
}

#[cfg(test)]
mod tests;
