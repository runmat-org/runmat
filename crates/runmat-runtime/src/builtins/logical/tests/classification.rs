use runmat_accelerate_api::{AccelProvider, GpuTensorHandle, GpuTensorStorage};
use runmat_builtins::{
    BuiltinCatalogEntry, BuiltinErrorDescriptor, NumericClassificationPredicate,
};
use runmat_value::{ComplexTensor, LogicalArray, NumericScalar, Tensor, Value};

use crate::builtins::common::{gpu_helpers, tensor};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

#[path = "classification/half.rs"]
mod half;
pub(super) use half::half_all_finite;
#[path = "classification/support.rs"]
mod support;
use support::classify_complex_components;
pub(super) use support::valid_provider_truth_handle;

pub(super) struct ClassificationBoundary {
    entry: &'static BuiltinCatalogEntry,
    invalid: &'static BuiltinErrorDescriptor,
    internal: &'static BuiltinErrorDescriptor,
    too_many_outputs: &'static BuiltinErrorDescriptor,
    predicate: NumericClassificationPredicate,
}

impl ClassificationBoundary {
    pub(super) const fn new(
        entry: &'static BuiltinCatalogEntry,
        invalid: &'static BuiltinErrorDescriptor,
        internal: &'static BuiltinErrorDescriptor,
        too_many_outputs: &'static BuiltinErrorDescriptor,
        predicate: NumericClassificationPredicate,
    ) -> Self {
        Self {
            entry,
            invalid,
            internal,
            too_many_outputs,
            predicate,
        }
    }

    pub(super) fn name(&self) -> &'static str {
        self.entry.identity.name
    }

    pub(super) async fn execute(&self, value: Value) -> BuiltinResult<Value> {
        self.reject_excess_outputs()?;
        if let Value::Object(object) = &value {
            if let Some(half) = object.half_array() {
                return self.classify_half(half).await;
            }
        }
        match value {
            Value::GpuTensor(handle) => self.execute_resident(handle).await,
            host => self.execute_host(host),
        }
    }

    pub(super) fn classify_tensor(&self, value: Tensor) -> BuiltinResult<Value> {
        let shape = value.shape().to_vec();
        let bits = (0..value.len())
            .map(|index| {
                value
                    .numeric_value_at(index)
                    .map(|value| u8::from(self.classify_scalar(value)))
                    .ok_or_else(|| self.internal("numeric tensor storage is inconsistent"))
            })
            .collect::<BuiltinResult<Vec<_>>>()?;
        self.logical_result(bits, shape)
    }

    fn reject_excess_outputs(&self) -> BuiltinResult<()> {
        if matches!(crate::output_count::current_output_count(), Some(count) if count > 1) {
            return Err(self.error(self.too_many_outputs, "only one output is defined"));
        }
        Ok(())
    }

    async fn execute_resident(&self, handle: GpuTensorHandle) -> BuiltinResult<Value> {
        if runmat_accelerate_api::handle_integer_type(&handle).is_some()
            && !handle.view().is_logical()
        {
            return self.resident_integer_mask(&handle);
        }
        let provider = gpu_helpers::exact_provider_for_handle(&handle)
            .ok_or_else(|| self.internal("no acceleration provider owns the input handle"))?;
        let _residency = runmat_accelerate_api::ResidencyRestoreGuard::new(&handle);
        let provider_result = self.invoke_provider(provider, &handle);
        match provider_result {
            Ok(mask) if self.valid_provider_mask(&handle, &mask, provider) => {
                gpu_helpers::logical_gpu_value(mask)
            }
            Ok(mask) => Err(gpu_helpers::reject_gpu_output(
                mask,
                self.internal("provider returned an invalid logical mask"),
            )),
            Err(error) if gpu_helpers::provider_hook_allows_host_fallback(&error) => {
                let host =
                    gpu_helpers::download_value_preserving_residency_async(provider, &handle)
                        .await
                        .map_err(|error| {
                            self.owning_error(
                                runmat_accelerate_api::ProviderExecutionError::from_source(error),
                            )
                        })?;
                let result = self.execute_host(host)?;
                let restored =
                    gpu_helpers::restore_class_preserving_value(&handle, result, self.name())
                        .map_err(|error| {
                            self.owning_error(
                                runmat_accelerate_api::ProviderExecutionError::from_source(error),
                            )
                        })?;
                if runmat_accelerate_api::handle_is_explicit(&handle)
                    && !matches!(restored, Value::GpuTensor(_))
                {
                    return Err(self
                        .internal("provider cannot preserve explicit gpuArray output residency"));
                }
                Ok(restored)
            }
            Err(error) => Err(self.owning_error(error.into())),
        }
    }

    fn invoke_provider(
        &self,
        provider: &dyn AccelProvider,
        handle: &GpuTensorHandle,
    ) -> anyhow::Result<GpuTensorHandle> {
        match self.predicate {
            NumericClassificationPredicate::Finite => provider.logical_isfinite(handle),
            NumericClassificationPredicate::Infinite => provider.logical_isinf(handle),
            NumericClassificationPredicate::Nan => provider.logical_isnan(handle),
        }
    }

    fn valid_provider_mask(
        &self,
        input: &GpuTensorHandle,
        output: &GpuTensorHandle,
        provider: &dyn AccelProvider,
    ) -> bool {
        !gpu_helpers::same_gpu_handle(input, output)
            && valid_provider_truth_handle(output, provider, input.shape())
    }

    fn resident_integer_mask(&self, handle: &GpuTensorHandle) -> BuiltinResult<Value> {
        let integer = runmat_accelerate_api::handle_integer_type(handle)
            .ok_or_else(|| self.internal("resident integer metadata is missing"))?;
        if gpu_helpers::exact_provider_for_handle(handle).is_none()
            || !matches!(
                runmat_accelerate_api::handle_storage(handle),
                GpuTensorStorage::Real | GpuTensorStorage::ComplexInterleaved
            )
            || runmat_accelerate_api::handle_precision(handle).is_some()
            || runmat_accelerate_api::handle_is_logical(handle)
            || !gpu_helpers::gpu_class_metadata_matches(handle, None, Some(integer), false)
        {
            return Err(self.internal("resident integer metadata is contradictory"));
        }
        let mask = self.logical_fill(
            handle.shape(),
            matches!(self.predicate, NumericClassificationPredicate::Finite),
        )?;
        let restored = gpu_helpers::restore_class_preserving_value(handle, mask, self.name())
            .map_err(|error| {
                self.owning_error(runmat_accelerate_api::ProviderExecutionError::from_source(
                    error,
                ))
            })?;
        if runmat_accelerate_api::handle_is_explicit(handle)
            && !matches!(restored, Value::GpuTensor(_))
        {
            return Err(
                self.internal("provider cannot preserve explicit gpuArray output residency")
            );
        }
        Ok(restored)
    }

    fn execute_host(&self, value: Value) -> BuiltinResult<Value> {
        match value {
            Value::Num(value) => Ok(Value::Bool(self.classify_float(value))),
            Value::Int(_) | Value::Bool(_) => Ok(Value::Bool(matches!(
                self.predicate,
                NumericClassificationPredicate::Finite
            ))),
            Value::Complex(real, imaginary) => {
                Ok(Value::Bool(self.classify_complex(real, imaginary)))
            }
            Value::Tensor(value) => self.classify_tensor(value),
            Value::ComplexTensor(value) => self.classify_complex_tensor(value),
            Value::LogicalArray(value) => self.logical_fill(
                value.shape.as_slice(),
                matches!(self.predicate, NumericClassificationPredicate::Finite),
            ),
            Value::CharArray(value) => self.logical_fill(
                &[value.rows, value.cols],
                matches!(self.predicate, NumericClassificationPredicate::Finite),
            ),
            Value::String(_) => Ok(Value::Bool(false)),
            Value::StringArray(value) => self.logical_fill(&value.shape, false),
            _ => Err(self.error(self.invalid, "unsupported input representation")),
        }
    }

    fn classify_complex_tensor(&self, value: ComplexTensor) -> BuiltinResult<Value> {
        let shape = value.shape().to_vec();
        let bits = (0..value.len())
            .map(|index| {
                value
                    .numeric_value_at(index)
                    .map(|(real, imaginary)| {
                        u8::from(self.classify_scalar_complex(real, imaginary))
                    })
                    .ok_or_else(|| self.internal("complex tensor storage is inconsistent"))
            })
            .collect::<BuiltinResult<Vec<_>>>()?;
        self.logical_result(bits, shape)
    }

    fn classify_scalar_complex(&self, real: NumericScalar, imaginary: NumericScalar) -> bool {
        classify_complex_components(self.predicate, real, imaginary, |value| {
            self.classify_scalar(value)
        })
    }

    fn classify_scalar(&self, value: NumericScalar) -> bool {
        match value {
            NumericScalar::F64(value) => self.classify_float(value),
            NumericScalar::F32(value) => self.classify_float(f64::from(value)),
            _ => matches!(self.predicate, NumericClassificationPredicate::Finite),
        }
    }

    fn classify_complex(&self, real: f64, imaginary: f64) -> bool {
        classify_complex_components(self.predicate, real, imaginary, |value| {
            self.classify_float(value)
        })
    }

    fn classify_float(&self, value: f64) -> bool {
        match self.predicate {
            NumericClassificationPredicate::Finite => value.is_finite(),
            NumericClassificationPredicate::Infinite => value.is_infinite(),
            NumericClassificationPredicate::Nan => value.is_nan(),
        }
    }

    fn logical_fill(&self, shape: &[usize], value: bool) -> BuiltinResult<Value> {
        self.logical_result(
            vec![u8::from(value); tensor::element_count(shape)],
            shape.to_vec(),
        )
    }

    fn logical_result(&self, bits: Vec<u8>, shape: Vec<usize>) -> BuiltinResult<Value> {
        if tensor::element_count(&shape) != bits.len() {
            return Err(self.internal("logical mask length does not match its shape"));
        }
        if bits.len() == 1 {
            return Ok(Value::Bool(bits[0] != 0));
        }
        LogicalArray::new(bits, shape)
            .map(Value::LogicalArray)
            .map_err(|error| self.internal(error))
    }

    fn owning_error(&self, error: runmat_accelerate_api::ProviderExecutionError) -> RuntimeError {
        let mut wrapped = self.internal(error.to_string());
        wrapped.source = Some(Box::new(error));
        wrapped
    }

    fn internal(&self, detail: impl std::fmt::Display) -> RuntimeError {
        self.error(self.internal, detail)
    }

    fn error(
        &self,
        descriptor: &'static BuiltinErrorDescriptor,
        detail: impl std::fmt::Display,
    ) -> RuntimeError {
        let mut builder = build_runtime_error(format!("{}: {detail}", descriptor.message))
            .with_builtin(self.name());
        if let Some(identifier) = descriptor.identifier {
            builder = builder.with_identifier(identifier);
        }
        builder.build()
    }
}

#[cfg(test)]
mod tests;
