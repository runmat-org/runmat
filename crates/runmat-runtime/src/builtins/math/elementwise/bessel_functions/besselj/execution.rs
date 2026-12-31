//! Admitted dense output and scalar AMOS evaluation.

use complex_bessel::BesselFloat;
use num_complex::{Complex, Complex64};
use runmat_builtins::{BesselError, BesselFamily};
use runmat_value::{
    ComplexTensor, ExactHostComplexTensorAllocation, NumericDType, NumericStorage, Tensor, Value,
};

use crate::context::host_allocation::{
    HostAllocationError, HostAllocationPlan, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::execution::{CpuCooperationBudget, ExecutionServiceError};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

use super::error;
use super::input::{Argument, Order};

const COOPERATION_CHUNK: usize = 128;

pub(super) struct Kernel {
    pub family: BesselFamily,
    pub scaled: bool,
    pub second_kind: bool,
}

impl Kernel {
    pub(super) async fn evaluate(
        &self,
        runtime: Option<&RuntimeContext>,
        order: &Order<'_>,
        argument: &Argument<'_>,
        shape: &[usize],
    ) -> BuiltinResult<Value> {
        let len = if order.len() == 0 || argument.len() == 0 {
            0
        } else {
            order.len().max(argument.len())
        };
        let dtype = if order.is_single() || argument.is_single() {
            NumericDType::F32
        } else {
            NumericDType::F64
        };
        let mut cooperation = runtime.map(RuntimeContext::cpu_cooperation);
        self.cooperate(&mut cooperation, runtime, 0).await?;
        let complex = self
            .needs_complex(order, argument, len, &mut cooperation, runtime)
            .await?;

        // A double scalar is a scalar Value and has no heap-backed output. Other
        // results use the canonical exact tensor owner under managed admission.
        if len == 1
            && dtype == NumericDType::F64
            && order.shape().is_none()
            && argument.shape().is_none()
        {
            let result = self.calculate::<f64>(order.get(0), argument.get(0))?;
            self.cooperate(&mut cooperation, runtime, 1).await?;
            return Ok(if complex {
                Value::Complex(result.re, result.im)
            } else {
                Value::Num(result.re)
            });
        }

        let retained = if complex {
            HostAllocationPlan::retained_complex_tensor_bytes_for_dimensions(
                dtype,
                len,
                shape.len(),
            )
        } else {
            HostAllocationPlan::retained_tensor_bytes_for_dimensions(dtype, len, shape.len())
        }
        .map_err(|source| self.allocation_error(runtime, source))?;
        let plan = HostAllocationPlan::new(0, retained)
            .map_err(|source| self.allocation_error(runtime, source))?;
        let receipt = HostAllocationReceipt::admit(runtime, plan)
            .map_err(|source| self.allocation_error(runtime, source))?;

        match (dtype, complex, runtime, receipt.as_ref()) {
            (NumericDType::F64, false, Some(runtime), Some(receipt)) => {
                let mut output = receipt
                    .exact_output_tensor(runtime, dtype, shape)
                    .map_err(|source| self.allocation_error(Some(runtime), source))?;
                let values = output.as_f64_slice_mut().expect("admitted double output");
                for (index, value) in values.iter_mut().enumerate() {
                    self.checkpoint_element(&mut cooperation, Some(runtime), index)
                        .await?;
                    *value = self
                        .calculate::<f64>(order.get(index), argument.get(index))?
                        .re;
                }
                receipt
                    .checkpoint(runtime)
                    .map_err(|source| self.allocation_error(Some(runtime), source))?;
                let tensor = output.into_tensor().map_err(|source| {
                    self.allocation_error(Some(runtime), HostAllocationError::Numeric(source))
                })?;
                Ok(Value::Tensor(tensor))
            }
            (NumericDType::F32, false, Some(runtime), Some(receipt)) => {
                let mut output = receipt
                    .exact_output_tensor(runtime, dtype, shape)
                    .map_err(|source| self.allocation_error(Some(runtime), source))?;
                let values = output.as_f32_slice_mut().expect("admitted single output");
                for (index, value) in values.iter_mut().enumerate() {
                    self.checkpoint_element(&mut cooperation, Some(runtime), index)
                        .await?;
                    *value = self
                        .calculate::<f32>(order.get(index), argument.get(index))?
                        .re;
                }
                receipt
                    .checkpoint(runtime)
                    .map_err(|source| self.allocation_error(Some(runtime), source))?;
                let tensor = output.into_tensor().map_err(|source| {
                    self.allocation_error(Some(runtime), HostAllocationError::Numeric(source))
                })?;
                Ok(Value::Tensor(tensor))
            }
            (NumericDType::F64 | NumericDType::F32, true, Some(runtime), Some(receipt)) => {
                let mut output = receipt
                    .with_output_allocation(runtime, |permit| {
                        ExactHostComplexTensorAllocation::new(dtype, shape, permit)
                    })
                    .map_err(|source| self.allocation_error(Some(runtime), source))?;
                for index in 0..len {
                    self.checkpoint_element(&mut cooperation, Some(runtime), index)
                        .await?;
                    let value = if dtype == NumericDType::F64 {
                        self.calculate::<f64>(order.get(index), argument.get(index))?
                    } else {
                        let single =
                            self.calculate::<f32>(order.get(index), argument.get(index))?;
                        Complex64::new(f64::from(single.re), f64::from(single.im))
                    };
                    output.set(index, value.re, value.im).map_err(|source| {
                        self.allocation_error(Some(runtime), HostAllocationError::Numeric(source))
                    })?;
                }
                receipt
                    .checkpoint(runtime)
                    .map_err(|source| self.allocation_error(Some(runtime), source))?;
                let tensor = output.into_tensor().map_err(|source| {
                    self.allocation_error(Some(runtime), HostAllocationError::Numeric(source))
                })?;
                Ok(Value::ComplexTensor(tensor))
            }
            (NumericDType::F64, false, _, None) => {
                let mut values = self.exact_vec(len, 0.0f64)?;
                for (index, value) in values.iter_mut().enumerate() {
                    self.checkpoint_element(&mut cooperation, runtime, index)
                        .await?;
                    *value = self
                        .calculate::<f64>(order.get(index), argument.get(index))?
                        .re;
                }
                let tensor = Tensor::from_numeric_storage(
                    NumericStorage::F64(values),
                    self.copied_shape(shape)?,
                )
                .map_err(|detail| self.internal(detail))?;
                Ok(Value::Tensor(tensor))
            }
            (NumericDType::F32, false, _, None) => {
                let mut values = self.exact_vec(len, 0.0f32)?;
                for (index, value) in values.iter_mut().enumerate() {
                    self.checkpoint_element(&mut cooperation, runtime, index)
                        .await?;
                    *value = self
                        .calculate::<f32>(order.get(index), argument.get(index))?
                        .re;
                }
                let tensor = Tensor::from_numeric_storage(
                    NumericStorage::F32(values),
                    self.copied_shape(shape)?,
                )
                .map_err(|detail| self.internal(detail))?;
                Ok(Value::Tensor(tensor))
            }
            (NumericDType::F64, true, _, None) => {
                let mut values = self.exact_vec(len, (0.0f64, 0.0f64))?;
                for (index, value) in values.iter_mut().enumerate() {
                    self.checkpoint_element(&mut cooperation, runtime, index)
                        .await?;
                    let result = self.calculate::<f64>(order.get(index), argument.get(index))?;
                    *value = (result.re, result.im);
                }
                let tensor = ComplexTensor::new(values, self.copied_shape(shape)?)
                    .map_err(|detail| self.internal(detail))?;
                Ok(Value::ComplexTensor(tensor))
            }
            (NumericDType::F32, true, _, None) => {
                let mut values = self.exact_vec(len, (0.0f32, 0.0f32))?;
                for (index, value) in values.iter_mut().enumerate() {
                    self.checkpoint_element(&mut cooperation, runtime, index)
                        .await?;
                    let result = self.calculate::<f32>(order.get(index), argument.get(index))?;
                    *value = (result.re, result.im);
                }
                let tensor = ComplexTensor::from_f32(values, self.copied_shape(shape)?)
                    .map_err(|detail| self.internal(detail))?;
                Ok(Value::ComplexTensor(tensor))
            }
            _ => unreachable!("floating output class"),
        }
    }

    async fn needs_complex(
        &self,
        order: &Order<'_>,
        argument: &Argument<'_>,
        len: usize,
        cooperation: &mut Option<CpuCooperationBudget>,
        runtime: Option<&RuntimeContext>,
    ) -> BuiltinResult<bool> {
        if self.family == BesselFamily::H || argument.is_complex() {
            return Ok(true);
        }
        for index in 0..len {
            self.checkpoint_element(cooperation, runtime, index).await?;
            let (real, _) = argument.get(index);
            let nu = order.get(index);
            if self.family.complex_for_real(nu, real) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn calculate<T: BesselFloat>(
        &self,
        order: f64,
        argument: (f64, f64),
    ) -> BuiltinResult<Complex<T>> {
        let cast = <T as BesselFloat>::from_f64;
        if order.is_nan() || argument.0.is_nan() || argument.1.is_nan() {
            return Ok(Complex::new(T::nan(), T::nan()));
        }
        if argument == (0.0, 0.0) && order.is_finite() {
            // AMOS rejects the singular point for Y, K and H. Real-axis limits
            // for negative orders follow the J/Y and I/K reflection identities.
            let phase = (-order).rem_euclid(2.0);
            let limit = match self.family {
                BesselFamily::K => f64::INFINITY,
                BesselFamily::H => return Ok(Complex::new(T::nan(), T::nan())),
                BesselFamily::Y if order < 0.0 && matches!(phase, 0.5 | 1.5) => 0.0,
                BesselFamily::Y if order < 0.0 && (0.5..1.5).contains(&phase) => f64::INFINITY,
                BesselFamily::Y => f64::NEG_INFINITY,
                _ if order == 0.0 => 1.0,
                _ if order > 0.0 || order.fract() == 0.0 => 0.0,
                _ if phase < 1.0 => f64::INFINITY,
                _ => f64::NEG_INFINITY,
            };
            return Ok(Complex::new(cast(limit), T::zero()));
        }
        let nu = cast(order);
        let z = Complex::new(cast(argument.0), cast(argument.1));
        use complex_bessel as amos;
        let result = match (self.family, self.scaled, self.second_kind) {
            (BesselFamily::J, false, _) => amos::besselj(nu, z),
            (BesselFamily::J, true, _) => amos::besselj_scaled(nu, z),
            (BesselFamily::I, false, _) => amos::besseli(nu, z),
            (BesselFamily::I, true, _) => amos::besseli_scaled(nu, z),
            (BesselFamily::K, false, _) => amos::besselk(nu, z),
            (BesselFamily::K, true, _) => amos::besselk_scaled(nu, z),
            (BesselFamily::Y, false, _) => amos::bessely(nu, z),
            (BesselFamily::Y, true, _) => amos::bessely_scaled(nu, z),
            (BesselFamily::H, false, false) => amos::hankel1(nu, z),
            (BesselFamily::H, true, false) => amos::hankel1_scaled(nu, z),
            (BesselFamily::H, false, true) => amos::hankel2(nu, z),
            (BesselFamily::H, true, true) => amos::hankel2_scaled(nu, z),
        };
        result.map_err(|source| {
            let descriptor = self.family.error(BesselError::Numerical);
            build_runtime_error(format!("{}: {source}", descriptor.message))
                .with_builtin(self.family.entry().identity.name)
                .with_identifier(descriptor.identifier.expect("numerical identifier"))
                .with_source(source)
                .build()
        })
    }

    async fn checkpoint_element(
        &self,
        cooperation: &mut Option<CpuCooperationBudget>,
        runtime: Option<&RuntimeContext>,
        index: usize,
    ) -> BuiltinResult<()> {
        if index.is_multiple_of(COOPERATION_CHUNK) {
            self.cooperate(cooperation, runtime, COOPERATION_CHUNK as u64)
                .await?;
        }
        Ok(())
    }

    async fn cooperate(
        &self,
        cooperation: &mut Option<CpuCooperationBudget>,
        runtime: Option<&RuntimeContext>,
        work: u64,
    ) -> BuiltinResult<()> {
        if let Some(cooperation) = cooperation.as_mut() {
            cooperation
                .checkpoint(work)
                .await
                .map_err(|source: ExecutionServiceError| {
                    crate::builtins::common::map_control_flow_with_builtin(
                        source.into_runtime_error_in_context(runtime),
                        self.family.entry().identity.name,
                    )
                })?;
        }
        Ok(())
    }

    fn allocation_error(
        &self,
        runtime: Option<&RuntimeContext>,
        source: HostAllocationError,
    ) -> RuntimeError {
        let cancellation = runtime.map(RuntimeContext::cancellation_context);
        crate::builtin::builtin_control_error(
            cancellation.as_ref(),
            self.family.entry().identity.name,
            source,
        )
    }

    fn exact_vec<T: Clone>(&self, len: usize, initial: T) -> BuiltinResult<Vec<T>> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(len)
            .map_err(|source| self.internal(source.to_string()))?;
        values.resize(len, initial);
        Ok(values)
    }

    fn copied_shape(&self, shape: &[usize]) -> BuiltinResult<Vec<usize>> {
        let mut result = Vec::new();
        result
            .try_reserve_exact(shape.len())
            .map_err(|source| self.internal(source.to_string()))?;
        result.extend_from_slice(shape);
        Ok(result)
    }

    fn internal(&self, detail: impl AsRef<str>) -> RuntimeError {
        error(self.family, BesselError::Internal, detail)
    }
}
