//! Host Hessenberg reductions over the same owned work and output permits as QZ.

use super::{algorithm, allocation, hessenberg, work, Mode};
use crate::context::{
    host_allocation::{
        prepare_host_array_optional, CapturedHostAllocation, HostAllocationReceipt,
        PreparedHostArray,
    },
    RuntimeContext,
};
use crate::{BuiltinResult, RuntimeError};
use faer::{c64, traits::ComplexField, Mat};
use runmat_macros::runtime_builtin;
use runmat_value::{NumericDType, Value};

fn invalid(message: impl Into<String>) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin("hess")
        .with_identifier("RunMat:hess:InvalidInput")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn numerical(message: impl Into<String>) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin("hess")
        .with_identifier("RunMat:hess:Numerical")
        .build()
}

fn coefficient(value: &Value) -> BuiltinResult<(usize, NumericDType)> {
    if matches!(value, Value::GpuTensor(_)) {
        return Err(invalid(
            "hess has no resident provider path; gather explicitly",
        ));
    }
    super::coefficient_shape(value)
        .map_err(|_| invalid("hess requires square single or double matrices"))
}

/// Sparse double operands reduce through their dense values; the Hessenberg
/// factors of a sparse matrix are dense, so every output is full.
fn dense(value: Value) -> BuiltinResult<Value> {
    match value {
        Value::SparseTensor(sparse) if sparse.is_logical() => {
            Err(invalid("hess requires square single or double matrices"))
        }
        Value::SparseTensor(sparse) if sparse.is_complex() => sparse
            .to_dense_complex()
            .map(Value::ComplexTensor)
            .map_err(invalid),
        Value::SparseTensor(sparse) => sparse.to_dense().map(Value::Tensor).map_err(invalid),
        other => Ok(other),
    }
}

fn all_entries<T: ComplexField + Copy>(matrix: &Mat<T>, predicate: impl Fn(T) -> bool) -> bool {
    (0..matrix.ncols()).all(|j| (0..matrix.nrows()).all(|i| predicate(matrix[(i, j)])))
}

fn publishable_f64(value: f64, dtype: NumericDType) -> bool {
    if dtype == NumericDType::F32 {
        (value as f32).is_finite()
    } else {
        value.is_finite()
    }
}

fn publishable_c64(value: c64, dtype: NumericDType) -> bool {
    publishable_f64(value.re, dtype) && publishable_f64(value.im, dtype)
}

const NONFINITE_FACTOR: &str = "Hessenberg factor is nonfinite in the requested precision";

fn ordinary<T: ComplexField + Copy>(
    matrix: Mat<T>,
    requested: usize,
    dtype: NumericDType,
    zero: T,
    one: T,
    publishable: impl Fn(T, NumericDType) -> bool,
) -> Result<(Mat<T>, Option<Mat<T>>), &'static str> {
    if !all_entries(&matrix, |value| publishable(value, NumericDType::F64)) {
        return Err("hess requires finite coefficients; A or B contains NaN or Inf");
    }
    let (h, p) = hessenberg::reduce_matrix(matrix, requested >= 2, zero, one)?;
    let output_dtype = if requested == 0 {
        NumericDType::F64
    } else {
        dtype
    };
    if !all_entries(&h, |value| publishable(value, output_dtype))
        || p.as_ref()
            .is_some_and(|p| !all_entries(p, |value| publishable(value, output_dtype)))
    {
        return Err(NONFINITE_FACTOR);
    }
    Ok((h, p))
}

fn pencil_outputs<T: ComplexField + Copy>(
    form: algorithm::PencilReduction<T>,
    requested: usize,
    dtype: NumericDType,
    publishable: impl Fn(T, NumericDType) -> bool,
) -> Result<algorithm::PencilReduction<T>, &'static str> {
    // The numerical owner has already certified its double factors. A
    // requested single factor must also survive conversion to its own class.
    if dtype == NumericDType::F32
        && [&form.aa, &form.bb, &form.left, &form.right]
            .into_iter()
            .take(requested)
            .any(|matrix| !all_entries(matrix, |value| publishable(value, dtype)))
    {
        return Err(NONFINITE_FACTOR);
    }
    Ok(form)
}

enum Outputs {
    Implicit(Option<Value>),
    Explicit(PreparedHostArray<Value>),
}

impl Outputs {
    fn new(
        count: Option<usize>,
        permit: Option<(&RuntimeContext, &HostAllocationReceipt)>,
    ) -> BuiltinResult<Self> {
        let Some(count) = count else {
            return Ok(Self::Implicit(None));
        };
        let values = match permit {
            Some((runtime, receipt)) => {
                PreparedHostArray::from_output_receipt(runtime, receipt, count)?
            }
            None => prepare_host_array_optional(None, count)?,
        };
        Ok(Self::Explicit(values))
    }

    fn push(&mut self, value: Value) -> BuiltinResult<()> {
        match self {
            Self::Implicit(slot) if slot.is_none() => {
                *slot = Some(value);
                Ok(())
            }
            Self::Explicit(values) => values
                .try_push(value)
                .map_err(|_| numerical("unexpected Hessenberg output count")),
            _ => Err(numerical("unexpected Hessenberg output count")),
        }
    }

    fn finish(self) -> BuiltinResult<Value> {
        match self {
            Self::Implicit(value) => value.ok_or_else(|| numerical("missing Hessenberg output")),
            Self::Explicit(values) => values
                .try_finish()
                .map(Value::OutputList)
                .map_err(|_| numerical("incomplete Hessenberg output list")),
        }
    }
}

#[runtime_builtin(
    name = "hess",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::linalg::factor::qz",
    context = true
)]
pub(super) async fn hess_builtin(
    runtime: Option<RuntimeContext>,
    a: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if rest.len() > 1 {
        return Err(invalid("hess expects A or a same-order matrix pair A,B"));
    }
    let a = dense(a)?;
    let b = rest.first().cloned().map(dense).transpose()?;
    let count = crate::output_count::current_output_count_in(runtime.as_ref());
    let requested = count.unwrap_or(1);
    let pencil = !rest.is_empty();
    if requested > if pencil { 4 } else { 2 } {
        return Err(invalid(
            "hess accepts at most two outputs for A or four outputs for A,B",
        ));
    }
    let (n, mut dtype) = coefficient(&a)?;
    let mut complex = matches!(&a, Value::Complex(..) | Value::ComplexTensor(_));
    if let Some(b) = b.as_ref() {
        let (m, other_dtype) = coefficient(b)?;
        if m != n {
            return Err(invalid("hess matrix dimensions must agree"));
        }
        // MATLAB combines single and double operands in single precision.
        if other_dtype == NumericDType::F32 {
            dtype = NumericDType::F32;
        }
        complex |= matches!(b, Value::Complex(..) | Value::ComplexTensor(_));
    }
    let mode = if complex { Mode::Complex } else { Mode::Real };
    let runtime = runtime.as_ref();
    let captured = runtime
        .map(CapturedHostAllocation::capture)
        .transpose()
        .map_err(|source| work::admit_error("hess", source))?;
    let plan = allocation::hessenberg_plan(n, dtype, mode, requested, pencil, count.is_some())
        .map_err(|source| work::admit_error("hess", source))?;
    let receipt = match runtime.zip(captured.as_ref()) {
        Some((runtime, captured)) => captured
            .admit(runtime, plan)
            .map_err(|source| work::admit_error("hess", source))?,
        None => None,
    };
    let mut work = work::QzWork::new(runtime, receipt.as_ref(), "hess")
        .with_captured_allocation(captured.as_ref());
    work.checkpoint(0).await?;
    let permit = runtime.zip(receipt.as_ref());
    let mut outputs = Outputs::new(count, permit)?;
    if complex {
        let aa =
            super::complex_matrix(&a, n).map_err(|error| invalid(error.message().to_owned()))?;
        if let Some(b) = b.as_ref() {
            let bb =
                super::complex_matrix(b, n).map_err(|error| invalid(error.message().to_owned()))?;
            let form = work
                .blocking(move || {
                    pencil_outputs(
                        algorithm::complex_hessenberg_pair(aa, bb)?,
                        requested,
                        dtype,
                        publishable_c64,
                    )
                })
                .await?
                .map_err(numerical)?;
            if requested >= 1 {
                outputs.push(super::output("hess", &form.aa, dtype, false, permit)?)?;
            }
            if requested >= 2 {
                outputs.push(super::output("hess", &form.bb, dtype, false, permit)?)?;
            }
            if requested >= 3 {
                outputs.push(super::output("hess", &form.left, dtype, true, permit)?)?;
            }
            if requested >= 4 {
                outputs.push(super::output("hess", &form.right, dtype, false, permit)?)?;
            }
        } else {
            let (h, p) = work
                .blocking(move || {
                    ordinary(
                        aa,
                        requested,
                        dtype,
                        c64::new(0., 0.),
                        c64::new(1., 0.),
                        publishable_c64,
                    )
                })
                .await?
                .map_err(numerical)?;
            if let Some(p) = p {
                outputs.push(super::output("hess", &p, dtype, false, permit)?)?;
            }
            if requested >= 1 {
                outputs.push(super::output("hess", &h, dtype, false, permit)?)?;
            }
        }
    } else {
        let aa = super::real_matrix(&a, n).map_err(|error| invalid(error.message().to_owned()))?;
        if let Some(b) = b.as_ref() {
            let bb =
                super::real_matrix(b, n).map_err(|error| invalid(error.message().to_owned()))?;
            let form = work
                .blocking(move || {
                    pencil_outputs(
                        algorithm::real_hessenberg_pair(aa, bb)?,
                        requested,
                        dtype,
                        publishable_f64,
                    )
                })
                .await?
                .map_err(numerical)?;
            if requested >= 1 {
                outputs.push(super::real_output("hess", &form.aa, dtype, false, permit)?)?;
            }
            if requested >= 2 {
                outputs.push(super::real_output("hess", &form.bb, dtype, false, permit)?)?;
            }
            if requested >= 3 {
                outputs.push(super::real_output("hess", &form.left, dtype, true, permit)?)?;
            }
            if requested >= 4 {
                outputs.push(super::real_output(
                    "hess",
                    &form.right,
                    dtype,
                    false,
                    permit,
                )?)?;
            }
        } else {
            let (h, p) = work
                .blocking(move || ordinary(aa, requested, dtype, 0., 1., publishable_f64))
                .await?
                .map_err(numerical)?;
            if let Some(p) = p {
                outputs.push(super::real_output("hess", &p, dtype, false, permit)?)?;
            }
            if requested >= 1 {
                outputs.push(super::real_output("hess", &h, dtype, false, permit)?)?;
            }
        }
    }
    work.checkpoint(u64::try_from(n.saturating_mul(n)).unwrap_or(u64::MAX))
        .await?;
    let result = outputs.finish()?;
    work.check()?;
    Ok(result)
}
