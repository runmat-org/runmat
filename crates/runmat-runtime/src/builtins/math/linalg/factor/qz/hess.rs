//! Host Hessenberg reductions over the same owned work and output permits as QZ.

use super::{algorithm, allocation, hessenberg, work, Mode};
use crate::context::{host_allocation::HostAllocationReceipt, RuntimeContext};
use crate::{BuiltinResult, RuntimeError};
use faer::c64;
use runmat_macros::runtime_builtin;
use runmat_value::{NumericDType, Value};

fn invalid(message: impl Into<String>) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin("hess")
        .with_identifier("RunMat:hess:InvalidInput")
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
    super::coefficient_shape(value).map_err(|error| invalid(error.message().to_owned()))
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
    if let Some(b) = rest.first() {
        let (m, other_dtype) = coefficient(b)?;
        if m != n {
            return Err(invalid("hess matrix dimensions must agree"));
        }
        if other_dtype == NumericDType::F64 {
            dtype = NumericDType::F64;
        }
        complex |= matches!(b, Value::Complex(..) | Value::ComplexTensor(_));
    }
    let mode = if complex { Mode::Complex } else { Mode::Real };
    let plan = allocation::hessenberg_plan(n, dtype, mode, requested, pencil)
        .map_err(|source| work::admit_error("hess", source))?;
    let receipt = HostAllocationReceipt::admit(runtime.as_ref(), plan)
        .map_err(|source| work::admit_error("hess", source))?;
    let mut work = work::QzWork::new(runtime.as_ref(), receipt.as_ref(), "hess");
    work.checkpoint(0).await?;
    let mut outputs = Vec::with_capacity(requested);
    let permit = runtime.as_ref().zip(receipt.as_ref());
    if complex {
        let aa =
            super::complex_matrix(&a, n).map_err(|error| invalid(error.message().to_owned()))?;
        if let Some(b) = rest.first() {
            let bb =
                super::complex_matrix(b, n).map_err(|error| invalid(error.message().to_owned()))?;
            let form = work
                .blocking(move || algorithm::complex_hessenberg_pair(aa, bb))
                .await?
                .map_err(numerical)?;
            if requested >= 1 {
                outputs.push(super::output("hess", &form.aa, dtype, false, permit)?);
            }
            if requested >= 2 {
                outputs.push(super::output("hess", &form.bb, dtype, false, permit)?);
            }
            if requested >= 3 {
                outputs.push(super::output("hess", &form.left, dtype, true, permit)?);
            }
            if requested >= 4 {
                outputs.push(super::output("hess", &form.right, dtype, false, permit)?);
            }
        } else {
            let (h, p) = work
                .blocking(move || {
                    if !(0..n).all(|j| {
                        (0..n).all(|i| aa[(i, j)].re.is_finite() && aa[(i, j)].im.is_finite())
                    }) {
                        return Err("hess currently requires finite floating-point coefficients");
                    }
                    let (h, p) = hessenberg::reduce_matrix(
                        aa,
                        requested >= 2,
                        c64::new(0., 0.),
                        c64::new(1., 0.),
                    )?;
                    let finite = |x: c64| x.re.is_finite() && x.im.is_finite();
                    if !(0..n).all(|j| {
                        (0..n).all(|i| {
                            finite(h[(i, j)]) && p.as_ref().is_none_or(|p| finite(p[(i, j)]))
                        })
                    }) {
                        return Err("Hessenberg reduction produced nonfinite factors");
                    }
                    Ok((h, p))
                })
                .await?
                .map_err(numerical)?;
            if let Some(p) = p {
                outputs.push(super::output("hess", &p, dtype, false, permit)?);
            }
            if requested >= 1 {
                outputs.push(super::output("hess", &h, dtype, false, permit)?);
            }
        }
    } else {
        let aa = super::real_matrix(&a, n).map_err(|error| invalid(error.message().to_owned()))?;
        if let Some(b) = rest.first() {
            let bb =
                super::real_matrix(b, n).map_err(|error| invalid(error.message().to_owned()))?;
            let form = work
                .blocking(move || algorithm::real_hessenberg_pair(aa, bb))
                .await?
                .map_err(numerical)?;
            if requested >= 1 {
                outputs.push(super::real_output("hess", &form.aa, dtype, false, permit)?);
            }
            if requested >= 2 {
                outputs.push(super::real_output("hess", &form.bb, dtype, false, permit)?);
            }
            if requested >= 3 {
                outputs.push(super::real_output("hess", &form.left, dtype, true, permit)?);
            }
            if requested >= 4 {
                outputs.push(super::real_output(
                    "hess",
                    &form.right,
                    dtype,
                    false,
                    permit,
                )?);
            }
        } else {
            let (h, p) = work
                .blocking(move || {
                    if !(0..n).all(|j| (0..n).all(|i| aa[(i, j)].is_finite())) {
                        return Err("hess currently requires finite floating-point coefficients");
                    }
                    let (h, p) = hessenberg::reduce_matrix(aa, requested >= 2, 0., 1.)?;
                    if !(0..n).all(|j| {
                        (0..n).all(|i| {
                            h[(i, j)].is_finite()
                                && p.as_ref().is_none_or(|p| p[(i, j)].is_finite())
                        })
                    }) {
                        return Err("Hessenberg reduction produced nonfinite factors");
                    }
                    Ok((h, p))
                })
                .await?
                .map_err(numerical)?;
            if let Some(p) = p {
                outputs.push(super::real_output("hess", &p, dtype, false, permit)?);
            }
            if requested >= 1 {
                outputs.push(super::real_output("hess", &h, dtype, false, permit)?);
            }
        }
    }
    work.checkpoint(u64::try_from(n.saturating_mul(n)).unwrap_or(u64::MAX))
        .await?;
    match count {
        Some(_) => Ok(Value::output_list(outputs)),
        None => Ok(outputs.remove(0)),
    }
}
