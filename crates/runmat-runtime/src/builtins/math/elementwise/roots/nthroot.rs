//! Real roots with implicit expansion and labeled column alignment.
use crate::builtins::common::{
    binary::BinaryInputPlan, broadcast::BroadcastPlan, gpu_helpers, map_control_flow_with_builtin,
    tensor,
};
use crate::builtins::{
    math::{elementwise::sparse, resident_real_unary},
    table,
};
use crate::execution::{RootedValue, RootedValueLease, RootedValuesBuilder};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_accelerate_api::GpuTensorHandle;
use runmat_builtins::NTHROOT_DESCRIPTOR;
use runmat_macros::runtime_builtin;
use runmat_value::{NumericDType, Tensor, Value};

fn error(index: usize, detail: impl std::fmt::Display) -> RuntimeError {
    let descriptor = &NTHROOT_DESCRIPTOR.errors[index];
    build_runtime_error(format!("{} ({detail})", descriptor.message))
        .with_builtin("nthroot")
        .with_identifier(descriptor.identifier.expect("nthroot error identifier"))
        .build()
}

#[runtime_builtin(
    name = "nthroot",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::elementwise::roots::nthroot"
)]
async fn nthroot_builtin(x: Value, n: Value) -> BuiltinResult<RootedValue> {
    if crate::output_count::current_output_count().is_some_and(|v| v > 1) {
        return Err(error(3, "expected one output"));
    }
    let _lease =
        RootedValueLease::for_values([&x, &n].into_iter()).map_err(|e| e.into_runtime_error())?;
    if matches!(&n,Value::Object(o) if table::is_tabular_object(o))
        && !matches!(&x,Value::Object(o) if table::is_tabular_object(o))
    {
        return Err(error(0, "tabular degrees require a tabular base"));
    }
    match table::plan_binary(x, n).map_err(|e| error(2, e))? {
        BinaryInputPlan::Values(pair) => {
            let (base, degree) = *pair;
            RootedValue::new(evaluate(base, degree, &[]).await?).map_err(|e| e.into_runtime_error())
        }
        BinaryInputPlan::Structured(plan) => {
            let table::TabularBinaryPlan {
                source,
                variables,
                right_values,
            } = plan;
            let mut protected: Vec<_> = variables
                .iter()
                .map(|(_, v)| v)
                .chain(right_values.values().iter())
                .filter_map(handle)
                .cloned()
                .collect();
            let mut names = Vec::with_capacity(variables.len());
            let mut columns = RootedValuesBuilder::with_capacity(variables.len());
            for ((name, base), degree) in variables.into_iter().zip(right_values.values()) {
                let result = evaluate(base, degree.clone(), &protected).await?;
                if let Some(gpu) = handle(&result) {
                    protected.push(gpu.clone());
                }
                names.push(name);
                columns.push(result).map_err(|e| e.into_runtime_error())?;
            }
            let values = columns.finish().map_err(|e| e.into_runtime_error())?;
            table::finish_binary_owned(&source, names, values).map_err(|e| error(2, e))
        }
    }
}

fn handle(v: &Value) -> Option<&GpuTensorHandle> {
    if let Value::GpuTensor(h) = v {
        Some(h)
    } else {
        None
    }
}

async fn operand(value: Value) -> BuiltinResult<Tensor> {
    match value {
        Value::GpuTensor(h) => {
            resident_real_unary::validate_input(&h).map_err(|reason| error(0, reason.detail()))?;
            gpu_helpers::gather_tensor_async(&h)
                .await
                .map_err(|e| map_control_flow_with_builtin(e, "nthroot"))
        }
        Value::Tensor(t) if matches!(t.numeric_dtype(), NumericDType::F32 | NumericDType::F64) => {
            Ok(t)
        }
        Value::SparseTensor(s) if real_float(&s) => {
            sparse::checked_sparse_result_len(&s.shape(), "nthroot")?;
            s.to_dense().map_err(|e| error(4, e))
        }
        Value::Num(_) => tensor::value_into_tensor_for("nthroot", value).map_err(|e| error(0, e)),
        _ => Err(error(0, "expected real single or double data")),
    }
}

fn real_float(s: &runmat_value::SparseTensor) -> bool {
    !s.is_complex()
        && matches!(
            s.numeric_dtype(),
            Some(NumericDType::F32 | NumericDType::F64)
        )
}

async fn evaluate(x: Value, n: Value, protected: &[GpuTensorHandle]) -> BuiltinResult<Value> {
    gpu_helpers::require_resident_compute_values(&[&x, &n], true, || {
        error(0, "GPU operands must share a provider")
    })?;
    let inputs = [handle(&x).cloned(), handle(&n).cloned()];
    let has_sparse = matches!(&x, Value::SparseTensor(_)) || matches!(&n, Value::SparseTensor(_));
    let n = operand(n).await?;
    if let Value::SparseTensor(base) = &x {
        if real_float(base)
            && n.shape() == [1, 1]
            && inputs[1].is_none()
            && (n.numeric_dtype() == NumericDType::F64
                || base.numeric_dtype() == Some(NumericDType::F32))
        {
            let degree = tensor::tensor_into_values_f64(n)[0];
            return sparse::map_sparse_real_values(base, "nthroot", |v| scalar(v, degree));
        }
    }
    let x = operand(x).await?;
    let plan = BroadcastPlan::new(x.shape(), n.shape()).map_err(|e| error(2, e))?;
    if has_sparse {
        sparse::checked_sparse_result_len(plan.output_shape(), "nthroot")?;
    }
    let dtype = if x.numeric_dtype() == NumericDType::F32 || n.numeric_dtype() == NumericDType::F32
    {
        NumericDType::F32
    } else {
        NumericDType::F64
    };
    let x = tensor::tensor_into_values_f64(x);
    let n = tensor::tensor_into_values_f64(n);
    let values = plan
        .iter()
        .map(|(_, i, j)| scalar(x[i], n[j]))
        .collect::<BuiltinResult<Vec<_>>>()?;
    let result = Tensor::new_with_dtype(values, plan.output_shape().to_vec(), dtype)
        .map_err(|e| error(4, e))?;
    let Some(first) = inputs.iter().flatten().next() else {
        return Ok(tensor::tensor_into_value(result));
    };
    let provider =
        resident_real_unary::exact_owner(first, || error(4, "GPU provider unavailable"))?;
    let guards: Vec<_> = inputs.iter().flatten().chain(protected.iter()).collect();
    let output = gpu_helpers::upload_tensor_protecting(provider, &result, &guards)?;
    let output = gpu_helpers::propagate_owned_output_provenance(output, inputs.iter().flatten())?;
    gpu_helpers::resident_gpu_value(output)
}

fn scalar(x: f64, n: f64) -> BuiltinResult<f64> {
    let odd = n.abs() % 2.0 == 1.0;
    if x < 0.0 && !odd {
        return Err(error(1, format!("base {x}, degree {n}")));
    }
    let a = x.abs();
    let degree = n.abs();
    if degree < 1.0 {
        return Ok(a.powf(1.0 / n));
    }
    let mut root = if degree == 1.0 {
        a
    } else if degree == 2.0 {
        a.sqrt()
    } else if degree == 3.0 {
        a.cbrt()
    } else {
        // Refine finite normal powers to recover rounding lost in 1/n.
        let r = a.powf(1.0 / degree);
        if degree >= 1.0 && degree.is_finite() && a.is_normal() && r.is_normal() {
            let power = r.powf(degree);
            if power.is_normal() {
                r + r * ((a - power) / power / degree)
            } else {
                r
            }
        } else {
            r
        }
    };
    if n.is_sign_negative() {
        root = root.recip();
    }
    if odd && x.is_sign_negative() {
        root = -root;
    }
    Ok(root)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn real_roots_and_reciprocals_preserve_sign_and_domain() {
        for (x, n, expected) in [
            (-27., 3., -3.),
            (-32., 5., -2.),
            (-8., -3., -0.5),
            (4., 0.5, 16.),
            (1e-300, 5., 1e-60),
            (1e300, 5., 1e60),
        ] {
            assert!((scalar(x, n).unwrap() / expected - 1.).abs() < 1e-14);
        }
        let base = Value::SparseTensor(
            runmat_value::SparseTensor::new(2, 1, vec![0, 1], vec![1], vec![-27.]).unwrap(),
        );
        let Value::SparseTensor(roots) =
            futures::executor::block_on(evaluate(base.clone(), Value::Num(3.), &[])).unwrap()
        else {
            panic!("expected sparse roots")
        };
        assert_eq!(&roots.row_indices[..], &[1]);
        assert_eq!(roots.materialize_f64(), vec![-3.]);
        let Value::Tensor(inverse) =
            futures::executor::block_on(evaluate(base, Value::Num(-3.), &[])).unwrap()
        else {
            panic!("expected dense reciprocal roots")
        };
        assert_eq!(inverse.materialize_f64(), vec![f64::INFINITY, -1. / 3.]);
        assert_eq!(scalar(0., -3.).unwrap(), f64::INFINITY);
        assert!(scalar(f64::NAN, 3.).unwrap().is_nan());
        for n in [0., 2., -2., 1.5, f64::INFINITY] {
            assert!(scalar(-1., n).is_err());
        }
    }
}
