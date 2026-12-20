use super::super::support::SymbolicOperand;
use crate::builtins::common::{
    broadcast::BroadcastPlan, random_args::complex_tensor_into_value, shape::is_scalar_shape,
    tensor::tensor_into_value,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use num_bigint::BigInt;
use num_complex::Complex64;
use runmat_value::{ComplexTensor, SymbolicArray, SymbolicExpr as Expr, Tensor, Value};
fn invalid(detail: impl std::fmt::Display) -> RuntimeError {
    build_runtime_error(format!("legendreP: {detail}"))
        .with_builtin("legendreP")
        .with_identifier("RunMat:legendreP:InvalidInput")
        .build()
}
fn degree(n: f64) -> BuiltinResult<u32> {
    if n.fract() != 0. || n < 0. || n > u32::MAX as f64 {
        return Err(invalid(
            "expected a nonnegative integer degree in the uint32 range",
        ));
    }
    Ok(n as u32)
}
fn polynomial(n: &Expr, x: &Expr) -> BuiltinResult<Expr> {
    let call = || Expr::function_call("legendreP", vec![n.clone(), x.clone()]);
    let Some(order) = n.numeric_constant_value() else {
        return Ok(call());
    };
    let n = degree(order)?;
    if n > 128 {
        return Ok(call());
    }
    if n == 1 {
        return Ok(x.clone());
    }
    // The coefficient of x^n is binomial(2n,n)/2^n. Advance to lower
    // powers by exact integer ratios, avoiding a recursive expression tree.
    let mut coefficient = BigInt::from(1);
    for k in 1..=n {
        coefficient = coefficient * (n + k) / k;
    }
    let scale = BigInt::from(1) << n as usize;
    let mut terms = Vec::new();
    for k in 0..=n / 2 {
        let power = n - 2 * k;
        let c = Expr::rational(coefficient.clone(), scale.clone()).unwrap();
        terms.push(match power {
            0 => c,
            1 => Expr::mul_expr(c, x.clone()),
            _ => Expr::mul_expr(
                c,
                Expr::pow_expr(x.clone(), Expr::rational(power, 1).unwrap()),
            ),
        });
        if power >= 2 {
            coefficient = -coefficient * power * (power - 1) / (2 * (k + 1) * (2 * n - 2 * k - 1));
        }
    }
    while terms.len() > 1 {
        terms = terms
            .chunks(2)
            .map(|pair| match pair {
                [a, b] => Expr::add_expr(a.clone(), b.clone()),
                _ => pair[0].clone(),
            })
            .collect();
    }
    Ok(terms.pop().unwrap())
}

fn plan(a: &[usize], b: &[usize]) -> BuiltinResult<BroadcastPlan> {
    if !is_scalar_shape(a) && !is_scalar_shape(b) && a != b {
        return Err(invalid(
            "n and x must have equal sizes unless one is scalar",
        ));
    }
    BroadcastPlan::new(a, b).map_err(invalid)
}
fn numeric(v: &Value) -> BuiltinResult<(Vec<usize>, Vec<Complex64>)> {
    Ok(match v {
        Value::Num(r) => (vec![1, 1], vec![Complex64::new(*r, 0.)]),
        Value::Complex(r, i) => (vec![1, 1], vec![Complex64::new(*r, *i)]),
        Value::Tensor(t) if t.integer_storage().is_none() => (
            t.shape().to_vec(),
            t.materialize_f64()
                .into_iter()
                .map(|x| Complex64::new(x, 0.))
                .collect(),
        ),
        Value::ComplexTensor(t) if t.integer_storage().is_none() => (
            t.shape().to_vec(),
            t.materialize_f64()
                .into_iter()
                .map(|(r, i)| Complex64::new(r, i))
                .collect(),
        ),
        _ => return Err(invalid("expected dense floating-point data")),
    })
}

#[runmat_macros::runtime_builtin(
    name = "legendreP",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::symbolic::sym::legendre"
)]
async fn legendre_p_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    n: Value,
    x: Value,
) -> BuiltinResult<Value> {
    if crate::output_count::current_output_count().unwrap_or(1) > 1 {
        return Err(invalid("expected one output"));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        "legendreP",
        "polynomial evaluation uses host arrays",
    )?;
    let n = crate::gather_if_needed_async(&n).await?;
    let x = crate::gather_if_needed_async(&x).await?;
    let symbolic = |v: &Value| matches!(v, Value::Symbolic(_) | Value::SymbolicArray(_));
    if symbolic(&n) || symbolic(&x) {
        let n = SymbolicOperand::from_value(&n).ok_or_else(|| invalid("unsupported degree"))?;
        let x = SymbolicOperand::from_value(&x).ok_or_else(|| invalid("unsupported point"))?;
        let p = plan(n.shape(), x.shape())?;
        let mut data = p
            .iter()
            .map(|(_, i, j)| polynomial(n.expr_at(i), x.expr_at(j)))
            .collect::<BuiltinResult<Vec<_>>>()?;
        if is_scalar_shape(p.output_shape()) {
            return Ok(Value::Symbolic(data.pop().unwrap()));
        }
        return SymbolicArray::new(data, p.output_shape().to_vec())
            .map(Value::SymbolicArray)
            .map_err(invalid);
    }
    let (ns, degrees) = numeric(&n)?;
    let (xs, values) = numeric(&x)?;
    let p = plan(&ns, &xs)?;
    let mut result = Vec::with_capacity(p.len());
    for (_, i, j) in p.iter() {
        if degrees[i].im != 0. {
            return Err(invalid("expected a real degree"));
        }
        let d = degree(degrees[i].re)?;
        let z = values[j];
        let mut prev = Complex64::new(1., 0.);
        let mut cur = z;
        if d > 1_000_000 {
            return Err(invalid("degree exceeds the numerical recurrence limit"));
        }
        for k in 2..=d {
            let k = k as f64;
            (prev, cur) = (cur, ((2. * k - 1.) * z * cur - (k - 1.) * prev) / k);
        }
        let y = if d == 0 { prev } else { cur };
        result.push((y.re, y.im));
    }
    if matches!(x, Value::Complex(..) | Value::ComplexTensor(_)) {
        ComplexTensor::new(result, p.output_shape().to_vec())
            .map(complex_tensor_into_value)
            .map_err(invalid)
    } else {
        Tensor::new(
            result.into_iter().map(|v| v.0).collect(),
            p.output_shape().to_vec(),
        )
        .map(tensor_into_value)
        .map_err(invalid)
    }
}
