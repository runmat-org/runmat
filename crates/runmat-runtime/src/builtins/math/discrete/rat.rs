//! Nearest-integer continued fractions, including Gaussian integer quotients.
use crate::{context::RuntimeContext, BuiltinResult, RuntimeError};
use num_complex::Complex64 as C;
use runmat_value::{CharArray, ComplexStorage, ComplexTensor, NumericStorage, Tensor, Value};

fn invalid(message: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("rat: {message}"))
        .with_builtin("rat")
        .with_identifier("RunMat:rat:InvalidInput")
        .build()
}

fn term(x: C) -> String {
    if x.im == 0. {
        format!("{:.0}", if x.re == 0. { 0. } else { x.re })
    } else {
        format!("({:.0}{:+.0}i)", x.re, x.im)
    }
}

fn approximate(x: C, tol: f64, mut text: Option<&mut String>) -> (C, C) {
    let one = C::new(1., 0.);
    let zero = C::new(0., 0.);
    if !x.is_finite() {
        let (a, label) = if x.is_nan() {
            (zero, "NaN")
        } else if x.re < 0. {
            (-one, "-Inf")
        } else {
            (one, "Inf")
        };
        if let Some(s) = text {
            s.push_str(label);
        }
        return (a, zero);
    }
    let (mut a, mut b, mut c, mut d) = (one, zero, zero, one);
    let mut z = x;
    let mut depth = 0;
    // Every nearest-integer step contracts the remainder. Stop if the
    // next convergent would exceed the exponent range of binary64.
    for _ in 0..1024 {
        let q = C::new(z.re.round(), z.im.round());
        let (p, r) = (q * a + c, q * b + d);
        if !p.is_finite() || !r.is_finite() || r == zero {
            break;
        }
        (a, b, c, d) = (p, r, a, b);
        if let Some(s) = text.as_deref_mut() {
            if !s.is_empty() {
                s.push_str(" + 1/(");
                depth += 1;
            }
            s.push_str(&term(q));
        }
        let delta = z - q;
        let error = if b.im == 0. {
            (x - a / b.re).norm()
        } else {
            (x - a / b).norm()
        };
        if error <= tol || delta == zero {
            break;
        }
        z = if delta.im == 0. {
            C::new(1. / delta.re, 0.)
        } else {
            one / delta
        };
        if !z.is_finite() {
            break;
        }
    }
    if let Some(s) = text {
        s.push_str(&")".repeat(depth));
    }
    if b.re < 0. || (b.re == 0. && b.im < 0.) {
        (-a, -b)
    } else {
        (a, b)
    }
}

fn array(data: Vec<C>, shape: &[usize], single: bool) -> BuiltinResult<Value> {
    if data.iter().any(|v| v.im != 0.) {
        let storage = if single {
            ComplexStorage::F32(
                data.into_iter()
                    .map(|x| (x.re as f32, x.im as f32))
                    .collect::<Vec<_>>()
                    .into(),
            )
        } else {
            ComplexStorage::F64(
                data.into_iter()
                    .map(|x| (x.re, x.im))
                    .collect::<Vec<_>>()
                    .into(),
            )
        };
        ComplexTensor::from_complex_storage(storage, shape.to_vec())
            .map(Value::ComplexTensor)
            .map_err(invalid)
    } else {
        let storage = if single {
            NumericStorage::F32(
                data.into_iter()
                    .map(|x| x.re as f32)
                    .collect::<Vec<_>>()
                    .into(),
            )
        } else {
            NumericStorage::F64(data.into_iter().map(|x| x.re).collect::<Vec<_>>().into())
        };
        Tensor::from_numeric_storage(storage, shape.to_vec())
            .map(Value::Tensor)
            .map_err(invalid)
    }
}

#[runmat_macros::runtime_builtin(
    name = "rat",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::discrete::rat"
)]
async fn rat_builtin(
    runtime: Option<RuntimeContext>,
    x: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let outputs = crate::output_count::current_output_count().unwrap_or(1);
    if rest.len() > 1 || outputs > 2 {
        return Err(invalid(
            "expected one or two inputs and at most two outputs",
        ));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        "rat",
        "continued fractions require host workspace",
    )?;
    let x = if matches!(x, Value::GpuTensor(_)) {
        crate::gather_if_needed_async(&x).await?
    } else {
        x
    };
    let x = if let Value::SparseTensor(s) = x {
        crate::builtins::array::creation::full::full_from_sparse(s)?
    } else {
        x
    };
    let (data, shape, single): (Vec<C>, _, _) = match x {
        Value::Num(x) => (vec![C::new(x, 0.)], vec![1, 1], false),
        Value::Complex(a, b) => (vec![C::new(a, b)], vec![1, 1], false),
        Value::Tensor(t) if t.integer_storage().is_none() => (
            t.materialize_f64()
                .into_iter()
                .map(|x| C::new(x, 0.))
                .collect(),
            t.shape().to_vec(),
            t.as_f32_slice().is_some(),
        ),
        Value::ComplexTensor(t) if t.integer_storage().is_none() => (
            t.materialize_f64()
                .into_iter()
                .map(|(a, b)| C::new(a, b))
                .collect(),
            t.shape().to_vec(),
            t.as_f32_slice().is_some(),
        ),
        _ => return Err(invalid("expected single or double input")),
    };
    let tol = if let Some(v) = rest.first() {
        let v = crate::gather_if_needed_async(v).await?;
        crate::builtins::common::tensor::scalar_f64_from_host_value(&v)
            .map_err(invalid)?
            .filter(|x| x.is_finite() && *x >= 0.)
            .ok_or_else(|| invalid("expected finite nonnegative tolerance"))?
    } else {
        data.iter()
            .filter(|x| x.is_finite())
            .map(|x| x.norm() * 1e-6)
            .sum()
    };
    let (mut rows, mut num, mut den) = (vec![], vec![], vec![]);
    for (i, x) in data.into_iter().enumerate() {
        if i % 1024 == 0 && runtime.as_ref().is_some_and(RuntimeContext::is_cancelled) {
            return Err(invalid("cancelled"));
        }
        if outputs == 2 {
            let (a, b) = approximate(x, tol, None);
            num.push(a);
            den.push(b);
        } else {
            let mut s = String::new();
            approximate(x, tol, Some(&mut s));
            rows.push(s);
        }
    }
    if outputs == 2 {
        return Ok(Value::output_list(vec![
            array(num, &shape, single)?,
            array(den, &shape, single)?,
        ]));
    }
    let width = rows.iter().map(String::len).max().unwrap_or(0);
    let count = rows.len();
    let mut chars = Vec::new();
    for s in rows {
        chars.extend(s.chars().chain(std::iter::repeat(' ')).take(width));
    }
    CharArray::from_unicode_scalars(chars, count, width)
        .map(Value::CharArray)
        .map_err(invalid)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nearest_integers_allow_negative_terms_and_normalize_denominators() {
        let mut text = String::new();
        let (a, b) = approximate(C::new(std::f64::consts::PI, 0.), 1e-7, Some(&mut text));
        assert_eq!(text, "3 + 1/(7 + 1/(16 + 1/(-294)))");
        assert_eq!((a.re, b.re), (104348., 33215.));
        let z = C::new(-0.25, 0.5);
        let (a, b) = approximate(z, 1e-12, None);
        assert!((a / b - z).norm() < 1e-12);
    }
}
