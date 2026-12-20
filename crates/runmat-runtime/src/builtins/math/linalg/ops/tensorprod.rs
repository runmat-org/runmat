use crate::builtins::array::shape::permute::{permute_complex_tensor, permute_tensor};
use crate::builtins::common::{random_args::keyword_of, tensor};
use crate::{build_runtime_error, gather_if_needed_async, BuiltinResult, RuntimeError};
use runmat_macros::runtime_builtin;
use runmat_value::{ComplexTensor, NumericDType, Tensor, Value};

const NAME: &str = "tensorprod";
fn invalid(msg: impl Into<String>) -> RuntimeError {
    build_runtime_error(msg)
        .with_builtin(NAME)
        .with_identifier("RunMat:tensorprod:InvalidInput")
        .build()
}

fn axes(value: &Value) -> BuiltinResult<Vec<usize>> {
    let parsed = match value {
        Value::Tensor(t) => {
            if t.shape().iter().filter(|&&d| d != 1).count() > 1
                && tensor::tensor_element_len(t) > 0
            {
                return Err(invalid("expected a dimension vector"));
            }
            if let Some(v) = tensor::integer_tensor_dimension_vector(t, NAME, false) {
                v.map_err(invalid)?
            } else {
                t.materialize_f64()
                    .into_iter()
                    .map(|v| tensor::parse_dimension(&Value::Num(v), NAME).map_err(invalid))
                    .collect::<BuiltinResult<Vec<_>>>()?
            }
        }
        x => vec![tensor::parse_dimension(x, NAME).map_err(invalid)?],
    };
    let mut seen = std::collections::BTreeSet::new();
    if parsed.iter().any(|&i| !seen.insert(i)) {
        return Err(invalid("repeated contraction dimension"));
    }
    Ok(parsed)
}

fn dense(value: Value) -> BuiltinResult<Value> {
    match value {
        Value::Tensor(ref t)
            if matches!(t.numeric_dtype(), NumericDType::F32 | NumericDType::F64) =>
        {
            Ok(value)
        }
        Value::ComplexTensor(ref t)
            if matches!(t.numeric_dtype(), NumericDType::F32 | NumericDType::F64) =>
        {
            Ok(value)
        }
        Value::Num(x) => Tensor::new(vec![x], vec![1, 1])
            .map(Value::Tensor)
            .map_err(invalid),
        Value::Complex(r, i) => ComplexTensor::new(vec![(r, i)], vec![1, 1])
            .map(Value::ComplexTensor)
            .map_err(invalid),
        _ => Err(invalid("expected single or double tensors")),
    }
}

fn shape(value: &Value) -> Vec<usize> {
    match value {
        Value::Tensor(t) => t.shape().to_vec(),
        Value::ComplexTensor(t) => t.shape().to_vec(),
        _ => unreachable!(),
    }
}
fn reshape(mut v: Value, dims: Vec<usize>) -> BuiltinResult<Value> {
    match &mut v {
        Value::Tensor(t) => t.reshape_in_place(dims).map_err(invalid)?,
        Value::ComplexTensor(t) => t.reshape_in_place(dims).map_err(invalid)?,
        _ => return Err(invalid("unexpected matrix product type")),
    };
    Ok(v)
}
fn matrix(x: Value, order: &[usize], m: usize, n: usize) -> BuiltinResult<Value> {
    let v = if order.iter().copied().eq(1..=order.len()) {
        x
    } else {
        match x {
            Value::Tensor(t) => Value::Tensor(permute_tensor(NAME, t, order)?),
            Value::ComplexTensor(t) => {
                Value::ComplexTensor(permute_complex_tensor(NAME, t, order)?)
            }
            _ => unreachable!(),
        }
    };
    reshape(v, vec![m, n])
}
fn product(shape: &[usize], dims: &[usize]) -> BuiltinResult<usize> {
    dims.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(shape[d - 1])
            .ok_or_else(|| invalid("dimension product overflow"))
    })
}

#[runtime_builtin(
    name = "tensorprod",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::linalg::ops::tensorprod"
)]
async fn tensorprod_builtin(
    a: Value,
    b: Value,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let a = dense(gather_if_needed_async(&a).await?)?;
    let b = dense(gather_if_needed_async(&b).await?)?;
    let mut left = shape(&a);
    let right = shape(&b);
    let mut count = args.len();
    if count >= 2
        && keyword_of(&args[count - 2])?.is_some_and(|k| k.eq_ignore_ascii_case("NumDimensionsA"))
    {
        let rank = tensor::parse_dimension(&args[count - 1], NAME).map_err(invalid)?;
        if rank < left.len() {
            return Err(invalid("NumDimensionsA cannot be smaller than ndims(A)"));
        }
        left.try_reserve_exact(rank - left.len())
            .map_err(|e| invalid(e.to_string()))?;
        left.resize(rank, 1);
        count -= 2;
    }
    let (da, db) = match count {
        0 => (vec![], vec![]),
        1 if keyword_of(&args[0])?.is_some_and(|k| k.eq_ignore_ascii_case("all")) => {
            if left != right {
                return Err(invalid("full contraction requires matching shapes"));
            }
            ((1..=left.len()).collect(), (1..=right.len()).collect())
        }
        1 => {
            let d = axes(&args[0])?;
            (d.clone(), d)
        }
        2 => (axes(&args[0])?, axes(&args[1])?),
        _ => return Err(invalid("expected at most two contraction vectors")),
    };
    if da.len() != db.len()
        || da.iter().zip(&db).any(|(&i, &j)| {
            i == 0 || j == 0 || i > left.len() || j > right.len() || left[i - 1] != right[j - 1]
        })
    {
        return Err(invalid("contracted dimensions must match in pairs"));
    }
    let mut la: Vec<_> = (1..=left.len()).filter(|d| !da.contains(d)).collect();
    let rb: Vec<_> = (1..=right.len()).filter(|d| !db.contains(d)).collect();
    let mut out: Vec<_> = la
        .iter()
        .map(|&i| left[i - 1])
        .chain(rb.iter().map(|&i| right[i - 1]))
        .collect();
    while out.len() > 2 && out.last() == Some(&1) {
        out.pop();
    }
    while out.len() < 2 {
        out.push(1);
    }
    let (m, k, n) = (
        product(&left, &la)?,
        product(&left, &da)?,
        product(&right, &rb)?,
    );
    m.checked_mul(n)
        .ok_or_else(|| invalid("output size overflow"))?;
    la.extend(da);
    let mut order = db;
    order.extend(rb);
    let x = matrix(a, &la, m, k)?;
    let y = matrix(b, &order, k, n)?;
    let result = super::matrix_arithmetic::mtimes::mtimes_eval(&x, &y).await?;
    reshape(dense(result)?, out)
}

#[test]
fn paired_axes_preserve_the_list_order() {
    use crate::builtins::common::test_support::builtin_arguments;
    let tensor = |v: Vec<f64>, shape| Value::Tensor(Tensor::new(v, shape).unwrap());
    let x = tensor(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]);
    let y = tensor(vec![1., 3., 5., 2., 4., 6.], vec![3, 2]);
    let dims = |a, b| tensor(vec![a, b], vec![1, 2]);
    let output = futures::executor::block_on(tensorprod_builtin(
        x,
        y,
        builtin_arguments(vec![dims(1., 2.), dims(2., 1.)]),
    ))
    .unwrap();
    let Value::Tensor(t) = output else { panic!() };
    assert_eq!(t.materialize_f64(), vec![91.]);
}
