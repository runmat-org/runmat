use super::*;
use crate::builtins::math::linalg::{
    ops::matrix_arithmetic::solve,
    solve::{inv::inv_builtin, rcond::rcond_builtin},
};
use nalgebra::DMatrix;
use num_complex::Complex64;

fn invalid(name: &str, msg: impl std::fmt::Display) -> RuntimeError {
    build_runtime_error(format!("{name}: {msg}"))
        .with_builtin(name)
        .with_identifier(format!("RunMat:{name}:InvalidInput"))
        .build()
}

async fn input(name: &str, x: &Value) -> BuiltinResult<PageInput> {
    let x = gather_if_needed_async(x).await?;
    if crate::builtins::common::validation::value_has_native_integer_class(&x)
        || crate::builtins::common::validation::is_typed_complex_integer(&x)
    {
        return Err(invalid(name, "expected single or double arrays"));
    }
    PageInput::from_value(x).map_err(|_| invalid(name, "expected single or double arrays"))
}

fn array(
    name: &str,
    values: Vec<(f64, f64)>,
    shape: Vec<usize>,
    dtype: NumericDType,
    complex: bool,
) -> BuiltinResult<Value> {
    if complex {
        ComplexTensor::from_f64_values_with_dtype(values, shape, dtype)
            .map(Value::ComplexTensor)
            .map_err(|e| invalid(name, e))
    } else {
        Tensor::new_with_dtype(values.into_iter().map(|z| z.0).collect(), shape, dtype)
            .map(Value::Tensor)
            .map_err(|e| invalid(name, e))
    }
}

fn page(name: &str, a: &PageInput, op: PageTranspose, coords: &[usize]) -> BuiltinResult<Value> {
    let (m, n) = (a.transformed_rows(op), a.transformed_cols(op));
    let mut values = Vec::new();
    values
        .try_reserve_exact(a.page_size()?)
        .map_err(|e| invalid(name, e))?;
    for j in 0..n {
        for i in 0..m {
            values.push(a.value_at(i, j, op, coords)?);
        }
    }
    array(name, values, vec![m, n], a.dtype, a.is_complex())
}

async fn condition(name: &str, a: Value, m: usize, n: usize) -> BuiltinResult<f64> {
    let square = if m == n {
        a
    } else {
        if m.min(n) == 0 {
            return Ok(f64::INFINITY);
        }
        let a = PageInput::from_value(a)?;
        let data = match a.data {
            PageData::Real(xs) => xs.into_iter().map(|x| Complex64::new(x, 0.)).collect(),
            PageData::Complex(xs) => xs.into_iter().map(|(r, i)| Complex64::new(r, i)).collect(),
        };
        let matrix = DMatrix::from_vec(m, n, data);
        let r = if m < n { matrix.adjoint() } else { matrix }.qr().r();
        let k = m.min(n);
        array(
            name,
            r.iter().map(|z| (z.re, z.im)).collect(),
            vec![k, k],
            a.dtype,
            true,
        )?
    };
    match rcond_builtin(square).await? {
        Value::Num(x) => Ok(x),
        Value::Tensor(t) => Ok(t.materialize_f64()[0]),
        _ => Err(invalid(name, "invalid condition estimate")),
    }
}

async fn evaluate(
    name: &str,
    a: PageInput,
    op: PageTranspose,
    b: Option<PageInput>,
) -> BuiltinResult<Value> {
    let (m, n) = (a.transformed_rows(op), a.transformed_cols(op));
    let (cols, dims, complex, dtype) = if let Some(b) = &b {
        if m != b.rows {
            return Err(invalid(name, "page row counts must agree"));
        }
        (
            b.cols,
            broadcast_page_dims(&a.page_dims, &b.page_dims)
                .map_err(|_| invalid(name, "incompatible page dimensions"))?,
            a.is_complex() || b.is_complex(),
            if b.dtype == NumericDType::F32 {
                b.dtype
            } else {
                a.dtype
            },
        )
    } else {
        if m != n {
            return Err(invalid(name, "expected square pages"));
        }
        (n, a.page_dims.clone(), a.is_complex(), a.dtype)
    };
    let count = crate::output_count::current_output_count();
    if count.is_some_and(|n| n > 2) {
        return Err(invalid(name, "expected at most two outputs"));
    }
    let mut shape = vec![n, cols];
    shape.extend_from_slice(&dims);
    let mut out = Vec::new();
    let total = checked_product(&shape)?;
    out.try_reserve_exact(total).map_err(|e| invalid(name, e))?;
    let mut coords = vec![0; dims.len()];
    let mut stats = Vec::new();
    let pages = checked_product_or_one(&dims)?;
    if count == Some(2) {
        stats
            .try_reserve_exact(pages)
            .map_err(|e| invalid(name, e))?;
    }
    for _ in 0..if total == 0 && count != Some(2) {
        0
    } else {
        pages
    } {
        let left = page(name, &a, op, &coords)?;
        if count == Some(2) {
            stats.push(condition(name, left.clone(), m, n).await?);
        }
        if total == 0 {
            increment_coords(&mut coords, &dims);
            continue;
        }
        let x = if let Some(b) = &b {
            let right = page(name, b, PageTranspose::None, &coords)?;
            solve::evaluate(solve::SolveOrientation::Left, &left, &right).await?
        } else {
            inv_builtin(left).await?
        };
        let x = PageInput::from_value(x)?;
        if (x.rows, x.cols) != (n, cols) {
            return Err(invalid(name, "unexpected page shape"));
        }
        match x.data {
            PageData::Real(v) => out.extend(v.into_iter().map(|x| (x, 0.))),
            PageData::Complex(v) => out.extend(v),
        }
        increment_coords(&mut coords, &dims);
    }
    let x = array(name, out, shape, dtype, complex)?;
    Ok(match count {
        None => x,
        Some(0) => Value::output_list(vec![]),
        Some(1) => Value::output_list(vec![x]),
        _ => {
            let mut shape = vec![1, 1];
            shape.extend(dims);
            let rc = Tensor::new_with_dtype(stats, shape, a.dtype).map_err(|e| invalid(name, e))?;
            Value::output_list(vec![x, Value::Tensor(rc)])
        }
    })
}

#[runtime_builtin(
    name = "pageinv",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::linalg::ops::pagemtimes::division"
)]
pub(super) async fn pageinv_builtin(value: Value) -> BuiltinResult<Value> {
    evaluate(
        "pageinv",
        input("pageinv", &value).await?,
        PageTranspose::None,
        None,
    )
    .await
}

#[runtime_builtin(
    name = "pagemldivide",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::linalg::ops::pagemtimes::division"
)]
pub(super) async fn pagemldivide_builtin(
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const NAME: &str = "pagemldivide";
    let (op, b) = match rest.len() {
        1 => (PageTranspose::None, &rest[0]),
        2 => (
            PageTranspose::parse(&rest[0])
                .map_err(|_| invalid(NAME, "invalid transpose option"))?,
            &rest[1],
        ),
        _ => {
            return Err(invalid(
                NAME,
                "expected two matrices and an optional transpose option",
            ))
        }
    };
    evaluate(
        NAME,
        input(NAME, &value).await?,
        op,
        Some(input(NAME, b).await?),
    )
    .await
}
