//! Selected singular triplets. Use the thin factorization for small problems.
use super::*;
use crate::builtins::common::validation::{value_is_float, value_text_scalar_string};
fn invalid(detail: impl std::fmt::Display) -> RuntimeError {
    build_runtime_error(format!("svds: {detail}"))
        .with_identifier("RunMat:svds:InvalidInput")
        .build()
}
#[runtime_builtin(
    name = "svds",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::linalg::factor::svd::selected"
)]
async fn svds_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let count = crate::output_count::current_output_count().unwrap_or(1);
    if count > 4 || args.len() > 2 {
        return Err(invalid(
            "expected A, optional k and a selection with up to four outputs",
        ));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        "svds",
        "thin factorization requires host storage",
    )?;
    let k = match args.get(0) {
        None => 6,
        Some(v) => {
            if let Some(i) = tensor::scalar_integer_value(v) {
                i.try_to_usize().ok_or_else(|| invalid("invalid count"))?
            } else {
                let x = tensor::scalar_f64_from_host_value(v)
                    .map_err(invalid)?
                    .ok_or_else(|| invalid("expected scalar k"))?;
                if !x.is_finite() || x.fract() != 0. || x < 0. || x >= usize::MAX as f64 {
                    return Err(invalid("expected nonnegative integer k"));
                }
                x as usize
            }
        }
    };
    let smallest = match args.get(1) {
        None => false,
        Some(v) => match value_text_scalar_string(v)
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("largest") => false,
            Some("smallest") => true,
            _ => return Err(invalid("expected largest or smallest")),
        },
    };
    if !value_is_float(&value) {
        return Err(invalid("expected floating point matrix"));
    }
    let value = if let Value::SparseTensor(s) = value {
        if s.rows.checked_mul(s.cols).is_none_or(|n| n > 4_194_304)
            || s.rows.max(s.cols) > 4_194_304
        {
            return Err(invalid(
                "sparse matrix exceeds the 4194304-element host factorization limit",
            ));
        }
        if s.is_complex() {
            Value::ComplexTensor(s.to_dense_complex().map_err(invalid)?)
        } else {
            Value::Tensor(s.to_dense().map_err(invalid)?)
        }
    } else {
        value
    };
    match value_to_numeric_matrix(value).await? {
        NumericMatrix::Real(m) => selected(m, k, smallest, count, matrix_real_to_value),
        NumericMatrix::Complex(m) => selected(m, k, smallest, count, matrix_complex_to_value),
    }
}
pub(super) fn selected<T: nalgebra::ComplexField<RealField = f64> + Copy>(
    matrix: DMatrix<T>,
    k: usize,
    smallest: bool,
    count: usize,
    convert: fn(&DMatrix<T>) -> BuiltinResult<Value>,
) -> BuiltinResult<Value> {
    if matrix.iter().any(|v| !(*v).modulus().is_finite()) {
        return Err(invalid("input must be finite"));
    }
    let (mut u, mut values, mut v) = factorize(matrix)?;
    ensure_descending(&mut u, &mut values, &mut v);
    let k = k.min(values.len());
    let start = if smallest { values.len() - k } else { 0 };
    let diag = &values.as_slice()[start..start + k];
    if count <= 1 {
        return singular_vector_value(diag);
    }
    let mut outputs = vec![
        convert(&u.columns(start, k).into_owned())?,
        diag_matrix_value(diag, k, k)?,
    ];
    if count >= 3 {
        outputs.push(convert(&v.columns(start, k).into_owned())?)
    }
    if count == 4 {
        outputs.push(Value::Num(0.))
    }
    Ok(Value::output_list(outputs))
}
