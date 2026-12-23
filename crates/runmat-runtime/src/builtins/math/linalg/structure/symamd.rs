//! Symmetric approximate minimum degree ordering of the strict lower pattern.
use crate::builtins::common::tensor;
use crate::context::{host_allocation::require_unbounded_workspace, RuntimeContext};
use crate::{build_runtime_error, gather_if_needed_async, BuiltinResult, RuntimeError};
use runmat_builtins::{BuiltinErrorDescriptor, SYMAMD_ERROR_INTERNAL, SYMAMD_ERROR_INVALID_INPUT};
use runmat_macros::runtime_builtin;
use runmat_value::{Tensor, Value};

fn error(desc: &'static BuiltinErrorDescriptor, detail: impl std::fmt::Display) -> RuntimeError {
    build_runtime_error(format!("symamd: {detail}"))
        .with_builtin("symamd")
        .with_identifier(desc.identifier.expect("symamd error identifier"))
        .build()
}

fn invalid(detail: impl std::fmt::Display) -> RuntimeError {
    error(&SYMAMD_ERROR_INVALID_INPUT, detail)
}

fn square(shape: &[usize]) -> BuiltinResult<usize> {
    let n = shape.first().copied().unwrap_or(1);
    if n != shape.get(1).copied().unwrap_or(1) || shape.iter().skip(2).any(|&d| d != 1) {
        return Err(invalid("expected a square matrix"));
    }
    Ok(n)
}

fn pattern(matrix: &Value) -> BuiltinResult<(usize, Vec<(usize, usize)>)> {
    let mut edges = Vec::new();
    let n = match matrix {
        Value::SparseTensor(s) => {
            if s.rows != s.cols {
                return Err(invalid("expected a square matrix"));
            }
            super::sparse_pattern::for_each_nonzero(s, |row, col| {
                if row > col {
                    edges.push((row, col));
                }
            });
            return Ok((s.cols, edges));
        }
        Value::Tensor(t) => square(t.shape())?,
        Value::LogicalArray(a) => square(&a.shape)?,
        Value::ComplexTensor(t) => square(t.shape())?,
        Value::Num(_) | Value::Int(_) | Value::Bool(_) | Value::Complex(..) => 1,
        _ => return Err(invalid("expected numeric or logical input")),
    };
    for col in 0..n {
        for row in col + 1..n {
            let at = row + n * col;
            let present = match matrix {
                Value::Tensor(t) => t.numeric_value_at(at).is_some_and(|x| !x.is_zero()),
                Value::ComplexTensor(t) => t
                    .numeric_value_at(at)
                    .is_some_and(|(re, im)| !re.is_zero() || !im.is_zero()),
                Value::LogicalArray(a) => a.data[at] != 0,
                _ => unreachable!("scalar has no strict lower entries"),
            };
            if present {
                edges.push((row, col));
            }
        }
    }
    Ok((n, edges))
}

fn order(matrix: &Value, fraction: f64) -> BuiltinResult<(Vec<usize>, [i64; colamd::STATS])> {
    let (n, edges) = pattern(matrix)?;
    let mut degrees = vec![0usize; n];
    for &(row, col) in &edges {
        degrees[row] += 1;
        degrees[col] += 1;
    }
    // Apply the public fractional cutoff before COLAMD. Its own dense
    // threshold is proportional to a square root and has a lower bound.
    let cutoff = (fraction * n as f64) as usize;
    let mut local = vec![None; n];
    let mut vertices = Vec::new();
    for (i, &degree) in degrees.iter().enumerate() {
        if degree > 0 && degree <= cutoff {
            local[i] = Some(vertices.len());
            vertices.push(i);
        }
    }
    let m = vertices.len();
    let mut pointers = vec![0i64; m + 1];
    let mut rows = Vec::new();
    for (row, col) in edges {
        if let (Some(r), Some(c)) = (local[row], local[col]) {
            pointers[c + 1] += 1;
            rows.push(r as i64);
        }
    }
    let mut total = 0;
    for count in &mut pointers {
        total += *count;
        *count = total;
    }
    let mut stats = [0i64; colamd::STATS];
    let mut result = Vec::with_capacity(n);
    if rows.is_empty() {
        result.extend(vertices);
        stats[0] = m as i64;
        stats[1] = m as i64;
    } else {
        let mut perm = vec![0i64; m + 1];
        let mut knobs = colamd::default_knobs();
        // A negative knob would still prune fully connected columns.
        knobs[colamd::DENSE_ROW] = m as f64;
        let failed = || error(&SYMAMD_ERROR_INTERNAL, "could not compute a valid ordering");
        if !colamd::symamd(
            m as i64,
            &rows,
            &pointers,
            &mut perm,
            Some(knobs),
            &mut stats,
        ) || stats[colamd::STATUS] != colamd::OK
        {
            return Err(failed());
        }
        let mut seen = vec![false; m];
        for &index in &perm[..m] {
            let index = index as usize;
            if index >= m || seen[index] {
                return Err(failed());
            }
            seen[index] = true;
            result.push(vertices[index]);
        }
    }
    stats[0] += (n - m) as i64;
    stats[1] += (n - m) as i64;
    // COLAMD's missing index sentinel is -1, while public indices start at 1.
    stats[colamd::INFO1] = 0;
    stats[colamd::INFO2] = 0;
    result.extend((0..n).filter(|&i| degrees[i] == 0));
    result.extend((0..n).filter(|&i| degrees[i] > cutoff));
    Ok((result, stats))
}

fn row(data: Vec<f64>) -> BuiltinResult<Value> {
    let n = data.len();
    Tensor::new(data, vec![1, n])
        .map(Value::Tensor)
        .map_err(|e| error(&SYMAMD_ERROR_INTERNAL, e))
}

#[runtime_builtin(
    name = "symamd",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::linalg::structure::symamd"
)]
async fn symamd_builtin(
    runtime: Option<RuntimeContext>,
    matrix: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let outputs = crate::output_count::current_output_count().unwrap_or(1);
    if rest.len() > 1 || outputs > 2 {
        return Err(invalid(
            "expected one or two inputs and at most two outputs",
        ));
    }
    let fraction = match rest.first() {
        None => 0.5,
        Some(value) => {
            let value = gather_if_needed_async(value).await?;
            if !matches!(value, Value::Num(_) | Value::Tensor(_) | Value::Int(_)) {
                return Err(invalid("expected a real numeric threshold"));
            }
            tensor::scalar_f64_from_host_value(&value)
                .map_err(invalid)?
                .filter(|n| n.is_finite() && *n >= 0.)
                .ok_or_else(|| invalid("expected a finite nonnegative threshold"))?
        }
    };
    require_unbounded_workspace(
        runtime.as_ref(),
        "symamd",
        "ordering workspace is not admitted",
    )?;
    let matrix = if matches!(matrix, Value::GpuTensor(_)) {
        gather_if_needed_async(&matrix).await?
    } else {
        matrix
    };
    let (order, stats) = order(&matrix, fraction)?;
    if outputs == 0 {
        return Ok(Value::output_list(Vec::new()));
    }
    let p = row(order.into_iter().map(|i| (i + 1) as f64).collect())?;
    if outputs == 1 {
        return Ok(p);
    }
    Ok(Value::output_list(vec![
        p,
        row(stats.into_iter().map(|x| x as f64).collect())?,
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::SparseTensor;

    #[test]
    fn strict_lower_pattern_controls_fill_and_statistics() {
        // Eliminating the center of this star first would fill all six leaf pairs.
        let a =
            SparseTensor::new(5, 5, vec![0, 4, 4, 4, 4, 4], vec![1, 2, 3, 4], vec![1.; 4]).unwrap();
        let dense = Value::Tensor(a.to_dense().unwrap());
        let sparse = Value::SparseTensor(a);
        assert_eq!(
            super::super::sprank::structural_rank(&sparse, None).unwrap(),
            1
        );
        // The second column can only match row zero, so the first must move.
        let displaced =
            SparseTensor::new(3, 3, vec![0, 2, 3, 5], vec![0, 1, 0, 1, 2], vec![1.; 5]).unwrap();
        assert_eq!(
            super::super::sprank::structural_rank(&Value::SparseTensor(displaced), None).unwrap(),
            3
        );
        // The first leaf becomes the center's parent in the lower pattern.
        // Eliminating the center creates a chain through all four leaves.
        {
            let _outputs = crate::output_count::push_output_count(Some(2)).unwrap();
            let result = futures::executor::block_on(super::super::symbolic::symbfact_builtin(
                None,
                sparse.clone(),
                crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
                    "lo".into(),
                )]),
            ))
            .unwrap();
            assert_eq!(
                result,
                Value::output_list(vec![row(vec![5., 4., 3., 2., 1.]).unwrap(), Value::Num(5.)])
            );
        }
        let (p, stats) = order(&sparse, 0.5).unwrap();
        assert_eq!(p, [1, 2, 3, 4, 0]);
        assert_eq!(&stats[..7], &[5, 5, 0, 0, 0, 0, 0]);
        let upper = Value::SparseTensor(
            SparseTensor::new(5, 5, vec![0, 0, 1, 2, 3, 4], vec![0, 0, 0, 0], vec![1.; 4]).unwrap(),
        );
        assert_eq!(order(&upper, 1.).unwrap().0, [0, 1, 2, 3, 4]);
        let (p, stats) = order(&dense, 1.).unwrap();
        assert_eq!(order(&sparse, 1.).unwrap(), (p.clone(), stats));
        assert!(p.iter().position(|&v| v == 0).unwrap() >= 3);
        let mut sorted = p.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, [0, 1, 2, 3, 4]);
        assert_eq!(
            order(&Value::SparseTensor(SparseTensor::zeros(0, 0)), 0.5)
                .unwrap()
                .0,
            Vec::<usize>::new()
        );
        assert!(order(&Value::SparseTensor(SparseTensor::zeros(2, 3)), 0.5).is_err());
        let _outputs = crate::output_count::push_output_count(Some(2)).unwrap();
        let value = futures::executor::block_on(symamd_builtin(
            None,
            sparse,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(1.)]),
        ))
        .unwrap();
        assert_eq!(
            value,
            Value::output_list(vec![
                row(p.iter().map(|i| (i + 1) as f64).collect()).unwrap(),
                row(stats.iter().map(|x| *x as f64).collect()).unwrap()
            ])
        );
    }
}
