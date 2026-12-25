//! Triangular substitution and pivoted LU reuse a single pair of column buffers.
//! The solution can have a different sparsity pattern from either operand.
use super::{
    candidate, internal, invalid, map_operator, BuiltinResult, Candidate, ComplexElement,
    RuntimeContext, TriangularLinearOperator, Value,
};
use crate::builtins::math::linalg::ops::{
    linear_operator::{OperatorWork, ProductOrientation},
    matrix_arithmetic::product::sparse::{Element, Operand},
    triangular_operator::TriangularScalar,
};

pub(super) async fn solve(
    lhs: &Value,
    rhs: &Value,
    context: &RuntimeContext,
) -> BuiltinResult<Option<Value>> {
    if let (Value::SparseTensor(a), Value::SparseTensor(b)) = (lhs, rhs) {
        if a.rows != b.rows {
            return Err(invalid("matrix dimensions must agree"));
        }
    }
    let candidate = candidate(lhs, context).await?;
    if matches!(candidate, Candidate::Singular) {
        return Err(invalid("singular sparse coefficient matrix"));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        Some(context),
        "mldivide",
        "sparse solve requires workspace for variable-size CSC output",
    )?;
    let b = Operand::borrow(rhs, Some(context))
        .await
        .map_err(|e| map_operator(e.into(), context))?;
    let Candidate::Operator(op) = candidate else {
        let Value::SparseTensor(a) = lhs else {
            return Ok(None);
        };
        return general(a, b, context).await.map(Some);
    };
    let single = b.single()
        || matches!(
            op,
            TriangularLinearOperator::RealF32(_) | TriangularLinearOperator::ComplexF32(_)
        );
    let complex = b.complex()
        || matches!(
            op,
            TriangularLinearOperator::ComplexF32(_) | TriangularLinearOperator::ComplexF64(_)
        );
    let result = match (single, complex) {
        (false, false) => columns::<f64>(&op, b, context).await,
        (true, false) => columns::<f32>(&op, b, context).await,
        (false, true) => columns::<ComplexElement<f64>>(&op, b, context).await,
        (true, true) => columns::<ComplexElement<f32>>(&op, b, context).await,
    };
    result.map(Some)
}

async fn columns<T: Element + TriangularScalar>(
    op: &TriangularLinearOperator<'_>,
    b: Operand<'_>,
    context: &RuntimeContext,
) -> BuiltinResult<Value> {
    collect::<T>(b, context, async |input, output| {
        op.solve_converted(
            input,
            output,
            T::convert,
            ProductOrientation::Normal,
            context,
        )
        .await
        .map_err(|e| map_operator(e, context))
    })
    .await
}

async fn general(
    a: &runmat_value::SparseTensor,
    b: Operand<'_>,
    context: &RuntimeContext,
) -> BuiltinResult<Value> {
    use super::super::general_sparse::factor_error;
    use crate::builtins::math::linalg::ops::sparse_factor::ManagedSparseLu;
    // Factor once and stream the RHS by column. The native LU owns its
    // workspace and validates the same execution context on every solve.
    macro_rules! solve {
        ($native:ty, $out:ty, $to:expr, $from:expr) => {{
            let mut lu = ManagedSparseLu::<$native>::factor(a, context)
                .await
                .map_err(|e| factor_error(e, context))?;
            collect::<$out>(b, context, async |input: &[$out], output: &mut [$out]| {
                lu.solve_converted_into(input, output, 1, context, $to, $from)
                    .await
                    .map_err(|e| factor_error(e, context))
            })
            .await
        }};
    }
    // Real coefficients act independently on each component. Write each
    // solve into the same private result column before collecting nonzeros.
    macro_rules! split {
        ($native:ty, $out:ty) => {{
            let mut lu = ManagedSparseLu::<$native>::factor(a, context)
                .await
                .map_err(|e| factor_error(e, context))?;
            collect::<ComplexElement<$out>>(
                b,
                context,
                async |input: &[ComplexElement<$out>], output: &mut [ComplexElement<$out>]| {
                    lu.solve_with_output(
                        input,
                        1,
                        context,
                        |v| v.0 as $native,
                        |i, v| {
                            output[i].0 = v as $out;
                            Ok(())
                        },
                    )
                    .await
                    .map_err(|e| factor_error(e, context))?;
                    lu.solve_with_output(
                        input,
                        1,
                        context,
                        |v| v.1 as $native,
                        |i, v| {
                            output[i].1 = v as $out;
                            Ok(())
                        },
                    )
                    .await
                    .map_err(|e| factor_error(e, context))
                },
            )
            .await
        }};
    }
    use runmat_value::NumericDType::{F32, F64};
    match (a.numeric_dtype(), a.is_complex(), b.single()) {
        (Some(F32), true, _) => solve!(
            faer::c32,
            ComplexElement<f32>,
            |v| faer::c32::new(v.0, v.1),
            |v| Some(ComplexElement(v.re, v.im))
        ),
        (Some(F64), true, false) => solve!(
            faer::c64,
            ComplexElement<f64>,
            |v| faer::c64::new(v.0, v.1),
            |v| Some(ComplexElement(v.re, v.im))
        ),
        (Some(F64), true, true) => solve!(
            faer::c64,
            ComplexElement<f32>,
            |v| faer::c64::new(v.0 as f64, v.1 as f64),
            |v| Some(ComplexElement(v.re as f32, v.im as f32))
        ),
        (Some(F32), false, _) if !b.complex() => solve!(f32, f32, std::convert::identity, Some),
        (Some(F64), false, false) if !b.complex() => solve!(f64, f64, std::convert::identity, Some),
        (Some(F64), false, true) if !b.complex() => solve!(f64, f32, f64::from, |v| Some(v as f32)),
        (Some(F32), false, _) => split!(f32, f32),
        (Some(F64), false, false) => split!(f64, f64),
        (Some(F64), false, true) => split!(f64, f32),
        _ => Err(invalid("unsupported sparse operand classes")),
    }
}

async fn collect<T: Element + TriangularScalar>(
    b: Operand<'_>,
    context: &RuntimeContext,
    mut solve: impl std::ops::AsyncFnMut(&[T], &mut [T]) -> BuiltinResult<()>,
) -> BuiltinResult<Value> {
    let err = |e: crate::builtins::math::linalg::ops::linear_operator::CooperativeOperatorError| {
        map_operator(e.into(), context)
    };
    let mut work = OperatorWork::new(context).map_err(err)?;
    let n = b.rows();
    let allocation = |_| internal("cannot allocate sparse solution".into());
    let mut ptrs = Vec::new();
    ptrs.try_reserve_exact(
        b.cols()
            .checked_add(1)
            .ok_or_else(|| invalid("column count overflow"))?,
    )
    .map_err(allocation)?;
    ptrs.push(0);
    let (mut rows, mut values) = (Vec::new(), Vec::new());
    let (mut input, mut output) = (Vec::new(), Vec::new());
    for col in 0..b.cols() {
        work.tick().await.map_err(err)?;
        let mut entries = b.column(col).peekable();
        if entries.peek().is_some() {
            if input.is_empty() {
                input.try_reserve_exact(n).map_err(allocation)?;
                output.try_reserve_exact(n).map_err(allocation)?;
                for _ in 0..n {
                    input.push(T::zero());
                    output.push(T::zero());
                    work.tick().await.map_err(err)?;
                }
            }
            for (row, value) in entries {
                input[row] = T::convert(value).ok_or_else(|| invalid("incompatible sparse RHS"))?;
                work.tick().await.map_err(err)?;
            }
            solve(&input, &mut output).await?;
            for (row, &value) in output.iter().enumerate() {
                input[row] = T::zero();
                if !value.is_zero() {
                    rows.try_reserve(1).map_err(allocation)?;
                    values.try_reserve(1).map_err(allocation)?;
                    rows.push(row);
                    values.push(value);
                }
                work.tick().await.map_err(err)?;
            }
        }
        ptrs.push(values.len());
    }
    let mut validation =
        runmat_value::SparseCscValidation::new(n, b.cols(), ptrs.into(), rows.into(), values.len())
            .map_err(internal)?;
    while !validation
        .advance(std::num::NonZeroUsize::MIN)
        .map_err(internal)?
    {
        work.tick().await.map_err(err)?;
    }
    work.flush().await.map_err(err)?;
    let parts = validation
        .into_validated()
        .map_err(|_| internal("incomplete sparse output".into()))?;
    T::sparse(values, parts).map_err(internal)
}
