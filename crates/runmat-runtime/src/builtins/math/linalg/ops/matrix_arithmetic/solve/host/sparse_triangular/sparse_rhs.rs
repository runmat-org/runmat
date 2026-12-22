//! Sparse triangular substitution uses a single pair of column buffers.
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
    let Candidate::Operator(op) = candidate(lhs, context).await? else {
        return Ok(None);
    };
    crate::context::host_allocation::require_unbounded_workspace(
        Some(context),
        "mldivide",
        "sparse triangular solve requires workspace for variable-size CSC output",
    )?;
    let b = Operand::borrow(rhs, Some(context))
        .await
        .map_err(|e| map_operator(e.into(), context))?;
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
            op.solve_converted(
                &input,
                &mut output,
                T::convert,
                ProductOrientation::Normal,
                context,
            )
            .await
            .map_err(|e| map_operator(e, context))?;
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
