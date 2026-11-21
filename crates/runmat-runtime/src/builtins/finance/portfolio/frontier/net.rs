//! Lower cost-bearing frontiers to the original selected LP and QP.
//!
//! Add nonnegative purchases and sales with w - buy + sell = InitPort.
//! For buy + sell rates whose sum is nonnegative, simultaneous opposite
//! trades cannot improve the objective. The published solution uses only
//! directional trades and must pass the original extended model's checks.

use super::*;

pub(super) async fn require_convex_rates(
    costs: &costs::Proportional<'_>,
    work: &mut Work<'_>,
) -> BuiltinResult<()> {
    let assets = costs.initial().len();
    for start in (0..assets).step_by(Work::CHUNK) {
        let end = assets.min(start.saturating_add(Work::CHUNK));
        for asset in start..end {
            let [buy, sell] = costs.rates(asset);
            // This comparison is exact for finite signed rates, without
            // rounding or overflowing a sum near the round-trip boundary.
            if buy < -sell {
                return Err(failure(
                    "UnsupportedTransactionCosts",
                    "round-trip trade credits require a nonconvex net-return solver",
                ));
            }
        }
        work.completed(end - start).await?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct TradeLayout {
    assets: usize,
    original: usize,
    columns: usize,
}

impl TradeLayout {
    fn new(assets: usize, original: usize, work: &Work<'_>) -> BuiltinResult<Self> {
        if original.checked_sub(assets).is_none_or(|extra| extra > 1) {
            return Err(invalid(
                "transaction costs do not match the holding variables",
            ));
        }
        let columns = assets
            .checked_mul(2)
            .and_then(|aux| original.checked_add(aux))
            .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
        Ok(Self {
            assets,
            original,
            columns,
        })
    }

    async fn project(
        self,
        point: &mut [f64],
        initial: &[f64],
        cooperation: &mut ScalarCooperation,
    ) -> BuiltinResult<bool> {
        if point.len() != self.columns || initial.len() != self.assets {
            return Ok(false);
        }
        let (holdings, trades) = point.split_at_mut(self.original);
        let (purchases, sales) = trades.split_at_mut(self.assets);
        let has_cash = self.original > self.assets;
        let mut invested = 0.;
        for start in (0..self.assets).step_by(Work::CHUNK) {
            let end = self.assets.min(start.saturating_add(Work::CHUNK));
            for asset in start..end {
                let difference = holdings[asset] - initial[asset];
                if !difference.is_finite() {
                    return Ok(false);
                }
                purchases[asset] = difference.max(0.);
                sales[asset] = (-difference).max(0.);
                if has_cash {
                    invested += holdings[asset];
                }
            }
            cooperation.completed((end - start) as u64).await?;
        }
        if has_cash {
            let cash = 1. - invested;
            if !cash.is_finite() {
                return Ok(false);
            }
            holdings[self.assets] = cash;
        }
        Ok(true)
    }

    fn holdings(self, mut point: Vec<f64>) -> BuiltinResult<Vec<f64>> {
        if point.len() != self.columns {
            return Err(failure(
                "Unverified",
                "net solver returned the wrong column count",
            ));
        }
        point.truncate(self.original);
        Ok(point)
    }
}

pub(super) async fn solve_maximum(
    problem: lp::Problem,
    costs: &costs::Proportional<'_>,
    work: &mut Work<'_>,
) -> BuiltinResult<lp::Termination> {
    let initial = costs.initial();
    let (layout, problem) = lower(problem, costs, None, work).await?;
    work.check()?;
    let outcome = lp::solve_projected(
        problem,
        &mut work.cooperation,
        async |point: &mut [f64], cooperation: &mut ScalarCooperation| {
            layout.project(point, initial, cooperation).await
        },
    )
    .await?;
    work.check()?;
    Ok(match outcome {
        lp::Termination::Optimal(point) => lp::Termination::Optimal(layout.holdings(point)?),
        other => other,
    })
}

pub(super) async fn solve_target(
    hessian: CscMatrix<f64>,
    problem: lp::Problem,
    costs: &costs::Proportional<'_>,
    target: ReturnTarget<'_>,
    work: &mut Work<'_>,
) -> BuiltinResult<qp::Termination> {
    let target_row = problem.b_ineq.len();
    let initial = costs.initial();
    let (layout, problem) = lower(problem, costs, Some(target), work).await?;
    // Neither transaction volumes nor cash changes risky-asset variance.
    let p = extend_zeros(hessian, layout.columns, layout.columns, work).await?;
    work.check()?;
    let outcome = qp::solve_projected(
        qp::Problem {
            p,
            f: problem.f,
            a_ineq: problem.a_ineq,
            b_ineq: problem.b_ineq,
            a_eq: problem.a_eq,
            b_eq: problem.b_eq,
            lb: problem.lb,
            ub: problem.ub,
        },
        target_row,
        &mut work.cooperation,
        async |point: &mut [f64], cooperation: &mut ScalarCooperation| {
            layout.project(point, initial, cooperation).await
        },
    )
    .await?;
    work.check()?;
    Ok(match outcome {
        qp::Termination::Optimal(point) => qp::Termination::Optimal(layout.holdings(point)?),
        other => other,
    })
}

async fn lower(
    mut problem: lp::Problem,
    costs: &costs::Proportional<'_>,
    target: Option<ReturnTarget<'_>>,
    work: &mut Work<'_>,
) -> BuiltinResult<(TradeLayout, lp::Problem)> {
    let initial = costs.initial();
    let layout = TradeLayout::new(initial.len(), problem.f.len(), work)?;
    let extra = layout.columns - layout.original;
    for buffer in [&mut problem.f, &mut problem.lb, &mut problem.ub] {
        buffer
            .try_reserve_exact(extra)
            .map_err(|_| reserve(work.runtime))?;
    }
    for side in 0..2 {
        for start in (0..layout.assets).step_by(Work::CHUNK) {
            let end = layout.assets.min(start.saturating_add(Work::CHUNK));
            for asset in start..end {
                let coefficient = if target.is_some() {
                    0.
                } else {
                    costs.rates(asset)[side]
                };
                problem.f.push(coefficient);
                problem.lb.push(0.);
                problem.ub.push(f64::INFINITY);
            }
            work.completed(end - start).await?;
        }
    }
    let original_rows = problem.a_ineq.m;
    problem.a_ineq = if let Some(target) = target {
        if target.mean.len() != layout.assets
            || layout.original != layout.assets + usize::from(target.uses_cash())
        {
            return Err(invalid("net target does not match the holding variables"));
        }
        problem
            .b_ineq
            .try_reserve_exact(1)
            .map_err(|_| reserve(work.runtime))?;
        problem.b_ineq.push(-target.rhs);
        // -gross + buyCost'buy + sellCost'sell <= -TargetReturn.
        extend_rows(
            problem.a_ineq,
            layout,
            1,
            layout.columns,
            |column| {
                let coefficient = if column < layout.assets {
                    -target.mean[column]
                } else if column < layout.original {
                    -target.rate
                } else {
                    let order = column - layout.original;
                    costs.rates(order % layout.assets)[order / layout.assets]
                };
                Some((original_rows, coefficient))
            },
            work,
        )
        .await?
    } else {
        extend_zeros(problem.a_ineq, original_rows, layout.columns, work).await?
    };
    problem
        .b_eq
        .try_reserve_exact(layout.assets)
        .map_err(|_| reserve(work.runtime))?;
    append_weights(&mut problem.b_eq, initial, work).await?;
    let original_rows = problem.a_eq.m;
    problem.a_eq = extend_rows(
        problem.a_eq,
        layout,
        layout.assets,
        layout.columns,
        |column| {
            if column < layout.assets {
                Some((original_rows + column, 1.))
            } else if column < layout.original {
                None // risk-free cash is not an asset trade
            } else {
                let order = column - layout.original;
                let sign = if order < layout.assets { -1. } else { 1. };
                Some((original_rows + order % layout.assets, sign))
            }
        },
        work,
    )
    .await?;
    Ok((layout, problem))
}

async fn extend_zeros(
    mut matrix: CscMatrix<f64>,
    rows: usize,
    columns: usize,
    work: &mut Work<'_>,
) -> BuiltinResult<CscMatrix<f64>> {
    if rows < matrix.m || columns < matrix.n {
        return Err(invalid(
            "trade lowering cannot discard existing rows or columns",
        ));
    }
    let extra = columns - matrix.n;
    let last = matrix.nzval.len();
    matrix
        .colptr
        .try_reserve_exact(extra)
        .map_err(|_| reserve(work.runtime))?;
    for start in (0..extra).step_by(Work::CHUNK) {
        let end = extra.min(start.saturating_add(Work::CHUNK));
        matrix.colptr.extend(std::iter::repeat_n(last, end - start));
        work.completed(end - start).await?;
    }
    Ok(CscMatrix::new(
        rows,
        columns,
        matrix.colptr,
        matrix.rowval,
        matrix.nzval,
    ))
}

/// Preserve the exact prefix and append at most one entry in a new row per
/// column. Deal in original coordinates without normalizing authored data.
async fn extend_rows(
    original: CscMatrix<f64>,
    layout: TradeLayout,
    extra_rows: usize,
    extra_entries: usize,
    entry: impl Fn(usize) -> Option<(usize, f64)>,
    work: &mut Work<'_>,
) -> BuiltinResult<CscMatrix<f64>> {
    let overflow = || allocation(work.runtime, HostAllocationError::Overflow);
    let rows = original.m.checked_add(extra_rows).ok_or_else(overflow)?;
    let entries = original
        .nzval
        .len()
        .checked_add(extra_entries)
        .ok_or_else(overflow)?;
    let mut ptr = backing(
        layout.columns.checked_add(1).ok_or_else(overflow)?,
        work.runtime,
    )?;
    let mut indices = backing(entries, work.runtime)?;
    let mut coefficients = backing(entries, work.runtime)?;
    ptr.push(0);
    if original.n != layout.original {
        return Err(invalid("trade rows do not match the original model width"));
    }
    for column in 0..layout.columns {
        if column < layout.original {
            let from = original.colptr[column];
            let to = original.colptr[column + 1];
            let row_indices = &original.rowval[from..to];
            let values = &original.nzval[from..to];
            for (ix, data) in row_indices
                .chunks(Work::CHUNK)
                .zip(values.chunks(Work::CHUNK))
            {
                indices.extend_from_slice(ix);
                coefficients.extend_from_slice(data);
                work.completed(ix.len()).await?;
            }
        }
        if let Some((row, coefficient)) = entry(column) {
            if coefficient != 0. {
                indices.push(row);
                coefficients.push(coefficient);
            }
        }
        ptr.push(indices.len());
        work.completed(1).await?;
    }
    Ok(CscMatrix::new(
        rows,
        layout.columns,
        ptr,
        indices,
        coefficients,
    ))
}
