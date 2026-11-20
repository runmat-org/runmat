//! Lower the net-return endpoint to the original selected LP.
//!
//! Add nonnegative purchases and sales with w - buy + sell = InitPort.
//! For buy + sell rates whose sum is nonnegative, simultaneous opposite
//! trades cannot improve the objective. The published solution uses only
//! directional trades and must pass the original extended LP's checks.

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
        for start in (0..self.assets).step_by(Work::CHUNK) {
            let end = self.assets.min(start.saturating_add(Work::CHUNK));
            for asset in start..end {
                let difference = holdings[asset] - initial[asset];
                if !difference.is_finite() {
                    return Ok(false);
                }
                purchases[asset] = difference.max(0.);
                sales[asset] = (-difference).max(0.);
            }
            cooperation.completed((end - start) as u64).await?;
        }
        Ok(true)
    }
}

pub(super) async fn solve_maximum(
    mut problem: lp::Problem,
    costs: &costs::Proportional<'_>,
    work: &mut Work<'_>,
) -> BuiltinResult<lp::Termination> {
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
                problem.f.push(costs.rates(asset)[side]);
                problem.lb.push(0.);
                problem.ub.push(f64::INFINITY);
            }
            work.completed(end - start).await?;
        }
    }
    let mut inequality = problem.a_ineq;
    let last = inequality.nzval.len();
    inequality
        .colptr
        .try_reserve_exact(extra)
        .map_err(|_| reserve(work.runtime))?;
    for start in (0..extra).step_by(Work::CHUNK) {
        let end = extra.min(start.saturating_add(Work::CHUNK));
        inequality
            .colptr
            .extend(std::iter::repeat_n(last, end - start));
        work.completed(end - start).await?;
    }
    problem.a_ineq = CscMatrix::new(
        inequality.m,
        layout.columns,
        inequality.colptr,
        inequality.rowval,
        inequality.nzval,
    );
    let mut rhs = problem.b_eq;
    rhs.try_reserve_exact(layout.assets)
        .map_err(|_| reserve(work.runtime))?;
    append_weights(&mut rhs, initial, work).await?;
    problem.b_eq = rhs;
    problem.a_eq = trade_equalities(problem.a_eq, layout, work).await?;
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
        lp::Termination::Optimal(mut point) => {
            if point.len() != layout.columns {
                return Err(failure(
                    "Unverified",
                    "net solver returned the wrong column count",
                ));
            }
            point.truncate(layout.original);
            lp::Termination::Optimal(point)
        }
        other => other,
    })
}

async fn trade_equalities(
    original: CscMatrix<f64>,
    layout: TradeLayout,
    work: &mut Work<'_>,
) -> BuiltinResult<CscMatrix<f64>> {
    let overflow = || allocation(work.runtime, HostAllocationError::Overflow);
    let rows = original.m.checked_add(layout.assets).ok_or_else(overflow)?;
    let entries = layout
        .assets
        .checked_mul(3)
        .and_then(|count| count.checked_add(original.nzval.len()))
        .ok_or_else(overflow)?;
    let mut ptr = backing(
        layout.columns.checked_add(1).ok_or_else(overflow)?,
        work.runtime,
    )?;
    let mut indices = backing(entries, work.runtime)?;
    let mut coefficients = backing(entries, work.runtime)?;
    ptr.push(0);
    for column in 0..layout.original {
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
        if column < layout.assets {
            indices.push(original.m + column);
            coefficients.push(1.);
        }
        ptr.push(indices.len());
        work.completed(1).await?;
    }
    for sign in [-1., 1.] {
        for from in (0..layout.assets).step_by(Work::CHUNK) {
            let to = layout.assets.min(from.saturating_add(Work::CHUNK));
            for asset in from..to {
                indices.push(original.m + asset);
                coefficients.push(sign);
                ptr.push(indices.len());
            }
            work.completed(to - from).await?;
        }
    }
    Ok(CscMatrix::new(
        rows,
        layout.columns,
        ptr,
        indices,
        coefficients,
    ))
}
