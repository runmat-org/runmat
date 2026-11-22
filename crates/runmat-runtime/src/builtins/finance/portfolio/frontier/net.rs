//! Lower trade costs and average turnover to the original selected LP and QP.
//!
//! Add nonnegative purchases and sales with w - buy + sell = InitPort.
//! For buy + sell rates whose sum is nonnegative, simultaneous opposite
//! trades cannot improve the objective. The published solution uses only
//! directional trades and must pass the original extended model's checks.

use super::*;

#[derive(Clone, Copy)]
pub(super) struct Trade<'p, 'a> {
    pub(super) initial: &'a [f64],
    fees: Option<&'p costs::Proportional<'a>>,
    turnover: Option<turnover::Constraint<'a>>,
}

impl<'p, 'a> Trade<'p, 'a> {
    pub(super) fn select(
        fees: Option<&'p costs::Proportional<'a>>,
        turnover: Option<turnover::Constraint<'a>>,
    ) -> Option<Self> {
        Some(Self {
            initial: fees
                .map(costs::Proportional::initial)
                .or(turnover.map(|row| row.initial))?,
            fees,
            turnover,
        })
    }

    fn rate(self, asset: usize, side: usize) -> f64 {
        self.fees.map_or(0., |fees| fees.rates(asset)[side])
    }

    async fn project(
        self,
        layout: TradeLayout,
        point: &mut [f64],
        cooperation: &mut ScalarCooperation,
    ) -> BuiltinResult<bool> {
        if point.len() != layout.columns {
            return Ok(false);
        }
        if let Some(turnover) = self.turnover {
            if !turnover
                .project(&mut point[..layout.assets], cooperation)
                .await?
            {
                return Ok(false);
            }
        }
        layout.project(point, self.initial, cooperation).await
    }
}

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
pub(super) struct TradeLayout {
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

    async fn project_target(
        self,
        point: &mut [f64],
        costs: &costs::Proportional<'_>,
        target: ReturnTarget<'_>,
        lower: &[f64],
        tolerance: f64,
        cooperation: &mut ScalarCooperation,
    ) -> BuiltinResult<bool> {
        let initial = costs.initial();
        if lower.len() != self.assets || !self.project(point, initial, cooperation).await? {
            return Ok(false);
        }
        let proposal = canonical_return(target, costs, |asset| point[asset], cooperation).await?;
        if !proposal.is_finite() {
            return Ok(false);
        }
        if (proposal - target.rhs).abs() <= tolerance {
            return Ok(true);
        }
        let low_return = canonical_return(target, costs, |asset| lower[asset], cooperation).await?;
        if proposal < target.rhs || !low_return.is_finite() || low_return >= target.rhs {
            return Ok(false);
        }

        // Net return is continuous and concave for the admitted fees. Along
        // this segment its >= target region is an interval containing the
        // proposal. Bisect in binary64 order (at most 62 probes) without
        // rounding a transaction knot or retaining a trial portfolio.
        let (mut lo, mut hi) = (0_u64, 1.0_f64.to_bits());
        while hi - lo > 1 {
            let middle = lo + (hi - lo) / 2;
            let fraction = f64::from_bits(middle);
            let value = canonical_return(
                target,
                costs,
                |asset| interpolate(lower[asset], point[asset], fraction),
                cooperation,
            )
            .await?;
            if !value.is_finite() {
                return Ok(false);
            }
            if value >= target.rhs {
                hi = middle;
            } else {
                lo = middle;
            }
        }
        let fraction = f64::from_bits(hi);
        for (prior, proposed) in lower
            .chunks(Work::CHUNK)
            .zip(point[..self.assets].chunks_mut(Work::CHUNK))
        {
            for (&from, to) in prior.iter().zip(proposed.iter_mut()) {
                *to = interpolate(from, *to, fraction);
            }
            cooperation.completed(prior.len() as u64).await?;
        }
        if !self.project(point, initial, cooperation).await? {
            return Ok(false);
        }
        let value = canonical_return(target, costs, |asset| point[asset], cooperation).await?;
        // Neither the segment nor the public return arithmetic certifies
        // variance or linear feasibility. The original QP's tight-row and
        // full KKT checks run next on these same holdings/cash/trades.
        Ok(value.is_finite() && (value - target.rhs).abs() <= tolerance)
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

fn interpolate(from: f64, to: f64, fraction: f64) -> f64 {
    if fraction == 1. {
        return to;
    }
    if from.is_sign_negative() == to.is_sign_negative() {
        (to - from).mul_add(fraction, from)
    } else {
        from.mul_add(1. - fraction, to * fraction)
    }
}

async fn canonical_return(
    target: ReturnTarget<'_>,
    costs: &costs::Proportional<'_>,
    holding: impl Fn(usize) -> f64,
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<f64> {
    let mut gross = moments::GrossReturn::new(target.rate, None);
    let mut charge = 0.;
    for (chunk, means) in target.mean.chunks(Work::CHUNK).enumerate() {
        for (offset, &mean) in means.iter().enumerate() {
            let asset = chunk * Work::CHUNK + offset;
            let weight = holding(asset);
            gross.add(weight, mean);
            charge = costs.accumulate(asset, weight, charge);
        }
        cooperation.completed(means.len() as u64).await?;
    }
    Ok(gross.finish() - charge)
}

#[test]
fn net_target_checks_canonical_return_when_the_assembled_row_rounds_differently() {
    futures::executor::block_on(async {
        let runtime = RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let mut work = Work::capture_for(&runtime, "estimateFrontierByReturn").unwrap();
        let holdings = [1.0e8_f64, 1.0e8_f64 + 1.];
        let mean = [1.0e8_f64, -(1.0e8_f64 - 1.)];
        let initial = Value::Tensor(Tensor::new_2d(holdings.to_vec(), 2, 1).unwrap());
        let buy = Value::Tensor(Tensor::new_2d(vec![0.0625; 2], 2, 1).unwrap());
        let empty = Value::Tensor(Tensor::zeros2(0, 0));
        let mut fields: Fields<'_> = [None; Property::ALL.len()];
        fields[Property::BuyCost as usize] = Some(&buy);
        fields[Property::SellCost as usize] = Some(&empty);
        fields[Property::InitPort as usize] = Some(&initial);
        let costs = costs::Proportional::admit(&fields, 2, &mut work)
            .await
            .unwrap()
            .unwrap();
        let target = ReturnTarget {
            mean: &mean,
            rate: 0.,
            rhs: 0.,
        };
        let mut point = [holdings[0], holdings[1], 0., 0., 0., 0.];
        // The products round to opposite equal numbers in the supplied row.
        // The actual Portfolio proxy uses FMA and sees one full unit instead.
        assert_eq!(holdings[0] * mean[0] + holdings[1] * mean[1], 0.);
        assert_eq!(
            canonical_return(target, &costs, |asset| point[asset], &mut work.cooperation)
                .await
                .unwrap(),
            1.
        );
        // Adjacent risky holdings bracket the target but no representable
        // portfolio on this segment reaches it within the solver tolerance.
        let lower = [holdings[0], holdings[1].next_up()];
        assert!(
            canonical_return(target, &costs, |asset| lower[asset], &mut work.cooperation)
                .await
                .unwrap()
                < 0.
        );
        let layout = TradeLayout::new(2, 2, &work).unwrap();
        assert!(!layout
            .project_target(
                &mut point,
                &costs,
                target,
                &lower,
                1.0e-8,
                &mut work.cooperation,
            )
            .await
            .unwrap());
    });
}

pub(super) async fn solve_maximum(
    problem: lp::Problem,
    trade: Trade<'_, '_>,
    work: &mut Work<'_>,
) -> BuiltinResult<lp::Termination> {
    let (layout, problem) = lower(problem, trade, None, work).await?;
    work.check()?;
    let outcome = lp::solve_projected(
        problem,
        &mut work.cooperation,
        async |point: &mut [f64], cooperation: &mut ScalarCooperation| {
            trade.project(layout, point, cooperation).await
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
    trade: Trade<'_, '_>,
    target: ReturnTarget<'_>,
    minimum_risk: &[f64],
    work: &mut Work<'_>,
) -> BuiltinResult<qp::Termination> {
    let target_row = problem.b_ineq.len();
    let costs = trade.fees.expect("a net target has nonzero cost rates");
    let (layout, problem) = lower(problem, trade, Some(target), work).await?;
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
        Some(target_row),
        &mut work.cooperation,
        async |point: &mut [f64], tolerance: f64, cooperation: &mut ScalarCooperation| {
            if !layout
                .project_target(point, costs, target, minimum_risk, tolerance, cooperation)
                .await?
            {
                return Ok(false);
            }
            if trade.turnover.is_none() {
                return Ok(true);
            }
            if !trade.project(layout, point, cooperation).await? {
                return Ok(false);
            }
            let value = canonical_return(target, costs, |asset| point[asset], cooperation).await?;
            Ok(value.is_finite() && (value - target.rhs).abs() <= tolerance)
        },
    )
    .await?;
    work.check()?;
    Ok(match outcome {
        qp::Termination::Optimal(point) => qp::Termination::Optimal(layout.holdings(point)?),
        other => other,
    })
}

pub(super) async fn solve_variance(
    hessian: CscMatrix<f64>,
    problem: lp::Problem,
    trade: Trade<'_, '_>,
    work: &mut Work<'_>,
) -> BuiltinResult<qp::Termination> {
    let (layout, problem) = lower(problem, trade, None, work).await?;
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
        None,
        &mut work.cooperation,
        async |point: &mut [f64], _, cooperation: &mut ScalarCooperation| {
            trade.project(layout, point, cooperation).await
        },
    )
    .await?;
    work.check()?;
    Ok(match outcome {
        qp::Termination::Optimal(point) => qp::Termination::Optimal(layout.holdings(point)?),
        other => other,
    })
}

pub(super) async fn lower(
    mut problem: lp::Problem,
    trade: Trade<'_, '_>,
    target: Option<ReturnTarget<'_>>,
    work: &mut Work<'_>,
) -> BuiltinResult<(TradeLayout, lp::Problem)> {
    let initial = trade.initial;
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
                    trade.rate(asset, side)
                };
                problem.f.push(coefficient);
                problem.lb.push(0.);
                problem.ub.push(f64::INFINITY);
            }
            work.completed(end - start).await?;
        }
    }
    let original_rows = problem.a_ineq.m;
    let row_count = usize::from(target.is_some()) + usize::from(trade.turnover.is_some());
    problem
        .b_ineq
        .try_reserve_exact(row_count)
        .map_err(|_| reserve(work.runtime))?;
    if let Some(target) = target {
        if target.mean.len() != layout.assets
            || layout.original != layout.assets + usize::from(target.uses_cash())
        {
            return Err(invalid("net target does not match the holding variables"));
        }
        problem.b_ineq.push(-target.rhs);
    }
    if let Some(cap) = trade.turnover {
        problem.b_ineq.push(cap.maximum);
    }
    problem.a_ineq = if row_count > 0 {
        let entries = (if target.is_some() {
            layout.columns
        } else {
            0_usize
        })
        .checked_add(if trade.turnover.is_some() { extra } else { 0 })
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
        extend_rows(
            problem.a_ineq,
            layout,
            row_count,
            entries,
            |column| {
                // -gross + buyCost'buy + sellCost'sell <= -TargetReturn.
                let net = target.map(|target| {
                    let coefficient = if column < layout.assets {
                        -target.mean[column]
                    } else if column < layout.original {
                        -target.rate
                    } else {
                        let order = column - layout.original;
                        trade.rate(order % layout.assets, order / layout.assets)
                    };
                    (original_rows, coefficient)
                });
                // Exact binary64 row: do not double the cap or count cash.
                let turnover = (trade.turnover.is_some() && column >= layout.original)
                    .then(|| (original_rows + usize::from(target.is_some()), 0.5));
                [net, turnover]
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
            let trade = if column < layout.assets {
                Some((original_rows + column, 1.))
            } else if column < layout.original {
                None // risk-free cash is not an asset trade
            } else {
                let order = column - layout.original;
                let sign = if order < layout.assets { -1. } else { 1. };
                Some((original_rows + order % layout.assets, sign))
            };
            [trade, None]
        },
        work,
    )
    .await?;
    Ok((layout, problem))
}

pub(super) async fn extend_zeros(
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

/// Preserve the exact prefix and append new rows in order per column.
async fn extend_rows(
    original: CscMatrix<f64>,
    layout: TradeLayout,
    extra_rows: usize,
    extra_entries: usize,
    entries_for_column: impl Fn(usize) -> [Option<(usize, f64)>; 2],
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
        for (row, coefficient) in entries_for_column(column).into_iter().flatten() {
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
