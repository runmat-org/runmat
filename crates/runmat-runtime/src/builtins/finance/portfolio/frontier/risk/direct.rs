//! The existing conic solver proposes a solution. Only the original linear
//! and covariance model can certify the binary64 portfolio we publish.

use super::*;
use crate::builtins::math::optim::common::conic::{
    self, linear, quadratic_cap::QuadraticCap, solve, terminal,
};
use clarabel::{
    algebra::BlockConcatenate,
    solver::{DefaultInfo, SecondOrderConeT, SupportedConeT, ZeroConeT},
};
use nalgebra::{DMatrix, SymmetricEigen};
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};

pub(super) async fn sample(
    model: &mut Model<'_>,
    targets: &[f64],
    products: usize,
    work: &mut Work<'_>,
) -> BuiltinResult<(Vec<f64>, bool)> {
    let endpoints = endpoints(model, work).await?;
    let assets = model.feasible.count;
    let (mut problem, cash, compact) =
        maximum_problem(&model.feasible, model.mean, model.risk_free, work).await?;
    model.feasible.require_compact(compact, work).await?;
    let basis = Coordinates {
        assets,
        cash,
        holding_budget: model.feasible.fixed_budget(),
        initial: model.trade_costs.as_ref().map(costs::Proportional::initial),
        display_initial: model.initial,
        products,
    };
    add_implied_bounds(&mut problem, model, &basis, work).await?;
    if let Some(costs) = &model.trade_costs {
        let (_, mut lowered) = net::lower(problem, costs, None, work).await?;
        // Cancelling simultaneous buys and sells preserves the original
        // holding and cap and cannot increase cost after convex-rate admission.
        add_trade_bounds(&mut lowered, &basis, work).await?;
        problem = lowered;
    }
    let upper = covariance_upper(assets, model.covariance, cash, work).await?;
    let upper = net::extend_zeros(upper, problem.f.len(), problem.f.len(), work).await?;
    let owned = lp::LinearRows::new(
        problem,
        runmat_builtins::BuiltinCatalogIdentity { name: BY_RISK },
        &mut work.cooperation,
    )
    .await?;
    let original = owned.view();
    let count = assets
        .checked_mul(targets.len())
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let mut output = backing(count, work.runtime)?;
    let mut factor = None;
    let mut marked = false;
    for &target in targets {
        work.check()?;
        let selected = if target <= 0. {
            // A numerical minimum may report a tiny risk for an exact
            // nullspace point. Decide the zero cap from the original LP.
            match solve_zero(&original, &upper, model, &basis, &endpoints, work).await? {
                Some(weights) => {
                    marked |= target < 0.;
                    weights
                }
                None => {
                    marked = true;
                    certify_endpoint(&original, &basis, &endpoints.min, model, &endpoints, work)
                        .await?
                }
            }
        } else if target <= endpoints.min.risk || endpoints.fixed_return {
            marked |= target < endpoints.min.risk || target > endpoints.max.risk;
            certify_endpoint(&original, &basis, &endpoints.min, model, &endpoints, work).await?
        } else if target >= endpoints.max.risk {
            marked |= target > endpoints.max.risk;
            certify_endpoint(&original, &basis, &endpoints.max, model, &endpoints, work).await?
        } else {
            // Validate the original PSD cap before producing a factor. The
            // factor supplies candidate coordinates only, not risk authority.
            let proof = QuadraticCap::borrow(&original, &upper, target, &mut work.cooperation)
                .await?
                .ok_or_else(|| {
                    failure(
                        "Unverified",
                        "could not admit the original quadratic risk cap",
                    )
                })?;
            if factor.is_none() {
                factor =
                    Some(proposal_factor(model.covariance, &basis, original.f.len(), work).await?);
            }
            solve_positive(
                &original,
                &proof,
                factor.as_ref().expect("prepared factor"),
                target,
                model,
                &basis,
                &endpoints,
                work,
            )
            .await?
        };
        append_weights(&mut output, &selected, work).await?;
    }
    work.check()?;
    Ok((output, marked))
}

struct Coordinates<'a> {
    assets: usize,
    cash: bool,
    holding_budget: Option<f64>,
    initial: Option<&'a [f64]>,
    display_initial: Option<&'a [f64]>,
    products: usize,
}

impl Coordinates<'_> {
    fn holding_width(&self) -> usize {
        self.assets + usize::from(self.cash)
    }

    async fn project(
        &self,
        holdings: &[f64],
        width: usize,
        check_trades: bool,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Option<Vec<BigRational>>> {
        if holdings.len() != self.assets {
            return Ok(None);
        }
        let mut coordinates = backing(width, work.runtime)?;
        let mut sum = BigRational::zero();
        for chunk in holdings.chunks(Work::CHUNK) {
            for &weight in chunk {
                let Some(exact) = BigRational::from_float(weight) else {
                    return Ok(None);
                };
                if self.cash {
                    sum += &exact;
                }
                coordinates.push(exact);
            }
            work.completed(chunk.len()).await?;
        }
        if self.cash {
            coordinates.push(rational(1.) - sum);
        }
        // Without cost variables the public buy/sell outputs still refer
        // to the retained initial holdings. Check the same authored basis.
        if check_trades && self.initial.is_none() && self.products > 1 {
            if let Some(initial) = self.display_initial {
                for (asset, &start) in initial.iter().enumerate() {
                    let exact = &coordinates[asset] - rational(start);
                    let delta = holdings[asset] - start;
                    if !emitted_trades_are_exact(&exact, delta, self.products) {
                        return Ok(None);
                    }
                    if asset % Work::CHUNK == Work::CHUNK - 1 {
                        work.completed(Work::CHUNK).await?;
                    }
                }
            }
        }
        if let Some(initial) = self.initial {
            for side in 0..2 {
                for asset in 0..self.assets {
                    let delta = &coordinates[asset] - rational(initial[asset]);
                    let exact = (if side == 0 { delta } else { -delta }).max(BigRational::zero());
                    if check_trades && self.products >= side + 2 {
                        let delta = holdings[asset] - initial[asset];
                        let emitted = (if side == 0 { delta } else { -delta }).max(0.);
                        if BigRational::from_float(emitted).as_ref() != Some(&exact) {
                            return Ok(None);
                        }
                    }
                    coordinates.push(exact);
                    if asset % Work::CHUNK == Work::CHUNK - 1 {
                        work.completed(Work::CHUNK).await?;
                    }
                }
                work.completed(self.assets % Work::CHUNK).await?;
            }
        }
        Ok((coordinates.len() == width).then_some(coordinates))
    }

    /// Keep the original float weights or repair a single budget remainder
    /// with an exactly representable float. Arbitrary linear equalities
    /// are still checked in the original rows, never treated as satisfied.
    async fn repair_budget(&self, holdings: &mut [f64], work: &mut Work<'_>) -> BuiltinResult<()> {
        let Some(total) = self.holding_budget else {
            return Ok(());
        };
        let mut residual = rational(total);
        for chunk in holdings.chunks(Work::CHUNK) {
            for &value in chunk {
                let Some(value) = BigRational::from_float(value) else {
                    return Ok(());
                };
                residual -= value;
            }
            work.completed(chunk.len()).await?;
        }
        if residual.is_zero() {
            return Ok(());
        }
        let mut best = None::<(usize, f64)>;
        for (index, &value) in holdings.iter().enumerate() {
            let exact = rational(value) + &residual;
            if let Some(finite) = exact.to_f64() {
                if BigRational::from_float(finite).as_ref() == Some(&exact)
                    && best.is_none_or(|(prior, _)| value.abs() < holdings[prior].abs())
                {
                    best = Some((index, finite));
                }
            }
            if index % Work::CHUNK == Work::CHUNK - 1 {
                work.completed(Work::CHUNK).await?;
            }
        }
        if let Some((index, value)) = best {
            holdings[index] = value;
        }
        Ok(())
    }
}

fn emitted_trades_are_exact(exact: &BigRational, emitted: f64, products: usize) -> bool {
    (products < 2
        || BigRational::from_float(emitted.max(0.)).as_ref()
            == Some(&exact.clone().max(BigRational::zero())))
        && (products < 3
            || BigRational::from_float((-emitted).max(0.)).as_ref()
                == Some(&(-exact).max(BigRational::zero())))
}

fn rational(number: f64) -> BigRational {
    BigRational::from_float(number).expect("admitted finite original coordinates")
}

async fn certify_endpoint(
    original: &conic::Model<'_>,
    basis: &Coordinates<'_>,
    endpoint: &Measured,
    model: &Model<'_>,
    endpoints: &Endpoints,
    work: &mut Work<'_>,
) -> BuiltinResult<Vec<f64>> {
    let (holdings, _) = exact_binary64(original, basis, &endpoint.weights, None, work).await?;
    let checked = Measured::new(holdings, model, endpoints.kind, work).await?;
    if (checked.risk - endpoint.risk).abs() > endpoints.risk_tolerance
        || (checked.net - endpoint.net).abs() > endpoints.return_tolerance
    {
        return Err(publication_failure());
    }
    Ok(checked.weights)
}

async fn exact_binary64(
    original: &conic::Model<'_>,
    basis: &Coordinates<'_>,
    proposal: &[f64],
    full: Option<&[f64]>,
    work: &mut Work<'_>,
) -> BuiltinResult<(Vec<f64>, Vec<BigRational>)> {
    let holdings_first = &proposal[..basis.assets];
    let mut holdings = backing(holdings_first.len(), work.runtime)?;
    append_weights(&mut holdings, holdings_first, work).await?;
    basis.repair_budget(&mut holdings, work).await?;
    if let Some(point) = basis
        .project(&holdings, original.f.len(), true, work)
        .await?
    {
        if terminal::feasible_rational_point(original, &point, &mut work.cooperation).await? {
            return Ok((holdings, point));
        }
    }
    // Recover simple original relations using the same rational proposal
    // boundary as the LP. Its point is not the authorized output: the final
    // reconstructed binary64 weights and directional trades are checked again.
    let incomplete;
    let full = match full {
        Some(full) => full,
        None => {
            let Some(projected) = basis
                .project(&holdings, original.f.len(), false, work)
                .await?
            else {
                return Err(publication_failure());
            };
            let mut output = backing(projected.len(), work.runtime)?;
            for (index, value) in projected.into_iter().enumerate() {
                let Some(value) = value.to_f64().filter(|value| value.is_finite()) else {
                    return Err(publication_failure());
                };
                output.push(value);
                if index % Work::CHUNK == Work::CHUNK - 1 {
                    work.completed(Work::CHUNK).await?;
                }
            }
            incomplete = output;
            &incomplete
        }
    };
    let Some(recovered) = terminal::verified_point(original, full, &mut work.cooperation).await?
    else {
        return Err(publication_failure());
    };
    for (index, value) in recovered.values()[..basis.assets].iter().enumerate() {
        let Some(value) = value.to_f64().filter(|value| value.is_finite()) else {
            return Err(publication_failure());
        };
        holdings[index] = value;
        if index % Work::CHUNK == Work::CHUNK - 1 {
            work.completed(Work::CHUNK).await?;
        }
    }
    basis.repair_budget(&mut holdings, work).await?;
    let Some(point) = basis
        .project(&holdings, original.f.len(), true, work)
        .await?
    else {
        return Err(publication_failure());
    };
    if !terminal::feasible_rational_point(original, &point, &mut work.cooperation).await? {
        return Err(publication_failure());
    }
    Ok((holdings, point))
}

fn publication_failure() -> RuntimeError {
    failure(
        "Unverified",
        "could not certify original direct-risk binary64 holdings and trades",
    )
}

type Proposal = (Vec<f64>, Vec<f64>);

struct Controls(u32);
impl solve::IterationControl for Controls {
    fn accuracy(&self) -> f64 {
        1e-9
    }
    fn remaining(&self) -> u32 {
        200 - self.0
    }
    fn record(
        &mut self,
        previous: &mut u32,
        info: &DefaultInfo<f64>,
        _: f64,
        _: Option<&RuntimeContext>,
    ) -> BuiltinResult<()> {
        let Some(delta) = info
            .iterations
            .checked_sub(*previous)
            .filter(|&value| value <= self.remaining())
        else {
            return Err(failure(
                "Unverified",
                "conic proposal exceeded its original iteration budget",
            ));
        };
        self.0 += delta;
        *previous = info.iterations;
        Ok(())
    }
}

async fn candidate(
    model: &conic::Model<'_>,
    work: &mut Work<'_>,
) -> BuiltinResult<solve::Candidate> {
    let seed = zero_cost(model.f.len(), work).await?;
    let result = solve::candidate(model, &seed, &mut Controls(0), &mut work.cooperation).await?;
    work.check()?;
    Ok(result)
}

fn coordinates_from_proposal(
    model: &conic::Model<'_>,
    result: solve::Candidate,
) -> BuiltinResult<Proposal> {
    match result {
        solve::Candidate::Converged { x, z }
            if x.len() == model.f.len()
                && z.len() == model.b.len()
                && x.iter().chain(&z).all(|number| number.is_finite()) =>
        {
            Ok((x, z))
        }
        // Even a transformed problem's infeasibility is only a proposal.
        _ => Err(failure(
            "Unverified",
            "conic solver did not propose a direct-risk candidate",
        )),
    }
}

struct Augmented {
    a: CscMatrix<f64>,
    b: Vec<f64>,
    cones: Vec<SupportedConeT<f64>>,
}

impl Augmented {
    async fn new(
        original: &conic::Model<'_>,
        added: &CscMatrix<f64>,
        head: f64,
        cone: SupportedConeT<f64>,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Self> {
        let rows = original
            .a
            .m
            .checked_add(added.m)
            .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
        original
            .a
            .nzval
            .len()
            .checked_add(added.nzval.len())
            .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
        work.check()?;
        let a = CscMatrix::vcat(original.a, added)
            .map_err(|_| invalid("invalid direct risk cone dimensions"))?;
        let mut b = backing(rows, work.runtime)?;
        append_weights(&mut b, original.b, work).await?;
        let end = b.len();
        for start in (end..rows).step_by(Work::CHUNK) {
            let next = rows.min(start.saturating_add(Work::CHUNK));
            b.resize(next, 0.);
            work.completed(next - start).await?;
        }
        b[end] = head;
        let mut cones = original.cones.to_vec();
        cones.push(cone);
        Ok(Self { a, b, cones })
    }

    fn view<'a>(&'a self, original: &'a conic::Model<'a>) -> conic::Model<'a> {
        conic::Model {
            p: None,
            a: &self.a,
            b: &self.b,
            f: original.f,
            cones: &self.cones,
            identity: original.identity,
            objective_scale: original.objective_scale,
        }
    }
}

async fn solve_positive(
    original: &conic::Model<'_>,
    proof: &QuadraticCap<'_, '_>,
    factor: &CscMatrix<f64>,
    target: f64,
    model: &Model<'_>,
    basis: &Coordinates<'_>,
    endpoints: &Endpoints,
    work: &mut Work<'_>,
) -> BuiltinResult<Vec<f64>> {
    let augmented =
        Augmented::new(original, factor, target, SecondOrderConeT(factor.m), work).await?;
    let proposed_model = augmented.view(original);
    let (proposed, dual) =
        coordinates_from_proposal(&proposed_model, candidate(&proposed_model, work).await?)?;
    let head = dual[original.b.len()].max(0.);
    let multiplier = rational(head) / (rational(2.) * rational(target));
    let dual = &dual[..original.b.len()];
    let tolerance = rational(endpoints.return_tolerance);
    let mut holdings = backing(basis.assets, work.runtime)?;
    // Feasible binary64 proposals can lie a few ulps inside an active cap.
    // Try the exact returned holdings, then small inward convex steps from
    // the certified minimum. No step is accepted without original proof.
    for exponent in (16..=53).rev() {
        holdings.clear();
        let inward = if exponent == 53 {
            0.
        } else {
            2_f64.powi(-exponent)
        };
        for (column, chunk) in proposed[..basis.assets].chunks(Work::CHUNK).enumerate() {
            for (index, &value) in chunk.iter().enumerate() {
                let anchor = endpoints.min.weights[column * Work::CHUNK + index];
                holdings.push((1. - inward).mul_add(value, inward * anchor));
            }
            work.completed(chunk.len()).await?;
        }
        basis.repair_budget(&mut holdings, work).await?;
        let Some(point) = basis
            .project(&holdings, original.f.len(), true, work)
            .await?
        else {
            continue;
        };
        if let Some(gap) = proof
            .verify(&point, dual, &multiplier, &mut work.cooperation)
            .await?
        {
            if &gap.objective - gap.lower_bound <= tolerance
                && evaluation::measure_risk(&holdings, model.covariance, endpoints.kind, work)
                    .await?
                    <= target
                && verified_public_return(
                    model,
                    &basis,
                    &holdings,
                    &gap.objective,
                    endpoints.return_tolerance,
                    work,
                )
                .await?
            {
                return Ok(holdings);
            }
        }
    }
    Err(publication_failure())
}

async fn solve_zero(
    original: &conic::Model<'_>,
    upper: &CscMatrix<f64>,
    portfolio: &Model<'_>,
    basis: &Coordinates<'_>,
    endpoints: &Endpoints,
    work: &mut Work<'_>,
) -> BuiltinResult<Option<Vec<f64>>> {
    let proof = QuadraticCap::borrow(original, upper, 0., &mut work.cooperation)
        .await?
        .ok_or_else(|| failure("Unverified", "could not admit zero original risk"))?;
    let equality = symmetric_rows(upper, work).await?;
    let augmented = Augmented::new(original, &equality, 0., ZeroConeT(equality.m), work).await?;
    let model = augmented.view(original);
    let result = candidate(&model, work).await?;
    if matches!(&result, solve::Candidate::CertifiedInfeasible) {
        // Hx=0 is exact for PSD H and these rows were never factored.
        return Ok(None);
    }
    let (proposed, dual) = coordinates_from_proposal(&model, result)?;
    let (candidate, point) =
        exact_binary64(&model, basis, &proposed, Some(&proposed), work).await?;
    if !proof.satisfies_cap(&point, &mut work.cooperation).await? {
        return Err(publication_failure());
    }
    let Some(linear) = linear::LinearCertificates::borrow(&model, &mut work.cooperation).await?
    else {
        return Err(publication_failure());
    };
    let Some(bound) = linear.lower_bound(&dual, &mut work.cooperation).await? else {
        return Err(publication_failure());
    };
    let Some(objective) = linear::objective(&model, &point, &mut work.cooperation).await? else {
        return Err(publication_failure());
    };
    if &objective < bound.value()
        || &objective - bound.value() > rational(endpoints.return_tolerance)
        || evaluation::measure_risk(&candidate, portfolio.covariance, endpoints.kind, work).await?
            != 0.
        || !verified_public_return(
            portfolio,
            basis,
            &candidate,
            &objective,
            endpoints.return_tolerance,
            work,
        )
        .await?
    {
        return Err(publication_failure());
    }
    Ok(Some(candidate))
}

async fn verified_public_return(
    model: &Model<'_>,
    basis: &Coordinates<'_>,
    holdings: &[f64],
    exact_objective: &BigRational,
    tolerance: f64,
    work: &mut Work<'_>,
) -> BuiltinResult<bool> {
    let mut net = -exact_objective;
    if !basis.cash && model.risk_free != 0. {
        let Some(budget) = basis.holding_budget else {
            return Ok(false);
        };
        net += rational(model.risk_free) * (rational(1.) - rational(budget));
    }
    let Some(net) = net.to_f64().filter(|value| value.is_finite()) else {
        return Ok(false);
    };
    let measured = model.measured_return(holdings, None, work).await?;
    Ok((net - measured).abs() <= tolerance)
}

async fn add_implied_bounds(
    problem: &mut lp::Problem,
    model: &Model<'_>,
    basis: &Coordinates<'_>,
    work: &mut Work<'_>,
) -> BuiltinResult<()> {
    let total_lower = model.feasible.lower_budget.map(rational);
    let total_upper = model.feasible.upper_budget.map(rational);
    let all_lower = finite_sum(&problem.lb[..basis.assets], work).await?;
    let all_upper = finite_sum(&problem.ub[..basis.assets], work).await?;
    for asset in 0..basis.assets {
        if let Some((lower, total)) = all_upper.as_ref().zip(total_lower.as_ref()) {
            let exact = total - lower + rational(problem.ub[asset]);
            if let Some(value) = outward(&exact, false) {
                problem.lb[asset] = problem.lb[asset].max(value);
            }
        }
        if let Some((lower, total)) = all_lower.as_ref().zip(total_upper.as_ref()) {
            // The lower bounds may already have been tightened above.
            // Use an immutable original selected lower coordinate here.
            let original_lower = model.feasible.lower.expect("all lower bounds supplied")[asset];
            let exact = total - lower + rational(original_lower);
            if let Some(value) = outward(&exact, true) {
                problem.ub[asset] = problem.ub[asset].min(value);
            }
        }
        if asset % Work::CHUNK == Work::CHUNK - 1 {
            work.completed(Work::CHUNK).await?;
        }
    }
    if basis.cash {
        if let Some(value) = total_upper.and_then(|total| outward(&(rational(1.) - total), false)) {
            problem.lb[basis.assets] = value;
        }
        if let Some(value) = total_lower.and_then(|total| outward(&(rational(1.) - total), true)) {
            problem.ub[basis.assets] = value;
        }
    }
    work.completed(basis.assets % Work::CHUNK).await
}

async fn add_trade_bounds(
    problem: &mut lp::Problem,
    basis: &Coordinates<'_>,
    work: &mut Work<'_>,
) -> BuiltinResult<()> {
    let Some(initial) = basis.initial else {
        return Err(invalid("missing original trade basis"));
    };
    let original = basis.holding_width();
    for (column, &initial) in initial.iter().enumerate() {
        let initial = rational(initial);
        if problem.ub[column].is_finite() {
            let max_buy = (rational(problem.ub[column]) - &initial).max(BigRational::zero());
            if let Some(upper) = outward(&max_buy, true) {
                problem.ub[original + column] = upper;
            }
        }
        if problem.lb[column].is_finite() {
            let max_sell = (&initial - rational(problem.lb[column])).max(BigRational::zero());
            if let Some(upper) = outward(&max_sell, true) {
                problem.ub[original + basis.assets + column] = upper;
            }
        }
        if column % Work::CHUNK == Work::CHUNK - 1 {
            work.completed(Work::CHUNK).await?;
        }
    }
    work.completed(basis.assets % Work::CHUNK).await
}

async fn finite_sum(values: &[f64], work: &mut Work<'_>) -> BuiltinResult<Option<BigRational>> {
    let mut sum = BigRational::zero();
    for chunk in values.chunks(Work::CHUNK) {
        for &value in chunk {
            let Some(value) = BigRational::from_float(value) else {
                return Ok(None);
            };
            sum += value;
        }
        work.completed(chunk.len()).await?;
    }
    Ok(Some(sum))
}

/// Derived singleton rows are optional exact implications. Round outward
/// so binary64 coefficient storage can never exclude a legal point.
fn outward(exact: &BigRational, upper: bool) -> Option<f64> {
    let nearest = exact.to_f64()?;
    let value = BigRational::from_float(nearest)?;
    let result = if upper && &value < exact {
        nearest.next_up()
    } else if !upper && &value > exact {
        nearest.next_down()
    } else {
        nearest
    };
    result.is_finite().then_some(result)
}

/// Form the full exact Hx=0 rows from the original upper CSC, including
/// zero covariance coordinates for cash and trades. No numerical factor.
async fn symmetric_rows(
    upper: &CscMatrix<f64>,
    work: &mut Work<'_>,
) -> BuiltinResult<CscMatrix<f64>> {
    let mut columns = backing::<Vec<(usize, f64)>>(upper.n, work.runtime)?;
    for column in 0..upper.n {
        columns.push(Vec::new());
        if column % Work::CHUNK == Work::CHUNK - 1 {
            work.completed(Work::CHUNK).await?;
        }
    }
    for column in 0..upper.n {
        for entry in upper.colptr[column]..upper.colptr[column + 1] {
            let row = upper.rowval[entry];
            let value = upper.nzval[entry];
            columns[column]
                .try_reserve(1)
                .map_err(|_| reserve(work.runtime))?;
            columns[column].push((row, value));
            if row != column {
                columns[row]
                    .try_reserve(1)
                    .map_err(|_| reserve(work.runtime))?;
                columns[row].push((column, value));
            }
            if entry % Work::CHUNK == Work::CHUNK - 1 {
                work.completed(Work::CHUNK).await?;
            }
        }
        work.completed(1).await?;
    }
    let count = upper
        .nzval
        .len()
        .checked_mul(2)
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let mut pointers = backing(upper.colptr.len(), work.runtime)?;
    let mut indices = backing(count, work.runtime)?;
    let mut values = backing(count, work.runtime)?;
    pointers.push(0);
    for column in columns {
        for (index, (row, value)) in column.into_iter().enumerate() {
            indices.push(row);
            values.push(value);
            if index % Work::CHUNK == Work::CHUNK - 1 {
                work.completed(Work::CHUNK).await?;
            }
        }
        pointers.push(values.len());
        work.completed(1).await?;
    }
    Ok(CscMatrix::new(upper.n, upper.n, pointers, indices, values))
}

/// The factor is only a proposal: authentic PSD and risk checks use H.
/// A zeroed numerical eigenvalue never changes the acceptance geometry.
async fn proposal_factor(
    covariance: &[f64],
    basis: &Coordinates<'_>,
    width: usize,
    work: &mut Work<'_>,
) -> BuiltinResult<CscMatrix<f64>> {
    let assets = basis.assets;
    let rows = assets
        .checked_add(1)
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let pointers = width
        .checked_add(1)
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let diagonal = moments::diagonal_covariance(covariance, assets, work).await?;
    let eig = if diagonal {
        None
    } else {
        let mut scale = 0.0_f64;
        for chunk in covariance.chunks(Work::CHUNK) {
            for &value in chunk {
                scale = scale.max(value.abs());
            }
            work.completed(chunk.len()).await?;
        }
        if !scale.is_finite() || scale <= 0. {
            return Err(publication_failure());
        }
        let mut entries = backing(covariance.len(), work.runtime)?;
        for chunk in covariance.chunks(Work::CHUNK) {
            entries.extend(chunk.iter().map(|value| *value / scale));
            work.completed(chunk.len()).await?;
        }
        let max_iterations = assets
            .checked_mul(128)
            .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
        work.check()?;
        let result = SymmetricEigen::try_new(
            DMatrix::from_vec(assets, assets, entries),
            f64::EPSILON,
            max_iterations,
        )
        .ok_or_else(|| {
            failure(
                "Unverified",
                "shared covariance eigensolver did not converge",
            )
        })?;
        work.completed(0).await?;
        Some((result, scale.sqrt()))
    };
    let count = if diagonal { assets } else { covariance.len() };
    let mut ptr = backing(pointers, work.runtime)?;
    let mut indices = backing(count, work.runtime)?;
    let mut coefficients = backing(count, work.runtime)?;
    ptr.push(0);
    for column in 0..width {
        if column < assets {
            if let Some((eigen, scale)) = &eig {
                for row in 0..assets {
                    let value = -eigen.eigenvectors[(column, row)]
                        * eigen.eigenvalues[row].max(0.).sqrt()
                        * scale;
                    if !value.is_finite() {
                        return Err(publication_failure());
                    }
                    if value != 0. {
                        indices.push(row + 1);
                        coefficients.push(value);
                    }
                    if row % Work::CHUNK == Work::CHUNK - 1 {
                        work.completed(Work::CHUNK).await?;
                    }
                }
                work.completed(assets % Work::CHUNK).await?;
            } else {
                let value = -covariance[column * rows].sqrt();
                if !value.is_finite() {
                    return Err(publication_failure());
                }
                if value != 0. {
                    indices.push(column + 1);
                    coefficients.push(value);
                }
            }
        }
        ptr.push(coefficients.len());
        work.completed(1).await?;
    }
    Ok(CscMatrix::new(rows, width, ptr, indices, coefficients))
}
