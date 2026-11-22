//! The existing conic solver proposes a solution. Only the original linear
//! and covariance model can certify the binary64 portfolio we publish.

use super::*;
use crate::builtins::math::optim::common::conic::{
    self, convexity, linear, quadratic_cap::QuadraticCap, solve, terminal,
};
use crate::execution::await_fenced_operation;
use clarabel::{
    algebra::BlockConcatenate,
    solver::{DefaultInfo, NonnegativeConeT, SecondOrderConeT, SupportedConeT, ZeroConeT},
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
    let assets = model.feasible.count;
    let (endpoints, envelope, uncapped_witness) = match endpoints(model, work).await {
        Ok(endpoints) => (endpoints, None, None),
        Err(error)
            if matches!(
                error.identifier(),
                Some("RunMat:Portfolio:UnboundedSet" | "RunMat:Portfolio:UnsupportedCompactness")
            ) =>
        {
            let Some((envelope, uncapped)) = cap_envelope(model, targets, work).await? else {
                return Err(error);
            };
            let (maximum, witness) = match uncapped {
                Uncapped::ImprovingRay => (None, None),
                Uncapped::Feasible { maximum, objective } => (maximum, Some(objective)),
            };
            let endpoints =
                endpoints_with_envelope(model, Some((&envelope, maximum)), work).await?;
            (endpoints, Some(envelope), witness)
        }
        Err(error) => return Err(error),
    };
    let (mut problem, cash, compact) =
        maximum_problem(&model.feasible, model.mean, model.risk_free, work).await?;
    if envelope.is_none() {
        model.feasible.require_compact(compact, work).await?;
    }
    let trade = net::Trade::select(model.trade_costs.as_ref(), model.feasible.turnover);
    let basis = Coordinates {
        assets,
        cash,
        holding_budget: model.feasible.fixed_budget(),
        initial: trade.map(|trade| trade.initial),
        display_initial: model.initial,
        products,
    };
    add_implied_bounds(&mut problem, model, &basis, work).await?;
    if let Some(envelope) = &envelope {
        envelope.restrict(&mut problem, assets, cash, work).await?;
    } else {
        certify_missing_coordinate_bounds(&mut problem, model, &basis, work).await?;
    }
    if let Some(trade) = trade {
        let (_, mut lowered) = net::lower(problem, trade, None, work).await?;
        // Cancelling simultaneous buys and sells preserves the original
        // holding and cap and cannot increase cost after convex-rate admission.
        add_trade_bounds(&mut lowered, &basis, work).await?;
        problem = lowered;
    }
    if envelope.is_some()
        && problem
            .lb
            .iter()
            .chain(&problem.ub)
            .any(|value| !value.is_finite())
    {
        return Err(failure(
            "UnsupportedCompactness",
            "risk-implied trade bounds are not representable",
        ));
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
    let minimum =
        certify_endpoint(&original, &basis, &endpoints.min, model, &endpoints, work).await?;
    let maximum = if let Some(max) = &endpoints.max {
        certify_endpoint(&original, &basis, max, model, &endpoints, work).await?
    } else {
        None
    };
    let count = assets
        .checked_mul(targets.len())
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let mut output = backing(count, work.runtime)?;
    let mut factor = None;
    let mut marked = false;
    for &target in targets {
        work.check()?;
        if target <= 0. {
            // A numerical minimum may report a tiny risk for an exact
            // nullspace point. Decide the zero cap from the original LP.
            match solve_zero(&original, &upper, model, &basis, &endpoints, work).await? {
                Some(weights) => {
                    // Zero cannot exceed the risk of an efficient maximum.
                    // The exact nullspace solve owns this case.
                    marked |= target < 0.;
                    append_weights(&mut output, &weights, work).await?;
                }
                None => {
                    marked = true;
                    let minimum = minimum.as_ref().ok_or_else(publication_failure)?;
                    append_weights(&mut output, &minimum.measured.weights, work).await?;
                }
            }
            continue;
        }
        // Use only exact variance of the binary64 candidate for shortcut
        // selection. A rounded endpoint risk alone can never accept it.
        let proof = QuadraticCap::borrow(&original, &upper, target, &mut work.cooperation)
            .await?
            .ok_or_else(|| {
                failure(
                    "Unverified",
                    "could not admit the original quadratic risk cap",
                )
            })?;
        if let Some(maximum) = &maximum {
            let endpoint = minimum
                .as_ref()
                .filter(|minimum| endpoints.fixed_return && minimum.objective == maximum.objective)
                .unwrap_or(maximum);
            if let Some(order) = proof
                .compare_variance(&endpoint.point, &mut work.cooperation)
                .await?
            {
                if !order.is_gt() && endpoint.measured.risk <= target {
                    // The exact variance proves the cap; only a target
                    // strictly beyond the reported endpoint is a warning.
                    marked |= target > endpoint.measured.risk;
                    append_weights(&mut output, &endpoint.measured.weights, work).await?;
                    continue;
                }
            }
        }
        if let Some(minimum) = &minimum {
            if proof
                .compare_variance(&minimum.point, &mut work.cooperation)
                .await?
                .is_some_and(|order| order.is_gt())
                && prove_below_range(&original, &proof, &minimum.point, work).await?
            {
                // This is an intentional clamp: the requested cap admits
                // no original point. Return the certified feasible minimum.
                marked = true;
                append_weights(&mut output, &minimum.measured.weights, work).await?;
                continue;
            }
        }
        if factor.is_none() {
            factor = Some(proposal_factor(model.covariance, &basis, original.f.len(), work).await?);
        }
        let selected = solve_positive(
            &original,
            &proof,
            factor.as_ref().expect("prepared factor"),
            target,
            model,
            &basis,
            &endpoints,
            work,
        )
        .await?;
        selected.require_below_uncapped(uncapped_witness.as_ref())?;
        append_weights(&mut output, &selected.weights, work).await?;
    }
    work.check()?;
    Ok((output, marked))
}

enum Uncapped {
    ImprovingRay,
    Feasible {
        // Minimization objective on the original model, including trade
        // costs. A witness need not be optimal to prove separation.
        objective: BigRational,
        maximum: Option<Vec<f64>>,
    },
}

/// Establish a finite envelope for every requested cap and the global
/// minimum, not for the uncapped linear model. A rational feasible anchor
/// proves the envelope even when an uncapped maximum cannot be published.
async fn cap_envelope(
    model: &Model<'_>,
    targets: &[f64],
    work: &mut Work<'_>,
) -> BuiltinResult<Option<(RiskHoldingEnvelope, Uncapped)>> {
    let assets = model.feasible.count;
    let risky_upper = covariance_upper(assets, model.covariance, false, work).await?;
    let identity = runmat_builtins::BuiltinCatalogIdentity { name: BY_RISK };
    // A unit squared cap gives the exact per-coordinate squared multiplier
    // for any cap on the same authored positive-definite covariance.
    let Some(coefficient) = convexity::cap_coordinate_square_bound(
        &risky_upper,
        &rational(1.),
        identity,
        &mut work.cooperation,
    )
    .await?
    else {
        return Ok(None);
    };
    let (mut problem, cash, _) =
        maximum_problem(&model.feasible, model.mean, model.risk_free, work).await?;
    let trade = net::Trade::select(model.trade_costs.as_ref(), model.feasible.turnover);
    let basis = Coordinates {
        assets,
        cash,
        holding_budget: model.feasible.fixed_budget(),
        initial: trade.map(|trade| trade.initial),
        display_initial: model.initial,
        products: 1,
    };
    if let Some(trade) = trade {
        (_, problem) = net::lower(problem, trade, None, work).await?;
    }
    let width = problem.f.len();
    let upper = net::extend_zeros(risky_upper, width, width, work).await?;
    let owned = lp::LinearRows::new(problem, identity, &mut work.cooperation).await?;
    let original = owned.view();
    let (anchor, uncapped) = match candidate(&original, work).await? {
        solve::Candidate::CertifiedUnbounded { feasible, .. } => {
            (feasible.into_values(), Uncapped::ImprovingRay)
        }
        solve::Candidate::CertifiedInfeasible => return Err(infeasible()),
        solve::Candidate::Converged { x, z }
            if x.len() == width && x.iter().all(|value| value.is_finite()) =>
        {
            uncapped_anchor(&original, &basis, &x, &z, work).await?
        }
        _ => {
            return Err(failure(
                "Unverified",
                "the uncapped linear model has no certified return or recession result",
            ))
        }
    };
    let cap = QuadraticCap::borrow(&original, &upper, 0., &mut work.cooperation)
        .await?
        .ok_or_else(publication_failure)?;
    let anchor_variance = cap
        .feasible_variance(&anchor, &mut work.cooperation)
        .await?
        .ok_or_else(publication_failure)?;
    let mut largest_target = 0.0_f64;
    for chunk in targets.chunks(Work::CHUNK) {
        for &target in chunk {
            largest_target = largest_target.max(target);
        }
        work.completed(chunk.len()).await?;
    }
    let radius = convexity::outward_radius(
        &anchor_variance,
        largest_target,
        &coefficient,
        identity,
        &mut work.cooperation,
    )
    .await?
    .ok_or_else(|| {
        failure(
            "UnsupportedCompactness",
            "risk-implied holding bounds are not representable",
        )
    })?;
    let one = rational(1.);
    let (lower, upper) = if let Some(budget) = model.feasible.fixed_budget() {
        let cash = &one - rational(budget);
        (cash.clone(), cash)
    } else {
        let spread = rational(radius) * BigRational::from_integer(assets.into());
        (&one - &spread, one + spread)
    };
    work.check()?;
    Ok(Some((
        RiskHoldingEnvelope {
            radius,
            cash: outward(&lower, false).zip(outward(&upper, true)),
        },
        uncapped,
    )))
}

async fn uncapped_anchor(
    original: &conic::Model<'_>,
    basis: &Coordinates<'_>,
    x: &[f64],
    z: &[f64],
    work: &mut Work<'_>,
) -> BuiltinResult<(Vec<BigRational>, Uncapped)> {
    let certificates = linear::LinearCertificates::borrow(original, &mut work.cooperation)
        .await?
        .ok_or_else(publication_failure)?;
    let bound = certificates.lower_bound(z, &mut work.cooperation).await?;
    let (point, objective, maximum) =
        if let Some((holdings, point)) = exact_binary64(original, basis, x, Some(x), work).await? {
            let objective = linear::objective(original, &point, &mut work.cooperation)
                .await?
                .ok_or_else(publication_failure)?;
            let maximum = bound
                .is_some_and(|bound| bound.value() == &objective)
                .then_some(holdings);
            (point, objective, maximum)
        } else {
            let point = terminal::verified_point(original, x, &mut work.cooperation)
                .await?
                .ok_or_else(|| {
                    failure(
                        "Unverified",
                        "the uncapped linear model has no certified feasible anchor",
                    )
                })?
                .into_values();
            let objective = linear::objective(original, &point, &mut work.cooperation)
                .await?
                .ok_or_else(publication_failure)?;
            (point, objective, None)
        };
    Ok((point, Uncapped::Feasible { objective, maximum }))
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

struct EndpointPublication {
    measured: Measured,
    point: Vec<BigRational>,
    objective: BigRational,
}

async fn certify_endpoint(
    original: &conic::Model<'_>,
    basis: &Coordinates<'_>,
    endpoint: &Measured,
    model: &Model<'_>,
    endpoints: &Endpoints,
    work: &mut Work<'_>,
) -> BuiltinResult<Option<EndpointPublication>> {
    let Some((holdings, point)) =
        exact_binary64(original, basis, &endpoint.weights, None, work).await?
    else {
        return Ok(None);
    };
    let checked = Measured::new(holdings, model, endpoints.kind, work).await?;
    if (checked.risk - endpoint.risk).abs() > endpoints.risk_tolerance
        || (checked.net - endpoint.net).abs() > endpoints.return_tolerance
    {
        return Ok(None);
    }
    let Some(objective) = linear::objective(original, &point, &mut work.cooperation).await? else {
        return Ok(None);
    };
    if !verified_public_return(
        model,
        basis,
        &checked.weights,
        &objective,
        endpoints.return_tolerance,
        work,
    )
    .await?
    {
        return Ok(None);
    }
    Ok(Some(EndpointPublication {
        measured: checked,
        point,
        objective,
    }))
}

async fn exact_binary64(
    original: &conic::Model<'_>,
    basis: &Coordinates<'_>,
    proposal: &[f64],
    full: Option<&[f64]>,
    work: &mut Work<'_>,
) -> BuiltinResult<Option<(Vec<f64>, Vec<BigRational>)>> {
    let holdings_first = &proposal[..basis.assets];
    let mut holdings = backing(holdings_first.len(), work.runtime)?;
    append_weights(&mut holdings, holdings_first, work).await?;
    basis.repair_budget(&mut holdings, work).await?;
    if let Some(point) = basis
        .project(&holdings, original.f.len(), true, work)
        .await?
    {
        if terminal::feasible_rational_point(original, &point, &mut work.cooperation).await? {
            return Ok(Some((holdings, point)));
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
                return Ok(None);
            };
            let mut output = backing(projected.len(), work.runtime)?;
            for (index, value) in projected.into_iter().enumerate() {
                let Some(value) = value.to_f64().filter(|value| value.is_finite()) else {
                    return Ok(None);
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
        return Ok(None);
    };
    for (index, value) in recovered.values()[..basis.assets].iter().enumerate() {
        let Some(value) = value.to_f64().filter(|value| value.is_finite()) else {
            return Ok(None);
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
        return Ok(None);
    };
    if !terminal::feasible_rational_point(original, &point, &mut work.cooperation).await? {
        return Ok(None);
    }
    Ok(Some((holdings, point)))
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

fn reobjective<'a>(original: &conic::Model<'a>, objective: &'a [f64]) -> conic::Model<'a> {
    let scale = objective
        .iter()
        .fold(0.0_f64, |scale, value| scale.max(value.abs()));
    conic::Model {
        p: None,
        a: original.a,
        b: original.b,
        f: objective,
        cones: original.cones,
        identity: original.identity,
        objective_scale: if scale == 0. { 1. } else { scale },
    }
}

async fn prove_below_range(
    original: &conic::Model<'_>,
    proof: &QuadraticCap<'_, '_>,
    anchor: &[BigRational],
    work: &mut Work<'_>,
) -> BuiltinResult<bool> {
    let Some(tangent) = proof
        .minimum_variance_tangent(anchor, &mut work.cooperation)
        .await?
    else {
        return Ok(false);
    };
    let zero = zero_cost(original.b.len(), work).await?;
    if tangent.excludes_cap(&zero, &mut work.cooperation).await? {
        return Ok(true);
    }
    drop(zero);
    let mut proposal = backing(tangent.objective().len(), work.runtime)?;
    for chunk in tangent.objective().chunks(Work::CHUNK) {
        for exact in chunk {
            let Some(value) = exact.to_f64().filter(|value| value.is_finite()) else {
                return Ok(false);
            };
            proposal.push(value);
        }
        work.completed(chunk.len()).await?;
    }
    let proposed = reobjective(original, &proposal);
    let solve::Candidate::Converged { z, .. } = candidate(&proposed, work).await? else {
        return Ok(false);
    };
    // The rounded objective is used for a dual proposal only. The original
    // exact tangent decides whether the cap truly has no feasible point.
    tangent.excludes_cap(&z, &mut work.cooperation).await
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

enum FacePrices {
    Untried,
    Unavailable,
    Proposed {
        linear: Vec<f64>,
        quadratic: BigRational,
    },
}

struct CandidatePrices<'a> {
    linear: &'a [f64],
    quadratic: BigRational,
    recovery: FacePrices,
}

/// Reprice the active halfspace in the original linear geometry. The
/// numerical row and its dual are only proposals; no LP solution or rounded
/// covariance coefficient is accepted as an original certificate.
async fn propose_face_prices(
    original: &conic::Model<'_>,
    proof: &QuadraticCap<'_, '_>,
    point: &[BigRational],
    work: &mut Work<'_>,
) -> BuiltinResult<FacePrices> {
    let Some(tangent) = proof
        .minimum_variance_tangent(point, &mut work.cooperation)
        .await?
    else {
        return Ok(FacePrices::Unavailable);
    };
    let Some(rhs) = tangent
        .cap_rhs(&mut work.cooperation)
        .await?
        .to_f64()
        .filter(|rhs| rhs.is_finite())
    else {
        return Ok(FacePrices::Unavailable);
    };
    let objective = tangent.objective();
    let columns = objective.len();
    let pointer_count = columns
        .checked_add(1)
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let mut pointers = backing(pointer_count, work.runtime)?;
    let mut rows = backing(columns, work.runtime)?;
    let mut coefficients = backing(columns, work.runtime)?;
    let mut largest = 0.0_f64;
    pointers.push(0);
    for chunk in objective.chunks(Work::CHUNK) {
        for exact in chunk {
            let Some(value) = exact.to_f64().filter(|value| value.is_finite()) else {
                return Ok(FacePrices::Unavailable);
            };
            if value != 0. {
                largest = largest.max(value.abs());
                rows.push(0);
                coefficients.push(value);
            }
            pointers.push(coefficients.len());
        }
        work.completed(chunk.len()).await?;
    }
    if largest == 0. {
        return Ok(FacePrices::Unavailable);
    }
    let scale = largest.max(rhs.abs());
    for chunk in coefficients.chunks_mut(Work::CHUNK) {
        for value in chunk.iter_mut() {
            *value /= scale;
        }
        work.completed(chunk.len()).await?;
    }
    let supporting_row = CscMatrix::new(1, columns, pointers, rows, coefficients);
    let augmented = Augmented::new(
        original,
        &supporting_row,
        rhs / scale,
        NonnegativeConeT(1),
        work,
    )
    .await?;
    let solve::Candidate::Converged { z: mut dual, .. } =
        candidate(&augmented.view(original), work).await?
    else {
        return Ok(FacePrices::Unavailable);
    };
    let Some(price) = dual.pop().filter(|price| price.is_finite()) else {
        return Ok(FacePrices::Unavailable);
    };
    if dual.len() != original.b.len() {
        return Ok(FacePrices::Unavailable);
    }
    // Pricing a row divided by scale yields scale times its original
    // multiplier. Restore the multiplier in exact arithmetic.
    Ok(FacePrices::Proposed {
        linear: dual,
        quadratic: rational(price.max(0.)) / rational(scale),
    })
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
) -> BuiltinResult<CappedSolution> {
    let augmented =
        Augmented::new(original, factor, target, SecondOrderConeT(factor.m), work).await?;
    let proposed_model = augmented.view(original);
    let (proposed, dual) =
        coordinates_from_proposal(&proposed_model, candidate(&proposed_model, work).await?)?;
    let head = dual[original.b.len()].max(0.);
    let mut prices = CandidatePrices {
        linear: &dual[..original.b.len()],
        quadratic: rational(head) / (rational(2.) * rational(target)),
        recovery: FacePrices::Untried,
    };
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
        if let Some(point) = basis
            .project(&holdings, original.f.len(), true, work)
            .await?
        {
            if let Some(lower_bound) = accepted_positive(
                original,
                proof,
                &mut prices,
                &tolerance,
                target,
                model,
                basis,
                endpoints,
                &holdings,
                &point,
                work,
            )
            .await?
            {
                return Ok(CappedSolution {
                    weights: holdings,
                    lower_bound,
                });
            }
        }
        // Reuse the bounded rational proposals on exact authored rows. A
        // repaired coupled equality is only a candidate; convert back to
        // the actual binary64 output and run all original checks again.
        if matches!(exponent, 53 | 44 | 36 | 28 | 20) {
            let full = (exponent == 53).then_some(proposed.as_slice());
            if let Some((recovered, point)) =
                exact_binary64(original, basis, &holdings, full, work).await?
            {
                if recovered != holdings {
                    if let Some(lower_bound) = accepted_positive(
                        original,
                        proof,
                        &mut prices,
                        &tolerance,
                        target,
                        model,
                        basis,
                        endpoints,
                        &recovered,
                        &point,
                        work,
                    )
                    .await?
                    {
                        return Ok(CappedSolution {
                            weights: recovered,
                            lower_bound,
                        });
                    }
                }
            }
        }
    }
    Err(publication_failure())
}

struct CappedSolution {
    weights: Vec<f64>,
    lower_bound: BigRational,
}

impl CappedSolution {
    fn require_below_uncapped(&self, witness: Option<&BigRational>) -> BuiltinResult<()> {
        // Lower is better in the minimized objective. Only a strict gap
        // proves a capped point cannot reach the original maximum return.
        if witness.is_some_and(|objective| &self.lower_bound <= objective) {
            return Err(failure(
                "Unverified",
                "could not distinguish the requested risk from an uncertified uncapped endpoint",
            ));
        }
        Ok(())
    }
}

async fn accepted_positive(
    original: &conic::Model<'_>,
    proof: &QuadraticCap<'_, '_>,
    prices: &mut CandidatePrices<'_>,
    tolerance: &BigRational,
    target: f64,
    model: &Model<'_>,
    basis: &Coordinates<'_>,
    endpoints: &Endpoints,
    holdings: &[f64],
    point: &[BigRational],
    work: &mut Work<'_>,
) -> BuiltinResult<Option<BigRational>> {
    let Some(mut gap) = proof
        .verify(
            point,
            prices.linear,
            &prices.quadratic,
            &mut work.cooperation,
        )
        .await?
    else {
        return Ok(None);
    };
    if &(&gap.objective - &gap.lower_bound) > tolerance {
        // Price the exact original face once per target, after original
        // primal verification. Keep the same finite solve/iteration owner.
        if matches!(&prices.recovery, FacePrices::Untried) {
            prices.recovery = propose_face_prices(original, proof, point, work).await?;
        }
        let FacePrices::Proposed { linear, quadratic } = &prices.recovery else {
            return Ok(None);
        };
        let Some(repriced) = proof
            .verify(point, linear, quadratic, &mut work.cooperation)
            .await?
        else {
            return Ok(None);
        };
        if &(&repriced.objective - &repriced.lower_bound) > tolerance {
            return Ok(None);
        }
        gap = repriced;
    }
    Ok(
        (evaluation::measure_risk(holdings, model.covariance, endpoints.kind, work).await?
            <= target
            && verified_public_return(
                model,
                basis,
                holdings,
                &gap.objective,
                endpoints.return_tolerance,
                work,
            )
            .await?)
            .then_some(gap.lower_bound),
    )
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
    let Some((candidate, point)) =
        exact_binary64(&model, basis, &proposed, Some(&proposed), work).await?
    else {
        return Err(publication_failure());
    };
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
    work.completed(basis.assets % Work::CHUNK).await?;
    if let Some(turnover) = model.feasible.turnover {
        let cap = rational(turnover.maximum);
        let width = &cap + &cap;
        let mut cash_center = rational(1.);
        for (asset, &initial) in turnover.initial.iter().enumerate() {
            let initial = rational(initial);
            if let Some(bound) = outward(&(&initial - &width), false) {
                problem.lb[asset] = problem.lb[asset].max(bound);
            }
            if let Some(bound) = outward(&(&initial + &width), true) {
                problem.ub[asset] = problem.ub[asset].min(bound);
            }
            if basis.cash {
                cash_center -= initial;
            }
            if asset % Work::CHUNK == Work::CHUNK - 1 {
                work.completed(Work::CHUNK).await?;
            }
        }
        if basis.cash {
            // Cash is residual; the triangle inequality bounds its change
            // by the same total risky trade volume, though it is not traded.
            if let Some(bound) = outward(&(&cash_center - &width), false) {
                problem.lb[basis.assets] = problem.lb[basis.assets].max(bound);
            }
            if let Some(bound) = outward(&(&cash_center + &width), true) {
                problem.ub[basis.assets] = problem.ub[basis.assets].min(bound);
            }
        }
        work.completed(basis.assets % Work::CHUNK).await?;
    }
    Ok(())
}

/// Compactness does not itself supply numeric bounds. When no authored or
/// budget-implied singleton exists, request an exact LP dual lower bound for
/// the coordinate over the original selected holdings/cash geometry.
async fn certify_missing_coordinate_bounds(
    problem: &mut lp::Problem,
    model: &Model<'_>,
    basis: &Coordinates<'_>,
    work: &mut Work<'_>,
) -> BuiltinResult<()> {
    if problem
        .lb
        .iter()
        .chain(&problem.ub)
        .all(|value| value.is_finite())
    {
        return Ok(());
    }
    let (mut probe, cash, _) =
        maximum_problem(&model.feasible, model.mean, model.risk_free, work).await?;
    if cash != basis.cash || probe.f.len() != problem.f.len() {
        return Err(invalid(
            "coordinate proof differs from the selected holdings and cash geometry",
        ));
    }
    add_implied_bounds(&mut probe, model, basis, work).await?;
    if let Some(trade) = net::Trade::select(None, model.feasible.turnover) {
        (_, probe) = net::lower(probe, trade, None, work).await?;
    }
    let owned = lp::LinearRows::new(
        probe,
        runmat_builtins::BuiltinCatalogIdentity { name: BY_RISK },
        &mut work.cooperation,
    )
    .await?;
    let original = owned.view();
    if let Some(enclosure) = original_row_enclosure(&original, work).await? {
        let mut bounded = true;
        for (column, interval) in enclosure.into_iter().take(problem.f.len()).enumerate() {
            if !problem.lb[column].is_finite() {
                if let Some(bound) = interval
                    .lower
                    .as_ref()
                    .and_then(|bound| outward(bound, false))
                {
                    problem.lb[column] = bound;
                }
            }
            if !problem.ub[column].is_finite() {
                if let Some(bound) = interval
                    .upper
                    .as_ref()
                    .and_then(|bound| outward(bound, true))
                {
                    problem.ub[column] = bound;
                }
            }
            bounded &= problem.lb[column].is_finite() && problem.ub[column].is_finite();
            work.completed(1).await?;
        }
        if bounded {
            return Ok(());
        }
    }
    let mut objective = zero_cost(original.f.len(), work).await?;
    for column in 0..problem.f.len() {
        for (bounds, sign) in [(&mut problem.lb, 1.), (&mut problem.ub, -1.)] {
            if bounds[column].is_finite() {
                continue;
            }
            objective[column] = sign;
            let proposal = reobjective(&original, &objective);
            if let solve::Candidate::Converged { z, .. } = candidate(&proposal, work).await? {
                if let Some(certificates) =
                    linear::LinearCertificates::borrow(&proposal, &mut work.cooperation).await?
                {
                    if let Some(outer) = certificates.lower_bound(&z, &mut work.cooperation).await?
                    {
                        let upper = sign < 0.;
                        let exact = if upper {
                            -outer.value()
                        } else {
                            outer.value().clone()
                        };
                        if let Some(bound) = outward(&exact, upper) {
                            bounds[column] = bound;
                        }
                    }
                }
            }
            objective[column] = 0.;
        }
        work.completed(1).await?;
    }
    Ok(())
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
        let result = proposal_eigen(assets, entries, max_iterations, work).await?;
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

async fn proposal_eigen(
    assets: usize,
    entries: Vec<f64>,
    max_iterations: usize,
    work: &mut Work<'_>,
) -> BuiltinResult<SymmetricEigen<f64, nalgebra::Dyn>> {
    work.completed(0).await?;
    let runtime = work.runtime;
    let captured = &work.captured;
    let (_, budget) = work.cooperation.runtime_budget();
    let budget = budget.expect("Portfolio execution owns a CPU budget");
    // The native lane owns the matrix until physical kernel exit. Browser
    // Wasm runs this opaque kernel inline and fences it at entry and exit.
    let result = await_fenced_operation(
        runtime,
        captured.cancellation_token(),
        || {
            captured
                .check(runtime)
                .map_err(|source| allocation(runtime, source))
        },
        async {
            budget
                .run_owned_blocking_in_context(
                    runtime,
                    runtime
                        .service_ports()
                        .blocking_cpu()
                        .map(|service| service.as_ref()),
                    (),
                    move || {
                        SymmetricEigen::try_new(
                            DMatrix::from_vec(assets, assets, entries),
                            f64::EPSILON,
                            max_iterations,
                        )
                    },
                )
                .await
                .map_err(|source| source.into_runtime_error_in_context(Some(runtime)))
        },
    )
    .await?;
    work.completed(0).await?;
    result.ok_or_else(|| {
        failure(
            "Unverified",
            "shared covariance eigensolver did not converge",
        )
    })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn correlated_factor_retires_with_its_original_invocation() {
    use crate::context::RuntimeServicePorts;
    use crate::execution::{
        admit_optional_hostcall_with, ExecutionServiceError, OwnedCpuJob, OwnedCpuSubmission,
        RuntimeBlockingCpuService, RuntimeExecutionService,
    };
    use runmat_execution::{cancellation::CancellationSource, CancellationReason};
    use std::{
        cell::RefCell,
        future::Future,
        rc::Rc,
        task::{Context, Poll},
    };

    #[derive(Default)]
    struct HeldJob(RefCell<Option<OwnedCpuJob>>);

    impl RuntimeBlockingCpuService for HeldJob {
        fn submit(&self, runtime: Option<&RuntimeContext>, job: OwnedCpuJob) -> OwnedCpuSubmission {
            let admitted = admit_optional_hostcall_with(
                runtime,
                ExecutionServiceError::HostAllocation,
                || async { Ok(()) },
            )?;
            assert!(self.0.borrow_mut().replace(job).is_none());
            Ok(admitted)
        }
    }

    for retirement in [None, Some(true), Some(false)] {
        let original = CancellationSource::new();
        let held = Rc::new(HeldJob::default());
        let runtime = RuntimeContext::with_cancellation(
            Rc::new(RuntimeExecutionService::new()),
            original.token(),
        )
        .with_service_ports(RuntimeServicePorts::default().with_blocking_cpu(held.clone()));
        runtime.set_error_namespace("PortfolioFixture");
        let mut work = capture(&runtime, BY_RISK).unwrap();
        let coordinates = Coordinates {
            assets: 2,
            cash: false,
            holding_budget: None,
            initial: None,
            display_initial: None,
            products: 1,
        };
        let mut pending = Box::pin(proposal_factor(
            &[1., -1., -1., 1.],
            &coordinates,
            2,
            &mut work,
        ));
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(pending.as_mut().poll(&mut cx).is_pending());
        let job = held.0.borrow_mut().take().expect("selected kernel job");
        let replacement = CancellationSource::new();
        match retirement {
            None => {
                job.run();
                let Poll::Ready(Ok(factor)) = pending.as_mut().poll(&mut cx) else {
                    panic!("the selected job must deliver its factor");
                };
                assert_eq!((factor.m, factor.n), (3, 2));
                for col in factor.colptr.windows(2) {
                    let norm_squared = factor.nzval[col[0]..col[1]]
                        .iter()
                        .map(|value| value * value)
                        .sum::<f64>();
                    assert!((norm_squared - 1.).abs() <= 1e-12);
                }
            }
            Some(true) => {
                original.cancel(CancellationReason::User);
                let Poll::Ready(Err(error)) = pending.as_mut().poll(&mut cx) else {
                    panic!("the continuation must retire without waiting for the kernel");
                };
                assert_eq!(error.identifier(), Some("PortfolioFixture:Cancelled"));
                drop(pending);
                job.run();
            }
            Some(false) => {
                // An unchanged, uncancelled old token cannot publish a real
                // completion once the live invocation has been replaced.
                runtime.replace_cancellation_token(replacement.token());
                job.run();
                let Poll::Ready(Err(error)) = pending.as_mut().poll(&mut cx) else {
                    panic!("the replaced invocation must discard the ready factor");
                };
                assert_eq!(
                    error.identifier(),
                    Some("RunMat:parallel:InfrastructureFailure")
                );
            }
        }
    }
}
