//! Verify a feasible point and a lower objective bound for a linear program
//! with one additional PSD quadratic cap. A numerical backend supplies only
//! point and multiplier proposals; no factor of the quadratic is trusted.
//!
//! For an anchor p, PSD gives `2(Hp)'x - p'Hp - r² <= x'Hx - r²`.
//! Every cap-feasible x therefore satisfies the tangent inequality. Adding
//! any nonnegative multiple of its left side to the objective gives a lower
//! bound after minimization over the original linear model. The existing
//! exact linear certificate proves that bound on the same rows, and the
//! original feasible point gives the upper bound. Neither proof uses H⁻¹.
//!
//! A solver adapter still needs to recover an original feasible primal
//! proposal, convert its cone multiplier, and verify the published binary64
//! weights after exact cash/trade projection. For r=0, Hx=0 is an equivalent
//! exact linear constraint; a finite scalar cap multiplier need not exist.

use super::super::{model_policy::Policy, proof_rational::Rational, ScalarCooperation};
use super::{convexity, linear, matrix::validate_csc, terminal, Model};
use crate::context::host_allocation::{host_allocation_runtime_error, CapturedHostAllocation};
use crate::BuiltinResult;
use clarabel::algebra::CscMatrix;
use num_rational::BigRational;

const INVALID: runmat_builtins::BuiltinErrorDescriptor = runmat_builtins::BuiltinErrorDescriptor {
    code: "InvalidQuadraticCap",
    identifier: Some("RunMat:Optimization:InvalidQuadraticCap"),
    when: "the original quadratic constraint proof inputs disagree",
    message: "invalid original quadratic constraint proof input",
};

pub(crate) struct QuadraticCap<'model, 'data> {
    model: &'model Model<'data>,
    linear: linear::LinearCertificates<'model, 'data>,
    upper: &'model CscMatrix<f64>,
    squared_limit: Rational,
    policy: Policy,
    owner: Option<CapturedHostAllocation>,
}

pub(crate) struct CertifiedGap {
    pub objective: BigRational,
    pub lower_bound: BigRational,
}

/// Supporting plane to the variance on the original linear feasible set.
/// Holds its original PSD, limit and row owner until dual certification.
pub(crate) struct VarianceTangent<'cap, 'model, 'data> {
    cap: &'cap QuadraticCap<'model, 'data>,
    objective: Vec<BigRational>,
    variance: Rational,
}

impl VarianceTangent<'_, '_, '_> {
    pub(crate) fn objective(&self) -> &[BigRational] {
        &self.objective
    }

    /// The supporting halfspace of the original cap is
    /// `objective()' * x <= variance_at_anchor + squared_limit`.
    pub(crate) async fn cap_rhs(&self, work: &mut ScalarCooperation) -> BuiltinResult<BigRational> {
        self.cap.check(work)?;
        work.pin_allocation_epoch()?;
        work.completed(0).await?;
        let policy = self.cap.policy;
        let rhs = self.cap_threshold(work).await?.export(policy, work).await?;
        self.cap.check(work)?;
        Ok(rhs)
    }

    async fn cap_threshold(&self, work: &mut ScalarCooperation) -> BuiltinResult<Rational> {
        self.variance
            .add(&self.cap.squared_limit, self.cap.policy, work)
            .await
    }

    pub(crate) async fn excludes_cap(
        &self,
        dual: &[f64],
        work: &mut ScalarCooperation,
    ) -> BuiltinResult<bool> {
        self.cap.check(work)?;
        work.pin_allocation_epoch()?;
        work.completed(0).await?;
        let policy = self.cap.policy;
        let Some(bound) = self
            .cap
            .linear
            .lower_bound_for_exact_cost(dual, &self.objective, work)
            .await?
        else {
            return Ok(false);
        };
        let Some(bound) = Rational::import(bound.value(), policy, work).await? else {
            return Ok(false);
        };
        let threshold = self.cap_threshold(work).await?;
        let excludes = bound.compare(&threshold, policy, work).await?.is_gt();
        self.cap.check(work)?;
        Ok(excludes)
    }
}

impl<'model, 'data> QuadraticCap<'model, 'data> {
    /// Measure the original covariance of an exact feasible linear anchor.
    /// This intentionally does not require the anchor to satisfy this cap.
    pub(crate) async fn feasible_variance(
        &self,
        point: &[BigRational],
        work: &mut ScalarCooperation,
    ) -> BuiltinResult<Option<BigRational>> {
        self.check(work)?;
        if !terminal::feasible_rational_point(self.model, point, work).await? {
            return Ok(None);
        }
        let Some((_, variance)) = self.activity(point, work).await? else {
            return Ok(None);
        };
        let output = variance.export(self.policy, work).await?;
        self.check(work)?;
        Ok(Some(output))
    }

    /// `upper` uses the exact columns of the original linear model. Cash and
    /// trade columns with no variance are zero, even if the kernel uses a
    /// thin factor that does not have rows for those dimensions.
    pub(crate) async fn borrow(
        model: &'model Model<'data>,
        upper: &'model CscMatrix<f64>,
        radius: f64,
        work: &mut ScalarCooperation,
    ) -> BuiltinResult<Option<Self>> {
        let policy = Policy {
            identity: model.identity,
            invalid: &INVALID,
        };
        crate::context::host_allocation::require_unbounded_workspace(
            work.runtime(),
            model.identity.name,
            "the original quadratic-cap proof has no finite rational workspace bound",
        )?;
        work.pin_allocation_epoch()?;
        work.completed(0).await?;
        let Some(radius) = Rational::from_float(radius).filter(|radius| !radius.is_negative())
        else {
            return Ok(None);
        };
        if upper.m != model.f.len() || upper.n != model.f.len() {
            return Ok(None);
        }
        validate_csc(upper, work, |message| policy.invalid(message)).await?;
        for column in 0..upper.n {
            for index in upper.colptr[column]..upper.colptr[column + 1] {
                if upper.rowval[index] > column {
                    return Ok(None);
                }
                work.completed(1).await?;
            }
            work.completed(1).await?;
        }
        let owner = work
            .runtime()
            .map(CapturedHostAllocation::capture)
            .transpose()
            .map_err(|source| {
                host_allocation_runtime_error(
                    work.runtime(),
                    "RunMat:Optimization:QuadraticCapAllocation",
                    "cannot capture original quadratic-cap allocation",
                    source,
                )
            })?;
        let Some(linear) = linear::LinearCertificates::borrow(model, work).await? else {
            return Ok(None);
        };
        if linear.is_infeasible() || !convexity::certify(upper, model.identity, work).await? {
            return Ok(None);
        }
        let squared_limit = radius.mul(&radius, policy, work).await?;
        let proof = Self {
            model,
            linear,
            upper,
            squared_limit,
            policy,
            owner,
        };
        proof.check(work)?;
        Ok(Some(proof))
    }

    fn check(&self, work: &ScalarCooperation) -> BuiltinResult<()> {
        match (&self.owner, work.runtime()) {
            (Some(owner), Some(runtime)) => owner.check(runtime).map_err(|source| {
                host_allocation_runtime_error(
                    Some(runtime),
                    "RunMat:Optimization:QuadraticCapAllocation",
                    "original quadratic-cap allocation is no longer selected",
                    source,
                )
            }),
            (None, None) => Ok(()),
            _ => Err(self
                .policy
                .invalid("original quadratic-cap invocation changed")),
        }
    }

    /// Risk-only admission for `terminal::verified_point_satisfying`.
    /// This does not grant linear feasibility or solver success.
    pub(crate) async fn satisfies_cap(
        &self,
        point: &[BigRational],
        work: &mut ScalarCooperation,
    ) -> BuiltinResult<bool> {
        self.check(work)?;
        work.pin_allocation_epoch()?;
        work.completed(0).await?;
        let admitted = self.admitted_activity(point, work).await?.is_some();
        self.check(work)?;
        Ok(admitted)
    }

    /// Compare the exact original variance to the squared target, without
    /// rounding that variance or its square root to a binary64 endpoint.
    pub(crate) async fn compare_variance(
        &self,
        point: &[BigRational],
        work: &mut ScalarCooperation,
    ) -> BuiltinResult<Option<std::cmp::Ordering>> {
        self.check(work)?;
        work.pin_allocation_epoch()?;
        work.completed(0).await?;
        let result = match self.activity(point, work).await? {
            Some((_, variance)) => Some(
                variance
                    .compare(&self.squared_limit, self.policy, work)
                    .await?,
            ),
            None => None,
        };
        self.check(work)?;
        Ok(result)
    }

    /// Since H is PSD, `2(Hp)'x - p'Hp` bounds variance from below
    /// regardless of whether p itself is inside the requested cap.
    pub(crate) async fn minimum_variance_tangent<'cap>(
        &'cap self,
        point: &[BigRational],
        work: &mut ScalarCooperation,
    ) -> BuiltinResult<Option<VarianceTangent<'cap, 'model, 'data>>> {
        self.check(work)?;
        work.pin_allocation_epoch()?;
        work.completed(0).await?;
        let Some((product, variance)) = self.activity(point, work).await? else {
            return Ok(None);
        };
        let mut objective = vec_for(product.len(), self.policy)?;
        for value in product {
            objective.push(
                value
                    .add(&value, self.policy, work)
                    .await?
                    .export(self.policy, work)
                    .await?,
            );
        }
        self.check(work)?;
        Ok(Some(VarianceTangent {
            cap: self,
            objective,
            variance,
        }))
    }

    /// A certificate returns the actual objective interval; the caller
    /// still chooses and verifies its authored optimality tolerance. The
    /// exact cap multiplier can exceed the binary64 range (e.g., a cone dual
    /// divided by a subnormal radius). Only its nonnegative sign is required.
    pub(crate) async fn verify(
        &self,
        point: &[BigRational],
        linear_dual: &[f64],
        quadratic_dual: &BigRational,
        work: &mut ScalarCooperation,
    ) -> BuiltinResult<Option<CertifiedGap>> {
        self.check(work)?;
        work.pin_allocation_epoch()?;
        work.completed(0).await?;
        let policy = self.policy;
        let Some(multiplier) = Rational::import(quadratic_dual, policy, work)
            .await?
            .filter(|dual| !dual.is_negative())
        else {
            return Ok(None);
        };
        if linear_dual.len() != self.model.b.len() {
            return Ok(None);
        }
        let Some((hp, variance)) = self.admitted_activity(point, work).await? else {
            return Ok(None);
        };
        if !terminal::feasible_rational_point(self.model, point, work).await? {
            return Ok(None);
        }
        let twice_multiplier = multiplier.add(&multiplier, policy, work).await?;
        let mut tangent = vec_for(hp.len(), policy)?;
        for (&cost, activity) in self.model.f.iter().zip(hp) {
            let coefficient =
                Rational::from_float(cost).expect("admitted finite original objective");
            let adjustment = activity.mul(&twice_multiplier, policy, work).await?;
            tangent.push(
                coefficient
                    .add(&adjustment, policy, work)
                    .await?
                    .export(policy, work)
                    .await?,
            );
        }
        let Some(bound) = self
            .linear
            .lower_bound_for_exact_cost(linear_dual, &tangent, work)
            .await?
        else {
            return Ok(None);
        };
        let Some(bound) = Rational::import(bound.value(), policy, work).await? else {
            return Ok(None);
        };
        let bias = variance
            .add(&self.squared_limit, policy, work)
            .await?
            .mul(&multiplier, policy, work)
            .await?;
        let lower_bound = bound.sub(&bias, policy, work).await?;
        let Some(objective) = linear::objective(self.model, point, work).await? else {
            return Ok(None);
        };
        let Some(exact_objective) = Rational::import(&objective, policy, work).await? else {
            return Ok(None);
        };
        if lower_bound
            .compare(&exact_objective, policy, work)
            .await?
            .is_gt()
        {
            return Ok(None);
        }
        let lower_bound = lower_bound.export(policy, work).await?;
        self.check(work)?;
        Ok(Some(CertifiedGap {
            objective,
            lower_bound,
        }))
    }

    async fn admitted_activity(
        &self,
        point: &[BigRational],
        work: &mut ScalarCooperation,
    ) -> BuiltinResult<Option<(Vec<Rational>, Rational)>> {
        let Some((hp, variance)) = self.activity(point, work).await? else {
            return Ok(None);
        };
        let inside = !variance
            .compare(&self.squared_limit, self.policy, work)
            .await?
            .is_gt();
        Ok(inside.then_some((hp, variance)))
    }

    async fn activity(
        &self,
        point: &[BigRational],
        work: &mut ScalarCooperation,
    ) -> BuiltinResult<Option<(Vec<Rational>, Rational)>> {
        if point.len() != self.upper.n {
            return Ok(None);
        }
        let policy = self.policy;
        let mut coordinates = vec_for(point.len(), policy)?;
        for value in point {
            let Some(value) = Rational::import(value, policy, work).await? else {
                return Ok(None);
            };
            coordinates.push(value);
        }
        let hp = self.multiply(&coordinates, work).await?;
        let mut variance = Rational::zero();
        for (x, activity) in coordinates.iter().zip(&hp) {
            let term = x.mul(activity, policy, work).await?;
            variance = variance.add(&term, policy, work).await?;
        }
        Ok((!variance.is_negative()).then_some((hp, variance)))
    }

    async fn multiply(
        &self,
        point: &[Rational],
        work: &mut ScalarCooperation,
    ) -> BuiltinResult<Vec<Rational>> {
        let policy = self.policy;
        let mut product = vec_for(point.len(), policy)?;
        for _ in point {
            product.push(Rational::zero());
            work.completed(1).await?;
        }
        for column in 0..self.upper.n {
            for index in self.upper.colptr[column]..self.upper.colptr[column + 1] {
                let row = self.upper.rowval[index];
                let coefficient = Rational::from_float(self.upper.nzval[index])
                    .expect("admitted finite curvature coefficient");
                let term = coefficient.mul(&point[column], policy, work).await?;
                product[row] = product[row].add(&term, policy, work).await?;
                if row != column {
                    let term = coefficient.mul(&point[row], policy, work).await?;
                    product[column] = product[column].add(&term, policy, work).await?;
                }
            }
            work.completed(1).await?;
        }
        Ok(product)
    }
}

fn vec_for<T>(count: usize, policy: Policy) -> BuiltinResult<Vec<T>> {
    runmat_value::exact_capacity_vec(count).map_err(|source| policy.storage(source))
}
