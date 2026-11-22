//! One exact sparse Schur fallback for supplied and original compiled Hessians.
//! Arithmetic limbs use the caller's original cooperation, not library operators.
use super::super::super::{model_policy::Policy, proof_rational::Rational};
use super::*;
mod restriction;
pub(in crate::builtins::math::optim) use restriction::certify_restricted;
pub(in crate::builtins::math::optim) struct OriginalHessian {
    rows: Vec<BTreeMap<usize, Rational>>,
}
impl OriginalHessian {
    pub(in crate::builtins::math::optim) async fn new(
        dimension: usize,
        policy: Policy,
        cooperation: &mut ScalarCooperation,
    ) -> BuiltinResult<Self> {
        let mut rows =
            runmat_value::exact_capacity_vec(dimension).map_err(|e| policy.storage(e))?;
        for _ in 0..dimension {
            rows.push(BTreeMap::new());
            cooperation.completed(1).await?;
        }
        Ok(Self { rows })
    }
    /// Adds an exact coefficient of the symmetric matrix's upper triangle.
    pub(in crate::builtins::math::optim) async fn add(
        &mut self,
        row: usize,
        column: usize,
        value: Rational,
        policy: Policy,
        cooperation: &mut ScalarCooperation,
    ) -> BuiltinResult<()> {
        cooperation.completed(0).await?;
        if row > column || column >= self.rows.len() {
            return Err(policy.invalid("exact Hessian coordinate exceeds its upper triangle"));
        }
        let value = match self.rows[row].remove(&column) {
            Some(previous) => previous.add(&value, policy, cooperation).await?,
            None => value,
        };
        if !value.is_zero() {
            self.rows[row].insert(column, value);
        }
        cooperation.completed(1).await
    }
}
// The ordinary fallback previously had no caller model-error descriptor. Keep
// its owner and absence of a numerical-invalid identifier; model consumers pass
// their own policy to the same Schur arithmetic instead.
const INVALID: runmat_builtins::BuiltinErrorDescriptor = runmat_builtins::BuiltinErrorDescriptor {
    code: "InvalidConvexityEvidence",
    identifier: None,
    when: "exact Hessian certificate storage is inconsistent",
    message: "exact Hessian certificate storage is inconsistent",
};
pub(super) async fn certify(
    p: &Matrix,
    owner: runmat_builtins::BuiltinCatalogIdentity,
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<bool> {
    let policy = Policy {
        identity: owner,
        invalid: &INVALID,
    };
    let original = original_from_upper(p, policy, cooperation).await?;
    certify_original(original, policy, cooperation).await
}

async fn original_from_upper(
    p: &Matrix,
    policy: Policy,
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<OriginalHessian> {
    let mut original = OriginalHessian::new(p.n, policy, cooperation).await?;
    for col in 0..p.n {
        for entry in p.colptr[col]..p.colptr[col + 1] {
            original
                .add(
                    p.rowval[entry],
                    col,
                    Rational::from_float(p.nzval[entry])
                        .ok_or_else(|| policy.invalid("normalized Hessian is not finite"))?,
                    policy,
                    cooperation,
                )
                .await?;
        }
        cooperation.completed(1).await?;
    }
    Ok(original)
}

pub(in crate::builtins::math::optim) async fn certify_original(
    original: OriginalHessian,
    policy: Policy,
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<bool> {
    certify_original_and_observe(original, policy, cooperation, &mut IgnorePivots).await
}

trait PivotObserver {
    async fn observe(
        &mut self,
        diagonal: &Rational,
        row: &BTreeMap<usize, Rational>,
        policy: Policy,
        work: &mut ScalarCooperation,
    ) -> BuiltinResult<()>;
}

struct IgnorePivots;

impl PivotObserver for IgnorePivots {
    async fn observe(
        &mut self,
        _: &Rational,
        _: &BTreeMap<usize, Rational>,
        _: Policy,
        _: &mut ScalarCooperation,
    ) -> BuiltinResult<()> {
        Ok(())
    }
}

/// Exact coefficient intake for direct-risk compactness.
/// The bound is only for the borrowed, original risky-coordinate block and
/// the given cap. Cash and trade coordinates need separate affine bounds.
#[cfg(any(test, feature = "portfolio-qualification"))]
pub(crate) async fn cap_coordinate_square_bound(
    original: &Matrix,
    squared_limit: &BigRational,
    owner: runmat_builtins::BuiltinCatalogIdentity,
    work: &mut ScalarCooperation,
) -> BuiltinResult<Option<BigRational>> {
    crate::context::host_allocation::require_unbounded_workspace(
        work.runtime(),
        owner.name,
        "the exact covariance bound requires an unbounded rational workspace",
    )?;
    work.pin_allocation_epoch()?;
    if original.m == 0 || original.m != original.n {
        return Ok(None);
    }
    let policy = Policy {
        identity: owner,
        invalid: &INVALID,
    };
    let Some(limit) = Rational::import(squared_limit, policy, work)
        .await?
        .filter(|limit| !limit.is_negative())
    else {
        return Ok(None);
    };
    super::super::matrix::validate_csc(original, work, |message| policy.invalid(message)).await?;
    let original = original_from_upper(original, policy, work).await?;
    let mut bound = CoordinateBound {
        positive: true,
        minimum_pivot: None,
        inverse_max_norm: Rational::from_usize(1),
    };
    if !certify_original_and_observe(original, policy, work, &mut bound).await? || !bound.positive {
        return Ok(None);
    }
    let Some(minimum_pivot) = bound.minimum_pivot else {
        return Ok(None);
    };
    // Per coordinate, |w_i| <= ||U^-1||_inf * ||U*w||_inf and
    // minimum_pivot * ||U*w||_inf^2 <= w' * H * w.
    let inverse_squared = bound
        .inverse_max_norm
        .mul(&bound.inverse_max_norm, policy, work)
        .await?;
    let squared = limit.mul(&inverse_squared, policy, work).await?;
    let result = squared
        .div(&minimum_pivot, policy, work)
        .await?
        .export(policy, work)
        .await?;
    work.check_allocation_epoch()?;
    Ok(Some(result))
}

/// Find the smallest representable nonnegative radius whose exact square
/// encloses the rational square bound. This also handles a square that
/// cannot itself be represented as binary64 although its root can.
#[cfg(any(test, feature = "portfolio-qualification"))]
pub(crate) async fn outward_radius(
    anchor_variance: &BigRational,
    largest_target: f64,
    squared_multiplier: &BigRational,
    owner: runmat_builtins::BuiltinCatalogIdentity,
    work: &mut ScalarCooperation,
) -> BuiltinResult<Option<f64>> {
    let policy = Policy {
        identity: owner,
        invalid: &INVALID,
    };
    let Some(anchor_variance) = Rational::import(anchor_variance, policy, work)
        .await?
        .filter(|value| !value.is_negative())
    else {
        return Ok(None);
    };
    let Some(target) = Rational::from_float(largest_target).filter(|value| !value.is_negative())
    else {
        return Ok(None);
    };
    let Some(multiplier) = Rational::import(squared_multiplier, policy, work)
        .await?
        .filter(Rational::is_positive)
    else {
        return Ok(None);
    };
    let target_variance = target.mul(&target, policy, work).await?;
    let widest = if target_variance
        .compare(&anchor_variance, policy, work)
        .await?
        .is_gt()
    {
        target_variance
    } else {
        anchor_variance
    };
    let squared = widest.mul(&multiplier, policy, work).await?;
    let square = async |bits, work: &mut ScalarCooperation| {
        let trial = Rational::from_float(f64::from_bits(bits)).expect("finite ordered trial");
        trial.mul(&trial, policy, work).await
    };
    let mut last = f64::MAX.to_bits();
    if square(last, work)
        .await?
        .compare(&squared, policy, work)
        .await?
        .is_lt()
    {
        return Ok(None);
    }
    let mut first = 0;
    while first < last {
        let mid = first + (last - first) / 2;
        if square(mid, work)
            .await?
            .compare(&squared, policy, work)
            .await?
            .is_lt()
        {
            first = mid + 1;
        } else {
            last = mid;
        }
    }
    work.check_allocation_epoch()?;
    Ok(Some(f64::from_bits(first)))
}

#[cfg(any(test, feature = "portfolio-qualification"))]
struct CoordinateBound {
    positive: bool,
    minimum_pivot: Option<Rational>,
    inverse_max_norm: Rational,
}

#[cfg(any(test, feature = "portfolio-qualification"))]
impl PivotObserver for CoordinateBound {
    async fn observe(
        &mut self,
        diagonal: &Rational,
        row: &BTreeMap<usize, Rational>,
        policy: Policy,
        work: &mut ScalarCooperation,
    ) -> BuiltinResult<()> {
        if !self.positive {
            return Ok(());
        }
        if diagonal.is_zero() {
            self.positive = false;
            return Ok(());
        }
        let replace = match &self.minimum_pivot {
            Some(current) => diagonal.compare(current, policy, work).await?.is_lt(),
            None => true,
        };
        if replace {
            self.minimum_pivot = Some(diagonal.clone());
        }
        let mut sum = Rational::zero();
        for entry in row.values() {
            sum = sum.add(&entry.abs(), policy, work).await?;
            work.completed(1).await?;
        }
        // At this Schur step the corresponding unit-upper LDL row has
        // entries a_ij / diagonal. Back substitution bounds its coordinate
        // by (1 + sum_j |a_ij / diagonal|) times the bound for later rows.
        // Multiplying these factors therefore bounds ||U^-1||_inf.
        let normalized = sum.div(diagonal, policy, work).await?;
        let factor = Rational::from_usize(1)
            .add(&normalized, policy, work)
            .await?;
        self.inverse_max_norm = self.inverse_max_norm.mul(&factor, policy, work).await?;
        Ok(())
    }
}

async fn certify_original_and_observe(
    mut original: OriginalHessian,
    policy: Policy,
    cooperation: &mut ScalarCooperation,
    observer: &mut impl PivotObserver,
) -> BuiltinResult<bool> {
    for pivot in 0..original.rows.len() {
        let mut row = std::mem::take(&mut original.rows[pivot]);
        let diagonal = row.remove(&pivot).unwrap_or_else(Rational::zero);
        if diagonal.is_negative() {
            return Ok(false);
        }
        observer
            .observe(&diagonal, &row, policy, cooperation)
            .await?;
        if diagonal.is_zero() {
            // add() and every update omit exact zeros.
            if !row.is_empty() {
                return Ok(false);
            }
            cooperation.completed(1).await?;
            continue;
        }
        let mut active =
            runmat_value::exact_capacity_vec(row.len()).map_err(|e| policy.storage(e))?;
        for entry in row {
            active.push(entry);
            cooperation.completed(1).await?;
        }
        for (i, (row, a)) in active.iter().enumerate() {
            let quotient = a.div(&diagonal, policy, cooperation).await?;
            for (column, b) in &active[i..] {
                let delta = quotient.mul(b, policy, cooperation).await?;
                let previous = original.rows[*row]
                    .remove(column)
                    .unwrap_or_else(Rational::zero);
                let value = previous.sub(&delta, policy, cooperation).await?;
                if !value.is_zero() {
                    original.rows[*row].insert(*column, value);
                }
                cooperation.completed(1).await?;
            }
        }
        cooperation.completed(1).await?;
    }
    Ok(true)
}
