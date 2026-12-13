use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{
    algebra::{
        AssembledRealSystem, CanonicalRealOperators, MatrixProperties, OperatorRole,
        RealSparseMatrix,
    },
    assembly::AssemblySummary,
    pipeline::structural_linearization::StructuralLinearizationArtifact,
    solve::preconditioner::SpdPreconditionerKind,
};

const POSITIVE_MULTIPLIER_TOLERANCE: f64 = 1.0e-12;
/// Classical Gram–Schmidt passes per block in the shared block Lanczos (CGS2).
pub(crate) const BUCKLING_ORTHOGONALIZATION_PASSES: usize = 2;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BucklingMode {
    pub load_factor: f64,
    /// Relative load-factor error bound `‖K φ + λ K_G φ‖_{K⁻¹} / ‖φ‖_K`.
    pub residual_norm: f64,
    /// Normwise backward error `‖K φ + λ K_G φ‖_∞ / ((‖K‖_∞ + |λ| ‖K_G‖_∞) ‖φ‖_∞)`.
    pub backward_error: f64,
    /// Rounding bound of the evaluated residual in the same normwise measure,
    /// [`buckling_rounding_bound`] of the reduced pencil.
    pub rounding_bound: f64,
    pub dof_shape: Vec<f64>,
}

/// Rounding bound `γ_m = m u / (1 − m u)` of one evaluated residual component
/// `(K φ + λ K_G φ)_i`, with `m` one more than the longest row of `K` or `K_G` and `u` the unit
/// roundoff. A computed residual whose normwise backward error is at most this bound cannot be
/// told apart from the rounding error of evaluating it (Higham, *Accuracy and Stability of
/// Numerical Algorithms*, 2nd ed., §3.1 and §3.5).
pub(crate) fn buckling_rounding_bound(longest_row: usize) -> f64 {
    let unit_roundoff = 0.5 * f64::EPSILON;
    let m = (longest_row + 1) as f64;
    m * unit_roundoff / (1.0 - m * unit_roundoff)
}

/// A buckling mode is accepted when its relative load-factor error bound meets the tolerance,
/// or when its residual is at the rounding level of its own evaluation. On an ill-conditioned
/// pencil (a long slender member on a fine mesh) the error bound of a backward-stable pair
/// levels off near `u κ(K)`, which can exceed a tight tolerance; that pair is an exact
/// eigenpair of a pencil perturbed by roundoff, and no double-precision solve improves it.
/// The reported `residual_norm` stays the achieved bound in both cases.
pub fn buckling_mode_accepted(
    residual_norm: f64,
    backward_error: f64,
    rounding_bound: f64,
    relative_tolerance: f64,
) -> bool {
    residual_norm.is_finite()
        && backward_error.is_finite()
        && (residual_norm <= relative_tolerance || backward_error <= rounding_bound)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BucklingSolveResult {
    pub converged: bool,
    pub iteration_count: usize,
    pub preconditioner: SpdPreconditionerKind,
    pub modes: Vec<BucklingMode>,
}

#[derive(Debug, Error)]
pub enum BucklingSolveError {
    #[error("buckling base state differs from the current topology or elastic operator")]
    BaseStateMismatch,
    #[error("buckling constraint reduction failed: {0}")]
    ConstraintReduction(String),
    #[error("buckling sparse operator construction failed: {0}")]
    SparseOperatorConstruction(#[source] crate::algebra::RealSparseMatrixError),
    #[error("buckling elastic operator admission failed: {0}")]
    OperatorAdmission(#[source] crate::algebra::RealSystemError),
    #[error("buckling inner elastic solve failed its forcing bound: {0}")]
    InnerSolve(String),
    #[error(
        "buckling eigensolver could not maintain a complete K-orthonormal subspace during {0}"
    )]
    DegenerateSubspace(&'static str),
    #[error("buckling requested mode count and convergence controls must be positive and finite")]
    InvalidControls,
}

pub fn solve_eigenvalue_buckling(
    summary: &AssemblySummary,
    linearization: &StructuralLinearizationArtifact,
    requested_mode_count: usize,
    relative_tolerance: f64,
    maximum_iterations: usize,
) -> Result<BucklingSolveResult, BucklingSolveError> {
    if requested_mode_count == 0
        || maximum_iterations == 0
        || !relative_tolerance.is_finite()
        || relative_tolerance <= 0.0
    {
        return Err(BucklingSolveError::InvalidControls);
    }
    linearization
        .validate()
        .map_err(|_| BucklingSolveError::BaseStateMismatch)?;
    let elastic_digest = summary
        .operator
        .operators()
        .stiffness()
        .numerical_identity()
        .map_err(|_| BucklingSolveError::BaseStateMismatch)?;
    if linearization.elastic_stiffness_digest() != elastic_digest
        || linearization.geometric_stiffness().rows() != summary.dof_count
    {
        return Err(BucklingSolveError::BaseStateMismatch);
    }
    let reduction = summary
        .constraint_matrix
        .as_ref()
        .map(|constraints| constraints.affine_reduction())
        .transpose()
        .map_err(|error| BucklingSolveError::ConstraintReduction(error.to_string()))?
        .unwrap_or_else(|| {
            crate::constraints::AffineConstraintReduction::from_constrained_dofs(
                summary.operator.constrained_dofs(),
            )
        });
    let stiffness = reduction
        .reduce_sparse_operator(summary.operator.operators().stiffness())
        .map_err(|error| BucklingSolveError::ConstraintReduction(error.to_string()))?;
    let geometric = reduction
        .reduce_sparse_operator(linearization.geometric_stiffness())
        .map_err(|error| BucklingSolveError::ConstraintReduction(error.to_string()))?;
    let dimension = stiffness.rows();
    let system = AssembledRealSystem::try_new(
        CanonicalRealOperators::try_new(
            stiffness,
            RealSparseMatrix::diagonal(
                vec![1.0; dimension],
                OperatorRole::Mass,
                MatrixProperties::SYMMETRIC_POSITIVE_DEFINITE,
            )
            .map_err(BucklingSolveError::SparseOperatorConstruction)?,
            RealSparseMatrix::diagonal(
                vec![0.0; dimension],
                OperatorRole::Damping,
                MatrixProperties::SYMMETRIC_POSITIVE_SEMIDEFINITE,
            )
            .map_err(BucklingSolveError::SparseOperatorConstruction)?,
        )
        .map_err(BucklingSolveError::OperatorAdmission)?,
        vec![false; dimension],
        vec![0.0; dimension],
    )
    .map_err(BucklingSolveError::OperatorAdmission)?;
    // The coercivity proof of K is a sparse Cholesky; that factor drives the Lanczos operator
    // K⁻¹(−K_G) in the K inner product.
    let prepared = crate::solve::shared_sparse::with_plan(
        crate::planning::resource::LocalExecutionPlan::serial(),
        || system.prepare_linear(),
    )
    .map_err(BucklingSolveError::OperatorAdmission)?;
    let factor = prepared
        .admissibility()
        .and_then(|evidence| evidence.factor())
        .map(|factor| factor.0.clone());
    let stiffness_arrays =
        crate::solve::shared_sparse::CsrArrays::of(system.operators().stiffness());
    let geometric_arrays = crate::solve::shared_sparse::CsrArrays::of(&geometric);
    let longest_row = (0..dimension)
        .map(|row| {
            system
                .operators()
                .stiffness()
                .pattern()
                .row_range(row)
                .len()
                .max(geometric.pattern().row_range(row).len())
        })
        .max()
        .unwrap_or(0);
    let rounding_bound = buckling_rounding_bound(longest_row);
    let options = runmat_sparse_solvers::eigen::EigenOptions {
        count: requested_mode_count.min(dimension),
        tolerance: (0.1 * relative_tolerance).min(1.0e-10),
        max_restarts: maximum_iterations,
        ..Default::default()
    };
    let result = crate::solve::shared_sparse::with_plan(
        crate::planning::resource::LocalExecutionPlan::serial(),
        || {
            let (k, kg) = (stiffness_arrays.view(), geometric_arrays.view());
            match factor.as_deref() {
                Some(solver) => runmat_sparse_solvers::eigen::buckling_with_factor(
                    k,
                    kg,
                    solver,
                    &options,
                    crate::solve::shared_sparse::control(),
                ),
                None => runmat_sparse_solvers::eigen::buckling(
                    k,
                    kg,
                    &options,
                    crate::solve::shared_sparse::control(),
                ),
            }
        },
    )
    .map_err(|error| BucklingSolveError::InnerSolve(error.to_string()))?;
    // Load factors and their relative error bounds come from the shared eigensolver: one
    // definition of the residual for the Lanczos stopping test and for this acceptance test.
    let mut modes = Vec::with_capacity(result.values.len());
    for (index, ((&load_factor, &residual_norm), &backward_error)) in result
        .values
        .iter()
        .zip(&result.residuals)
        .zip(&result.backward_errors)
        .enumerate()
    {
        if !load_factor.is_finite() || 1.0 / load_factor <= POSITIVE_MULTIPLIER_TOLERANCE {
            continue;
        }
        let mut vector = result.vectors[index * dimension..(index + 1) * dimension].to_vec();
        canonicalize_sign(&mut vector);
        modes.push(BucklingMode {
            load_factor,
            residual_norm,
            backward_error,
            rounding_bound,
            dof_shape: reduction
                .expand_linear(&vector)
                .map_err(|error| BucklingSolveError::ConstraintReduction(error.to_string()))?,
        });
    }
    modes.sort_by(|left, right| left.load_factor.total_cmp(&right.load_factor));
    modes.truncate(requested_mode_count);
    let converged = result.converged
        && modes.len() == requested_mode_count
        && modes.iter().all(|mode| {
            buckling_mode_accepted(
                mode.residual_norm,
                mode.backward_error,
                mode.rounding_bound,
                relative_tolerance,
            )
        });
    Ok(BucklingSolveResult {
        converged,
        iteration_count: result.restarts.max(1),
        preconditioner: SpdPreconditionerKind::Direct,
        modes,
    })
}

fn canonicalize_sign(vector: &mut [f64]) {
    let pivot = vector
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.abs().total_cmp(&right.abs()))
        .map(|(index, _)| index);
    if pivot.is_some_and(|index| vector[index].is_sign_negative()) {
        for value in vector {
            *value = -*value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{buckling_mode_accepted, buckling_rounding_bound};

    #[test]
    fn rounding_bound_is_the_dot_product_bound_of_the_longest_row() {
        let u = 0.5 * f64::EPSILON;
        let bound = buckling_rounding_bound(242);
        assert!((bound - 243.0 * u / (1.0 - 243.0 * u)).abs() <= 1e-30);
        assert!(buckling_rounding_bound(30) < bound);
    }

    /// The rail-thermal-buckling example (2000 × 20 × 10 mm rail, 106,310 Tet10, 508k DOF) gave
    /// a relative load-factor error bound of 1.35e-8 against the 1e-8 step tolerance, with a
    /// normwise backward error of 2.3e-15. The pair is backward stable: its error bound sits at
    /// the `u κ(K)` floor of that pencil, and the mode is accepted with its achieved bound.
    #[test]
    fn backward_stable_mode_at_the_conditioning_floor_is_accepted() {
        let bound = buckling_rounding_bound(242);
        assert!(buckling_mode_accepted(1.349e-8, 2.34e-15, bound, 1.0e-8));
        assert!(buckling_mode_accepted(1.0e-9, 1.0e-6, bound, 1.0e-8));
        assert!(!buckling_mode_accepted(1.349e-8, 1.0e-12, bound, 1.0e-8));
        assert!(!buckling_mode_accepted(f64::NAN, 0.0, bound, 1.0e-8));
        assert!(!buckling_mode_accepted(0.0, f64::INFINITY, bound, 1.0e-8));
    }
}
