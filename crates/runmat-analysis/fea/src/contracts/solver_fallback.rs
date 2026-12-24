//! A solve that conjugate gradients stopped short of its tolerance, and the factorization that
//! solved it instead.
use serde::{Deserialize, Serialize};

use super::{SolverMethod, SolverPreconditioner};

/// Why conjugate gradients ended without reaching the tolerance. Serialized as its stable
/// diagnostic code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IterativeSolveStall {
    #[serde(rename = "FEA_SOLVER_FREE_DOFS")]
    FreeDofs,
    #[serde(rename = "FEA_SOLVER_PRECONDITIONER_BREAKDOWN")]
    PreconditionerBreakdown,
    #[serde(rename = "FEA_SOLVER_DIVERGED")]
    Diverged,
    #[serde(rename = "FEA_SOLVER_STAGNATED")]
    Stagnated,
    #[serde(rename = "FEA_SOLVER_TOLERANCE_OUT_OF_REACH")]
    ToleranceOutOfReach,
    #[serde(rename = "FEA_SOLVER_ITERATION_LIMIT")]
    IterationLimit,
}

impl IterativeSolveStall {
    /// Every stall a direct factorization can follow.
    pub(crate) const WITH_DIRECT_FALLBACK: [Self; 5] = [
        Self::PreconditionerBreakdown,
        Self::Diverged,
        Self::Stagnated,
        Self::ToleranceOutOfReach,
        Self::IterationLimit,
    ];

    pub const fn code(self) -> &'static str {
        match self {
            Self::FreeDofs => "FEA_SOLVER_FREE_DOFS",
            Self::PreconditionerBreakdown => "FEA_SOLVER_PRECONDITIONER_BREAKDOWN",
            Self::Diverged => "FEA_SOLVER_DIVERGED",
            Self::Stagnated => "FEA_SOLVER_STAGNATED",
            Self::ToleranceOutOfReach => "FEA_SOLVER_TOLERANCE_OUT_OF_REACH",
            Self::IterationLimit => "FEA_SOLVER_ITERATION_LIMIT",
        }
    }

    /// Whether a direct factorization of the same matrix can still solve it. A singular
    /// matrix (free DOFs) cannot be factored as positive definite.
    pub(crate) fn admits_direct_fallback(self) -> bool {
        !matches!(self, Self::FreeDofs)
    }
}

/// Conjugate gradients stopped short of the tolerance and the sparse Cholesky factorization
/// solved the system instead: the iterative method the solve abandoned and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DirectSolveFallback {
    /// The iterative method the solve started with and abandoned.
    pub abandoned_method: SolverMethod,
    /// The preconditioner of the abandoned iterative method.
    pub abandoned_preconditioner: SolverPreconditioner,
    /// Why conjugate gradients stopped.
    pub stall: IterativeSolveStall,
}

impl DirectSolveFallback {
    /// Adds the fallbacks `solves` recorded to `recorded`, once each, in order.
    pub(crate) fn record(recorded: &mut Vec<Self>, solves: impl IntoIterator<Item = Self>) {
        for fallback in solves {
            if !recorded.contains(&fallback) {
                recorded.push(fallback);
            }
        }
    }
}
