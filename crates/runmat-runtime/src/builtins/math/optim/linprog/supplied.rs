//! Selected LP entry for callers with an exact supplied continuous model.

use super::{compiled, ScalarCooperation};
use crate::BuiltinResult;

pub(in crate::builtins) use super::model::LinearProgram as Problem;

pub(in crate::builtins) enum Termination {
    Optimal(Vec<f64>),
    Infeasible,
    Unbounded,
    Unverified(String),
}
pub(in crate::builtins) enum Feasibility {
    ExactPoint,
    Infeasible,
    Unverified,
}

pub(in crate::builtins) async fn solve(
    problem: Problem,
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<Termination> {
    let outcome = compiled::solve(
        problem,
        None,
        compiled::Products::Primal,
        cooperation,
        &mut compiled::SuppliedRows::default(),
    )
    .await?;
    Ok(match (outcome.exitflag, outcome.x) {
        (1, Some(point)) => Termination::Optimal(point),
        (-2, _) => Termination::Infeasible,
        (-3, _) => Termination::Unbounded,
        _ => Termination::Unverified(outcome.message),
    })
}

/// Decide feasibility only through the original LP's exact point or
/// infeasibility certificate, never through a tolerance-only incumbent.
pub(in crate::builtins) async fn certify_feasibility(
    problem: Problem,
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<Feasibility> {
    let outcome = compiled::solve(
        problem,
        None,
        compiled::Products::Primal,
        cooperation,
        &mut compiled::SuppliedRows::exact_feasibility(),
    )
    .await?;
    Ok(match outcome.exitflag {
        1 => Feasibility::ExactPoint,
        -2 => Feasibility::Infeasible,
        _ => Feasibility::Unverified,
    })
}
