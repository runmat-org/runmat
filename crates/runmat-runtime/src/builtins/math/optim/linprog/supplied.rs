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

pub(in crate::builtins) async fn solve(
    problem: Problem,
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<Termination> {
    let outcome = compiled::solve(
        problem,
        None,
        compiled::Products::Primal,
        cooperation,
        &mut compiled::SuppliedRows,
    )
    .await?;
    Ok(match (outcome.exitflag, outcome.x) {
        (1, Some(point)) => Termination::Optimal(point),
        (-2, _) => Termination::Infeasible,
        (-3, _) => Termination::Unbounded,
        _ => Termination::Unverified(outcome.message),
    })
}
