//! Exact supplied matrices for callers whose lowering does not change their
//! original problem. The common QP engine remains the authority for checked
//! curvature, KKT acceptance and terminal certificates.

use super::{compiled, ScalarCooperation};
use crate::BuiltinResult;
use runmat_value::{UnboundedStructValueBuilder, Value};

pub(in crate::builtins) use compiled::Problem;

pub(in crate::builtins) enum Termination {
    Optimal(Vec<f64>),
    Infeasible,
    Nonconvex,
    Unverified(&'static str),
}

pub(in crate::builtins) async fn certify_covariance(
    upper: &clarabel::algebra::CscMatrix<f64>,
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<bool> {
    crate::context::host_allocation::require_unbounded_workspace(
        cooperation.runtime(),
        super::NAME,
        "the exact covariance certificate has no finite workspace bound",
    )?;
    super::psd::certify(upper, cooperation).await
}

pub(in crate::builtins) async fn solve(
    problem: Problem,
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<Termination> {
    solve_selected(
        problem,
        cooperation,
        &mut compiled::SuppliedModel::default(),
    )
    .await
}

pub(in crate::builtins) async fn solve_projected(
    problem: Problem,
    tight_inequality: usize,
    cooperation: &mut ScalarCooperation,
    projection: impl std::ops::AsyncFnMut(&mut [f64], &mut ScalarCooperation) -> BuiltinResult<bool>,
) -> BuiltinResult<Termination> {
    solve_selected(
        problem,
        cooperation,
        &mut compiled::SuppliedModel::projected(projection, tight_inequality),
    )
    .await
}

async fn solve_selected(
    problem: Problem,
    cooperation: &mut ScalarCooperation,
    validation: &mut impl compiled::Validation,
) -> BuiltinResult<Termination> {
    let mut fields = UnboundedStructValueBuilder::new();
    fields.insert("Display", Value::string("off"));
    let options = Value::Struct(fields.finish());
    let prepared = compiled::prepare(problem, Some(&options), None, cooperation).await?;
    if validation.tight_supplied_inequality().is_some()
        && prepared.algorithm() != runmat_builtins::OptimAlgorithm::InteriorPointConvex
    {
        return Ok(Termination::Unverified(
            "The projected candidate requires the certified interior-point route.",
        ));
    }
    let outcome = compiled::solve(
        prepared,
        Vec::new(),
        compiled::Products::Primal,
        cooperation,
        validation,
    )
    .await?;
    Ok(match (outcome.flag, outcome.x) {
        (1, Some(point)) => Termination::Optimal(point),
        (-2, _) => Termination::Infeasible,
        (-6, _) => Termination::Nonconvex,
        _ => Termination::Unverified(outcome.message),
    })
}
