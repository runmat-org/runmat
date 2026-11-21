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

/// The same selected numeric defaults as the supplied QP solves, for a
/// caller that must check its own risk/return readback.
pub(in crate::builtins) async fn readback_tolerances(
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<(f64, f64)> {
    let controls = super::options::Controls::parse_borrowed(None, cooperation).await?;
    Ok((controls.feasibility, controls.optimality))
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
    let prepared = prepare(problem, cooperation).await?;
    solve_selected(
        prepared,
        cooperation,
        &mut compiled::SuppliedModel::default(),
    )
    .await
}

pub(in crate::builtins) async fn solve_projected(
    problem: Problem,
    tight_inequality: usize,
    cooperation: &mut ScalarCooperation,
    mut projection: impl std::ops::AsyncFnMut(
        &mut [f64],
        f64,
        &mut ScalarCooperation,
    ) -> BuiltinResult<bool>,
) -> BuiltinResult<Termination> {
    let prepared = prepare(problem, cooperation).await?;
    let tolerance = prepared.constraint_tolerance();
    let projection = async move |point: &mut [f64], cooperation: &mut ScalarCooperation| {
        projection(point, tolerance, cooperation).await
    };
    solve_selected(
        prepared,
        cooperation,
        &mut compiled::SuppliedModel::projected(projection, tight_inequality),
    )
    .await
}

async fn prepare(
    problem: Problem,
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<compiled::Prepared> {
    let mut fields = UnboundedStructValueBuilder::new();
    fields.insert("Display", Value::string("off"));
    let options = Value::Struct(fields.finish());
    compiled::prepare(problem, Some(&options), None, cooperation).await
}

async fn solve_selected(
    prepared: compiled::Prepared,
    cooperation: &mut ScalarCooperation,
    validation: &mut impl compiled::Validation,
) -> BuiltinResult<Termination> {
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
