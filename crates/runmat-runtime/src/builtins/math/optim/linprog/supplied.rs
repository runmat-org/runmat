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

/// Original rows retained in their normal LP order for an authentic
/// continuous cap supplied by another optimizer client.
#[cfg(any(test, feature = "portfolio-qualification"))]
pub(in crate::builtins) struct LinearRows {
    model: super::model::ConicModel,
    cones: Vec<clarabel::solver::SupportedConeT<f64>>,
    identity: runmat_builtins::BuiltinCatalogIdentity,
}

#[cfg(any(test, feature = "portfolio-qualification"))]
impl LinearRows {
    pub(in crate::builtins) async fn new(
        problem: Problem,
        identity: runmat_builtins::BuiltinCatalogIdentity,
        work: &mut ScalarCooperation,
    ) -> BuiltinResult<Self> {
        let model = super::model::ConicModel::new(problem, work).await?;
        let cones = model.cones();
        Ok(Self {
            model,
            cones,
            identity,
        })
    }

    pub(in crate::builtins) fn view(
        &self,
    ) -> crate::builtins::math::optim::common::conic::Model<'_> {
        crate::builtins::math::optim::common::conic::Model {
            p: None,
            a: &self.model.a,
            b: &self.model.b,
            f: &self.model.f,
            cones: &self.cones,
            identity: self.identity,
            objective_scale: self.model.objective_scale,
        }
    }
}

pub(in crate::builtins) async fn solve(
    problem: Problem,
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<Termination> {
    solve_selected(problem, cooperation, &mut compiled::SuppliedRows::default()).await
}

pub(in crate::builtins) async fn solve_projected(
    problem: Problem,
    cooperation: &mut ScalarCooperation,
    projection: impl std::ops::AsyncFnMut(&mut [f64], &mut ScalarCooperation) -> BuiltinResult<bool>,
) -> BuiltinResult<Termination> {
    solve_selected(
        problem,
        cooperation,
        &mut compiled::SuppliedRows::projected(projection),
    )
    .await
}

async fn solve_selected(
    problem: Problem,
    cooperation: &mut ScalarCooperation,
    validation: &mut impl compiled::Validation,
) -> BuiltinResult<Termination> {
    let outcome = compiled::solve(
        problem,
        None,
        compiled::Products::Primal,
        cooperation,
        validation,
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
