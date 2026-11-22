//! Propose new original-row prices for an already-projected supplied point.

use super::{optimum, point, Checked, Model};
use crate::builtins::math::optim::common::{conic, csc_rows::CscRows, solver_workspace};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use clarabel::algebra::CscMatrix;
use clarabel::solver::{NonnegativeConeT, ZeroConeT};

use super::super::{invalid, options::Controls, ScalarCooperation, NAME};

const OWNER: runmat_builtins::BuiltinCatalogIdentity =
    runmat_builtins::QUADPROG_CATALOG_ENTRY.identity;

// Do not repair the primal or relax the tight-row requirement. A nearby
// inequality supplies a candidate price only; all original rows and actual
// slack enter the final stationarity, cone, gap and complementarity checks.
pub(in crate::builtins::math::optim::quadprog) async fn refit_projected_prices(
    model: &Model,
    x: &[f64],
    tight_row: usize,
    controls: &mut Controls,
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<Option<(Vec<f64>, Checked)>> {
    if controls.remaining() == 0 {
        return Ok(None);
    }
    cooperation.completed(0).await?;
    let Some(projected) = point(model, x, cooperation).await? else {
        return Ok(None);
    };
    if projected.violation > controls.feasibility
        || !projected.tight(model, tight_row, controls.feasibility)
    {
        return Ok(None);
    }

    let mut active = solver_workspace::capacity(model.b.len(), OWNER)?;
    for (row, (&activity, &rhs)) in projected.activity.iter().zip(&model.b).enumerate() {
        if row < model.eq || (activity - rhs).abs() <= controls.feasibility {
            active.push(row);
        }
        cooperation.completed(1).await?;
    }
    let priced_inequalities = active.len() - model.eq;
    let m = x
        .len()
        .checked_add(priced_inequalities)
        .ok_or_else(|| invalid("projected price row extent overflow"))?;
    let mut rhs = solver_workspace::capacity(m, OWNER)?;
    for (&px, &f) in projected.px.iter().zip(&model.f) {
        let value = -(px + f);
        if !value.is_finite() {
            return Ok(None);
        }
        rhs.push(value);
        cooperation.completed(1).await?;
    }
    for _ in 0..priced_inequalities {
        rhs.push(0.);
        cooperation.completed(1).await?;
    }
    drop(projected);

    // Columns are original constraint prices, in original row order:
    // A_active^T z = -(P*x+f), with -z <= 0 only for inequalities. Select
    // a small total inequality price on a degenerate face.
    let rows = CscRows::prepare(
        model.f.len(),
        &model.a.colptr,
        &model.a.rowval,
        storage_error,
        storage_error,
        cooperation,
    )
    .await?;
    let mut entries = priced_inequalities;
    for &row in &active {
        entries = entries
            .checked_add(rows.row(row).len())
            .ok_or_else(|| invalid("projected price matrix extent overflow"))?;
        cooperation.completed(1).await?;
    }
    let pointers = active
        .len()
        .checked_add(1)
        .ok_or_else(|| invalid("projected price pointer extent overflow"))?;
    let mut colptr = solver_workspace::capacity(pointers, OWNER)?;
    let mut rowval = solver_workspace::capacity(entries, OWNER)?;
    let mut nzval = solver_workspace::capacity(entries, OWNER)?;
    let mut objective = solver_workspace::capacity(active.len(), OWNER)?;
    colptr.push(0);
    for (column, &row) in active.iter().enumerate() {
        for entry in rows.row(row) {
            rowval.push(entry.column);
            nzval.push(model.a.nzval[entry.entry]);
            cooperation.completed(1).await?;
        }
        if row < model.eq {
            objective.push(0.);
        } else {
            rowval.push(x.len() + (column - model.eq));
            nzval.push(-1.);
            objective.push(1.);
        }
        colptr.push(rowval.len());
        cooperation.completed(1).await?;
    }
    drop(rows);
    let a = CscMatrix::new(m, active.len(), colptr, rowval, nzval);
    let mut cones = vec![ZeroConeT(x.len())];
    if priced_inequalities != 0 {
        cones.push(NonnegativeConeT(priced_inequalities));
    }
    let auxiliary = conic::Model {
        p: None,
        a: &a,
        b: &rhs,
        f: &objective,
        cones: &cones,
        identity: OWNER,
        objective_scale: 1.,
    };
    let mut seed = solver_workspace::capacity(active.len(), OWNER)?;
    seed.resize(active.len(), 0.);
    // The auxiliary kernel consumes the same selected QP iteration budget.
    let proposal = conic::solve::candidate(&auxiliary, &seed, controls, cooperation).await?;
    drop((a, rhs, objective, cones, seed));
    let conic::solve::Candidate::Converged { x: fit, .. } = proposal else {
        return Ok(None);
    };
    if fit.len() != active.len() {
        return Ok(None);
    }
    let mut z = solver_workspace::capacity(model.b.len(), OWNER)?;
    z.resize(model.b.len(), 0.);
    for (row, price) in active.into_iter().zip(fit) {
        z[row] = price;
        cooperation.completed(1).await?;
    }
    Ok(
        optimum(model, x, &z, controls, Some(tight_row), cooperation)
            .await?
            .filter(|certificate| certificate.valid)
            .map(|certificate| (z, certificate)),
    )
}

fn storage_error(source: impl std::error::Error + Send + Sync + 'static) -> RuntimeError {
    build_runtime_error("quadprog: projected price workspace allocation failed")
        .with_builtin(NAME)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .with_source(source)
        .build()
}
