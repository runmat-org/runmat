//! Stable invariant-subspace extraction for standard real CARE/DARE problems.
//!
//! This is an internal consumer of the same QZ and ordered-Schur kernels as
//! the public factorization. The extended pencil is deflated by its input
//! columns before QZ; factoring the singular full pencil directly does not
//! provide the required two-block Riccati subspace.

use faer::c64;
use faer::dyn_stack::MemBuffer;
use nalgebra::DMatrix;
use runmat_value::exact_capacity_vec_with;

use super::work::QzWork;
use crate::context::host_allocation::{HostAllocationReceipt, HostTypedWorkspace};
use crate::context::RuntimeContext;
use crate::RuntimeError;

mod balance;
mod kernel;
mod managed_workspace;

use managed_workspace::RiccatiScratch;
pub(crate) use managed_workspace::{ManagedRiccatiWorkspace, RiccatiWorkspacePlan};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RiccatiTimeDomain {
    Continuous,
    Discrete,
}

pub(crate) struct RiccatiFactorization {
    pub(crate) a: DMatrix<f64>,
    pub(crate) b: DMatrix<f64>,
    pub(crate) q: DMatrix<f64>,
    pub(crate) r: DMatrix<f64>,
    pub(crate) cross: DMatrix<f64>,
    pub(crate) solution: DMatrix<f64>,
}

/// All matrices are already finite, shape-checked and host-owned by the
/// caller. QZ work moves into the installed blocking worker; dropping the
/// awaiting caller never drops matrices while that worker is still running.
pub(crate) async fn stabilizing_subspace(
    a: DMatrix<f64>,
    b: DMatrix<f64>,
    q: DMatrix<f64>,
    r: DMatrix<f64>,
    cross: DMatrix<f64>,
    domain: RiccatiTimeDomain,
    runtime: Option<&RuntimeContext>,
    name: &'static str,
    numerical_error: impl FnOnce(&'static str) -> RuntimeError,
) -> Result<RiccatiFactorization, RuntimeError> {
    let mut work = QzWork::new(runtime, None, name);
    work.checkpoint(0).await?;
    let result = work
        .blocking(move || solve_owned(a, b, q, r, cross, domain))
        .await?;
    result.map_err(numerical_error)
}

fn solve_owned(
    a: DMatrix<f64>,
    b: DMatrix<f64>,
    q: DMatrix<f64>,
    r: DMatrix<f64>,
    cross: DMatrix<f64>,
    domain: RiccatiTimeDomain,
) -> Result<RiccatiFactorization, &'static str> {
    let n = a.nrows();
    let m = b.ncols();
    if n == 0
        || m == 0
        || a.ncols() != n
        || b.nrows() != n
        || q.shape() != (n, n)
        || r.shape() != (m, m)
        || cross.shape() != (n, m)
    {
        return Err("Riccati pencil dimensions are invalid");
    }
    let plan = RiccatiWorkspacePlan::new(n, m).map_err(|_| "Riccati pencil extent overflow")?;
    let mut h = complex_buffer(plan.pencil_len)?;
    let mut j = complex_buffer(plan.pencil_len)?;
    let mut columns = complex_buffer(plan.column_len)?;
    let mut householder = complex_buffer(plan.householder_len)?;
    let mut aa = complex_buffer(plan.reduced_len)?;
    let mut bb = complex_buffer(plan.reduced_len)?;
    let mut alpha = complex_buffer(plan.doubled)?;
    let mut beta = complex_buffer(plan.doubled)?;
    let mut lu = complex_buffer(plan.subspace_len)?;
    let mut rhs = complex_buffer(plan.subspace_len)?;
    let mut labels = exact_capacity_vec_with(plan.doubled, |_| 0_u64)
        .map_err(|_| "Riccati cluster metadata allocation failed")?;
    let mut solution = exact_capacity_vec_with(plan.subspace_len, |_| 0.0_f64)
        .map_err(|_| "Riccati solution allocation failed")?;
    let mut state_scales = exact_capacity_vec_with(n, |_| 1.0_f64)
        .map_err(|_| "Riccati balancing workspace allocation failed")?;
    let mut qr_memory = MemBuffer::try_new(plan.qr_scratch)
        .map_err(|_| "Riccati QR workspace allocation failed")?;
    let mut qz_memory = MemBuffer::try_new(plan.qz_scratch)
        .map_err(|_| "Riccati QZ workspace allocation failed")?;
    kernel::solve(
        a.as_slice(),
        b.as_slice(),
        q.as_slice(),
        r.as_slice(),
        cross.as_slice(),
        &plan,
        domain,
        RiccatiScratch {
            h: &mut h,
            j: &mut j,
            columns: &mut columns,
            householder: &mut householder,
            aa: &mut aa,
            bb: &mut bb,
            alpha: &mut alpha,
            beta: &mut beta,
            lu: &mut lu,
            rhs: &mut rhs,
            labels: &mut labels,
            solution: &mut solution,
            state_scales: &mut state_scales,
            qr_scratch: &mut qr_memory,
            qz_scratch: &mut qz_memory,
        },
    )?;
    Ok(RiccatiFactorization {
        a,
        b,
        q,
        r,
        cross,
        solution: DMatrix::from_vec(n, n, solution),
    })
}

/// Exactly claimed source matrices moved into the same selected QZ worker as
/// its scratch. The worker returns these owners for the independent original-
/// equation residual and closed-loop publication checks.
pub(crate) struct ManagedRiccatiInputs {
    pub(crate) a: HostTypedWorkspace<f64>,
    pub(crate) b: HostTypedWorkspace<f64>,
    pub(crate) q: HostTypedWorkspace<f64>,
    pub(crate) r: HostTypedWorkspace<f64>,
    pub(crate) cross: HostTypedWorkspace<f64>,
}

pub(crate) struct ManagedRiccatiFactorization {
    pub(crate) inputs: ManagedRiccatiInputs,
    pub(crate) plan: RiccatiWorkspacePlan,
    pub(crate) workspace: ManagedRiccatiWorkspace,
}

pub(crate) async fn stabilizing_subspace_managed(
    inputs: ManagedRiccatiInputs,
    plan: RiccatiWorkspacePlan,
    mut workspace: ManagedRiccatiWorkspace,
    domain: RiccatiTimeDomain,
    runtime: &RuntimeContext,
    receipt: &HostAllocationReceipt,
    name: &'static str,
    numerical_error: impl FnOnce(&'static str) -> RuntimeError,
) -> Result<ManagedRiccatiFactorization, RuntimeError> {
    let mut work = QzWork::new(Some(runtime), Some(receipt), name);
    work.checkpoint(0).await?;
    let result = work
        .blocking(move || {
            kernel::solve(
                inputs.a.as_slice(),
                inputs.b.as_slice(),
                inputs.q.as_slice(),
                inputs.r.as_slice(),
                inputs.cross.as_slice(),
                &plan,
                domain,
                workspace.numerical_scratch(),
            )?;
            Ok(ManagedRiccatiFactorization {
                inputs,
                plan,
                workspace,
            })
        })
        .await?;
    result.map_err(numerical_error)
}

/// The independent closed-loop QZ also runs under the installed blocking
/// worker. A cancelled awaiting caller cannot retire either the selected
/// factorization or its claimed A-BK input while the kernel still reads it.
pub(crate) async fn closed_loop_poles_managed(
    mut factor: ManagedRiccatiFactorization,
    closed_loop: HostTypedWorkspace<f64>,
    runtime: &RuntimeContext,
    receipt: &HostAllocationReceipt,
    name: &'static str,
    numerical_error: impl FnOnce(&'static str) -> RuntimeError,
) -> Result<(ManagedRiccatiFactorization, HostTypedWorkspace<f64>), RuntimeError> {
    let mut work = QzWork::new(Some(runtime), Some(receipt), name);
    work.checkpoint(0).await?;
    let result = work
        .blocking(move || {
            factor
                .workspace
                .closed_loop_poles_into(&factor.plan, closed_loop.as_slice())?;
            Ok((factor, closed_loop))
        })
        .await?;
    result.map_err(numerical_error)
}

#[cfg(test)]
fn real_symmetric_subspace_solution(
    right: faer::mat::MatRef<'_, c64>,
    n: usize,
) -> Result<DMatrix<f64>, &'static str> {
    let extent = n.checked_mul(n).ok_or("Riccati subspace extent overflow")?;
    let mut lu = complex_buffer(extent)?;
    let mut rhs = complex_buffer(extent)?;
    let mut solution = exact_capacity_vec_with(extent, |_| 0.0_f64)
        .map_err(|_| "Riccati solution allocation failed")?;
    let state_scales = exact_capacity_vec_with(n, |_| 1.0_f64)
        .map_err(|_| "Riccati balancing workspace allocation failed")?;
    kernel::subspace_into(right, n, &mut lu, &mut rhs, &mut solution, &state_scales)?;
    Ok(DMatrix::<f64>::from_vec(n, n, solution))
}

fn complex_buffer(len: usize) -> Result<Vec<c64>, &'static str> {
    exact_capacity_vec_with(len, |_| c64::new(0.0, 0.0))
        .map_err(|_| "Riccati workspace allocation failed")
}

#[cfg(test)]
mod tests;
