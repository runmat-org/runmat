//! The stall policy of a shared conjugate-gradient solve: which early stops apply, and the
//! projection limit that makes multigrid fall back to a factorization when that is cheaper.

use super::direct_fits;

#[cfg(test)]
thread_local! {
    /// Makes [`direct_fits`] answer `false` on this thread, as on a host whose memory is unknown.
    pub(crate) static DIRECT_UNAVAILABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Floating-point operations of one multigrid-preconditioned CG iteration per stored nonzero:
/// the operator product (2), a V-cycle of operator complexity about 1.5 with one pre- and one
/// post-smoothing sweep and its residual (about 4 products, so 12), and the vector updates.
const AMG_PCG_FLOPS_PER_NONZERO: f64 = 20.0;

/// The stall policy of a shared CG solve (see `runmat_sparse_solvers::krylov::stall`).
///
/// Multigrid on a translational solid (the elastic static path) is chosen because it is
/// usually much cheaper than a factorization. When the factorization fits the memory a solve
/// may plan for, its projection limit is the iteration count that costs as much as factoring:
/// `flops(factorization) / (20 · nnz)`, with the nested-dissection estimate of
/// `estimate::quick_direct_estimate`. A solve projected to need more stops and falls back to
/// the factorization. Other strategies keep the iteration limit.
///
/// Without a factorization to fall back on (it does not fit, or the host memory is unknown, as
/// in the browser), a stagnation or projection stop could only turn a slow solve into a failure,
/// so the solve keeps divergence and its iteration limit only, as before the stall monitor.
pub(crate) fn pcg_stall_window(
    choice: runmat_sparse_solvers::policy::PreconditionerChoice,
    block_size: usize,
    n: usize,
    nnz: usize,
) -> runmat_sparse_solvers::krylov::stall::StallWindow {
    let mut window = runmat_sparse_solvers::krylov::stall::StallWindow::for_dimension(n);
    if !direct_fits(n, nnz) {
        return window.divergence_only();
    }
    if choice == runmat_sparse_solvers::policy::PreconditionerChoice::Amg && block_size == 3 {
        let (_, flops) = runmat_sparse_solvers::estimate::quick_direct_estimate(n, nnz, 3);
        let iterations = flops / (AMG_PCG_FLOPS_PER_NONZERO * nnz.max(1) as f64);
        if iterations.is_finite() {
            // Never below two windows: the projection needs one full window of history.
            window.projection_limit = Some((iterations as usize).max(2 * window.window));
        }
    }
    window
}
