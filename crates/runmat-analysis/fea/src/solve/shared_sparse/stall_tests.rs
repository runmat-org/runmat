use std::sync::{Arc, Mutex};

use runmat_sparse_solvers::policy::PreconditionerChoice;

use super::super::{solve_spd, MultigridLayout, SpdSolveOutcome, SpdSolveRequest, SpdStrategy};
use super::*;
use crate::{
    algebra::RealSparseMatrix, planning::resource::LocalExecutionPlan, FeaProgressContext,
    FeaProgressEvent,
};

/// A thin plate of `nx × ny × 2` nodes at spacing 1 (x, y) and `thickness` (z), braced by axial
/// springs between every pair of nodes at most one cell diagonal apart, so each cell is rigid.
/// Rows are node-major `u_x, u_y, u_z`. The nodes `fixed` returns true for are held: their rows
/// become identity rows without coupling, as the prepared system eliminates constrained DOFs.
struct Plate {
    matrix: RealSparseMatrix,
    coordinates: Vec<f64>,
}

fn plate(
    nx: usize,
    ny: usize,
    thickness: f64,
    fixed: impl Fn(usize, usize, usize) -> bool,
) -> Plate {
    let node = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;
    let nodes = nx * ny * 2;
    let mut coordinates = vec![0.0; 3 * nodes];
    let mut held = vec![false; nodes];
    for k in 0..2 {
        for j in 0..ny {
            for i in 0..nx {
                let n = node(i, j, k);
                coordinates[3 * n..3 * n + 3].copy_from_slice(&[
                    i as f64,
                    j as f64,
                    k as f64 * thickness,
                ]);
                held[n] = fixed(i, j, k);
            }
        }
    }
    let mut entries = std::collections::BTreeMap::<(usize, usize), f64>::new();
    let mut add = |row: usize, column: usize, value: f64| {
        *entries.entry((row, column)).or_insert(0.0) += value;
    };
    for a in 0..nodes {
        for b in a + 1..nodes {
            let d: Vec<f64> = (0..3)
                .map(|c| coordinates[3 * b + c] - coordinates[3 * a + c])
                .collect();
            let cells = [d[0].abs(), d[1].abs(), d[2].abs() / thickness];
            if cells.iter().any(|&extent| extent > 1.0 + 1e-12) {
                continue;
            }
            let length = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let e: Vec<f64> = d.iter().map(|v| v / length).collect();
            let stiffness = 1.0 / length;
            for p in 0..3 {
                for q in 0..3 {
                    let value = stiffness * e[p] * e[q];
                    add(3 * a + p, 3 * a + q, value);
                    add(3 * b + p, 3 * b + q, value);
                    add(3 * a + p, 3 * b + q, -value);
                    add(3 * b + p, 3 * a + q, -value);
                }
            }
        }
    }
    let n = 3 * nodes;
    let mut row_ptr = vec![0u64; n + 1];
    let mut col_idx = Vec::new();
    let mut values = Vec::new();
    for row in 0..n {
        if held[row / 3] {
            col_idx.push(row as u64);
            values.push(1.0);
        } else {
            for (&(r, column), &value) in entries.range((row, 0)..(row + 1, 0)) {
                debug_assert_eq!(r, row);
                if !held[column / 3] {
                    col_idx.push(column as u64);
                    values.push(value);
                }
            }
        }
        row_ptr[row + 1] = col_idx.len() as u64;
    }
    Plate {
        matrix: RealSparseMatrix::try_new(
            crate::algebra::SparsePattern::try_new(n as u64, n as u64, row_ptr, col_idx)
                .expect("plate pattern"),
            values,
            crate::algebra::OperatorRole::Stiffness,
            crate::algebra::MatrixProperties::GENERAL,
            Vec::new(),
        )
        .expect("plate stiffness"),
        coordinates,
    }
}

/// A downward load on every free node of the top face; held rows carry no load.
fn top_load(plate: &Plate) -> Vec<f64> {
    let n = plate.matrix.rows();
    let row_ptr = plate.matrix.pattern().row_offsets();
    let col_idx = plate.matrix.pattern().column_indices();
    (0..n)
        .map(|row| {
            let start = row_ptr[row] as usize;
            let identity = row_ptr[row + 1] as usize - start == 1 && col_idx[start] == row as u64;
            let top = plate.coordinates[3 * (row / 3) + 2] > 0.0;
            if !identity && top && row % 3 == 2 {
                -1.0
            } else {
                0.0
            }
        })
        .collect()
}

fn solve(plate: &Plate, rhs: &[f64], choice: PreconditionerChoice) -> SpdSolveOutcome {
    let modes = runmat_sparse_solvers::precond::rigid_body_modes(&plate.coordinates, 3);
    solve_spd(SpdSolveRequest {
        matrix: &plate.matrix,
        rhs,
        initial_guess: None,
        relative_tolerance: 1e-8,
        plan: LocalExecutionPlan::serial(),
        strategy: SpdStrategy::Pcg(choice),
        multigrid: MultigridLayout::translational_solid(&modes),
        factor: crate::solve::CholeskyFactor::UNADMITTED,
        device: None,
    })
    .expect("solve")
}

#[test]
fn an_under_constrained_plate_ends_quickly_with_the_free_motion_named() {
    // Held only along the edge y = 0 of the bottom face: the plate can turn about that edge.
    let plate = plate(12, 6, 0.1, |_, j, k| j == 0 && k == 0);
    let rhs = top_load(&plate);
    let n = plate.matrix.rows();
    let outcome = solve(&plate, &rhs, PreconditionerChoice::Jacobi);
    assert!(!outcome.converged);
    assert!(
        outcome.direct_fallback.is_none(),
        "a singular system has no direct fallback"
    );
    let diagnosis = outcome.diagnosis.expect("a diagnosis");
    assert_eq!(
        diagnosis.kind,
        IterativeSolveStall::FreeDofs,
        "{diagnosis:?}"
    );
    assert!(
        diagnosis.message.contains("rotation about x"),
        "{}",
        diagnosis.message
    );
    assert!(
        outcome
            .failure
            .as_deref()
            .unwrap()
            .starts_with("FEA_SOLVER_FREE_DOFS"),
        "{:?}",
        outcome.failure
    );
    // Ended by the stall monitor, well before the iteration limit.
    let window = runmat_sparse_solvers::krylov::stall::StallWindow::for_dimension(n).window;
    assert!(
        (outcome.iterations as usize) <= 4 * window
            && (outcome.iterations as usize) < super::super::pcg_iteration_limit(n),
        "{} iterations",
        outcome.iterations
    );
}

#[test]
fn a_held_thin_plate_converges_or_falls_back_with_solver_progress() {
    // Clamped along the edge x = 0 through the thickness: well posed but thin (aspect 1:10).
    let plate = plate(16, 6, 0.1, |i, _, _| i == 0);
    let rhs = top_load(&plate);
    let n = plate.matrix.rows();
    let events = Arc::new(Mutex::new(Vec::<FeaProgressEvent>::new()));
    let sink = Arc::clone(&events);
    let _context = crate::replace_fea_progress_context(FeaProgressContext {
        handler: Some(Arc::new(move |event| sink.lock().unwrap().push(event))),
        ..Default::default()
    });
    let outcome = solve(&plate, &rhs, PreconditionerChoice::Jacobi);
    assert!(outcome.converged, "{:?}", outcome.failure);
    if outcome.direct_fallback.is_some() {
        assert!(outcome.diagnosis.is_some());
    }
    let events = events.lock().unwrap();
    let solver: Vec<_> = events
        .iter()
        .filter_map(|event| event.solver.as_ref())
        .collect();
    assert!(!solver.is_empty(), "{events:?}");
    let first = solver[0];
    assert_eq!(first.method, "pcg");
    assert_eq!(first.preconditioner, "jacobi");
    assert_eq!(first.equations, n as u64);
    assert_eq!(first.target_relative_residual, Some(1e-8));
    assert!(first.relative_residual.is_some_and(f64::is_finite));
}

#[test]
fn a_held_thin_plate_converges_without_a_direct_fallback() {
    // The same plate where no factorization can be planned (host memory unknown, as in the
    // browser). Its residual stays at the starting value for four windows before conjugate
    // gradients bring it down, so a stall stop there would fail a solve that converges.
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            super::super::DIRECT_UNAVAILABLE.with(|flag| flag.set(false));
        }
    }
    super::super::DIRECT_UNAVAILABLE.with(|flag| flag.set(true));
    let _restore = Restore;
    let plate = plate(16, 6, 0.1, |i, _, _| i == 0);
    let rhs = top_load(&plate);
    let n = plate.matrix.rows();
    let outcome = solve(&plate, &rhs, PreconditionerChoice::Jacobi);
    assert!(outcome.converged, "{:?}", outcome.failure);
    assert!(outcome.direct_fallback.is_none());
    assert!(
        (outcome.iterations as usize) < super::super::pcg_iteration_limit(n),
        "{} iterations",
        outcome.iterations
    );
}

#[test]
fn a_stalled_solve_records_the_abandoned_method_of_its_direct_fallback() {
    let plate = plate(16, 6, 0.1, |i, _, _| i == 0);
    let rhs = top_load(&plate);
    let converged = solve(&plate, &rhs, PreconditionerChoice::Jacobi);
    assert!(converged.converged, "{:?}", converged.failure);
    let stalled = {
        let _forced = ForcedStagnation::set(true);
        solve(&plate, &rhs, PreconditionerChoice::Jacobi)
    };
    assert!(stalled.converged, "{:?}", stalled.failure);
    assert_eq!(
        stalled.direct_fallback,
        Some(crate::contracts::DirectSolveFallback {
            abandoned_method: crate::contracts::SolverMethod::AssembledPcg,
            abandoned_preconditioner: crate::contracts::SolverPreconditioner::Jacobi,
            stall: IterativeSolveStall::Stagnated,
        })
    );
    let diagnostic = outcome_diagnostic(&stalled).expect("a fallback diagnostic");
    assert_eq!(diagnostic.code, "FEA_SOLVER_FALLBACK_DIRECT");
    assert!(
        diagnostic.message.starts_with("FEA_SOLVER_STAGNATED"),
        "{}",
        diagnostic.message
    );
}

#[test]
fn rigid_motions_of_a_free_body_are_named() {
    let free_plate = plate(4, 3, 0.5, |_, _, _| false);
    let modes = runmat_sparse_solvers::precond::rigid_body_modes(&free_plate.coordinates, 3);
    let arrays = super::super::CsrArrays::of(&free_plate.matrix);
    let free = free_dofs(arrays.view(), Some(&modes), 3).expect("a free body");
    assert!(free.starts_with("1 of 1 bodies is not held"), "{free}");
    assert!(free.contains("every rigid motion"), "{free}");
    // Held only at two corners, it turns about the line through them.
    let hinged = plate(4, 3, 0.5, |i, j, k| k == 0 && j == 0 && (i == 0 || i == 3));
    let modes = runmat_sparse_solvers::precond::rigid_body_modes(&hinged.coordinates, 3);
    let arrays = super::super::CsrArrays::of(&hinged.matrix);
    let free = free_dofs(arrays.view(), Some(&modes), 3).expect("a hinge");
    assert!(
        free.ends_with("can move freely: rotation about x"),
        "{free}"
    );
    // Held at three corners of the bottom face, the same plate is fixed.
    let held = plate(4, 3, 0.5, |i, j, k| {
        k == 0 && [(0, 0), (3, 0), (0, 2)].contains(&(i, j))
    });
    let modes = runmat_sparse_solvers::precond::rigid_body_modes(&held.coordinates, 3);
    let arrays = super::super::CsrArrays::of(&held.matrix);
    assert_eq!(free_dofs(arrays.view(), Some(&modes), 3), None);
}

/// Every ending that admits a direct fallback, with the widest value each message prints and every
/// optional clause present.
pub(crate) fn longest_fallback_diagnoses() -> Vec<StallDiagnosis> {
    let stalls = [
        (StallKind::Divergence, 0),
        (StallKind::Stagnation, usize::MAX),
        (StallKind::Stagnation, 0),
        (StallKind::ToleranceOutOfReach, 0),
    ]
    .map(|(kind, idle_replacements)| {
        let report = StallReport {
            kind,
            iteration: usize::MAX,
            window: usize::MAX,
            best_relative_residual: -f64::MIN_POSITIVE,
            relative_residual: -f64::MIN_POSITIVE,
            window_reduction: f64::MAX,
            reduction_per_100: f64::MIN,
            projected_iterations: usize::MAX,
            limit: usize::MAX - 1,
            tolerance: f64::MIN_POSITIVE,
            idle_replacements,
        };
        stall_message(report, usize::MAX, f64::MAX)
    });
    let held = plate(4, 3, 0.5, |i, _, _| i == 0);
    let arrays = super::super::CsrArrays::of(&held.matrix);
    let endings = [
        StopFlag::PreconditionerFailure,
        StopFlag::Breakdown,
        StopFlag::MaxIterations,
    ]
    .map(|flag| {
        let report = KrylovReport {
            flag,
            iterations: usize::MAX,
            relative_residual: -f64::MIN_POSITIVE,
            residual_norm: f64::MAX,
            rhs_norm: f64::MAX,
            residual_history: Vec::new(),
            restart_position: None,
            operator_applications: 0,
            preconditioner_applications: 0,
            spectrum: None,
            stall: None,
        };
        diagnose(arrays.view(), None, 3, &report, usize::MAX).expect("an unconverged solve")
    });
    stalls.into_iter().chain(endings).collect()
}

#[test]
fn every_direct_fallback_message_fits_its_reserved_room_uncut() {
    let diagnoses = longest_fallback_diagnoses();
    for kind in [
        IterativeSolveStall::PreconditionerBreakdown,
        IterativeSolveStall::Diverged,
        IterativeSolveStall::Stagnated,
        IterativeSolveStall::ToleranceOutOfReach,
        IterativeSolveStall::IterationLimit,
    ] {
        assert!(kind.admits_direct_fallback());
        assert!(diagnoses.iter().any(|diagnosis| diagnosis.kind == kind));
    }
    for diagnosis in &diagnoses {
        let message = direct_fallback_warning(diagnosis).message;
        assert!(message.len() <= DIRECT_FALLBACK_MESSAGE_BYTES);
        assert!(
            message.ends_with("solved the system instead"),
            "cut: {message}"
        );
    }
}

#[test]
fn an_overlong_direct_fallback_message_is_cut_between_characters() {
    // Three-byte characters at each alignment, so the limit falls inside one of them.
    for lead in ["", "a", "ab"] {
        let diagnosis = StallDiagnosis {
            kind: IterativeSolveStall::Stagnated,
            message: format!("{lead}{}", "‖".repeat(DIRECT_FALLBACK_MESSAGE_BYTES)),
        };
        let message = direct_fallback_warning(&diagnosis).message;
        assert!(message.len() <= DIRECT_FALLBACK_MESSAGE_BYTES);
        assert!(message.len() > DIRECT_FALLBACK_MESSAGE_BYTES - '‖'.len_utf8());
        assert!(format!("FEA_SOLVER_STAGNATED: {}", diagnosis.message).starts_with(&message));
    }
}
