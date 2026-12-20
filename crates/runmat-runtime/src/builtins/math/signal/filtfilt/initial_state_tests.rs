use super::*;
use crate::execution::{CpuCooperationBudget, CpuCooperationPolicy};
use runmat_execution::{cancellation::CancellationSource, CancellationReason};
use std::{cell::Cell, num::NonZeroU64, rc::Rc};

fn solve(
    matrix: Vec<Vec<Complex<f64>>>,
    rhs: Vec<Complex<f64>>,
) -> BuiltinResult<Vec<Complex<f64>>> {
    futures::executor::block_on(solve_linear(
        matrix,
        rhs,
        &mut SignalCooperation::new(None, BUILTIN_NAME),
    ))
}

fn state(coeffs: &NormalizedCoefficients) -> BuiltinResult<Vec<Complex<f64>>> {
    futures::executor::block_on(lfilter_zi(
        coeffs,
        &mut SignalCooperation::new(None, BUILTIN_NAME),
    ))
}

#[test]
fn small_nonzero_pivot_remains_admissible_without_fixed_epsilon() {
    let solution = solve(
        vec![vec![Complex::new(1.0e-14, 0.0)]],
        vec![Complex::new(1.0, 0.0)],
    )
    .expect("finite one-state solution");
    assert!((solution[0].re - 1.0e14).abs() <= 1.0);
    assert_eq!(solution[0].im, 0.0);
    let coeffs = NormalizedCoefficients::new(
        &[Complex::new(0.0, 0.0), Complex::new(1.0, 0.0)],
        &[Complex::new(1.0, 0.0), Complex::new(-(1.0 - 1.0e-14), 0.0)],
    )
    .expect("near-unit-root coefficients");
    let state = state(&coeffs).expect("finite near-unit-root initial state");
    assert!(state[0].re.is_finite());
    assert!(state[0].re > 1.0e13);
    let complex = solve(
        vec![vec![Complex::new(1.0e-14, 1.0e-14)]],
        vec![Complex::new(1.0, 1.0)],
    )
    .expect("finite complex initial state");
    assert!((complex[0].re - 1.0e14).abs() <= 1.0);
    assert!(complex[0].im.abs() <= 1.0);
}

#[test]
fn zero_and_nonrepresentable_systems_reject_without_publishing_nan() {
    assert!(solve(
        vec![vec![Complex::new(0.0, 0.0)]],
        vec![Complex::new(1.0, 0.0)],
    )
    .is_err());
    assert!(solve(
        vec![vec![Complex::new(f64::MIN_POSITIVE, 0.0)]],
        vec![Complex::new(f64::MAX, 0.0)],
    )
    .is_err());
}

#[test]
fn multistate_scaled_pivoting_reconstructs_independent_real_and_complex_solutions() {
    let real = solve(
        vec![
            vec![Complex::new(1.0e-14, 0.0), Complex::new(1.0, 0.0)],
            vec![Complex::new(1.0, 0.0), Complex::new(1.0, 0.0)],
        ],
        vec![Complex::new(3.0 + 2.0e-14, 0.0), Complex::new(5.0, 0.0)],
    )
    .expect("two-state real solution");
    assert!((real[0].re - 2.0).abs() < 1.0e-10);
    assert!((real[1].re - 3.0).abs() < 1.0e-10);

    let complex = solve(
        vec![
            vec![Complex::new(1.0e-14, 1.0e-14), Complex::new(0.0, 0.0)],
            vec![Complex::new(0.0, 0.0), Complex::new(2.0, -1.0)],
        ],
        vec![Complex::new(1.0, 1.0), Complex::new(3.0, 1.0)],
    )
    .expect("two-state complex solution");
    assert!((complex[0].re - 1.0e14).abs() <= 1.0);
    assert!(complex[0].im.abs() <= 1.0);
    assert!((complex[1].re - 1.0).abs() < 1.0e-12);
    assert!((complex[1].im - 1.0).abs() < 1.0e-12);
}

#[test]
fn quadratic_workspace_overflow_is_a_structured_internal_error() {
    let impossible = NormalizedCoefficients {
        b: Vec::new(),
        a: Vec::new(),
        order: usize::MAX,
        state_len: usize::MAX,
    };
    let error = state(&impossible).expect_err("checked square size before indexing");
    assert_eq!(error.identifier(), FILTFILT_ERROR_INTERNAL.identifier);
    assert_eq!(error.gpu_gather_retry, GpuGatherRetry::Never);
}

#[test]
fn initial_state_solver_observes_invocation_cancellation_after_work() {
    let coeffs = NormalizedCoefficients::new(
        &[
            Complex::new(0.0, 0.0),
            Complex::new(1.0, 0.0),
            Complex::new(0.0, 0.0),
        ],
        &[
            Complex::new(1.0, 0.0),
            Complex::new(-0.5, 0.0),
            Complex::new(0.2, 0.0),
        ],
    )
    .unwrap();
    let source = Rc::new(CancellationSource::new());
    let turns = Rc::new(Cell::new(0));
    let cancelled = source.clone();
    let observed = turns.clone();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(9).unwrap()),
        source.token(),
        move || {
            observed.set(observed.get() + 1);
            cancelled.cancel(CancellationReason::User);
            Box::pin(async { Ok(()) })
        },
    );
    let error = futures::executor::block_on(lfilter_zi(
        &coeffs,
        &mut SignalCooperation::with_budget(budget, BUILTIN_NAME),
    ))
    .expect_err("cancelled invocation must not publish initial state");
    assert_eq!(turns.get(), 1);
    assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
    assert_eq!(error.gpu_gather_retry, GpuGatherRetry::Never);
}
