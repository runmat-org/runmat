//! Validation of the full-wave solver. `transmission_line` runs in the ordinary suite
//! (closed forms on a parallel-plate TEM line); `antenna` holds the qualification cases
//! (dipole, dipole over ground, patch, V09 screen), which are `#[ignore]`d for their run
//! time and run with `--ignored`.
mod antenna;
mod far_field;
mod iterative;
mod loss;
#[cfg(not(target_arch = "wasm32"))]
mod memory;
mod patch;
mod phone;
mod sweeps;
pub(super) mod transmission_line;
mod wave_ports;

/// Every point of a local sweep, none of which may fail.
fn solved_sweep(
    problem: &super::FullWaveProblem,
    frequencies_hz: &[f64],
) -> Vec<super::FullWaveSolution> {
    super::sweep(problem, frequencies_hz, super::SweepOptions::default())
        .unwrap()
        .into_iter()
        .map(Result::unwrap)
        .collect()
}
