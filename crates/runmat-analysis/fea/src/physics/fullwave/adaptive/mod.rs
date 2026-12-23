//! Adaptive frequency sweep: a rational model of the S-matrix from as few full solves as
//! the band needs.
//!
//! The model is S(s) = D + Σ R_k/(s − p_k), s = iω, with one set of poles for all entries.
//! Poles are real or in conjugate pairs with matching residues, so the impulse response is
//! real. Every pole lies in the left half plane, so it is causal. `RationalNetwork` can
//! also be made passive, σ_max(S) ≤ 1 at every frequency (`passivity`).
//!
//! Sampling is greedy. Two fits of different order are compared over the band, and the
//! next solve goes where they differ most. The solve there measures the error of the model
//! that had not seen it. The sweep ends when `checks` such solves in a row agree with the
//! model within `tolerance`. The reported error is that measured one. It is evidence, not
//! a mathematical bound: a resonance much narrower than the sample spacing that affects no
//! sample can still be missed, and `initial_samples` is the control for it.
mod enforcement;
mod fit;
mod linalg;
mod passivity;
#[cfg(test)]
mod tests;

pub use fit::RationalNetwork;
pub use passivity::PassivityReport;

use super::{
    c64, invalid, FullWaveError, FullWaveProblem, FullWaveSweepPoint, PerFrequency, SweepOptions,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveSweepOptions {
    /// Largest accepted |S_model − S_solve| of any entry at a point the model has not seen.
    pub tolerance: f64,
    /// Equally spaced solves, band edges included, before the first fit.
    pub initial_samples: usize,
    /// Consecutive unseen solves that must meet the tolerance.
    pub checks: usize,
    pub max_samples: usize,
    /// Make the model passive at every frequency after the fit.
    pub enforce_passivity: bool,
    /// How the full solves run.
    pub sweep: SweepOptions,
}

impl Default for AdaptiveSweepOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-3,
            initial_samples: 5,
            checks: 2,
            max_samples: 40,
            enforce_passivity: true,
            sweep: SweepOptions::default(),
        }
    }
}

/// Outcome of `adaptive_fit`.
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveFit {
    /// The band-limited model, passive when that was requested.
    pub network: RationalNetwork,
    /// Solved frequencies in the order they were chosen.
    pub sampled_hz: Vec<f64>,
    /// Frequencies whose solve failed. The model is fitted to the others, and each failure
    /// counts against `max_samples`.
    pub failed: Vec<(f64, FullWaveError)>,
    /// (frequency, largest entry error) of the model at each point before it was added.
    pub measured_errors: Vec<(f64, f64)>,
    /// Largest entry deviation of the final model from any solved point, or from the model
    /// before passivity enforcement anywhere in the band, whichever is larger.
    pub residual: f64,
    /// True when the tolerance was met within `max_samples`.
    pub converged: bool,
    pub passivity: PassivityReport,
}

/// A solved sweep with its model.
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveSweep {
    /// Every full solve, in increasing frequency.
    pub points: Vec<FullWaveSweepPoint>,
    pub fit: AdaptiveFit,
}

/// Points at which competing fits are compared.
const SCAN_POINTS: usize = 801;
/// Points across the band at which passivity enforcement limits its change.
const ENFORCEMENT_POINTS: usize = 201;

/// Sweep `[start_hz, stop_hz]` adaptively with full solves of `problem`.
pub fn adaptive_sweep(
    problem: &FullWaveProblem,
    start_hz: f64,
    stop_hz: f64,
    options: &AdaptiveSweepOptions,
) -> Result<AdaptiveSweep, FullWaveError> {
    let mut points = Vec::new();
    let mut solver = super::FrequencySolver::new(problem, options.sweep)?;
    let fit = adaptive_fit(start_hz, stop_hz, options, |frequencies| {
        solver
            .solve_each(frequencies, |solution| solution.summary())
            .into_iter()
            .map(|point| {
                point.map(|point| {
                    points.push(point.clone());
                    point.s
                })
            })
            .collect()
    })?;
    points.sort_by(|a: &FullWaveSweepPoint, b| a.frequency_hz.total_cmp(&b.frequency_hz));
    Ok(AdaptiveSweep { points, fit })
}

/// Adaptive rational fit of any S-matrix source. `solve` returns one matrix per frequency
/// it is given. A failed frequency is recorded and left out of the fit; the call fails when
/// fewer than three initial samples remain.
pub fn adaptive_fit(
    start_hz: f64,
    stop_hz: f64,
    options: &AdaptiveSweepOptions,
    mut solve: impl FnMut(&[f64]) -> PerFrequency<Vec<Vec<c64>>>,
) -> Result<AdaptiveFit, FullWaveError> {
    if !(start_hz.is_finite() && stop_hz.is_finite() && start_hz > 0.0 && stop_hz > start_hz) {
        return Err(invalid("an adaptive sweep needs 0 < start < stop"));
    }
    if options.initial_samples < 3
        || options.max_samples < options.initial_samples
        || options.checks == 0
        || !(options.tolerance.is_finite() && options.tolerance > 0.0)
    {
        return Err(invalid(
            "an adaptive sweep needs at least 3 initial samples, max_samples >= initial_samples, checks >= 1 and a positive tolerance",
        ));
    }
    let width = stop_hz - start_hz;
    let at = |i: usize, n: usize| start_hz + width * i as f64 / (n - 1) as f64;
    let initial: Vec<f64> = (0..options.initial_samples)
        .map(|i| at(i, options.initial_samples))
        .collect();
    let (mut sampled, mut data) = (Vec::new(), Vec::new());
    let mut failed: Vec<(f64, FullWaveError)> = Vec::new();
    for (&frequency, result) in initial.iter().zip(solve(&initial)) {
        match result {
            Ok(s) => {
                sampled.push(frequency);
                data.push(s);
            }
            Err(error) => failed.push((frequency, error)),
        }
    }
    if sampled.len() < 3 {
        let (_, error) = failed.swap_remove(0);
        return Err(error);
    }
    let scan: Vec<f64> = (0..SCAN_POINTS).map(|i| at(i, SCAN_POINTS)).collect();
    let mut errors: Vec<(f64, f64)> = Vec::new();
    let mut in_a_row = 0;
    let mut network = fit::best_fit(&sampled, &data, options.tolerance)?;
    while in_a_row < options.checks && sampled.len() + failed.len() < options.max_samples {
        let rival = fit::rival_fit(&sampled, &data, network.order())?;
        let clearance = 0.25 * width / sampled.len() as f64;
        let next = scan
            .iter()
            .copied()
            .filter(|f| {
                let mut tried = sampled.iter().chain(failed.iter().map(|(g, _)| g));
                tried.all(|g| (f - g).abs() > 1e-9 * width)
            })
            .map(|f| {
                let gap = sampled
                    .iter()
                    .map(|g| (f - g).abs())
                    .fold(f64::INFINITY, f64::min);
                // Agreement next to a sample says little, so weigh the distance to it.
                let weight = (gap / clearance).min(1.0);
                (
                    f,
                    weight * largest_difference(&network.evaluate(f), &rival.evaluate(f)),
                )
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(f, _)| f)
            .ok_or_else(|| FullWaveError::Solve("the adaptive sweep ran out of points".into()))?;
        let solved = match solve(&[next]).pop() {
            Some(Ok(solved)) => solved,
            Some(Err(error)) => {
                failed.push((next, error));
                continue;
            }
            None => return Err(FullWaveError::Solve("the sweep returned no point".into())),
        };
        let error = largest_difference(&network.evaluate(next), &solved);
        errors.push((next, error));
        in_a_row = if error <= options.tolerance {
            in_a_row + 1
        } else {
            0
        };
        sampled.push(next);
        data.push(solved);
        network = fit::best_fit(&sampled, &data, options.tolerance)?;
    }
    let mut change = 0.0;
    if options.enforce_passivity {
        let band: Vec<f64> = (0..ENFORCEMENT_POINTS)
            .map(|i| at(i, ENFORCEMENT_POINTS))
            .collect();
        (network, change) = enforcement::enforce(&network, &band, 0.5 * options.tolerance)?;
    }
    let residual = sampled
        .iter()
        .zip(&data)
        .map(|(&f, s)| largest_difference(&network.evaluate(f), s))
        .fold(change, f64::max);
    let passivity = passivity::assess(&network)?;
    Ok(AdaptiveFit {
        network,
        sampled_hz: sampled,
        failed,
        measured_errors: errors,
        residual,
        converged: in_a_row >= options.checks && residual <= options.tolerance,
        passivity,
    })
}

pub(super) fn largest_difference(a: &[Vec<c64>], b: &[Vec<c64>]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).norm())
        .fold(0.0, f64::max)
}
