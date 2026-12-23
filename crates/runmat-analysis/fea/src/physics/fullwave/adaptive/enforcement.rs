//! The nearest passive model.
//!
//! S depends linearly on the residues, and σ_max(S) ≤ 1 says that Re(uᴴ S v) ≤ 1 for all
//! unit vectors u and v. The passive residues therefore form a convex set, and the passive
//! model nearest to a fit is a projection onto it. The projection is found with cutting
//! planes (Kelley, J. SIAM 8(4), 1960): every violation of the current model adds the linear
//! constraint of its singular vectors, and the fit is projected again onto all constraints
//! so far. A constraint never excludes a passive model, so the change grows step by step
//! toward the smallest one that works and cannot pass it.
//!
//! A fit is only constrained inside its band. It may use a sharp pole outside the band for
//! the smooth background inside, with a residue no passive network has. Lowering that
//! residue changes the background, so when the fitted poles alone cannot stay within the
//! tolerance, broad poles below and above the band are added to carry it.
use super::super::{c64, FullWaveError};
use super::fit::RationalNetwork;
use super::largest_difference;
use super::linalg::{least_squares, Dense};
use super::passivity::{peaks, singular_values};

/// Constraints ask for σ this far below one, so a finite number of steps reaches one.
const TARGET: f64 = 1.0 - 1e-7;
const MAX_STEPS: usize = 200;
/// Weight of a change at frequencies outside the band against one inside.
const OUT_OF_BAND_WEIGHT: f64 = 1e-5;
/// Broad pole pairs added on each side of the band, tried in turn.
const ADDED_PAIRS: [usize; 4] = [0, 2, 4, 8];

fn is_reciprocal(network: &RationalNetwork) -> bool {
    let n = network.ports;
    let c = &network.coefficients;
    let largest = c.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
    (0..n * n).all(|e| {
        let mirror = &c[(e % n) * n + e / n];
        c[e].iter()
            .zip(mirror)
            .all(|(a, b)| (a - b).abs() <= 1e-9 * largest)
    })
}

/// The size of a residue change: ‖R x‖ for one entry, with R upper triangular. It is the
/// change of S over the band (root mean square) plus a weak term for each coefficient.
struct Metric {
    r: Dense,
    width: usize,
}

impl Metric {
    fn new(network: &RationalNetwork, frequencies: &[f64]) -> Self {
        let states = network.order();
        let width = states + 1;
        let scale = 2.0 * std::f64::consts::PI / network.scale_rad_per_s;
        let samples = 2 * frequencies.len();
        let mut r = Dense::zeros(samples + width, width);
        for (row, f) in frequencies.iter().enumerate() {
            for (j, b) in network.poles.basis(f * scale).into_iter().enumerate() {
                r.row_mut(2 * row)[j] = b.re;
                r.row_mut(2 * row + 1)[j] = b.im;
            }
            r.row_mut(2 * row)[states] = 1.0;
        }
        for j in 0..width {
            let size: f64 = (0..samples).map(|i| r.get(i, j).powi(2)).sum();
            r.row_mut(samples + j)[j] = OUT_OF_BAND_WEIGHT * size.sqrt();
        }
        let mean = 1.0 / (frequencies.len() as f64).sqrt();
        for value in &mut r.values {
            *value *= mean;
        }
        r.householder(width);
        Self { r, width }
    }

    /// R⁻ᵀ g
    fn dual(&self, g: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.width];
        for i in 0..self.width {
            let rest: f64 = (0..i).map(|k| self.r.get(k, i) * y[k]).sum();
            y[i] = (g[i] - rest) / self.r.get(i, i);
        }
        y
    }

    /// R⁻¹ y
    fn primal(&self, y: &[f64]) -> Vec<f64> {
        let mut x = vec![0.0; self.width];
        for i in (0..self.width).rev() {
            let rest: f64 = (i + 1..self.width).map(|k| self.r.get(i, k) * x[k]).sum();
            x[i] = (y[i] - rest) / self.r.get(i, i);
        }
        x
    }
}

/// Half-spaces g·y ≤ b in the metric's coordinates y = R (x − x₀).
#[derive(Default)]
struct Cuts {
    normals: Vec<Vec<f64>>,
    bounds: Vec<f64>,
    multipliers: Vec<f64>,
}

impl Cuts {
    fn push(&mut self, normal: Vec<f64>, bound: f64) {
        // Unit normals keep the multipliers comparable.
        let size = normal.iter().map(|v| v * v).sum::<f64>().sqrt();
        if size > 0.0 {
            self.normals.push(normal.iter().map(|v| v / size).collect());
            self.bounds.push(bound / size);
            self.multipliers.push(0.0);
        }
    }

    /// The point nearest the origin that satisfies every cut. y = −Σ λ g with λ ≥ 0 is
    /// found by the active-set method of Lawson and Hanson (Solving Least Squares
    /// Problems, 1974, chapter 23), started from the multipliers of the last call.
    fn project(&mut self) -> Vec<f64> {
        let count = self.normals.len();
        let dimension = self.normals.first().map_or(0, Vec::len);
        let largest = self.bounds.iter().fold(0.0_f64, |m, b| m.max(b.abs()));
        let mut active: Vec<usize> = (0..count).filter(|&i| self.multipliers[i] > 0.0).collect();
        let mut y = self.point(dimension);
        for _ in 0..20 * (count + 1) {
            let worst = (0..count)
                .filter(|i| !active.contains(i))
                .map(|i| (i, dot(&self.normals[i], &y) - self.bounds[i]))
                .max_by(|a, b| a.1.total_cmp(&b.1));
            match worst {
                Some((i, excess)) if excess > 1e-10 * largest => active.push(i),
                _ => break,
            }
            // Solve the equalities of the active set; step back to the first multiplier
            // that would turn negative and drop it.
            while !active.is_empty() {
                let k = active.len();
                let mut gram = Dense::zeros(k, k);
                for (row, &i) in active.iter().enumerate() {
                    for (column, &j) in active.iter().enumerate() {
                        gram.row_mut(row)[column] = dot(&self.normals[i], &self.normals[j]);
                    }
                }
                let rhs: Vec<f64> = active.iter().map(|&i| -self.bounds[i]).collect();
                let next = least_squares(&gram, &rhs);
                let step = active
                    .iter()
                    .zip(&next)
                    .filter(|(_, z)| **z <= 0.0)
                    .map(|(&i, z)| self.multipliers[i] / (self.multipliers[i] - z))
                    .fold(1.0, f64::min);
                if step >= 1.0 {
                    for (&i, z) in active.iter().zip(&next) {
                        self.multipliers[i] = z.max(0.0);
                    }
                    active.retain(|&i| self.multipliers[i] > 0.0);
                    break;
                }
                let step = if step.is_finite() { step } else { 0.0 };
                let mut smallest = (f64::INFINITY, 0);
                for (at, (&i, z)) in active.iter().zip(&next).enumerate() {
                    self.multipliers[i] += step * (z - self.multipliers[i]);
                    if *z <= 0.0 && self.multipliers[i] < smallest.0 {
                        smallest = (self.multipliers[i], at);
                    }
                }
                let dropped = active.remove(smallest.1);
                self.multipliers[dropped] = 0.0;
            }
            y = self.point(dimension);
        }
        y
    }

    fn point(&self, dimension: usize) -> Vec<f64> {
        let mut y = vec![0.0; dimension];
        for (normal, &z) in self.normals.iter().zip(&self.multipliers) {
            if z > 0.0 {
                for (y, g) in y.iter_mut().zip(normal) {
                    *y -= z * g;
                }
            }
        }
        y
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The same model with `count` broad pole pairs of zero residue on each side of the band.
fn with_added_poles(network: &RationalNetwork, band: [f64; 2], count: usize) -> RationalNetwork {
    let mut out = network.clone();
    let damping = 0.5 / count.max(1) as f64;
    for k in 0..count {
        let x = (k as f64 + 0.5) / count as f64;
        for im in [band[0] * x, band[1] / x] {
            out.poles.pairs.push([-damping * im.max(band[0]), im]);
        }
    }
    let states = out.order();
    for entry in &mut out.coefficients {
        let constant = entry.pop().unwrap_or(0.0);
        entry.resize(states, 0.0);
        entry.push(constant);
    }
    out
}

/// A passive model near `network` over the band spanned by `frequencies`, which must
/// sample the band densely, and its largest change there. Poles are added until the change
/// is within `tolerance`; if none suffices the closest model is returned.
pub(super) fn enforce(
    network: &RationalNetwork,
    frequencies: &[f64],
    tolerance: f64,
) -> Result<(RationalNetwork, f64), FullWaveError> {
    let scale = 2.0 * std::f64::consts::PI / network.scale_rad_per_s;
    let band = [
        frequencies.iter().fold(f64::INFINITY, |a, &b| a.min(b)) * scale,
        frequencies.iter().fold(0.0_f64, |a, &b| a.max(b)) * scale,
    ];
    let mut best: Option<(RationalNetwork, f64)> = None;
    let mut failure = None;
    for count in ADDED_PAIRS {
        let passive = match project(
            &with_added_poles(network, band, count),
            frequencies,
            0.2 * tolerance,
        ) {
            Ok(passive) => passive,
            Err(error) => {
                failure = Some(error);
                continue;
            }
        };
        let change = frequencies
            .iter()
            .map(|&f| largest_difference(&passive.evaluate(f), &network.evaluate(f)))
            .fold(0.0, f64::max);
        if best.as_ref().is_none_or(|(_, least)| change < *least) {
            best = Some((passive, change));
        }
        if change <= tolerance {
            break;
        }
    }
    match (best, failure) {
        (Some(best), _) => Ok(best),
        (None, Some(error)) => Err(error),
        (None, None) => Ok((network.clone(), 0.0)),
    }
}

/// The passive model nearest to `network` with the poles it has. The projection stops at
/// σ_max ≤ 1 + `slack`; dividing the model by σ_max then removes the rest at the cost of an
/// error of at most `slack`. The division ends the search on a lossless network, where σ is
/// one at every frequency and each peak needs its own constraint.
fn project(
    network: &RationalNetwork,
    frequencies: &[f64],
    slack: f64,
) -> Result<RationalNetwork, FullWaveError> {
    let (n, states) = (network.ports, network.order());
    // The nearest model of a reciprocal network is reciprocal. Averaging each constraint
    // with its transpose keeps the intermediate models so too.
    let reciprocal = is_reciprocal(network);
    let metric = Metric::new(network, frequencies);
    let mut cuts = Cuts::default();
    let mut current = network.clone();
    for _ in 0..MAX_STEPS {
        let found = peaks(&current)?;
        let worst = found.iter().map(|v| v.sigma).fold(0.0, f64::max);
        if worst <= 1.0 + slack {
            if worst > 1.0 {
                for value in current.coefficients.iter_mut().flatten() {
                    *value /= worst;
                }
            }
            return Ok(current);
        }
        for peak in found.iter().filter(|v| v.sigma > 1.0) {
            let mut basis = if peak.omega.is_infinite() {
                vec![c64::new(0.0, 0.0); states]
            } else {
                network.poles.basis(peak.omega)
            };
            basis.push(c64::new(1.0, 0.0));
            for v in singular_values(&current, peak.omega)? {
                if v.sigma <= TARGET {
                    continue;
                }
                // Re(uᴴ S v) of the original fit and its gradient in the residues.
                let mut normal = Vec::with_capacity(n * n * basis.len());
                let mut value = 0.0;
                for i in 0..n {
                    for j in 0..n {
                        let mut factor = v.left[i].conj() * v.right[j];
                        if reciprocal {
                            factor = (factor + v.left[j].conj() * v.right[i]) * 0.5;
                        }
                        let gradient: Vec<f64> = basis.iter().map(|b| (factor * b).re).collect();
                        value += dot(&gradient, &network.coefficients[i * n + j]);
                        normal.extend(metric.dual(&gradient));
                    }
                }
                cuts.push(normal, TARGET - value);
            }
        }
        let y = cuts.project();
        for ((entry, original), y) in current
            .coefficients
            .iter_mut()
            .zip(&network.coefficients)
            .zip(y.chunks_exact(metric.width))
        {
            for ((c, c0), dx) in entry.iter_mut().zip(original).zip(metric.primal(y)) {
                *c = c0 + dx;
            }
        }
    }
    Err(FullWaveError::Solve(
        "the rational model could not be made passive; add samples, widen the band, or move de-embedded reference planes back outside the structure".into(),
    ))
}
