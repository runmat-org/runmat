//! Relaxed vector fitting (Gustavsen and Semlyen, IEEE T-PWRD 14(3), 1999; Gustavsen,
//! T-PWRD 21(3), 2006) with the fast per-entry QR reduction (Deschrijver et al., IEEE
//! MWCL 18(6), 2008).
use super::super::{c64, invalid, FullWaveError};
use super::largest_difference;
use super::linalg::{least_squares, Dense};
use runmat_sparse_solvers::dense::general_eigen;

const TAU: f64 = 2.0 * std::f64::consts::PI;
const POLE_ITERATIONS: usize = 12;

/// Pole-residue model of an S-matrix. Frequencies are scaled by `scale_rad_per_s`.
#[derive(Debug, Clone, PartialEq)]
pub struct RationalNetwork {
    pub(super) scale_rad_per_s: f64,
    pub(super) poles: Poles,
    pub(super) ports: usize,
    /// Real coefficients per entry (row-major ports × ports): one per state, then D.
    pub(super) coefficients: Vec<Vec<f64>>,
}

/// Stable poles in scaled units. A pair stands for p and p*, p = re + i·im, im > 0.
#[derive(Debug, Clone, PartialEq, Default)]
pub(super) struct Poles {
    pub real: Vec<f64>,
    pub pairs: Vec<[f64; 2]>,
}

impl Poles {
    pub fn order(&self) -> usize {
        self.real.len() + 2 * self.pairs.len()
    }

    /// Real-coefficient partial-fraction basis at s = iω: 1/(s − p) for a real pole;
    /// 1/(s − p) + 1/(s − p*) and i/(s − p) − i/(s − p*) for a pair.
    pub fn basis(&self, omega: f64) -> Vec<c64> {
        let s = c64::new(0.0, omega);
        let mut out: Vec<c64> = self.real.iter().map(|&p| (s - p).inv()).collect();
        for &[re, im] in &self.pairs {
            let a = (s - c64::new(re, im)).inv();
            let b = (s - c64::new(re, -im)).inv();
            out.push(a + b);
            out.push(c64::new(0.0, 1.0) * (a - b));
        }
        out
    }

    /// Weakly damped pairs spread over the band, with one real pole for an odd order.
    fn spread(order: usize, low: f64, high: f64) -> Self {
        let pairs = order / 2;
        Self {
            real: if order % 2 == 1 {
                vec![-0.5 * (low + high)]
            } else {
                vec![]
            },
            pairs: (0..pairs)
                .map(|k| {
                    let x = (k as f64 + 0.5) / pairs as f64;
                    let im = low + (high - low) * x;
                    [-0.01 * im, im]
                })
                .collect(),
        }
    }
}

impl RationalNetwork {
    pub fn order(&self) -> usize {
        self.poles.order()
    }

    /// Poles in rad/s, conjugates listed separately. Every real part is negative.
    pub fn poles_rad_per_s(&self) -> Vec<c64> {
        let w = self.scale_rad_per_s;
        let real = self.poles.real.iter().map(|&p| c64::new(p * w, 0.0));
        let pairs = self
            .poles
            .pairs
            .iter()
            .flat_map(|&[re, im]| [c64::new(re * w, im * w), c64::new(re * w, -im * w)]);
        real.chain(pairs).collect()
    }

    /// S-matrix at one frequency.
    pub fn evaluate(&self, frequency_hz: f64) -> Vec<Vec<c64>> {
        self.at_scaled(TAU * frequency_hz / self.scale_rad_per_s)
    }

    pub(super) fn at_scaled(&self, omega: f64) -> Vec<Vec<c64>> {
        let basis = self.poles.basis(omega);
        (0..self.ports)
            .map(|i| {
                (0..self.ports)
                    .map(|j| {
                        let c = &self.coefficients[i * self.ports + j];
                        basis
                            .iter()
                            .zip(c)
                            .fold(c64::new(c[basis.len()], 0.0), |sum, (b, c)| sum + b * *c)
                    })
                    .collect()
            })
            .collect()
    }
}

struct Samples {
    scale: f64,
    omega: Vec<f64>,
    ports: usize,
    /// Per entry (row-major), one value per frequency.
    entries: Vec<Vec<c64>>,
}

impl Samples {
    fn new(frequencies: &[f64], data: &[Vec<Vec<c64>>]) -> Result<Self, FullWaveError> {
        let ports = data.first().map_or(0, Vec::len);
        if ports == 0
            || data.len() != frequencies.len()
            || data
                .iter()
                .any(|m| m.len() != ports || m.iter().any(|r| r.len() != ports))
        {
            return Err(invalid(
                "a rational fit needs one square S-matrix per frequency",
            ));
        }
        let scale = TAU * frequencies.iter().fold(0.0_f64, |a, &b| a.max(b));
        Ok(Self {
            scale,
            omega: frequencies.iter().map(|f| TAU * f / scale).collect(),
            ports,
            entries: (0..ports * ports)
                .map(|e| data.iter().map(|m| m[e / ports][e % ports]).collect())
                .collect(),
        })
    }

    /// Largest order whose residues and shared denominator the samples determine.
    fn largest_order(&self) -> usize {
        let equations = 2 * self.omega.len();
        let entries = self.entries.len();
        (1..equations)
            .take_while(|n| n + 1 < equations && entries * (equations - n - 1) >= n + 1)
            .last()
            .unwrap_or(1)
            // Past this the residue fit has no redundancy left to expose a bad model.
            .min(equations * 2 / 3)
    }

    fn band(&self) -> (f64, f64) {
        self.omega
            .iter()
            .fold((f64::INFINITY, 0.0), |(a, b), &w| (a.min(w), b.max(w)))
    }
}

/// Lowest order that fits every sample ten times tighter than `tolerance`, or the best
/// fit the samples allow.
pub(super) fn best_fit(
    frequencies: &[f64],
    data: &[Vec<Vec<c64>>],
    tolerance: f64,
) -> Result<RationalNetwork, FullWaveError> {
    let samples = Samples::new(frequencies, data)?;
    let mut best: Option<(f64, RationalNetwork)> = None;
    for order in 1..=samples.largest_order() {
        let network = fit_order(&samples, order)?;
        let error = deviation(&network, frequencies, data);
        if best.as_ref().is_none_or(|(e, _)| error < *e) {
            best = Some((error, network));
        }
        if error < 0.1 * tolerance {
            break;
        }
    }
    best.map(|(_, network)| network)
        .ok_or_else(|| invalid("a rational fit needs at least two frequencies"))
}

/// A competing model: one order more, or one less when the samples allow no more.
pub(super) fn rival_fit(
    frequencies: &[f64],
    data: &[Vec<Vec<c64>>],
    order: usize,
) -> Result<RationalNetwork, FullWaveError> {
    let samples = Samples::new(frequencies, data)?;
    let rival = if order < samples.largest_order() {
        order + 1
    } else {
        order.saturating_sub(1).max(1)
    };
    fit_order(&samples, rival)
}

fn deviation(network: &RationalNetwork, frequencies: &[f64], data: &[Vec<Vec<c64>>]) -> f64 {
    frequencies
        .iter()
        .zip(data)
        .map(|(&f, s)| largest_difference(&network.evaluate(f), s))
        .fold(0.0, f64::max)
}

fn fit_order(samples: &Samples, order: usize) -> Result<RationalNetwork, FullWaveError> {
    let (low, high) = samples.band();
    let mut poles = Poles::spread(order, low, high);
    for _ in 0..POLE_ITERATIONS {
        poles = relocate(samples, &poles)?;
    }
    let coefficients = residues(samples, &poles);
    Ok(RationalNetwork {
        scale_rad_per_s: samples.scale,
        poles,
        ports: samples.ports,
        coefficients,
    })
}

/// One relocation: fit σ(s) S(s) and σ(s) with the current poles, then move the poles to
/// the zeros of σ.
fn relocate(samples: &Samples, poles: &Poles) -> Result<Poles, FullWaveError> {
    let n = poles.order();
    let k = samples.omega.len();
    let bases: Vec<Vec<c64>> = samples.omega.iter().map(|&w| poles.basis(w)).collect();
    // Shared unknowns: n residues of σ and its constant term.
    let kept_rows = (2 * k).saturating_sub(n + 1).min(n + 1);
    let mut stacked = Dense::zeros(samples.entries.len() * kept_rows + 1, n + 1);
    let mut target = vec![0.0; stacked.rows];
    let mut size = 0.0;
    for (e, entry) in samples.entries.iter().enumerate() {
        let mut block = Dense::zeros(2 * k, 2 * (n + 1));
        for (row, (basis, &h)) in bases.iter().zip(entry).enumerate() {
            size += h.norm_sqr();
            for part in 0..2 {
                let pick = |z: c64| if part == 0 { z.re } else { z.im };
                let r = block.row_mut(2 * row + part);
                for (j, &b) in basis.iter().enumerate() {
                    r[j] = pick(b);
                    r[n + 1 + j] = -pick(h * b);
                }
                r[n] = if part == 0 { 1.0 } else { 0.0 };
                r[2 * n + 1] = -pick(h);
            }
        }
        block.householder(2 * (n + 1));
        for row in 0..kept_rows {
            for column in 0..=n {
                stacked.row_mut(e * kept_rows + row)[column] =
                    block.get(n + 1 + row, n + 1 + column);
            }
        }
    }
    // Relaxed normalization: the mean of Re σ over the samples is one.
    let weight = size.sqrt().max(1e-300) / k as f64;
    let last = stacked.rows - 1;
    for basis in &bases {
        let r = stacked.row_mut(last);
        for (j, b) in basis.iter().enumerate() {
            r[j] += weight * b.re;
        }
        r[n] += weight;
    }
    target[last] = weight * k as f64;
    let x = least_squares(&stacked, &target);
    let d = if x[n].abs() < 1e-8 {
        1e-8_f64.copysign(x[n])
    } else {
        x[n]
    };
    // Zeros of σ: eigenvalues of A − b cᵀ/d in the real block form of the pole set.
    let mut a = vec![c64::new(0.0, 0.0); n * n];
    let mut b = vec![0.0; n];
    for (i, &p) in poles.real.iter().enumerate() {
        a[i * n + i] = c64::new(p, 0.0);
        b[i] = 1.0;
    }
    for (pair, &[re, im]) in poles.pairs.iter().enumerate() {
        let i = poles.real.len() + 2 * pair;
        a[i * n + i] = c64::new(re, 0.0);
        a[(i + 1) * n + i + 1] = c64::new(re, 0.0);
        a[(i + 1) * n + i] = c64::new(im, 0.0); // row i, column i + 1
        a[i * n + i + 1] = c64::new(-im, 0.0); // row i + 1, column i
        b[i] = 2.0;
    }
    for column in 0..n {
        for row in 0..n {
            a[column * n + row] -= b[row] * x[column] / d;
        }
    }
    let (zeros, _) = general_eigen(&a, n).map_err(|e| FullWaveError::Solve(e.to_string()))?;
    Ok(stable_poles(&zeros, n))
}

/// Reflect unstable values into the left half plane and restore exact conjugate symmetry.
fn stable_poles(values: &[c64], order: usize) -> Poles {
    let mut out = Poles::default();
    // Keep a pole off the axis, where the basis would be singular at a sample.
    let damp = |re: f64, size: f64| -re.abs().max(1e-9 * size.max(1e-9));
    let mut complex: Vec<c64> = Vec::new();
    for z in values {
        let size = z.norm();
        if z.im.abs() <= 1e-9 * size {
            out.real.push(damp(z.re, size));
        } else if z.im > 0.0 {
            complex.push(*z);
        }
    }
    complex.sort_by(|a, b| a.im.total_cmp(&b.im));
    for z in complex {
        out.pairs.push([damp(z.re, z.norm()), z.im]);
    }
    out.real.sort_by(f64::total_cmp);
    // Rounding can split a pair unevenly between the two lists.
    while out.order() > order && !out.real.is_empty() {
        out.real.pop();
    }
    while out.order() < order {
        let previous = out.real.last().copied().unwrap_or(-1.0);
        out.real.push(1.1 * previous);
    }
    out
}

/// Residues and constant term of every entry for fixed poles.
fn residues(samples: &Samples, poles: &Poles) -> Vec<Vec<f64>> {
    let n = poles.order();
    let k = samples.omega.len();
    let mut matrix = Dense::zeros(2 * k, n + 1);
    for (row, &w) in samples.omega.iter().enumerate() {
        for (j, b) in poles.basis(w).into_iter().enumerate() {
            matrix.row_mut(2 * row)[j] = b.re;
            matrix.row_mut(2 * row + 1)[j] = b.im;
        }
        matrix.row_mut(2 * row)[n] = 1.0;
    }
    samples
        .entries
        .iter()
        .map(|entry| {
            let rhs: Vec<f64> = entry.iter().flat_map(|h| [h.re, h.im]).collect();
            least_squares(&matrix, &rhs)
        })
        .collect()
}
