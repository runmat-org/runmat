//! The stable distribution S(alpha, beta, gamma, delta; 0) for `mle`.
//!
//! The parameterization is Nolan's S0, as in the MathWorks stable
//! distribution reference: the characteristic function of the standardized
//! variable `Z = (X - delta) / gamma` is
//! `exp(-|t|^a [1 + i b sign(t) tan(pi a / 2) (|t|^(1-a) - 1)])` for
//! `a != 1` and `exp(-|t| [1 + i b (2/pi) sign(t) log|t|])` for `a = 1`.
//!
//! The density and distribution function have no closed form. They are the
//! inversion integral of that characteristic function,
//! `f(z) = (1/pi) int_0^Inf exp(-t^a) cos(z t + b tan(pi a/2) (t - t^a)) dt`,
//! evaluated after Nolan's (1997) change of contour, which turns the
//! oscillating integral into a smooth integral over `theta` in
//! `(-theta0, pi/2)` (the direct integration method the reference names).
//! The integrand peaks where `(z - zeta)^(a/(a-1)) V(theta) = 1`; the
//! quadrature splits there. As in the reference, `alpha` within 0.02 of 1 is
//! rounded to 1.

use std::f64::consts::{FRAC_PI_2, PI};

/// Gauss-Kronrod 7/15 nodes and weights on [-1, 1] (non-negative half).
const KRONROD_NODES: [f64; 8] = [
    0.991_455_371_120_812_6,
    0.949_107_912_342_758_5,
    0.864_864_423_359_769_1,
    0.741_531_185_599_394_4,
    0.586_087_235_467_691_1,
    0.405_845_151_377_397_2,
    0.207_784_955_007_898_5,
    0.0,
];
const KRONROD_WEIGHTS: [f64; 8] = [
    0.022_935_322_010_529_22,
    0.063_092_092_629_978_55,
    0.104_790_010_322_250_2,
    0.140_653_259_715_525_9,
    0.169_004_726_639_267_9,
    0.190_350_578_064_785_4,
    0.204_432_940_075_298_9,
    0.209_482_141_084_727_8,
];
const GAUSS_WEIGHTS: [f64; 4] = [
    0.129_484_966_168_869_7,
    0.279_705_391_489_276_7,
    0.381_830_050_505_118_9,
    0.417_959_183_673_469_4,
];

fn kronrod(f: &impl Fn(f64) -> f64, a: f64, b: f64) -> (f64, f64) {
    let center = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let fc = f(center);
    let mut kronrod = KRONROD_WEIGHTS[7] * fc;
    let mut gauss = GAUSS_WEIGHTS[3] * fc;
    for i in 0..7 {
        let dx = half * KRONROD_NODES[i];
        let sum = f(center - dx) + f(center + dx);
        kronrod += KRONROD_WEIGHTS[i] * sum;
        if i % 2 == 1 {
            gauss += GAUSS_WEIGHTS[i / 2] * sum;
        }
    }
    (kronrod * half, ((kronrod - gauss) * half).abs())
}

/// Adaptive Gauss-Kronrod quadrature of a finite, smooth integrand: bisect
/// until each piece meets its share of a 1e-11 relative tolerance, with at
/// most 4000 bisections in all (an integrand whose own values carry noise
/// stops there rather than refining without end).
pub(super) fn integrate(f: &impl Fn(f64) -> f64, a: f64, b: f64) -> f64 {
    fn recurse(
        f: &impl Fn(f64) -> f64,
        a: f64,
        b: f64,
        whole: (f64, f64),
        tolerance: f64,
        budget: &mut usize,
    ) -> f64 {
        let (value, error) = whole;
        if error <= tolerance || *budget == 0 || !value.is_finite() {
            return value;
        }
        *budget -= 1;
        let middle = 0.5 * (a + b);
        let left = kronrod(f, a, middle);
        let right = kronrod(f, middle, b);
        recurse(f, a, middle, left, 0.5 * tolerance, budget)
            + recurse(f, middle, b, right, 0.5 * tolerance, budget)
    }
    if a >= b {
        return 0.0;
    }
    let whole = kronrod(f, a, b);
    let tolerance = (1e-11 * whole.0.abs()).max(1e-300);
    let mut budget = 4000;
    recurse(f, a, b, whole, tolerance, &mut budget)
}

/// `alpha` as the density uses it: within 0.02 of 1 it is 1.
fn effective_alpha(alpha: f64) -> f64 {
    if (alpha - 1.0).abs() < 0.02 {
        1.0
    } else {
        alpha
    }
}

/// Integrals over theta for a standardized point beyond the split point.
struct Contour {
    lower: f64,
    /// log V(theta) + log c, so the pdf integrand is exp(t - e^t).
    t: Box<dyn Fn(f64) -> f64>,
    /// The theta where t = 0 (the integrand peak), if inside the range.
    peak: Option<f64>,
}

impl Contour {
    fn new(lower: f64, t: Box<dyn Fn(f64) -> f64>) -> Self {
        let upper = FRAC_PI_2;
        let (mut a, mut b) = (lower, upper);
        let (ta, tb) = (t(a + 1e-12 * (b - a)), t(b - 1e-12 * (b - a)));
        let peak = if ta.is_nan() || tb.is_nan() || ta.signum() == tb.signum() {
            None
        } else {
            let increasing = tb > ta;
            for _ in 0..100 {
                let m = 0.5 * (a + b);
                let tm = t(m);
                if tm.is_nan() {
                    break;
                }
                if (tm < 0.0) == increasing {
                    a = m;
                } else {
                    b = m;
                }
            }
            Some(0.5 * (a + b))
        };
        Self { lower, t, peak }
    }

    fn integral(&self, g: impl Fn(f64) -> f64) -> f64 {
        let t = &self.t;
        let integrand = |theta: f64| {
            let value = g(t(theta));
            if value.is_finite() {
                value
            } else {
                0.0
            }
        };
        let Some(peak) = self.peak else {
            return integrate(&integrand, self.lower, FRAC_PI_2);
        };
        // The peak can be far narrower than the range (a point close to
        // zeta): panels grow geometrically from the peak, starting at a
        // quarter of its width 1/|t'(peak)|, so every panel resolves it.
        let reach = (peak - self.lower).min(FRAC_PI_2 - peak);
        let step = 1e-4 * reach.max(f64::MIN_POSITIVE);
        let slope = (t(peak + step) - t(peak - step)) / (2.0 * step);
        let width = if slope.is_finite() && slope != 0.0 {
            (1.0 / slope.abs()).min(FRAC_PI_2 - self.lower)
        } else {
            (FRAC_PI_2 - self.lower) / 16.0
        };
        let side = |end: f64| {
            let direction = (end - peak).signum();
            let length = (end - peak).abs();
            let mut total = 0.0;
            let (mut near, mut size) = (0.0, 0.25 * width);
            while near < length {
                let far = (near + size).min(length);
                let (a, b) = (peak + direction * near, peak + direction * far);
                total += integrate(&integrand, a.min(b), a.max(b));
                near = far;
                size *= 2.0;
            }
            total
        };
        side(self.lower) + side(FRAC_PI_2)
    }
}

/// Nolan's V for alpha != 1, as a log.
fn contour_general(alpha: f64, beta: f64, distance: f64) -> Contour {
    let theta0 = (beta * (PI * alpha / 2.0).tan()).atan() / alpha;
    let log_cos = (alpha * theta0).cos().ln() / (alpha - 1.0);
    let exponent = alpha / (alpha - 1.0);
    let log_c = exponent * distance.ln();
    Contour::new(
        -theta0,
        Box::new(move |theta: f64| {
            let cos = theta.cos();
            log_c
                + log_cos
                + exponent * (cos.ln() - (alpha * (theta0 + theta)).sin().ln())
                + (alpha * theta0 + (alpha - 1.0) * theta).cos().ln()
                - cos.ln()
        }),
    )
}

/// Nolan's V for alpha = 1 and beta > 0, as a log.
fn contour_unit(beta: f64, z: f64) -> Contour {
    let log_c = -PI * z / (2.0 * beta);
    Contour::new(
        -FRAC_PI_2,
        Box::new(move |theta: f64| {
            let shifted = FRAC_PI_2 + beta * theta;
            log_c + (2.0 / PI * shifted / theta.cos()).ln() + shifted * theta.tan() / beta
        }),
    )
}

fn pdf_exp(t: f64) -> f64 {
    (t - t.exp()).exp()
}

/// The standardized density f(z; alpha, beta).
pub(super) fn standard_pdf(alpha: f64, beta: f64, z: f64) -> f64 {
    let alpha = effective_alpha(alpha);
    if alpha == 2.0 {
        return (-z * z / 4.0).exp() / (2.0 * PI.sqrt());
    }
    if alpha == 1.0 {
        if beta == 0.0 {
            return 1.0 / (PI * (1.0 + z * z));
        }
        if beta < 0.0 {
            return standard_pdf(1.0, -beta, -z);
        }
        let contour = contour_unit(beta, z);
        return contour.integral(pdf_exp) / (2.0 * beta);
    }
    let zeta = -beta * (PI * alpha / 2.0).tan();
    let distance = z - zeta;
    if distance.abs() <= 1e-10 * zeta.abs().max(1.0) {
        let theta0 = (beta * (PI * alpha / 2.0).tan()).atan() / alpha;
        return super::optimized::log_gamma(1.0 + 1.0 / alpha).exp() * theta0.cos()
            / (PI * (1.0 + zeta * zeta).powf(1.0 / (2.0 * alpha)));
    }
    if distance < 0.0 {
        return standard_pdf(alpha, -beta, -z);
    }
    let contour = contour_general(alpha, beta, distance);
    alpha / (PI * (alpha - 1.0).abs() * distance) * contour.integral(pdf_exp)
}

/// The standardized lower and upper tail probabilities (F(z), 1 - F(z)),
/// each computed without cancellation from the other.
pub(super) fn standard_tails(alpha: f64, beta: f64, z: f64) -> (f64, f64) {
    let alpha = effective_alpha(alpha);
    if alpha == 2.0 {
        let s = z / 2f64.sqrt();
        return (
            crate::builtins::stats::summary::distribution_math::standard_normal_cdf(s),
            crate::builtins::stats::summary::distribution_math::standard_normal_cdf_upper(s),
        );
    }
    if alpha == 1.0 {
        if beta == 0.0 {
            return (1f64.atan2(-z) / PI, 1f64.atan2(z) / PI);
        }
        if beta < 0.0 {
            let (lower, upper) = standard_tails(1.0, -beta, -z);
            return (upper, lower);
        }
        let contour = contour_unit(beta, z);
        let lower = contour.integral(|t| (-t.exp()).exp()) / PI;
        let upper = contour.integral(|t| -(-t.exp()).exp_m1()) / PI;
        return (lower, upper);
    }
    let zeta = -beta * (PI * alpha / 2.0).tan();
    let theta0 = (beta * (PI * alpha / 2.0).tan()).atan() / alpha;
    let distance = z - zeta;
    if distance == 0.0 {
        let lower = (FRAC_PI_2 - theta0) / PI;
        return (lower, (FRAC_PI_2 + theta0) / PI);
    }
    if distance < 0.0 {
        let (lower, upper) = standard_tails(alpha, -beta, -z);
        return (upper, lower);
    }
    let contour = contour_general(alpha, beta, distance);
    let integral = contour.integral(|t| (-t.exp()).exp()) / PI;
    if alpha > 1.0 {
        ((1.0 - integral).max(0.0), integral)
    } else {
        let below = (FRAC_PI_2 - theta0) / PI;
        (
            below + integral,
            ((FRAC_PI_2 + theta0) / PI - integral).max(0.0),
        )
    }
}

/// log f(x; alpha, beta, gamma, delta).
pub(super) fn log_pdf(x: f64, p: &[f64]) -> f64 {
    let &[alpha, beta, gamma, delta] = p else {
        return f64::NAN;
    };
    if !(alpha > 0.0 && alpha <= 2.0 && (-1.0..=1.0).contains(&beta) && gamma > 0.0) {
        return f64::NEG_INFINITY;
    }
    standard_pdf(alpha, beta, (x - delta) / gamma).ln() - gamma.ln()
}

/// (F(x), 1 - F(x)) for S(alpha, beta, gamma, delta; 0).
pub(super) fn tails(x: f64, p: &[f64]) -> (f64, f64) {
    let &[alpha, beta, gamma, delta] = p else {
        return (f64::NAN, f64::NAN);
    };
    if !(alpha > 0.0 && alpha <= 2.0 && (-1.0..=1.0).contains(&beta) && gamma > 0.0) {
        return (f64::NAN, f64::NAN);
    }
    if x == f64::INFINITY {
        return (1.0, 0.0);
    }
    if x == f64::NEG_INFINITY {
        return (0.0, 1.0);
    }
    standard_tails(alpha, beta, (x - delta) / gamma)
}

/// Starting values: delta the median, alpha from the ratio of the 5-95 and
/// 25-75 quantile spreads of the symmetric stable family, gamma from the
/// interquartile range at that alpha, beta 0.
pub(super) fn start(points: &[f64], weights: &[f64]) -> Vec<f64> {
    let mut sorted: Vec<(f64, f64)> = points
        .iter()
        .copied()
        .zip(weights.iter().copied())
        .collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = sorted.iter().map(|(_, w)| w).sum();
    let quantile = |p: f64| {
        let target = p * total;
        let mut cumulative = 0.0;
        for &(x, w) in &sorted {
            cumulative += w;
            if cumulative >= target {
                return x;
            }
        }
        sorted.last().map_or(0.0, |&(x, _)| x)
    };
    let (q05, q25, q50, q75, q95) = (
        quantile(0.05),
        quantile(0.25),
        quantile(0.5),
        quantile(0.75),
        quantile(0.95),
    );
    let iqr = (q75 - q25).max(f64::MIN_POSITIVE);
    let ratio = (q95 - q05) / iqr;
    // Standard symmetric quantile by bisection on the distribution function.
    let standard_quantile = |alpha: f64, p: f64| {
        let (mut lo, mut hi) = (0.0, 1.0);
        while standard_tails(alpha, 0.0, hi).0 < p && hi < 1e12 {
            hi *= 2.0;
        }
        for _ in 0..60 {
            let m = 0.5 * (lo + hi);
            if standard_tails(alpha, 0.0, m).0 < p {
                lo = m;
            } else {
                hi = m;
            }
        }
        0.5 * (lo + hi)
    };
    let mut best = (f64::INFINITY, 2.0, 1.0);
    for step in 0..=15 {
        let alpha = 0.5 + 0.1 * f64::from(step);
        let (u75, u95) = (
            standard_quantile(alpha, 0.75),
            standard_quantile(alpha, 0.95),
        );
        let distance = ((u95 / u75).ln() - ratio.ln()).abs();
        if distance < best.0 {
            best = (distance, alpha, u75);
        }
    }
    let (_, alpha, u75) = best;
    vec![alpha.min(1.99), 0.0, iqr / (2.0 * u75), q50]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The characteristic-function inversion integral itself, by brute
    /// force on a long range (valid where it converges quickly).
    fn inversion(alpha: f64, beta: f64, z: f64) -> f64 {
        let k = beta * (PI * alpha / 2.0).tan();
        let integrand = |t: f64| (-t.powf(alpha)).exp() * (z * t + k * (t - t.powf(alpha))).cos();
        let mut total = 0.0;
        let step = 0.25;
        let mut a = 0.0;
        while a < 60.0 {
            total += integrate(&integrand, a, a + step);
            a += step;
        }
        total / PI
    }

    #[test]
    fn density_matches_the_characteristic_function_inversion() {
        // Points on both sides of zeta and close to it (0.9, -0.4 has
        // zeta = 2.5255), where the theta integrand is narrow.
        for &(alpha, beta) in &[
            (1.5, 0.0),
            (1.5, 0.5),
            (1.2, -0.8),
            (1.8, 1.0),
            (0.8, 0.3),
            (0.9, -0.4),
        ] {
            for &z in &[-3.0, -1.0, -0.2, 0.0, 0.7, 2.0, 2.5, 2.53, 3.0] {
                let nolan = standard_pdf(alpha, beta, z);
                let direct = inversion(alpha, beta, z);
                assert!(
                    (nolan - direct).abs() < 1e-7,
                    "alpha {alpha} beta {beta} z {z}: {nolan} vs {direct}"
                );
            }
        }
    }

    /// Gauss-Kronrod on 0.2-wide panels (each density value is itself a
    /// quadrature, so the outer rule is fixed).
    fn composite(alpha: f64, beta: f64, a: f64, b: f64) -> f64 {
        let panels = ((b - a) / 0.2).ceil() as usize;
        let width = (b - a) / panels as f64;
        (0..panels)
            .map(|i| {
                let lo = a + width * i as f64;
                kronrod(&|z| standard_pdf(alpha, beta, z), lo, lo + width).0
            })
            .sum()
    }

    #[test]
    fn special_cases_and_normalization() {
        // alpha = 2 is N(0, 2); alpha = 1, beta = 0 is Cauchy.
        assert!((standard_pdf(2.0, 0.3, 1.0) - (-0.25f64).exp() / (2.0 * PI.sqrt())).abs() < 1e-15);
        assert!((standard_pdf(1.0, 0.0, 2.0) - 1.0 / (5.0 * PI)).abs() < 1e-15);
        // Levy with location 0 and scale 1 is S(0.5, 1, 1, 1; 0), density sqrt(1/(2 pi)) x^-1.5 exp(-1/(2x)).
        for &x in &[0.3f64, 1.0, 4.0] {
            let levy = (1.0 / (2.0 * PI)).sqrt() * x.powf(-1.5) * (-1.0 / (2.0 * x)).exp();
            let value = log_pdf(x, &[0.5, 1.0, 1.0, 1.0]).exp();
            assert!(
                (value - levy).abs() < 1e-9 * levy.max(1e-3),
                "{x}: {value} vs {levy}"
            );
        }
        assert_eq!(log_pdf(-0.5, &[0.5, 1.0, 1.0, 1.0]), f64::NEG_INFINITY);
        // The density integrates to one and agrees with the distribution function.
        for &(alpha, beta) in &[(1.3, 0.6), (0.9, -0.4), (1.0, 0.7), (1.97, 0.2)] {
            let mass = composite(alpha, beta, -8.0, 8.0);
            let (lo, _) = standard_tails(alpha, beta, -8.0);
            let (_, hi) = standard_tails(alpha, beta, 8.0);
            assert!(
                (mass + lo + hi - 1.0).abs() < 1e-7,
                "{alpha} {beta}: {}",
                mass + lo + hi
            );
            let (f, s) = standard_tails(alpha, beta, 0.4);
            assert!((f + s - 1.0).abs() < 1e-10);
            let partial = composite(alpha, beta, -8.0, 0.4);
            assert!((lo + partial - f).abs() < 1e-7, "{alpha} {beta}");
        }
    }
}
