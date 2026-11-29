//! Families fitted on the shared likelihood engine through their own density
//! and distribution function: the optimized and continuous closed families
//! when the data are censored or truncated, and the stable family always.
//!
//! The mle reference lists which families accept `Censoring` (and so
//! interval-censored two-column data) and which accept `TruncationBounds`;
//! the others raise `RunMat:mle:InvalidArgument` for such data.

use super::closed_form::{self, ClosedFamily};
use super::optimized::{self, Domain, OptimizedFamily};
use super::{stable, MLE};
use crate::builtins::stats::summary::distribution_math;
use crate::BuiltinResult;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Family {
    Optimized { family: OptimizedFamily, theta: f64 },
    HalfNormal { mu: f64 },
    Rayleigh,
    InverseGaussian,
    Stable,
}

impl Family {
    pub(super) fn closed(family: ClosedFamily, mu: Option<f64>) -> Option<Self> {
        Some(match family {
            ClosedFamily::HalfNormal => Self::HalfNormal {
                mu: mu.unwrap_or(0.0),
            },
            ClosedFamily::Rayleigh => Self::Rayleigh,
            ClosedFamily::InverseGaussian => Self::InverseGaussian,
            _ => return None,
        })
    }

    /// Accepts `Censoring` (and interval-censored data) on the mle page.
    pub(super) fn censoring(self) -> bool {
        match self {
            Self::Optimized { family, .. } => matches!(
                family,
                OptimizedFamily::BirnbaumSaunders
                    | OptimizedFamily::Burr
                    | OptimizedFamily::ExtremeValue
                    | OptimizedFamily::Logistic
                    | OptimizedFamily::LogLogistic
                    | OptimizedFamily::Nakagami
                    | OptimizedFamily::Rician
                    | OptimizedFamily::TLocationScale
            ),
            Self::InverseGaussian => true,
            Self::HalfNormal { .. } | Self::Rayleigh | Self::Stable => false,
        }
    }

    /// Accepts `TruncationBounds` on the mle page.
    pub(super) fn truncation(self) -> bool {
        match self {
            Self::Optimized { family, .. } => !matches!(family, OptimizedFamily::NegativeBinomial),
            _ => true,
        }
    }

    /// Burr and stable fits of truncated, left-censored or interval-censored
    /// data need `Start` (mle page, Start argument).
    pub(super) fn needs_start(self) -> bool {
        matches!(
            self,
            Self::Stable
                | Self::Optimized {
                    family: OptimizedFamily::Burr,
                    ..
                }
        )
    }

    pub(super) fn domains(self) -> Vec<Domain> {
        match self {
            Self::Optimized { family, .. } => family.domains().to_vec(),
            Self::HalfNormal { .. } | Self::Rayleigh => vec![Domain::Positive],
            Self::InverseGaussian => vec![Domain::Positive, Domain::Positive],
            Self::Stable => vec![
                Domain::Between(0.0, 2.0),
                Domain::Between(-1.0, 1.0),
                Domain::Positive,
                Domain::Real,
            ],
        }
    }

    pub(super) fn log_density(self, x: f64, p: &[f64]) -> f64 {
        match (self, p) {
            (Self::Optimized { family, theta }, _) => {
                let value = family.log_density(x - theta, p);
                if value.is_nan() {
                    f64::NEG_INFINITY
                } else {
                    value
                }
            }
            (Self::HalfNormal { mu }, &[sigma]) => {
                if x < mu {
                    return f64::NEG_INFINITY;
                }
                let z = (x - mu) / sigma;
                0.5 * (2.0 / std::f64::consts::PI).ln() - sigma.ln() - 0.5 * z * z
            }
            (Self::Rayleigh, &[b]) => {
                if x < 0.0 {
                    return f64::NEG_INFINITY;
                }
                x.ln() - 2.0 * b.ln() - x * x / (2.0 * b * b)
            }
            (Self::InverseGaussian, &[mu, lambda]) => {
                if x <= 0.0 {
                    return f64::NEG_INFINITY;
                }
                0.5 * (lambda / (2.0 * std::f64::consts::PI * x.powi(3))).ln()
                    - lambda * (x - mu) * (x - mu) / (2.0 * mu * mu * x)
            }
            (Self::Stable, _) => stable::log_pdf(x, p),
            _ => f64::NAN,
        }
    }

    /// (F(x), 1 - F(x)).
    pub(super) fn tails(self, x: f64, p: &[f64]) -> (f64, f64) {
        use distribution_math::{standard_normal_cdf, standard_normal_cdf_upper};
        match (self, p) {
            (Self::Optimized { family, theta }, _) => {
                if x == f64::INFINITY {
                    (1.0, 0.0)
                } else if x == f64::NEG_INFINITY {
                    (0.0, 1.0)
                } else {
                    family.tails(x - theta, p)
                }
            }
            (Self::HalfNormal { mu }, &[sigma]) => {
                if x <= mu {
                    return (0.0, 1.0);
                }
                let z = (x - mu) / sigma;
                (
                    libm::erf(z / std::f64::consts::SQRT_2),
                    2.0 * standard_normal_cdf_upper(z),
                )
            }
            (Self::Rayleigh, &[b]) => {
                if x <= 0.0 {
                    return (0.0, 1.0);
                }
                let log_upper = -x * x / (2.0 * b * b);
                (-log_upper.exp_m1(), log_upper.exp())
            }
            (Self::InverseGaussian, &[mu, lambda]) => {
                if x <= 0.0 {
                    return (0.0, 1.0);
                }
                if x == f64::INFINITY {
                    return (1.0, 0.0);
                }
                let root = (lambda / x).sqrt();
                let (a, b) = (root * (x / mu - 1.0), -root * (x / mu + 1.0));
                // exp(2 lambda / mu) Phi(b), formed in logs to avoid overflow.
                let second = (2.0 * lambda / mu + standard_normal_cdf(b).ln()).exp();
                (
                    (standard_normal_cdf(a) + second).min(1.0),
                    (standard_normal_cdf_upper(a) - second).max(0.0),
                )
            }
            (Self::Stable, _) => stable::tails(x, p),
            _ => (f64::NAN, f64::NAN),
        }
    }

    /// Reject exactly observed values outside the family's support.
    pub(super) fn check_support(self, x: f64) -> BuiltinResult<()> {
        let ok = match self {
            Self::Optimized { family, theta } => {
                let x = x - theta;
                match family {
                    OptimizedFamily::Beta => x > 0.0 && x < 1.0,
                    OptimizedFamily::BirnbaumSaunders
                    | OptimizedFamily::Burr
                    | OptimizedFamily::LogLogistic
                    | OptimizedFamily::Nakagami
                    | OptimizedFamily::Rician => x > 0.0,
                    OptimizedFamily::GeneralizedPareto => x >= 0.0,
                    _ => true,
                }
            }
            Self::HalfNormal { mu } => x >= mu,
            Self::Rayleigh => x >= 0.0,
            Self::InverseGaussian => x > 0.0,
            Self::Stable => true,
        };
        if ok {
            Ok(())
        } else {
            Err(MLE.invalid("data must lie in the support of the distribution"))
        }
    }

    /// The family's own estimate from representative points.
    pub(super) fn start(self, points: &[f64], weights: &[f64]) -> BuiltinResult<Vec<f64>> {
        let poll = || Ok(());
        match self {
            Self::Optimized { family, theta } => {
                let rows = optimized::Rows::new(points, Some(weights), theta, &poll)?;
                Ok(family.start(&rows))
            }
            Self::HalfNormal { mu } => {
                Self::closed_start(ClosedFamily::HalfNormal, points, weights, Some(mu))
            }
            Self::Rayleigh => Self::closed_start(ClosedFamily::Rayleigh, points, weights, None),
            Self::InverseGaussian => {
                Self::closed_start(ClosedFamily::InverseGaussian, points, weights, None)
            }
            Self::Stable => Ok(stable::start(points, weights)),
        }
    }

    fn closed_start(
        family: ClosedFamily,
        points: &[f64],
        weights: &[f64],
        mu: Option<f64>,
    ) -> BuiltinResult<Vec<f64>> {
        let fit = closed_form::fit(
            family,
            closed_form::Observations {
                data: points,
                frequency: Some(weights),
                trials: None,
                mu,
            },
            0.05,
            false,
            &|| Ok(()),
        )?;
        Ok(fit.parameters)
    }
}
