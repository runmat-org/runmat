//! The iterative method searches the return frontier; the direct method
//! solves and certifies a single original quadratic risk cap per target.

use super::*;
use moments::CovarianceKind;
#[path = "risk/direct.rs"]
mod direct;

pub(super) async fn sample_direct(
    model: &mut Model<'_>,
    targets: &[f64],
    products: usize,
    work: &mut Work<'_>,
) -> BuiltinResult<(Vec<f64>, bool)> {
    direct::sample(model, targets, products, work).await
}

pub(super) enum Method {
    Direct,
    Iterative,
}

impl Method {
    pub(super) fn parse(options: FunctionArgumentView<'_>, work: &Work<'_>) -> BuiltinResult<Self> {
        const METHOD: &str = "Method must be direct or iterative";
        if options.is_empty() {
            return Ok(Self::Direct);
        }
        if options.len() != 2 || !is_text(&options[0]) || !is_text(&options[1]) {
            return Err(invalid(METHOD));
        }
        let text = |value| {
            crate::call::argument_text::convert_captured(value, work.runtime, &work.captured)
        };
        if !text(&options[0])?.as_str().eq_ignore_ascii_case("Method") {
            return Err(invalid(METHOD));
        }
        let method = text(&options[1])?;
        if method.as_str().eq_ignore_ascii_case("iterative") {
            Ok(Self::Iterative)
        } else if method.as_str().eq_ignore_ascii_case("direct") {
            Ok(Self::Direct)
        } else {
            Err(invalid(METHOD))
        }
    }
}

struct Measured {
    weights: Vec<f64>,
    risk: f64,
    net: f64,
}

impl Measured {
    async fn new(
        weights: Vec<f64>,
        model: &Model<'_>,
        kind: CovarianceKind,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Self> {
        let risk = evaluation::measure_risk(&weights, model.covariance, kind, work).await?;
        let net = model.measured_return(&weights, None, work).await?;
        Ok(Self { weights, risk, net })
    }
}

pub(super) async fn sample(
    model: &mut Model<'_>,
    targets: &[f64],
    work: &mut Work<'_>,
) -> BuiltinResult<(Vec<f64>, bool)> {
    let count = model.feasible.count;
    let len = count
        .checked_mul(targets.len())
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let mut output = backing(len, work.runtime)?;
    let Endpoints {
        min,
        max,
        upper_return,
        fixed_return,
        kind,
        risk_tolerance,
        return_tolerance,
    } = endpoints(model, work).await?;
    let (Some(max), Some(upper_return)) = (max, upper_return) else {
        return Err(failure(
            "Unverified",
            "iterative search needs a certified upper endpoint",
        ));
    };
    let search = Search {
        min: &min,
        upper_return,
        kind,
        risk_tolerance,
        return_tolerance,
    };
    let mut clamped = false;
    let maximum_risk = if fixed_return { min.risk } else { max.risk };
    for &target in targets {
        work.check()?;
        clamped |= target < min.risk || target > maximum_risk;
        if target < min.risk || fixed_return {
            // Below-range requests use the already certified minimum. A
            // search at its rounded risk can accept a different point.
            // If the minimum already attains maximum return, it is the
            // only efficient endpoint.
            append_weights(&mut output, &min.weights, work).await?;
        } else if target >= max.risk {
            append_weights(&mut output, &max.weights, work).await?;
        } else if let Some(point) = search.at(model, target, work).await? {
            append_weights(&mut output, &point.weights, work).await?;
        } else {
            append_weights(&mut output, &min.weights, work).await?;
        }
    }
    Ok((output, clamped))
}

struct Endpoints {
    min: Measured,
    max: Option<Measured>,
    upper_return: Option<f64>,
    fixed_return: bool,
    kind: CovarianceKind,
    risk_tolerance: f64,
    return_tolerance: f64,
}

async fn endpoints(model: &mut Model<'_>, work: &mut Work<'_>) -> BuiltinResult<Endpoints> {
    endpoints_with_envelope(model, None, work).await
}

async fn endpoints_with_envelope(
    model: &mut Model<'_>,
    capped: Option<(&RiskHoldingEnvelope, Option<Vec<f64>>)>,
    work: &mut Work<'_>,
) -> BuiltinResult<Endpoints> {
    let envelope = capped.as_ref().map(|(envelope, _)| *envelope);
    let count = model.feasible.count;
    let (risk_tolerance, return_tolerance) = qp::readback_tolerances(&mut work.cooperation).await?;
    work.check()?;
    // This QP certifies the original covariance as well as the minimum.
    let min_weights = model.minimum_in_enclosure(None, envelope, work).await?;
    let kind = if moments::diagonal_covariance(model.covariance, count, work).await? {
        CovarianceKind::Diagonal
    } else {
        CovarianceKind::Correlated
    };
    let min = Measured::new(min_weights, model, kind, work).await?;
    let max_weights = match capped {
        Some((_, max)) => max,
        None => Some(model.maximum(work).await?),
    };
    let Some(max_weights) = max_weights else {
        return Ok(Endpoints {
            min,
            max: None,
            upper_return: None,
            fixed_return: false,
            kind,
            risk_tolerance,
            return_tolerance,
        });
    };
    let max = Measured::new(max_weights, model, kind, work).await?;
    if min.risk > max.risk || min.net > max.net {
        return Err(failure(
            "Unverified",
            "the certified frontier endpoints have reversed risks or returns",
        ));
    }
    let upper_return = max.net;
    let fixed_return = min.net == upper_return;
    let max = if !fixed_return && min.risk != max.risk {
        // A maximum-return LP can choose any point on its optimal face.
        // The efficient end of that face is the minimum-risk QP at that
        // return. Keep the original LP upper bound for subsequent searches.
        let weights = model
            .minimum_in_enclosure(Some((upper_return, &min.weights)), envelope, work)
            .await?;
        let efficient = Measured::new(weights, model, kind, work).await?;
        if (efficient.net - upper_return).abs() > return_tolerance
            || efficient.risk - max.risk > risk_tolerance
            || efficient.risk < min.risk
        {
            return Err(failure(
                "Unverified",
                "could not verify the minimum risk at maximum net return",
            ));
        }
        efficient
    } else {
        max
    };

    Ok(Endpoints {
        min,
        max: Some(max),
        upper_return: Some(upper_return),
        fixed_return,
        kind,
        risk_tolerance,
        return_tolerance,
    })
}

struct Search<'a> {
    min: &'a Measured,
    upper_return: f64,
    kind: CovarianceKind,
    risk_tolerance: f64,
    return_tolerance: f64,
}

impl Search<'_> {
    async fn at(
        &self,
        model: &mut Model<'_>,
        target: f64,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Option<Measured>> {
        let mut lower_return = self.min.net;
        let mut upper_return = self.upper_return;
        let mut best = None;
        // Keep a witnessed point inside the original risk cap, and a
        // return upper bound from the maximum-return LP or a minimum-risk
        // QP whose measured risk is above the requested cap.
        let max_bisections = f64::MANTISSA_DIGITS + f64::MAX_EXP as u32;
        for _ in 0..=max_bisections {
            work.check()?;
            let feasible = best.as_ref().unwrap_or(self.min);
            if (upper_return - feasible.net).abs() <= self.return_tolerance
                && target - feasible.risk <= self.risk_tolerance
            {
                return Ok(best);
            }
            let required_return = lower_return.midpoint(upper_return);
            if required_return <= lower_return || required_return >= upper_return {
                break;
            }
            let weights = model
                .minimum(Some((required_return, &self.min.weights)), work)
                .await?;
            let candidate = Measured::new(weights, model, self.kind, work).await?;
            if (candidate.net - required_return).abs() > self.return_tolerance {
                return Err(failure(
                    "Unverified",
                    "the target-risk candidate did not reproduce its required net return",
                ));
            }
            if candidate.risk <= target {
                lower_return = required_return;
                if candidate.net >= feasible.net {
                    best = Some(candidate);
                }
            } else {
                upper_return = required_return;
            }
        }
        Err(failure(
            "Unverified",
            "could not certify the requested risk and net-return bracket",
        ))
    }
}
