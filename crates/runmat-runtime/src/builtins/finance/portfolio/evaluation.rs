//! Measure supplied risky-asset holdings from their retained Portfolio
//! moments. Feasible-set constraints affect solved weights, not measurement.

use super::*;
use moments::CovarianceKind;

#[derive(Clone, Copy)]
pub(super) enum Measure {
    Risk,
    Return,
    Moments,
}

impl Measure {
    fn name(&self) -> &'static str {
        match self {
            Self::Risk => "estimatePortRisk",
            Self::Return => "estimatePortReturn",
            Self::Moments => "estimatePortMoments",
        }
    }
}

pub(super) async fn evaluate(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
    method: Measure,
    products: usize,
) -> BuiltinResult<[Option<RootedValue>; 2]> {
    let (risk, expected_return) = match (method, products) {
        (Measure::Risk | Measure::Moments, 1) => (true, false),
        (Measure::Return, 1) => (false, true),
        (Measure::Moments, 2) => (true, true),
        _ => return Err(invalid("unsupported number of portfolio moment outputs")),
    };
    let name = method.name();
    let mut work = Work::capture_for(runtime, name)?;
    let _inputs = RootedValueLease::for_values_iterator_in_context(args.iter(), runtime)?;
    work.check()?;
    let Some((Value::Object(receiver), weights)) = args.split_first() else {
        return Err(invalid("expected an authored Portfolio and weights"));
    };
    if weights.len() != 1 {
        return Err(invalid("expected one matrix of Portfolio weights"));
    }
    let fields = authored_fields(receiver)?;
    let raw = |property: Property| fields[property as usize].expect("admitted authored fields");
    let assets = asset_count(raw(Property::NumAssets))?
        .ok_or_else(|| invalid("portfolio evaluation requires NumAssets"))?;
    let input = optional_real(weights.first(), Property::AssetMean)?
        .ok_or_else(|| invalid("expected a nonempty real double weight matrix"))?;
    let (weights, [rows, columns]) = input.parts();
    if rows != assets {
        return Err(invalid("the weight matrix must have NumAssets rows"));
    }
    input.validate(Property::AssetMean, &mut work).await?;

    let return_proxy = if expected_return {
        let mean = retained_tensor(raw(Property::AssetMean), [assets, 1])?
            .ok_or_else(|| invalid("return evaluation requires AssetMean"))?;
        let means = doubles(mean);
        Real::Tensor(mean, means, [assets, 1])
            .validate(Property::AssetMean, &mut work)
            .await?;
        let risk_free = optional_real(Some(raw(Property::RiskFreeRate)), Property::RiskFreeRate)?
            .map(|value| value.scalar_value(Property::RiskFreeRate))
            .transpose()?
            .unwrap_or(0.);
        let costs = costs::Proportional::admit(&fields, assets, &mut work).await?;
        Some((means, risk_free, costs))
    } else {
        None
    };

    let mut outputs = [None, None];
    if risk {
        let retained = raw(Property::AssetCovar);
        let covariance = retained_tensor(retained, [assets, assets])?
            .ok_or_else(|| invalid("risk evaluation requires AssetCovar"))?;
        let data = doubles(covariance);
        let kind = if moments::retained_certificate(receiver, Some(retained)).is_some() {
            CovarianceKind::Correlated
        } else {
            let input = Real::Tensor(covariance, data, [assets, assets]);
            input.validate(Property::AssetCovar, &mut work).await?;
            moments::covariance_kind(input, name, &mut work).await?
        };
        let value = work
            .write_double_tensor([columns, 1], async |work, start, output| {
                for (offset, result) in output.iter_mut().enumerate() {
                    let from = (start + offset) * assets;
                    *result = measure_risk(&weights[from..from + assets], data, kind, work).await?;
                }
                Ok(())
            })
            .await?;
        outputs[0] = Some(RootedValue::in_captured_context(
            value,
            runtime,
            &work.captured,
        )?);
    }
    if let Some((means, risk_free, costs)) = return_proxy {
        let value = work
            .write_double_tensor([columns, 1], async |work, start, output| {
                for (offset, result) in output.iter_mut().enumerate() {
                    let from = (start + offset) * assets;
                    let holdings = &weights[from..from + assets];
                    let gross =
                        moments::gross_return(holdings, means, risk_free, None, work).await?;
                    let charge = match &costs {
                        Some(costs) => costs.deduction(holdings, work).await?,
                        None => 0.,
                    };
                    let value = gross - charge;
                    if !value.is_finite() {
                        return Err(unverified("portfolio return overflowed double storage"));
                    }
                    *result = value;
                }
                Ok(())
            })
            .await?;
        outputs[usize::from(risk)] = Some(RootedValue::in_captured_context(
            value,
            runtime,
            &work.captured,
        )?);
    }
    work.check()?;
    Ok(outputs)
}

pub(super) async fn measure_risk(
    weights: &[f64],
    covariance: &[f64],
    kind: CovarianceKind,
    work: &mut Work<'_>,
) -> BuiltinResult<f64> {
    let assets = weights.len();
    let risk = match kind {
        CovarianceKind::Diagonal => {
            // Accumulate the norm of weighted standard deviations. Squaring
            // these products would overflow for some representable risks.
            let mut norm = 0_f64;
            for (chunk, weights) in weights.chunks(Work::CHUNK).enumerate() {
                for (offset, &weight) in weights.iter().enumerate() {
                    let index = chunk * Work::CHUNK + offset;
                    norm = norm.hypot(weight * covariance[index * assets + index].sqrt());
                }
                work.completed(weights.len()).await?;
            }
            norm
        }
        CovarianceKind::Correlated => {
            let mut variance = 0_f64;
            for (&weight, column) in weights.iter().zip(covariance.chunks_exact(assets)) {
                if weight == 0. {
                    work.completed(1).await?;
                    continue;
                }
                let mut projected = 0_f64;
                for (coefficients, holdings) in
                    column.chunks(Work::CHUNK).zip(weights.chunks(Work::CHUNK))
                {
                    for (&coefficient, &holding) in coefficients.iter().zip(holdings) {
                        projected = coefficient.mul_add(holding, projected);
                    }
                    work.completed(coefficients.len()).await?;
                }
                variance = weight.mul_add(projected, variance);
            }
            if variance < 0. {
                return Err(unverified("portfolio variance rounded below zero"));
            }
            variance.sqrt()
        }
    };
    if !risk.is_finite() {
        return Err(unverified("portfolio risk overflowed double storage"));
    }
    Ok(risk)
}

fn unverified(detail: &'static str) -> RuntimeError {
    crate::build_runtime_error(format!("Portfolio: {detail}"))
        .with_identifier("RunMat:Portfolio:Unverified")
        .with_builtin("Portfolio")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
