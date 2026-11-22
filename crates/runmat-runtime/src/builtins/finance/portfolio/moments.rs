//! Authored mean and covariance for the exact selected Portfolio.

use super::*;

#[cfg(test)]
const SET: &str = "setAssetMoments";
const MEAN: Property = Property::AssetMean;
const COVAR: Property = Property::AssetCovar;

// Only this owner may bind a successful Portfolio PSD verification to
// reusable evidence. It conveys no execution or allocation permission.
struct PortfolioPsdIssuer;

pub(super) fn retained_certificate<'a>(
    receiver: &'a ObjectInstance,
    candidate: Option<&Value>,
) -> Option<&'a PortfolioCovarianceCertificate> {
    let Some(Value::Tensor(candidate)) = candidate else {
        return None;
    };
    receiver
        .portfolio_covariance_certificate()
        .filter(|proof| proof.applies_to::<PortfolioPsdIssuer>(candidate))
}

/// Update moments together, preserving other properties and the established
/// asset universe. An omitted covariance retains its original storage; an
/// explicit double [] clears it.
#[cfg(test)]
pub(super) async fn set(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    let mut work = Work::capture_for(runtime, SET)?;
    let _sources = RootedValueLease::for_values_iterator_in_context(args.iter(), runtime)?;
    work.check()?;
    let Some((Value::Object(receiver), supplied)) = args.split_first() else {
        return Err(invalid(
            "setAssetMoments requires an authored Portfolio receiver",
        ));
    };
    if !(1..=3).contains(&supplied.len()) {
        return Err(invalid(
            "setAssetMoments expects AssetMean and optional AssetCovar and NumAssets",
        ));
    }
    let mut fields = authored_fields(receiver)?;
    let mean = optional_real(supplied.first(), MEAN)?
        .ok_or_else(|| invalid("setAssetMoments requires a nonempty AssetMean"))?;
    let covariance_input = supplied.get(1);
    let covariance = optional_real(covariance_input, COVAR)?;
    let inherited = retained_certificate(receiver, covariance_input.or(fields[COVAR as usize]));
    let requested = supplied.get(2);
    if requested.is_some_and(is_empty) {
        return Err(invalid(
            "clearing NumAssets with supplied or retained asset data is not supported",
        ));
    }
    let mut assets = fixed_asset_count(&fields, requested)?;
    for (property, value) in [(MEAN, Some(mean)), (COVAR, covariance)] {
        if let Some(value) = value {
            let size = value.asset_extent(property)?;
            if size != 1 {
                if assets.is_some_and(|assets| assets != size) {
                    return Err(invalid("asset moments do not match NumAssets"));
                }
                assets = Some(size);
            }
            if property != COVAR || inherited.is_none() {
                value.validate(property, &mut work).await?;
            }
        }
    }
    let assets = assets.unwrap_or(1);
    let certified = match covariance {
        Some(value) if inherited.is_none() => {
            matches!(
                covariance_kind(value, SET, &mut work).await?,
                CovarianceKind::Correlated
            )
        }
        _ => false,
    };
    let count = Value::Num(assets as f64);
    let new_mean = mean.project(MEAN, assets, &mut work).await?;
    let new_covariance = match covariance {
        Some(value) => Some(value.project(COVAR, assets, &mut work).await?),
        None => None,
    };
    fields[Property::NumAssets as usize] = Some(&count);
    fields[MEAN as usize] = Some(&new_mean);
    if let Some(input) = covariance_input {
        fields[COVAR as usize] = Some(new_covariance.as_ref().unwrap_or(input));
    }
    work.check()?;
    let evidence = if certified {
        let Some(Value::Tensor(source)) = new_covariance.as_ref() else {
            unreachable!("verified covariance projects to a real tensor");
        };
        Some(
            PortfolioCovarianceCertificate::try_new::<PortfolioPsdIssuer>(source)
                .map_err(|cause| allocation(runtime, cause.into()))?,
        )
    } else {
        None
    };
    publish_fields_with_certificate(&work, fields, evidence.as_ref().or(inherited))
}

#[cfg(test)]
#[derive(Clone, Copy)]
pub(super) enum CovarianceKind {
    Diagonal,
    Correlated,
}

/// The input has already passed the shared Real covariance shape/value checks.
#[cfg(test)]
pub(super) async fn covariance_kind(
    value: Real<'_>,
    method: &'static str,
    work: &mut Work<'_>,
) -> BuiltinResult<CovarianceKind> {
    let (data, [rows, columns]) = value.parts();
    // The validated scalar and vector inputs expand to a nonnegative
    // diagonal, so they need no solver workspace to certify.
    if rows == 1 || columns == 1 || diagonal_covariance(data, rows, work).await? {
        return Ok(CovarianceKind::Diagonal);
    }
    frontier::verify_covariance(rows, data, method, work).await?;
    Ok(CovarianceKind::Correlated)
}

#[cfg(test)]
pub(super) async fn diagonal_covariance(
    data: &[f64],
    rows: usize,
    work: &mut Work<'_>,
) -> BuiltinResult<bool> {
    for (column, values) in data.chunks_exact(rows).enumerate() {
        // Symmetry is already checked; test only the strict upper triangle.
        for chunk in values[..column].chunks(Work::CHUNK) {
            if chunk.iter().any(|&value| value != 0.) {
                return Ok(false);
            }
            work.completed(chunk.len()).await?;
        }
    }
    Ok(true)
}

/// Return proxy shared with the numerical frontier. A solver certificate
/// may supply its exact fixed risky budget; explicit weights supply their
/// own cash position and never inherit the constraint.
#[cfg(test)]
pub(super) async fn gross_return(
    weights: &[f64],
    mean: &[f64],
    risk_free: f64,
    fixed_budget: Option<f64>,
    work: &mut Work<'_>,
) -> BuiltinResult<f64> {
    if weights.len() != mean.len() {
        return Err(invalid("weights do not match AssetMean"));
    }
    let mut returns = GrossReturn::new(risk_free, fixed_budget);
    for (holdings, means) in weights.chunks(Work::CHUNK).zip(mean.chunks(Work::CHUNK)) {
        for (&weight, &mean) in holdings.iter().zip(means) {
            returns.add(weight, mean);
        }
        work.completed(holdings.len()).await?;
    }
    Ok(returns.finish())
}

/// The same arithmetic drives public measurements and net-target acceptance.
#[cfg(test)]
pub(super) struct GrossReturn {
    risky: f64,
    invested: f64,
    risk_free: f64,
    fixed_budget: Option<f64>,
}

#[cfg(test)]
impl GrossReturn {
    pub(super) fn new(risk_free: f64, fixed_budget: Option<f64>) -> Self {
        Self {
            risky: 0.,
            invested: 0.,
            risk_free,
            fixed_budget,
        }
    }

    pub(super) fn add(&mut self, weight: f64, mean: f64) {
        self.risky = weight.mul_add(mean, self.risky);
        if self.risk_free != 0. && self.fixed_budget.is_none() {
            self.invested += weight;
        }
    }

    pub(super) fn finish(self) -> f64 {
        if self.risk_free == 0. {
            self.risky
        } else {
            self.risk_free
                .mul_add(1. - self.fixed_budget.unwrap_or(self.invested), self.risky)
        }
    }
}

pub(super) fn get(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
    products: usize,
) -> BuiltinResult<[Option<RootedValue>; 2]> {
    read_authored_pair(runtime, args, "getAssetMoments", [MEAN, COVAR], products)
}
