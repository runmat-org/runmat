//! Author and verify the average of total purchases and total sales.

use super::*;
use num_rational::BigRational;
use num_traits::{Signed, Zero};

#[cfg(test)]
const SET: &str = "setTurnover";
const TURNOVER: Property = Property::Turnover;
#[cfg(test)]
const INITIAL: Property = Property::InitPort;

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
            "setTurnover requires an authored Portfolio receiver",
        ));
    };
    if !(1..=3).contains(&supplied.len()) {
        return Err(invalid(
            "setTurnover expects Turnover and optional InitPort and NumAssets",
        ));
    }
    let mut fields = authored_fields(receiver)?;
    let requested = supplied.get(2).filter(|value| !is_empty(value));
    let mut assets = fixed_asset_count(&fields, requested)?;
    let raw_cap = supplied.first().expect("admitted setTurnover inputs");
    let cap = limit(Some(raw_cap))?;
    let initial_input = supplied.get(1).or(fields[INITIAL as usize]);
    let mut initial = optional_real(initial_input, INITIAL)?;
    let defaulted = cap.is_some() && initial.is_none();
    if defaulted {
        initial = Some(Real::Scalar(0.));
    } else if initial.is_none()
        && [Property::BuyCost, Property::SellCost]
            .into_iter()
            .any(|p| fields[p as usize].is_some_and(|value| !is_empty(value)))
    {
        return Err(invalid(
            "cannot clear InitPort while transaction costs are set",
        ));
    }
    let projected = if let Some(initial) = initial {
        let extent = initial.asset_extent(INITIAL)?;
        let count = assets.unwrap_or(extent);
        if extent != 1 && extent != count {
            return Err(invalid("InitPort does not match NumAssets"));
        }
        assets = Some(count);
        initial.validate(INITIAL, &mut work).await?;
        Some(initial.project(INITIAL, count, &mut work).await?)
    } else {
        None
    };
    let count = assets.map(|count| Value::Num(count as f64));
    if let Some(count) = &count {
        fields[Property::NumAssets as usize] = Some(count);
    }
    let canonical_cap = cap.map(Value::Num);
    fields[TURNOVER as usize] = Some(canonical_cap.as_ref().unwrap_or(raw_cap));
    fields[INITIAL as usize] = projected.as_ref().or(initial_input);
    let result = publish_authored_fields(&work, receiver, fields)?;
    if defaulted {
        costs::warn_about_initial(SET, true, &work)?;
    }
    work.check()?;
    Ok(result)
}

fn limit(input: Option<&Value>) -> BuiltinResult<Option<f64>> {
    optional_real(input, TURNOVER)?
        .map(|value| value.scalar_value(TURNOVER))
        .transpose()
}

#[derive(Clone, Copy)]
pub(super) struct Constraint<'a> {
    pub(super) initial: &'a [f64],
    pub(super) maximum: f64,
}

impl<'a> Constraint<'a> {
    pub(super) fn admit(
        fields: &Fields<'_>,
        initial: Option<&'a [f64]>,
    ) -> BuiltinResult<Option<Self>> {
        let Some(maximum) = limit(fields[TURNOVER as usize])? else {
            return Ok(None);
        };
        let initial = initial.ok_or_else(|| invalid("Turnover requires an authored InitPort"))?;
        Ok(Some(Self { initial, maximum }))
    }

    /// Certify the binary64 weights actually returned, without a rounded
    /// difference, accumulation or tolerance accepting an over-cap result.
    pub(super) async fn contains(
        &self,
        weights: &[f64],
        cooperation: &mut ScalarCooperation,
    ) -> BuiltinResult<bool> {
        if weights.len() != self.initial.len() {
            return Ok(false);
        }
        let cap = BigRational::from_float(self.maximum).expect("admitted finite limit");
        let total_cap = &cap + &cap;
        let mut total = BigRational::zero();
        for (weights, initial) in weights
            .chunks(Work::CHUNK)
            .zip(self.initial.chunks(Work::CHUNK))
        {
            for (&weight, &initial) in weights.iter().zip(initial) {
                let Some(weight) = BigRational::from_float(weight) else {
                    return Ok(false);
                };
                let initial = BigRational::from_float(initial).expect("validated initial holdings");
                total += (weight - initial).abs();
                if total > total_cap {
                    return Ok(false);
                }
            }
            cooperation.completed(weights.len() as u64).await?;
        }
        Ok(true)
    }

    /// A one-ULP move toward the starting holdings can recover a proposal
    /// rounded outward by the numerical backend. This only proposes a point;
    /// the caller must re-run the original solver certificate on it.
    pub(super) async fn project(
        &self,
        weights: &mut [f64],
        cooperation: &mut ScalarCooperation,
    ) -> BuiltinResult<bool> {
        if weights.len() != self.initial.len() {
            return Ok(false);
        }
        if self.contains(weights, cooperation).await? {
            return Ok(true);
        }
        for (weights, initial) in weights
            .chunks_mut(Work::CHUNK)
            .zip(self.initial.chunks(Work::CHUNK))
        {
            for (weight, &initial) in weights.iter_mut().zip(initial) {
                if !weight.is_finite() {
                    return Ok(false);
                }
                if self.maximum == 0. {
                    *weight = initial;
                } else if *weight > initial {
                    *weight = weight.next_down();
                } else if *weight < initial {
                    *weight = weight.next_up();
                }
            }
            cooperation.completed(weights.len() as u64).await?;
        }
        self.contains(weights, cooperation).await
    }
}
