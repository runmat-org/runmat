//! The retained proportional charges share Portfolio's exact asset order
//! and initial holdings. Fixed-per-trade fees have no authored property.

use super::*;

const SET: &str = "setCosts";
const BUY: Property = Property::BuyCost;
const SELL: Property = Property::SellCost;
const INITIAL: Property = Property::InitPort;

/// Replace the start holdings used for trades and transaction costs, while
/// preserving the receiver's asset coordinates and unrelated properties.
pub(super) async fn set_init_port(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    let mut work = Work::capture_for(runtime, "setInitPort")?;
    let _sources = RootedValueLease::for_values_iterator_in_context(args.iter(), runtime)?;
    work.check()?;
    let Some((Value::Object(receiver), supplied)) = args.split_first() else {
        return Err(invalid(
            "setInitPort requires an authored Portfolio receiver",
        ));
    };
    if !(1..=2).contains(&supplied.len()) {
        return Err(invalid(
            "setInitPort expects InitPort and optional NumAssets",
        ));
    }
    let mut fields = authored_fields(receiver)?;
    let mut assets = fixed_asset_count(&fields, supplied.get(1))?;
    let input = supplied.first().expect("validated setInitPort arity");
    let mut initial = optional_real(Some(input), INITIAL)?;
    let has_costs = [BUY, SELL]
        .into_iter()
        .any(|property| fields[property as usize].is_some_and(|value| !is_empty(value)));
    // Clearing does not silently replace holdings with all-zero purchases
    // when the receiver already has transaction costs that require holdings.
    let clear = initial.is_none();
    default_initial(has_costs, &mut initial, clear)?;
    let output = match initial {
        None => input.clone(),
        Some(view) => {
            let extent = view.asset_extent(INITIAL)?;
            let count = assets.unwrap_or(extent);
            if extent != 1 && extent != count {
                return Err(invalid("InitPort does not match NumAssets"));
            }
            view.validate(INITIAL, &mut work).await?;
            assets = Some(count);
            view.project(INITIAL, count, &mut work).await?
        }
    };
    let count = assets.map(|count| Value::Num(count as f64));
    if let Some(count) = &count {
        fields[Property::NumAssets as usize] = Some(count);
    }
    fields[INITIAL as usize] = Some(&output);
    publish_authored_fields(&work, receiver, fields)
}

pub(super) fn default_initial(
    has_costs: bool,
    initial: &mut Option<Real<'_>>,
    clear_requested: bool,
) -> BuiltinResult<bool> {
    if !has_costs || initial.is_some() {
        return Ok(false);
    }
    if clear_requested {
        return Err(invalid(
            "cannot clear InitPort while transaction costs are set",
        ));
    }
    *initial = Some(Real::Scalar(0.));
    Ok(true)
}

pub(super) fn warn_about_initial(
    builtin: &'static str,
    turnover: bool,
    work: &Work<'_>,
) -> BuiltinResult<()> {
    work.check()?;
    let _scope = work.runtime.enter();
    crate::warnings::emit(crate::warnings::WarningRequest {
        builtin,
        identifier: "RunMat:Portfolio:DefaultInitialHoldings",
        message: if turnover {
            "a turnover constraint was set without InitPort; using zero initial holdings"
        } else {
            "transaction costs were set without InitPort; using zero initial holdings"
        },
        show_identifier: true,
    })
}

pub(super) async fn set(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    let mut work = Work::capture_for(runtime, SET)?;
    let _sources = RootedValueLease::for_values_iterator_in_context(args.iter(), runtime)?;
    work.check()?;
    let Some((Value::Object(receiver), supplied)) = args.split_first() else {
        return Err(invalid("setCosts requires an authored Portfolio receiver"));
    };
    if !(1..=4).contains(&supplied.len()) {
        return Err(invalid(
            "setCosts expects BuyCost and optional SellCost, InitPort and NumAssets",
        ));
    }
    let mut fields = authored_fields(receiver)?;
    let mut assets = fixed_asset_count(&fields, supplied.get(3))?;
    let properties = [BUY, SELL, INITIAL];
    let inputs: [&Value; 3] = std::array::from_fn(|position| {
        let property = properties[position];
        supplied
            .get(position)
            .unwrap_or_else(|| fields[property as usize].expect("authored cost field"))
    });
    let mut numeric = [None; 3];
    for (slot, (input, property)) in numeric.iter_mut().zip(inputs.into_iter().zip(properties)) {
        if let Some(view) = optional_real(Some(input), property)? {
            let extent = view.asset_extent(property)?;
            if extent != 1 {
                if assets.is_some_and(|count| count != extent) {
                    return Err(invalid(
                        "transaction costs or holdings do not match NumAssets",
                    ));
                }
                assets = Some(extent);
            }
            view.validate(property, &mut work).await?;
            *slot = Some(view);
        }
    }
    let [buy, sell, initial] = &mut numeric;
    let derived_initial = default_initial(
        buy.is_some() || sell.is_some(),
        initial,
        supplied.get(2).is_some_and(is_empty),
    )?;
    let assets = assets.or_else(|| numeric.iter().any(Option::is_some).then_some(1));
    let mut projected = [None, None, None];
    for (slot, (value, property)) in projected
        .iter_mut()
        .zip(numeric.into_iter().zip(properties))
    {
        if let Some(view) = value {
            let count = assets.expect("nonempty vectors determine the asset extent");
            *slot = Some(view.project(property, count, &mut work).await?);
        }
    }
    let count = assets.map(|count| Value::Num(count as f64));
    if let Some(count) = &count {
        fields[Property::NumAssets as usize] = Some(count);
    }
    for (property, (output, input)) in properties.into_iter().zip(projected.iter().zip(inputs)) {
        fields[property as usize] = Some(output.as_ref().unwrap_or(input));
    }
    let result = publish_authored_fields(&work, receiver, fields)?;
    if derived_initial {
        warn_about_initial(SET, false, &work)?;
    }
    work.check()?;
    Ok(result)
}

pub(super) fn get(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
    products: usize,
) -> BuiltinResult<[Option<RootedValue>; 2]> {
    read_authored_pair(runtime, args, "getCosts", [BUY, SELL], products)
}

pub(super) struct Proportional<'a> {
    buy: Option<&'a [f64]>,
    sell: Option<&'a [f64]>,
    initial: &'a [f64],
}

fn retained<'a>(
    fields: &Fields<'a>,
    property: Property,
    assets: usize,
) -> BuiltinResult<Option<&'a [f64]>> {
    let value = fields[property as usize].expect("authored cost field");
    retained_tensor(value, [assets, 1]).map(|value| value.map(doubles))
}

impl<'a> Proportional<'a> {
    #[cfg(any(test, feature = "portfolio-qualification"))]
    pub(super) fn initial(&self) -> &'a [f64] {
        self.initial
    }

    #[cfg(any(test, feature = "portfolio-qualification"))]
    pub(super) fn rates(&self, index: usize) -> [f64; 2] {
        [
            self.buy.map_or(0., |values| values[index]),
            self.sell.map_or(0., |values| values[index]),
        ]
    }

    #[cfg(any(test, feature = "portfolio-qualification"))]
    pub(super) async fn has_nonzero(&self, work: &mut Work<'_>) -> BuiltinResult<bool> {
        for values in self.buy.into_iter().chain(self.sell) {
            for chunk in values.chunks(Work::CHUNK) {
                if chunk.iter().any(|&value| value != 0.) {
                    return Ok(true);
                }
                work.completed(chunk.len()).await?;
            }
        }
        Ok(false)
    }

    pub(super) async fn admit(
        fields: &Fields<'a>,
        assets: usize,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Option<Self>> {
        let buy = retained(fields, BUY, assets)?;
        let sell = retained(fields, SELL, assets)?;
        if buy.is_none() && sell.is_none() {
            return Ok(None);
        }
        let initial = retained(fields, INITIAL, assets)?
            .ok_or_else(|| invalid("transaction costs require InitPort"))?;
        for values in buy.into_iter().chain(sell).chain([initial]) {
            for chunk in values.chunks(Work::CHUNK) {
                if chunk.iter().any(|value| !value.is_finite()) {
                    return Err(invalid("transaction costs and InitPort must be finite"));
                }
                work.completed(chunk.len()).await?;
            }
        }
        Ok(Some(Self { buy, sell, initial }))
    }

    pub(super) async fn deduction(
        &self,
        holdings: &[f64],
        work: &mut Work<'_>,
    ) -> BuiltinResult<f64> {
        if holdings.len() != self.initial.len() {
            return Err(invalid("weights do not match InitPort"));
        }
        let mut charge = 0.;
        for start in (0..holdings.len()).step_by(Work::CHUNK) {
            let end = holdings.len().min(start.saturating_add(Work::CHUNK));
            for (offset, &holding) in holdings[start..end].iter().enumerate() {
                charge = self.accumulate(start + offset, holding, charge);
            }
            work.completed(end - start).await?;
        }
        Ok(charge)
    }

    pub(super) fn accumulate(&self, index: usize, holding: f64, charge: f64) -> f64 {
        let initial = self.initial[index];
        let rates = if holding > initial {
            self.buy
        } else {
            self.sell
        };
        if let Some(rates) = rates {
            let rate = rates[index];
            if rate != 0. && holding != initial {
                return (holding - initial).abs().mul_add(rate, charge);
            }
        }
        charge
    }
}
