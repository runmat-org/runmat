#[cfg(test)]
use super::{
    authored_fields, fixed_asset_count, invalid, is_empty, optional_real, publish_authored_fields,
    validate_budget_order, RootedValueLease, Value, Work,
};
use super::{
    read_authored_pair, BuiltinResult, FunctionArgumentView, Property, RootedValue, RuntimeContext,
};

/// Set the continuous long-only fully invested defaults on the exact
/// selected value object. Publication does not reproject any other field.
#[cfg(test)]
pub(super) async fn set_default_constraints(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    let mut work = Work::capture_for(runtime, "setDefaultConstraints")?;
    let _sources = RootedValueLease::for_values_iterator_in_context(args.iter(), runtime)?;
    work.check()?;
    let Some((Value::Object(receiver), supplied)) = args.split_first() else {
        return Err(invalid(
            "setDefaultConstraints requires an authored Portfolio receiver",
        ));
    };
    if supplied.len() > 1 {
        return Err(invalid("setDefaultConstraints accepts at most NumAssets"));
    }
    let mut fields = authored_fields(receiver)?;
    let assets = fixed_asset_count(&fields, supplied.first())?.unwrap_or(1);
    let count = Value::Num(assets as f64);
    let lower = work.tensor([assets, 1], |_| 0.0).await?;
    let upper = work
        .tensor([0, 0], |_| unreachable!("empty upper bound"))
        .await?;
    let full = Value::Num(1.0);
    fields[Property::NumAssets as usize] = Some(&count);
    fields[Property::LowerBound as usize] = Some(&lower);
    fields[Property::UpperBound as usize] = Some(&upper);
    fields[Property::LowerBudget as usize] = Some(&full);
    fields[Property::UpperBudget as usize] = Some(&full);
    publish_authored_fields(&work, receiver, fields)
}

/// Set or clear the two continuous budget inequalities. An explicit empty
/// input clears its bound. Keep the omitted-upper case on an already
/// upper-bounded portfolio gated until its replacement rule is verified.
#[cfg(test)]
pub(super) fn set_budget(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    let work = Work::capture_for(runtime, "setBudget")?;
    let _sources = RootedValueLease::for_values_iterator_in_context(args.iter(), runtime)?;
    work.check()?;
    let Some((Value::Object(receiver), supplied)) = args.split_first() else {
        return Err(invalid("setBudget requires an authored Portfolio receiver"));
    };
    if !(1..=2).contains(&supplied.len()) {
        return Err(invalid(
            "setBudget expects LowerBudget and optional UpperBudget",
        ));
    }
    let mut fields = authored_fields(receiver)?;
    let lower = supplied.first().expect("validated budget arity");
    let upper = match supplied.get(1) {
        Some(value) => value,
        None => {
            let prior = fields[Property::UpperBudget as usize].expect("authored upper budget");
            if !is_empty(prior) {
                return Err(invalid(
                    "setBudget requires explicit UpperBudget for an already upper-bounded Portfolio",
                ));
            }
            prior
        }
    };
    fn scalar(value: &Value, property: Property) -> BuiltinResult<Option<f64>> {
        optional_real(Some(value), property)?
            .map(|numeric| numeric.scalar_value(property))
            .transpose()
    }
    let (low, high) = (
        scalar(lower, Property::LowerBudget)?,
        scalar(upper, Property::UpperBudget)?,
    );
    validate_budget_order(low, high)?;
    let (low, high) = (low.map(Value::Num), high.map(Value::Num));
    fields[Property::LowerBudget as usize] = Some(low.as_ref().unwrap_or(lower));
    fields[Property::UpperBudget as usize] = Some(high.as_ref().unwrap_or(upper));
    publish_authored_fields(&work, receiver, fields)
}

#[cfg(test)]
pub(super) fn get_bounds(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
    products: usize,
) -> BuiltinResult<[Option<RootedValue>; 2]> {
    read_authored_pair(
        runtime,
        args,
        "getBounds",
        [Property::LowerBound, Property::UpperBound],
        products,
    )
}

pub(super) fn get_budget(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
    products: usize,
) -> BuiltinResult<[Option<RootedValue>; 2]> {
    read_authored_pair(
        runtime,
        args,
        "getBudget",
        [Property::LowerBudget, Property::UpperBudget],
        products,
    )
}
