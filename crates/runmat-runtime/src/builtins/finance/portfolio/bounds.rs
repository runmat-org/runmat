use super::bound_type::{BoundTypes, Kind};
use super::{
    authored_fields, fixed_asset_count, invalid, is_empty, is_text, optional_real,
    publish_authored_fields, BuiltinResult, FunctionArgumentView, Property, Real, RootedValue,
    RootedValueLease, RuntimeContext, Value, Work,
};
use std::cmp::Ordering;

/// Replace the authored bounds and retain their exact per-asset kinds.
pub(super) async fn set_bounds(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    const LOWER: Property = Property::LowerBound;
    const UPPER: Property = Property::UpperBound;
    let mut work = Work::capture_for(runtime, "setBounds")?;
    let _sources = RootedValueLease::for_values_iterator_in_context(args.iter(), runtime)?;
    work.check()?;
    let Some((Value::Object(receiver), supplied)) = args.split_first() else {
        return Err(invalid("setBounds requires an authored Portfolio receiver"));
    };
    let Some((lower_input, remaining)) = supplied.split_first() else {
        return Err(invalid("setBounds requires LowerBound"));
    };
    let mut fields = authored_fields(receiver)?;
    // The lower bound is required; the next input is either the upper
    // bound or an option name. Keep malformed numeric input on its own path.
    let (upper_input, options) = match remaining.split_first() {
        Some((value, rest)) if !is_text(value) => (Some(value), rest),
        _ => (None, remaining),
    };
    let (requested, bound_type) = options_in_scope(options, &mut work).await?;
    let mut count = fixed_asset_count(&fields, requested)?;
    // Omission leaves the other constraint in place. Only an explicit []
    // clears it; the two existing bounds still go through ordering below.
    let upper_input =
        upper_input.unwrap_or_else(|| fields[UPPER as usize].expect("authored upper bound"));
    let mut lower = optional_real(Some(lower_input), LOWER)?;
    let mut upper = optional_real(Some(upper_input), UPPER)?;
    for (property, view) in [(LOWER, lower), (UPPER, upper)] {
        if let Some(view) = view {
            let size = view.asset_extent(property)?;
            if size != 1 {
                if count.is_some_and(|count| count != size) {
                    return Err(invalid("bounds do not match NumAssets"));
                }
                count = Some(size);
            }
        }
    }
    let assets = count.or((lower.is_some() || upper.is_some()).then_some(1));
    if let (Some(lo), Some(hi)) = (lower, upper) {
        match ordering(lo, hi, &mut work).await? {
            Ordering::Greater => std::mem::swap(&mut lower, &mut upper),
            Ordering::Equal | Ordering::Less => {}
        }
    }
    for (property, view) in [(LOWER, lower), (UPPER, upper)] {
        if let Some(view) = view {
            view.validate(property, &mut work).await?;
        }
    }
    let types = match bound_type {
        Some(value) => BoundTypes::input(value)?,
        None if lower.is_some() || upper.is_some() => Some(BoundTypes::Repeat(Kind::Simple)),
        None => None,
    };
    let categorical = if let Some(types) = types {
        let assets = assets.ok_or_else(|| invalid("BoundType requires NumAssets"))?;
        types.validate(assets, lower, upper, &mut work).await?;
        Some(types.project(assets, &mut work).await?)
    } else {
        None
    };
    let cleared_types;
    fields[Property::BoundType as usize] = Some(if let Some(types) = &categorical {
        types.value()
    } else if let Some(empty) = bound_type {
        // Nonempty input returns a categorical projection above.
        empty
    } else {
        cleared_types = work
            .tensor([0, 0], |_| unreachable!("empty BoundType"))
            .await?;
        &cleared_types
    });
    // With no numeric bounds to expand, clearing an unsized model does not
    // create an asset. An existing or explicitly supplied count stays fixed.
    let count = assets.map(|count| Value::Num(count as f64));
    if let Some(count) = count.as_ref() {
        fields[Property::NumAssets as usize] = Some(count);
    }
    let lower = bound(lower, LOWER, assets, &mut work).await?;
    let upper = bound(upper, UPPER, assets, &mut work).await?;
    fields[LOWER as usize] = Some(lower.as_ref().unwrap_or(lower_input));
    fields[UPPER as usize] = Some(upper.as_ref().unwrap_or(upper_input));
    publish_authored_fields(&work, receiver, fields)
}

async fn options_in_scope<'a>(
    options: FunctionArgumentView<'a>,
    work: &mut Work<'_>,
) -> BuiltinResult<(Option<&'a Value>, Option<&'a Value>)> {
    if !options.len().is_multiple_of(2) {
        return Err(invalid("setBounds expects name/value options"));
    }
    let mut requested = None;
    let mut bound_type = None;
    for index in (0..options.len()).step_by(2) {
        work.completed(1).await?;
        let key = options.get(index).expect("validated option index");
        if !is_text(key) {
            return Err(invalid("expected a setBounds option name"));
        }
        let key = crate::call::argument_text::convert_captured(key, work.runtime, &work.captured)?;
        let field = if key.as_str().eq_ignore_ascii_case("NumAssets") {
            &mut requested
        } else if key.as_str().eq_ignore_ascii_case("BoundType") {
            &mut bound_type
        } else {
            return Err(invalid("unknown setBounds option"));
        };
        if field
            .replace(options.get(index + 1).expect("validated option value"))
            .is_some()
        {
            return Err(invalid("duplicate setBounds option"));
        }
    }
    Ok((requested, bound_type))
}

async fn ordering(
    lower: Real<'_>,
    upper: Real<'_>,
    work: &mut Work<'_>,
) -> BuiltinResult<Ordering> {
    let count = lower.parts().0.len().max(upper.parts().0.len());
    let mut direction = Ordering::Equal;
    for start in (0..count).step_by(Work::CHUNK) {
        let end = count.min(start.saturating_add(Work::CHUNK));
        for index in start..end {
            let order = lower
                .vector_value(index)
                .partial_cmp(&upper.vector_value(index))
                .ok_or_else(|| invalid("weight bounds cannot contain NaN"))?;
            if order == Ordering::Equal {
                continue;
            }
            if direction != Ordering::Equal && direction != order {
                return Err(invalid(
                    "the bound-switching rule for partially reversed vectors is unsupported",
                ));
            }
            direction = order;
        }
        work.completed(end - start).await?;
    }
    Ok(direction)
}

async fn bound(
    view: Option<Real<'_>>,
    property: Property,
    assets: Option<usize>,
    work: &mut Work<'_>,
) -> BuiltinResult<Option<Value>> {
    if let Some(view) = view {
        let assets = assets.ok_or_else(|| invalid("numeric bounds require NumAssets"))?;
        Ok(Some(view.project(property, assets, work).await?))
    } else {
        Ok(None)
    }
}
