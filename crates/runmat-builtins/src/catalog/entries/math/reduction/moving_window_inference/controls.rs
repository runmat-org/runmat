use super::*;

fn text(value: &LiteralValue) -> Option<&str> {
    match value {
        LiteralValue::String(value)
        | LiteralValue::Character(value)
        | LiteralValue::Keyword(value) => Some(value),
        _ => None,
    }
}

pub(super) fn validate_shapes(request: &CallRequest, diagnostics: &mut Vec<InferenceDiagnostic>) {
    let invalid = |value: &ValueFact| {
        let Some(dims) = value.shape.known_dims() else {
            return false;
        };
        let rows = dims.first().copied().unwrap_or(Some(1));
        let cols = dims.get(1).copied().unwrap_or(Some(1));
        (rows.is_some_and(|n| n != 1) && cols.is_some_and(|n| n != 1))
            || dims
                .iter()
                .skip(2)
                .any(|extent| extent.is_some_and(|n| n != 1))
    };
    let mut check = |value: &ValueFact| {
        if invalid(value) {
            diagnostics.push(InferenceDiagnostic::error(
                "RM.MOVING_WINDOW.INVALID_ARGUMENT",
                "window and SamplePoints controls must be scalars or row/column vectors",
            ));
        }
    };
    if let Some(window) = request.arguments.get(1) {
        check(window);
    }
    for index in 2..request.arguments.len() {
        if request
            .literals
            .literal_args
            .get(index)
            .and_then(text)
            .is_some_and(|option| option.eq_ignore_ascii_case("SamplePoints"))
        {
            if let Some(points) = request.arguments.get(index + 1) {
                check(points);
            }
        }
    }
}

fn count(value: &LiteralValue) -> Option<usize> {
    if let LiteralValue::Integer { .. } = value {
        return usize::try_from(value.integer_value_i128()?).ok();
    }
    crate::MovingControls::count(number(value)?).ok()
}

fn scalar(value: &LiteralValue) -> &LiteralValue {
    match value {
        LiteralValue::Vector(values) if values.len() == 1 => &values[0],
        LiteralValue::Matrix(rows) if rows.len() == 1 && rows[0].len() == 1 => &rows[0][0],
        other => other,
    }
}

fn count_trim(window: &LiteralValue) -> Option<usize> {
    let pair = match window {
        LiteralValue::Vector(values) if values.len() == 2 => Some((&values[0], &values[1])),
        LiteralValue::Matrix(rows) if rows.len() == 1 && rows[0].len() == 2 => {
            Some((&rows[0][0], &rows[0][1]))
        }
        LiteralValue::Matrix(rows) if rows.len() == 2 && rows.iter().all(|row| row.len() == 1) => {
            Some((&rows[0][0], &rows[1][0]))
        }
        _ => None,
    };
    if let Some((before, after)) = pair {
        count(before)?
            .checked_add(count(after)?)?
            .checked_add(1)?
            .checked_sub(1)
    } else {
        count(scalar(window))?.checked_sub(1)
    }
}

pub(in super::super) fn number(value: &LiteralValue) -> Option<f64> {
    match scalar(value) {
        LiteralValue::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
        other => crate::ResolveContext::numeric_from_literal(other),
    }
}

pub(in super::super) fn dynamic(value: &LiteralValue) -> bool {
    match value {
        LiteralValue::Unknown | LiteralValue::Symbolic(_) => true,
        LiteralValue::Integer { .. } => value.integer_value_i128().is_none(),
        LiteralValue::Vector(v) => v.iter().any(dynamic),
        LiteralValue::Matrix(rows) => rows.iter().flatten().any(dynamic),
        _ => false,
    }
}

fn token(value: &LiteralValue) -> crate::MovingToken {
    use crate::{MovingKeyword, MovingToken};
    if dynamic(value) {
        return MovingToken::Dynamic;
    }
    match text(value) {
        Some(word) => MovingToken::Text(MovingKeyword::recognize(|s| word.eq_ignore_ascii_case(s))),
        None => MovingToken::Numeric,
    }
}

fn validate_points(points: &LiteralValue) -> Result<Option<usize>, &'static str> {
    let mut previous = None;
    let mut len = 0;
    let mut accept = |point: &LiteralValue| {
        if dynamic(point) {
            previous = None;
        } else {
            let current = number(point).ok_or("expected numeric SamplePoints")?;
            if !current.is_finite() || previous.is_some_and(|last| current <= last) {
                return Err("SamplePoints must be finite and strictly increasing");
            }
            previous = Some(current);
        }
        len += 1;
        Ok(())
    };
    match points {
        LiteralValue::Unknown => return Ok(None),
        LiteralValue::Empty => (),
        LiteralValue::Vector(values) => values.iter().try_for_each(&mut accept)?,
        LiteralValue::Matrix(rows) => rows.iter().flatten().try_for_each(&mut accept)?,
        point => accept(point)?,
    }
    if len == 0 {
        return Err("SamplePoints must not be empty");
    }
    Ok(Some(len))
}

pub(super) fn shape(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> Result<ShapeFact, &'static str> {
    use crate::{MovingControls, MovingKeyword, MovingToken};
    if request.arguments.len() < 2 {
        return Ok(ShapeFact::Unknown);
    }
    let literal = |i: usize| {
        request
            .literals
            .literal_args
            .get(i)
            .unwrap_or(&LiteralValue::Unknown)
    };
    let control = |i: usize| literal(i + 2);
    let Some((_, plan)) =
        MovingControls::bind(entry.descriptor, request.arguments.len() - 2, |i| {
            token(control(i))
        })?
    else {
        return Ok(ShapeFact::Unknown);
    };
    if let Some(i) = plan.weight {
        let weight = control(i);
        if !matches!(weight, LiteralValue::Empty)
            && !matches!(weight,LiteralValue::Vector(v) if v.is_empty())
            && number(weight)
                .and_then(MovingControls::population)
                .is_none()
        {
            return Err("normalization flag must be 0 or 1");
        }
    }
    let axis = if let Some(i) = plan.dimension {
        let dim = scalar(control(i));
        let dim = if let Some(integer) = dim.integer_value_i128() {
            usize::try_from(integer).ok()
        } else {
            number(dim)
                .and_then(|v| runmat_types::dimension::decode_scalar_dimension(v, false).ok())
        };
        Some(
            dim.and_then(|d| d.checked_sub(1))
                .ok_or("dimension must be a positive integer")?,
        )
    } else {
        None
    };
    let discard = if let Some(i) = plan.endpoint {
        let value = control(i);
        if token(value) == MovingToken::Numeric && number(value).is_none() {
            return Err("expected scalar fill value");
        }
        token(value) == MovingToken::Text(MovingKeyword::Discard)
    } else {
        false
    };
    let window = literal(1);
    if request.arguments[1]
        .shape
        .element_count()
        .is_some_and(|n| n != 1 && n != 2)
    {
        return Err("window must be scalar or a two-element vector");
    }
    let samples = if let Some(i) = plan.points {
        validate_points(control(i))?.or_else(|| request.arguments[i + 2].shape.element_count())
    } else {
        None
    };
    if dynamic(window) {
        return Ok(ShapeFact::Unknown);
    }
    let trim = if plan.points.is_some() {
        let span = |v: &LiteralValue| number(v).is_some_and(|v| v.is_finite() && v >= 0.);
        let valid = match window {
            LiteralValue::Vector(v) if v.len() == 2 => v.iter().all(span),
            LiteralValue::Matrix(v) if v.iter().flatten().count() == 2 => {
                v.iter().flatten().all(span)
            }
            _ => span(window) && number(window).is_some_and(|v| v > 0.),
        };
        if !valid {
            return Err("invalid sample-point window");
        }
        0
    } else {
        count_trim(window).ok_or("invalid moving window length")?
    };
    let Some(mut dims) = request.arguments[0].shape.known_dims() else {
        return Ok(ShapeFact::Unknown);
    };
    let axis = if let Some(axis) = axis {
        axis
    } else {
        // An unknown earlier extent can change the default first nonsingleton.
        let mut selected = None;
        for (index, dim) in dims.iter().enumerate() {
            match dim {
                Some(1) => {}
                Some(_) => {
                    selected = Some(index);
                    break;
                }
                None => return Ok(ShapeFact::Unknown),
            }
        }
        selected.unwrap_or(0)
    };
    if let Some(len) = samples {
        if dims
            .get(axis)
            .copied()
            .unwrap_or(Some(1))
            .is_some_and(|n| n != len)
        {
            return Err("SamplePoints length must match the selected dimension length");
        }
    }
    let rank = dims.len().max(axis + 1);
    if rank > dims.len() {
        // A huge literal dimension must not allocate its runtime shape in the
        // compiler; preserve the known rank without materializing all extents.
        return Ok(ShapeFact::Ranked { rank });
    }
    if discard {
        dims[axis] = dims[axis].map(|extent| extent.saturating_sub(trim));
    }
    Ok(ShapeFact::from(dims))
}
