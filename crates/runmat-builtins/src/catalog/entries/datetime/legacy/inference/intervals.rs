use super::*;

pub(in super::super) fn eomday(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let mut diagnostics = Vec::new();
    check_arity(
        request,
        entry,
        request.arguments.len() == 2,
        &mut diagnostics,
    );
    check_numeric(request, 2, &mut diagnostics);
    let shape = if request.arguments.len() >= 2 {
        match scalar_or_matching_shape(&request.arguments[0].shape, &request.arguments[1].shape) {
            Ok(shape) => shape,
            Err(_) => {
                diagnostics.push(argument_error(
                    "RM-EOMDAY-SHAPE",
                    "year and month must be scalar or have matching sizes",
                    1,
                ));
                ShapeFact::Unknown
            }
        }
    } else {
        ShapeFact::Unknown
    };
    finish(entry, request, vec![real_double(shape)], diagnostics)
}

pub(in super::super) fn etime(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    check_arity(
        request,
        entry,
        request.arguments.len() == 2,
        &mut diagnostics,
    );
    check_numeric(request, 2, &mut diagnostics);
    let shape = if request.arguments.len() >= 2 {
        let left = datevec_rows(&request.arguments[0]);
        let right = datevec_rows(&request.arguments[1]);
        match scalar_or_matching_shape(&left, &right) {
            Ok(shape) => shape,
            Err(_) => {
                diagnostics.push(argument_error(
                    "RM-ETIME-SHAPE",
                    "date-vector row counts must be scalar or match",
                    1,
                ));
                ShapeFact::Unknown
            }
        }
    } else {
        ShapeFact::Unknown
    };
    finish(entry, request, vec![real_double(shape)], diagnostics)
}

fn datevec_rows(value: &ValueFact) -> ShapeFact {
    let Some(dims) = value.shape.known_dims() else {
        return ShapeFact::Unknown;
    };
    if dims.len() >= 2 && matches!(dims[1], Some(3 | 6)) {
        ShapeFact::from(vec![dims[0], Some(1)])
    } else if matches!(value.shape.element_count(), Some(3 | 6)) {
        ShapeFact::Scalar
    } else {
        ShapeFact::Unknown
    }
}

pub(in super::super) fn isbetween(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let mut diagnostics = Vec::new();
    check_arity(
        request,
        entry,
        request.arguments.len() == 3,
        &mut diagnostics,
    );
    check_date(request, 3, &mut diagnostics);
    let shape = if request.arguments.len() >= 3 {
        let a = date_array_shape(&request.arguments[0]);
        let b = date_array_shape(&request.arguments[1]);
        let c = date_array_shape(&request.arguments[2]);
        match broadcast_shape(&a, &b).and_then(|ab| broadcast_shape(&ab, &c)) {
            Ok(shape) => shape,
            Err(_) => {
                diagnostics.push(argument_error(
                    "RM-ISBETWEEN-SHAPE",
                    "date bounds cannot broadcast",
                    2,
                ));
                ShapeFact::Unknown
            }
        }
    } else {
        ShapeFact::Unknown
    };
    finish(entry, request, vec![logical(shape)], diagnostics)
}

fn scalar_or_matching_shape(left: &ShapeFact, right: &ShapeFact) -> Result<ShapeFact, ()> {
    if left.element_count() == Some(1) {
        return Ok(right.clone());
    }
    if right.element_count() == Some(1) {
        return Ok(left.clone());
    }
    let left_known = left
        .known_dims()
        .is_some_and(|dims| dims.iter().all(Option::is_some));
    let right_known = right
        .known_dims()
        .is_some_and(|dims| dims.iter().all(Option::is_some));
    match (left_known, right_known) {
        (true, true) if left.is_proven_equivalent(right) => Ok(left.clone()),
        (true, true) => Err(()),
        _ => Ok(ShapeFact::Unknown),
    }
}
