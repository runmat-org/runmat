use super::*;

pub(super) async fn parse_topk_args(
    kind: TopKKind,
    rest: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<TopKArgs> {
    let descriptor = match kind {
        TopKKind::Max => &MAXK_DESCRIPTOR,
        TopKKind::Min => &MINK_DESCRIPTOR,
    };
    let form = TopKForm::select(descriptor, rest.len() + 1).ok_or_else(|| {
        topk_invalid_argument(
            kind,
            if rest.is_empty() {
                "k is required"
            } else {
                "unexpected top-k arguments"
            },
        )
    })?;
    let k = parse_k(kind, &rest[0]).await?;
    let dim = if let Some(i) = form.dimension {
        let host = gpu_helpers::gather_value_async(&rest[i - 1])
            .await
            .map_err(|error| topk_invalid_argument(kind, error.message()))?;
        Some(
            tensor::dimension_from_value_async(&host, kind.name(), false)
                .await
                .map_err(|message| topk_invalid_argument(kind, message))?
                .ok_or_else(|| {
                    topk_invalid_argument(kind, "dimension must be a positive integer scalar")
                })?,
        )
    } else {
        None
    };
    let comparison = if let Some(i) = form.option {
        if !keyword_of(&rest[i - 1])?
            .as_deref()
            .is_some_and(TopKForm::accepts_option)
        {
            return Err(topk_invalid_argument(kind, "expected ComparisonMethod"));
        }
        parse_comparison(kind, &rest[i])?
    } else {
        ComparisonMethod::Auto
    };
    Ok(TopKArgs { k, dim, comparison })
}

pub(super) async fn parse_k(kind: TopKKind, value: &Value) -> BuiltinResult<usize> {
    // A resident integer selector must cross the owner boundary as native
    // integer storage, not through the generic scalar-double adapter.
    let host = gpu_helpers::gather_value_async(value)
        .await
        .map_err(|error| topk_invalid_argument(kind, error.message()))?;
    if let Some(integer) = tensor::scalar_integer_value(&host) {
        return parse_integer_k(kind, &integer);
    }
    let Some(raw) = tensor::scalar_f64_from_value_async(&host)
        .await
        .map_err(|message| topk_invalid_argument(kind, message))?
    else {
        return Err(topk_invalid_argument(kind, "k must be a numeric scalar"));
    };
    if !raw.is_finite() {
        return Err(topk_invalid_argument(kind, "k must be finite"));
    }
    let rounded = raw.round();
    if (rounded - raw).abs() > 1e-6 {
        return Err(topk_invalid_argument(kind, "k must be an integer"));
    }
    if rounded < 0.0 {
        return Err(topk_invalid_argument(kind, "k must be nonnegative"));
    }
    if rounded > usize::MAX as f64 || (usize::BITS == 64 && rounded == usize::MAX as f64) {
        return Err(topk_invalid_argument(
            kind,
            "k is outside the supported range",
        ));
    }
    Ok(rounded as usize)
}

pub(super) fn parse_integer_k(kind: TopKKind, value: &IntValue) -> BuiltinResult<usize> {
    value.try_to_usize().ok_or_else(|| {
        topk_invalid_argument(
            kind,
            "k must be a nonnegative integer in the supported range",
        )
    })
}

pub(super) fn parse_comparison(kind: TopKKind, value: &Value) -> BuiltinResult<ComparisonMethod> {
    let Some(keyword) = keyword_of(value)? else {
        return Err(topk_invalid_argument(
            kind,
            "'ComparisonMethod' expects a string value",
        ));
    };
    ComparisonMethod::parse(&keyword).ok_or_else(|| {
        topk_invalid_argument(kind, format!("unsupported ComparisonMethod '{keyword}'"))
    })
}
