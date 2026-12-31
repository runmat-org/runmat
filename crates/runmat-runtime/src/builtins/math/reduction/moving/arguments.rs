//! Borrowed controls after the rooted caller has gathered resident controls.
use super::keywords::{keyword, Keyword};
use super::*;
mod counts;
mod samples;
pub(super) use counts::{parse_variance_normalization, parse_window};
use samples::{parse_sample_points, parse_sample_window};

pub(super) async fn parse_moving_args(
    name: &'static str,
    op: MovingOp,
    controls: runmat_builtins::MovingControls,
    k: &Value,
    rest: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<ParsedMoving> {
    let nan_mode = match controls.omit {
        None => op.default_nan_mode(),
        Some(true) => NanMode::Omit,
        Some(false) => NanMode::Include,
    };
    let normalization = match controls.weight {
        Some(index) => parse_variance_normalization(name, &rest[index])?
            .ok_or_else(|| invalid_argument(name, "normalization flag must be 0 or 1"))?,
        None => VarianceNormalization::Sample,
    };
    let dim = match controls.dimension {
        None => None,
        Some(index) => Some(
            tensor::dimension_from_value_async(&rest[index], name, false)
                .await
                .map_err(|err| invalid_argument(name, err))?
                .ok_or_else(|| invalid_argument(name, "dimension must be a positive scalar"))?,
        ),
    };
    let endpoints = match controls.endpoint {
        Some(index) => parse_endpoints(name, &rest[index])?,
        None => Endpoints::Shrink,
    };
    let sample_points = match controls.points {
        Some(index) => Some(parse_sample_points(name, &rest[index]).await?),
        None => None,
    };
    let window = if sample_points.is_some() {
        parse_sample_window(name, k).await?
    } else {
        parse_window(name, k)?
    };
    Ok(ParsedMoving {
        window,
        dim,
        nan_mode,
        endpoints,
        sample_points,
        normalization,
    })
}

fn parse_endpoints(name: &'static str, value: &Value) -> BuiltinResult<Endpoints> {
    if let Some(text) = keyword(value) {
        return match text {
            Keyword::Shrink => Ok(Endpoints::Shrink),
            Keyword::Discard => Ok(Endpoints::Discard),
            Keyword::Fill => Ok(Endpoints::FillDefault),
            _ => Err(invalid_argument(
                name,
                format!(
                    "{name}: unsupported Endpoints value '{}'",
                    value_as_string(name, value)?
                        .unwrap_or_default()
                        .to_ascii_lowercase()
                ),
            )),
        };
    }
    let scalar = scalar_numeric(value).ok_or_else(|| {
        invalid_argument(
            name,
            format!("{name}: Endpoints must be a keyword or scalar fill value"),
        )
    })?;
    Ok(Endpoints::Fill(scalar))
}
