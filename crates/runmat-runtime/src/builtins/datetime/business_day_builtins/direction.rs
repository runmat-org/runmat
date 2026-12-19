use super::*;
use runmat_builtins::BusinessDayDirection;

pub(super) fn business_directions(
    value: Option<&Value>,
) -> BuiltinResult<(Vec<BusinessDayDirection>, Vec<usize>)> {
    let invalid = || {
        datetime_argument_error(
            "busdate: expected 1, -1, follow, previous, modifiedfollow or modifiedprevious",
        )
    };
    let named = |s: &str| BusinessDayDirection::named(s).ok_or_else(invalid);
    let scalar = |direction| Ok((vec![direction], vec![1, 1]));
    let Some(value) = value else {
        return scalar(named("follow")?);
    };
    match value {
        Value::String(_) | Value::CharArray(_) => scalar(named(&scalar_text(value, "DirFlag")?)?),
        Value::StringArray(a) => Ok((
            a.data()
                .iter()
                .map(|s| named(nonmissing_text(s, "DirFlag")?))
                .collect::<BuiltinResult<_>>()?,
            a.shape().to_vec(),
        )),
        Value::Cell(a) => Ok((
            a.data()
                .iter()
                .map(|v| named(&scalar_text(v, "DirFlag")?))
                .collect::<BuiltinResult<_>>()?,
            a.shape().to_vec(),
        )),
        _ => {
            let flags =
                tensor::value_into_tensor_for("busdate", value.clone()).map_err(datetime_error)?;
            let values = tensor::tensor_values_f64_cow(&flags);
            if values.is_empty() {
                return scalar(named("follow")?);
            }
            Ok((
                values
                    .iter()
                    .map(|&v| BusinessDayDirection::numeric(v).ok_or_else(invalid))
                    .collect::<BuiltinResult<_>>()?,
                flags.shape().to_vec(),
            ))
        }
    }
}
