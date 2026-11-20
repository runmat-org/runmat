use runmat_value::NumericScalar;

use crate::builtins::array::binning::interval as boundary;
use crate::builtins::common::grouping_keys::format_integer;

pub(super) fn interval(
    lower: NumericScalar,
    upper: NumericScalar,
    index: usize,
    count: usize,
    included_right: bool,
) -> String {
    let number = |value: NumericScalar| {
        value
            .into_int_value()
            .as_ref()
            .map(format_integer)
            .unwrap_or_else(|| format_number(value.materialize_f64()))
    };
    boundary::label(&number(lower), &number(upper), index, count, included_right)
}

pub(super) fn floating_interval(
    lower: f64,
    upper: f64,
    index: usize,
    count: usize,
    included_right: bool,
) -> String {
    boundary::label(
        &format_number(lower),
        &format_number(upper),
        index,
        count,
        included_right,
    )
}

fn format_number(value: f64) -> String {
    if value == f64::INFINITY {
        "Inf".into()
    } else if value == f64::NEG_INFINITY {
        "-Inf".into()
    } else if value.fract() == 0.0 {
        format!("{value:.0}")
    } else {
        value.to_string()
    }
}
