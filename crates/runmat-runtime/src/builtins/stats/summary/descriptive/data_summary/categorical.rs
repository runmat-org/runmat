//! Categorical summaries borrow the real dictionary and typed observations.
use super::*;
use crate::builtins::table;

pub(super) fn is_categorical(value: &Value) -> bool {
    matches!(value, Value::Object(object) if object.is_class(runmat_types::standard::CATEGORICAL))
}
pub(super) fn shape(value: &Value) -> BuiltinResult<&[usize]> {
    let Value::Object(object) = value else {
        unreachable!("categorical admission")
    };
    Ok(table::categorical_label_view(object)?.shape())
}
pub(super) fn defaults(value: &Value) -> BuiltinResult<&'static [Statistic]> {
    let Value::Object(object) = value else {
        unreachable!("categorical admission")
    };
    if table::categorical_label_view(object)?.is_ordinal() {
        return Ok(&[
            Statistic::Counts,
            Statistic::Missing,
            Statistic::Min,
            Statistic::Median,
            Statistic::Max,
        ]);
    }
    Ok(&[Statistic::Counts, Statistic::Missing])
}
pub(super) fn qualify(value: &Value, options: &Options) -> BuiltinResult<()> {
    let Value::Object(object) = value else {
        unreachable!("categorical admission")
    };
    if !matches!(options.axis, Value::Num(_)) {
        return Err(invalid("categorical summaries require a scalar operating dimension, not all or a dimension vector"));
    }
    let ordinal = table::categorical_label_view(object)?.is_ordinal();
    if options.statistics.iter().any(|statistic| {
        !matches!(statistic, Statistic::Counts | Statistic::Missing)
            && !(ordinal
                && matches!(
                    statistic,
                    Statistic::Min | Statistic::Median | Statistic::Max
                ))
    }) {
        return Err(frontier("categorical statistics beyond counts, nummissing and canonical ordinal min/median/max require their typed owners"));
    }
    Ok(())
}

pub(super) async fn missing(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    axis: &Value,
) -> BuiltinResult<RootedValue> {
    workspace(runtime)?;
    let Value::Object(object) = value else {
        unreachable!("categorical admission")
    };
    let view = table::categorical_label_view(object)?;
    view.checked_dictionary(runtime).await?;
    let mask = view.observation_mask(runtime, None).await?;
    call(runtime, "sum", &[mask.value().clone(), axis.clone()]).await
}

/// Internal presentation rows keep arbitrary labels as Values, never struct
/// keys. Structured Counts publication stays fenced until the release oracle.
pub(super) async fn counts(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    axis: &Value,
) -> BuiltinResult<RootedValue> {
    workspace(runtime)?;
    let Value::Object(object) = value else {
        unreachable!("categorical admission")
    };
    let view = table::categorical_label_view(object)?;
    let dictionary = view.checked_dictionary(runtime).await?;
    let mut rows = Vec::with_capacity(dictionary.len());
    if dictionary.is_empty() {
        // Even a zero-category source must not conceal malformed nonmissing
        // observations. The same decoder owns their validity.
        let _ = view.observation_mask(runtime, None).await?;
    }
    for label in dictionary {
        let mask = view.observation_mask(runtime, label.as_str()).await?;
        let count = call(runtime, "sum", &[mask.value().clone(), axis.clone()]).await?;
        rows.push((Value::String(label.clone()), count));
    }
    workspace(runtime)?;
    let count = rows.len();
    let values = rows
        .iter()
        .flat_map(|(label, count)| [label.clone(), count.value().clone()])
        .collect();
    let cell = runmat_value::CellArray::new(values, count, 2).map_err(invalid)?;
    RootedValue::in_optional_context(Value::Cell(cell), runtime)
}

/// The ordinary formatter would summarize a vector inside a cell by shape.
/// Format each private count row's actual numeric array instead, preserving all
/// dimensional groups and escaping labels through the shared text formatter.
pub(super) fn count_lines(value: &Value) -> BuiltinResult<Vec<String>> {
    let Value::Cell(rows) = value else {
        return Err(invalid(
            "categorical presentation rows require a cell owner",
        ));
    };
    rows.validate_layout().map_err(invalid)?;
    if rows.cols != 2 || rows.shape.len() != 2 {
        return Err(invalid("invalid categorical presentation row shape"));
    }
    let mut lines = Vec::new();
    for row in rows.data().chunks_exact(2) {
        let Value::String(label) = &row[0] else {
            return Err(invalid(
                "categorical presentation label must retain its text owner",
            ));
        };
        let label = Value::StringArray(
            runmat_value::StringArray::from_elements_unbounded(vec![label.clone()], vec![1, 1])
                .map_err(invalid)?,
        );
        let label = crate::builtins::io::disp::format_for_disp(&label).join(" ");
        let values = crate::builtins::io::disp::format_for_disp(&row[1]);
        lines.push(format!("{label}: {}", values.join("\n    ")));
    }
    Ok(lines)
}
