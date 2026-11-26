//! Categorical summaries borrow the real dictionary and typed observations.
use super::*;
use crate::builtins::table;

/// Categorical and legacy nominal arrays share the category storage owner;
/// `summary(A)` of a nominal array counts each level per column
/// (stats/nominal.html, "Create and Manipulate Nominal Arrays").
pub(super) fn is_categorical(value: &Value) -> bool {
    matches!(value, Value::Object(object) if table::categorical_label_view(object).is_ok())
}
pub(super) fn shape(value: &Value) -> BuiltinResult<&[usize]> {
    let Value::Object(object) = value else {
        unreachable!("categorical admission")
    };
    Ok(table::categorical_label_view(object)?.shape())
}
pub(super) fn is_ordinal(value: &Value) -> BuiltinResult<bool> {
    let Value::Object(object) = value else {
        unreachable!("categorical admission")
    };
    Ok(table::categorical_label_view(object)?.is_ordinal())
}
pub(super) fn qualify(_value: &Value, options: &Options) -> BuiltinResult<()> {
    if !matches!(options.axis, Value::Num(_)) {
        return Err(invalid("categorical summaries require a scalar operating dimension, not all or a dimension vector"));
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

/// Display label of the per-category count rows.
pub(super) const DISPLAY_COUNTS: &str = "Counts";

/// Category counts in dictionary order, unused categories included. A
/// returned structure carries `Categories` (a column cell array of category
/// names) and `Counts` (the per-category counts concatenated along the
/// operating dimension). The display keeps each label with its count row.
pub(super) async fn counts(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    axis: &Value,
    display: bool,
) -> BuiltinResult<Vec<SummaryField>> {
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
    let labels = rows
        .iter()
        .map(|(label, _)| match label {
            Value::String(text) => {
                Value::CharArray(CharArray::new_row(text.as_str().unwrap_or("")))
            }
            _ => unreachable!("dictionary labels are strings"),
        })
        .collect::<Vec<_>>();
    publish_counts(runtime, "Categories", labels, rows, axis, display).await
}

/// Shared publication for labelled counts (categories and enumeration
/// members): one display row per label, or a label field and `Counts`.
pub(super) async fn publish_counts(
    runtime: Option<&RuntimeContext>,
    label_field: &'static str,
    labels: Vec<Value>,
    rows: Vec<(Value, RootedValue)>,
    axis: &Value,
    display: bool,
) -> BuiltinResult<Vec<SummaryField>> {
    let count = rows.len();
    if display {
        let values = rows
            .iter()
            .flat_map(|(label, count)| [label.clone(), count.value().clone()])
            .collect();
        let cell = runmat_value::CellArray::new(values, count, 2).map_err(invalid)?;
        return Ok(vec![(
            DISPLAY_COUNTS.into(),
            RootedValue::in_optional_context(Value::Cell(cell), runtime)?,
        )]);
    }
    let names = runmat_value::CellArray::new(labels, count, 1).map_err(invalid)?;
    let counts = if rows.is_empty() {
        RootedValue::in_optional_context(
            Value::Tensor(Tensor::new(vec![], vec![0, 1]).map_err(invalid)?),
            runtime,
        )?
    } else {
        let mut values = Vec::with_capacity(count + 1);
        values.push(axis.clone());
        values.extend(rows.iter().map(|(_, count)| count.value().clone()));
        call(runtime, "cat", &values).await?
    };
    Ok(vec![
        (
            label_field.into(),
            RootedValue::in_optional_context(Value::Cell(names), runtime)?,
        ),
        ("Counts".into(), counts),
    ])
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
