//! Prepare grouping keys, retaining any categorical variables exposed to callers.

use super::{builtin, invalid, options, BuiltinResult, Controls, GroupColumn, RootedValue};
use crate::context::RuntimeContext;
use runmat_value::Value;

mod calendar;
mod elapsed;
mod explicit;
mod regular;

pub(super) struct Prepared {
    pub(super) columns: Vec<GroupColumn>,
    pub(super) labels: Vec<(String, RootedValue)>,
}

pub(super) async fn prepare(
    runtime: Option<&RuntimeContext>,
    columns: Vec<GroupColumn>,
    controls: &Controls<'_>,
    table: bool,
) -> BuiltinResult<Prepared> {
    let Some(specification) = controls.bins else {
        return Ok(Prepared {
            columns,
            labels: Vec::new(),
        });
    };
    let specifications = match specification {
        Value::Cell(cell) => cell.data(),
        value => std::slice::from_ref(value),
    };
    let source_count = columns.len();
    let scheme_count = specifications.len();
    if scheme_count == 0 || (source_count != scheme_count && source_count != 1 && scheme_count != 1)
    {
        return Err(invalid(
            "grouptransform: specify one binning scheme for all grouping variables, one per variable, or several for a single variable",
        ));
    }
    let mut out = Prepared {
        columns: Vec::with_capacity(source_count.max(scheme_count)),
        labels: Vec::new(),
    };
    if source_count == 1 && scheme_count > 1 {
        for scheme in specifications {
            apply(
                runtime,
                &mut out,
                columns[0].clone(),
                scheme,
                controls.include_right,
                table,
            )
            .await?;
        }
    } else {
        for (index, column) in columns.into_iter().enumerate() {
            let scheme = &specifications[if scheme_count == 1 { 0 } else { index }];
            apply(
                runtime,
                &mut out,
                column,
                scheme,
                controls.include_right,
                table,
            )
            .await?;
        }
    }
    Ok(out)
}

async fn apply(
    runtime: Option<&RuntimeContext>,
    out: &mut Prepared,
    mut column: GroupColumn,
    scheme: &Value,
    include_right: bool,
    table: bool,
) -> BuiltinResult<()> {
    if matches!(scheme, Value::Object(object) if object.is_class(runmat_types::standard::DATETIME))
    {
        let labels = explicit::project(runtime, column.value(), scheme, include_right).await?;
        return retain_labels(out, column, "disc", labels);
    }
    let name = options::text(scheme).map(|name| name.to_ascii_lowercase());
    if let Some(unit) = name.as_deref().and_then(calendar::Unit::from_name) {
        let labels = if elapsed::is_fixed_duration(column.value()) {
            elapsed::project(runtime, column.value(), unit.name(), include_right).await?
        } else {
            calendar::project(runtime, column.value(), unit, include_right).await?
        };
        return retain_labels(out, column, unit.name(), labels);
    }
    if let Some((name, component)) = name
        .as_deref()
        .and_then(|name| calendar::Component::from_name(name).map(|component| (name, component)))
    {
        let labels = component.project(runtime, column.value(), name).await?;
        return retain_labels(out, column, name, labels);
    }
    let named_component = match name.as_deref() {
        Some("none") => {
            out.columns.push(column);
            return Ok(());
        }
        Some("dayname") => Some(("dayname", "day")),
        Some("monthname") => Some(("monthname", "month")),
        Some(other) => {
            return Err(invalid(format!(
                "grouptransform: unsupported datetime binning scheme '{other}'",
            )))
        }
        None => None,
    };
    if let Some((prefix, component)) = named_component {
        if !matches!(column.value(), Value::Object(value) if value.is_class(runmat_types::standard::DATETIME))
        {
            return Err(invalid(format!(
                "grouptransform: '{prefix}' binning requires datetime grouping values",
            )));
        }
        let names = builtin(
            runtime,
            component,
            vec![column.value().clone(), Value::string("name")],
        )
        .await?;
        let labels = builtin(runtime, "categorical", vec![names.value().clone()]).await?;
        return retain_labels(out, column, prefix, labels);
    } else if table {
        crate::context::host_allocation::require_unbounded_workspace(
            runtime,
            "grouptransform",
            "numeric bin planning needs an unrestricted workspace",
        )?;
        let labels = super::super::groupcounts::numeric_group_categories(
            column.value(),
            scheme,
            include_right,
        )
        .map_err(|source| {
            let mut error = invalid("grouptransform: invalid numeric bin specification");
            error.source = Some(Box::new(source));
            error
        })?;
        let labels = RootedValue::in_optional_context(labels, runtime)?;
        column
            .replace_value(labels.value().clone())
            .map_err(|cause| cause.attach(invalid("grouptransform: invalid numeric bin labels")))?;
        out.labels.push((format!("disc_{}", column.name), labels));
    } else {
        super::super::groupcounts::apply_numeric_group_bins(
            std::slice::from_mut(&mut column),
            scheme,
            include_right,
        )?;
    }
    out.columns.push(column);
    Ok(())
}

fn retain_labels(
    out: &mut Prepared,
    mut column: GroupColumn,
    prefix: &str,
    labels: RootedValue,
) -> BuiltinResult<()> {
    column
        .replace_value(labels.value().clone())
        .map_err(|cause| cause.attach(invalid("grouptransform: invalid temporal bin labels")))?;
    out.labels
        .push((format!("{prefix}_{}", column.name), labels));
    out.columns.push(column);
    Ok(())
}
