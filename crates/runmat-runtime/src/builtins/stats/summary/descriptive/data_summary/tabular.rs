//! Selected table columns share array reductions and canonical Properties.
use super::*;
use crate::builtins::common::shape::{value_dimensions_borrowed, ValueDimensions};
use crate::builtins::table;
use runmat_value::StructValue;
mod timetable;

struct Controls<'a> {
    statistics: Option<&'a Value>,
    variables: Option<&'a Value>,
    high: bool,
}
fn controls(args: &BuiltinArguments) -> BuiltinResult<Controls<'_>> {
    if !(args.len() - 1).is_multiple_of(2) {
        return Err(invalid("tables accept Statistics, Detail and DataVariables name-value pairs, without an operating dimension"));
    }
    let mut result = Controls {
        statistics: None,
        variables: None,
        high: false,
    };
    let mut detail = false;
    for index in (1..args.len()).step_by(2) {
        match keyword(&args[index])?.as_deref() {
            Some("statistics") if result.statistics.is_none() => {
                result.statistics = args.get(index + 1)
            }
            Some("datavariables") if result.variables.is_none() => {
                result.variables = args.get(index + 1)
            }
            Some("detail") if !detail => {
                detail = true;
                result.high = match keyword(&args[index + 1])?.as_deref() {
                    Some("low") => false,
                    Some("high") => true,
                    _ => return Err(invalid("Detail must be low or high")),
                };
            }
            _ => return Err(invalid("unknown or repeated table summary option")),
        }
    }
    Ok(result)
}
fn text(runtime: Option<&RuntimeContext>, value: &Value) -> BuiltinResult<String> {
    if !matches!(
        value,
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
    ) {
        return Err(invalid("table description and unit metadata must be text"));
    }
    crate::call::argument_text::convert(value, runtime).map(|text| text.to_string())
}
fn column_text(
    runtime: Option<&RuntimeContext>,
    properties: &StructValue,
    name: &str,
    index: usize,
    width: usize,
) -> BuiltinResult<Value> {
    match properties.fields.get(name) {
        Some(Value::StringArray(values)) => {
            values.validate_layout().map_err(invalid)?;
            if crate::builtins::common::shape::effective_rank(values.shape()) > 2
                || values.shape().iter().filter(|&&size| size > 1).count() > 1
            {
                return Err(invalid(format!("{name} must be a metadata vector")));
            }
        }
        Some(Value::Cell(values))
            if crate::builtins::common::shape::effective_rank(&values.shape) > 2
                || values.shape.iter().filter(|&&size| size > 1).count() > 1 =>
        {
            return Err(invalid(format!("{name} must be a metadata vector")));
        }
        _ => {}
    }
    let value = match properties.fields.get(name) {
        None => String::new(),
        Some(Value::StringArray(values)) if values.data().is_empty() => String::new(),
        Some(Value::StringArray(values)) if values.data().len() == width => values.data()[index]
            .as_str()
            .ok_or_else(|| invalid(format!("{name} cannot contain missing metadata")))?
            .to_owned(),
        Some(Value::Cell(values)) if values.data().is_empty() => String::new(),
        Some(Value::Cell(values)) if values.data().len() == width => {
            text(runtime, &values.data()[index])?
        }
        Some(value) if width == 1 => text(runtime, value)?,
        _ => {
            return Err(invalid(format!(
                "{name} must have one metadata element per table variable"
            )))
        }
    };
    Ok(Value::CharArray(CharArray::new_row(&value)))
}
fn empty_continuity(properties: &StructValue) -> BuiltinResult<Value> {
    match properties.fields.get("VariableContinuity") {
        None => Ok(Value::Tensor(
            Tensor::new(vec![], vec![0, 0]).map_err(invalid)?,
        )),
        Some(Value::Tensor(value)) if value.is_empty() => Ok(Value::Tensor(value.clone())),
        _ => Err(frontier(
            "nonempty VariableContinuity requires canonical typed continuity-element projection",
        )),
    }
}
fn custom_metadata(properties: &StructValue) -> BuiltinResult<()> {
    match properties.fields.get("CustomProperties") {
        None => Ok(()),
        Some(Value::Struct(value)) if value.fields.is_empty() => Ok(()),
        Some(Value::Tensor(value)) if value.is_empty() => Ok(()),
        _ => Err(frontier("custom table/variable summary metadata requires its declared per-variable property owner")),
    }
}

pub(super) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    args: &BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    workspace(runtime)?;
    let Value::Object(object) = &args[0] else {
        unreachable!("tabular admission")
    };
    let controls = controls(args)?;
    let height = table::table_height(object)?;
    let names = table::table_variable_names_from_object(object)?;
    let properties = table::table_summary_properties(runtime, object)?;
    custom_metadata(&properties)?;
    let continuity = empty_continuity(&properties)?;
    let (row_name, row_summary) = if object.is_class(table::TIMETABLE_CLASS) {
        let (name, summary) =
            timetable::summarize_axis(runtime, object, controls.statistics).await?;
        if names.contains(&name) {
            return Err(invalid(
                "row-time dimension name collides with a data variable",
            ));
        }
        (Some(name), Some(summary))
    } else {
        (None, None)
    };
    let selected = match controls.variables {
        Some(selector) => {
            table::parse_data_variable_selector(runtime, selector, object, &names).await?
        }
        None => names.clone(),
    };
    workspace(runtime)?;
    if selected
        .iter()
        .enumerate()
        .any(|(index, name)| selected[..index].contains(name))
    {
        return Err(frontier(
            "repeated DataVariables selections need a duplicate-field oracle",
        ));
    }
    let columns = table::table_variables_ref(object)?
        .ok_or_else(|| invalid("table has no canonical variable storage"))?;
    let mut summaries = Vec::with_capacity(selected.len() + usize::from(row_summary.is_some()));
    if let (Some(name), Some(summary)) = (row_name.as_deref(), row_summary) {
        summaries.push((name, summary));
    }
    let mut cooperation = runtime.map(RuntimeContext::cpu_cooperation);
    for name in &selected {
        if let Some(cooperation) = &mut cooperation {
            cooperation
                .checkpoint(1)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
        }
        workspace(runtime)?;
        let index = names
            .iter()
            .position(|original| original == name)
            .ok_or_else(|| invalid("selected variable is not in the canonical name order"))?;
        let value = columns
            .fields
            .get(name)
            .ok_or_else(|| invalid(format!("missing table variable '{name}'")))?;
        if table::value_row_count(value)? != height {
            return Err(invalid(
                "table variable height disagrees with the observation owner",
            ));
        }
        let shape = if categorical::is_categorical(value) {
            ValueDimensions::Stored(categorical::shape(value)?)
        } else {
            value_dimensions_borrowed(value)?
        };
        let integer = matches!(value, Value::Int(_))
            || matches!(value, Value::Tensor(value) if value.integer_storage().is_some());
        let mut values = vec![value.clone(), Value::Num(1.0)];
        if let Some(statistics) = controls.statistics {
            values.extend([Value::from("Statistics"), statistics.clone()]);
        }
        let arguments = BuiltinArguments::from_borrowed(&values, runtime)?;
        // Table variables always reduce observations (dimension one), including
        // a one-row variable with several data columns.
        let mut options = options(&arguments, shape.as_slice(), integer)?;
        if matches!(value, Value::String(_) | Value::StringArray(_)) {
            // Named numeric statistics are inapplicable to string variables.
            // This is a documented type decision, not caught-error omission.
            options
                .statistics
                .retain(|statistic| matches!(statistic, Statistic::Missing | Statistic::Unique));
        } else if !matches!(
            value,
            Value::Num(_)
                | Value::Int(_)
                | Value::Tensor(_)
                | Value::Bool(_)
                | Value::LogicalArray(_)
        ) && !categorical::is_categorical(value)
            && !options.statistics.is_empty()
        {
            return Err(frontier(format!("variable '{name}' requires its {} summary statistics owner; select supported variables or request Statistics='none'", crate::builtins::introspection::class_identity::class_name_view(value))));
        }
        let fields = summary_fields(runtime, value, shape.as_slice(), &options).await?;
        let description = RootedValue::in_optional_context(
            column_text(
                runtime,
                &properties,
                "VariableDescriptions",
                index,
                names.len(),
            )?,
            runtime,
        )?;
        let units = RootedValue::in_optional_context(
            column_text(runtime, &properties, "VariableUnits", index, names.len())?,
            runtime,
        )?;
        let extra = [
            ("Description", description.value()),
            ("Units", units.value()),
            ("Continuity", &continuity),
        ];
        let summary = crate::execution::construct_struct_from_fields_in_optional_context(
            runtime,
            fields[..2]
                .iter()
                .map(|(name, value)| (*name, value.value()))
                .chain(extra.iter().copied())
                .chain(
                    fields[2..]
                        .iter()
                        .map(|(name, value)| (*name, value.value())),
                ),
        )?;
        summaries.push((name.as_str(), summary));
    }
    workspace(runtime)?;
    if crate::output_count::current_output_count_in(runtime) == Some(0) {
        display(runtime, &args[0], &properties, &summaries, controls.high)?;
        return RootedValue::in_optional_context(Value::output_list(Vec::<Value>::new()), runtime);
    }
    crate::execution::construct_struct_from_fields_in_optional_context(
        runtime,
        summaries.iter().map(|(name, value)| (*name, value.value())),
    )
}

fn display(
    runtime: Option<&RuntimeContext>,
    source: &Value,
    properties: &StructValue,
    summaries: &[(&str, RootedValue)],
    high: bool,
) -> BuiltinResult<()> {
    workspace(runtime)?;
    let _scope = runtime.map(RuntimeContext::enter);
    let line =
        |text| crate::console::record_console_line(crate::console::ConsoleStream::Stdout, text);
    line(table::table_summary_text(source)?)?;
    if let Some(description) = properties.fields.get("Description") {
        let description = text(runtime, description)?;
        if !description.is_empty() {
            line(format!("Description: {description}"))?;
        }
    }
    if high {
        for (name, value) in &properties.fields {
            if matches!(
                name,
                "Description"
                    | "VariableNames"
                    | "VariableDescriptions"
                    | "VariableUnits"
                    | "VariableContinuity"
            ) {
                continue;
            }
            let rendered = crate::builtins::io::disp::format_for_disp(value);
            line(format!("{name}: {}", rendered.join("\n    ")))?;
        }
    }
    line("Variables:".to_owned())?;
    for (name, summary) in summaries {
        let Value::Struct(fields) = summary.value() else {
            unreachable!("published variable summary")
        };
        let class = text(runtime, &fields.fields["Type"])?;
        let unit = fields
            .fields
            .get("Units")
            .map(|value| text(runtime, value))
            .transpose()?
            .unwrap_or_default();
        let description = fields
            .fields
            .get("Description")
            .map(|value| text(runtime, value))
            .transpose()?
            .unwrap_or_default();
        let column_label = match &fields.fields["Size"] {
            Value::Tensor(size) if size.len() == 2 => size
                .numeric_value_at(1)
                .filter(|size| size.materialize_f64() > 1.)
                .map(|size| format!("{}-column ", size.materialize_f64()))
                .unwrap_or_default(),
            _ => String::new(),
        };
        line(format!(
            "    {name}: {column_label}{class}{}{}",
            if unit.is_empty() {
                String::new()
            } else {
                format!(" ({unit})")
            },
            if description.is_empty() {
                String::new()
            } else {
                format!(" — {description}")
            }
        ))?;
        if high {
            for field in ["Size", "Continuity"] {
                let Some(value) = fields.fields.get(field) else {
                    continue;
                };
                let rendered = crate::builtins::io::disp::format_for_disp(value);
                line(format!(
                    "        {field}: {}",
                    rendered.join("\n            ")
                ))?;
            }
        }
        for (field, value) in fields.fields.iter() {
            if matches!(
                field,
                "Size" | "Type" | "Description" | "Units" | "Continuity"
            ) {
                continue;
            }
            // The reference's high detail adds category labels and counts.
            // The producer still prepares them before any console writes.
            if !high && field == "counts" && matches!(value, Value::Cell(_)) {
                continue;
            }
            let rendered = statistic_lines(field, value)?;
            line(format!(
                "        {field}: {}",
                rendered.join("\n            ")
            ))?;
        }
    }
    Ok(())
}
