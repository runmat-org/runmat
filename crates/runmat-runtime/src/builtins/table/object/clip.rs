//! Table clipping retains the receiver's row and variable metadata.
use super::*;
use crate::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationError, HostAllocationPolicy, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::execution::RootedValue;

fn check(runtime: Option<&RuntimeContext>) -> BuiltinResult<()> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "clip",
        "tabular variable-selection and append metadata require an unrestricted workspace",
    )
}

fn bound_table(value: &Value) -> BuiltinResult<Option<&ObjectInstance>> {
    if let Value::Object(object) = value {
        if is_tabular_object(object) {
            table_variables_ref(object)?
                .ok_or_else(|| invalid_argument("clip: bound table has no variable storage"))?;
            if !object.is_class(TABLE_CLASS) || table_height(object)? != 1 {
                return Err(invalid_argument(
                    "clip: R2026a tabular bounds must be one-row tables",
                ));
            }
            return Ok(Some(object));
        }
    }
    Ok(None)
}

fn variable_bound<'a>(
    value: &'a Value,
    table: Option<&'a ObjectInstance>,
    name: &str,
) -> BuiltinResult<&'a Value> {
    match table {
        None => Ok(value),
        Some(table) => table_variables_ref(table)?
            .and_then(|vars| vars.fields.get(name))
            .ok_or_else(|| invalid_variable(format!("clip: bound table has no variable '{name}'"))),
    }
}

pub(crate) async fn clip_tabular(
    runtime: Option<&RuntimeContext>,
    x: &Value,
    lower: &Value,
    upper: &Value,
    options: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    if options.is_empty() {
        return replace_default(runtime, x, lower, upper, None, false).await;
    }
    if HostAllocationReceipt::policy(runtime).map_err(|cause| {
        host_allocation_runtime_error(
            runtime,
            "RunMat:clip:AllocationFailed",
            "clip: option authority is unavailable",
            cause,
        )
    })? == HostAllocationPolicy::Managed
    {
        let (selector, append) =
            managed_replacement_options(runtime.expect("managed policy has runtime"), options)?;
        return replace_default(runtime, x, lower, upper, selector, append).await;
    }
    check(runtime)?;
    let source = RootedValue::in_optional_context(x.clone(), runtime)?;
    let lower_root = RootedValue::in_optional_context(lower.clone(), runtime)?;
    let upper_root = RootedValue::in_optional_context(upper.clone(), runtime)?;
    let Value::Object(object) = source.value() else {
        return Err(invalid_argument("clip: expected tabular input"));
    };
    let lower = lower_root.value();
    let upper = upper_root.value();
    let lower_table = bound_table(lower)?;
    let upper_table = bound_table(upper)?;
    let names = table_variable_names_from_object(object)?;
    for bounds in [lower_table, upper_table].into_iter().flatten() {
        if table_variable_names_from_object(bounds)?
            .iter()
            .any(|name| !names.contains(name))
        {
            return Err(invalid_variable(
                "clip: bound tables contain an unknown input variable",
            ));
        }
    }
    let mut data_variables = None;
    let mut replace = None;
    if options.len() % 2 != 0 {
        return Err(invalid_argument("clip: expected name-value pairs"));
    }
    for pair in options.chunks_exact(2) {
        match scalar_text(&pair[0], "clip option")?
            .to_ascii_lowercase()
            .as_str()
        {
            "datavariables" if data_variables.is_none() => data_variables = pair.get(1),
            "replacevalues" if replace.is_none() => {
                replace = Some(match &pair[1] {
                    Value::LogicalArray(value) if value.data.len() == 1 => value.data[0] != 0,
                    value => zero_one_bool_scalar(value, "clip ReplaceValues")?,
                })
            }
            "datavariables" | "replacevalues" => {
                return Err(invalid_argument("clip: duplicate name-value option"))
            }
            _ => return Err(invalid_argument("clip: unrecognized name-value option")),
        }
    }
    let selected = if let Some(selector) = data_variables {
        parse_data_variable_selector(runtime, selector, object, &names).await?
    } else if let Some(bounds) = lower_table.or(upper_table) {
        let selected = table_variable_names_from_object(bounds)?;
        if let (Some(lower), Some(upper)) = (lower_table, upper_table) {
            let upper_names = table_variable_names_from_object(upper)?;
            let lower_names = table_variable_names_from_object(lower)?;
            if upper_names.len() != lower_names.len()
                || lower_names.iter().any(|name| !upper_names.contains(name))
            {
                return Err(invalid_variable(
                    "clip: bound tables must identify the same operated variables",
                ));
            }
        }
        // Traverse the input order even when bound tables reorder their names.
        if selected.iter().any(|name| !names.contains(name)) {
            return Err(invalid_variable(
                "clip: bound tables contain an unknown input variable",
            ));
        }
        names
            .iter()
            .filter(|name| selected.contains(name))
            .cloned()
            .collect()
    } else {
        names.clone()
    };
    validate_unique_names(&selected)?;
    let variables = table_variables_ref(object)?
        .ok_or_else(|| invalid_variable("clip: missing table variable storage"))?;
    let mut results = Vec::with_capacity(selected.len());
    let mut cooperation = runtime.map(RuntimeContext::cpu_cooperation);
    for name in &selected {
        check(runtime)?;
        let input = variables
            .fields
            .get(name)
            .ok_or_else(|| invalid_variable("clip: missing selected variable"))?;
        let lo = variable_bound(lower, lower_table, name)?;
        let hi = variable_bound(upper, upper_table, name)?;
        let result = Box::pin(crate::builtins::math::elementwise::clip::evaluate(
            runtime, input, lo, hi,
        ))
        .await?;
        check(runtime)?;
        results.push(result);
        if let Some(cooperation) = &mut cooperation {
            cooperation
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        check(runtime)?;
    }
    let append_names = (!replace.unwrap_or(true)).then(|| {
        selected
            .iter()
            .map(|name| format!("{name}_clipped"))
            .collect()
    });
    let transformed = selected.into_iter().zip(results).collect::<Vec<_>>();
    check(runtime)?;
    super::structure::publish_transformed_variables(runtime, object, &transformed, append_names)
}

/// Borrow source keys and bounds. Replacement updates one private record;
/// append retains only its admitted batch of rooted new columns and names.
async fn replace_default(
    runtime: Option<&RuntimeContext>,
    x: &Value,
    lower: &Value,
    upper: &Value,
    selector: Option<&Value>,
    append: bool,
) -> BuiltinResult<RootedValue> {
    let allocation = |message: &'static str, cause: HostAllocationError| {
        let mut error =
            host_allocation_runtime_error(runtime, "RunMat:clip:AllocationFailed", message, cause);
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        error
    };
    let owner = HostAllocationReceipt::capture_owner(runtime)
        .map_err(|cause| allocation("clip: tabular authority admission failed", cause))?;
    let check_owner = || {
        let result = match &owner {
            Some(owner) => owner.check(runtime.expect("owner has runtime")),
            None => HostAllocationReceipt::policy(runtime).and_then(|policy| {
                if policy == HostAllocationPolicy::Unbounded {
                    Ok(())
                } else {
                    Err(HostAllocationError::StaleAuthority)
                }
            }),
        };
        result.map_err(|cause| allocation("clip: tabular authority is no longer current", cause))
    };
    check_owner()?;
    let source = RootedValue::in_optional_context(x.clone(), runtime)?;
    let lower = RootedValue::in_optional_context(lower.clone(), runtime)?;
    let upper = RootedValue::in_optional_context(upper.clone(), runtime)?;
    let Value::Object(object) = source.value() else {
        return Err(invalid_argument("clip: expected tabular input"));
    };
    let variables = table_variables_ref(object)?
        .ok_or_else(|| invalid_variable("clip: missing variable storage"))?;
    let lower_table = bound_table(lower.value())?;
    let upper_table = bound_table(upper.value())?;
    let lower_vars = lower_table.map(table_variables_ref).transpose()?.flatten();
    let upper_vars = upper_table.map(table_variables_ref).transpose()?.flatten();
    let mut cooperation = runtime.map(RuntimeContext::cpu_cooperation);
    for bounds in [lower_vars, upper_vars].into_iter().flatten() {
        for (name, value) in bounds.fields.iter() {
            check_owner()?;
            if !variables.fields.contains_key(name) || value_row_count(value)? != 1 {
                return Err(invalid_variable(
                    "clip: each one-row bound variable must match an input variable",
                ));
            }
            if let Some(cooperation) = &mut cooperation {
                cooperation
                    .checkpoint(1)
                    .await
                    .map_err(|error| error.into_runtime_error_in_context(runtime))?;
            }
            check_owner()?;
        }
    }
    if let (None, Some(lower), Some(upper)) = (selector, lower_vars, upper_vars) {
        if lower.fields.len() != upper.fields.len() {
            return Err(invalid_variable(
                "clip: bound tables must identify the same operated variables",
            ));
        }
        for name in lower.fields.keys() {
            if !upper.fields.contains_key(name) {
                return Err(invalid_variable(
                    "clip: bound tables must identify the same operated variables",
                ));
            }
            if let Some(cooperation) = &mut cooperation {
                cooperation
                    .checkpoint(1)
                    .await
                    .map_err(|error| error.into_runtime_error_in_context(runtime))?;
            }
            check_owner()?;
        }
    }
    let selection: Option<DataVariableMask<'_>> = if let Some(selector) = selector {
        Some(
            managed_data_variable_mask(
                runtime.expect("managed options have runtime"),
                selector,
                object,
            )
            .await?,
        )
    } else {
        None
    };
    check_owner()?;
    let selected_bounds = if selection.is_some() {
        None
    } else {
        lower_vars.or(upper_vars)
    };
    let selected_count = match &selection {
        Some(selection) => {
            selection
                .selected_count(runtime.expect("managed selection has runtime"))
                .await?
        }
        None => selected_bounds.map_or(variables.fields.len(), |bounds| bounds.fields.len()),
    };
    check_owner()?;
    let rows = table_height(object)?;
    if selected_count == 0 {
        // Validate the source just as the transforming loop does, then retain
        // its exact record and metadata without constructing another output.
        for input in variables.fields.values() {
            if value_row_count(input)? != rows {
                return Err(invalid_variable("clip: source table row counts disagree"));
            }
            if let Some(cooperation) = &mut cooperation {
                cooperation
                    .checkpoint(1)
                    .await
                    .map_err(|error| error.into_runtime_error_in_context(runtime))?;
            }
            check_owner()?;
        }
        drop(selection);
        check_owner()?;
        return Ok(source);
    }
    let mut replacement = if append {
        None
    } else {
        Some(crate::execution::structure::replacement::record(
            variables, runtime,
        )?)
    };
    let mut additions = if append {
        Some(crate::context::host_allocation::prepare_host_array::<(
            runmat_value::Utf8Text,
            RootedValue,
        )>(
            runtime.expect("managed append has runtime"),
            selected_count,
        )?)
    } else {
        None
    };
    for ordinal in 0..variables.fields.len() {
        let (name, input) = match &selection {
            Some(selection) => {
                selection.checkpoint(runtime.expect("managed selection has runtime"))?;
                let name = selection.name(ordinal);
                (
                    name,
                    variables
                        .fields
                        .get(name)
                        .expect("validated selected table name"),
                )
            }
            None => variables
                .fields
                .get_index(ordinal)
                .expect("source variable ordinal"),
        };
        check_owner()?;
        if value_row_count(input)? != rows {
            return Err(invalid_variable("clip: source table row counts disagree"));
        }
        if selection
            .as_ref()
            .is_some_and(|selection| !selection.selected(ordinal))
            || selected_bounds.is_some_and(|bounds| !bounds.fields.contains_key(name))
        {
            if let Some(cooperation) = &mut cooperation {
                cooperation
                    .checkpoint(1)
                    .await
                    .map_err(|error| error.into_runtime_error_in_context(runtime))?;
            }
            check_owner()?;
            continue;
        }
        let lo = variable_bound(lower.value(), lower_table, name)?;
        let hi = variable_bound(upper.value(), upper_table, name)?;
        let result = Box::pin(crate::builtins::math::elementwise::clip::evaluate(
            runtime, input, lo, hi,
        ))
        .await?;
        check_owner()?;
        if value_row_count(result.value())? != rows {
            return Err(invalid_variable(
                "clip: clipped variable changed its row count",
            ));
        }
        if let Some(additions) = &mut additions {
            let runtime = runtime.expect("managed append has runtime");
            let base = crate::call::argument_text::copy_parts(&[name, "_clipped"], Some(runtime))?;
            let key = unique_appended_name_owned(runtime, base.as_str(), |candidate| {
                variables.fields.contains_key(candidate)
                    || additions
                        .initialized()
                        .iter()
                        .any(|(name, _)| name.as_str() == candidate)
            })?;
            additions
                .try_push((key, result))
                .map_err(|_| invalid_variable("clip: appended column capacity changed"))?;
        } else {
            let (destination, roots) = replacement
                .as_mut()
                .expect("replacement has a private record");
            let (replacement, replacement_roots) = result.into_value_and_lease();
            destination
                .try_replace_unique(name, replacement)
                .map_err(|_| invalid_variable("clip: variable destination is no longer unique"))?;
            *roots = crate::execution::structure::replacement::lease(
                &Value::Struct(destination.clone()),
                runtime,
            )?;
            drop(replacement_roots);
        }
        if let Some(cooperation) = &mut cooperation {
            cooperation
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        check_owner()?;
    }
    if let Some(additions) = additions {
        let additions = additions.try_finish().map_err(|_| {
            invalid_variable("clip: append selection did not fill its admitted batch")
        })?;
        check_owner()?;
        let output = super::structure::publish_variable_additions_owned(
            runtime.expect("managed append has runtime"),
            object,
            &additions,
        )?;
        check_owner()?;
        return Ok(output);
    }
    let (destination, roots) = replacement.expect("replacement has a private record");
    let destination = Value::Struct(destination);
    let mut output = object.clone();
    crate::execution::object::replacement::replace_properties(
        runtime,
        &mut output,
        std::iter::once((TABLE_VARIABLES_FIELD, &destination)),
        allocation,
        invalid_variable,
    )?;
    check_owner()?;
    let output = RootedValue::in_optional_context(Value::Object(output), runtime)?;
    drop(roots);
    Ok(output)
}

/// Borrow controls before admitting selection or canonical metadata growth.
fn managed_replacement_options<'a>(
    _runtime: &RuntimeContext,
    options: crate::call::FunctionArgumentView<'a>,
) -> BuiltinResult<(Option<&'a Value>, bool)> {
    if options.len() % 2 != 0 {
        return Err(invalid_argument("clip: expected name-value pairs"));
    }
    let mut selector = None;
    let mut replacement_seen = false;
    let mut append = false;
    for pair in options.chunks_exact(2) {
        if borrowed_text_equals(&pair[0], "DataVariables", true)? {
            if selector.is_some() {
                return Err(invalid_argument("clip: duplicate DataVariables option"));
            }
            selector = pair.get(1);
        } else if borrowed_text_equals(&pair[0], "ReplaceValues", true)? {
            if replacement_seen {
                return Err(invalid_argument("clip: duplicate ReplaceValues option"));
            }
            replacement_seen = true;
            let replace = match &pair[1] {
                Value::LogicalArray(value) if value.data.len() == 1 => value.data[0] != 0,
                value => zero_one_bool_scalar(value, "clip ReplaceValues")?,
            };
            append = !replace;
        } else {
            return Err(invalid_argument("clip: unrecognized name-value option"));
        }
    }
    Ok((selector, append))
}

#[cfg(test)]
mod tests {
    use super::super::selectors::vartype_matches;
    use super::*;
    use futures::executor::block_on;
    use runmat_value::IntValue;

    async fn clip_tabular(
        runtime: Option<&RuntimeContext>,
        x: &Value,
        lower: &Value,
        upper: &Value,
        options: &[Value],
    ) -> BuiltinResult<RootedValue> {
        super::clip_tabular(
            runtime,
            x,
            lower,
            upper,
            crate::call::FunctionArgumentView::from_slice(options),
        )
        .await
    }

    fn column(values: &[f64]) -> Value {
        Value::Tensor(Tensor::new(values.to_vec(), vec![values.len(), 1]).unwrap())
    }
    fn table(names: &[&str], values: Vec<Value>) -> Value {
        table_from_columns(names.iter().map(|name| name.to_string()).collect(), values).unwrap()
    }
    fn numeric_variable(output: &Value, name: &str) -> Vec<f64> {
        let Value::Object(object) = output else {
            panic!("table")
        };
        let vars = table_variables_ref(object).unwrap().unwrap();
        let Value::Tensor(data) = vars.fields.get(name).unwrap() else {
            panic!("column")
        };
        data.materialize_f64()
    }

    #[test]
    fn clipping_mixed_table_bound_subset_preserves_unselected_data_and_metadata() {
        let date = |data: &[f64]| {
            crate::builtins::datetime::datetime_object_from_serial_tensor(
                None,
                Tensor::new(data.to_vec(), vec![data.len(), 1]).unwrap(),
                "yyyy-MM-dd",
            )
            .unwrap()
        };
        let x = table(
            &["Number", "Date", "Untouched"],
            vec![
                column(&[-1.0, 3.0, 9.0]),
                date(&[1.0, 3.0, 9.0]),
                column(&[11.0, 12.0, 13.0]),
            ],
        );
        // Bound variable order need not match input order.
        let lo = table(&["Date", "Number"], vec![date(&[2.0]), Value::Num(0.0)]);
        let hi = table(&["Number", "Date"], vec![Value::Num(5.0), date(&[6.0])]);
        let output = block_on(clip_tabular(None, &x, &lo, &hi, &[])).unwrap();
        assert_eq!(numeric_variable(output.value(), "Number"), [0.0, 3.0, 5.0]);
        assert_eq!(
            numeric_variable(output.value(), "Untouched"),
            [11.0, 12.0, 13.0]
        );
        let Value::Object(source) = &x else {
            unreachable!()
        };
        let Value::Object(result) = output.value() else {
            unreachable!()
        };
        assert_eq!(result.property("Properties"), source.property("Properties"));
        let vars = table_variables_ref(result).unwrap().unwrap();
        let Value::Object(date) = vars.fields.get("Date").unwrap() else {
            panic!("datetime")
        };
        let Value::Tensor(serial) = date
            .property(runmat_builtins::DATETIME_SERIAL_PROPERTY)
            .unwrap()
        else {
            panic!("serial")
        };
        assert_eq!(serial.materialize_f64(), [2.0, 3.0, 6.0]);
    }

    #[test]
    fn clipping_append_retains_timetable_row_times_and_resolves_name_collisions() {
        let times = crate::builtins::duration::duration_object_from_days_tensor(
            None,
            Tensor::new(vec![0.0, 1.0], vec![2, 1]).unwrap(),
            "hh:mm:ss",
        )
        .unwrap();
        let input = block_on(crate::builtins::table::builtins::timetable_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                times.clone(),
                column(&[-1.0, 9.0]),
                column(&[10.0, 20.0]),
                Value::from("VariableNames"),
                Value::StringArray(
                    StringArray::new(vec!["Count".into(), "Count_clipped".into()], vec![1, 2])
                        .unwrap(),
                ),
            ]),
        ))
        .unwrap();
        let options = [
            Value::from("DataVariables"),
            Value::from("Count"),
            Value::from("ReplaceValues"),
            Value::Bool(false),
        ];
        let output = block_on(clip_tabular(
            None,
            &input,
            &Value::Num(0.0),
            &Value::Num(5.0),
            &options,
        ))
        .unwrap();
        let Value::Object(object) = output.value() else {
            panic!("timetable")
        };
        assert!(object.is_class(TIMETABLE_CLASS));
        assert_eq!(
            table_variable_names_from_object(object).unwrap(),
            ["Count", "Count_clipped", "Count_clipped_2"]
        );
        assert_eq!(numeric_variable(output.value(), "Count"), [-1.0, 9.0]);
        assert_eq!(
            numeric_variable(output.value(), "Count_clipped_2"),
            [0.0, 5.0]
        );
        assert_eq!(timetable_row_times(object).unwrap(), Some(times));
    }

    #[test]
    fn data_variable_selectors_cover_patterns_predicates_types_and_short_logicals() {
        let x = table(
            &["Number", "Count", "Label"],
            vec![
                column(&[1.0]),
                Value::Int(IntValue::U64(u64::MAX)),
                Value::from("untouched"),
            ],
        );
        let Value::Object(object) = &x else {
            unreachable!()
        };
        let names = table_variable_names_from_object(object).unwrap();
        let pattern =
            crate::builtins::strings::core::compat::pattern_object_in_context(None, "N.*").unwrap();
        assert_eq!(
            block_on(parse_data_variable_selector(None, &pattern, object, &names)).unwrap(),
            ["Number"]
        );
        let literal = block_on(crate::builtins::strings::core::pattern::pattern_builtin(
            None,
            Value::from("N.*"),
        ))
        .unwrap();
        assert!(
            block_on(parse_data_variable_selector(None, &literal, object, &names))
                .unwrap()
                .is_empty()
        );
        let short = Value::LogicalArray(LogicalArray::new(vec![0, 1], vec![1, 2]).unwrap());
        assert_eq!(
            block_on(parse_data_variable_selector(None, &short, object, &names)).unwrap(),
            ["Count"]
        );
        let selected = block_on(parse_data_variable_selector(
            None,
            &Value::function_handle("isnumeric".into()),
            object,
            &names,
        ))
        .unwrap();
        assert_eq!(selected, ["Number", "Count"]);
        assert!(vartype_matches(
            &Value::Int(IntValue::U64(u64::MAX)),
            "numeric"
        ));
        assert!(vartype_matches(
            &Value::Int(IntValue::U64(u64::MAX)),
            "uint64"
        ));
        assert!(!vartype_matches(
            &Value::Int(IntValue::U64(u64::MAX)),
            "float"
        ));
        assert!(block_on(parse_data_variable_selector(
            None,
            &Value::function_handle("numel".into()),
            object,
            &names
        ))
        .is_err());
        // Integer columns retain native payloads through the selected operation.
        let options = [Value::from("DataVariables"), short];
        let output = block_on(clip_tabular(
            None,
            &x,
            &Value::Int(IntValue::U64(2)),
            &Value::Int(IntValue::U64(u64::MAX - 1)),
            &options,
        ))
        .unwrap();
        let Value::Object(object) = output.value() else {
            unreachable!()
        };
        let vars = table_variables_ref(object).unwrap().unwrap();
        assert_eq!(
            vars.fields.get("Count"),
            Some(&Value::Int(IntValue::U64(u64::MAX - 1)))
        );
        assert_eq!(vars.fields.get("Label"), Some(&Value::from("untouched")));
    }

    #[test]
    fn clipping_rejects_nonbaseline_table_bound_shapes_and_invalid_options() {
        let input = table(&["A"], vec![column(&[1.0, 3.0])]);
        let bound = table(&["A"], vec![column(&[0.0, 1.0])]);
        assert!(block_on(clip_tabular(None, &input, &bound, &Value::Num(5.0), &[])).is_err());
        assert!(block_on(clip_tabular(
            None,
            &input,
            &Value::Num(0.0),
            &Value::Num(5.0),
            &[Value::from("ReplaceValues"), Value::Num(2.0)]
        ))
        .is_err());
    }
}
