//! Table clipping retains the receiver's row and variable metadata.
use super::selectors::parse_data_variable_selector_checked;
use super::*;
use crate::builtins::math::elementwise::clip::ClipAllocation;
use crate::context::host_allocation::{host_allocation_runtime_error, HostAllocationError};
use crate::context::RuntimeContext;
use crate::execution::{CpuCooperationBudget, RootedValue};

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

/// Validate storage rather than inferring all bound rows from the first
/// column's height. A selected subset can leave valid extra columns unused.
async fn validate_bound_variables(
    runtime: Option<&RuntimeContext>,
    source: &StructValue,
    bounds: [Option<&StructValue>; 2],
    implicit_selection: bool,
    check_owner: impl Fn() -> BuiltinResult<()>,
    cooperation: &mut Option<CpuCooperationBudget>,
) -> BuiltinResult<()> {
    for table in bounds.into_iter().flatten() {
        for (name, value) in table.fields.iter() {
            check_owner()?;
            if !source.fields.contains_key(name) || value_row_count(value)? != 1 {
                return Err(invalid_variable(
                    "clip: each one-row bound variable must match an input variable",
                ));
            }
            if let Some(cooperation) = cooperation.as_mut() {
                cooperation
                    .checkpoint(1)
                    .await
                    .map_err(|error| error.into_runtime_error_in_context(runtime))?;
            }
            check_owner()?;
        }
    }
    if let (true, [Some(lower), Some(upper)]) = (implicit_selection, bounds) {
        let disagreement =
            || invalid_variable("clip: bound tables must identify the same operated variables");
        if lower.fields.len() != upper.fields.len() {
            return Err(disagreement());
        }
        for name in lower.fields.keys() {
            check_owner()?;
            if !upper.fields.contains_key(name) {
                return Err(disagreement());
            }
            if let Some(cooperation) = cooperation.as_mut() {
                cooperation
                    .checkpoint(1)
                    .await
                    .map_err(|error| error.into_runtime_error_in_context(runtime))?;
            }
            check_owner()?;
        }
    }
    Ok(())
}

pub(crate) async fn clip_tabular(
    runtime: Option<&RuntimeContext>,
    x: &Value,
    lower: &Value,
    upper: &Value,
    options: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    let owner = ClipAllocation::capture(runtime)?;
    let (data_variables, append) = parse_options(options)?;
    if options.is_empty() || owner.is_managed() {
        return replace_default(runtime, &owner, x, lower, upper, data_variables, append).await;
    }
    let source = owner.root(x.clone())?;
    let lower_root = owner.root(lower.clone())?;
    let upper_root = owner.root(upper.clone())?;
    let Value::Object(object) = source.value() else {
        return Err(invalid_argument("clip: expected tabular input"));
    };
    let lower = lower_root.value();
    let upper = upper_root.value();
    let lower_table = bound_table(lower)?;
    let upper_table = bound_table(upper)?;
    let names = table_variable_names_from_object(object)?;
    let variables = table_variables_ref(object)?
        .ok_or_else(|| invalid_variable("clip: missing table variable storage"))?;
    let mut cooperation = owner.budget();
    let lower_vars = lower_table.map(table_variables_ref).transpose()?.flatten();
    let upper_vars = upper_table.map(table_variables_ref).transpose()?.flatten();
    validate_bound_variables(
        runtime,
        variables,
        [lower_vars, upper_vars],
        data_variables.is_none(),
        || owner.check(None),
        &mut cooperation,
    )
    .await?;
    for table in [lower_table, upper_table].into_iter().flatten() {
        // Keep legacy metadata checks on the ordinary route. The actual keys
        // and per-column row geometry were verified in the common preflight.
        table_variable_names_from_object(table)?;
    }
    owner.check(None)?;
    let selected = if let Some(selector) = data_variables {
        parse_data_variable_selector_checked(runtime, selector, object, &names, || {
            owner.check(None)
        })
        .await?
    } else if let Some(bounds) = lower_vars.or(upper_vars) {
        // Traverse the input order even when bound tables reorder their names.
        names
            .iter()
            .filter(|name| bounds.fields.contains_key(name.as_str()))
            .cloned()
            .collect()
    } else {
        names.clone()
    };
    owner.check(None)?;
    validate_unique_names(&selected)?;
    let mut results = Vec::with_capacity(selected.len());
    for name in &selected {
        owner.check(None)?;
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
        owner.check(None)?;
        results.push(result);
        if let Some(cooperation) = &mut cooperation {
            cooperation
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        owner.check(None)?;
    }
    let append_names = append.then(|| {
        selected
            .iter()
            .map(|name| format!("{name}_clipped"))
            .collect()
    });
    let transformed = selected.into_iter().zip(results).collect::<Vec<_>>();
    owner.check(None)?;
    let output = super::structure::publish_transformed_variables(
        runtime,
        object,
        &transformed,
        append_names,
    );
    owner.check(None)?;
    output
}

/// Borrow source keys and bounds. Replacement updates one private record;
/// append retains only its admitted batch of rooted new columns and names.
async fn replace_default(
    runtime: Option<&RuntimeContext>,
    owner: &ClipAllocation<'_>,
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
    let check_owner = || owner.check(None);
    let source = owner.root(x.clone())?;
    let lower = owner.root(lower.clone())?;
    let upper = owner.root(upper.clone())?;
    let Value::Object(object) = source.value() else {
        return Err(invalid_argument("clip: expected tabular input"));
    };
    let variables = table_variables_ref(object)?
        .ok_or_else(|| invalid_variable("clip: missing variable storage"))?;
    let lower_table = bound_table(lower.value())?;
    let upper_table = bound_table(upper.value())?;
    let lower_vars = lower_table.map(table_variables_ref).transpose()?.flatten();
    let upper_vars = upper_table.map(table_variables_ref).transpose()?.flatten();
    let mut cooperation = owner.budget();
    validate_bound_variables(
        runtime,
        variables,
        [lower_vars, upper_vars],
        selector.is_none(),
        &check_owner,
        &mut cooperation,
    )
    .await?;
    let selection: Option<DataVariableMask<'_>> = if let Some(selector) = selector {
        Some(
            managed_data_variable_mask(
                runtime.expect("managed options have runtime"),
                selector,
                object,
                check_owner,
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
    let output = owner.root(Value::Object(output))?;
    drop(roots);
    Ok(output)
}

/// Borrow controls before admitting selection or canonical metadata growth.
fn parse_options<'a>(
    options: crate::call::FunctionArgumentView<'a>,
) -> BuiltinResult<(Option<&'a Value>, bool)> {
    if !options.len().is_multiple_of(2) {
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
    fn clipping_does_not_publish_after_replacing_an_unbounded_invocation() {
        use crate::context::RuntimeServiceFuture;
        use crate::execution::{
            CpuCooperationPolicy, ExecutionServiceError, RuntimeExecutionService,
        };
        use runmat_execution::cancellation::CancellationSource;
        use std::{
            future::Future,
            num::NonZeroU64,
            rc::Rc,
            task::{Context, Poll},
        };

        fn later_turn() -> RuntimeServiceFuture<Result<(), ExecutionServiceError>> {
            let mut yielded = false;
            Box::pin(std::future::poll_fn(move |cx| {
                if std::mem::replace(&mut yielded, true) {
                    Poll::Ready(Ok(()))
                } else {
                    cx.waker().wake_by_ref();
                    Poll::Pending
                }
            }))
        }

        let input = table(
            &["A", "B"],
            vec![column(&[-1.0, 9.0]), column(&[-2.0, 8.0])],
        );
        let bound = table(&["A", "B"], vec![Value::Num(0.0), Value::Num(0.0)]);
        let upper = Value::Num(5.0);
        let pattern =
            crate::builtins::strings::core::compat::pattern_object_in_context(None, "[AB]")
                .unwrap();
        let options = [
            Value::from("DataVariables"),
            pattern,
            Value::from("ReplaceValues"),
            Value::Bool(false),
        ];
        // Suspend in bound validation on the default path and in regex
        // selection on the explicit-options path. Neither policy is changed.
        for (lower, options) in [(&bound, &[][..]), (&Value::Num(0.0), &options[..])] {
            let original = CancellationSource::new();
            let execution = RuntimeExecutionService::new().with_cpu_task_turn(
                CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
                later_turn,
            );
            let runtime = RuntimeContext::with_cancellation(Rc::new(execution), original.token());
            let mut call =
                std::pin::pin!(clip_tabular(Some(&runtime), &input, lower, &upper, options));
            let waker = futures::task::noop_waker();
            let mut cx = Context::from_waker(&waker);
            assert!(call.as_mut().poll(&mut cx).is_pending());
            let replacement = CancellationSource::new();
            runtime.replace_cancellation_token(replacement.token());
            let Poll::Ready(Err(error)) = call.as_mut().poll(&mut cx) else {
                panic!("the original call cannot continue under a replacement invocation");
            };
            assert!(!original.token().is_cancelled());
            assert_eq!(
                error.identifier(),
                Some("RunMat:parallel:InfrastructureFailure")
            );
            assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        }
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
