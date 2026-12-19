use super::*;
use crate::builtins::array::shape::cat::{concatenate_columns, stack_columns};
use crate::builtins::common::mapped_callable::{split_outputs, CallableCallError, MappedCallable};
use crate::builtins::introspection::class_identity::class_name_view;
use crate::builtins::table::object::{cell_group_atom, group_atom_is_missing, value_row_count};
use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;
use runmat_builtins::{TableMapOption::*, TableMapOptions};
use runmat_macros::runtime_builtin;

#[runtime_builtin(
    name = "varfun",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn varfun_builtin(
    runtime: Option<RuntimeContext>,
    func: Value,
    value: Value,
    rest: BuiltinArguments,
) -> BuiltinResult<Value> {
    map(runtime.as_ref(), func, value, rest, false).await
}

#[runtime_builtin(
    name = "rowfun",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn rowfun_builtin(
    runtime: Option<RuntimeContext>,
    func: Value,
    value: Value,
    rest: BuiltinArguments,
) -> BuiltinResult<Value> {
    map(runtime.as_ref(), func, value, rest, true).await
}

pub(super) async fn invoke(
    runtime: Option<&RuntimeContext>,
    func: &MappedCallable,
    values: &[Value],
    count: usize,
) -> BuiltinResult<Vec<Value>> {
    let args = BuiltinArguments::from_borrowed(values, runtime)?;
    let result = func
        .invoke_retained(runtime, args, count)
        .await
        .map_err(|err| match err {
            CallableCallError::Runtime(error) => error,
            CallableCallError::UndefinedExternal { identity } => {
                invalid_argument(crate::call::identity::undefined_callable_message(&identity))
            }
            CallableCallError::SemanticUnavailable { function, .. } => {
                invalid_argument(format!("unavailable table function {function}"))
            }
        })?;
    if count == 0 {
        return Ok(vec![]);
    }
    let outputs = split_outputs(result, count)?
        .ok_or_else(|| invalid_argument("table function returned the wrong number of outputs"))?;
    Ok(outputs.iter().map(|v| v.value().clone()).collect())
}

struct Callback {
    func: MappedCallable,
    handler: Option<MappedCallable>,
    count: usize,
}
impl Callback {
    async fn call(
        &self,
        runtime: Option<&RuntimeContext>,
        mut values: Vec<Value>,
        index: usize,
        name: Option<&str>,
    ) -> BuiltinResult<Vec<Value>> {
        let result = invoke(runtime, &self.func, &values, self.count).await;
        let Some(handler) = &self.handler else {
            return result;
        };
        let Err(error) = result else {
            return result;
        };
        let mut fields = vec![
            ("index", Value::Num((index + 1) as f64)),
            ("identifier", Value::from(error.identifier().unwrap_or(""))),
            ("message", Value::from(error.message())),
            (
                "cause",
                Value::MException(crate::runtime_error::exception_from_error(error)),
            ),
        ];
        if let Some(name) = name {
            fields.push(("name", Value::from(name)));
        }
        let info = crate::execution::construct_struct_from_fields_in_optional_context(
            runtime,
            fields.iter().map(|(k, v)| (*k, v)),
        )?;
        values.insert(0, info.value().clone());
        invoke(runtime, handler, &values, self.count).await
    }
}

fn callable(value: Value) -> BuiltinResult<MappedCallable> {
    if !value.is_function_handle() {
        return Err(invalid_argument("expected a function handle"));
    }
    MappedCallable::parse(value).map_err(|_| invalid_argument("invalid function handle"))
}

async fn map(
    runtime: Option<&RuntimeContext>,
    func: Value,
    value: Value,
    rest: BuiltinArguments,
    row: bool,
) -> BuiltinResult<Value> {
    let op = if row { "rowfun" } else { "varfun" };
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        op,
        "applying table functions requires an unrestricted workspace",
    )?;
    if crate::output_count::current_output_count_in(runtime).unwrap_or(1) > 1 {
        return Err(invalid_argument("table mapping returns one result"));
    }
    let table = into_table_object(value, op)?;
    let names = table_variable_names_from_object(&table)?;
    let height = table_height(&table)?;
    let times = timetable_row_times_ref(&table)?;
    let data =
        table_variables_ref(&table)?.ok_or_else(|| invalid_variable("missing table storage"))?;
    let column = |name: &str| {
        data.fields
            .get(name)
            .ok_or_else(|| invalid_variable(format!("unknown variable {name}")))
    };
    let mut invalid = false;
    let opts = TableMapOptions::bind(row, rest.len(), |i| {
        let text = scalar_text(rest.get(i)?, op).ok();
        invalid |= text.is_none();
        text
    })
    .map_err(invalid_argument)?;
    if invalid {
        return Err(invalid_argument("expected text option names"));
    }
    let arg = |key| opts.get(key).and_then(|i| rest.get(i));
    let flag = |key, default| {
        arg(key)
            .map(|v| zero_one_bool_scalar(v, op))
            .transpose()
            .map(|v| v.unwrap_or(default))
    };
    let separate = flag(Separate, true)?;
    let extract = flag(Extract, false)?;
    let format = arg(Format)
        .map(|v| scalar_text(v, op))
        .transpose()?
        .unwrap_or_else(|| "auto".into())
        .to_ascii_lowercase();
    let timed = match format.as_str() {
        "auto" => times.is_some(),
        "table" | "uniform" | "cell" => false,
        "timetable" if times.is_some() => true,
        _ => return Err(invalid_argument("invalid OutputFormat for input table")),
    };
    let select = |v| parse_variable_selector_for_object(Some(v), &table, &names);
    let keys = arg(Group).map(select).transpose()?.unwrap_or_default();
    validate_unique_names(&keys)?;
    let selected = match arg(Input) {
        Some(test) if test.is_function_handle() => {
            let predicate = callable(test.clone())?;
            let mut keep = vec![];
            for name in &names {
                let value =
                    invoke(runtime, &predicate, std::slice::from_ref(column(name)?), 1).await?;
                if !matches!(value[0], Value::Bool(_) | Value::LogicalArray(_)) {
                    return Err(invalid_argument(
                        "InputVariables function must return a logical scalar",
                    ));
                }
                if zero_one_bool_scalar(&value[0], op)? {
                    keep.push(name.clone());
                }
            }
            keep
        }
        Some(v) => select(v)?,
        None => names
            .iter()
            .filter(|n| !keys.contains(n))
            .cloned()
            .collect(),
    };
    validate_unique_names(&selected)?;
    let func = callable(func)?;
    let prefix = match &func {
        MappedCallable::Builtin { identity } => identity.name,
        MappedCallable::DynamicName { name } | MappedCallable::ExternalName { name } => {
            name.as_str()
        }
        _ => "Fun",
    };
    let supplied = arg(Names).map(string_list).transpose()?;
    let count = arg(Count)
        .map(|v| nonnegative_usize(v, op))
        .transpose()?
        .unwrap_or_else(|| supplied.as_ref().map_or(1, Vec::len));
    if count > u16::MAX as usize {
        return Err(invalid_argument("too many requested outputs"));
    }
    let result_names = if row {
        let labels = supplied.unwrap_or_else(|| generated_variable_names(count));
        if labels.len() != count {
            return Err(invalid_argument(
                "NumOutputs disagrees with OutputVariableNames",
            ));
        }
        labels
    } else {
        selected.iter().map(|n| format!("{prefix}_{n}")).collect()
    };
    validate_unique_names(&result_names)?;
    let callback = Callback {
        func,
        handler: arg(Handler).cloned().map(callable).transpose()?,
        count,
    };
    let grouped = !keys.is_empty();
    let groups = if grouped {
        let mut groups = BTreeMap::new();
        for i in 0..height {
            let parts = keys
                .iter()
                .map(|k| cell_group_atom(column(k)?, i))
                .collect::<BuiltinResult<Vec<_>>>()?;
            if !parts.iter().any(group_atom_is_missing) {
                groups.entry(parts).or_insert_with(Vec::new).push(i);
            }
        }
        groups.into_values().collect::<Vec<_>>()
    } else if row {
        (0..height).map(|i| vec![i]).collect()
    } else {
        vec![(0..height).collect()]
    };
    let mut outputs = vec![Vec::new(); result_names.len()];
    let mut representatives = vec![];
    let mut counts = vec![];
    let mut uniform_class = None;
    for (i, rows) in groups.iter().enumerate() {
        let mut inputs = Vec::with_capacity(selected.len());
        for name in &selected {
            let value = column(name)?;
            if row && extract && matches!(value, Value::Cell(_)) {
                if rows.len() != 1 {
                    return Err(invalid_argument(
                        "cell extraction requires one row per call",
                    ));
                }
                inputs.push(row_value(value, rows[0])?);
            } else if !row && !grouped {
                inputs.push(value.clone());
            } else {
                inputs.push(select_rows_in_context(runtime, value, rows)?);
            }
        }
        let results = if row {
            if !separate {
                inputs = vec![concatenate_columns(runtime, &inputs, 1).await?];
            }
            callback.call(runtime, inputs, i, None).await?
        } else {
            let mut results = vec![];
            for (j, v) in inputs.into_iter().enumerate() {
                results.extend(
                    callback
                        .call(runtime, vec![v], j, Some(&selected[j]))
                        .await?,
                );
            }
            results
        };
        let mut size = None;
        for (out, value) in outputs.iter_mut().zip(results) {
            if format == "uniform" {
                let class = class_name_view(&value).to_owned();
                if crate::builtins::common::shape::value_numel(&value).await? != 1
                    || uniform_class
                        .replace(class.clone())
                        .is_some_and(|c| c != class)
                {
                    return Err(invalid_variable(
                        "uniform output requires scalars of one class",
                    ));
                }
            }
            let n = if format == "cell" {
                1
            } else {
                value_row_count(&value)?
            };
            if row && !grouped && n != 1 {
                return Err(invalid_variable(
                    "rowfun requires one row per ungrouped result",
                ));
            }
            if size.replace(n).is_some_and(|previous| previous != n) {
                return Err(invalid_variable(
                    "table function outputs have unequal heights",
                ));
            }
            out.push(value);
        }
        let n = size.unwrap_or(0);
        if !grouped && !row && n == height {
            representatives.extend(rows.iter().copied());
        } else if let Some(&first) = rows.first() {
            representatives.extend(std::iter::repeat_n(first, n));
        }
        counts.extend(std::iter::repeat_n(rows.len() as f64, n));
    }
    if format == "cell" {
        let mut cells = Vec::new();
        for i in 0..groups.len() {
            for column in &outputs {
                cells.push(column[i].clone());
            }
        }
        return Ok(Value::Cell(
            CellArray::new(cells, groups.len(), outputs.len()).map_err(invalid_variable)?,
        ));
    }
    let mut fields = keys.clone();
    let mut columns = vec![];
    if grouped && format != "uniform" {
        for name in &keys {
            columns.push(select_rows_in_context(
                runtime,
                column(name)?,
                &representatives,
            )?);
        }
        fields.push("GroupCount".into());
        columns.push(Value::Tensor(
            Tensor::new(counts, vec![representatives.len(), 1]).map_err(invalid_variable)?,
        ));
    }
    fields.extend(result_names);
    for mut values in outputs {
        columns.push(match values.len() {
            0 => Value::Tensor(Tensor::new(vec![], vec![0, 1]).map_err(invalid_variable)?),
            1 => values.remove(0),
            _ => stack_columns(runtime, &values).await?,
        });
    }
    if format == "uniform" {
        return concatenate_columns(runtime, &columns, 1).await;
    }
    let n = columns
        .first()
        .map(value_row_count)
        .transpose()?
        .unwrap_or(0);
    let labels = if !grouped && !timed && n == height {
        selected_row_names(&table, &(0..height).collect::<Vec<_>>())?
    } else {
        None
    };
    let mut result = table_from_retained_columns_with_class_and_height(
        runtime,
        if timed { TIMETABLE_CLASS } else { TABLE_CLASS },
        fields,
        columns.iter(),
        labels,
        Some(n),
    )?;
    if timed {
        if let (Value::Object(target), Some(times)) = (&mut result, times) {
            if representatives.len() != n {
                return Err(invalid_variable("output rows have no corresponding times"));
            }
            set_timetable_row_times(
                runtime,
                target,
                Some(select_rows_in_context(runtime, times, &representatives)?),
                Some(timetable_row_dimension_name(&table)?),
            )?;
        }
    }
    Ok(result)
}
