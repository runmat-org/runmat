use super::*;
use crate::builtins::array::shape::cat::stack_columns;
use crate::builtins::common::mapped_callable::MappedCallable;
use crate::builtins::common::shape::{array_shapes_equal, value_dimensions_borrowed};
use crate::builtins::introspection::class_identity::class_name_view;
use crate::builtins::table::containers::categorical_bin_column_with_shape;
use crate::builtins::table::object::{
    cell_group_atom, group_atom_is_missing, group_atom_label, value_row_count,
    variable_metadata_cell, GroupAtom, TextList,
};
use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;
use runmat_builtins::ReshapeOptions;
use runmat_macros::runtime_builtin;

struct Input<'a> {
    table: &'a ObjectInstance,
    data: &'a StructValue,
    names: Vec<String>,
    height: usize,
    args: &'a BuiltinArguments,
    options: ReshapeOptions,
}

impl<'a> Input<'a> {
    fn new(
        runtime: Option<&RuntimeContext>,
        table: &'a ObjectInstance,
        args: &'a BuiltinArguments,
        name: &'static str,
    ) -> BuiltinResult<Self> {
        crate::context::host_allocation::require_unbounded_workspace(
            runtime,
            name,
            "table reshape requires an unrestricted workspace",
        )?;
        if crate::output_count::current_output_count().unwrap_or(1)
            > if matches!(name, "stack" | "unstack") {
                2
            } else {
                1
            }
        {
            return Err(invalid_argument("too many table reshape outputs"));
        }
        let mut invalid = false;
        let options = ReshapeOptions::bind(name, args.len(), |i| {
            let key = scalar_text(args.get(i)?, name).ok();
            invalid |= key.is_none();
            key
        })
        .map_err(invalid_argument)?;
        if invalid {
            return Err(invalid_argument("expected text option names"));
        }
        Ok(Self {
            table,
            data: table_variables_ref(table)?
                .ok_or_else(|| invalid_variable("expected table variables"))?,
            names: table_variable_names_from_object(table)?,
            height: table_height(table)?,
            args,
            options,
        })
    }
    fn arg(&self, index: Option<usize>) -> Option<&Value> {
        index.and_then(|i| self.args.get(i))
    }
    fn preserve_names(&self) -> BuiltinResult<bool> {
        let Some(rule) = self.arg(self.options.naming_rule) else {
            return Ok(false);
        };
        match scalar_text(rule, "VariableNamingRule")?
            .to_ascii_lowercase()
            .as_str()
        {
            "modify" => Ok(false),
            "preserve" => Ok(true),
            _ => Err(invalid_argument(
                "VariableNamingRule must be modify or preserve",
            )),
        }
    }
    fn select(&self, selector: &Value) -> BuiltinResult<Vec<String>> {
        let names = parse_variable_selector_for_object(Some(selector), self.table, &self.names)?;
        validate_unique_names(&names)?;
        Ok(names)
    }
    fn column(&self, name: &str) -> BuiltinResult<&Value> {
        self.data
            .fields
            .get(name)
            .ok_or_else(|| invalid_variable(format!("unknown table variable '{name}'")))
    }
    fn finish(
        &self,
        runtime: Option<&RuntimeContext>,
        output: Output,
        rows: &[usize],
        keep_labels: bool,
    ) -> BuiltinResult<Value> {
        validate_variable_names(&output.names)?;
        let times = if keep_labels {
            timetable_row_times_ref(self.table)?
        } else {
            None
        };
        let labels = if keep_labels {
            selected_row_names(self.table, rows)?.map(make_unique_names)
        } else {
            None
        };
        let mut result = table_from_retained_columns_with_class_and_height(
            runtime,
            if times.is_some() {
                TIMETABLE_CLASS
            } else {
                TABLE_CLASS
            },
            output.names,
            output.columns.iter(),
            labels,
            Some(rows.len()),
        )?;
        if let Value::Object(table) = &mut result {
            if let Some(times) = times {
                set_timetable_row_times(
                    runtime,
                    table,
                    Some(select_rows_in_context(runtime, times, rows)?),
                    Some(timetable_row_dimension_name(self.table)?),
                )?;
            }
            let source = table_public_properties(self.table)?;
            let mut fields = vec![];
            for key in [VARIABLE_UNITS, VARIABLE_DESCRIPTIONS] {
                if let Some(list) = source.fields.get(key).and_then(TextList::read) {
                    if list.is_empty() {
                        continue;
                    }
                    let texts = output
                        .origins
                        .iter()
                        .map(|origin| {
                            match origin
                                .as_ref()
                                .and_then(|name| self.names.iter().position(|s| s == name))
                            {
                                Some(i) => list.text(i),
                                None => Ok(String::new()),
                            }
                        })
                        .collect::<BuiltinResult<Vec<_>>>()?;
                    fields.push((
                        key,
                        variable_metadata_cell(runtime, &texts)?.value().clone(),
                    ));
                }
            }
            let props = table_public_properties(table)?;
            let (props, _lease) = replace_struct_fields(runtime, &props, &fields)?;
            sync_table_properties(runtime, table, props)?;
        }
        match crate::output_count::current_output_count().unwrap_or(1) {
            0 => Ok(Value::output_list(vec![])),
            1 => Ok(result),
            _ => Ok(Value::output_list(vec![
                result,
                super::joins::indices(rows, self.height)?,
            ])),
        }
    }
}

#[derive(Default)]
struct Output {
    names: Vec<String>,
    columns: Vec<Value>,
    origins: Vec<Option<String>>,
}
impl Output {
    fn push(&mut self, name: String, value: Value, origin: Option<String>) {
        self.names.push(name);
        self.columns.push(value);
        self.origins.push(origin);
    }
    fn copy(
        &mut self,
        runtime: Option<&RuntimeContext>,
        source: &Input<'_>,
        names: &[String],
        rows: &[usize],
    ) -> BuiltinResult<()> {
        for name in names {
            self.push(
                name.clone(),
                select_rows_in_context(runtime, source.column(name)?, rows)?,
                Some(name.clone()),
            );
        }
        Ok(())
    }
}

#[runtime_builtin(
    name = "stack",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn stack_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    vars: Value,
    rest: BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = runtime.as_ref();
    let table = into_table_object(value, "stack")?;
    let input = Input::new(runtime, &table, &rest, "stack")?;
    let groups = match &vars {
        Value::Cell(cell)
            if cell
                .to_column_major()
                .iter()
                .any(|v| !matches!(v, Value::String(_) | Value::CharArray(_))) =>
        {
            cell.to_column_major()
                .iter()
                .map(|v| input.select(v))
                .collect::<BuiltinResult<Vec<_>>>()?
        }
        _ => vec![input.select(&vars)?],
    };
    let width = groups.first().map_or(0, Vec::len);
    if width == 0 || groups.iter().any(|group| group.len() != width) {
        return Err(invalid_argument(
            "stack: specify nonempty groups with equal numbers of variables",
        ));
    }
    let stacked = groups.iter().flatten().cloned().collect::<Vec<_>>();
    validate_unique_names(&stacked)?;
    let constants = match input.arg(input.options.constants) {
        Some(arg) => input.select(arg)?,
        None => input
            .names
            .iter()
            .filter(|n| !stacked.contains(n))
            .cloned()
            .collect(),
    };
    if constants.iter().any(|n| stacked.contains(n)) {
        return Err(invalid_argument(
            "stack: constant and stacked variables must be distinct",
        ));
    }
    let names = match input.arg(input.options.names) {
        Some(arg) => string_list(arg)?,
        None => groups.iter().map(|group| group.join("_")).collect(),
    };
    if names.len() != groups.len() {
        return Err(invalid_argument(
            "stack: expected one data variable name per group",
        ));
    }
    let indicator = match input.arg(input.options.indicator) {
        Some(arg) => scalar_text(arg, "IndexVariableName")?,
        None if names.len() == 1 => format!("{}_Indicator", names[0]),
        None => "Indicator".to_string(),
    };
    let count = input
        .height
        .checked_mul(width)
        .ok_or_else(|| invalid_variable("stack: row count overflow"))?;
    let rows = (0..count).map(|i| i / width).collect::<Vec<_>>();
    let permutation = (0..count)
        .map(|i| (i % width) * input.height + i / width)
        .collect::<Vec<_>>();
    let levels = if groups.len() == 1 {
        groups[0].clone()
    } else {
        (1..=width).map(|i| i.to_string()).collect()
    };
    let mut output = Output::default();
    output.copy(runtime, &input, &constants, &rows)?;
    output.push(
        indicator,
        categorical_bin_column_with_shape(
            vec![count, 1],
            (0..count).map(|i| Some(i % width)).collect(),
            levels,
        )?,
        None,
    );
    for (name, group) in names.into_iter().zip(groups) {
        let values = group
            .iter()
            .map(|n| input.column(n).cloned())
            .collect::<BuiltinResult<Vec<_>>>()?;
        let combined = stack_columns(runtime, &values).await?;
        output.push(
            name,
            select_rows_in_context(runtime, &combined, &permutation)?,
            group.first().cloned(),
        );
    }
    input.finish(runtime, output, &rows, true)
}

struct Group {
    first: usize,
    buckets: BTreeMap<GroupAtom, Vec<usize>>,
}

async fn reduce_column(
    runtime: Option<&RuntimeContext>,
    column: &Value,
    height: usize,
    groups: &[Group],
    key: &GroupAtom,
    reducer: Option<&MappedCallable>,
) -> BuiltinResult<Value> {
    let numeric = matches!(
        column,
        Value::Num(_)
            | Value::Int(_)
            | Value::Tensor(_)
            | Value::Complex(_, _)
            | Value::ComplexTensor(_)
            | Value::SparseTensor(_)
    );
    let mut positions = Vec::with_capacity(groups.len());
    let mut reduced = Vec::new();
    // Preserve input storage for single observations of nonnumeric data.
    // For numeric columns sum also performs the documented output conversion.
    let default = if reducer.is_none() && numeric {
        Some(MappedCallable::Builtin {
            identity: runmat_builtins::BuiltinCatalogIdentity { name: "sum" },
        })
    } else {
        None
    };
    let aggregate = reducer.or(default.as_ref());
    for group in groups {
        let indices = group
            .buckets
            .get(key)
            .map(Vec::as_slice)
            .unwrap_or_default();
        if indices.is_empty() && reducer.is_none() {
            positions.push(None);
            continue;
        }
        if let Some(function) = aggregate {
            let subset = select_rows_in_context(runtime, column, indices)?;
            let result = apply(runtime, function, subset).await?;
            match value_row_count(&result)? {
                0 if indices.is_empty() => positions.push(None),
                1 => {
                    positions.push(Some(reduced.len()));
                    reduced.push(result);
                }
                _ => return Err(invalid_variable("unstack: aggregation must return one row")),
            }
        } else {
            let first = indices[0];
            let value = cell_group_atom(column, first)?;
            for &other in &indices[1..] {
                if cell_group_atom(column, other)? != value {
                    return Err(invalid_variable("unstack: multiple distinct values in one group require an aggregation function"));
                }
            }
            positions.push(Some(first));
        }
    }
    let mut size = height;
    let combined;
    let data = if reduced.is_empty() {
        column
    } else {
        size = reduced.len();
        combined = stack_columns(runtime, &reduced).await?;
        &combined
    };
    let rows = positions
        .into_iter()
        .map(|i| i.unwrap_or(size))
        .collect::<Vec<_>>();
    super::joins::gather(runtime, data, &rows, size).await
}

#[runtime_builtin(
    name = "unstack",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn unstack_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    vars: Value,
    indicator: Value,
    rest: BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = runtime.as_ref();
    let table = into_table_object(value, "unstack")?;
    let input = Input::new(runtime, &table, &rest, "unstack")?;
    let columns = input.select(&vars)?;
    let indicators = input.select(&indicator)?;
    if columns.is_empty() || indicators.len() != 1 {
        return Err(invalid_argument(
            "unstack: expected data variables and one indicator",
        ));
    }
    let index = input.column(&indicators[0])?;
    let constants = input
        .arg(input.options.constants)
        .map(|v| input.select(v))
        .transpose()?
        .unwrap_or_default();
    let times = timetable_row_times_ref(&table)?;
    let grouping = match input.arg(input.options.groups) {
        Some(arg) => input.select(arg)?,
        None if times.is_some() => vec![],
        None => input
            .names
            .iter()
            .filter(|n| !columns.contains(n) && !indicators.contains(n) && !constants.contains(n))
            .cloned()
            .collect::<Vec<_>>(),
    };
    let all = columns
        .iter()
        .chain(&indicators)
        .chain(&constants)
        .chain(&grouping)
        .cloned()
        .collect::<Vec<_>>();
    validate_unique_names(&all)?;
    let include_times = times.is_some() && input.options.groups.is_none();
    let mut keys = grouping
        .iter()
        .map(|n| input.column(n))
        .collect::<BuiltinResult<Vec<_>>>()?;
    if let Some(time) = times.filter(|_| include_times) {
        keys.push(time);
    }
    let mut groups = BTreeMap::new();
    let mut levels = BTreeMap::new();
    for row in 0..input.height {
        let id = cell_group_atom(index, row)?;
        if group_atom_is_missing(&id) {
            continue;
        }
        let parts = keys
            .iter()
            .map(|value| cell_group_atom(value, row))
            .collect::<BuiltinResult<Vec<_>>>()?;
        if parts.iter().any(group_atom_is_missing) {
            continue;
        }
        levels
            .entry(id.clone())
            .or_insert_with(|| group_atom_label(&id));
        let group = groups.entry(parts).or_insert_with(|| Group {
            first: row,
            buckets: BTreeMap::new(),
        });
        group.buckets.entry(id).or_default().push(row);
    }
    let groups = groups.into_values().collect::<Vec<_>>();
    let rows = groups.iter().map(|g| g.first).collect::<Vec<_>>();
    let levels = match index {
        Value::Object(object) if object.is_class(CATEGORICAL_CLASS) => {
            categorical_categories(object)?
                .into_iter()
                .map(|name| (GroupAtom::Text(name.clone()), name))
                .collect::<Vec<_>>()
        }
        _ => levels.into_iter().collect(),
    };
    let names = input
        .arg(input.options.names)
        .map(string_list)
        .transpose()?;
    if names
        .as_ref()
        .is_some_and(|names| Some(names.len()) != columns.len().checked_mul(levels.len()))
    {
        return Err(invalid_argument(
            "unstack: expected one name per output data variable",
        ));
    }
    let preserve = input.preserve_names()?;
    let reducer = input
        .arg(input.options.aggregation)
        .map(|v| {
            if !v.is_function_handle() {
                return Err(invalid_argument(
                    "unstack: expected an aggregation function handle",
                ));
            }
            MappedCallable::parse(v.clone())
                .map_err(|_| invalid_argument("unstack: invalid aggregation function"))
        })
        .transpose()?;
    let mut output = Output::default();
    output.copy(runtime, &input, &grouping, &rows)?;
    output.copy(runtime, &input, &constants, &rows)?;
    let mut offset = 0;
    for name in &columns {
        let column = input.column(name)?;
        for (key, label) in &levels {
            let field = if let Some(names) = &names {
                names[offset].clone()
            } else {
                let raw = if columns.len() > 1 {
                    format!("{name}_{label}")
                } else {
                    label.clone()
                };
                if preserve {
                    raw
                } else {
                    make_valid_variable_name(&raw, offset + 1)
                }
            };
            let value = reduce_column(
                runtime,
                column,
                input.height,
                &groups,
                key,
                reducer.as_ref(),
            )
            .await?;
            output.push(field, value, Some(name.clone()));
            offset += 1;
        }
    }
    if names.is_none() {
        output.names = make_unique_names(output.names);
    }
    input.finish(runtime, output, &rows, include_times)
}
async fn apply(
    runtime: Option<&RuntimeContext>,
    function: &MappedCallable,
    input: Value,
) -> BuiltinResult<Value> {
    super::apply::invoke(runtime, function, &[input], 1)
        .await?
        .pop()
        .ok_or_else(|| invalid_argument("expected one output"))
}

#[runtime_builtin(
    name = "mergevars",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn mergevars_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    vars: Value,
    rest: BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = runtime.as_ref();
    let table = into_table_object(value, "mergevars")?;
    let input = Input::new(runtime, &table, &rest, "mergevars")?;
    let selected = input.select(&vars)?;
    let first = input
        .names
        .iter()
        .position(|n| selected.contains(n))
        .ok_or_else(|| invalid_variable("mergevars: select at least one variable"))?;
    let mut order = input
        .names
        .iter()
        .enumerate()
        .filter(|(_, n)| !selected.contains(n))
        .map(|(i, n)| (n.clone(), Some(i)))
        .collect::<Vec<_>>();
    let name = match input.arg(input.options.names) {
        Some(v) => scalar_text(v, "NewVariableName")?,
        None => unique(
            format!("Var{}", first + 1),
            &mut order.iter().map(|x| x.0.clone()).collect(),
        ),
    };
    order.insert(first, (name, None));
    let columns = selected
        .iter()
        .map(|n| input.column(n).cloned())
        .collect::<BuiltinResult<Vec<_>>>()?;
    let nested = input
        .arg(input.options.nested)
        .map(|v| zero_one_bool_scalar(v, "MergeAsTable"))
        .transpose()?
        .unwrap_or(false);
    let combined = if nested {
        table_from_retained_columns_with_class_and_height(
            runtime,
            TABLE_CLASS,
            selected,
            columns.iter(),
            None,
            Some(input.height),
        )?
    } else {
        crate::builtins::array::shape::cat::concatenate_columns(runtime, &columns, 1).await?
    };
    super::variables::publish(runtime, table, order, vec![(&combined, None)])
}

fn unique(base: String, used: &mut HashSet<String>) -> String {
    let mut name = base.clone();
    let mut i = 1;
    while !used.insert(name.clone()) {
        name = format!("{base}_{i}");
        i += 1;
    }
    name
}

fn split_columns(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    name: &str,
) -> BuiltinResult<Vec<(String, Value)>> {
    use crate::indexing::{plan, selectors::SliceSelector, value as indexing};
    if let Value::Object(inner) = value {
        if crate::builtins::table::object::is_tabular_object(inner) {
            let vars = table_variables_ref(inner)?
                .ok_or_else(|| invalid_variable("splitvars: missing nested variables"))?;
            return table_variable_names_from_object(inner)?
                .into_iter()
                .map(|n| {
                    let v = vars
                        .fields
                        .get(&n)
                        .ok_or_else(|| invalid_variable("splitvars: missing nested variable"))?;
                    Ok((n, v.clone()))
                })
                .collect();
        }
    }
    let shape = crate::builtins::common::shape::stored_dimensions_borrowed(value);
    let dims = shape.as_slice();
    let width = dims.get(1).copied().unwrap_or(1);
    if width == 1 {
        return Ok(vec![(name.to_owned(), value.clone())]);
    }
    let mut selectors = (0..dims.len())
        .map(|_| SliceSelector::Colon)
        .collect::<Vec<_>>();
    (1..=width)
        .map(|i| {
            selectors[1] = SliceSelector::Scalar(i);
            let p = match runtime {
                Some(ctx) => plan::build_index_plan_in_context(ctx, &selectors, dims.len(), dims),
                None => plan::build_index_plan(&selectors, dims.len(), dims),
            }?;
            let column = indexing::read_with_plan_in_context(runtime, value.clone(), &p)?;
            Ok((format!("{name}_{i}"), column))
        })
        .collect()
}

#[runtime_builtin(
    name = "splitvars",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn splitvars_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    rest: BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = runtime.as_ref();
    let table = into_table_object(value, "splitvars")?;
    let args = rest
        .range(rest.len().min(1)..)
        .map_err(|_| invalid_argument("splitvars: invalid arguments"))?;
    let input = Input::new(runtime, &table, &args, "splitvars")?;
    let selected = match rest.get(0) {
        Some(vars) => input.select(vars)?,
        None => input.names.clone(),
    };
    let mut used = input
        .names
        .iter()
        .filter(|n| !selected.contains(n))
        .cloned()
        .collect::<HashSet<_>>();
    let supplied = match input.arg(input.options.names) {
        None => None,
        Some(Value::Cell(cell)) if selected.len() > 1 => Some(
            cell.to_column_major()
                .iter()
                .map(string_list)
                .collect::<BuiltinResult<Vec<_>>>()?,
        ),
        Some(value) => Some(vec![string_list(value)?]),
    };
    if supplied
        .as_ref()
        .is_some_and(|groups| groups.len() != selected.len())
    {
        return Err(invalid_argument(
            "splitvars: expected one group of names per selected variable",
        ));
    }
    let mut order = vec![];
    let mut columns = vec![];
    for (i, name) in input.names.iter().enumerate() {
        let Some(pos) = selected.iter().position(|n| n == name) else {
            order.push((name.clone(), Some(i)));
            continue;
        };
        let parts = split_columns(runtime, input.column(name)?, name)?;
        let names = supplied.as_ref().map(|groups| &groups[pos]);
        if names.is_some_and(|names| names.len() != parts.len()) {
            return Err(invalid_argument("splitvars: supply a name for each column"));
        }
        for (j, (base, column)) in parts.into_iter().enumerate() {
            let out = match names {
                Some(names) => names[j].clone(),
                None => unique(base, &mut used),
            };
            order.push((out, None));
            columns.push((column, Some(i)));
        }
    }
    super::variables::publish(
        runtime,
        table,
        order,
        columns.iter().map(|(v, i)| (v, *i)).collect(),
    )
}

#[runtime_builtin(
    name = "convertvars",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn convertvars_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    vars: Value,
    target: Value,
) -> BuiltinResult<Value> {
    let runtime = runtime.as_ref();
    let table = into_table_object(value, "convertvars")?;
    let args = BuiltinArguments::from_borrowed(&[], runtime)?;
    let input = Input::new(runtime, &table, &args, "convertvars")?;
    let selected = if vars.is_function_handle() {
        let predicate = MappedCallable::parse(vars)
            .map_err(|_| invalid_argument("convertvars: invalid predicate"))?;
        let mut matching = vec![];
        for name in &input.names {
            let result = apply(runtime, &predicate, input.column(name)?.clone()).await?;
            if !matches!(result, Value::Bool(_) | Value::LogicalArray(_)) {
                return Err(invalid_argument(
                    "convertvars: predicate must return a logical scalar",
                ));
            }
            if zero_one_bool_scalar(&result, "convertvars")? {
                matching.push(name.clone());
            }
        }
        matching
    } else {
        input.select(&vars)?
    };
    let convert = MappedCallable::parse(target)
        .map_err(|_| invalid_argument("convertvars: expected a class or conversion function"))?;
    let mut order = vec![];
    let mut columns = vec![];
    for (i, name) in input.names.iter().enumerate() {
        if selected.contains(name) {
            let column = apply(runtime, &convert, input.column(name)?.clone()).await?;
            if value_row_count(&column)? != input.height {
                return Err(invalid_variable(
                    "convertvars: conversion changed the number of rows",
                ));
            }
            columns.push((column, Some(i)));
            order.push((name.clone(), None));
        } else {
            order.push((name.clone(), Some(i)));
        }
    }
    super::variables::publish(
        runtime,
        table,
        order,
        columns.iter().map(|(v, i)| (v, *i)).collect(),
    )
}

#[runtime_builtin(
    name = "rows2vars",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn rows2vars_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    rest: BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = runtime.as_ref();
    let table = into_table_object(value, "rows2vars")?;
    let input = Input::new(runtime, &table, &rest, "rows2vars")?;
    let source = match input.arg(input.options.source) {
        Some(selector) => {
            let mut names = input.select(selector)?;
            if names.len() != 1 {
                return Err(invalid_argument(
                    "rows2vars: select one variable for output names",
                ));
            }
            names.pop()
        }
        None => None,
    };
    let names = match input.arg(input.options.data) {
        Some(selector) => input.select(selector)?,
        None => input
            .names
            .iter()
            .filter(|name| Some(*name) != source.as_ref())
            .cloned()
            .collect(),
    };
    if source.as_ref().is_some_and(|s| names.contains(s)) {
        return Err(invalid_argument(
            "rows2vars: the name source cannot be a data variable",
        ));
    }
    let labels = if let Some(column) = match source.as_ref() {
        Some(name) => Some(input.column(name)?),
        None => timetable_row_times_ref(&table)?,
    } {
        let strings = apply(
            runtime,
            &MappedCallable::Builtin {
                identity: runmat_builtins::BuiltinCatalogIdentity { name: "string" },
            },
            column.clone(),
        )
        .await?;
        string_list(&strings)?
    } else {
        selected_row_names(&table, &(0..input.height).collect::<Vec<_>>())?
            .unwrap_or_else(|| generated_variable_names(input.height))
    };
    if labels.len() != input.height {
        return Err(invalid_argument(
            "rows2vars: expected one variable name per row",
        ));
    }
    let preserve = input.preserve_names()?;
    let mut fields = vec![String::from("OriginalVariableNames")];
    fields.extend(labels.into_iter().enumerate().map(|(i, name)| {
        if preserve {
            name
        } else {
            make_valid_variable_name(&name, i + 1)
        }
    }));
    let fields = make_unique_names(fields);
    let original = text_list_from_names(runtime, [names.len(), 1], &names)?;
    let mut columns = vec![original.value().clone()];
    let data = names
        .iter()
        .map(|name| input.column(name))
        .collect::<BuiltinResult<Vec<_>>>()?;
    for row in 0..input.height {
        let values = data
            .iter()
            .map(|column| select_rows_in_context(runtime, column, &[row]))
            .collect::<BuiltinResult<Vec<_>>>()?;
        let mut compatible = false;
        if let Some(first) = values.first() {
            let shape = value_dimensions_borrowed(first)?;
            compatible = true;
            for other in &values[1..] {
                if class_name_view(first) != class_name_view(other)
                    || !array_shapes_equal(
                        shape.as_slice(),
                        value_dimensions_borrowed(other)?.as_slice(),
                    )
                {
                    compatible = false;
                    break;
                }
            }
        }
        let column = if compatible {
            stack_columns(runtime, &values).await?
        } else {
            Value::Cell(CellArray::new(values, names.len(), 1).map_err(invalid_variable)?)
        };
        columns.push(column);
    }
    table_from_retained_columns_with_class_and_height(
        runtime,
        TABLE_CLASS,
        fields,
        columns.iter(),
        None,
        Some(names.len()),
    )
}
