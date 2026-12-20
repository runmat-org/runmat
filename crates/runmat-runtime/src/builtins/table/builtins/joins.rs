use super::*;
use crate::builtins::table::object::{
    cell_group_atom, group_atom_is_missing, row_append::ArrayRowAppend, GroupAtom,
};
use crate::call::FunctionArgumentView;
use crate::context::{host_allocation::CapturedHostAllocation, RuntimeContext};
use runmat_builtins::JoinOptions;
use runmat_macros::runtime_builtin;

#[runtime_builtin(
    name = "innerjoin",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn innerjoin_builtin(
    runtime: Option<RuntimeContext>,
    left: Value,
    right: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    join_tables(runtime.as_ref(), left, right, rest.view(), JoinKind::Inner).await
}
#[runtime_builtin(
    name = "outerjoin",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn outerjoin_builtin(
    runtime: Option<RuntimeContext>,
    left: Value,
    right: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    join_tables(runtime.as_ref(), left, right, rest.view(), JoinKind::Outer).await
}

#[derive(Default)]
struct Matches {
    left: Vec<usize>,
    right: Vec<usize>,
}

impl Matches {
    fn lookup(keys: [&[&Value]; 2], [lh, rh]: [usize; 2]) -> BuiltinResult<Self> {
        let key = |side: usize, row| {
            keys[side]
                .iter()
                .map(|col| cell_group_atom(col, row))
                .collect::<BuiltinResult<Vec<_>>>()
        };
        let mut index = BTreeMap::new();
        for row in 0..rh {
            if index.insert(key(1, row)?, row).is_some() {
                return Err(invalid_variable("join: right keys must be unique"));
            }
        }
        let mut right = Vec::with_capacity(lh);
        for row in 0..lh {
            let k = key(0, row)?;
            let source = index
                .get(&k)
                .filter(|_| !k.iter().any(group_atom_is_missing))
                .ok_or_else(|| invalid_variable("join: each left key must match a right key"))?;
            right.push(*source);
        }
        Ok(Self {
            left: (0..lh).collect(),
            right,
        })
    }
    // Keep the original encounter order inside each key. The sentinel is the
    // source height, outside all valid zero-based row indices.
    fn build(keys: [&[&Value]; 2], heights: [usize; 2], keep: [bool; 2]) -> BuiltinResult<Self> {
        let mut groups = BTreeMap::<Vec<GroupAtom>, [Vec<usize>; 2]>::new();
        for (side, columns) in keys.into_iter().enumerate() {
            for row in 0..heights[side] {
                let key = columns
                    .iter()
                    .map(|col| cell_group_atom(col, row))
                    .collect::<BuiltinResult<Vec<_>>>()?;
                groups.entry(key).or_default()[side].push(row);
            }
        }
        let mut matched = Self::default();
        for (key, [l, r]) in groups {
            if l.is_empty() || r.is_empty() || key.iter().any(group_atom_is_missing) {
                if keep[0] {
                    matched
                        .right
                        .extend(std::iter::repeat_n(heights[1], l.len()));
                    matched.left.extend(l);
                }
                if keep[1] {
                    matched
                        .left
                        .extend(std::iter::repeat_n(heights[0], r.len()));
                    matched.right.extend(r);
                }
            } else {
                let count = l
                    .len()
                    .checked_mul(r.len())
                    .ok_or_else(|| invalid_variable("join size overflow"))?;
                for indices in [&mut matched.left, &mut matched.right] {
                    indices
                        .try_reserve(count)
                        .map_err(|_| invalid_variable("join result exceeds available memory"))?;
                }
                for row in l {
                    matched.left.extend(std::iter::repeat_n(row, r.len()));
                    matched.right.extend_from_slice(&r);
                }
            }
        }
        Ok(matched)
    }
}

pub(super) async fn gather(
    runtime: Option<&RuntimeContext>,
    column: &Value,
    rows: &[usize],
    height: usize,
) -> BuiltinResult<Value> {
    if rows.contains(&height) {
        let padded =
            crate::builtins::array::shape::paddata::append_missing_row(runtime, column, height)
                .await?;
        select_rows_in_context(runtime, padded.value(), rows)
    } else {
        select_rows_in_context(runtime, column, rows)
    }
}

async fn merge(
    runtime: Option<&RuntimeContext>,
    left: &Value,
    right: &Value,
    matched: &Matches,
    height: usize,
) -> BuiltinResult<Value> {
    if !matched.left.contains(&height) {
        return select_rows_in_context(runtime, left, &matched.left);
    }
    let combined = if let Some(rt) = runtime {
        let allocation = CapturedHostAllocation::capture(rt).map_err(|cause| {
            crate::context::host_allocation::host_allocation_runtime_error(
                runtime,
                "RunMat:table:HostAllocation",
                "join allocation failed",
                cause,
            )
        })?;
        let mut schema = ArrayRowAppend::new(rt, &allocation, left)?;
        schema.observe(rt, &allocation, left).await?;
        schema.observe(rt, &allocation, right).await?;
        schema
            .finish(rt, &allocation, vec![left.clone(), right.clone()])
            .await?
    } else {
        crate::builtins::array::shape::vertcat::concatenate_host_values(vec![
            left.clone(),
            right.clone(),
        ])?
    };
    let indices = matched
        .left
        .iter()
        .zip(&matched.right)
        .map(|(&l, &r)| if l == height { height + r } else { l })
        .collect::<Vec<_>>();
    select_rows_in_context(runtime, &combined, &indices)
}

pub(super) fn indices(rows: &[usize], height: usize) -> BuiltinResult<Value> {
    Tensor::new(
        rows.iter()
            .map(|&i| if i == height { 0. } else { (i + 1) as f64 })
            .collect(),
        vec![rows.len(), 1],
    )
    .map(Value::Tensor)
    .map_err(invalid_variable)
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum JoinKind {
    Lookup,
    Inner,
    Outer,
}

pub(crate) async fn join_tables(
    runtime: Option<&RuntimeContext>,
    left: Value,
    right: Value,
    args: FunctionArgumentView<'_>,
    kind: JoinKind,
) -> BuiltinResult<Value> {
    let outer = kind == JoinKind::Outer;
    let lookup = kind == JoinKind::Lookup;
    let op = match kind {
        JoinKind::Inner => "innerjoin",
        JoinKind::Outer => "outerjoin",
        JoinKind::Lookup => "join",
    };
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        op,
        "join grouping requires an unrestricted workspace",
    )?;
    let count = crate::output_count::current_output_count().unwrap_or(1);
    if lookup && count > 2 {
        return Err(invalid_argument("join: expected at most two outputs"));
    }
    if count > 3 {
        return Err(invalid_argument(format!(
            "{op}: expected at most three outputs"
        )));
    }
    let left = into_table_object(left, op)?;
    let right = into_table_object(right, op)?;
    let lt = timetable_row_times_ref(&left)?;
    let rt = timetable_row_times_ref(&right)?;
    let ldim = timetable_row_dimension_name(&left)?;
    let rdim = timetable_row_dimension_name(&right)?;
    let mut invalid = false;
    let plan = JoinOptions::bind(outer, args.len(), |i| {
        let name = scalar_text(args.get(i)?, op).ok();
        invalid |= name.is_none();
        name
    })
    .map_err(|msg| invalid_argument(format!("{op}: {msg}")))?;
    if invalid {
        return Err(invalid_argument(format!("{op}: expected option names")));
    }
    let arg = |i| {
        args.get(i)
            .ok_or_else(|| invalid_argument("missing option value"))
    };
    let keep = if let Some(i) = plan.kind {
        match scalar_text(arg(i)?, op)?.to_ascii_lowercase().as_str() {
            "left" => [true, false],
            "right" => [false, true],
            "full" => [true, true],
            _ => {
                return Err(invalid_argument(
                    "outerjoin: Type must be left, right or full",
                ))
            }
        }
    } else {
        [outer; 2]
    };
    let combine = plan
        .merge_keys
        .map(|i| zero_one_bool_scalar(arg(i)?, op))
        .transpose()?
        .unwrap_or(false);
    let ln = table_variable_names_from_object(&left)?;
    let rn = table_variable_names_from_object(&right)?;
    let select = |i: usize, table: &ObjectInstance, names: &[String]| {
        let selected = parse_variable_selector_for_object(Some(arg(i)?), table, names)?;
        validate_unique_names(&selected)?;
        Ok::<_, crate::RuntimeError>(selected)
    };
    let select_key = |i, table: &ObjectInstance, names: &[String], dim: &str| {
        if table.is_class(TIMETABLE_CLASS) {
            if let Ok(keys) = string_list(arg(i)?) {
                if keys.iter().any(|k| k == dim) {
                    validate_unique_names(&keys)?;
                    return Ok(keys);
                }
            }
        }
        select(i, table, names)
    };
    let (lk, rk) = match (plan.keys, plan.left_keys, plan.right_keys) {
        (Some(k), _, _) => (
            select_key(k, &left, &ln, &ldim)?,
            select_key(k, &right, &rn, &rdim)?,
        ),
        (_, Some(l), Some(r)) => (
            select_key(l, &left, &ln, &ldim)?,
            select_key(r, &right, &rn, &rdim)?,
        ),
        _ if lt.is_some() && rt.is_some() => (vec![ldim.clone()], vec![rdim.clone()]),
        _ => {
            let keys = ln
                .iter()
                .filter(|s| rn.contains(s))
                .cloned()
                .collect::<Vec<_>>();
            (keys.clone(), keys)
        }
    };
    if lk.is_empty() || lk.len() != rk.len() {
        return Err(invalid_variable("join needs matching nonempty key lists"));
    }
    let lh = table_height(&left)?;
    let rh = table_height(&right)?;
    let lvars =
        table_variables_ref(&left)?.ok_or_else(|| invalid_variable("missing left variables"))?;
    let rvars =
        table_variables_ref(&right)?.ok_or_else(|| invalid_variable("missing right variables"))?;
    let lc = lk
        .iter()
        .map(|name| match lt {
            Some(t) if name == &ldim => Ok(t),
            _ => column(lvars, name),
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let rc = rk
        .iter()
        .map(|name| match rt {
            Some(t) if name == &rdim => Ok(t),
            _ => column(rvars, name),
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    for (&a, &b) in lc.iter().zip(&rc) {
        use crate::builtins::introspection::class_identity::class_name_view;
        if class_name_view(a) != class_name_view(b) {
            return Err(invalid_variable("join key classes must agree"));
        }
        for key in [a, b] {
            let shape = crate::builtins::common::shape::value_dimensions_borrowed(key)?;
            if !matches!(key, Value::CharArray(_) | Value::Object(_))
                && shape.as_slice().iter().skip(1).any(|&n| n != 1)
            {
                return Err(invalid_variable("expected a single key value per row"));
            }
        }
    }
    let lv = plan
        .left_variables
        .map(|i| select(i, &left, &ln))
        .transpose()?
        .unwrap_or(ln);
    let mut rv = plan
        .right_variables
        .map(|i| select(i, &right, &rn))
        .transpose()?
        .unwrap_or(rn);
    if !outer && plan.right_variables.is_none() {
        rv.retain(|v| !rk.contains(v))
    }
    if combine {
        rv.retain(|v| {
            !rk.iter()
                .position(|k| k == v)
                .is_some_and(|i| lv.contains(&lk[i]))
        });
    }
    let matched = if lookup {
        Matches::lookup([&lc, &rc], [lh, rh])?
    } else {
        Matches::build([&lc, &rc], [lh, rh], keep)?
    };
    let suffix = |i: usize| {
        input_argument_name(i, args.len() + 2)
            .unwrap_or_else(|| "T".to_string() + &(i + 1).to_string())
    };
    let mut suffixes = [suffix(0), suffix(1)];
    if suffixes[0] == suffixes[1] {
        suffixes = ["T1".into(), "T2".into()]
    }
    let mut names = Vec::new();
    let mut columns = Vec::new();
    for (side, selected) in [&lv, &rv].into_iter().enumerate() {
        let (keys, source, rows, height, other) = if side == 0 {
            (&lk, lvars, &matched.left, lh, &rv)
        } else {
            (&rk, rvars, &matched.right, rh, &lv)
        };
        for name in selected {
            names.push(if other.contains(name) {
                format!("{name}_{}", suffixes[side])
            } else {
                name.clone()
            });
            let result = if let Some(i) = keys.iter().position(|k| k == name).filter(|_| combine) {
                merge(runtime, lc[i], rc[i], &matched, lh).await?
            } else {
                gather(runtime, column(source, name)?, rows, height).await?
            };
            columns.push(result);
        }
    }
    let times = match (lt, rt) {
        (Some(a), Some(b)) if lk.iter().zip(&rk).any(|(l, r)| l == &ldim && r == &rdim) => {
            Some((merge(runtime, a, b, &matched, lh).await?, ldim))
        }
        (Some(a), _) => Some((gather(runtime, a, &matched.left, lh).await?, ldim)),
        (_, Some(b)) => Some((gather(runtime, b, &matched.right, rh).await?, rdim)),
        _ => None,
    };
    let mut result = table_from_retained_columns_with_class_and_height(
        runtime,
        if times.is_some() {
            TIMETABLE_CLASS
        } else {
            TABLE_CLASS
        },
        make_unique_names(names),
        columns.iter(),
        None,
        Some(matched.left.len()),
    )?;
    if let (Some((times, dim)), Value::Object(table)) = (times, &mut result) {
        set_timetable_row_times(runtime, table, Some(times), Some(dim))?;
    }
    if count == 1 {
        return Ok(result);
    }
    let mut values = vec![result];
    if count >= 2 {
        values.push(if lookup {
            indices(&matched.right, rh)?
        } else {
            indices(&matched.left, lh)?
        })
    }
    if count == 3 {
        values.push(indices(&matched.right, rh)?)
    }
    values.truncate(count);
    Ok(Value::output_list(values))
}

fn column<'a>(source: &'a StructValue, name: &str) -> BuiltinResult<&'a Value> {
    source
        .fields
        .get(name)
        .ok_or_else(|| invalid_variable(format!("unknown join variable '{name}'")))
}

/// Reuse join key ordering and retain the original table's typed columns and metadata.
pub(crate) fn unique_table_rows(
    object: &ObjectInstance,
    opts: &runmat_accelerate_api::UniqueOptions,
) -> BuiltinResult<(Value, Tensor, Tensor)> {
    use runmat_accelerate_api::{UniqueOccurrence, UniqueOrder};
    let height = table_height(object)?;
    let names = table_variable_names_from_object(object)?;
    let vars = table_variables_ref(object)?
        .ok_or_else(|| invalid_variable("unique: missing variables"))?;
    let mut columns = Vec::new();
    if let Some(times) = timetable_row_times_ref(object)? {
        columns.push(times);
    }
    for name in &names {
        let col = column(vars, name)?;
        let shape = crate::builtins::common::shape::value_dimensions_borrowed(col)?;
        if !matches!(col, Value::CharArray(_) | Value::Object(_))
            && shape.as_slice().iter().skip(1).any(|&n| n != 1)
        {
            return Err(invalid_variable(
                "unique: expected one value per row of each variable",
            ));
        }
        columns.push(col);
    }
    let mut groups = BTreeMap::new();
    let mut selected = Vec::new();
    let mut inverse = Vec::with_capacity(height);
    for row in 0..height {
        let key = columns
            .iter()
            .map(|col| cell_group_atom(col, row))
            .collect::<BuiltinResult<Vec<_>>>()?;
        let distinct = (opts.treat_missing_as_distinct && key.iter().any(group_atom_is_missing))
            .then_some(row);
        let group = *groups.entry((key, distinct)).or_insert_with(|| {
            selected.push(row);
            selected.len() - 1
        });
        if opts.occurrence == UniqueOccurrence::Last {
            selected[group] = row;
        }
        inverse.push(group);
    }
    if opts.order == UniqueOrder::Sorted {
        let mut positions = vec![0; selected.len()];
        let mut sorted = Vec::with_capacity(selected.len());
        for group in groups.into_values() {
            positions[group] = sorted.len();
            sorted.push(selected[group]);
        }
        selected = sorted;
        for i in &mut inverse {
            *i = positions[*i];
        }
    }
    let rows =
        crate::builtins::table::object::table_select_observations_owned(None, object, &selected)?;
    let index = |v: Vec<usize>| {
        let len = v.len();
        Tensor::new(
            v.into_iter().map(|i| (i + 1) as f64).collect(),
            vec![len, 1],
        )
        .map_err(invalid_variable)
    };
    Ok((
        rows.into_value_and_lease().0,
        index(selected)?,
        index(inverse)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_and_unmatched_keys_preserve_source_rows() {
        let rows = |keys: Vec<f64>| Value::Tensor(Tensor::new(keys, vec![3, 1]).unwrap());
        let left = rows(vec![2., 1., 2.]);
        let right = rows(vec![3., 2., 2.]);
        let l = [&left];
        let r = [&right];
        let input = [l.as_slice(), r.as_slice()];
        assert!(Matches::lookup(input, [3, 3]).is_err());
        let other = rows(vec![1., 3., 2.]);
        assert!(Matches::lookup([&[&other], &[&other]], [3, 2]).is_err());
        let found = Matches::lookup([&l, &[&other]], [3, 3]).unwrap();
        assert_eq!(found.left, [0, 1, 2]);
        assert_eq!(found.right, [2, 0, 2]);
        let full = Matches::build(input, [3, 3], [true, true]).unwrap();
        assert_eq!(full.left, [1, 0, 0, 2, 2, 3]);
        assert_eq!(full.right, [3, 1, 2, 1, 2, 0]);
        let inner = Matches::build(input, [3, 3], [false, false]).unwrap();
        assert_eq!(inner.left, full.left[1..5]);
        assert_eq!(inner.right, full.right[1..5]);
    }
}

/// Align columns by name, then concatenate each column with its ordinary
/// array implementation. Keep table metadata from the first nonempty schema.
pub(crate) async fn join_rows(
    runtime: Option<&RuntimeContext>,
    inputs: FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    use crate::builtins::table::object::TextList;
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "vertcat",
        "table row assembly requires an unrestricted workspace",
    )?;
    let mut tables = Vec::new();
    let mut rows = Vec::new();
    let mut height = 0usize;
    for value in inputs.iter() {
        let table = table_object(value)
            .ok_or_else(|| invalid_variable("vertcat: expected table inputs"))?;
        let n = table_height(table)?;
        if n == 0 && table_width(table)? == 0 {
            continue;
        }
        height = height
            .checked_add(n)
            .ok_or_else(|| invalid_variable("vertcat: height overflow"))?;
        if let Some(labels) = table_public_properties(table)?
            .fields
            .get(ROW_NAMES)
            .and_then(TextList::read)
        {
            rows.extend(labels.texts()?);
        }
        tables.push(table);
    }
    let Some(&first) = tables.first() else {
        return Ok(inputs
            .first()
            .ok_or_else(|| invalid_variable("vertcat: expected table inputs"))?
            .clone());
    };
    let timed = first.is_class(TIMETABLE_CLASS);
    let names = table_variable_names_from_object(first)?;
    let mut sources = Vec::new();
    let mut times = Vec::new();
    for table in tables {
        if table.is_class(TIMETABLE_CLASS) != timed || table_width(table)? != names.len() {
            return Err(invalid_variable(
                "vertcat: table classes and variables must match",
            ));
        }
        if timed {
            times.push(
                timetable_row_times_ref(table)?
                    .ok_or_else(|| invalid_variable("vertcat: missing row times"))?
                    .clone(),
            );
        }
        sources.push(table_variables_ref(table)?);
    }
    if !rows.is_empty() && rows.len() != height {
        return Err(invalid_variable(
            "vertcat: all tables must supply row names",
        ));
    }
    let mut columns = Vec::with_capacity(names.len());
    for name in &names {
        let values = sources
            .iter()
            .map(|source| {
                source
                    .and_then(|s| s.fields.get(name.as_str()))
                    .cloned()
                    .ok_or_else(|| invalid_variable(format!("vertcat: missing variable '{name}'")))
            })
            .collect::<BuiltinResult<Vec<_>>>()?;
        columns.push(crate::builtins::array::shape::cat::stack_columns(runtime, &values).await?);
    }
    let labels = (!rows.is_empty()).then_some(rows);
    let mut result = table_from_retained_columns_with_class_and_height(
        runtime,
        if timed { TIMETABLE_CLASS } else { TABLE_CLASS },
        names,
        columns.iter(),
        labels,
        Some(height),
    )?;
    if let Value::Object(table) = &mut result {
        if timed {
            let times = crate::builtins::array::shape::cat::stack_columns(runtime, &times).await?;
            set_timetable_row_times(
                runtime,
                table,
                Some(times),
                Some(timetable_row_dimension_name(first)?),
            )?;
        }
        let props = table_public_properties(table)?;
        let source = table_public_properties(first)?;
        let fields = [
            VARIABLE_UNITS,
            VARIABLE_DESCRIPTIONS,
            DIMENSION_NAMES,
            DESCRIPTION,
            USER_DATA,
        ]
        .into_iter()
        .filter_map(|field| source.fields.get(field).map(|value| (field, value.clone())))
        .collect::<Vec<_>>();
        let (props, _lease) = replace_struct_fields(runtime, &props, &fields)?;
        sync_table_properties(runtime, table, props)?;
    }
    Ok(result)
}
