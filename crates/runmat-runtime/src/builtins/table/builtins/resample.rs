use super::*;
use crate::builtins::array::shape::cat::stack_columns;
use crate::builtins::common::mapped_callable::MappedCallable;
use crate::builtins::table::object::value_row_count;
use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;
use runmat_builtins::TimeGridOptions;
use runmat_macros::runtime_builtin;
mod grid;
use grid::{Tick, Times};

#[runtime_builtin(
    name = "synchronize",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn synchronize_builtin(
    runtime: Option<RuntimeContext>,
    first: Value,
    second: Value,
    rest: BuiltinArguments,
) -> BuiltinResult<Value> {
    align(runtime.as_ref(), first, Some(second), None, rest).await
}

#[runtime_builtin(
    name = "retime",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn retime_builtin(
    runtime: Option<RuntimeContext>,
    first: Value,
    basis: Value,
    rest: BuiltinArguments,
) -> BuiltinResult<Value> {
    align(runtime.as_ref(), first, None, Some(basis), rest).await
}

struct Method<'a> {
    name: String,
    callback: Option<MappedCallable>,
    constant: Option<&'a Value>,
    ends: Option<&'a Value>,
    right: bool,
}
impl<'a> Method<'a> {
    fn read(
        method: Option<&Value>,
        constant: Option<&'a Value>,
        ends: Option<&'a Value>,
        edge: Option<&Value>,
    ) -> BuiltinResult<Self> {
        let mut callback = None;
        let name = match method {
            Some(v) if v.is_function_handle() => {
                callback = Some(
                    MappedCallable::parse(v.clone())
                        .map_err(|_| invalid_argument("expected an aggregation function"))?,
                );
                "callback".into()
            }
            Some(v) => scalar_text(v, "resampling method")?.to_ascii_lowercase(),
            None => "default".into(),
        };
        let right = match edge
            .map(|v| scalar_text(v, "IncludedEdge"))
            .transpose()?
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("right") => true,
            None | Some("left") => false,
            _ => return Err(invalid_argument("IncludedEdge must be left or right")),
        };
        if constant.is_some() && name != "fillwithconstant" {
            return Err(invalid_argument("Constant requires fillwithconstant"));
        }
        if !matches!(
            name.as_str(),
            "default"
                | "fillwithmissing"
                | "fillwithconstant"
                | "previous"
                | "next"
                | "nearest"
                | "linear"
                | "spline"
                | "pchip"
                | "makima"
                | "sum"
                | "prod"
                | "mean"
                | "median"
                | "mode"
                | "min"
                | "max"
                | "count"
                | "firstvalue"
                | "lastvalue"
                | "callback"
        ) {
            return Err(invalid_argument("unknown timetable method"));
        }
        Ok(Self {
            name,
            callback,
            constant,
            ends,
            right,
        })
    }
}
async fn align(
    runtime: Option<&RuntimeContext>,
    first: Value,
    second: Option<Value>,
    basis: Option<Value>,
    rest: BuiltinArguments,
) -> BuiltinResult<Value> {
    let sync = second.is_some();
    let op = if sync { "synchronize" } else { "retime" };
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        op,
        "time alignment requires an unrestricted workspace",
    )?;
    if crate::output_count::current_output_count_in(runtime).unwrap_or(1) > 1 {
        return Err(invalid_argument("expected at most one timetable result"));
    }
    let mut tables = vec![into_table_object(first, op)?];
    let mut start = 0;
    let mut basis = basis.as_ref();
    if let Some(v) = second {
        tables.push(into_table_object(v, op)?);
        while let Some(Value::Object(o)) = rest.get(start) {
            if !o.is_class(TIMETABLE_CLASS) {
                break;
            }
            tables.push(o.clone());
            start += 1;
        }
        basis = rest.get(start);
        start += usize::from(basis.is_some());
    }
    let mut invalid = false;
    let opts = TimeGridOptions::bind(rest.len() - start, |i| {
        let key = scalar_text(rest.get(start + i)?, op).ok();
        invalid |= key.is_none();
        key
    })
    .map_err(invalid_argument)?;
    if invalid {
        return Err(invalid_argument("expected name-value options"));
    }
    let arg = |i: Option<usize>| i.and_then(|n| rest.get(start + n));
    let method = Method::read(
        arg(opts.method),
        arg(opts.constant),
        arg(opts.ends),
        arg(opts.edge),
    )?;
    let mut axes = vec![];
    let mut inputs = vec![];
    let mut names = vec![];
    for t in &tables {
        if !t.is_class(TIMETABLE_CLASS) {
            return Err(invalid_argument("expected a timetable"));
        }
        let times =
            timetable_row_times_ref(t)?.ok_or_else(|| invalid_argument("missing row times"))?;
        let input = Times::read(times)?;
        if input.ticks.len() != table_height(t)? {
            return Err(invalid_variable("inconsistent row times"));
        }
        axes.push(times);
        inputs.push(input);
        names.push(table_variable_names_from_object(t)?);
    }
    let target = grid::grid(&inputs, basis, arg(opts.step), arg(opts.rate), sync)?;
    let times = target.publish(runtime, axes[0]).await?;
    let mut columns = vec![];
    let mut fields = vec![];
    for (i, t) in tables.iter().enumerate() {
        let source = &inputs[i].ticks;
        let mut rows = (0..source.len()).collect::<Vec<_>>();
        rows.sort_by_key(|&r| source[r]);
        let variables = table_variables_ref(t)?;
        for n in &names[i] {
            let data = variables
                .and_then(|v| v.fields.get(n))
                .ok_or_else(|| invalid_variable("missing timetable variable"))?;
            let duplicate = names
                .iter()
                .enumerate()
                .any(|(j, other)| i != j && other.contains(n));
            fields.push(if duplicate {
                format!("{n}_TT{}", i + 1)
            } else {
                n.clone()
            });
            columns.push(sample(runtime, data, source, &rows, &target.ticks, &method).await?);
        }
    }
    let mut result = table_from_retained_columns_with_class_and_height(
        runtime,
        TIMETABLE_CLASS,
        make_unique_variable_names(fields),
        columns.iter(),
        None,
        Some(target.ticks.len()),
    )?;
    if let Value::Object(out) = &mut result {
        set_timetable_row_times(
            runtime,
            out,
            Some(times),
            Some(timetable_row_dimension_name(&tables[0])?),
        )?;
    }
    Ok(result)
}

async fn call(
    ctx: Option<&RuntimeContext>,
    func: &MappedCallable,
    values: &[Value],
) -> BuiltinResult<Value> {
    super::apply::invoke(ctx, func, values, 1)
        .await?
        .pop()
        .ok_or_else(|| invalid_variable("expected a result"))
}
fn builtin(name: &'static str) -> MappedCallable {
    MappedCallable::Builtin {
        identity: runmat_builtins::BuiltinCatalogIdentity { name },
    }
}

async fn sample(
    ctx: Option<&RuntimeContext>,
    data: &Value,
    x: &[Tick],
    rows: &[usize],
    q: &[Tick],
    method: &Method<'_>,
) -> BuiltinResult<Value> {
    let name = method.name.as_str();
    if q.is_empty() {
        return select_rows_in_context(ctx, data, &[]);
    }
    if matches!(name, "linear" | "spline" | "pchip" | "makima") {
        if x.len() < 2 || x.windows(2).any(|w| w[0] >= w[1]) {
            return Err(invalid_argument(
                "interpolation requires strictly increasing row times",
            ));
        }
        let rel = |times: &[Tick]| {
            Tensor::new(
                times.iter().map(|t| (t - x[0]) as f64 / 1e9).collect(),
                vec![times.len(), 1],
            )
            .map(Value::Tensor)
            .map_err(invalid_argument)
        };
        let args = [
            rel(x)?,
            data.clone(),
            rel(q)?,
            Value::from(name),
            method
                .ends
                .cloned()
                .unwrap_or_else(|| Value::from("extrap")),
        ];
        return call(ctx, &builtin("interp1"), &args).await;
    }
    if matches!(
        name,
        "default" | "fillwithmissing" | "fillwithconstant" | "next" | "previous" | "nearest"
    ) {
        let indices = q
            .iter()
            .map(|t| {
                let lo = rows.partition_point(|&i| x[i] < *t);
                let hi = rows.partition_point(|&i| x[i] <= *t);
                match name {
                    "previous" => hi.checked_sub(1).and_then(|p| rows.get(p)).or(rows.first()),
                    "next" => rows.get(lo).or(rows.last()),
                    "nearest"
                        if lo > 0
                            && (lo == rows.len() || *t - x[rows[lo - 1]] < x[rows[lo]] - *t) =>
                    {
                        rows.get(lo - 1)
                    }
                    "nearest" => rows.get(lo),
                    _ => rows.get(lo).filter(|&&i| x[i] == *t),
                }
                .copied()
                .unwrap_or(x.len())
            })
            .collect::<Vec<_>>();
        let values = super::joins::gather(ctx, data, &indices, x.len()).await?;
        if name == "fillwithconstant" {
            return call(
                ctx,
                &builtin("fillmissing"),
                &[
                    values,
                    "constant".into(),
                    method.constant.cloned().unwrap_or(Value::Num(0.)),
                ],
            )
            .await;
        }
        return Ok(values);
    }
    let mut bins = vec![Vec::new(); q.len()];
    for &i in rows {
        let bin = if method.right {
            let k = q.partition_point(|&edge| edge < x[i]);
            (k < q.len()).then_some(k)
        } else {
            q.partition_point(|&edge| edge <= x[i]).checked_sub(1)
        };
        if let Some(k) = bin {
            bins[k].push(i);
        }
    }
    if matches!(name, "firstvalue" | "lastvalue") {
        let indices = bins
            .iter()
            .map(|b| {
                if name == "firstvalue" {
                    b.first()
                } else {
                    b.last()
                }
                .copied()
                .unwrap_or(x.len())
            })
            .collect::<Vec<_>>();
        return super::joins::gather(ctx, data, &indices, x.len()).await;
    }
    let mut results = vec![];
    let mut positions = vec![];
    for bin in bins {
        if bin.is_empty() && !matches!(name, "count" | "sum" | "prod" | "callback") {
            positions.push(None);
            continue;
        }
        let selected = select_rows_in_context(ctx, data, &bin)?;
        let v = if let Some(f) = &method.callback {
            call(ctx, f, &[selected]).await?
        } else if name == "count" {
            Value::Num(bin.len() as f64)
        } else {
            let f = MappedCallable::parse(Value::FunctionHandle(name.into()))
                .map_err(|_| invalid_argument("unknown aggregation"))?;
            let mut args = vec![selected];
            if matches!(name, "min" | "max") {
                args.push(Value::Tensor(Tensor::zeros2(0, 0)));
            }
            args.push(Value::Num(1.));
            if name != "mode" {
                args.push("omitmissing".into());
            }
            call(ctx, &f, &args).await?
        };
        if value_row_count(&v)? != 1 {
            return Err(invalid_variable(
                "aggregation requires one result row per bin",
            ));
        }
        positions.push(Some(results.len()));
        results.push(v);
    }
    let n = results.len();
    let packed = if n == 0 {
        select_rows_in_context(ctx, data, &[])?
    } else {
        stack_columns(ctx, &results).await?
    };
    let indices = positions
        .into_iter()
        .map(|p| p.unwrap_or(n))
        .collect::<Vec<_>>();
    super::joins::gather(ctx, &packed, &indices, n).await
}
