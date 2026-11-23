//! Array summaries compose the canonical reductions and structural owner.
use crate::call::BuiltinArguments;
use crate::context::{host_allocation::require_unbounded_workspace, RuntimeContext};
use crate::execution::RootedValue;
use crate::{BuiltinResult, RuntimeError};
use runmat_value::{CharArray, Tensor, Value};
mod tabular;
mod counting;
mod categorical;
mod duration;

#[runmat_macros::runtime_builtin(
    name = "summary",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::stats::summary::descriptive::data_summary"
)]
async fn summary_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    evaluate(runtime.as_ref(), args).await
}

fn invalid(message: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("summary: {message}"))
        .with_builtin("summary")
        .with_identifier("RunMat:summary:InvalidArgument")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
fn frontier(message: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("summary: {message}"))
        .with_builtin("summary")
        .with_identifier("RunMat:summary:UnsupportedForm")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
fn workspace(runtime: Option<&RuntimeContext>) -> BuiltinResult<()> {
    require_unbounded_workspace(
        runtime,
        "summary",
        "summary option planning and display require an unrestricted workspace",
    )
}
fn keyword(value: &Value) -> BuiltinResult<Option<String>> {
    crate::builtins::common::arg_tokens::scalar_keyword_of(value, "summary")
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Statistic {
    Missing,
    Min,
    Median,
    Max,
    Mean,
    Std,
    Var,
    Sum,
    Q1,
    Q3,
    Range,
    Mode,
    Unique,
    Nonzero,
    Counts,
}
impl Statistic {
    fn field(self) -> &'static str {
        match self {
            Self::Missing => "NumMissing",
            Self::Min => "Min",
            Self::Median => "Median",
            Self::Max => "Max",
            Self::Mean => "Mean",
            Self::Std => "Std",
            Self::Var => "Var",
            Self::Sum => "Sum",
            Self::Q1 => "Q1",
            Self::Q3 => "Q3",
            Self::Range => "Range",
            Self::Mode => "Mode",
            // These are documented selector labels for display. Structured
            // publication remains fenced until its field-schema oracle.
            Self::Unique => "numunique",
            Self::Nonzero => "nnz",
            Self::Counts => "counts",
        }
    }
}
const DEFAULT: &[Statistic] = &[
    Statistic::Missing,
    Statistic::Min,
    Statistic::Median,
    Statistic::Max,
    Statistic::Mean,
    Statistic::Std,
];
// Reference Statistics table order. Counts applies to categories/logicals,
// not real numeric arrays; its schema is qualified separately.
const NUMERIC_ALL: &[Statistic] = &[
    Statistic::Missing,
    Statistic::Min,
    Statistic::Median,
    Statistic::Max,
    Statistic::Q1,
    Statistic::Q3,
    Statistic::Mean,
    Statistic::Std,
    Statistic::Var,
    Statistic::Mode,
    Statistic::Range,
    Statistic::Sum,
    Statistic::Unique,
    Statistic::Nonzero,
];

struct Options {
    axis: Value,
    statistics: Vec<Statistic>,
}
fn defaults(value: &Value) -> BuiltinResult<&'static [Statistic]> {
    if categorical::is_categorical(value) {
        return categorical::defaults(value);
    }
    match value {
        Value::String(_) | Value::StringArray(_) => Ok(&[Statistic::Missing]),
        Value::Bool(_) | Value::LogicalArray(_) => Ok(&[Statistic::Counts]),
        _ => Ok(DEFAULT),
    }
}
fn check_publication(runtime: Option<&RuntimeContext>, options: &Options) -> BuiltinResult<()> {
    if options.statistics.iter().any(|statistic| {
        matches!(
            statistic,
            Statistic::Unique | Statistic::Nonzero | Statistic::Counts
        )
    }) && crate::output_count::current_output_count_in(runtime) != Some(0)
    {
        return Err(frontier("numunique, nnz and categorical/logical counts are currently display-only; their exact R2026a structure field names, classes and order require an oracle"));
    }
    Ok(())
}
fn statistic_names(value: &Value) -> BuiltinResult<Vec<String>> {
    match value {
        Value::StringArray(array) => array.data().iter().map(|text| {
            text.as_str().map(str::to_ascii_lowercase).ok_or_else(|| invalid("Statistics cannot contain missing text"))
        }).collect(),
        Value::Cell(cell) => cell.data().iter().map(|value| keyword(value)?.ok_or_else(|| frontier("custom-statistic callables and nested statistic cells require a callable summary owner"))).collect(),
        _ => Ok(vec![keyword(value)?.ok_or_else(|| frontier("Statistics requires text; custom-statistic callables are not implemented"))?]),
    }
}
fn options(args: &BuiltinArguments, shape: &[usize], integer: bool) -> BuiltinResult<Options> {
    let mut position = 1;
    // Empty dimensions are nonsingleton too. Do not use the >1 heuristic.
    let mut axis = Value::Num((shape.iter().position(|&d| d != 1).unwrap_or(0) + 1) as f64);
    if let Some(value) = args.get(position) {
        if keyword(value)?.as_deref() == Some("all") {
            axis = Value::string("all");
            position += 1;
        } else if matches!(value, Value::Num(_) | Value::Int(_) | Value::Tensor(_)) {
            let raw: Vec<Value> = match value {
                Value::Tensor(tensor) => {
                    if tensor.is_empty() || tensor.shape().iter().filter(|&&d| d != 1).count() > 1 {
                        return Err(invalid(
                            "dim must be a nonempty vector of distinct positive integers",
                        ));
                    }
                    (0..tensor.len())
                        .map(|index| {
                            match tensor
                                .numeric_value_at(index)
                                .expect("validated numeric tensor")
                            {
                                runmat_value::NumericScalar::F64(n) => Value::Num(n),
                                runmat_value::NumericScalar::F32(n) => Value::Num(f64::from(n)),
                                n => Value::Int(n.into_int_value().expect("numeric integer")),
                            }
                        })
                        .collect()
                }
                value => vec![value.clone()],
            };
            let dimensions = raw
                .iter()
                .map(|value| {
                    crate::builtins::common::tensor::parse_dimension(value, "summary")
                        .map_err(invalid)
                })
                .collect::<BuiltinResult<Vec<_>>>()?;
            if dimensions
                .iter()
                .enumerate()
                .any(|(index, dim)| dimensions[..index].contains(dim))
            {
                return Err(invalid("dim cannot repeat a dimension"));
            }
            if dimensions.iter().any(|&dim| (dim as u128) > (1u128 << 53)) {
                return Err(frontier("dimensions above the exact double integer range require typed reduction controls"));
            }
            axis = if dimensions.len() == 1 {
                Value::Num(dimensions[0] as f64)
            } else {
                Value::Tensor(
                    Tensor::new(
                        dimensions.iter().map(|&dim| dim as f64).collect(),
                        vec![1, dimensions.len()],
                    )
                    .map_err(invalid)?,
                )
            };
            position += 1;
        }
    }
    let mut statistics = if position < args.len() {
        Vec::new()
    } else {
        defaults(&args[0])?
            .iter()
            .copied()
            .filter(|stat| !integer || *stat != Statistic::Std)
            .collect::<Vec<_>>()
    };
    if position < args.len() {
        if args.len() - position != 2 || keyword(&args[position])?.as_deref() != Some("statistics")
        {
            return Err(invalid("array options must be one Statistics name-value pair; Detail and DataVariables require tabular data"));
        }
        let names = statistic_names(&args[position + 1])?;
        if names.is_empty() {
            return Err(invalid("Statistics must not be empty"));
        }
        statistics.clear();
        for name in &names {
            let additions: &[Statistic] = match name.as_str() {
                "default" => defaults(&args[0])?,
                "none" if names.len() == 1 => &[],
                "nummissing" => &[Statistic::Missing],
                "min" => &[Statistic::Min],
                "median" => &[Statistic::Median],
                "max" => &[Statistic::Max],
                "mean" => &[Statistic::Mean],
                "std" => &[Statistic::Std],
                "var" => &[Statistic::Var],
                "sum" => &[Statistic::Sum],
                "q1" => &[Statistic::Q1],
                "q3" => &[Statistic::Q3],
                "range" => &[Statistic::Range],
                "mode" => &[Statistic::Mode],
                "none" => {
                    return Err(frontier(
                        "combining none with other statistics requires a reference oracle",
                    ))
                }
                "numunique" => &[Statistic::Unique],
                "nnz" => &[Statistic::Nonzero],
                "allstats" if matches!(&args[0], Value::Num(_) | Value::Int(_) | Value::Tensor(_)) => NUMERIC_ALL,
                "allstats" => return Err(frontier("allstats requires every applicable result for this class; this host route implements only real floating numeric allstats display")),
                "counts" if matches!(&args[0], Value::Bool(_) | Value::LogicalArray(_)) => &[Statistic::Counts],
                "counts" if categorical::is_categorical(&args[0]) => &[Statistic::Counts],
                "counts" => return Err(frontier("categorical Counts requires its dictionary and summary schema; this display route currently supports logical Counts")),
                _ => return Err(invalid(format!("unknown statistic '{name}'"))),
            };
            for &stat in additions {
                if integer && stat == Statistic::Std && name == "default" {
                    continue;
                }
                if !statistics.contains(&stat) {
                    statistics.push(stat);
                }
            }
        }
    }
    if integer
        && statistics.iter().any(|stat| {
            matches!(
                stat,
                Statistic::Std
                    | Statistic::Var
                    | Statistic::Q1
                    | Statistic::Q3
                    | Statistic::Range
                    | Statistic::Mode
            )
        })
    {
        return Err(frontier("integer opt-in dispersion, quantile, range and mode summaries require applicability/error-omission qualification"));
    }
    if matches!(&args[0], Value::String(_) | Value::StringArray(_)) {
        statistics.retain(|statistic| matches!(statistic, Statistic::Missing | Statistic::Unique));
    }
    if matches!(&args[0], Value::Bool(_) | Value::LogicalArray(_))
        && statistics.iter().any(|statistic| {
            !matches!(
                statistic,
                Statistic::Missing | Statistic::Unique | Statistic::Nonzero | Statistic::Counts
            )
        })
    {
        return Err(frontier("logical numeric-statistic applicability requires qualification; nummissing, counts, numunique and nnz are supported"));
    }
    let options = Options { axis, statistics };
    if categorical::is_categorical(&args[0]) {
        categorical::qualify(&args[0], &options)?;
    }
    if crate::builtins::duration::is_duration_object(&args[0]) {
        duration::qualify(&args[0], &options)?;
    }
    Ok(options)
}

/// Original invocation roots remain live while each canonical subcall owns its
/// argument range and result. Resource/control failures are never suppressed.
async fn call(
    runtime: Option<&RuntimeContext>,
    name: &str,
    values: &[Value],
) -> BuiltinResult<RootedValue> {
    workspace(runtime)?;
    let arguments = BuiltinArguments::from_borrowed(values, runtime)?;
    let result = crate::dispatcher::call_retained_builtin_single(name, arguments, runtime).await?;
    workspace(runtime)?;
    Ok(result)
}
async fn reduction(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    axis: &Value,
    statistic: Statistic,
) -> BuiltinResult<RootedValue> {
    if crate::builtins::duration::is_duration_object(value) {
        return duration::reduction(runtime, value, axis, statistic).await;
    }
    reduce_component(runtime, value, axis, statistic).await
}

async fn reduce_component(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    axis: &Value,
    statistic: Statistic,
) -> BuiltinResult<RootedValue> {
    let omit = Value::string("omitmissing");
    let empty = Value::Tensor(Tensor::new(vec![], vec![0, 0]).map_err(invalid)?);
    match statistic {
        Statistic::Counts => Err(frontier(
            "logical Counts expands through the typed summary field owner",
        )),
        Statistic::Unique => counting::unique(runtime, value, axis).await,
        Statistic::Nonzero => counting::nonzero(runtime, value, axis).await,
        Statistic::Missing => {
            if categorical::is_categorical(value) {
                return categorical::missing(runtime, value, axis).await;
            }
            let missing = call(runtime, "ismissing", std::slice::from_ref(value)).await?;
            call(runtime, "sum", &[missing.value().clone(), axis.clone()]).await
        }
        Statistic::Min | Statistic::Max => {
            // These reducers' control parser accepts the numeric spelling.
            // NaN is the missing value for the real numeric extrema here.
            call(
                runtime,
                if statistic == Statistic::Min {
                    "min"
                } else {
                    "max"
                },
                &[value.clone(), empty, axis.clone(), Value::string("omitnan")],
            )
            .await
        }
        Statistic::Std | Statistic::Var => {
            call(
                runtime,
                if statistic == Statistic::Std {
                    "std"
                } else {
                    "var"
                },
                &[value.clone(), Value::Num(0.0), axis.clone(), omit],
            )
            .await
        }
        Statistic::Q1 | Statistic::Q3 => {
            call(
                runtime,
                "quantile",
                &[
                    value.clone(),
                    Value::Num(if statistic == Statistic::Q1 {
                        0.25
                    } else {
                        0.75
                    }),
                    axis.clone(),
                ],
            )
            .await
        }
        Statistic::Range => {
            let min = Box::pin(reduce_component(runtime, value, axis, Statistic::Min)).await?;
            let max = Box::pin(reduce_component(runtime, value, axis, Statistic::Max)).await?;
            call(
                runtime,
                "minus",
                &[max.value().clone(), min.value().clone()],
            )
            .await
        }
        Statistic::Mode => call(runtime, "mode", &[value.clone(), axis.clone()]).await,
        statistic => {
            call(
                runtime,
                match statistic {
                    Statistic::Median => "median",
                    Statistic::Mean => "mean",
                    Statistic::Sum => "sum",
                    _ => unreachable!(),
                },
                &[value.clone(), axis.clone(), omit],
            )
            .await
        }
    }
}

async fn evaluate(
    runtime: Option<&RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    if args.is_empty() {
        return Err(invalid("expected an input array"));
    }
    if crate::output_count::current_output_count_in(runtime).is_some_and(|outputs| outputs > 1) {
        return Err(invalid("expected at most one output"));
    }
    workspace(runtime)?;
    let value = &args[0];
    if matches!(value, Value::Object(object) if crate::builtins::table::is_tabular_object(object)) {
        return tabular::evaluate(runtime, &args).await;
    }
    let shape = match value {
        Value::Num(_) | Value::Int(_) | Value::Bool(_) | Value::String(_) => &[1, 1][..],
        Value::Tensor(tensor) => tensor.shape(),
        Value::LogicalArray(array) => &array.shape,
        Value::StringArray(array) => array.shape(),
        value if categorical::is_categorical(value) => categorical::shape(value)?,
        value if crate::builtins::duration::is_duration_object(value) => duration::shape(value)?,
        _ => return Err(frontier("this host route supports real dense numeric arrays, strings, durations and selected categorical/logical statistics; character/cell text, datetime/calendarDuration, enumeration, sparse and custom arrays require their summary owners")),
    };
    let integer = matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(tensor) if tensor.integer_storage().is_some());
    let options = options(&args, shape, integer)?;
    let fields = summary_fields(runtime, value, shape, &options).await?;
    let rank = crate::builtins::common::shape::effective_rank(shape);
    let class = crate::builtins::introspection::class_identity::class_name_view(value);
    workspace(runtime)?;
    if crate::output_count::current_output_count_in(runtime) == Some(0) {
        let _scope = runtime.map(RuntimeContext::enter);
        let geometry = (0..rank)
            .map(|axis| shape.get(axis).copied().unwrap_or(1).to_string())
            .collect::<Vec<_>>()
            .join("x");
        crate::console::record_console_line(
            crate::console::ConsoleStream::Stdout,
            format!("{geometry} {class}"),
        )?;
        for (name, value) in fields.iter().skip(2) {
            let lines = statistic_lines(name, value.value())?;
            crate::console::record_console_line(
                crate::console::ConsoleStream::Stdout,
                format!("    {name}: {}", lines.join("\n        ")),
            )?;
        }
        return RootedValue::in_optional_context(Value::output_list(Vec::<Value>::new()), runtime);
    }
    crate::execution::construct_struct_from_fields_in_optional_context(
        runtime,
        fields.iter().map(|(name, value)| (*name, value.value())),
    )
}

fn statistic_lines(name: &str, value: &Value) -> BuiltinResult<Vec<String>> {
    if name == "counts" && matches!(value, Value::Cell(_)) {
        categorical::count_lines(value)
    } else {
        Ok(crate::builtins::io::disp::format_for_disp(value))
    }
}

async fn summary_fields(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    shape: &[usize],
    options: &Options,
) -> BuiltinResult<Vec<(&'static str, RootedValue)>> {
    check_publication(runtime, options)?;
    let rank = crate::builtins::common::shape::effective_rank(shape);
    let size = Value::Tensor(
        Tensor::new(
            (0..rank)
                .map(|axis| shape.get(axis).copied().unwrap_or(1) as f64)
                .collect(),
            vec![1, rank],
        )
        .map_err(invalid)?,
    );
    let class = crate::builtins::introspection::class_identity::class_name_view(value);
    let mut fields = vec![
        ("Size", RootedValue::in_optional_context(size, runtime)?),
        (
            "Type",
            RootedValue::in_optional_context(Value::CharArray(CharArray::new_row(class)), runtime)?,
        ),
    ];
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    for &statistic in &options.statistics {
        if let Some(budget) = &mut budget {
            budget
                .checkpoint(1)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
        }
        workspace(runtime)?;
        if statistic == Statistic::Counts {
            if categorical::is_categorical(value) {
                fields.push((
                    "counts",
                    categorical::counts(runtime, value, &options.axis).await?,
                ));
            } else {
                fields.extend(counting::logical(runtime, value, &options.axis).await?);
            }
        } else {
            fields.push((
                statistic.field(),
                reduction(runtime, value, &options.axis, statistic).await?,
            ));
        }
    }
    workspace(runtime)?;
    Ok(fields)
}

#[cfg(test)]
mod tests;
