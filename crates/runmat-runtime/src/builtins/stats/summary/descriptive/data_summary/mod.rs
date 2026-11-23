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
mod datetime;
mod enumeration;
mod kind;
use kind::Kind;

/// Field name and rooted value of one summary field, in publication order.
type SummaryField = (std::borrow::Cow<'static, str>, RootedValue);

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
    /// The k-th function handle in the Statistics request.
    Custom(usize),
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
            Self::Unique => "NumUnique",
            Self::Nonzero => "NNZ",
            Self::Counts => "Counts",
            Self::Custom(_) => unreachable!("custom statistics are named by their request"),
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
// Reference Statistics table order. `allstats` selects every statistic in
// this list that applies to the input's type (see `Kind::applies`).
const ALL: &[Statistic] = &[
    Statistic::Counts,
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
    /// Function-handle statistics: published field name and the handle.
    custom: Vec<(String, Value)>,
}
impl Options {
    fn field_name(&self, statistic: Statistic) -> std::borrow::Cow<'static, str> {
        match statistic {
            Statistic::Custom(index) => self.custom[index].0.clone().into(),
            statistic => statistic.field().into(),
        }
    }
}

/// One entry of the Statistics value: a statistic name or a function handle.
enum Request {
    Name(String),
    Function(Value),
}
fn is_function_handle(value: &Value) -> bool {
    matches!(
        value,
        Value::FunctionHandle(_)
            | Value::ExternalFunctionHandle(_)
            | Value::MethodFunctionHandle(_)
            | Value::BoundFunctionHandle(_)
            | Value::Closure(_)
    )
}
fn statistic_requests(value: &Value) -> BuiltinResult<Vec<Request>> {
    let entry = |value: &Value| -> BuiltinResult<Request> {
        if is_function_handle(value) {
            return Ok(Request::Function(value.clone()));
        }
        keyword(value)?
            .map(|name| Request::Name(name.to_ascii_lowercase()))
            .ok_or_else(|| invalid("Statistics must be statistic names or function handles"))
    };
    match value {
        Value::StringArray(array) => array
            .data()
            .iter()
            .map(|text| {
                text.as_str()
                    .map(|text| Request::Name(text.to_ascii_lowercase()))
                    .ok_or_else(|| invalid("Statistics cannot contain missing text"))
            })
            .collect(),
        Value::Cell(cell) => cell.data().iter().map(entry).collect(),
        value => Ok(vec![entry(value)?]),
    }
}

/// Field name for a function-handle statistic. A named function publishes
/// its own name; an anonymous function publishes `Fun<k>`, numbered among the
/// anonymous handles of the request.
fn custom_field_name(handle: &Value, anonymous: &mut usize) -> String {
    let named = match handle {
        Value::FunctionHandle(name)
        | Value::ExternalFunctionHandle(name)
        | Value::MethodFunctionHandle(name) => Some(name.to_string()),
        Value::BoundFunctionHandle(handle) => Some(handle.name.to_string()),
        _ => None,
    };
    let simple = named.as_deref().and_then(|name| {
        let leaf = name.rsplit('.').next().unwrap_or(name);
        let valid = leaf.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
            && leaf.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        valid.then(|| leaf.to_owned())
    });
    simple.unwrap_or_else(|| {
        *anonymous += 1;
        format!("Fun{anonymous}")
    })
}

fn options(args: &BuiltinArguments, shape: &[usize]) -> BuiltinResult<Options> {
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
    let kind = Kind::of(&args[0])?;
    let mut statistics = Vec::new();
    let mut custom: Vec<(String, Value)> = Vec::new();
    if position < args.len() {
        if args.len() - position != 2 || keyword(&args[position])?.as_deref() != Some("statistics")
        {
            return Err(invalid("array options must be one Statistics name-value pair; Detail and DataVariables require tabular data"));
        }
        let requests = statistic_requests(&args[position + 1])?;
        if requests.is_empty() {
            return Err(invalid("Statistics must not be empty"));
        }
        let mut anonymous = 0usize;
        let push = |statistics: &mut Vec<Statistic>, stat: Statistic| {
            if !statistics.contains(&stat) {
                statistics.push(stat);
            }
        };
        for request in &requests {
            let name = match request {
                Request::Function(handle) => {
                    let field = custom_field_name(handle, &mut anonymous);
                    if custom.iter().any(|(existing, _)| existing == &field) {
                        continue;
                    }
                    custom.push((field, handle.clone()));
                    push(&mut statistics, Statistic::Custom(custom.len() - 1));
                    continue;
                }
                Request::Name(name) => name.as_str(),
            };
            let additions: &[Statistic] = match name {
                "default" => kind.defaults(),
                "none" if requests.len() == 1 => &[],
                "none" => {
                    return Err(invalid(
                        "Statistics='none' cannot be combined with other statistics",
                    ))
                }
                "allstats" => ALL,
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
                "numunique" => &[Statistic::Unique],
                "nnz" => &[Statistic::Nonzero],
                "counts" => &[Statistic::Counts],
                _ => return Err(invalid(format!("unknown statistic '{name}'"))),
            };
            for &stat in additions {
                // A statistic that does not apply to the input's type is
                // omitted, as the reference omits it from a type's summary.
                if kind.applies(stat) {
                    push(&mut statistics, stat);
                }
            }
        }
    } else {
        statistics = kind.defaults().to_vec();
    }
    let options = Options {
        axis,
        statistics,
        custom,
    };
    if let Kind::Categorical { .. } = kind {
        categorical::qualify(&args[0], &options)?;
    }
    if kind == Kind::Duration {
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
    options: &Options,
    statistic: Statistic,
) -> BuiltinResult<RootedValue> {
    let axis = &options.axis;
    if let Statistic::Custom(index) = statistic {
        return Err(invalid(format!(
            "custom statistic '{}' is evaluated by the field owner",
            options.custom[index].0
        )));
    }
    match Kind::of(value)? {
        Kind::Duration => duration::reduction(runtime, value, axis, statistic).await,
        Kind::Datetime => datetime::reduction(runtime, value, axis, statistic).await,
        _ => reduce_component(runtime, value, axis, statistic).await,
    }
}

/// Evaluate one function-handle statistic on the whole input. A failing
/// function is omitted from the summary (`None`); cancellation and other
/// execution-control failures still propagate.
async fn custom_statistic(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    shape: &[usize],
    handle: &Value,
) -> BuiltinResult<Option<RootedValue>> {
    workspace(runtime)?;
    let result = match call(runtime, "feval", &[handle.clone(), value.clone()]).await {
        Ok(result) => result,
        Err(error) if crate::runtime_error::error_has_control_cancellation_origin(&error) => {
            return Err(error)
        }
        Err(_) => return Ok(None),
    };
    let produced = crate::builtins::common::shape::value_dimensions_borrowed(result.value())?;
    let produced = produced.as_slice();
    let scalar = produced.iter().product::<usize>() == 1;
    let rank = produced.len().max(shape.len()).max(2);
    let conforms = (0..rank).all(|axis| {
        let got = produced.get(axis).copied().unwrap_or(1);
        let source = shape.get(axis).copied().unwrap_or(1);
        if axis == 0 {
            got == 1
        } else {
            got == source
        }
    });
    if !(scalar || conforms) {
        return Err(invalid(
            "a Statistics function must return a scalar or an array the size of the input with one row",
        ));
    }
    Ok(Some(result))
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
        Statistic::Counts | Statistic::Custom(_) => Err(invalid(
            "Counts and function statistics expand through the summary field owner",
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
        return tabular::evaluate(runtime, &args, false).await;
    }
    if matches!(value, Value::Object(object) if object.is_class(runmat_types::standard::TALL)) {
        return tall(runtime, &args).await;
    }
    let kind = Kind::of(value)?;
    let shape = kind.shape(value)?;
    let shape = shape.as_slice();
    let options = options(&args, shape)?;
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
            let name = name.as_ref();
            crate::console::record_console_line(
                crate::console::ConsoleStream::Stdout,
                format!("    {name}: {}", lines.join("\n        ")),
            )?;
        }
        return RootedValue::in_optional_context(Value::output_list(Vec::<Value>::new()), runtime);
    }
    crate::execution::construct_struct_from_fields_in_optional_context(
        runtime,
        fields
            .iter()
            .map(|(name, value)| (name.as_ref(), value.value())),
    )
}

/// Tall input: only tall tables and timetables, without name-value options.
/// The tall plan's gather owner evaluates the data; the table owner then
/// summarizes it without the median and standard deviation.
async fn tall(
    runtime: Option<&RuntimeContext>,
    args: &BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    if args.len() > 1 {
        return Err(invalid(
            "tall summaries do not support Detail, Statistics, DataVariables or a dimension",
        ));
    }
    let gathered = crate::builtins::table::builtins::tall::gather_tall(runtime, &args[0])
        .await?
        .ok_or_else(|| invalid("expected a tall array"))?;
    if !matches!(gathered.value(), Value::Object(object) if crate::builtins::table::is_tabular_object(object))
    {
        return Err(invalid(
            "only tall tables and tall timetables can be summarized",
        ));
    }
    let arguments =
        BuiltinArguments::from_borrowed(std::slice::from_ref(gathered.value()), runtime)?;
    tabular::evaluate(runtime, &arguments, true).await
}

fn statistic_lines(name: &str, value: &Value) -> BuiltinResult<Vec<String>> {
    if name == categorical::DISPLAY_COUNTS && matches!(value, Value::Cell(_)) {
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
) -> BuiltinResult<Vec<SummaryField>> {
    let kind = Kind::of(value)?;
    let display = crate::output_count::current_output_count_in(runtime) == Some(0);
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
    let mut fields: Vec<SummaryField> = vec![
        (
            "Size".into(),
            RootedValue::in_optional_context(size, runtime)?,
        ),
        (
            "Type".into(),
            RootedValue::in_optional_context(Value::CharArray(CharArray::new_row(class)), runtime)?,
        ),
    ];
    if kind == Kind::Datetime {
        fields.push(("TimeZone".into(), datetime::time_zone(runtime, value)?));
    }
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    for &statistic in &options.statistics {
        if let Some(budget) = &mut budget {
            budget
                .checkpoint(1)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
        }
        workspace(runtime)?;
        match (statistic, kind) {
            (Statistic::Counts, Kind::Categorical { .. }) => {
                fields.extend(categorical::counts(runtime, value, &options.axis, display).await?);
            }
            (Statistic::Counts, Kind::Enumeration) => {
                fields.extend(enumeration::counts(runtime, value, &options.axis, display).await?);
            }
            (Statistic::Counts, _) => {
                fields.extend(counting::logical(runtime, value, &options.axis).await?);
            }
            (Statistic::Custom(index), _) => {
                let (name, handle) = &options.custom[index];
                if let Some(result) = custom_statistic(runtime, value, shape, handle).await? {
                    fields.push((name.clone().into(), result));
                }
            }
            (statistic, _) => fields.push((
                options.field_name(statistic),
                reduction(runtime, value, options, statistic).await?,
            )),
        }
    }
    workspace(runtime)?;
    Ok(fields)
}

#[cfg(test)]
mod tests;
