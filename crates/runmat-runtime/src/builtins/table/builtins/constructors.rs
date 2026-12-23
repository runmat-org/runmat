use super::*;
mod file_datastore;
#[cfg(feature = "plot-core")]
#[path = "constructors/live_table.rs"]
mod live_table;
#[cfg(feature = "plot-core")]
pub(crate) use live_table::live_table_columns;
#[cfg(feature = "plot-core")]
pub(crate) use live_table::project as project_live_table_data;
pub(super) mod allocation;
pub(super) mod basic;
#[cfg(any(test, target_arch = "wasm32"))]
pub(crate) use basic::*;
use runmat_builtins::BuiltinExtensionDescriptor;
#[cfg(test)]
pub(crate) use runmat_builtins::{
    ARRAY_DATASTORE_EXTENSIONS, ARRAY_DATASTORE_INTEGER_CAPABILITIES,
    PARQUET_DATASTORE_INTEGER_CAPABILITIES, ROWFILTER_INTEGER_AUDIT, TIMERANGE_DESCRIPTOR,
    TIMERANGE_EXTENSIONS, TIMERANGE_INTEGER_CAPABILITIES, UITABLE_EXTENSIONS,
    UITABLE_INTEGER_CAPABILITIES, VARTYPE_INTEGER_AUDIT,
};
pub(crate) use runmat_builtins::{
    ARRAY_DATASTORE_GPU_INPUT_EXTENSION, TIMERANGE_EXPLICIT_GPU_EXTENSION,
    TIMERANGE_NUMERIC_BOUNDS_EXTENSION, UITABLE_EXPLICIT_GPU_EXTENSION,
};
#[cfg(test)]
pub(crate) use runmat_builtins::{
    CATEGORICAL_GPU_INPUT_EXTENSION, DICTIONARY_EXTENSIONS, DICTIONARY_GPU_INPUT_EXTENSION,
    DICTIONARY_INTEGER_CAPABILITIES,
};
use runmat_macros::runtime_builtin;
use runmat_value::NumericDType;

const ARRAY_DATASTORE_BUILTIN_NAME: &str = "arrayDatastore";

fn preallocated_table(
    variables: Vec<Value>,
    options: TableConstructorOptions,
) -> BuiltinResult<Value> {
    let (names, columns, row_names, height) =
        preallocated_table_columns(variables, options, "table")?;
    table_from_columns_with_class_and_height(TABLE_CLASS, names, columns, row_names, Some(height))
}

pub(in crate::builtins::table) type PreallocatedTableColumns =
    (Vec<String>, Vec<Value>, Option<Vec<String>>, usize);

pub(in crate::builtins::table) fn preallocated_table_columns(
    variables: Vec<Value>,
    options: TableConstructorOptions,
    context: &str,
) -> BuiltinResult<PreallocatedTableColumns> {
    if !variables.is_empty() {
        return Err(invalid_argument(format!(
            "{context}: Size/VariableTypes preallocation cannot be combined with data variables"
        )));
    }
    let size = options
        .size
        .as_ref()
        .ok_or_else(|| invalid_argument(format!("{context}: preallocation requires Size")))?;
    let variable_types = options.variable_types.as_ref().ok_or_else(|| {
        invalid_argument(format!("{context}: preallocation requires VariableTypes"))
    })?;
    let [rows, width] = table_preallocation_size(size)?;
    if variable_types.len() != width {
        return Err(invalid_argument(format!(
            "{context}: VariableTypes has {} entries but Size requests {width} variables",
            variable_types.len()
        )));
    }
    let mut columns = Vec::with_capacity(width);
    for type_name in variable_types {
        columns.push(preallocate_column(type_name, rows, context)?);
    }
    let names = options
        .variable_names
        .unwrap_or_else(|| generated_variable_names(width));
    Ok((names, columns, options.row_names, rows))
}

fn preallocate_column(type_name: &str, rows: usize, context: &str) -> BuiltinResult<Value> {
    use crate::builtins::{datetime, duration};
    use runmat_value::{NumericStorage, StringElement, StructArray};
    fn repeat<T: Clone>(value: T, n: usize) -> BuiltinResult<Vec<T>> {
        let mut result = Vec::new();
        result
            .try_reserve_exact(n)
            .map_err(|_| invalid_variable("column exceeds available memory"))?;
        result.resize(n, value);
        Ok(result)
    }
    let shape = vec![rows, 1];
    let numbers = |fill| Tensor::new(repeat(fill, rows)?, vec![rows, 1]).map_err(invalid_variable);
    let nat =
        || datetime::datetime_object_from_serial_tensor(None, numbers(f64::NAN)?, "dd-MMM-yyyy");
    use runmat_builtins::PreallocatedColumn as C;
    let kind = C::parse(type_name).ok_or_else(|| {
        invalid_argument(format!(
            "{context}: unsupported variable type '{type_name}'"
        ))
    })?;
    match kind {
        C::Numeric(class) => {
            crate::builtins::common::tensor::zeros_with_dtype(&shape, NumericDType::from(class))
                .map(Value::Tensor)
                .map_err(invalid_variable)
        }
        C::DoubleNaN => numbers(f64::NAN).map(Value::Tensor),
        C::SingleNaN => {
            Tensor::from_numeric_storage(NumericStorage::F32(repeat(f32::NAN, rows)?), shape)
                .map(Value::Tensor)
                .map_err(invalid_variable)
        }
        C::Logical => LogicalArray::new(repeat(0, rows)?, shape)
            .map(Value::LogicalArray)
            .map_err(invalid_variable),
        C::Text | C::Categorical => {
            let missing = Value::StringArray(
                StringArray::from_elements_unbounded(repeat(StringElement::Missing, rows)?, shape)
                    .map_err(invalid_variable)?,
            );
            if kind == C::Categorical {
                categorical_from_args(crate::call::FunctionArgumentView::from_slice(&[missing]))
            } else {
                Ok(missing)
            }
        }
        C::DateTime => nat(),
        C::Duration => duration::duration_object_from_days_tensor(None, numbers(0.)?, "hh:mm:ss"),
        C::CalendarDuration => {
            datetime::calendar_duration_object_from_tensors(None, numbers(0.)?, numbers(0.)?)
        }
        C::CellStr | C::Cell => {
            let empty = if kind == C::Cell {
                Value::Tensor(Tensor::new(vec![], vec![0, 0]).map_err(invalid_variable)?)
            } else {
                crate::builtins::table::object::empty_character_vector(None)?
            };
            CellArray::new(repeat(empty, rows)?, rows, 1)
                .map(Value::Cell)
                .map_err(invalid_variable)
        }
        C::Struct => StructArray::normalize(
            vec![],
            repeat(
                runmat_value::UnboundedStructValueBuilder::with_capacity(0).finish(),
                rows,
            )?,
            shape,
        )
        .map_err(invalid_variable),
        C::Table => empty_table_with_rows(rows),
        C::Timetable => {
            let mut value = table_from_columns_with_class_and_height(
                TIMETABLE_CLASS,
                vec![],
                vec![],
                None,
                Some(rows),
            )?;
            if let Value::Object(obj) = &mut value {
                set_timetable_row_times(None, obj, Some(nat()?), None)?;
            }
            Ok(value)
        }
    }
}

fn table_preallocation_size(value: &Value) -> BuiltinResult<[usize; 2]> {
    let Value::Tensor(tensor) = value else {
        return Err(invalid_argument(
            "table: Size must be a two-element numeric vector",
        ));
    };
    if tensor.len() != 2 || (tensor.rows() != 1 && tensor.cols() != 1) {
        return Err(invalid_argument(
            "table: Size must be a two-element numeric vector",
        ));
    }
    let mut size = [0usize; 2];
    for (index, output) in size.iter_mut().enumerate() {
        let scalar = tensor
            .numeric_value_at(index)
            .ok_or_else(|| invalid_argument("table: Size contains a missing value"))?;
        *output = match scalar {
            runmat_value::NumericScalar::F64(value) => table_size_float(value)?,
            runmat_value::NumericScalar::F32(value) => table_size_float(f64::from(value))?,
            integer => integer
                .into_int_value()
                .and_then(|value| value.try_to_usize())
                .ok_or_else(|| {
                    invalid_argument("table: Size values must be nonnegative platform integers")
                })?,
        };
    }
    Ok(size)
}

fn table_size_float(value: f64) -> BuiltinResult<usize> {
    if !value.is_finite() || value < 0.0 || value.fract() != 0.0 || value >= usize::MAX as f64 {
        return Err(invalid_argument(
            "table: Size values must be nonnegative platform integers",
        ));
    }
    Ok(value as usize)
}

#[runtime_builtin(
    name = "withtol",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn withtol_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    times: Value,
    tolerance: Value,
) -> BuiltinResult<Value> {
    ensure_table_class_registered();
    let times = match times {
        Value::Cell(_) | Value::CharArray(_) | Value::String(_) | Value::StringArray(_) => {
            super::datastores::call(runtime.as_ref(), "datetime", &[times]).await?
        }
        Value::Object(ref o)
            if o.is_class(runmat_types::standard::DATETIME)
                || o.is_class(runmat_types::standard::DURATION) =>
        {
            times
        }
        _ => {
            return Err(invalid_argument(
                "withtol: expected datetime or duration values or date text",
            ))
        }
    };
    super::super::object::tolerance_days(&tolerance)?;
    construct_descriptor_object(
        runtime.as_ref(),
        WITHTOL_CLASS,
        &[("Times", times), ("Tolerance", tolerance)],
    )
}

#[runtime_builtin(
    name = "timerange",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn timerange_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    ensure_table_class_registered();
    if !(2..=3).contains(&args.len()) {
        return Err(invalid_argument(
            "timerange: expected start, end, and optional inclusivity",
        ));
    }
    if args.iter().take(2).any(timerange_argument_is_numeric) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &TIMERANGE_NUMERIC_BOUNDS_EXTENSION,
            "timerange",
        )?;
    }
    if args
        .iter()
        .any(crate::builtins::common::validation::value_contains_explicit_gpu)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &TIMERANGE_EXPLICIT_GPU_EXTENSION,
            "timerange",
        )?;
    }
    let gathered = gather_retained_values(&args, runtime.as_ref()).await?;
    let last = gathered.len() - 1;
    if let Ok(label) = scalar_text(&gathered[last], "timerange unit") {
        let label = label.trim().to_ascii_lowercase();
        let unit = label.strip_suffix('s').unwrap_or(&label);
        if runmat_builtins::DateShiftUnit::parse_text(unit).is_some() {
            let mut fields = Vec::new();
            for (name, index, next) in [("Start", 0, false), ("End", last - 1, true)] {
                let bound = &gathered[index];
                if scalar_text(bound, "timerange bound")
                    .is_ok_and(|text| text.eq_ignore_ascii_case(if next { "inf" } else { "-inf" }))
                {
                    fields.push((
                        name,
                        Value::Num(if next {
                            f64::INFINITY
                        } else {
                            f64::NEG_INFINITY
                        }),
                    ));
                    continue;
                }
                let shifted = crate::builtins::datetime::period_boundary(
                    runtime.clone(),
                    bound.clone(),
                    unit,
                    next,
                )
                .await?;
                fields.push((name, shifted));
            }
            fields.push(("Inclusivity", Value::from("openright")));
            return construct_descriptor_object(runtime.as_ref(), TIMERANGE_CLASS, &fields);
        }
    }
    let inclusivity = gathered
        .get(2)
        .map(|value| scalar_text(value, "timerange inclusivity"))
        .transpose()?
        .unwrap_or_else(|| "openright".to_string());
    if !["openright", "openleft", "open", "closed"]
        .iter()
        .any(|candidate| candidate.eq_ignore_ascii_case(inclusivity.trim()))
    {
        return Err(invalid_argument(format!(
            "timerange: unsupported inclusivity '{inclusivity}'"
        )));
    }
    let fields = [
        ("Start", gathered[0].clone()),
        ("End", gathered[1].clone()),
        (
            "Inclusivity",
            Value::string(inclusivity.trim().to_ascii_lowercase()),
        ),
    ];
    construct_descriptor_object(runtime.as_ref(), TIMERANGE_CLASS, &fields)
}

fn timerange_argument_is_numeric(value: &Value) -> bool {
    matches!(
        value,
        Value::Num(_) | Value::Int(_) | Value::Tensor(_) | Value::GpuTensor(_)
    )
}

#[runtime_builtin(
    name = "vartype",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn vartype_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<Value> {
    ensure_table_class_registered();
    if crate::builtins::common::validation::value_has_native_integer_class(&value)
        || matches!(value, Value::GpuTensor(_))
    {
        return Err(invalid_argument(
            "vartype: type must be a host string scalar or character vector",
        ));
    }
    let value = gather_if_needed_async(&value)
        .await
        .map_err(map_control_flow)?;
    let kind = scalar_text(&value, "vartype type")?;
    let fields = [("Type", Value::string(kind))];
    construct_descriptor_object(runtime.as_ref(), VARTYPE_CLASS, &fields)
}

#[runtime_builtin(
    name = "rowfilter",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn rowfilter_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    ensure_table_class_registered();
    if args.len() > 2 {
        return Err(invalid_argument(
            "rowfilter: expected at most a source and optional predicate",
        ));
    }
    if args.iter().any(|value| {
        crate::builtins::common::validation::value_has_native_integer_class(value)
            || matches!(value, Value::GpuTensor(_))
    }) {
        return Err(invalid_argument(
            "rowfilter: typed numeric arrays are not valid rowfilter constructor inputs",
        ));
    }
    let args = gather_retained_values(&args, runtime.as_ref()).await?;
    if args.len() == 1 {
        return super::row_filter::variables(runtime.as_ref(), &args[0]).await;
    }
    let fields = [
        (
            "Variables",
            args.first()
                .cloned()
                .unwrap_or_else(|| Value::Cell(CellArray::new(Vec::new(), 0, 0).unwrap())),
        ),
        (
            "Predicate",
            args.get(1)
                .cloned()
                .unwrap_or_else(|| Value::string(String::new())),
        ),
    ];
    construct_descriptor_object(runtime.as_ref(), ROWFILTER_CLASS, &fields)
}

#[runtime_builtin(
    name = "arrayDatastore",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn array_datastore_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    ensure_table_class_registered();
    if args
        .iter()
        .any(|value| matches!(value, Value::GpuTensor(_)))
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &ARRAY_DATASTORE_GPU_INPUT_EXTENSION,
            ARRAY_DATASTORE_BUILTIN_NAME,
        )?;
    }
    let args = gather_retained_values(&args, runtime.as_ref()).await?;
    let Some(data) = args.first().cloned() else {
        return Err(invalid_argument(
            "arrayDatastore: input array A is required",
        ));
    };
    let Some(names) = runmat_builtins::ARRAY_DATASTORE_DESCRIPTOR.option_names(1, args.len())
    else {
        return Err(invalid_argument(
            "arrayDatastore: name-value options must be provided in pairs",
        ));
    };
    let mut read_size = 1usize;
    let mut iteration_dimension = 1usize;
    let mut output_type = "cell".to_string();
    for index in names {
        let name = scalar_text(&args[index], "arrayDatastore option")?;
        let value = &args[index + 1];
        if name.eq_ignore_ascii_case("ReadSize") {
            read_size = array_datastore_positive_double_integer(value, "ReadSize")?;
        } else if name.eq_ignore_ascii_case("IterationDimension") {
            iteration_dimension =
                array_datastore_positive_double_integer(value, "IterationDimension")?;
        } else if name.eq_ignore_ascii_case("OutputType") {
            output_type = scalar_text(value, "arrayDatastore OutputType")?.to_ascii_lowercase();
            if output_type != "cell" && output_type != "same" {
                return Err(invalid_argument(
                    "arrayDatastore: OutputType must be 'cell' or 'same'",
                ));
            }
        } else {
            return Err(invalid_argument(format!(
                "arrayDatastore: unsupported option '{name}'"
            )));
        }
    }
    if output_type == "same" && iteration_dimension != 1 {
        return Err(invalid_argument(
            "arrayDatastore: IterationDimension must be 1 when OutputType is 'same'",
        ));
    }
    let fields = [
        ("Data", data),
        ("ReadSize", Value::Num(read_size as f64)),
        ("IterationDimension", Value::Num(iteration_dimension as f64)),
        ("OutputType", Value::string(output_type)),
    ];
    construct_descriptor_object(runtime.as_ref(), ARRAY_DATASTORE_CLASS, &fields)
}

pub(super) fn array_datastore_positive_double_integer(
    value: &Value,
    property: &str,
) -> BuiltinResult<usize> {
    let value = match value {
        Value::Num(value) => *value,
        Value::Tensor(tensor)
            if tensor.len() == 1 && tensor.numeric_dtype() == NumericDType::F64 =>
        {
            crate::builtins::common::tensor::tensor_value_f64(tensor, 0)
        }
        _ => {
            return Err(invalid_argument(format!(
                "arrayDatastore: {property} must be a positive double integer"
            )))
        }
    };
    if !value.is_finite() || value <= 0.0 || value.fract() != 0.0 || value >= usize::MAX as f64 {
        return Err(invalid_argument(format!(
            "arrayDatastore: {property} must be a positive double integer"
        )));
    }
    Ok(value as usize)
}

#[runtime_builtin(
    name = "tabularTextDatastore",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn tabular_text_datastore_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    text_source(
        runtime.as_ref(),
        args,
        &runmat_builtins::TEXT_DATASTORE_DESCRIPTOR,
    )
    .await
}
#[runtime_builtin(
    name = "datastore",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn datastore_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    text_source(
        runtime.as_ref(),
        args,
        &runmat_builtins::DATASTORE_DESCRIPTOR,
    )
    .await
}

async fn text_source(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
    descriptor: &runmat_builtins::BuiltinDescriptor,
) -> BuiltinResult<Value> {
    ensure_table_class_registered();
    let Some(names) = descriptor.option_names(1, args.len()) else {
        return Err(invalid_argument(
            "datastore: supply a file location followed by name-value pairs",
        ));
    };
    let args = gather_retained_values(&args, runtime).await?;
    let paths = string_list(&args[0])?;
    if paths.is_empty()
        || paths
            .iter()
            .any(|p| p.trim().is_empty() || p.contains('\0'))
    {
        return Err(invalid_argument(
            "datastore: expected nonempty text locations",
        ));
    }
    let mut size = Value::Num(20000.0);
    let mut recursive = false;
    for i in names {
        let key = scalar_text(&args[i], "datastore option")?;
        let value = &args[i + 1];
        if key.eq_ignore_ascii_case("ReadSize") {
            size = if scalar_text(value, "ReadSize").is_ok_and(|s| s.eq_ignore_ascii_case("file")) {
                Value::from("file")
            } else {
                Value::Num(
                    array_datastore_positive_double_integer(value, "ReadSize").map_err(|_| {
                        invalid_argument(
                            "datastore: ReadSize must be a positive double integer or 'file'",
                        )
                    })? as f64,
                )
            };
        } else if key.eq_ignore_ascii_case("IncludeSubfolders") {
            recursive = match value {
                Value::Bool(value) => *value,
                Value::Num(value) if *value == 0.0 || *value == 1.0 => *value == 1.0,
                _ => {
                    return Err(invalid_argument(
                        "datastore: IncludeSubfolders must be true or false",
                    ))
                }
            };
        } else {
            return Err(invalid_argument(format!(
                "datastore: unsupported option '{key}'"
            )));
        }
    }
    construct_descriptor_object(
        runtime,
        runmat_builtins::TEXT_DATASTORE_CLASS,
        &[
            ("Files", args[0].clone()),
            ("ReadSize", size),
            ("IncludeSubfolders", Value::Bool(recursive)),
        ],
    )
}

#[runtime_builtin(
    name = "fileDatastore",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn file_datastore_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::FILE_DATASTORE_DESCRIPTOR,
        &runmat_builtins::TABLE_ERROR_INVALID_ARGUMENT,
        "fileDatastore",
    )?;
    ensure_table_class_registered();
    file_datastore::construct(runtime.as_ref(), args).await
}

#[runtime_builtin(
    name = "parquetDatastore",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn parquet_datastore_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    use runmat_builtins::{
        ParquetDatastoreControl, PARQUET_DATASTORE_DESCRIPTOR, PARQUET_DATASTORE_TOO_MANY_OUTPUTS,
    };

    crate::output_count::validate_bounded_outputs_in(
        &PARQUET_DATASTORE_DESCRIPTOR,
        &PARQUET_DATASTORE_TOO_MANY_OUTPUTS,
        "parquetDatastore",
        runtime.as_ref(),
    )?;
    ensure_table_class_registered();
    if args
        .iter()
        .any(crate::builtins::common::validation::value_contains_native_integer_class)
    {
        return Err(invalid_argument(
            "parquetDatastore: typed-integer constructor arguments are not supported",
        ));
    }
    let location = args
        .first()
        .ok_or_else(|| invalid_argument("parquetDatastore: files location is required"))?;
    super::tall::input::validate_parquet_constructor_location(location)?;
    let args = gather_retained_values(&args, runtime.as_ref()).await?;
    let Some(files) = args.first().cloned() else {
        return Err(invalid_argument(
            "parquetDatastore: files location is required",
        ));
    };
    let Some(names) = runmat_builtins::PARQUET_DATASTORE_DESCRIPTOR.option_names(1, args.len())
    else {
        return Err(invalid_argument(
            "parquetDatastore: name-value options must be provided in pairs",
        ));
    };
    let mut read_size = Value::from("rowgroup");
    let mut block_size = Value::Num(128_000_000.0);
    let mut projection = super::super::import::DatastoreProjectionOptions::default();
    for idx in names {
        let name = scalar_text(&args[idx], "parquetDatastore option")?;
        let value = args[idx + 1].clone();
        let control = ParquetDatastoreControl::parse(&name).ok_or_else(|| {
            invalid_argument(format!("parquetDatastore: unsupported option '{name}'"))
        })?;
        if control == ParquetDatastoreControl::ReadSize {
            read_size = match &value {
                Value::String(runmat_value::StringElement::Text(text))
                    if text.eq_ignore_ascii_case("file")
                        || text.eq_ignore_ascii_case("rowgroup") =>
                {
                    value
                }
                Value::CharArray(_) | Value::StringArray(_) => {
                    let text = scalar_text(&value, "ReadSize")?;
                    if !text.eq_ignore_ascii_case("file") && !text.eq_ignore_ascii_case("rowgroup")
                    {
                        return Err(invalid_argument("parquetDatastore: ReadSize must be 'file', 'rowgroup', or a positive double integer"));
                    }
                    Value::string(text)
                }
                _ => {
                    Value::Num(array_datastore_positive_double_integer(&value, "ReadSize")? as f64)
                }
            };
        } else if control == ParquetDatastoreControl::BlockSize {
            block_size =
                Value::Num(array_datastore_positive_double_integer(&value, "BlockSize")? as f64);
        } else {
            projection.set(control, &value)?;
        }
    }
    use crate::context::host_allocation::{host_allocation_runtime_error, CapturedHostAllocation};
    use crate::execution::{
        object::{construct_object_from_fields_with_native, ObjectNativeInitialization},
        RootedValue,
    };
    let session = runtime
        .as_ref()
        .map(|runtime| {
            let allocation = CapturedHostAllocation::capture(runtime).map_err(|source| {
                host_allocation_runtime_error(
                    Some(runtime),
                    "RunMat:parquetDatastore:HostAllocation",
                    "parquetDatastore: cursor allocation authority is unavailable",
                    source,
                )
            })?;
            // Metadata remains constructible in a finite session. Its cursor
            // cannot later adopt the unrestricted Arrow decoder by rebinding.
            Ok::<_, crate::RuntimeError>(
                (!allocation.is_managed()).then(|| runtime.session_lease()),
            )
        })
        .transpose()?
        .flatten();
    let projection = projection.properties()?;
    let cursor = runmat_value::ParquetDatastoreCursor::new(session);
    let (files, cursor) = match super::tall::prepare_parquet_input(runtime.as_ref(), &files)? {
        Some(prepared) => {
            if projection
                .iter()
                .any(|(name, _)| matches!(*name, "FileExtensions" | "IncludeSubfolders"))
            {
                return Err(crate::build_runtime_error(
                    "parquetDatastore: a fresh FileSet already supplies the exact file list",
                )
                .with_builtin("parquetDatastore")
                .with_identifier("RunMat:parquetDatastore:FileSetLocationOptionsUnavailable")
                .build());
            }
            prepared
        }
        None => (files, cursor),
    };
    let mut fields = vec![
        ("Files", files),
        ("ReadSize", read_size),
        ("BlockSize", block_size),
    ];
    fields.extend(projection);
    let descriptor = construct_object_from_fields_with_native(
        runtime.as_ref(),
        PARQUET_DATASTORE_CLASS.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
        Some(ObjectNativeInitialization::ParquetDatastoreCursor(cursor)),
    )?;
    let target = runmat_gc::gc_allocate_rooted(descriptor.value().clone()).map_err(|source| {
        crate::runtime_error::semantic_error_with_source(
            "RunMat:parquetDatastore:Allocation",
            "parquetDatastore: could not allocate the datastore receiver",
            source,
        )
    })?;
    let handle = RootedValue::in_optional_context(
        Value::HandleObject(runmat_value::HandleRef {
            class_name: PARQUET_DATASTORE_CLASS.owned().into(),
            target: target.handle(),
            valid: true,
        }),
        runtime.as_ref(),
    )?;
    Ok(handle.into_value_and_lease().0)
}

fn construct_descriptor_object(
    runtime: Option<&crate::context::RuntimeContext>,
    class_name: runmat_types::StaticClassIdentity,
    fields: &[(&str, Value)],
) -> BuiltinResult<Value> {
    use crate::execution::object::{
        construct_object_from_fields_with_native, ObjectNativeInitialization,
    };
    let native = if class_name == ARRAY_DATASTORE_CLASS
        || class_name == FILE_DATASTORE_CLASS
        || class_name == runmat_builtins::TEXT_DATASTORE_CLASS
    {
        runtime.map(|rt| {
            ObjectNativeInitialization::ObservationCursor(runmat_value::ObservationCursor::new(
                Some(rt.session_lease()),
            ))
        })
    } else {
        None
    };
    let output = construct_object_from_fields_with_native(
        runtime,
        class_name.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
        native,
    )?;
    Ok(output.into_value_and_lease().0)
}

#[runtime_builtin(
    name = "uitable",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn uitable_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    ensure_table_class_registered();
    #[cfg(feature = "plot-core")]
    if let Some(table) = live_table::try_create(runtime.as_ref(), args.view()).await? {
        return Ok(table);
    }
    if args
        .iter()
        .any(crate::builtins::common::validation::value_contains_explicit_gpu)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &UITABLE_EXPLICIT_GPU_EXTENSION,
            "uitable",
        )?;
    }
    let args = gather_retained_values(&args, runtime.as_ref()).await?;
    let data = parse_named_option(args.view(), "Data")
        .cloned()
        .or_else(|| args.first().cloned())
        .unwrap_or_else(|| Value::Cell(CellArray::new(Vec::new(), 0, 0).unwrap()));
    let fields = [
        ("Data", data),
        (
            "ColumnName",
            Value::StringArray(StringArray::new(Vec::new(), vec![0, 1]).unwrap()),
        ),
        (
            "RowName",
            Value::StringArray(StringArray::new(Vec::new(), vec![0, 1]).unwrap()),
        ),
    ];
    crate::execution::object::construct_object_from_borrowed_fields(
        runtime.as_ref(),
        UITABLE_CLASS.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
    )
}
