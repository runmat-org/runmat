//! `trainingProgressMonitor`: metric and information tracking for custom
//! training loops, drawn as a "Training Progress" figure through the plotting
//! builtins (R2026a, deep.TrainingProgressMonitor).

use std::collections::HashMap;

use runmat_builtins::TRAINING_PROGRESS_MONITOR_CLASS;
use runmat_macros::runtime_builtin;
use runmat_types::MemberAccess;
use runmat_value::{HandleRef, ObjectInstance, StringArray, StructValue, Tensor, Value};

use crate::{
    builtins::deep_learning::{arguments::DeepLearningObjectEdit, scalar_text},
    context::RuntimeContext,
    execution::RootedValue,
    BuiltinResult, RuntimeError,
};

const FUNCTION: &str = "trainingProgressMonitor";
const FIGURE: &str = "_Figure";
const GROUPS: &str = "_Groups";
const SCALES: &str = "_Scales";
const INTERNAL: &[&str] = &[FIGURE, GROUPS, SCALES];
/// Settable with `monitor.Name = value` and in the constructor.
const SETTABLE: &[&str] = &["Metrics", "Info", "Visible", "Progress", "Status", "XLabel"];
const READ_ONLY: &[&str] = &["Stop", "MetricData", "InfoData"];
/// The `set.Name` method of each settable property: dot assignment validates
/// the value, refreshes MetricData/InfoData and redraws the window.
const SETTERS: &[(&str, &str)] = &[
    ("Metrics", "__trainingProgressMonitor_set_Metrics"),
    ("Info", "__trainingProgressMonitor_set_Info"),
    ("Visible", "__trainingProgressMonitor_set_Visible"),
    ("Progress", "__trainingProgressMonitor_set_Progress"),
    ("Status", "__trainingProgressMonitor_set_Status"),
    ("XLabel", "__trainingProgressMonitor_set_XLabel"),
];
/// Callback of the window's Stop button.
const STOP_CALLBACK: &str = "__trainingProgressMonitor_stop";
const METHODS: &[(&str, &str)] = &[
    ("recordMetrics", "recordMetrics"),
    ("updateInfo", "updateInfo"),
    ("groupSubPlot", "groupSubPlot"),
    ("yscale", "__trainingProgressMonitor_yscale"),
    ("exportPlotAsImage", "exportPlotAsImage"),
];

fn fail(function: &'static str, message: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("{function}: {message}"))
        .with_builtin(function)
        .with_identifier("RunMat:trainingProgressMonitor:InvalidInput")
        .build()
}

fn register_class() {
    crate::class_registry::ClassRegistration::new(TRAINING_PROGRESS_MONITOR_CLASS).ensure(|| {
        let mut properties = HashMap::new();
        for &name in SETTABLE.iter().chain(READ_ONLY).chain(INTERNAL) {
            let internal = INTERNAL.contains(&name);
            properties.insert(
                name.into(),
                crate::class_registry::RuntimeProperty {
                    display: None,
                    name: name.into(),
                    is_static: false,
                    is_constant: false,
                    // Dependent with a set method and no get method: reads
                    // return the stored value, writes run the setter.
                    is_dependent: SETTABLE.contains(&name),
                    get_access: if internal {
                        MemberAccess::Private
                    } else {
                        MemberAccess::Public
                    },
                    set_access: if SETTABLE.contains(&name) {
                        MemberAccess::Public
                    } else {
                        MemberAccess::Private
                    },
                    default_value: None,
                },
            );
        }
        let methods = METHODS
            .iter()
            .map(|&(name, function)| (name.to_string(), function))
            .chain(
                SETTERS
                    .iter()
                    .map(|&(name, function)| (crate::object_property_setter_name(name), function)),
            )
            .map(|(name, function)| {
                (
                    name.as_str().into(),
                    crate::class_registry::RuntimeMethod {
                        display: None,
                        name: name.as_str().into(),
                        is_static: false,
                        is_abstract: false,
                        is_sealed: false,
                        access: MemberAccess::Public,
                        function_name: function.into(),
                        implicit_class_argument: None,
                        role: runmat_types::ClassMethodRole::Ordinary,
                    },
                )
            })
            .collect();
        crate::class_registry::register_builtin_class(
            TRAINING_PROGRESS_MONITOR_CLASS,
            crate::class_registry::RuntimeClass {
                display: None,
                name: TRAINING_PROGRESS_MONITOR_CLASS.owned(),
                parent: Some(runmat_types::standard::HANDLE.owned()),
                properties,
                methods,
                events: Default::default(),
            },
        );
    });
}

fn handle<'a>(monitor: &'a Value, function: &'static str) -> BuiltinResult<&'a HandleRef> {
    match monitor {
        Value::HandleObject(monitor)
            if monitor.class_name == TRAINING_PROGRESS_MONITOR_CLASS
                && crate::is_handle_valid(monitor) =>
        {
            Ok(monitor)
        }
        _ => Err(fail(function, "expected a valid trainingProgressMonitor")),
    }
}

fn snapshot(monitor: &HandleRef, function: &'static str) -> BuiltinResult<ObjectInstance> {
    runmat_gc::gc_with_value(&monitor.target, |value| match value {
        Value::Object(object) if object.class_name().is(TRAINING_PROGRESS_MONITOR_CLASS) => {
            Ok(object.clone())
        }
        _ => Err(fail(function, "monitor storage is invalid")),
    })
    .map_err(|error| fail(function, error))?
}

fn publish(
    monitor: &HandleRef,
    object: ObjectInstance,
    function: &'static str,
) -> BuiltinResult<()> {
    runmat_gc::gc_with_value_mut(&monitor.target, |target| *target = Value::Object(object))
        .map_err(|error| fail(function, error))
}

/// Metric and Info names: char, string, string array or cell array of
/// character vectors. Each name starts with a letter and has only letters,
/// digits and underscores.
fn names(value: &Value, function: &'static str, label: &str) -> BuiltinResult<Vec<String>> {
    let list = match value {
        Value::StringArray(array) => texts(array),
        Value::Cell(cell) => cell
            .data()
            .iter()
            .map(|value| scalar_text(value, function))
            .collect::<BuiltinResult<_>>()?,
        other => {
            let text = scalar_text(other, function)?;
            if text.is_empty() {
                Vec::new()
            } else {
                vec![text]
            }
        }
    };
    for name in &list {
        let mut chars = name.chars();
        let valid = chars.next().is_some_and(|c| c.is_ascii_alphabetic())
            && chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
        if !valid {
            return Err(fail(
                function,
                format!("{label} name '{name}' must start with a letter and contain only letters, digits and underscores"),
            ));
        }
    }
    Ok(list)
}

fn declared(
    object: &ObjectInstance,
    property: &str,
    function: &'static str,
) -> BuiltinResult<Vec<String>> {
    match object.property(property) {
        Some(value) => names(value, function, property),
        None => Ok(Vec::new()),
    }
}

fn structure(object: &ObjectInstance, property: &str) -> StructValue {
    match object.property(property) {
        Some(Value::Struct(value)) => value.clone(),
        _ => StructValue::new(),
    }
}

fn texts(array: &StringArray) -> Vec<String> {
    array
        .data()
        .iter()
        .map(|element| element.as_str().unwrap_or_default().to_string())
        .collect()
}

/// The structure with field `name` set to `value`, keeping field order.
fn with_field(data: StructValue, name: &str, value: Value) -> StructValue {
    let mut value = Some(value);
    let mut fields: Vec<(String, Value)> = data
        .into_fields_unbounded()
        .map(|(field, current)| {
            if field == name {
                (field, value.take().expect("one field per name"))
            } else {
                (field, current)
            }
        })
        .collect();
    if let Some(value) = value {
        fields.push((name.to_string(), value));
    }
    StructValue::from_fields_unbounded(fields)
}

fn empty_string() -> Value {
    Value::String(String::new().into())
}

fn scalar(value: &Value, function: &'static str, label: &str) -> BuiltinResult<f64> {
    let value = match value {
        Value::Object(object)
            if object
                .class_name()
                .is(crate::builtins::deep_learning::DLARRAY_CLASS) =>
        {
            object.properties().get("Data").unwrap_or(value)
        }
        other => other,
    };
    match value {
        Value::Num(n) => Ok(*n),
        Value::Int(i) => Ok(i.to_f64()),
        Value::Bool(b) => Ok(f64::from(u8::from(*b))),
        Value::Tensor(t) if t.len() == 1 => {
            Ok(crate::builtins::common::tensor::tensor_value_f64(t, 0))
        }
        _ => Err(fail(function, format!("{label} must be a numeric scalar"))),
    }
}

fn set_property(
    object: &mut ObjectInstance,
    name: &str,
    value: Value,
    function: &'static str,
) -> BuiltinResult<()> {
    match name {
        "Metrics" | "Info" => {
            names(&value, function, name)?;
        }
        "Progress" => {
            let progress = scalar(&value, function, "Progress")?;
            if !(0.0..=100.0).contains(&progress) {
                return Err(fail(function, "Progress must be in the range [0, 100]"));
            }
        }
        "Visible" => {
            let on = match &value {
                Value::Bool(b) => *b,
                Value::Num(n) => *n != 0.0,
                other => match scalar_text(other, function)?.to_ascii_lowercase().as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(fail(function, "Visible must be 'on' or 'off'")),
                },
            };
            return object
                .replace_dl_property(
                    "Visible",
                    Value::String(if on { "on" } else { "off" }.into()),
                )
                .map(drop);
        }
        "Status" | "XLabel" => {
            scalar_text(&value, function)?;
        }
        _ => {
            return Err(fail(
                function,
                format!("'{name}' is not a settable trainingProgressMonitor property"),
            ))
        }
    }
    object.replace_dl_property(name, value).map(drop)
}

/// `monitor.Name = value`: validate, keep MetricData/InfoData in step with
/// Metrics/Info, and redraw the window.
async fn set_monitor_property(
    runtime: Option<RuntimeContext>,
    receiver: Value,
    name: &'static str,
    value: Value,
) -> BuiltinResult<Value> {
    let monitor = handle(&receiver, FUNCTION)?;
    let mut object = snapshot(monitor, FUNCTION)?;
    set_property(&mut object, name, value, FUNCTION)?;
    refresh_data_fields(&mut object, FUNCTION)?;
    let object = draw(object, monitor, runtime.as_ref(), FUNCTION).await?;
    publish(monitor, object, FUNCTION)?;
    Ok(receiver)
}

macro_rules! monitor_setter {
    ($function:ident, $builtin:literal, $property:literal) => {
        #[runtime_builtin(
                            name = $builtin,
                            context = true,
                            binding_variant = "default",
                            builtin_path = "crate::builtins::deep_learning::sequences"
                        )]
        pub(super) async fn $function(
            runtime: Option<RuntimeContext>,
            monitor: Value,
            value: Value,
        ) -> BuiltinResult<Value> {
            set_monitor_property(runtime, monitor, $property, value).await
        }
    };
}

monitor_setter!(
    set_metrics_builtin,
    "__trainingProgressMonitor_set_Metrics",
    "Metrics"
);
monitor_setter!(
    set_info_builtin,
    "__trainingProgressMonitor_set_Info",
    "Info"
);
monitor_setter!(
    set_visible_builtin,
    "__trainingProgressMonitor_set_Visible",
    "Visible"
);
monitor_setter!(
    set_progress_builtin,
    "__trainingProgressMonitor_set_Progress",
    "Progress"
);
monitor_setter!(
    set_status_builtin,
    "__trainingProgressMonitor_set_Status",
    "Status"
);
monitor_setter!(
    set_xlabel_builtin,
    "__trainingProgressMonitor_set_XLabel",
    "XLabel"
);

/// The Stop button's callback: the button's UserData holds the monitor, and
/// pressing it sets the read-only `Stop` property to true.
#[runtime_builtin(
    name = "__trainingProgressMonitor_stop",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::sequences"
)]
pub(super) async fn stop_callback_builtin(
    runtime: Option<RuntimeContext>,
    source: Value,
    _event: Value,
) -> BuiltinResult<Value> {
    const NAME: &str = "trainingProgressMonitor";
    let monitor = call(
        runtime.as_ref(),
        "get",
        vec![source, Value::String("UserData".into())],
    )
    .await?;
    let monitor = handle(&monitor, NAME)?;
    let mut object = snapshot(monitor, NAME)?;
    object.replace_dl_property("Stop", Value::Bool(true))?;
    let object = draw(object, monitor, runtime.as_ref(), NAME).await?;
    publish(monitor, object, NAME)?;
    Ok(Value::output_list(Vec::new()))
}

#[runtime_builtin(
    name = "trainingProgressMonitor",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::sequences"
)]
pub(super) async fn training_progress_monitor_builtin(
    runtime: Option<RuntimeContext>,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    if !rest.len().is_multiple_of(2) {
        return Err(fail(FUNCTION, "options must be name-value pairs"));
    }
    register_class();
    let mut object = ObjectInstance::new(TRAINING_PROGRESS_MONITOR_CLASS.owned());
    for (name, value) in [
        ("Metrics", empty_string()),
        ("Info", empty_string()),
        ("Stop", Value::Bool(false)),
        ("Visible", Value::String("on".into())),
        ("Progress", Value::Num(0.0)),
        ("XLabel", empty_string()),
        ("Status", empty_string()),
        ("MetricData", Value::Struct(StructValue::new())),
        ("InfoData", Value::Struct(StructValue::new())),
        (GROUPS, Value::Struct(StructValue::new())),
        (SCALES, Value::Struct(StructValue::new())),
    ] {
        object.replace_dl_property(name, value)?;
    }
    for pair in rest.view().chunks_exact(2) {
        let name = scalar_text(&pair[0], FUNCTION)?;
        let canonical = SETTABLE
            .iter()
            .find(|candidate| candidate.eq_ignore_ascii_case(&name))
            .ok_or_else(|| fail(FUNCTION, format!("unknown option '{name}'")))?;
        set_property(&mut object, canonical, pair[1].clone(), FUNCTION)?;
    }
    refresh_data_fields(&mut object, FUNCTION)?;
    let valid = Value::Bool(true);
    let fields = object
        .properties()
        .iter()
        .chain(std::iter::once((crate::HANDLE_VALID_FLAG_PROPERTY, &valid)));
    let constructed = crate::execution::object::construct_object_from_borrowed_fields(
        runtime.as_ref(),
        TRAINING_PROGRESS_MONITOR_CLASS.display_name(),
        fields,
    )?;
    let monitor = constructed.with_owned(|value| {
        let root = runmat_gc::gc_allocate_rooted(value).map_err(|error| fail(FUNCTION, error))?;
        RootedValue::in_optional_context(
            Value::HandleObject(HandleRef {
                class_name: TRAINING_PROGRESS_MONITOR_CLASS.into(),
                target: root.handle(),
                valid: true,
            }),
            runtime.as_ref(),
        )
    })?;
    // The window opens when the monitor is made, as in R2026a.
    if let Value::HandleObject(reference) = monitor.value() {
        let object = snapshot(reference, FUNCTION)?;
        let object = draw(object, reference, runtime.as_ref(), FUNCTION).await?;
        publish(reference, object, FUNCTION)?;
    }
    Ok(monitor)
}

/// MetricData has one field per Metrics name (a two-column [step value]
/// matrix) and InfoData one per Info name (a column), keeping recorded data.
fn refresh_data_fields(object: &mut ObjectInstance, function: &'static str) -> BuiltinResult<()> {
    for (property, data, empty) in [
        ("Metrics", "MetricData", Tensor::new(Vec::new(), vec![0, 2])),
        ("Info", "InfoData", Tensor::new(Vec::new(), vec![0, 1])),
    ] {
        let empty = empty.map_err(|error| fail(function, error))?;
        let current = structure(object, data);
        let fields = declared(object, property, function)?
            .into_iter()
            .map(|name| {
                let value = current
                    .fields
                    .get(&name)
                    .cloned()
                    .unwrap_or_else(|| Value::Tensor(empty.clone()));
                (name, value)
            })
            .collect::<Vec<_>>();
        object.replace_dl_property(
            data,
            Value::Struct(StructValue::from_fields_unbounded(fields)),
        )?;
    }
    Ok(())
}

fn pairs(
    rest: &crate::call::BuiltinArguments,
    function: &'static str,
) -> BuiltinResult<Vec<(String, Value)>> {
    if !rest.len().is_multiple_of(2) {
        return Err(fail(function, "values must be name-value pairs"));
    }
    rest.view()
        .chunks_exact(2)
        .map(|pair| Ok((scalar_text(&pair[0], function)?, pair[1].clone())))
        .collect()
}

#[runtime_builtin(
    name = "recordMetrics",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::sequences"
)]
pub(super) async fn record_metrics_builtin(
    runtime: Option<RuntimeContext>,
    monitor: Value,
    step: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const NAME: &str = "recordMetrics";
    let monitor = handle(&monitor, NAME)?;
    let mut object = snapshot(monitor, NAME)?;
    let step = scalar(&step, NAME, "step")?;
    refresh_data_fields(&mut object, NAME)?;
    let metrics = declared(&object, "Metrics", NAME)?;
    let mut data = structure(&object, "MetricData");
    for (name, value) in pairs(&rest, NAME)? {
        if !metrics.contains(&name) {
            return Err(fail(
                NAME,
                format!("'{name}' is not a metric of this monitor"),
            ));
        }
        let value = scalar(&value, NAME, &name)?;
        let mut rows: Vec<[f64; 2]> = match data.fields.get(&name) {
            Some(Value::Tensor(t)) if t.shape().len() == 2 && t.shape()[1] == 2 => {
                let n = t.shape()[0];
                (0..n)
                    .map(|i| {
                        [
                            crate::builtins::common::tensor::tensor_value_f64(t, i),
                            crate::builtins::common::tensor::tensor_value_f64(t, n + i),
                        ]
                    })
                    .collect()
            }
            _ => Vec::new(),
        };
        rows.push([step, value]);
        let n = rows.len();
        let column_major = rows
            .iter()
            .map(|row| row[0])
            .chain(rows.iter().map(|row| row[1]))
            .collect();
        let tensor = Tensor::new(column_major, vec![n, 2]).map_err(|error| fail(NAME, error))?;
        data = with_field(data, &name, Value::Tensor(tensor));
    }
    object.replace_dl_property("MetricData", Value::Struct(data))?;
    let object = draw(object, monitor, runtime.as_ref(), NAME).await?;
    publish(monitor, object, NAME)?;
    Ok(Value::output_list(Vec::new()))
}

#[runtime_builtin(
    name = "updateInfo",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::sequences"
)]
pub(super) async fn update_info_builtin(
    runtime: Option<RuntimeContext>,
    monitor: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const NAME: &str = "updateInfo";
    let monitor = handle(&monitor, NAME)?;
    let mut object = snapshot(monitor, NAME)?;
    refresh_data_fields(&mut object, NAME)?;
    let info = declared(&object, "Info", NAME)?;
    let mut data = structure(&object, "InfoData");
    for (name, value) in pairs(&rest, NAME)? {
        if !info.contains(&name) {
            return Err(fail(
                NAME,
                format!("'{name}' is not an information field of this monitor"),
            ));
        }
        let current = data.fields.get(&name).cloned();
        let next = match (&value, current) {
            (Value::String(_) | Value::StringArray(_) | Value::CharArray(_), current) => {
                let mut texts = match current {
                    Some(Value::StringArray(array)) => texts(&array),
                    _ => Vec::new(),
                };
                texts.push(scalar_text(&value, NAME)?);
                let n = texts.len();
                Value::StringArray(
                    StringArray::new(texts, vec![n, 1]).map_err(|error| fail(NAME, error))?,
                )
            }
            (_, current) => {
                let mut numbers = match current {
                    Some(Value::Tensor(t)) => (0..t.len())
                        .map(|i| crate::builtins::common::tensor::tensor_value_f64(&t, i))
                        .collect(),
                    _ => Vec::new(),
                };
                numbers.push(scalar(&value, NAME, &name)?);
                let n = numbers.len();
                Value::Tensor(Tensor::new(numbers, vec![n, 1]).map_err(|error| fail(NAME, error))?)
            }
        };
        data = with_field(data, &name, next);
    }
    object.replace_dl_property("InfoData", Value::Struct(data))?;
    let object = draw(object, monitor, runtime.as_ref(), NAME).await?;
    publish(monitor, object, NAME)?;
    Ok(Value::output_list(Vec::new()))
}

#[runtime_builtin(
    name = "groupSubPlot",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::sequences"
)]
pub(super) async fn group_sub_plot_builtin(
    monitor: Value,
    group: Value,
    metrics: Value,
) -> BuiltinResult<Value> {
    const NAME: &str = "groupSubPlot";
    let monitor = handle(&monitor, NAME)?;
    let mut object = snapshot(monitor, NAME)?;
    let group = scalar_text(&group, NAME)?;
    let members = names(&metrics, NAME, "Metric")?;
    let declared = declared(&object, "Metrics", NAME)?;
    if let Some(missing) = members.iter().find(|name| !declared.contains(name)) {
        return Err(fail(
            NAME,
            format!("'{missing}' is not a metric of this monitor"),
        ));
    }
    let mut groups = structure(&object, GROUPS);
    let replaced = group.clone();
    // A metric belongs to one subplot.
    let fields: Vec<(String, Value)> = groups
        .into_fields_unbounded()
        .filter(|(name, _)| name != &replaced)
        .map(|(name, value)| match value {
            Value::StringArray(array) => {
                let kept: Vec<String> = texts(&array)
                    .into_iter()
                    .filter(|m| !members.contains(m))
                    .collect();
                let n = kept.len();
                (
                    name,
                    Value::StringArray(StringArray::new(kept, vec![1, n]).expect("row")),
                )
            }
            other => (name, other),
        })
        .chain(std::iter::once((
            group,
            Value::StringArray(
                StringArray::new(members.clone(), vec![1, members.len()])
                    .map_err(|error| fail(NAME, error))?,
            ),
        )))
        .collect();
    groups = StructValue::from_fields_unbounded(fields);
    object.replace_dl_property(GROUPS, Value::Struct(groups))?;
    publish(monitor, object, NAME)?;
    Ok(Value::output_list(Vec::new()))
}

#[runtime_builtin(
    name = "__trainingProgressMonitor_yscale",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::sequences"
)]
pub(super) async fn monitor_yscale_builtin(
    monitor: Value,
    subplot: Value,
    scale: Value,
) -> BuiltinResult<Value> {
    const NAME: &str = "yscale";
    let monitor = handle(&monitor, NAME)?;
    let mut object = snapshot(monitor, NAME)?;
    let subplot = scalar_text(&subplot, NAME)?;
    let scale = scalar_text(&scale, NAME)?.to_ascii_lowercase();
    if scale != "log" && scale != "linear" {
        return Err(fail(NAME, "scale must be \"linear\" or \"log\""));
    }
    let known = declared(&object, "Metrics", NAME)?.contains(&subplot)
        || structure(&object, GROUPS).fields.get(&subplot).is_some();
    if !known {
        return Err(fail(
            NAME,
            format!("'{subplot}' is not a metric or subplot group of this monitor"),
        ));
    }
    let replaced = subplot.clone();
    let fields: Vec<(String, Value)> = structure(&object, SCALES)
        .into_fields_unbounded()
        .filter(|(name, _)| name != &replaced)
        .chain(std::iter::once((subplot, Value::String(scale.into()))))
        .collect();
    object.replace_dl_property(
        SCALES,
        Value::Struct(StructValue::from_fields_unbounded(fields)),
    )?;
    publish(monitor, object, NAME)?;
    Ok(Value::output_list(Vec::new()))
}

#[runtime_builtin(
    name = "exportPlotAsImage",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::sequences"
)]
pub(super) async fn export_plot_as_image_builtin(
    runtime: Option<RuntimeContext>,
    monitor: Value,
    filename: Value,
) -> BuiltinResult<Value> {
    const NAME: &str = "exportPlotAsImage";
    let monitor = handle(&monitor, NAME)?;
    let object = snapshot(monitor, NAME)?;
    let filename = scalar_text(&filename, NAME)?;
    let object = draw(object, monitor, runtime.as_ref(), NAME).await?;
    let figure = object
        .property(FIGURE)
        .cloned()
        .ok_or_else(|| fail(NAME, "the monitor has no training plot"))?;
    call(
        runtime.as_ref(),
        "saveas",
        vec![figure, Value::String(filename.into())],
    )
    .await?;
    publish(monitor, object, NAME)?;
    Ok(Value::output_list(Vec::new()))
}

async fn call(
    runtime: Option<&RuntimeContext>,
    name: &str,
    args: Vec<Value>,
) -> BuiltinResult<Value> {
    match runtime {
        Some(runtime) => crate::call_builtin_async_in_context(runtime, name, &args).await,
        None => crate::call_builtin_async(name, &args).await,
    }
    .map(|value| value.value().clone())
}

/// The subplots: each group in the order it was made, then each ungrouped
/// metric on its own, as R2026a lays out the training plot.
fn panels(
    object: &ObjectInstance,
    function: &'static str,
) -> BuiltinResult<Vec<(String, Vec<String>)>> {
    let metrics = declared(object, "Metrics", function)?;
    let groups = structure(object, GROUPS);
    let mut grouped = Vec::new();
    let mut panels = Vec::new();
    for (name, value) in groups.into_fields_unbounded() {
        if let Value::StringArray(members) = value {
            let members = texts(&members);
            if members.is_empty() {
                continue;
            }
            grouped.extend(members.iter().cloned());
            panels.push((name, members));
        }
    }
    for metric in metrics {
        if !grouped.contains(&metric) {
            panels.push((metric.clone(), vec![metric]));
        }
    }
    Ok(panels)
}

/// Redraw the "Training Progress" figure: the heading with Status, Progress
/// and the latest Info values, a Stop button, and the metric subplots.
async fn draw(
    mut object: ObjectInstance,
    monitor: &HandleRef,
    runtime: Option<&RuntimeContext>,
    function: &'static str,
) -> BuiltinResult<ObjectInstance> {
    let text = |value: &str| Value::String(value.into());
    let visible = match object.property("Visible") {
        Some(Value::String(value)) => value.as_str().unwrap_or("on").to_string(),
        _ => "on".into(),
    };
    let figure = match object.property(FIGURE).cloned() {
        Some(figure) => {
            call(runtime, "figure", vec![figure.clone()]).await?;
            call(runtime, "clf", Vec::new()).await?;
            figure
        }
        None => {
            // The window is created hidden and shown after the heading and
            // plots are drawn, so a session without a display (headless or
            // test hosts) still gets the monitor figure and its contents.
            match call(
                runtime,
                "figure",
                vec![
                    text("Name"),
                    text("Training Progress"),
                    text("Visible"),
                    text("off"),
                ],
            )
            .await
            {
                Ok(figure) => figure,
                // Without a plotting engine the monitor still records data.
                Err(error) if error.identifier() == Some("RunMat:plot:EngineError") => {
                    return Ok(object)
                }
                Err(error) => return Err(error),
            }
        }
    };
    object.replace_dl_property(FIGURE, figure.clone())?;
    call(
        runtime,
        "sgtitle",
        vec![figure.clone(), heading(&object, function)?],
    )
    .await?;
    let stopped = matches!(object.property("Stop"), Some(Value::Bool(true)));
    let button = call(
        runtime,
        "uicontrol",
        vec![
            figure.clone(),
            text("Style"),
            text("pushbutton"),
            text("String"),
            text(if stopped { "Stopped" } else { "Stop" }),
            text("Tag"),
            text("TrainingProgressStop"),
            text("Enable"),
            text(if stopped { "off" } else { "on" }),
            text("Units"),
            text("normalized"),
            text("Position"),
            Value::Tensor(
                Tensor::new(vec![0.86, 0.94, 0.12, 0.05], vec![1, 4])
                    .map_err(|error| fail(function, error))?,
            ),
            text("UserData"),
            Value::HandleObject(monitor.clone()),
            text("Callback"),
            Value::FunctionHandle(runmat_value::NamedFunctionHandle::new(STOP_CALLBACK.into())),
        ],
    )
    .await;
    match button {
        Ok(_) => {}
        // Without an app host (a headless session) the window has no button.
        Err(error) if error.identifier() == Some("RunMat:graphics:AppHostUnavailable") => {}
        Err(error) => return Err(error),
    }
    let panels = panels(&object, function)?;
    let data = structure(&object, "MetricData");
    let scales = structure(&object, SCALES);
    let xlabel = match object.property("XLabel") {
        Some(value) => scalar_text(value, function)?,
        None => String::new(),
    };
    let count = panels.len();
    for (index, (name, members)) in panels.iter().enumerate() {
        if count > 1 {
            call(
                runtime,
                "subplot",
                vec![
                    Value::Num(count as f64),
                    Value::Num(1.0),
                    Value::Num(index as f64 + 1.0),
                ],
            )
            .await?;
        }
        for (line, metric) in members.iter().enumerate() {
            let Some(Value::Tensor(rows)) = data.fields.get(metric) else {
                continue;
            };
            let n = rows.shape()[0];
            let column = |offset: usize| -> BuiltinResult<Value> {
                let values = (0..n)
                    .map(|i| crate::builtins::common::tensor::tensor_value_f64(rows, offset + i))
                    .collect();
                Tensor::new(values, vec![1, n])
                    .map(Value::Tensor)
                    .map_err(|error| fail(function, error))
            };
            if line == 1 {
                call(runtime, "hold", vec![text("on")]).await?;
            }
            call(
                runtime,
                "plot",
                vec![column(0)?, column(n)?, text("DisplayName"), text(metric)],
            )
            .await?;
        }
        if members.len() > 1 {
            call(runtime, "hold", vec![text("off")]).await?;
            let labels = members.iter().map(|m| text(m)).collect();
            call(runtime, "legend", labels).await?;
        }
        if let Some(Value::String(scale)) = scales.fields.get(name) {
            call(
                runtime,
                "yscale",
                vec![text(scale.as_str().unwrap_or("linear"))],
            )
            .await?;
        }
        if !xlabel.is_empty() {
            call(runtime, "xlabel", vec![text(&xlabel)]).await?;
        }
        call(runtime, "ylabel", vec![text(name)]).await?;
    }
    match call(
        runtime,
        "set",
        vec![figure, text("Visible"), text(&visible)],
    )
    .await
    {
        Ok(_) => {}
        // Showing the window needs a display; the figure itself, its heading
        // and the metric plots are drawn either way.
        Err(error)
            if visible == "on"
                && (error.identifier() == Some("RunMat:plot:EngineError")
                    || crate::plotting_hooks::presentation_failed(&error)) => {}
        Err(error) => return Err(error),
    }
    Ok(object)
}

/// The window heading: "Training Progress", then Status and Progress, then
/// one "Name: value" line per Info field with its latest value.
fn heading(object: &ObjectInstance, function: &'static str) -> BuiltinResult<Value> {
    let mut lines = vec!["Training Progress".to_string()];
    let status = match object.property("Status") {
        Some(value) => scalar_text(value, function)?,
        None => String::new(),
    };
    let progress = match object.property("Progress") {
        Some(value) => scalar(value, function, "Progress")?,
        None => 0.0,
    };
    let progress = format!("Progress: {}%", format_number(progress));
    lines.push(if status.is_empty() {
        progress
    } else {
        format!("Status: {status}    {progress}")
    });
    let data = structure(object, "InfoData");
    for name in declared(object, "Info", function)? {
        let latest = match data.fields.get(&name) {
            Some(Value::StringArray(array)) => texts(array).pop(),
            Some(Value::Tensor(t)) if !t.is_empty() => Some(format_number(
                crate::builtins::common::tensor::tensor_value_f64(t, t.len() - 1),
            )),
            _ => None,
        };
        lines.push(format!("{name}: {}", latest.unwrap_or_default()));
    }
    let n = lines.len();
    StringArray::new(lines, vec![n, 1])
        .map(Value::StringArray)
        .map_err(|error| fail(function, error))
}

/// Integers as integers; other values with up to five decimals.
fn format_number(value: f64) -> String {
    if value.is_finite() && value == value.round() && value.abs() < 1e15 {
        format!("{}", value as i64)
    } else {
        let text = format!("{value:.5}");
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}
