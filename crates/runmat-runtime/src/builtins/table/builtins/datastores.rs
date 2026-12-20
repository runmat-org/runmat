//! Observation datastores: `imageDatastore`, `augmentedImageDatastore`,
//! `combine` (`CombinedDatastore`, `SequentialDatastore`) and `transform`.
//!
//! Each datastore is a session handle whose object owns its public
//! properties and a private read cursor. Every datastore is a sequence of
//! observations: one image file, one augmented image with its response, one
//! observation of each combined datastore, and so on. `read`, `readall`,
//! `minibatchqueue` and `trainNetwork` all read through
//! [`observation`], so a datastore has one read path.
//!
//! References (R2026a): imageDatastore, augmentedImageDatastore, combine,
//! transform, splitEachLabel.

pub(crate) mod array;
pub(crate) mod augmented;
pub(crate) mod display;
pub(crate) mod image;
pub(crate) mod custom;
mod observations;
pub(crate) use observations::image_observations;

use std::collections::HashMap;

use runmat_builtins::{
    AUGMENTED_IMAGE_DATASTORE_CLASS, COMBINED_DATASTORE_CLASS, IMAGE_DATASTORE_CLASS,
    SEQUENTIAL_DATASTORE_CLASS, TRANSFORMED_DATASTORE_CLASS,
};
use runmat_macros::runtime_builtin;
use runmat_types::{MemberAccess, StaticClassIdentity};
use runmat_value::{CellArray, HandleRef, IntValue, IntegerStorage, ObjectInstance, Tensor, Value};

use crate::{context::RuntimeContext, execution::RootedValue, BuiltinResult, RuntimeError};

const CURSOR: &str = "_Cursor";
const ORDER: &str = "_Order";
const SOURCE: &str = "_Source";
const RESPONSES: &str = "_Responses";
const UNDERLYING: &str = "UnderlyingDatastores";
const TRANSFORMS: &str = "Transforms";
const INCLUDE_INFO: &str = "IncludeInfo";
const METHODS: &[&str] = &[
    "read",
    "readall",
    "hasdata",
    "reset",
    "preview",
    "readimage",
    "shuffle",
    "partition",
    "numpartitions",
    "subset",
    "countEachLabel",
];

/// The datastore classes this owner implements.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Image,
    Augmented,
    Combined,
    Sequential,
    Transformed,
}

impl Kind {
    fn class(self) -> StaticClassIdentity {
        match self {
            Kind::Image => IMAGE_DATASTORE_CLASS,
            Kind::Augmented => AUGMENTED_IMAGE_DATASTORE_CLASS,
            Kind::Combined => COMBINED_DATASTORE_CLASS,
            Kind::Sequential => SEQUENTIAL_DATASTORE_CLASS,
            Kind::Transformed => TRANSFORMED_DATASTORE_CLASS,
        }
    }

    fn of(class: &runmat_types::ClassIdentity) -> Option<Self> {
        [
            Kind::Image,
            Kind::Augmented,
            Kind::Combined,
            Kind::Sequential,
            Kind::Transformed,
        ]
        .into_iter()
        .find(|kind| class.is(kind.class()))
    }

    fn public(self) -> &'static [&'static str] {
        match self {
            Kind::Image => image::PUBLIC,
            Kind::Augmented => augmented::PUBLIC,
            Kind::Combined | Kind::Sequential => &[UNDERLYING],
            Kind::Transformed => &[UNDERLYING, TRANSFORMS, INCLUDE_INFO],
        }
    }

    fn mutable(self) -> &'static [&'static str] {
        match self {
            Kind::Image => &[
                "Files",
                "Labels",
                "ReadSize",
                "ReadFcn",
                "AlternateFileSystemRoots",
            ],
            Kind::Augmented => &["MiniBatchSize", "DispatchInBackground"],
            _ => &[],
        }
    }
}

pub(crate) fn fail(function: &str, message: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("{function}: {message}"))
        .with_builtin(function)
        .with_identifier("RunMat:datastore:InvalidInput")
        .build()
}

fn read_failed(function: &str, message: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("{function}: {message}"))
        .with_builtin(function)
        .with_identifier("RunMat:datastore:ReadFailed")
        .build()
}

pub(super) fn no_more_data() -> RuntimeError {
    crate::build_runtime_error("read: no more data to read. Use reset to read from the start.")
        .with_builtin("read")
        .with_identifier("RunMat:datastore:NoMoreData")
        .build()
}

pub(crate) fn methods(
    names: &[&str],
) -> HashMap<runmat_types::MethodName, crate::class_registry::RuntimeMethod> {
    names
        .iter()
        .map(|&name| {
            (
                name.into(),
                crate::class_registry::RuntimeMethod {
                    display: None,
                    name: name.into(),
                    is_static: false,
                    is_abstract: false,
                    is_sealed: false,
                    access: MemberAccess::Public,
                    function_name: format!("datastore.{name}"),
                    implicit_class_argument: None,
                    role: runmat_types::ClassMethodRole::Ordinary,
                },
            )
        })
        .collect()
}
fn register(kind: Kind) {
    let class = kind.class();
    crate::class_registry::ClassRegistration::new(class).ensure(|| {
        let mut properties = HashMap::new();
        let private = [CURSOR, ORDER, SOURCE, RESPONSES];
        for &name in kind.public().iter().chain(private.iter()) {
            properties.insert(
                name.into(),
                crate::class_registry::RuntimeProperty {
                    display: None,
                    name: name.into(),
                    is_static: false,
                    is_constant: false,
                    is_dependent: false,
                    get_access: if private.contains(&name) {
                        MemberAccess::Private
                    } else {
                        MemberAccess::Public
                    },
                    set_access: if kind.mutable().contains(&name) {
                        MemberAccess::Public
                    } else {
                        MemberAccess::Private
                    },
                    default_value: None,
                },
            );
        }
        let methods = methods(METHODS);
        crate::class_registry::register_builtin_class(
            class,
            crate::class_registry::RuntimeClass {
                display: None,
                name: class.owned(),
                parent: Some(runmat_types::standard::HANDLE.owned()),
                properties,
                methods,
                events: Default::default(),
            },
        );
    });
}

// ---------------------------------------------------------------- handles

pub(crate) fn kind_of(value: &Value) -> Option<Kind> {
    match value {
        Value::HandleObject(handle) if crate::is_handle_valid(handle) => {
            Kind::of(&handle.class_name)
        }
        _ => None,
    }
}

fn handle<'a>(value: &'a Value, function: &str) -> BuiltinResult<(&'a HandleRef, Kind)> {
    match value {
        Value::HandleObject(handle) if crate::is_handle_valid(handle) => {
            Kind::of(&handle.class_name)
                .map(|kind| (handle, kind))
                .ok_or_else(|| fail(function, "expected a datastore"))
        }
        _ => Err(fail(function, "expected a valid datastore")),
    }
}

pub(crate) fn snapshot(handle: &HandleRef, function: &str) -> BuiltinResult<ObjectInstance> {
    runmat_gc::gc_with_value(&handle.target, |value| match value {
        Value::Object(object) => Ok(object.clone()),
        _ => Err(fail(function, "datastore storage is invalid")),
    })
    .map_err(|error| fail(function, error))?
}

fn publish(handle: &HandleRef, object: ObjectInstance, function: &str) -> BuiltinResult<()> {
    runmat_gc::gc_with_value_mut(&handle.target, |target| *target = Value::Object(object))
        .map_err(|error| fail(function, error))
}

/// Allocates a new datastore handle with the given properties and a zero cursor.
pub(crate) fn allocate(
    runtime: Option<&RuntimeContext>,
    kind: Kind,
    mut properties: Vec<(&'static str, Value)>,
) -> BuiltinResult<RootedValue> {
    register(kind);
    if !properties.iter().any(|(name, _)| *name == CURSOR) {
        properties.push((CURSOR, number(0)));
    }
    properties.push((crate::HANDLE_VALID_FLAG_PROPERTY, Value::Bool(true)));
    let class = kind.class();
    let object = crate::execution::object::construct_object_from_borrowed_fields(
        runtime,
        class.display_name(),
        properties.iter().map(|(name, value)| (*name, value)),
    )?;
    object.with_owned(|value| {
        let root = runmat_gc::gc_allocate_rooted(value)
            .map_err(|error| fail(class.display_name(), error))?;
        RootedValue::in_optional_context(
            Value::HandleObject(HandleRef {
                class_name: class.into(),
                target: root.handle(),
                valid: true,
            }),
            runtime,
        )
    })
}

/// A new handle with the same properties and a cursor at the start.
pub(crate) fn copy(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    function: &str,
) -> BuiltinResult<RootedValue> {
    let (handle, kind) = handle(value, function)?;
    let object = snapshot(handle, function)?;
    let properties = fields(&object, kind)
        .into_iter()
        .map(|(name, value)| {
            if name == CURSOR {
                (name, number(0))
            } else {
                (name, value)
            }
        })
        .collect();
    allocate(runtime, kind, properties)
}

fn fields(object: &ObjectInstance, kind: Kind) -> Vec<(&'static str, Value)> {
    kind.public()
        .iter()
        .chain([CURSOR, ORDER, SOURCE, RESPONSES].iter())
        .filter_map(|&name| object.property(name).map(|value| (name, value.clone())))
        .collect()
}

/// Replaces properties of a datastore copy; the original handle is unchanged.
pub(crate) fn derive(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    changes: Vec<(&'static str, Value)>,
    function: &str,
) -> BuiltinResult<RootedValue> {
    let (handle, kind) = handle(value, function)?;
    let object = snapshot(handle, function)?;
    let mut properties = fields(&object, kind);
    for (name, value) in changes {
        match properties
            .iter_mut()
            .find(|(existing, _)| *existing == name)
        {
            Some(slot) => slot.1 = value,
            None => properties.push((name, value)),
        }
    }
    for slot in properties.iter_mut() {
        if slot.0 == CURSOR {
            slot.1 = number(0);
        }
    }
    allocate(runtime, kind, properties)
}

pub(crate) fn number(value: usize) -> Value {
    Value::Int(IntValue::U64(value as u64))
}

fn stored(object: &ObjectInstance, name: &str, function: &str) -> BuiltinResult<usize> {
    match object.property(name) {
        Some(Value::Int(IntValue::U64(value))) => Ok(*value as usize),
        _ => Err(fail(
            function,
            format!("datastore has invalid {name} storage"),
        )),
    }
}

pub(crate) fn order_tensor(order: Vec<u64>) -> BuiltinResult<Value> {
    let len = order.len();
    Tensor::new_integer(IntegerStorage::U64(order), vec![1, len])
        .map(Value::Tensor)
        .map_err(|error| fail("datastore", error))
}

fn order(object: &ObjectInstance) -> Option<Vec<u64>> {
    match object.property(ORDER) {
        Some(Value::Tensor(tensor)) => match tensor.integer_storage() {
            Some(IntegerStorage::U64(order)) => Some(order.to_vec()),
            _ => None,
        },
        _ => None,
    }
}

pub(crate) fn positive(value: &Value, function: &'static str, label: &str) -> BuiltinResult<usize> {
    crate::builtins::deep_learning::positive_usize(value, function, label)
}

pub(crate) fn text(value: &Value, function: &'static str) -> BuiltinResult<String> {
    crate::builtins::deep_learning::scalar_text(value, function)
}

pub(crate) fn char_row(text: &str) -> Value {
    Value::CharArray(if text.is_empty() {
        runmat_value::CharArray::from_code_units(Vec::new(), 0, 0).expect("empty character array")
    } else {
        runmat_value::CharArray::new_row(text)
    })
}

pub(crate) fn cell(values: Vec<Value>, rows: usize, cols: usize) -> BuiltinResult<Value> {
    CellArray::new(values, rows, cols)
        .map(Value::Cell)
        .map_err(|error| fail("datastore", error))
}

pub(crate) async fn call(
    runtime: Option<&RuntimeContext>,
    name: &str,
    args: &[Value],
) -> BuiltinResult<Value> {
    let result = match runtime {
        Some(runtime) => {
            crate::call_builtin_async_with_outputs_in_context(runtime, name, args, 1).await
        }
        None => crate::call_builtin_async_with_outputs(name, args, 1).await,
    }?;
    Ok(single(result.value()))
}

/// The value of a one-output call; builtins that honor the requested output
/// count return a one-element output list.
fn single(value: &Value) -> Value {
    match value {
        Value::OutputList(values) if values.len() == 1 => values[0].clone(),
        other => other.clone(),
    }
}

pub(crate) async fn feval(
    runtime: Option<&RuntimeContext>,
    function: &Value,
    args: &[Value],
    outputs: usize,
) -> BuiltinResult<Value> {
    let result = match runtime {
        Some(runtime) => {
            crate::call_feval_async_with_outputs_in_context(
                runtime,
                function.clone(),
                args,
                outputs,
            )
            .await
        }
        None => crate::call_feval_async_with_outputs(function.clone(), args, outputs).await,
    }?;
    Ok(if outputs == 1 {
        single(result.value())
    } else {
        result.value().clone()
    })
}

// ------------------------------------------------------------ observations

/// How a single-observation read presents its variables.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Form {
    /// One variable, returned as itself (an image).
    Single,
    /// A cell row with one cell per variable.
    Cell,
    /// A table row with these variable names.
    Table(&'static [&'static str]),
}

/// One observation: its variables and how `read` presents them.
pub(crate) struct Observation {
    pub vars: Vec<Value>,
    pub form: Form,
}

/// The number of observations in a datastore (or arrayDatastore).
pub(crate) fn count(value: &Value, function: &'static str) -> BuiltinResult<usize> {
    if let Value::Object(_) = value {
        return Ok(array::ArraySlices::admit(value, function)?.count());
    }
    let (handle, kind) = handle(value, function)?;
    let object = snapshot(handle, function)?;
    if let Some(order) = order(&object) {
        return Ok(order.len());
    }
    match kind {
        Kind::Image => Ok(image::files(&object, function)?.len()),
        Kind::Augmented => augmented::source_count(&object, function),
        Kind::Combined | Kind::Sequential | Kind::Transformed => {
            let children = underlying(&object, function)?;
            let counts = children
                .iter()
                .map(|child| count(child, function))
                .collect::<BuiltinResult<Vec<_>>>()?;
            Ok(match kind {
                Kind::Sequential => counts.iter().sum(),
                _ => counts.into_iter().min().unwrap_or(0),
            })
        }
    }
}

/// The number of variables of one observation, when known without reading.
pub(crate) fn variable_count(value: &Value) -> Option<usize> {
    if let Value::Object(_) = value {
        return Some(1);
    }
    let (handle, kind) = handle(value, "datastore").ok()?;
    let object = snapshot(handle, "datastore").ok()?;
    match kind {
        Kind::Image => Some(1),
        Kind::Augmented => Some(augmented::variable_count(&object)),
        Kind::Combined => underlying(&object, "datastore")
            .ok()?
            .iter()
            .map(variable_count)
            .sum(),
        Kind::Sequential => variable_count(underlying(&object, "datastore").ok()?.first()?),
        Kind::Transformed => None,
    }
}

fn underlying(object: &ObjectInstance, function: &str) -> BuiltinResult<Vec<Value>> {
    match object.property(UNDERLYING) {
        Some(Value::Cell(cell)) => Ok(cell.data().to_vec()),
        _ => Err(fail(function, "datastore has no underlying datastores")),
    }
}

/// Reads observation `index` (zero-based) without moving any cursor.
pub(crate) fn observation<'a>(
    runtime: Option<&'a RuntimeContext>,
    value: &'a Value,
    index: usize,
    function: &'static str,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = BuiltinResult<Observation>> + 'a>> {
    Box::pin(async move {
        if let Value::Object(_) = value {
            let slices = array::ArraySlices::admit(value, function)?;
            let mut values = slices.select(&[index as u64], runtime)?;
            return Ok(Observation {
                vars: vec![values.pop().expect("one observation")],
                form: Form::Cell,
            });
        }
        let (handle, kind) = handle(value, function)?;
        let object = snapshot(handle, function)?;
        let index = match order(&object) {
            Some(order) => *order
                .get(index)
                .ok_or_else(|| fail(function, "observation index exceeds the datastore"))?
                as usize,
            None => index,
        };
        match kind {
            Kind::Image => Ok(Observation {
                vars: vec![image::read_file(runtime, &object, index, function).await?],
                form: Form::Single,
            }),
            Kind::Augmented => augmented::observation(runtime, &object, index, function).await,
            Kind::Combined => {
                let mut vars = Vec::new();
                for child in underlying(&object, function)? {
                    vars.extend(observation(runtime, &child, index, function).await?.vars);
                }
                Ok(Observation {
                    vars,
                    form: Form::Cell,
                })
            }
            Kind::Sequential => {
                let mut index = index;
                for child in underlying(&object, function)? {
                    let size = count(&child, function)?;
                    if index < size {
                        let vars = observation(runtime, &child, index, function).await?.vars;
                        return Ok(Observation {
                            vars,
                            form: Form::Cell,
                        });
                    }
                    index -= size;
                }
                Err(fail(function, "observation index exceeds the datastore"))
            }
            Kind::Transformed => {
                let children = underlying(&object, function)?;
                let child = children
                    .first()
                    .ok_or_else(|| fail(function, "transform has no datastore"))?;
                let inner = observation(runtime, child, index, function).await?;
                let data = present(runtime, &inner).await?;
                let mut data = data;
                let transforms = match object.property(TRANSFORMS) {
                    Some(Value::Cell(cell)) => cell.data().to_vec(),
                    _ => return Err(fail(function, "transform has no functions")),
                };
                for transform in &transforms {
                    data = feval(runtime, transform, std::slice::from_ref(&data), 1)
                        .await
                        .map_err(|error| {
                            read_failed(function, format!("transform function failed: {error}"))
                        })?;
                }
                Ok(match data {
                    Value::Cell(cell) => Observation {
                        vars: cell.data().to_vec(),
                        form: Form::Cell,
                    },
                    other => Observation {
                        vars: vec![other],
                        form: Form::Single,
                    },
                })
            }
        }
    })
}

/// The value `read` returns for one observation.
pub(crate) async fn present(
    runtime: Option<&RuntimeContext>,
    observation: &Observation,
) -> BuiltinResult<Value> {
    match observation.form {
        Form::Single => Ok(observation.vars[0].clone()),
        Form::Cell => cell(observation.vars.clone(), 1, observation.vars.len()),
        Form::Table(names) => {
            let mut columns = Vec::new();
            for value in &observation.vars {
                columns.push(match value {
                    Value::Tensor(_) | Value::Num(_) | Value::Int(_) | Value::Bool(_) => {
                        cell(vec![value.clone()], 1, 1)?
                    }
                    other => other.clone(),
                });
            }
            table(runtime, columns, names).await
        }
    }
}

pub(crate) async fn table(
    runtime: Option<&RuntimeContext>,
    mut columns: Vec<Value>,
    names: &[&str],
) -> BuiltinResult<Value> {
    let names = cell(
        names.iter().map(|name| char_row(name)).collect(),
        1,
        names.len(),
    )?;
    columns.push(char_row("VariableNames"));
    columns.push(names);
    call(runtime, "table", &columns).await
}

// ----------------------------------------------------------------- methods

fn outputs(requested: Option<usize>, available: usize, function: &str) -> BuiltinResult<usize> {
    let count = requested.unwrap_or(usize::from(available != 0));
    if count > available {
        return Err(fail(
            function,
            format!("too many output arguments (at most {available})"),
        ));
    }
    Ok(count)
}

fn finish(values: Vec<Value>, requested: usize) -> Value {
    let mut values: Vec<Value> = values.into_iter().take(requested.max(1)).collect();
    if requested <= 1 {
        values
            .pop()
            .unwrap_or_else(|| Value::output_list(Vec::new()))
    } else {
        Value::output_list(values)
    }
}

#[runtime_builtin(
    name = "datastore.hasdata",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::datastores"
)]
pub(crate) async fn hasdata_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    ds: Value,
) -> BuiltinResult<Value> {
    outputs(requested, 1, "hasdata")?;
    if matches!(&ds,Value::Object(o) if o.is_class(runmat_builtins::ARRAY_DATASTORE_CLASS)) {
        return array::access(runtime.as_ref(), &ds, "hasdata", 1).await;
    }
    if let Value::Object(o) = &ds {
        if o.is_class(crate::builtins::table::prelude::FILE_DATASTORE_CLASS)
            || o.is_class(runmat_builtins::TEXT_DATASTORE_CLASS)
        {
            return super::tall::file_datastore::access(runtime.as_ref(), o, "hasdata", 1).await;
        }
    }
    let (handle, _) = handle(&ds, "hasdata")?;
    let object = snapshot(handle, "hasdata")?;
    Ok(Value::Bool(
        stored(&object, CURSOR, "hasdata")? < count(&ds, "hasdata")?,
    ))
}

#[runtime_builtin(
    name = "datastore.reset",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::datastores"
)]
pub(crate) async fn reset_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    ds: Value,
) -> BuiltinResult<Value> {
    outputs(requested, 0, "reset")?;
    if matches!(&ds,Value::Object(o) if o.is_class(runmat_builtins::ARRAY_DATASTORE_CLASS)) {
        return array::access(runtime.as_ref(), &ds, "reset", 1).await;
    }
    if let Value::Object(o) = &ds {
        if o.is_class(crate::builtins::table::prelude::FILE_DATASTORE_CLASS)
            || o.is_class(runmat_builtins::TEXT_DATASTORE_CLASS)
        {
            return super::tall::file_datastore::access(runtime.as_ref(), o, "reset", 1).await;
        }
    }
    move_cursor(&ds, 0, "reset")?;
    Ok(Value::output_list(Vec::new()))
}

fn move_cursor(ds: &Value, cursor: usize, function: &str) -> BuiltinResult<()> {
    let (handle, _) = handle(ds, function)?;
    let mut object = snapshot(handle, function)?;
    set(&mut object, CURSOR, number(cursor))?;
    publish(handle, object, function)
}

pub(crate) fn set(object: &mut ObjectInstance, name: &str, value: Value) -> BuiltinResult<()> {
    let context = crate::context::legacy::active();
    let _source = crate::execution::structure::replacement::lease(
        &Value::Object(object.clone()),
        context.as_ref(),
    )?;
    let value = crate::execution::structure::replacement::root(value, context.as_ref())?;
    value.with_owned(|value| {
        crate::execution::object::replacement::replace_property(
            context.as_ref(),
            object,
            name,
            value,
            |message, source| {
                crate::context::host_allocation::host_allocation_runtime_error(
                    context.as_ref(),
                    "RunMat:datastore:ObjectAllocation",
                    message,
                    source,
                )
            },
            |message| fail("datastore", message),
        )
    })?;
    Ok(())
}

/// How many observations one `read` returns.
fn read_size(object: &ObjectInstance, kind: Kind) -> BuiltinResult<usize> {
    match kind {
        Kind::Image => positive(
            object
                .property("ReadSize")
                .ok_or_else(|| fail("read", "datastore has no ReadSize"))?,
            "read",
            "ReadSize",
        ),
        Kind::Augmented => positive(
            object
                .property("MiniBatchSize")
                .ok_or_else(|| fail("read", "datastore has no MiniBatchSize"))?,
            "read",
            "MiniBatchSize",
        ),
        _ => Ok(1),
    }
}

/// Reads observations `range` and presents them as one `read` result.
async fn read_range(
    runtime: Option<&RuntimeContext>,
    ds: &Value,
    kind: Kind,
    object: &ObjectInstance,
    range: std::ops::Range<usize>,
    single: bool,
    function: &'static str,
) -> BuiltinResult<(Value, Value)> {
    let mut observations = Vec::new();
    for index in range.clone() {
        observations.push(observation(runtime, ds, index, function).await?);
    }
    let info = match kind {
        Kind::Image => image::info(runtime, object, range.clone(), single, function).await?,
        _ => call(runtime, "struct", &[]).await?,
    };
    if single && observations.len() == 1 {
        let data = present(runtime, &observations[0]).await?;
        return Ok((data, info));
    }
    let data = match kind {
        Kind::Image => {
            let rows = observations.len();
            cell(
                observations
                    .into_iter()
                    .map(|o| o.vars[0].clone())
                    .collect(),
                rows,
                1,
            )?
        }
        Kind::Augmented => augmented::batch_table(runtime, object, range, observations).await?,
        _ => {
            let rows = observations.len();
            let width = observations.first().map_or(0, |o| o.vars.len());
            if observations.iter().any(|o| o.vars.len() != width) {
                return Err(fail(
                    function,
                    "observations have different numbers of variables",
                ));
            }
            let all_single = observations.iter().all(|o| o.form == Form::Single);
            let values = observations.into_iter().flat_map(|o| o.vars).collect();
            if all_single {
                cell(values, rows, 1)?
            } else {
                cell(values, rows, width)?
            }
        }
    };
    Ok((data, info))
}

#[runtime_builtin(
    name = "datastore.read",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::datastores"
)]
pub(crate) async fn read_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    ds: Value,
) -> BuiltinResult<Value> {
    const READ: &str = "read";
    let requested = outputs(requested, 2, READ)?;
    if matches!(&ds,Value::Object(o) if o.is_class(runmat_builtins::ARRAY_DATASTORE_CLASS)) {
        return array::access(runtime.as_ref(), &ds, "read", requested).await;
    }
    if let Value::Object(o) = &ds {
        if o.is_class(crate::builtins::table::prelude::FILE_DATASTORE_CLASS)
            || o.is_class(runmat_builtins::TEXT_DATASTORE_CLASS)
        {
            return super::tall::file_datastore::access(runtime.as_ref(), o, "read", requested)
                .await;
        }
    }
    let (handle, kind) = handle(&ds, READ)?;
    let object = snapshot(handle, READ)?;
    let cursor = stored(&object, CURSOR, READ)?;
    let total = count(&ds, READ)?;
    if cursor >= total {
        return Err(no_more_data());
    }
    let size = read_size(&object, kind)?;
    let end = (cursor + size).min(total);
    let single = size == 1 && kind != Kind::Augmented;
    let (data, info) = read_range(
        runtime.as_ref(),
        &ds,
        kind,
        &object,
        cursor..end,
        single,
        READ,
    )
    .await?;
    move_cursor(&ds, end, READ)?;
    Ok(finish(vec![data, info], requested))
}

#[runtime_builtin(
    name = "datastore.preview",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::datastores"
)]
pub(crate) async fn preview_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    ds: Value,
) -> BuiltinResult<Value> {
    const PREVIEW: &str = "preview";
    outputs(requested, 1, PREVIEW)?;
    if matches!(&ds,Value::Object(o) if o.is_class(runmat_builtins::ARRAY_DATASTORE_CLASS)) {
        return array::access(runtime.as_ref(), &ds, "preview", 1).await;
    }
    if let Value::Object(o) = &ds {
        if o.is_class(crate::builtins::table::prelude::FILE_DATASTORE_CLASS)
            || o.is_class(runmat_builtins::TEXT_DATASTORE_CLASS)
        {
            return super::tall::file_datastore::access(runtime.as_ref(), o, "preview", 1).await;
        }
    }
    if custom::custom(&ds).is_some() {
        return custom::preview(runtime.as_ref(), &ds, PREVIEW).await;
    }
    let (handle, kind) = handle(&ds, PREVIEW)?;
    let object = snapshot(handle, PREVIEW)?;
    let total = count(&ds, PREVIEW)?;
    if total == 0 {
        return Err(fail(PREVIEW, "the datastore is empty"));
    }
    // An augmented datastore previews up to eight observations; the others
    // preview the first observation.
    let (end, single) = match kind {
        Kind::Augmented => (total.min(8), false),
        _ => (1, true),
    };
    let (data, _) = read_range(
        runtime.as_ref(),
        &ds,
        kind,
        &object,
        0..end,
        single,
        PREVIEW,
    )
    .await?;
    Ok(data)
}

#[runtime_builtin(
    name = "datastore.readall",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::datastores"
)]
pub(crate) async fn readall_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    ds: Value,
    _rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const READALL: &str = "readall";
    outputs(requested, 1, READALL)?;
    if matches!(&ds,Value::Object(o) if o.is_class(runmat_builtins::ARRAY_DATASTORE_CLASS) || o.is_class(crate::builtins::table::prelude::FILE_DATASTORE_CLASS) || o.is_class(runmat_builtins::TEXT_DATASTORE_CLASS))
    {
        return super::tall::read_all::readall_builtin(runtime, ds, _rest)
            .await
            .map(|data| data.into_value_and_lease().0);
    }
    if custom::custom(&ds).is_some() {
        return custom::readall(runtime.as_ref(), &ds).await;
    }
    let (handle, kind) = handle(&ds, READALL)?;
    let object = snapshot(handle, READALL)?;
    let total = count(&ds, READALL)?;
    let (data, _) = read_range(
        runtime.as_ref(),
        &ds,
        kind,
        &object,
        0..total,
        false,
        READALL,
    )
    .await?;
    Ok(data)
}

#[runtime_builtin(
    name = "datastore.readimage",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::datastores"
)]
pub(crate) async fn readimage_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    ds: Value,
    index: Value,
) -> BuiltinResult<Value> {
    const READIMAGE: &str = "readimage";
    let requested = outputs(requested, 2, READIMAGE)?;
    let (handle, kind) = handle(&ds, READIMAGE)?;
    if kind != Kind::Image {
        return Err(fail(READIMAGE, "readimage requires an ImageDatastore"));
    }
    let object = snapshot(handle, READIMAGE)?;
    let index = positive(&index, READIMAGE, "index")? - 1;
    if index >= count(&ds, READIMAGE)? {
        return Err(fail(READIMAGE, "index exceeds the number of files"));
    }
    let (data, info) = read_range(
        runtime.as_ref(),
        &ds,
        kind,
        &object,
        index..index + 1,
        true,
        READIMAGE,
    )
    .await?;
    Ok(finish(vec![data, info], requested))
}

#[runtime_builtin(
    name = "datastore.numpartitions",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::datastores"
)]
pub(crate) async fn numpartitions_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    ds: Value,
    _rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    outputs(requested, 1, "numpartitions")?;
    if custom::custom(&ds).is_some() {
        return Ok(Value::Num(
            custom::count(runtime.as_ref(), &ds, "numpartitions").await? as f64,
        ));
    }
    Ok(Value::Num(count(&ds, "numpartitions")? as f64))
}

/// The number of observations of any datastore, including a subsettable
/// custom datastore (its `numobservations`).
async fn observation_count(
    runtime: Option<&RuntimeContext>,
    ds: &Value,
    function: &'static str,
) -> BuiltinResult<usize> {
    if custom::custom(ds).is_some() {
        custom::count(runtime, ds, function).await
    } else {
        count(ds, function)
    }
}

/// A new datastore that reads the observations `indices` (zero-based).
async fn select(
    runtime: Option<&RuntimeContext>,
    ds: &Value,
    indices: Vec<u64>,
    function: &'static str,
) -> BuiltinResult<RootedValue> {
    if custom::custom(ds).is_some() {
        return custom::select(runtime, ds, indices, function).await;
    }
    let (handle, kind) = handle(ds, function)?;
    let object = snapshot(handle, function)?;
    if kind == Kind::Image && order(&object).is_none() {
        return image::select(runtime, ds, &object, &indices, function).await;
    }
    let indices = match order(&object) {
        Some(existing) => indices.iter().map(|&i| existing[i as usize]).collect(),
        None => indices,
    };
    derive(runtime, ds, vec![(ORDER, order_tensor(indices)?)], function)
}

#[runtime_builtin(
    name = "datastore.shuffle",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::datastores"
)]
pub(crate) async fn shuffle_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    ds: Value,
) -> BuiltinResult<RootedValue> {
    const SHUFFLE: &str = "shuffle";
    outputs(requested, 1, SHUFFLE)?;
    let total = observation_count(runtime.as_ref(), &ds, SHUFFLE).await?;
    let permutation = permutation(runtime.as_ref(), total, SHUFFLE).await?;
    select(runtime.as_ref(), &ds, permutation, SHUFFLE).await
}

/// A random permutation of `0..count` from the session random stream.
pub(crate) async fn permutation(
    runtime: Option<&RuntimeContext>,
    count: usize,
    function: &'static str,
) -> BuiltinResult<Vec<u64>> {
    let mut turn = crate::builtins::common::random::acquire_turn(runtime, function).await?;
    let offsets =
        crate::builtins::common::random::generate_permutation_offsets(&mut turn, count, count)?;
    let mut values: Vec<u64> = (0..count as u64).collect();
    for (index, offset) in offsets.into_iter().enumerate() {
        values.swap(index, index + offset);
    }
    Ok(values)
}

#[runtime_builtin(
    name = "datastore.partition",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::datastores"
)]
pub(crate) async fn partition_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    ds: Value,
    parts: Value,
    index: Value,
) -> BuiltinResult<RootedValue> {
    const PARTITION: &str = "partition";
    outputs(requested, 1, PARTITION)?;
    let parts = positive(&parts, PARTITION, "n")?;
    let index = positive(&index, PARTITION, "index")? - 1;
    if index >= parts {
        return Err(fail(PARTITION, "index exceeds the number of partitions"));
    }
    let total = observation_count(runtime.as_ref(), &ds, PARTITION).await?;
    let extra = total % parts;
    let size = total / parts;
    let start = index * size + index.min(extra);
    let end = start + size + usize::from(index < extra);
    select(
        runtime.as_ref(),
        &ds,
        (start as u64..end as u64).collect(),
        PARTITION,
    )
    .await
}

#[runtime_builtin(
    name = "datastore.subset",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::datastores"
)]
pub(crate) async fn subset_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    ds: Value,
    indices: Value,
) -> BuiltinResult<RootedValue> {
    const SUBSET: &str = "subset";
    outputs(requested, 1, SUBSET)?;
    let total = observation_count(runtime.as_ref(), &ds, SUBSET).await?;
    let selected = match &indices {
        Value::LogicalArray(mask) => {
            if mask.data.len() != total {
                return Err(fail(
                    SUBSET,
                    "logical indices must have one element per observation",
                ));
            }
            mask.data
                .iter()
                .enumerate()
                .filter(|(_, &flag)| flag != 0)
                .map(|(index, _)| index as u64)
                .collect()
        }
        other => {
            let numbers = call(None, "double", std::slice::from_ref(other)).await?;
            let numbers: Vec<f64> = match &numbers {
                Value::Num(n) => vec![*n],
                Value::Tensor(t) => t.as_f64_slice().map(<[f64]>::to_vec).unwrap_or_default(),
                _ => return Err(fail(SUBSET, "indices must be numeric or logical")),
            };
            numbers
                .into_iter()
                .map(|n| {
                    if n >= 1.0 && n.fract() == 0.0 && (n as usize) <= total {
                        Ok(n as u64 - 1)
                    } else {
                        Err(fail(
                            SUBSET,
                            "indices must be integers from 1 to the number of observations",
                        ))
                    }
                })
                .collect::<BuiltinResult<Vec<_>>>()?
        }
    };
    select(runtime.as_ref(), &ds, selected, SUBSET).await
}

#[runtime_builtin(
    name = "datastore.countEachLabel",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::datastores"
)]
pub(crate) async fn count_each_label_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    ds: Value,
) -> BuiltinResult<Value> {
    const COUNT: &str = "countEachLabel";
    outputs(requested, 1, COUNT)?;
    let (handle, kind) = handle(&ds, COUNT)?;
    if kind != Kind::Image {
        return Err(fail(COUNT, "countEachLabel requires an ImageDatastore"));
    }
    let object = snapshot(handle, COUNT)?;
    image::count_each_label(runtime.as_ref(), &object).await
}

// ------------------------------------------------------- combine, transform

#[runtime_builtin(
    name = "combine",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::datastores"
)]
pub(crate) async fn combine_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    const COMBINE: &str = "combine";
    let mut stores = Vec::new();
    let mut roots = Vec::new();
    let mut sequential = false;
    let args = args.view().iter().cloned().collect::<Vec<Value>>();
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        if matches!(
            arg,
            Value::String(_) | Value::CharArray(_) | Value::StringArray(_)
        ) {
            let name = text(arg, COMBINE)?;
            if !name.eq_ignore_ascii_case("ReadOrder") || index + 1 >= args.len() {
                return Err(fail(COMBINE, format!("unknown option '{name}'")));
            }
            let order = text(&args[index + 1], COMBINE)?.to_ascii_lowercase();
            sequential = match order.as_str() {
                "associated" => false,
                "sequential" => true,
                _ => {
                    return Err(fail(
                        COMBINE,
                        "ReadOrder must be \"associated\" or \"sequential\"",
                    ))
                }
            };
            index += 2;
            continue;
        }
        let copy = match arg {
            Value::Object(object)
                if object
                    .class_name()
                    .is(runmat_builtins::ARRAY_DATASTORE_CLASS) =>
            {
                arg.clone()
            }
            _ => {
                let root = copy(runtime.as_ref(), arg, COMBINE)?;
                let value = root.value().clone();
                roots.push(root);
                value
            }
        };
        stores.push(copy);
        index += 1;
    }
    if stores.is_empty() {
        return Err(fail(COMBINE, "at least one datastore is required"));
    }
    let width = stores.len();
    let kind = if sequential {
        Kind::Sequential
    } else {
        Kind::Combined
    };
    let result = allocate(
        runtime.as_ref(),
        kind,
        vec![(UNDERLYING, cell(stores, 1, width)?)],
    );
    drop(roots);
    result
}

#[runtime_builtin(
    name = "transform",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::datastores"
)]
pub(crate) async fn transform_builtin(
    runtime: Option<RuntimeContext>,
    ds: Value,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    const TRANSFORM: &str = "transform";
    let args = args.view().iter().cloned().collect::<Vec<Value>>();
    let mut functions = Vec::new();
    let mut include_info = false;
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        if matches!(
            arg,
            Value::String(_) | Value::CharArray(_) | Value::StringArray(_)
        ) {
            let name = text(arg, TRANSFORM)?;
            if !name.eq_ignore_ascii_case("IncludeInfo") || index + 1 >= args.len() {
                return Err(fail(TRANSFORM, format!("unknown option '{name}'")));
            }
            include_info = crate::builtins::deep_learning::logical_scalar(
                &args[index + 1],
                TRANSFORM,
                "IncludeInfo",
            )?;
            index += 2;
            continue;
        }
        if arg.callable_instance_key().is_none() {
            return Err(fail(
                TRANSFORM,
                "transform functions must be function handles",
            ));
        }
        functions.push(crate::canonicalize_callback_handle_for_semantic_resolution(
            arg.clone(),
        )?);
        index += 1;
    }
    if functions.is_empty() {
        return Err(fail(TRANSFORM, "a transform function is required"));
    }
    if include_info {
        return Err(fail(
            TRANSFORM,
            "IncludeInfo=true is not supported yet; the transform receives the data only",
        ));
    }
    let mut roots = Vec::new();
    let underlying = match &ds {
        Value::Object(object)
            if object
                .class_name()
                .is(runmat_builtins::ARRAY_DATASTORE_CLASS) =>
        {
            ds.clone()
        }
        _ => {
            let root = copy(runtime.as_ref(), &ds, TRANSFORM)?;
            let value = root.value().clone();
            roots.push(root);
            value
        }
    };
    let width = functions.len();
    let result = allocate(
        runtime.as_ref(),
        Kind::Transformed,
        vec![
            (UNDERLYING, cell(vec![underlying], 1, 1)?),
            (TRANSFORMS, cell(functions, 1, width)?),
            (INCLUDE_INFO, Value::Bool(false)),
        ],
    );
    drop(roots);
    result
}
