//! Session-owned mini-batch iteration over datastore sources.

mod options;
mod source;
mod stream;

use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
};

use runmat_builtins::MINIBATCHQUEUE_CLASS;
use runmat_gc::GcHandle;
use runmat_macros::runtime_builtin;
use runmat_types::MemberAccess;
use runmat_value::{HandleRef, IntValue, ObjectInstance, Value};

use crate::{
    builtins::{
        common::random,
        deep_learning::{arguments::DeepLearningObjectEdit, positive_usize, scalar_text},
    },
    context::RuntimeContext,
    execution::RootedValue,
    BuiltinResult, RuntimeError,
};

const FUNCTION: &str = "minibatchqueue";
const SOURCE: &str = "_Source";
const ORDER: &str = "_Order";
const CURSOR: &str = "_Cursor";
const OUTPUT_COUNT: &str = "_OutputCount";
const PENDING: &str = "_Pending";
const STREAM: &str = "_Stream";
const INTERNAL: &[&str] = &[SOURCE, ORDER, CURSOR, OUTPUT_COUNT, PENDING, STREAM];
const PUBLIC: &[&str] = &[
    "MiniBatchSize",
    "PartialMiniBatch",
    "MiniBatchFcn",
    "PreprocessingEnvironment",
    "OutputCast",
    "OutputAsDlarray",
    "MiniBatchFormat",
    "OutputEnvironment",
];
const MUTABLE: &[&str] = &[
    "PartialMiniBatch",
    "OutputEnvironment",
    "PreprocessingEnvironment",
];
const METHODS: &[&str] = &["hasdata", "next", "reset", "shuffle", "partition"];

fn fail(function: &'static str, message: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("{function}: {message}"))
        .with_builtin(function)
        .with_identifier("RunMat:minibatchqueue:InvalidInput")
        .build()
}

fn unsupported(function: &'static str, message: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("{function}: {message}"))
        .with_builtin(function)
        .with_identifier("RunMat:minibatchqueue:Unsupported")
        .build()
}

fn no_data() -> RuntimeError {
    crate::build_runtime_error("next: the mini-batch queue has no data")
        .with_builtin("next")
        .with_identifier("RunMat:minibatchqueue:NoData")
        .build()
}

fn register_class() {
    crate::class_registry::ClassRegistration::new(MINIBATCHQUEUE_CLASS).ensure(|| {
        let mut properties = HashMap::new();
        for &name in PUBLIC.iter().chain(INTERNAL) {
            let get_access = if INTERNAL.contains(&name) {
                MemberAccess::Private
            } else {
                MemberAccess::Public
            };
            let set_access = if MUTABLE.contains(&name) {
                MemberAccess::Public
            } else {
                MemberAccess::Private
            };
            properties.insert(
                name.into(),
                crate::class_registry::RuntimeProperty {
                    display: None,
                    name: name.into(),
                    is_static: false,
                    is_constant: false,
                    is_dependent: false,
                    get_access,
                    set_access,
                    default_value: None,
                },
            );
        }
        let methods = METHODS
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
                        function_name: name.into(),
                        implicit_class_argument: None,
                        role: runmat_types::ClassMethodRole::Ordinary,
                    },
                )
            })
            .collect();
        crate::class_registry::register_builtin_class(
            MINIBATCHQUEUE_CLASS,
            crate::class_registry::RuntimeClass {
                display: None,
                name: MINIBATCHQUEUE_CLASS.owned(),
                parent: Some(runmat_types::standard::HANDLE.owned()),
                properties,
                methods,
                events: Default::default(),
            },
        );
    });
}

thread_local! {
    // A preprocessing callback may invoke queue methods in the same session.
    // It cannot consume this queue's staged batch twice or reset that cursor.
    static ACTIVE: RefCell<HashSet<GcHandle>> = RefCell::new(HashSet::new());
}

struct ActiveBatch(GcHandle);

impl ActiveBatch {
    fn ensure_idle(queue: &HandleRef, function: &'static str) -> BuiltinResult<()> {
        if ACTIVE.with(|active| active.borrow().contains(&queue.target)) {
            return Err(fail(
                function,
                "queue mutation during batch preprocessing is not allowed",
            ));
        }
        Ok(())
    }

    fn begin(queue: &HandleRef) -> BuiltinResult<Self> {
        Self::ensure_idle(queue, "next")?;
        ACTIVE.with(|active| active.borrow_mut().insert(queue.target));
        Ok(Self(queue.target))
    }
}

impl Drop for ActiveBatch {
    fn drop(&mut self) {
        ACTIVE.with(|active| active.borrow_mut().remove(&self.0));
    }
}

fn handle<'a>(queue: &'a Value, function: &'static str) -> BuiltinResult<&'a HandleRef> {
    match queue {
        Value::HandleObject(queue)
            if queue.class_name == MINIBATCHQUEUE_CLASS && crate::is_handle_valid(queue) =>
        {
            Ok(queue)
        }
        _ => Err(fail(function, "expected a valid minibatchqueue handle")),
    }
}

fn snapshot(queue: &HandleRef, function: &'static str) -> BuiltinResult<ObjectInstance> {
    runmat_gc::gc_with_value(&queue.target, |value| match value {
        Value::Object(object) if object.class_name().is(MINIBATCHQUEUE_CLASS) => Ok(object.clone()),
        _ => Err(fail(function, "queue no longer owns its source")),
    })
    .map_err(|error| fail(function, error))?
}

fn publish_cursor(
    queue: &HandleRef,
    function: &'static str,
    cursor: usize,
    order: Option<Value>,
) -> BuiltinResult<()> {
    let mut changes = vec![(CURSOR, number(cursor))];
    changes.extend(order.map(|order| (ORDER, order)));
    publish(queue, function, changes)
}

fn publish(
    queue: &HandleRef,
    function: &'static str,
    changes: Vec<(&'static str, Value)>,
) -> BuiltinResult<()> {
    // Keep writes performed by a user callback to mutable properties. The
    // private cursor, order and pending observations change only at this
    // publication boundary.
    if !crate::is_handle_valid(queue) {
        return Err(fail(function, "queue was invalidated during preprocessing"));
    }
    let mut replacement = snapshot(queue, function)?;
    for (name, value) in changes {
        replacement.replace_dl_property(name, value)?;
    }
    runmat_gc::gc_with_value_mut(&queue.target, |target| *target = Value::Object(replacement))
        .map_err(|error| fail(function, error))
}

/// Whether the queue reads a custom datastore that is not subsettable as a
/// stream, and that datastore.
fn streamed<'a>(
    object: &'a ObjectInstance,
    function: &'static str,
) -> BuiltinResult<Option<&'a Value>> {
    if !matches!(object.property(STREAM), Some(Value::Bool(true))) {
        return Ok(None);
    }
    object
        .property(SOURCE)
        .map(Some)
        .ok_or_else(|| fail(function, "queue is missing the source"))
}

fn refuse_stream(function: &'static str) -> RuntimeError {
    unsupported(
        function,
        format!("to {function} a minibatchqueue of a custom datastore, the datastore must derive from matlab.io.datastore.Subsettable"),
    )
}

fn gc_queue(object: Value, runtime: Option<&RuntimeContext>) -> BuiltinResult<RootedValue> {
    let root = runmat_gc::gc_allocate_rooted(object).map_err(|error| fail(FUNCTION, error))?;
    RootedValue::in_optional_context(
        Value::HandleObject(HandleRef {
            class_name: MINIBATCHQUEUE_CLASS.into(),
            target: root.handle(),
            valid: true,
        }),
        runtime,
    )
}

fn number(value: usize) -> Value {
    Value::Int(IntValue::U64(value as u64))
}

fn stored(object: &ObjectInstance, name: &str, function: &'static str) -> BuiltinResult<usize> {
    match object.property(name) {
        Some(Value::Int(IntValue::U64(value))) => {
            usize::try_from(*value).map_err(|error| fail(function, error))
        }
        _ => Err(fail(function, format!("queue has invalid {name} storage"))),
    }
}

fn outputs(
    requested: Option<usize>,
    available: usize,
    function: &'static str,
) -> BuiltinResult<usize> {
    let count = requested.unwrap_or(usize::from(available != 0));
    if count > available {
        return Err(fail(
            function,
            format!("queue call supports at most {available} outputs"),
        ));
    }
    Ok(count)
}

fn admit_cancellation(
    runtime: Option<&RuntimeContext>,
    function: &'static str,
) -> BuiltinResult<()> {
    if let Some(runtime) = runtime.filter(|runtime| runtime.is_cancelled()) {
        Err(
            crate::build_runtime_error(format!("{function}: queue operation was cancelled"))
                .with_identifier(format!("{}:Cancelled", runtime.error_namespace()))
                .build(),
        )
    } else {
        Ok(())
    }
}

#[runtime_builtin(
    name = "minibatchqueue",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::sequences"
)]
pub(super) async fn minibatchqueue_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    datastore: Value,
    mut rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    outputs(requested, 1, FUNCTION)?;
    // The queue reads the datastore only as it needs mini-batches. A custom
    // datastore that is not subsettable is read as a stream (see `stream`):
    // its first read is kept to learn its variables. Other sources are read
    // by observation index.
    let custom = crate::builtins::table::builtins::datastores::custom::custom(&datastore);
    let streamed = custom.as_ref().is_some_and(|custom| !custom.subsettable);
    let (observations, variables, pending) = if streamed {
        crate::builtins::table::builtins::datastores::custom::reset(runtime.as_ref(), &datastore)
            .await?;
        let mut rows = Vec::new();
        stream::fill(runtime.as_ref(), &datastore, &mut rows, 1, FUNCTION).await?;
        (0, rows.first().map(Vec::len), rows)
    } else {
        let dataset = source::Dataset::admit(&datastore, runtime.as_ref(), FUNCTION).await?;
        let variables = dataset.variables(runtime.as_ref()).await?;
        (dataset.count(), variables, Vec::new())
    };
    // Without numOutputs the queue has one output per datastore variable.
    let descriptor = runmat_builtins::builtin_catalog_entry_by_name(FUNCTION)
        .expect("registered queue constructor")
        .descriptor;
    let total = rest.len() + 1;
    let (prefix, names) = [1, 2]
        .into_iter()
        .find_map(|prefix| {
            descriptor
                .option_names(prefix, total)
                .map(|names| (prefix, names))
        })
        .ok_or_else(|| fail(FUNCTION, "expected name-value pairs"))?;
    let count = if prefix == 1 {
        variables.unwrap_or(1)
    } else {
        let count = rest.pop_front().expect("optional output count");
        positive_usize(&count, FUNCTION, "numOutputs")?
    };
    let options = options::Options::parse(
        count,
        variables,
        names
            .map(|index| {
                let key = index - prefix;
                Ok((scalar_text(&rest[key], FUNCTION)?, rest[key + 1].clone()))
            })
            .collect::<BuiltinResult<Vec<_>>>()?,
    )?;
    if custom.as_ref().is_some_and(|custom| !custom.subsettable)
        && matches!(options.environment.as_str(), "background" | "parallel")
    {
        return Err(unsupported(
            FUNCTION,
            "to use the \"background\" or \"parallel\" PreprocessingEnvironment, a custom datastore must derive from matlab.io.datastore.Subsettable",
        ));
    }
    let mut properties = options.property_values()?;
    let order = source::ordered(observations)?;
    properties.extend([
        (SOURCE, datastore),
        (ORDER, order),
        (CURSOR, number(0)),
        (OUTPUT_COUNT, number(count)),
        (PENDING, stream::rows_value(pending)?),
        (STREAM, Value::Bool(streamed)),
        (crate::HANDLE_VALID_FLAG_PROPERTY, Value::Bool(true)),
    ]);
    admit_cancellation(runtime.as_ref(), FUNCTION)?;
    register_class();
    let object = crate::execution::object::construct_object_from_borrowed_fields(
        runtime.as_ref(),
        MINIBATCHQUEUE_CLASS.display_name(),
        properties.iter().map(|(name, value)| (*name, value)),
    )?;
    object.with_owned(|value| gc_queue(value, runtime.as_ref()))
}

fn order<'a>(object: &'a ObjectInstance, function: &'static str) -> BuiltinResult<&'a [u64]> {
    match object.property(ORDER) {
        Some(Value::Tensor(tensor)) => match tensor.integer_storage() {
            Some(runmat_value::IntegerStorage::U64(order)) => Ok(order),
            _ => Err(fail(function, "queue order is not a uint64 vector")),
        },
        _ => Err(fail(function, "queue is missing its observation order")),
    }
}

fn remaining(
    object: &ObjectInstance,
    opt: &options::Options,
    function: &'static str,
) -> BuiltinResult<std::ops::Range<usize>> {
    let total = order(object, function)?.len();
    let cursor = stored(object, CURSOR, function)?;
    let remaining = total
        .checked_sub(cursor)
        .ok_or_else(|| fail(function, "queue cursor is out of range"))?;
    let count = if opt.discard && remaining < opt.batch_size {
        0
    } else {
        remaining.min(opt.batch_size)
    };
    Ok(cursor..cursor + count)
}

#[runtime_builtin(
    name = "hasdata",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::sequences"
)]
pub(super) async fn minibatchqueue_hasdata_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    queue: Value,
) -> BuiltinResult<Value> {
    outputs(requested, 1, "hasdata")?;
    let queue = handle(&queue, "hasdata")?;
    let snapshot = snapshot(queue, "hasdata")?;
    let opts =
        options::Options::from_object(&snapshot, stored(&snapshot, OUTPUT_COUNT, "hasdata")?)?;
    if let Some(ds) = streamed(&snapshot, "hasdata")? {
        // Read ahead until a mini-batch is available; the observations
        // stay pending for next.
        ActiveBatch::ensure_idle(queue, "hasdata")?;
        let mut rows = stream::value_rows(snapshot.property(PENDING), "hasdata")?;
        stream::fill(runtime.as_ref(), ds, &mut rows, opts.batch_size, "hasdata").await?;
        let available = if opts.discard {
            rows.len() >= opts.batch_size
        } else {
            !rows.is_empty()
        };
        publish(queue, "hasdata", vec![(PENDING, stream::rows_value(rows)?)])?;
        return Ok(Value::Bool(available));
    }
    Ok(Value::Bool(
        !remaining(&snapshot, &opts, "hasdata")?.is_empty(),
    ))
}

#[runtime_builtin(
    name = "next",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::sequences"
)]
pub(super) async fn minibatchqueue_next_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    queue: Value,
) -> BuiltinResult<RootedValue> {
    const NEXT: &str = "next";
    let queue = handle(&queue, NEXT)?;
    let snapshot = snapshot(queue, NEXT)?;
    let count = stored(&snapshot, OUTPUT_COUNT, NEXT)?;
    let requested = outputs(requested, count, NEXT)?;
    let options = options::Options::from_object(&snapshot, count)?;
    if let Some(ds) = streamed(&snapshot, NEXT)? {
        let _active = ActiveBatch::begin(queue)?;
        admit_cancellation(runtime.as_ref(), NEXT)?;
        let mut rows = stream::value_rows(snapshot.property(PENDING), NEXT)?;
        stream::fill(runtime.as_ref(), ds, &mut rows, options.batch_size, NEXT).await?;
        let take = if options.discard && rows.len() < options.batch_size {
            0
        } else {
            rows.len().min(options.batch_size)
        };
        // Observations already read stay pending if preprocessing fails.
        publish(
            queue,
            NEXT,
            vec![(PENDING, stream::rows_value(rows.clone())?)],
        )?;
        if take == 0 {
            return Err(no_data());
        }
        let rest = rows.split_off(take);
        let output = source::prepare(rows, options, requested, runtime.as_ref()).await?;
        admit_cancellation(runtime.as_ref(), NEXT)?;
        publish(queue, NEXT, vec![(PENDING, stream::rows_value(rest)?)])?;
        return Ok(output);
    }
    let batch = remaining(&snapshot, &options, NEXT)?;
    if batch.is_empty() {
        return Err(no_data());
    }
    let _active = ActiveBatch::begin(queue)?;
    admit_cancellation(runtime.as_ref(), NEXT)?;
    let data = snapshot
        .property(SOURCE)
        .ok_or_else(|| fail(NEXT, "queue is missing the source"))?;
    let data = source::Dataset::admit(data, runtime.as_ref(), NEXT).await?;
    let selected = data
        .select(&order(&snapshot, NEXT)?[batch.clone()], runtime.as_ref())
        .await?;
    let output = source::prepare(selected, options, requested, runtime.as_ref()).await?;
    admit_cancellation(runtime.as_ref(), NEXT)?;
    publish_cursor(queue, NEXT, batch.end, None)?;
    Ok(output)
}

#[runtime_builtin(
    name = "reset",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::sequences"
)]
pub(super) async fn minibatchqueue_reset_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    queue: Value,
) -> BuiltinResult<Value> {
    outputs(requested, 0, "reset")?;
    let queue = handle(&queue, "reset")?;
    ActiveBatch::ensure_idle(queue, "reset")?;
    let snapshot = snapshot(queue, "reset")?;
    if let Some(ds) = streamed(&snapshot, "reset")? {
        crate::builtins::table::builtins::datastores::custom::reset(runtime.as_ref(), ds).await?;
        publish(
            queue,
            "reset",
            vec![(PENDING, stream::rows_value(Vec::new())?)],
        )?;
        return Ok(Value::output_list(Vec::new()));
    }
    publish_cursor(queue, "reset", 0, None)?;
    Ok(Value::output_list(Vec::new()))
}

#[runtime_builtin(
    name = "shuffle",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::sequences"
)]
pub(super) async fn minibatchqueue_shuffle_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    queue: Value,
) -> BuiltinResult<Value> {
    const SHUFFLE: &str = "shuffle";
    outputs(requested, 0, SHUFFLE)?;
    let queue = handle(&queue, SHUFFLE)?;
    admit_cancellation(runtime.as_ref(), SHUFFLE)?;
    let mut turn = random::acquire_turn(runtime.as_ref(), SHUFFLE).await?;
    ActiveBatch::ensure_idle(queue, SHUFFLE)?;
    let snapshot = snapshot(queue, SHUFFLE)?;
    if streamed(&snapshot, SHUFFLE)?.is_some() {
        return Err(refuse_stream(SHUFFLE));
    }
    let mut observations = order(&snapshot, SHUFFLE)?.to_vec();
    let count = observations.len();
    let offsets = random::generate_permutation_offsets(&mut turn, count, count)?;
    for (index, offset) in offsets.into_iter().enumerate() {
        observations.swap(index, index + offset);
    }
    publish_cursor(queue, SHUFFLE, 0, Some(source::order_tensor(observations)?))?;
    Ok(Value::output_list(Vec::new()))
}

#[runtime_builtin(
    name = "partition",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::sequences"
)]
pub(super) async fn minibatchqueue_partition_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    queue: Value,
    parts: Value,
    index: Value,
) -> BuiltinResult<RootedValue> {
    const PARTITION: &str = "partition";
    outputs(requested, 1, PARTITION)?;
    let queue = handle(&queue, PARTITION)?;
    let mut snapshot = snapshot(queue, PARTITION)?;
    if streamed(&snapshot, PARTITION)?.is_some() {
        return Err(refuse_stream(PARTITION));
    }
    let parts = positive_usize(&parts, PARTITION, "numParts")?;
    let index = positive_usize(&index, PARTITION, "indx")? - 1;
    if index >= parts {
        return Err(fail(PARTITION, "partition index exceeds numParts"));
    }
    let observations = order(&snapshot, PARTITION)?;
    let extra = observations.len() % parts;
    let size = observations.len() / parts;
    let start = index * size + index.min(extra);
    let end = start + size + usize::from(index < extra);
    let part = source::order_tensor(observations[start..end].to_vec())?;
    snapshot.replace_dl_property(ORDER, part)?;
    snapshot.replace_dl_property(CURSOR, number(0))?;
    admit_cancellation(runtime.as_ref(), PARTITION)?;
    gc_queue(Value::Object(snapshot), runtime.as_ref())
}
