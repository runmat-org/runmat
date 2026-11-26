//! Session-owned host tall sources and their explicit evaluation boundary.

use super::super::prelude::{FILE_DATASTORE_CLASS, PARQUET_DATASTORE_CLASS};
use runmat_builtins::ARRAY_DATASTORE_CLASS;
use runmat_macros::runtime_builtin;
use runmat_types::{standard, StaticClassIdentity};
use runmat_value::{
    DeferredFileDatastoreOperation, DeferredTallEvaluation, DeferredTallInput, DeferredTallPlan,
    DeferredTallStep, DeferredTallUnary, ObjectInstance, Value,
};

use crate::context::{
    host_allocation::{host_allocation_runtime_error, CapturedHostAllocation},
    RuntimeContext,
};
use crate::execution::RootedValue;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

mod file_datastore;
#[cfg(not(target_arch = "wasm32"))]
mod file_set;
#[cfg(not(target_arch = "wasm32"))]
pub(super) use file_set::prepare_parquet_input;
pub(in crate::builtins::table) mod input;
#[cfg(not(target_arch = "wasm32"))]
pub(super) mod parquet_datastore;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use parquet_datastore::{
    needs_prepared_store, prepare_metadata_store, rewind_read_size_store, scalar_store_rewinds,
};
pub(crate) mod read_all;
mod suffix;

pub(crate) async fn try_read_parquet_metadata(
    runtime: Option<&RuntimeContext>,
    object: &ObjectInstance,
    handle: &runmat_value::HandleRef,
    field: &str,
) -> Option<BuiltinResult<crate::execution::RootedValue>> {
    let field = match field {
        "Files" => "Files",
        "Folders" => "Folders",
        "VariableNames" => "VariableNames",
        "SelectedVariableNames" => "SelectedVariableNames",
        _ => return None,
    };
    if !object.is_class(PARQUET_DATASTORE_CLASS) || object.parquet_datastore_cursor().is_none() {
        return None;
    }
    #[cfg(not(target_arch = "wasm32"))]
    return Some(match field {
        "Files" | "Folders" => {
            parquet_datastore::read_inventory_property(runtime, handle, field).await
        }
        _ => parquet_datastore::read_variable_property(runtime, handle, field).await,
    });
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (runtime, handle);
        Some(Err(parquet_native_required(field)))
    }
}

#[runtime_builtin(
    name = "parquetDatastore.read",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::tall"
)]
pub(crate) async fn parquet_read_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    receiver: Value,
) -> BuiltinResult<crate::execution::RootedValue> {
    #[cfg(not(target_arch = "wasm32"))]
    return parquet_datastore::cursor::methods::read(runtime, requested, receiver).await;
    #[cfg(target_arch = "wasm32")]
    {
        drop((runtime, requested, receiver));
        Err(parquet_native_required("read"))
    }
}

#[runtime_builtin(
    name = "parquetDatastore.hasdata",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::tall"
)]
pub(crate) async fn parquet_hasdata_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    receiver: Value,
) -> BuiltinResult<Value> {
    #[cfg(not(target_arch = "wasm32"))]
    return parquet_datastore::cursor::methods::has_data(runtime, requested, receiver).await;
    #[cfg(target_arch = "wasm32")]
    {
        drop((runtime, requested, receiver));
        Err(parquet_native_required("hasdata"))
    }
}

#[runtime_builtin(
    name = "parquetDatastore.preview",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::tall"
)]
pub(crate) async fn parquet_preview_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    receiver: Value,
) -> BuiltinResult<crate::execution::RootedValue> {
    #[cfg(not(target_arch = "wasm32"))]
    return parquet_datastore::cursor::methods::preview(runtime, requested, receiver).await;
    #[cfg(target_arch = "wasm32")]
    {
        drop((runtime, requested, receiver));
        Err(parquet_native_required("preview"))
    }
}

#[runtime_builtin(
    name = "parquetDatastore.reset",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::tall"
)]
pub(crate) async fn parquet_reset_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    receiver: Value,
) -> BuiltinResult<Value> {
    #[cfg(not(target_arch = "wasm32"))]
    return parquet_datastore::cursor::methods::reset(runtime, requested, receiver).await;
    #[cfg(target_arch = "wasm32")]
    {
        drop((runtime, requested, receiver));
        Err(parquet_native_required("reset"))
    }
}

#[cfg(target_arch = "wasm32")]
fn parquet_native_required(caller: &'static str) -> RuntimeError {
    error(
        caller,
        "RunMat:parquetDatastore:NativeHostRequired",
        "Parquet datastore cursor methods require a native host",
    )
}

#[runtime_builtin(
    name = "tall",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::tall"
)]
pub(crate) fn tall_builtin(runtime: Option<RuntimeContext>, source: Value) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::TALL_DESCRIPTOR,
        &runmat_builtins::TALL_TOO_MANY_OUTPUTS,
        "tall",
    )?;
    let (runtime, captured) = require_unbounded_session(runtime.as_ref(), "tall")?;
    if let Value::Object(descriptor) = &source {
        if descriptor.is_class(FILE_DATASTORE_CLASS) {
            let plan = file_datastore::capture(runtime, &captured, descriptor.clone())?;
            return publish_plan(runtime, &captured, plan);
        }
    }
    if matches!(&source, Value::HandleObject(handle) if handle.class_name.is(PARQUET_DATASTORE_CLASS))
    {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let plan = parquet_datastore::capture(runtime, &captured, &source)?;
            return publish_plan(runtime, &captured, plan);
        }
        #[cfg(target_arch = "wasm32")]
        return Err(error(
            "tall",
            "RunMat:tall:UnsupportedSource",
            "Parquet datastore decoding requires a native host",
        ));
    }
    let datastore =
        matches!(&source, Value::Object(object) if object.is_class(ARRAY_DATASTORE_CLASS));
    let (data, partition_rows) = if datastore {
        let Value::Object(descriptor) = &source else {
            unreachable!("checked ArrayDatastore receiver");
        };
        let (data, read_size) = datastore_data(runtime, descriptor)?;
        (data, Some(read_size))
    } else {
        (&source, None)
    };
    let class = source_class(data).ok_or_else(|| {
        error(
            "tall",
            "RunMat:tall:UnsupportedSource",
            "expected a host array, table, timetable, or a row-wise arrayDatastore over one of those sources with OutputType='same'",
        )
    })?;
    if let Value::Object(object) = data {
        super::super::object::validate_tabular_geometry(object)?;
    }
    // The builtin argument already owns the source roots. Validate the
    // retained edge before attaching it to a new immutable object generation.
    runmat_value::validate_no_transient_sequence(&source).map_err(|error| {
        crate::runtime_error::semantic_error_with_source(
            "RunMat:tall:InvalidSource",
            "tall: cannot retain a transient array source",
            error,
        )
    })?;
    captured
        .check(runtime)
        .map_err(|source| allocation_error(runtime, "tall", source))?;
    let plan = if let Some(read_size) = partition_rows {
        DeferredTallPlan::whole_row_array_datastore(
            runtime.session_lease(),
            source,
            class,
            read_size,
        )
    } else {
        DeferredTallPlan::in_memory(runtime.session_lease(), source, class)
    };
    publish_plan(runtime, &captured, plan)
}

fn publish_plan(
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
    plan: DeferredTallPlan,
) -> BuiltinResult<Value> {
    let object = ObjectInstance::new(standard::TALL.display_name()).with_deferred_tall(plan);
    let rooted = crate::execution::RootedValue::in_captured_context(
        Value::Object(object),
        runtime,
        captured,
    )?;
    Ok(rooted.into_value_and_lease().0)
}

fn datastore_data<'a>(
    runtime: &RuntimeContext,
    descriptor: &'a ObjectInstance,
) -> BuiltinResult<(&'a Value, std::num::NonZeroUsize)> {
    let unsupported = || {
        error(
            "tall",
            "RunMat:tall:UnsupportedSource",
            "arrayDatastore must be a built-in row-wise descriptor with OutputType='same'",
        )
    };
    let issuance = crate::class_registry::issue_builtin_class_in_context(
        runtime,
        &ARRAY_DATASTORE_CLASS.owned(),
    )
    .ok_or_else(unsupported)?;
    if descriptor.selected_class().is_some()
        || descriptor.has_native_payload()
        || descriptor.dynamic_property_count() != 0
        || descriptor.property_count() != 4
        || !matches!(descriptor.property("OutputType"), Some(Value::String(text)) if text.as_str() == Some("same"))
    {
        return Err(unsupported());
    }
    let read_size = descriptor.property("ReadSize").ok_or_else(unsupported)?;
    let dimension = descriptor
        .property("IterationDimension")
        .ok_or_else(unsupported)?;
    let read_size =
        super::constructors::array_datastore_positive_double_integer(read_size, "ReadSize")
            .map_err(|_| unsupported())
            .and_then(|size| std::num::NonZeroUsize::new(size).ok_or_else(unsupported))?;
    if super::constructors::array_datastore_positive_double_integer(dimension, "IterationDimension")
        .map_err(|_| unsupported())?
        != 1
        || !issuance.is_current_in_context(runtime)
    {
        return Err(unsupported());
    }
    let data = descriptor.property("Data").ok_or_else(unsupported)?;
    if matches!(data, Value::Object(object) if object.selected_class().is_some()) {
        return Err(unsupported());
    }
    Ok((data, read_size))
}

fn source_class(source: &Value) -> Option<StaticClassIdentity> {
    match source {
        Value::Object(object) if super::is_tabular_object(object) => {
            // A table with device-backed data would require a placement
            // conversion. The in-memory plan retains host data only.
            if crate::dispatcher::value_contains_gpu(source) {
                return None;
            }
            if object.is_class(standard::TABLE) {
                return Some(standard::TABLE);
            }
            return Some(standard::TIMETABLE);
        }
        Value::Num(_)
        | Value::Int(_)
        | Value::Complex(_, _)
        | Value::Tensor(_)
        | Value::ComplexTensor(_)
        | Value::Bool(_)
        | Value::LogicalArray(_) => {}
        Value::String(_) | Value::StringArray(_) => return Some(standard::STRING),
        Value::CharArray(_) => return Some(standard::CHAR),
        Value::Cell(_) => return Some(standard::CELL),
        _ => return None,
    }
    let actual = crate::builtins::introspection::class_identity::class_name_view(source);
    [
        standard::DOUBLE,
        standard::SINGLE,
        standard::INT8,
        standard::UINT8,
        standard::INT16,
        standard::UINT16,
        standard::INT32,
        standard::UINT32,
        standard::INT64,
        standard::UINT64,
        standard::LOGICAL,
    ]
    .into_iter()
    .find(|class| class.display_name() == actual)
}

pub(crate) async fn gather_tall(
    runtime: Option<&RuntimeContext>,
    value: &Value,
) -> Result<Option<RootedValue>, RuntimeError> {
    let Value::Object(object) = value else {
        return Ok(None);
    };
    if !object.is_class(standard::TALL) {
        return Ok(None);
    }
    let (runtime, captured) = require_unbounded_session(runtime, "gather")?;
    let source =
        crate::execution::RootedValue::in_captured_context(value.clone(), runtime, &captured)?;
    let Value::Object(object) = source.value() else {
        unreachable!("rooted object")
    };
    let plan = object.deferred_tall().ok_or_else(|| {
        error(
            "gather",
            "RunMat:tall:MissingPlan",
            "the tall value has no deferred execution plan",
        )
    })?;
    let prepared = plan
        .evaluation_in(&runtime.session_lease())
        .ok_or_else(|| {
            error(
                "gather",
                "RunMat:tall:WrongSession",
                "the tall value belongs to a different or ended execution session",
            )
        })?;
    captured
        .check(runtime)
        .map_err(|source| allocation_error(runtime, "gather", source))?;
    let materialized = match prepared {
        DeferredTallEvaluation::Borrowed(value) => {
            crate::execution::RootedValue::in_captured_context(value.clone(), runtime, &captured)?
        }
        DeferredTallEvaluation::Logical(value) => {
            crate::execution::RootedValue::in_captured_context(
                Value::Bool(value),
                runtime,
                &captured,
            )?
        }
        DeferredTallEvaluation::RowSuffix { source, count } => {
            let suffix = super::selectors::select_tail_rows(Some(runtime), source.clone(), count)?;
            crate::execution::RootedValue::in_captured_context(suffix, runtime, &captured)?
        }
        DeferredTallEvaluation::FileDatastore {
            descriptor,
            input_generation,
            locations,
            builtin_reader,
            operation,
        } => {
            runtime
                .scope(file_datastore::evaluate(
                    runtime,
                    &captured,
                    descriptor,
                    input_generation,
                    locations,
                    builtin_reader,
                    operation,
                ))
                .await?
        }
        DeferredTallEvaluation::Pipeline {
            input,
            steps,
            extract_selectors,
            partition_rows,
        } => {
            use crate::unary_arithmetic::{evaluate_in_context, UnaryArithmeticOperation};
            use std::{future::Future, task::Poll};

            let source = match input {
                DeferredTallInput::Borrowed(value) => value.clone(),
                DeferredTallInput::Logical(value) => Value::Bool(value),
            };
            let mut result = RootedValue::in_captured_context(source, runtime, &captured)?;
            let check = || {
                captured
                    .check(runtime)
                    .map_err(|err| allocation_error(runtime, "gather", err))
            };
            for step in steps {
                check()?;
                result = match step {
                    DeferredTallStep::RowSuffix(count) => {
                        let selected = super::selectors::select_tail_rows(
                            Some(runtime),
                            result.value().clone(),
                            *count,
                        )?;
                        RootedValue::in_captured_context(selected, runtime, &captured)?
                    }
                    DeferredTallStep::Unary(operation) => {
                        let operation = match operation {
                            DeferredTallUnary::Plus => UnaryArithmeticOperation::Plus,
                            DeferredTallUnary::Minus => UnaryArithmeticOperation::Minus,
                        };
                        let mut future = std::pin::pin!(evaluate_in_context(
                            Some(runtime),
                            operation,
                            result.value().clone(),
                        ));
                        std::future::poll_fn(|cx| {
                            if let Err(error) = check() {
                                return Poll::Ready(Err(error));
                            }
                            future.as_mut().poll(cx).map(|output| check().and(output))
                        })
                        .await?
                    }
                    DeferredTallStep::CountText {
                        selector,
                        ignore_case,
                    } => {
                        let pattern = extract_selectors.get(*selector).ok_or_else(|| {
                            error(
                                "gather",
                                "RunMat:tall:MissingPlan",
                                "the count step has no retained pattern",
                            )
                        })?;
                        let mut args = vec![result.value().clone(), pattern.as_ref().clone()];
                        if *ignore_case {
                            args.push(Value::from("IgnoreCase"));
                            args.push(Value::Bool(true));
                        }
                        let counting =
                            crate::call_builtin_async_in_context(runtime, "count", &args);
                        crate::execution::await_fenced_operation(
                            runtime,
                            captured.cancellation_token(),
                            check,
                            counting,
                        )
                        .await?
                    }
                    DeferredTallStep::ExtractText(index) => {
                        let selector = extract_selectors.get(*index).ok_or_else(|| {
                            error(
                                "gather",
                                "RunMat:tall:MissingPlan",
                                "the extraction step has no retained selector",
                            )
                        })?;
                        let extraction =
                            crate::builtins::strings::transform::extract::extract_retained_rows(
                                runtime,
                                result.value(),
                                selector,
                                partition_rows,
                            );
                        let selected = crate::execution::await_fenced_operation(
                            runtime,
                            captured.cancellation_token(),
                            check,
                            extraction,
                        )
                        .await?;
                        RootedValue::in_captured_context(selected, runtime, &captured)?
                    }
                };
            }
            check()?;
            result
        }
        #[cfg(not(target_arch = "wasm32"))]
        DeferredTallEvaluation::ParquetDatastore {
            descriptor,
            input_generation,
            paths,
            suffix_rows,
        } => {
            runtime
                .scope(parquet_datastore::evaluate(
                    runtime,
                    &captured,
                    descriptor,
                    input_generation,
                    paths,
                    suffix_rows,
                ))
                .await?
        }
        #[cfg(target_arch = "wasm32")]
        DeferredTallEvaluation::ParquetDatastore { .. } => {
            return Err(error(
                "gather",
                "RunMat:tall:UnsupportedSource",
                "Parquet datastore decoding requires a native host",
            ));
        }
    };
    captured
        .check(runtime)
        .map_err(|source| allocation_error(runtime, "gather", source))?;
    Ok(Some(materialized))
}

/// `istabular` on a tall array returns a tall logical scalar, as other tall
/// type predicates do (MathWorks: istabular fully supports tall arrays;
/// isaUnderlying returns a tall logical). The plan's underlying class decides
/// the value, so the result plan retains no source data and gathering it
/// reads nothing.
pub(crate) fn istabular_tall(
    runtime: Option<&RuntimeContext>,
    object: &ObjectInstance,
) -> BuiltinResult<Value> {
    let (runtime, captured) = require_unbounded_session(runtime, "istabular")?;
    let plan = object.deferred_tall().ok_or_else(|| {
        error(
            "istabular",
            "RunMat:tall:MissingPlan",
            "the tall value has no deferred execution plan",
        )
    })?;
    let session = runtime.session_lease();
    if plan.evaluation_in(&session).is_none() {
        return Err(error(
            "istabular",
            "RunMat:tall:WrongSession",
            "the tall value belongs to a different or ended execution session",
        ));
    }
    let predicate = plan.is_tabular_plan().ok_or_else(|| {
        error(
            "istabular",
            "RunMat:tall:UnsupportedSource",
            "the tall value's underlying class is not known before evaluation",
        )
    })?;
    captured
        .check(runtime)
        .map_err(|source| allocation_error(runtime, "istabular", source))?;
    publish_plan(runtime, &captured, predicate)
}

/// `count` on a tall string or cellstr array returns a tall double array of
/// per-element counts (MathWorks: count fully supports tall arrays). The
/// pattern is retained in the plan and evaluated by the ordinary `count`
/// owner when the result is gathered.
pub(crate) fn count_tall(
    runtime: Option<&RuntimeContext>,
    object: &ObjectInstance,
    pattern: Value,
    ignore_case: bool,
) -> BuiltinResult<Value> {
    let (runtime, captured) = require_unbounded_session(runtime, "count")?;
    let plan = object.deferred_tall().ok_or_else(|| {
        error(
            "count",
            "RunMat:tall:MissingPlan",
            "the tall value has no deferred execution plan",
        )
    })?;
    let session = runtime.session_lease();
    if plan.evaluation_in(&session).is_none() {
        return Err(error(
            "count",
            "RunMat:tall:WrongSession",
            "the tall value belongs to a different or ended execution session",
        ));
    }
    runmat_value::validate_no_transient_sequence(&pattern).map_err(|source| {
        crate::runtime_error::semantic_error_with_source(
            "RunMat:count:InvalidArgument",
            "count: the deferred pattern cannot retain a transient value",
            source,
        )
    })?;
    let plan = plan
        .count_text_in(&session, pattern, ignore_case)
        .ok_or_else(|| {
            error(
                "count",
                "RunMat:tall:UnsupportedSource",
                "tall count requires retained string or cell text, or a row-wise arrayDatastore over such text",
            )
        })?;
    captured
        .check(runtime)
        .map_err(|source| allocation_error(runtime, "count", source))?;
    publish_plan(runtime, &captured, plan)
}

pub(crate) fn extract_tall(
    runtime: Option<&RuntimeContext>,
    object: &ObjectInstance,
    selector: Value,
) -> BuiltinResult<Value> {
    let (runtime, captured) = require_unbounded_session(runtime, "extract")?;
    let plan = object.deferred_tall().ok_or_else(|| {
        error(
            "extract",
            "RunMat:tall:MissingPlan",
            "the tall value has no deferred execution plan",
        )
    })?;
    let session = runtime.session_lease();
    if plan.evaluation_in(&session).is_none() {
        return Err(error(
            "extract",
            "RunMat:tall:WrongSession",
            "the tall value belongs to a different or ended execution session",
        ));
    }
    runmat_value::validate_no_transient_sequence(&selector).map_err(|source| {
        crate::runtime_error::semantic_error_with_source(
            "RunMat:extract:InvalidArgument",
            "extract: the deferred selector cannot retain a transient value",
            source,
        )
    })?;
    let plan = plan.extract_text_in(&session, selector).ok_or_else(|| {
        error(
            "extract",
            "RunMat:tall:UnsupportedSource",
            "tall extraction requires retained host text, a row-wise arrayDatastore over retained text, or an untransformed FileDatastore",
        )
    })?;
    captured
        .check(runtime)
        .map_err(|source| allocation_error(runtime, "extract", source))?;
    publish_plan(runtime, &captured, plan)
}

pub(crate) fn unary_tall(
    runtime: Option<&RuntimeContext>,
    object: &ObjectInstance,
    operation: DeferredTallUnary,
) -> BuiltinResult<RootedValue> {
    let caller = match operation {
        DeferredTallUnary::Plus => "uplus",
        DeferredTallUnary::Minus => "uminus",
    };
    let (runtime, captured) = require_unbounded_session(runtime, caller)?;
    let plan = object.deferred_tall().ok_or_else(|| {
        error(
            caller,
            "RunMat:tall:MissingPlan",
            "the tall value has no deferred execution plan",
        )
    })?;
    let session = runtime.session_lease();
    if matches!(
        plan.evaluation_in(&session),
        Some(DeferredTallEvaluation::FileDatastore { .. })
    ) {
        return Err(error(
            caller,
            "RunMat:tall:UnsupportedSource",
            "unary arithmetic is not supported for a tall file datastore source",
        ));
    }
    let plan = plan.unary_in(&session, operation).ok_or_else(|| {
        error(
            caller,
            "RunMat:tall:WrongSession",
            "the tall value belongs to a different or ended execution session",
        )
    })?;
    let value =
        Value::Object(ObjectInstance::new(standard::TALL.display_name()).with_deferred_tall(plan));
    RootedValue::in_captured_context(value, runtime, &captured)
}

pub(super) fn tail_tall(
    runtime: Option<&RuntimeContext>,
    object: &ObjectInstance,
    count: usize,
) -> BuiltinResult<Value> {
    let (runtime, captured) = require_unbounded_session(runtime, "tail")?;
    let plan = object.deferred_tall().ok_or_else(|| {
        error(
            "tail",
            "RunMat:tall:MissingPlan",
            "the tall value has no deferred execution plan",
        )
    })?;
    if matches!(
        plan.evaluation_in(&runtime.session_lease()),
        Some(DeferredTallEvaluation::FileDatastore {
            operation: DeferredFileDatastoreOperation::ExtractText(_),
            ..
        })
    ) {
        return Err(error(
            "tail",
            "RunMat:tall:UnsupportedSource",
            "tail cannot follow extraction from a tall file datastore",
        ));
    }
    let suffix = plan
        .row_suffix_in(&runtime.session_lease(), count)
        .ok_or_else(|| {
            error(
                "tail",
                "RunMat:tall:WrongSession",
                "the tall value belongs to a different or ended execution session",
            )
        })?;
    let value = Value::Object(
        ObjectInstance::new(standard::TALL.display_name()).with_deferred_tall(suffix),
    );
    let rooted = crate::execution::RootedValue::in_captured_context(value, runtime, &captured)?;
    Ok(rooted.into_value_and_lease().0)
}

fn require_unbounded_session<'a>(
    runtime: Option<&'a RuntimeContext>,
    caller: &'static str,
) -> Result<(&'a RuntimeContext, CapturedHostAllocation), RuntimeError> {
    let runtime = runtime.ok_or_else(|| {
        error(
            caller,
            "RunMat:tall:MissingSession",
            "a tall plan requires a selected execution session",
        )
    })?;
    let captured = CapturedHostAllocation::capture(runtime)
        .map_err(|source| allocation_error(runtime, caller, source))?;
    // Finite admission needs to certify the complete retained backing graph,
    // not just the plan header. Decline before tracing or retaining the source.
    if captured.control_owner().is_some() {
        return Err(error(
            caller,
            "RunMat:tall:ManagedUnsupported",
            "tall plans are unavailable in finite-managed execution",
        ));
    }
    Ok((runtime, captured))
}

fn allocation_error(
    runtime: &RuntimeContext,
    caller: &'static str,
    source: crate::context::host_allocation::HostAllocationError,
) -> RuntimeError {
    host_allocation_runtime_error(
        Some(runtime),
        "RunMat:tall:HostAllocation",
        format!("{caller}: tall plan admission failed"),
        source,
    )
}

fn error(caller: &'static str, identifier: &'static str, message: &'static str) -> RuntimeError {
    build_runtime_error(format!("{caller}: {message}"))
        .with_builtin(caller)
        .with_identifier(identifier)
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{
        host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
        RuntimeParallelService, RuntimeServicePorts,
    };
    use crate::execution::{value_codec, RuntimeExecutionService};
    use futures::executor::block_on;
    use runmat_gc_api::{GcHandle, Trace, Tracer};
    use std::rc::Rc;

    #[derive(Default)]
    struct Marks(Vec<GcHandle>);

    impl Tracer for Marks {
        fn mark(&mut self, handle: GcHandle) {
            self.0.push(handle);
        }
    }

    struct Finite(ManagedHostEffectLedger);

    impl RuntimeParallelService for Finite {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }

        fn placement_resources(&self) -> RuntimeParallelResources {
            let snapshot = self.0.snapshot();
            RuntimeParallelResources {
                memory_available_bytes: Some(snapshot.free_bytes()),
                epoch: snapshot.epoch,
                ..Default::default()
            }
        }

        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }

    fn assert_deferred_boundaries(owner: &RuntimeContext, tall: &Value) {
        use crate::builtins::introspection::object_serialization::prepare_mat_object_element;
        use crate::class_registry::{self, RuntimeClass, RuntimeMethod};
        use crate::object::protocol::{self, ObjectAccessContext, ObjectProtocol};
        use futures::executor::block_on;
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };

        let _active = owner.enter();
        let portable = block_on(crate::gather_if_needed_async(tall)).unwrap();
        assert_eq!(&portable, tall, "provider inputs retain the deferred plan");

        for class in ["tall", "TallMatParentFixture"] {
            class_registry::register_class(RuntimeClass {
                display: None,
                events: Default::default(),
                name: class.into(),
                parent: None,
                properties: Default::default(),
                methods: ["saveobj", "subsref"]
                    .into_iter()
                    .map(|name| {
                        (
                            name.into(),
                            RuntimeMethod {
                                display: None,
                                name: name.into(),
                                is_static: false,
                                is_abstract: false,
                                is_sealed: false,
                                access: runmat_types::MemberAccess::Public,
                                function_name: "tall_test_ambient_hook".into(),
                                implicit_class_argument: None,
                                role: runmat_types::ClassMethodRole::Ordinary,
                            },
                        )
                    })
                    .collect(),
            });
        }
        let resolved = Arc::new(AtomicUsize::new(0));
        let probe = Arc::clone(&resolved);
        let _resolver =
            crate::user_functions::install_semantic_function_resolver(Some(Arc::new(move |_| {
                probe.fetch_add(1, Ordering::SeqCst);
                None
            })))
            .unwrap();
        assert!(
            class_registry::lookup_method(&standard::TALL.owned(), &"saveobj".into()).is_some()
        );
        assert!(protocol::selected_receiver_has_authority(tall).unwrap());
        assert!(protocol::resolve_declared_object_method(
            tall,
            &"saveobj".into(),
            &ObjectAccessContext::default()
        )
        .unwrap()
        .is_none());
        assert_eq!(
            protocol::resolve_object_protocol(
                tall,
                ObjectProtocol::Subsref,
                &ObjectAccessContext::default()
            )
            .unwrap_err()
            .identifier(),
            Some("RunMat:tall:UnsupportedOperation")
        );
        let stub = Value::Object(ObjectInstance::new(standard::TALL.display_name()));
        assert_eq!(
            block_on(gather_tall(Some(owner), &stub))
                .unwrap_err()
                .identifier(),
            Some("RunMat:tall:MissingPlan")
        );

        let mut nested = runmat_value::UnboundedStructValueBuilder::new();
        nested.insert("Plan", tall.clone());
        let nested = Value::Cell(
            runmat_value::CellArray::new(vec![Value::Struct(nested.finish())], 1, 1).unwrap(),
        );
        let table =
            crate::builtins::table::table_from_columns(vec!["Data".into()], vec![nested]).unwrap();
        let mut parent = runmat_value::UnboundedObjectBuilder::new("TallMatParentFixture");
        parent.insert("Table".into(), table);
        let parent = Value::Object(parent.finish());
        for value in [tall.clone(), parent.clone()] {
            let error = block_on(prepare_mat_object_element(value, Some(owner))).unwrap_err();
            assert_eq!(
                error.identifier(),
                Some("RunMat:tall:PersistenceUnsupported")
            );
        }

        let entries = [
            (
                "earlier".into(),
                Value::Object(ObjectInstance::new("TallMatParentFixture")),
            ),
            ("later".into(), parent),
        ];
        let error =
            block_on(crate::builtins::io::mat::save::encode_workspace_to_mat_bytes(&entries))
                .unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:tall:PersistenceUnsupported")
        );
        assert_eq!(resolved.load(Ordering::SeqCst), 0);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn count_on_tall_text_defers_to_the_ordinary_count_owner() {
        let owner = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        let call = |name: &str, args: &[Value]| {
            block_on(crate::call_builtin_async_in_context(&owner, name, args))
                .map(|value| value.value().clone())
        };
        let text = Value::StringArray(
            runmat_value::StringArray::new(vec!["aAa".into(), "b".into(), "aa".into()], vec![3, 1])
                .unwrap(),
        );
        let tall = tall_builtin(Some(owner.clone()), text).unwrap();
        let counted = call("count", &[tall.clone(), Value::from("a")]).unwrap();
        let Value::Object(object) = &counted else {
            panic!("expected a tall result")
        };
        assert_eq!(
            object.deferred_tall().unwrap().underlying_class(),
            Some(standard::DOUBLE)
        );
        let Value::Tensor(gathered) = call("gather", &[counted]).unwrap() else {
            panic!("expected counts")
        };
        assert_eq!(gathered.shape(), &[3, 1]);
        assert_eq!(gathered.as_f64_slice().unwrap(), &[2.0, 0.0, 2.0]);
        let ignored = call(
            "count",
            &[
                tall.clone(),
                Value::from("a"),
                Value::from("IgnoreCase"),
                Value::Bool(true),
            ],
        )
        .unwrap();
        let Value::Tensor(gathered) = call("gather", &[ignored]).unwrap() else {
            panic!("expected counts")
        };
        assert_eq!(gathered.as_f64_slice().unwrap(), &[3.0, 0.0, 2.0]);
        let numbers = tall_builtin(
            Some(owner.clone()),
            Value::Tensor(runmat_value::Tensor::new(vec![1.0], vec![1, 1]).unwrap()),
        )
        .unwrap();
        assert_eq!(
            call("count", &[numbers, Value::from("a")])
                .unwrap_err()
                .identifier(),
            Some("RunMat:tall:UnsupportedSource")
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn istabular_returns_a_tall_logical_that_gathers_from_the_class() {
        let owner = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        let other = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        let call = |runtime: &RuntimeContext, name: &str, args: &[Value]| {
            block_on(crate::call_builtin_async_in_context(runtime, name, args))
                .map(|value| value.value().clone())
        };
        let column = Value::Tensor(runmat_value::Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap());
        let table =
            crate::builtins::table::table_from_columns(vec!["x".to_owned()], vec![column.clone()])
                .unwrap();
        for (source, expected) in [(table, true), (column, false)] {
            let tall = tall_builtin(Some(owner.clone()), source).unwrap();
            let predicate = call(&owner, "istabular", std::slice::from_ref(&tall)).unwrap();
            let Value::Object(object) = &predicate else {
                panic!("expected a tall logical")
            };
            assert!(object.is_class(standard::TALL));
            assert_eq!(
                object.deferred_tall().unwrap().underlying_class(),
                Some(standard::LOGICAL)
            );
            assert_eq!(
                call(&owner, "gather", &[predicate]).unwrap(),
                Value::Bool(expected)
            );
            assert_eq!(
                call(&other, "istabular", &[tall]).unwrap_err().identifier(),
                Some("RunMat:tall:WrongSession")
            );
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn tall_plan_keeps_shape_session_and_deferred_predicate_authority() {
        // The fixture handle lives in the process GC heap; a concurrent GC
        // reset would invalidate it, so hold the GC test lock.
        let _gc = runmat_gc::gc_test_lock();
        let owner = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        let other = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        let source = Value::Tensor(runmat_value::Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap());
        let tall = tall_builtin(Some(owner.clone()), source.clone()).unwrap();
        let Value::Object(object) = &tall else {
            panic!("expected the tall plan object")
        };
        let plan = object.deferred_tall().expect("native plan");
        assert_eq!(plan.underlying_class(), Some(standard::DOUBLE));
        let predicate = plan.is_tabular_plan().unwrap();
        assert_eq!(predicate.underlying_class(), Some(standard::LOGICAL));
        assert!(matches!(
            predicate.evaluation_in(&owner.session_lease()),
            Some(DeferredTallEvaluation::Logical(false))
        ));
        assert!(predicate.evaluation_in(&other.session_lease()).is_none());
        assert_eq!(
            unary_tall(Some(&other), object, DeferredTallUnary::Minus)
                .unwrap_err()
                .identifier(),
            Some("RunMat:tall:WrongSession")
        );
        let empty_table =
            crate::builtins::table::table_from_columns(Vec::new(), Vec::new()).unwrap();
        let table = tall_builtin(Some(owner.clone()), empty_table).unwrap();
        let Value::Object(table) = table else {
            panic!("expected a tall table plan")
        };
        let table_plan = table.deferred_tall().expect("tall table plan");
        assert_eq!(table_plan.underlying_class(), Some(standard::TABLE));
        let table_predicate = table_plan.is_tabular_plan().unwrap();
        assert!(matches!(
            table_predicate.evaluation_in(&owner.session_lease()),
            Some(DeferredTallEvaluation::Logical(true))
        ));
        assert!(matches!(
            table_predicate
                .is_tabular_plan()
                .unwrap()
                .evaluation_in(&owner.session_lease()),
            Some(DeferredTallEvaluation::Logical(false))
        ));
        let fixture_root = runmat_gc::gc_allocate_rooted(Value::Num(7.0)).unwrap();
        let handle = fixture_root.handle();
        let handles = Value::Cell(
            runmat_value::CellArray::new(
                vec![Value::HandleObject(runmat_value::HandleRef {
                    class_name: standard::TABLE.owned().into(),
                    target: handle,
                    valid: true,
                })],
                1,
                1,
            )
            .unwrap(),
        );
        let table_with_handle =
            crate::builtins::table::table_from_columns(vec!["Child".into()], vec![handles])
                .unwrap();
        let tall_with_handle = tall_builtin(Some(owner.clone()), table_with_handle).unwrap();
        let mut marks = Marks::default();
        runmat_value::ValueTraceWorkspace::unbounded()
            .try_trace(&tall_with_handle, &mut marks)
            .unwrap();
        assert!(marks.0.contains(&handle));
        let Value::Object(tall_with_handle) = tall_with_handle else {
            panic!("expected tall table")
        };
        let mut marks = Marks::default();
        tall_with_handle.trace(&mut marks);
        assert!(marks.0.contains(&handle));
        let alias = tall.clone();
        let materialized = block_on(gather_tall(Some(&owner), &alias))
            .unwrap()
            .unwrap();
        assert_eq!(materialized.value(), &source);
        let (Value::Tensor(before), Value::Tensor(after)) = (&source, materialized.value()) else {
            panic!("expected dense tensors")
        };
        assert_eq!(
            before.as_f64_slice().unwrap().as_ptr(),
            after.as_f64_slice().unwrap().as_ptr()
        );
        assert_eq!(
            block_on(gather_tall(Some(&other), &alias))
                .unwrap_err()
                .identifier(),
            Some("RunMat:tall:WrongSession")
        );
        assert!(matches!(
            value_codec::encode_inline_value(&alias),
            Err(value_codec::ValueCodecError::Unsupported { .. })
        ));
        assert_deferred_boundaries(&owner, &alias);
        let file_datastore = Value::Object(ObjectInstance::new("fileDatastore"));
        assert_eq!(
            tall_builtin(Some(owner.clone()), file_datastore)
                .unwrap_err()
                .identifier(),
            Some("RunMat:tall:FileDatastoreInput")
        );
        let exact_source = Value::Tensor(
            runmat_value::Tensor::new_integer(
                runmat_value::IntegerStorage::U64(vec![(1u64 << 53) + 1, u64::MAX, 7, 0]),
                vec![2, 2],
            )
            .unwrap(),
        );
        let numeric_datastore = futures::executor::block_on(crate::call_builtin_async_in_context(
            &owner,
            "arrayDatastore",
            &[
                exact_source.clone(),
                Value::from("OutputType"),
                Value::from("same"),
                Value::from("ReadSize"),
                Value::Num(1.0),
            ],
        ))
        .unwrap();
        let tall_numeric_datastore = numeric_datastore
            .with_owned(|value| tall_builtin(Some(owner.clone()), value))
            .unwrap();
        assert_eq!(
            block_on(gather_tall(Some(&owner), &tall_numeric_datastore))
                .unwrap()
                .as_ref()
                .map(RootedValue::value),
            Some(&exact_source)
        );
        let select = |value, count| {
            futures::executor::block_on(super::super::selectors::tail_builtin(
                Some(owner.clone()),
                value,
                crate::call::BuiltinArguments::from_borrowed(&[Value::Num(count)], Some(&owner))
                    .unwrap(),
            ))
            .unwrap()
        };
        let suffix = select(select(tall_numeric_datastore.clone(), 1.0), 2.0);
        let Value::Object(suffix_object) = &suffix else {
            panic!("assigned tail must preserve a deferred tall plan")
        };
        let suffix_plan = suffix_object.deferred_tall().expect("owned tall suffix");
        assert_eq!(suffix_plan.underlying_class(), Some(standard::UINT64));
        let Some(DeferredTallEvaluation::RowSuffix { source, count }) =
            suffix_plan.evaluation_in(&owner.session_lease())
        else {
            panic!("suffix plan must retain its unevaluated input")
        };
        assert_eq!(count, 1);
        assert_eq!(source, &exact_source);
        let expected = Value::Tensor(
            runmat_value::Tensor::new_integer(
                runmat_value::IntegerStorage::U64(vec![u64::MAX, 0]),
                vec![1, 2],
            )
            .unwrap(),
        );
        assert_eq!(
            block_on(gather_tall(Some(&owner), &suffix))
                .unwrap()
                .as_ref()
                .map(RootedValue::value),
            Some(&expected)
        );
        assert_eq!(
            block_on(gather_tall(Some(&other), &suffix))
                .unwrap_err()
                .identifier(),
            Some("RunMat:tall:WrongSession")
        );
        let Value::Object(tall_numeric_datastore) = tall_numeric_datastore else {
            panic!("expected a tall plan for the numeric datastore")
        };
        let numeric_plan = tall_numeric_datastore.deferred_tall().unwrap();
        assert_eq!(numeric_plan.underlying_class(), Some(standard::UINT64));
        assert!(matches!(
            numeric_plan
                .is_tabular_plan()
                .unwrap()
                .evaluation_in(&owner.session_lease()),
            Some(DeferredTallEvaluation::Logical(false))
        ));
        let ledger = ManagedHostEffectLedger::new(1024 * 1024);
        let before = ledger.snapshot().free_bytes();
        let managed = owner.clone().with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
        assert_eq!(
            tall_builtin(Some(managed.clone()), Value::Num(1.0))
                .unwrap_err()
                .identifier(),
            Some("RunMat:tall:ManagedUnsupported")
        );
        assert_eq!(
            block_on(gather_tall(Some(&managed), &alias))
                .unwrap_err()
                .identifier(),
            Some("RunMat:tall:ManagedUnsupported")
        );
        assert_eq!(ledger.snapshot().free_bytes(), before);
        drop(managed);
        let ended = owner.session_lease();
        drop(owner);
        assert!(plan.evaluation_in(&ended).is_none());
        assert!(suffix_plan.evaluation_in(&ended).is_none());
    }
}
