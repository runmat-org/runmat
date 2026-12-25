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
pub(crate) mod file_set;
pub(in crate::builtins::table) use file_set::file_set_files;
pub(super) use file_set::prepare_parquet_input;
pub(in crate::builtins::table) mod input;
pub(super) mod parquet_datastore;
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
    Some(match field {
        "Files" | "Folders" => {
            parquet_datastore::read_inventory_property(runtime, handle, field).await
        }
        _ => parquet_datastore::read_variable_property(runtime, handle, field).await,
    })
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
    parquet_datastore::cursor::methods::read(runtime, requested, receiver).await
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
    parquet_datastore::cursor::methods::has_data(runtime, requested, receiver).await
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
    parquet_datastore::cursor::methods::preview(runtime, requested, receiver).await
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
    parquet_datastore::cursor::methods::reset(runtime, requested, receiver).await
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
        let plan = parquet_datastore::capture(runtime, &captured, &source)?;
        return publish_plan(runtime, &captured, plan);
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
mod tests;
