//! Apply unary arithmetic to every table variable while retaining metadata.
use super::*;
use crate::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationError, HostAllocationPolicy, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use runmat_types::standard;

pub(crate) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    operation: UnaryArithmeticOperation,
    value: Value,
) -> BuiltinResult<RootedValue> {
    let name = match operation {
        UnaryArithmeticOperation::Plus => "uplus",
        UnaryArithmeticOperation::Minus => "uminus",
    };
    let invalid = |message: &str| {
        crate::build_runtime_error(format!("{name}: {message}"))
            .with_builtin(name)
            .with_identifier("RunMat:UnaryTable:InvalidInput")
            .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
            .build()
    };
    if crate::output_count::current_output_count().is_some_and(|count| count > 1) {
        return Err(invalid("expected at most one output"));
    }
    let allocation = |message: &'static str, cause: HostAllocationError| {
        let mut error = host_allocation_runtime_error(
            runtime,
            "RunMat:UnaryTable:AllocationFailed",
            message,
            cause,
        );
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        error
    };
    let owner = HostAllocationReceipt::capture_owner(runtime)
        .map_err(|cause| allocation("table unary authority admission failed", cause))?;
    let check = || {
        if let Some(owner) = &owner {
            owner.check(runtime.expect("managed owner has its runtime"))
        } else {
            HostAllocationReceipt::policy(runtime).and_then(|policy| {
                if policy == HostAllocationPolicy::Unbounded {
                    Ok(())
                } else {
                    Err(HostAllocationError::StaleAuthority)
                }
            })
        }
        .map_err(|cause| allocation("table unary authority is no longer current", cause))
    };
    let source = RootedValue::in_optional_context(value, runtime)?;
    let Value::Object(object) = source.value() else {
        return Err(invalid("expected a table or timetable"));
    };
    if !crate::builtins::table::is_tabular_object(object) {
        return Err(invalid("expected a table or timetable"));
    }
    let variables = crate::builtins::table::table_variables_ref(object)?
        .ok_or_else(|| invalid("missing table variable storage"))?;
    let (mut destination, mut roots) =
        crate::execution::structure::replacement::record(variables, runtime)?;
    let expected_rows = variables
        .fields
        .values()
        .next()
        .map(rows)
        .transpose()?
        .unwrap_or(0);
    let mut cooperation = runtime.map(RuntimeContext::cpu_cooperation);
    for (field, input) in variables.fields.iter() {
        check()?;
        if rows(input)? != expected_rows {
            return Err(invalid(
                "source table variables have inconsistent row counts",
            ));
        }
        // Nested table variables and registered object methods re-enter the
        // same unary semantics; boxing bounds the recursive future type.
        let result = Box::pin(super::evaluate_in_context(
            runtime,
            operation,
            input.clone(),
        ))
        .await?;
        check()?;
        if rows(result.value())? != expected_rows {
            return Err(invalid("unary variable result changed the table row count"));
        }
        let (replacement, replacement_roots) = result.into_value_and_lease();
        destination
            .try_replace_unique(field, replacement)
            .map_err(|_| invalid("table variable destination is no longer unique"))?;
        let next_roots = crate::execution::structure::replacement::lease(
            &Value::Struct(destination.clone()),
            runtime,
        )?;
        roots = next_roots;
        drop(replacement_roots);
        if let Some(cooperation) = &mut cooperation {
            cooperation
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        check()?;
    }
    check()?;
    let mut object = object.clone();
    crate::execution::object::replacement::replace_property(
        runtime,
        &mut object,
        crate::builtins::table::TABLE_VARIABLES_PROPERTY,
        Value::Struct(destination),
        allocation,
        |message| invalid(&message),
    )?;
    check()?;
    let result = RootedValue::in_optional_context(Value::Object(object), runtime)?;
    drop(roots);
    Ok(result)
}

/// Read row geometry without creating temporary temporal scalar tensors.
fn rows(value: &Value) -> BuiltinResult<usize> {
    Ok(match value {
        Value::Tensor(value) => value.rows(),
        Value::ComplexTensor(value) => value.rows(),
        Value::SparseTensor(value) => value.rows,
        Value::LogicalArray(value) => value.shape.first().copied().unwrap_or(1),
        Value::CharArray(value) => value.rows,
        Value::GpuTensor(value) => value.shape().first().copied().unwrap_or(1),
        Value::Object(object) => {
            let field = if object.is_class(standard::DURATION) {
                Some(runmat_builtins::DURATION_DAYS_PROPERTY)
            } else if object.is_class(standard::CALENDAR_DURATION) {
                Some(runmat_builtins::CALENDAR_MONTHS_PROPERTY)
            } else if object.is_class(standard::DATETIME) {
                Some(runmat_builtins::DATETIME_SERIAL_PROPERTY)
            } else {
                None
            };
            if let Some(field) = field {
                object.property(field).map(rows).transpose()?.unwrap_or(1)
            } else {
                crate::builtins::table::value_row_count(value)?
            }
        }
        _ => crate::builtins::table::value_row_count(value)?,
    })
}
