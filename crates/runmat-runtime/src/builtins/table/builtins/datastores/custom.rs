//! Custom datastores: user classes derived from `matlab.io.Datastore`, and
//! optionally `matlab.io.datastore.Subsettable`.
//!
//! The subclass implements `read`, `hasdata` and `reset` (and, when it is
//! subsettable, `numobservations` and the protected `subsetByReadIndices`).
//! The inherited methods here call those: `readall` reads every block,
//! `subset`, `partition`, `shuffle` and `numpartitions` select observations
//! through `subsetByReadIndices`. `minibatchqueue` reads the observations
//! through [`observations`].
//!
//! References (R2026a): matlab.io.Datastore, matlab.io.datastore.Subsettable,
//! minibatchqueue (PreprocessingEnvironment).

use runmat_types::{standard, ClassIdentity, MethodName};
use runmat_value::{Tensor, Value};

use crate::{context::RuntimeContext, execution::RootedValue, BuiltinResult};

use super::{call, cell, fail};

/// A custom datastore instance: its class and whether it is subsettable.
pub(crate) struct Custom {
    class: ClassIdentity,
    pub subsettable: bool,
}

/// The custom datastore `value` is, if any.
pub(crate) fn custom(value: &Value) -> Option<Custom> {
    let Value::HandleObject(handle) = value else {
        return None;
    };
    if !crate::is_handle_valid(handle) || super::Kind::of(&handle.class_name).is_some() {
        return None;
    }
    let class = ClassIdentity::clone(&handle.class_name);
    if !crate::class_registry::is_class_or_subclass(&class, &standard::IO_DATASTORE.owned()) {
        return None;
    }
    let subsettable = crate::class_registry::is_class_or_subclass(
        &class,
        &standard::IO_DATASTORE_SUBSETTABLE.owned(),
    );
    Some(Custom { class, subsettable })
}

/// Calls `ds.name(args...)` with one output. `caller` names the subclass
/// method the call is made from, which admits protected methods.
async fn method(
    runtime: Option<&RuntimeContext>,
    ds: &Value,
    name: &str,
    args: Vec<Value>,
    caller: Option<&str>,
) -> BuiltinResult<Value> {
    let result = match runtime {
        Some(runtime) => {
            crate::object::dispatch::call_method_or_member_index_with_fallback_in_context(
                runtime,
                ds.clone(),
                name.into(),
                args,
                1,
                caller,
                None,
            )
            .await
        }
        None => {
            crate::object::dispatch::call_method_or_member_index_named_with_outputs(
                ds.clone(),
                name.into(),
                args,
                1,
                caller,
            )
            .await
        }
    }?;
    Ok(result.try_into_single()?.value().clone())
}

async fn reset(runtime: Option<&RuntimeContext>, ds: &Value) -> BuiltinResult<()> {
    match runtime {
        Some(runtime) => {
            crate::object::dispatch::call_method_or_member_index_with_fallback_in_context(
                runtime,
                ds.clone(),
                "reset".into(),
                Vec::new(),
                0,
                None,
                None,
            )
            .await
        }
        None => {
            crate::object::dispatch::call_method_or_member_index_named_with_outputs(
                ds.clone(),
                "reset".into(),
                Vec::new(),
                0,
                None,
            )
            .await
        }
    }?;
    Ok(())
}

/// Every block `read` returns, from a reset datastore.
async fn blocks(runtime: Option<&RuntimeContext>, ds: &Value) -> BuiltinResult<Vec<Value>> {
    reset(runtime, ds).await?;
    let mut blocks = Vec::new();
    loop {
        let more = method(runtime, ds, "hasdata", Vec::new(), None).await?;
        let more = match more {
            Value::Bool(flag) => flag,
            other => matches!(
                call(runtime, "logical", std::slice::from_ref(&other)).await?,
                Value::Bool(true)
            ),
        };
        if !more {
            break;
        }
        blocks.push(method(runtime, ds, "read", Vec::new(), None).await?);
    }
    reset(runtime, ds).await?;
    Ok(blocks)
}

/// `readall`: every block, concatenated vertically.
pub(crate) async fn readall(runtime: Option<&RuntimeContext>, ds: &Value) -> BuiltinResult<Value> {
    let blocks = blocks(runtime, ds).await?;
    if blocks.is_empty() {
        return cell(Vec::new(), 0, 1);
    }
    if blocks.len() == 1 {
        return Ok(blocks.into_iter().next().expect("one block"));
    }
    call(runtime, "vertcat", &blocks).await
}

/// The observations of a custom datastore, one row per observation and one
/// column per variable. A cell array or table block holds one observation
/// per row; any other block is one observation with one variable.
pub(crate) async fn observations(
    runtime: Option<&RuntimeContext>,
    ds: &Value,
    function: &'static str,
) -> BuiltinResult<Value> {
    let mut rows: Vec<Vec<Value>> = Vec::new();
    for block in blocks(runtime, ds).await? {
        let block = match &block {
            Value::Object(object) if object.class_name().is(standard::TABLE) => {
                call(runtime, "table2cell", std::slice::from_ref(&block)).await?
            }
            _ => block,
        };
        match &block {
            Value::Cell(cells) => {
                let data = cells.data();
                for row in 0..cells.rows {
                    rows.push(
                        (0..cells.cols)
                            .map(|col| data[row * cells.cols + col].clone())
                            .collect(),
                    );
                }
            }
            other => rows.push(vec![other.clone()]),
        }
    }
    let width = rows.first().map_or(1, Vec::len);
    if rows.iter().any(|row| row.len() != width) {
        return Err(fail(
            function,
            "every read of the custom datastore must return the same number of variables",
        ));
    }
    let count = rows.len();
    cell(rows.into_iter().flatten().collect(), count, width)
}

fn subsettable(value: &Value, function: &'static str) -> BuiltinResult<Custom> {
    match custom(value) {
        Some(custom) if custom.subsettable => Ok(custom),
        _ => Err(fail(
            function,
            "the datastore must be subsettable (derive from matlab.io.datastore.Subsettable)",
        )),
    }
}

/// `numobservations(ds)` of a subsettable custom datastore.
pub(crate) async fn count(
    runtime: Option<&RuntimeContext>,
    ds: &Value,
    function: &'static str,
) -> BuiltinResult<usize> {
    subsettable(ds, function)?;
    let value = method(runtime, ds, "numobservations", Vec::new(), None).await?;
    let number = match value {
        Value::Num(n) => n,
        other => match call(runtime, "double", std::slice::from_ref(&other)).await? {
            Value::Num(n) => n,
            _ => f64::NAN,
        },
    };
    if number >= 0.0 && number.fract() == 0.0 {
        Ok(number as usize)
    } else {
        Err(fail(
            function,
            "numobservations must return a nonnegative integer",
        ))
    }
}

/// A new datastore of the observations `indices` (zero-based), from the
/// subclass's `subsetByReadIndices`.
pub(crate) async fn select(
    runtime: Option<&RuntimeContext>,
    ds: &Value,
    indices: Vec<u64>,
    function: &'static str,
) -> BuiltinResult<RootedValue> {
    let custom = subsettable(ds, function)?;
    let name = MethodName::from("subsetByReadIndices");
    let caller = crate::class_registry::lookup_method(&custom.class, &name)
        .map(|(declaration, _)| declaration.function_name);
    let len = indices.len();
    let one_based = Tensor::new(
        indices
            .into_iter()
            .map(|index| index as f64 + 1.0)
            .collect(),
        vec![len, 1],
    )
    .map_err(|error| fail(function, error))?;
    let subset = method(
        runtime,
        ds,
        "subsetByReadIndices",
        vec![Value::Tensor(one_based)],
        caller.as_deref(),
    )
    .await?;
    RootedValue::in_optional_context(subset, runtime)
}
