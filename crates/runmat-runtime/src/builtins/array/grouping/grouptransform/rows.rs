//! Transform each group and scatter its results back to the input row order.

use super::{builtin, invalid, Method};
use crate::builtins::common::grouping_keys::GroupIndex;
use crate::builtins::table::{select_rows_in_context, value_row_count};
use crate::context::RuntimeContext;
use crate::execution::{RootedValue, RootedValuesBuilder};
use crate::BuiltinResult;
use runmat_value::{IntValue, Value};

pub(super) async fn transform(
    runtime: Option<&RuntimeContext>,
    data: &Value,
    index: &GroupIndex,
    method: &Method,
) -> BuiltinResult<RootedValue> {
    if index.row_groups.is_empty() {
        return RootedValue::in_optional_context(data.clone(), runtime);
    }
    let mut packed = RootedValuesBuilder::with_capacity(index.row_groups.len());
    let mut order = vec![0; index.ids.len()];
    let mut packed_row = 0;
    let mut cooperation = runtime.map(RuntimeContext::cpu_cooperation);
    for rows in &index.row_groups {
        let group = RootedValue::in_optional_context(
            select_rows_in_context(runtime, data, rows)?,
            runtime,
        )?;
        let result = method.apply(runtime, group).await?;
        let result =
            match value_row_count(result.value())? {
                count if count == rows.len() => result,
                1 => repeat_result_row(runtime, result.value(), rows.len()).await?,
                _ => return Err(invalid(
                    "grouptransform: the result must have one row or one row per group observation",
                )),
            };
        packed
            .push(result.value().clone())
            .map_err(|cause| cause.into_runtime_error())?;
        for &row in rows {
            order[row] = packed_row;
            packed_row += 1;
        }
        if let Some(service) = &mut cooperation {
            service
                .checkpoint(rows.len() as u64)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
        }
    }
    let packed = packed
        .finish()
        .map_err(|cause| cause.into_runtime_error())?;
    let packed =
        crate::dispatcher::call_retained_builtin_single("vertcat", packed.into(), runtime).await?;
    RootedValue::in_optional_context(
        select_rows_in_context(runtime, packed.value(), &order)?,
        runtime,
    )
}

async fn repeat_result_row(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    rows: usize,
) -> BuiltinResult<RootedValue> {
    match value {
        // Scalars have no row storage for the column gather to index. Let the
        // array replication owner materialize the column with its exact class.
        Value::Num(_)
        | Value::Int(_)
        | Value::Bool(_)
        | Value::Complex(_, _)
        | Value::String(_)
        | Value::Struct(_) => {
            let rows = u64::try_from(rows)
                .map_err(|_| invalid("grouptransform: result row count exceeds the size limit"))?;
            builtin(
                runtime,
                "repmat",
                vec![
                    value.clone(),
                    Value::Int(IntValue::U64(rows)),
                    Value::Num(1.0),
                ],
            )
            .await
        }
        _ => RootedValue::in_optional_context(
            select_rows_in_context(runtime, value, &vec![0; rows])?,
            runtime,
        ),
    }
}
