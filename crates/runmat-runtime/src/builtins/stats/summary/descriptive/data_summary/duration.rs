//! Linear elapsed-time statistics share the ordinary reducers and typed owner.
use super::*;
use crate::builtins::duration::{duration_host_component, duration_with_host_component};

pub(super) fn shape(value: &Value) -> BuiltinResult<&[usize]> {
    match duration_host_component(value)? {
        Value::Num(_) => Ok(&[1, 1]),
        Value::Tensor(tensor) => Ok(tensor.shape()),
        _ => unreachable!("validated host duration component"),
    }
}

pub(super) fn qualify(value: &Value, options: &Options) -> BuiltinResult<()> {
    if options.statistics.contains(&Statistic::Var) {
        return Err(frontier(
            "duration variance requires a typed variance/unit oracle",
        ));
    }
    if shape(value)?.contains(&0)
        && options
            .statistics
            .iter()
            .any(|statistic| *statistic != Statistic::Missing)
    {
        return Err(frontier("empty duration statistics beyond NumMissing require an exact output-class/shape oracle; metadata-only summaries are supported"));
    }
    Ok(())
}

pub(super) async fn reduction(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    axis: &Value,
    statistic: Statistic,
) -> BuiltinResult<RootedValue> {
    workspace(runtime)?;
    let component = duration_host_component(value)?;
    // Missingness has the same NaN observation domain as the linear component.
    // Counts remain numeric; elapsed-time statistics retain native duration
    // identity and the original Format through the canonical replacement.
    let result = Box::pin(super::reduction(runtime, component, axis, statistic)).await?;
    if matches!(
        statistic,
        Statistic::Missing | Statistic::Unique | Statistic::Nonzero
    ) {
        Ok(result)
    } else {
        duration_with_host_component(runtime, value, result.value())
    }
}
