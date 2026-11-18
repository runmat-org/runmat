//! A timetable always publishes its real row-time summary before data variables.
use super::super::*;
use crate::builtins::table;
use runmat_value::ObjectInstance;

pub(super) async fn summarize_axis(
    runtime: Option<&RuntimeContext>,
    object: &ObjectInstance,
    statistics: Option<&Value>,
) -> BuiltinResult<(String, RootedValue)> {
    let axis = table::timetable_duration_summary_axis(runtime, object).await?;
    let Value::Tensor(days) = axis.days() else {
        unreachable!("duration axis owner validated host tensor")
    };
    let mut values = vec![axis.row_times().clone(), Value::Num(1.0)];
    if let Some(statistics) = statistics {
        values.extend([Value::from("Statistics"), statistics.clone()]);
    }
    let arguments = BuiltinArguments::from_borrowed(&values, runtime)?;
    let options = options(&arguments, days.shape(), false)?;
    check_publication(runtime, &options)?;
    if options.statistics.contains(&Statistic::Var) {
        return Err(frontier(
            "duration row-time variance requires a typed variance/unit oracle",
        ));
    }
    if axis.is_empty()
        && options
            .statistics
            .iter()
            .any(|statistic| *statistic != Statistic::Missing)
    {
        return Err(frontier("empty duration row-time statistics beyond NumMissing require an exact output-class/shape oracle; metadata-only summaries are supported"));
    }
    let metadata = Options {
        axis: Value::Num(1.0),
        statistics: Vec::new(),
    };
    let mut fields = summary_fields(runtime, axis.row_times(), days.shape(), &metadata).await?;
    fields.push((
        "SampleRate",
        RootedValue::in_optional_context(Value::Num(axis.sample_rate()), runtime)?,
    ));
    fields.push((
        "StartTime",
        RootedValue::in_optional_context(axis.start().clone(), runtime)?,
    ));
    for &statistic in &options.statistics {
        workspace(runtime)?;
        // Elapsed duration storage is linear in days. The row-axis owner owns
        // the component projection and reconstructs the original duration
        // class/format; datetime serials never enter this route.
        let result = reduction(
            runtime,
            if statistic == Statistic::Missing {
                axis.row_times()
            } else {
                axis.days()
            },
            &options.axis,
            statistic,
        )
        .await?;
        let result = if matches!(
            statistic,
            Statistic::Missing | Statistic::Unique | Statistic::Nonzero
        ) {
            result
        } else {
            axis.duration_result(runtime, result.value())?
        };
        fields.push((statistic.field(), result));
    }
    fields.push((
        "TimeStep",
        RootedValue::in_optional_context(axis.step().clone(), runtime)?,
    ));
    workspace(runtime)?;
    let result = crate::execution::construct_struct_from_fields_in_optional_context(
        runtime,
        fields.iter().map(|(name, value)| (*name, value.value())),
    )?;
    Ok((axis.name().to_owned(), result))
}
