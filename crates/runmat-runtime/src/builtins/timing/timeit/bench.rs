//! `bench`: time six RunMat-owned tasks on this computer and compare the
//! result with computers RunMat measured.
//!
//! Each task is a fixed script (see [`BenchmarkTask::recipe`]) that the
//! session's source executor compiles and runs in a private workspace, so the
//! caller's variables neither shadow the recipe's names nor receive its
//! results. The timings always come from this computer: the reference table
//! only adds rows to the comparison.

use crate::call::BuiltinArguments;
use crate::context::{measure_selected_benchmark, BenchmarkTask, RuntimeContext};
use crate::context::SessionSourceEvaluation;
use crate::execution::{RootedValue, RootedValueSequence};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_value::{Tensor, Value};
use std::num::NonZeroUsize;
use std::sync::Arc;

mod references;
pub use references::{BenchReference, BENCH_REFERENCES};

/// Largest repetition count `bench(N)` admits; one run takes seconds, so a
/// larger count is a typing error rather than a measurement plan.
const MAX_REPETITIONS: f64 = 1_000.0;

fn bench_error(identifier: &'static str, message: impl Into<String>) -> RuntimeError {
    build_runtime_error(message.into())
        .with_builtin("bench")
        .with_identifier(identifier)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

#[runmat_macros::runtime_builtin(
    name = "bench",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    output_sequence = true,
    builtin_path = "crate::builtins::timing::timeit::bench"
)]
async fn bench_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValueSequence> {
    let outputs = requested_outputs.unwrap_or(0);
    if outputs > 1 {
        return Err(bench_error(
            "RunMat:bench:TooManyOutputs",
            "bench returns at most one output",
        ));
    }
    let count = repetitions(&arguments)?;
    let runtime = runtime.ok_or_else(|| {
        bench_error(
            "RunMat:bench:SessionRequired",
            "bench runs its tasks through a RunMat session",
        )
    })?;
    if count > 0 && runtime.service_ports().graphics_presentation().is_none() {
        // The 2-D and 3-D tasks flush each frame with drawnow, which needs a
        // host that presents figures. Fail before any task runs rather
        // than after four of six timings.
        return Err(bench_error(
            "RunMat:bench:GraphicsUnavailable",
            "bench times 2-D and 3-D graphics, and this session has no figure display; run it with a display or in the browser, or use bench(0) to show the reference computers",
        ));
    }
    let measured = match NonZeroUsize::new(count) {
        Some(count) => Some(
            measure_selected_benchmark(&runtime, count, async |task| {
                run_task(&runtime, task).await
            })
            .await?,
        ),
        None => None,
    };
    if outputs == 0 {
        let fastest = measured.as_ref().map(fastest_per_task).transpose()?;
        present_comparison(&runtime, fastest.as_ref()).await?;
        return Ok(RootedValueSequence::empty());
    }
    let times = match measured {
        Some(times) => times,
        None => RootedValue::in_context(
            Value::Tensor(Tensor::zeros(vec![0, BenchmarkTask::ORDER.len()])),
            &runtime,
        )?,
    };
    times.try_into_sequence()
}

/// `bench` runs once; `bench(N)` runs N times; `bench(0)` shows only the
/// reference computers.
fn repetitions(arguments: &BuiltinArguments) -> BuiltinResult<usize> {
    match arguments.len() {
        0 => Ok(1),
        1 => {
            let invalid = || {
                bench_error(
                    "RunMat:bench:InvalidCount",
                    "bench: N must be a nonnegative integer scalar",
                )
            };
            let value = arguments.get(0).ok_or_else(invalid)?;
            let count = crate::indexing::end_expr::value_to_f64(value).map_err(|_| invalid())?;
            if !count.is_finite() || count < 0.0 || count.fract() != 0.0 {
                return Err(invalid());
            }
            if count > MAX_REPETITIONS {
                return Err(bench_error(
                    "RunMat:bench:InvalidCount",
                    format!("bench: N must be at most {MAX_REPETITIONS}"),
                ));
            }
            Ok(count as usize)
        }
        _ => Err(bench_error(
            "RunMat:bench:TooManyInputs",
            "bench accepts at most one input",
        )),
    }
}

async fn run_task(runtime: &RuntimeContext, task: BenchmarkTask) -> BuiltinResult<()> {
    let (label, source) = task.recipe();
    let request = SessionSourceEvaluation::prepare_benchmark(runtime, source, label)?;
    // The recipe's own values stay in its private workspace; nothing returns.
    drop(request.evaluate(runtime.clone()).await?);
    Ok(())
}

/// The fastest of the N runs for each task, as one comparison row.
fn fastest_per_task(times: &RootedValue) -> BuiltinResult<[f64; 6]> {
    let Value::Tensor(tensor) = times.value() else {
        return Err(bench_error(
            "RunMat:bench:MeasurementShape",
            "bench measurement is not a numeric matrix",
        ));
    };
    let data = tensor.as_f64_slice().ok_or_else(|| {
        bench_error(
            "RunMat:bench:MeasurementShape",
            "bench measurement is not a double matrix",
        )
    })?;
    let rows = tensor.shape().first().copied().unwrap_or(0);
    let mut fastest = [f64::INFINITY; 6];
    for (column, slot) in fastest.iter_mut().enumerate() {
        for row in 0..rows {
            *slot = slot.min(data[column * rows + row]);
        }
    }
    Ok(fastest)
}

/// The comparison table, printed to the command window, and the comparison
/// figure: total time per computer as a horizontal bar chart, fastest at
/// the top, with this computer's bar labelled `This computer`.
async fn present_comparison(
    runtime: &RuntimeContext,
    this_computer: Option<&[f64; 6]>,
) -> BuiltinResult<()> {
    let rows = comparison_rows(this_computer);
    crate::console::record_console_output(
        crate::console::ConsoleStream::Stdout,
        comparison_table(&rows),
    )?;
    let source = comparison_figure_source(&rows);
    let request = SessionSourceEvaluation::prepare_benchmark_text(
        runtime,
        Arc::from(source),
        Arc::from("runmat_bench_comparison.m"),
    )?;
    drop(request.evaluate(runtime.clone()).await?);
    Ok(())
}

struct ComparisonRow {
    label: String,
    times: [f64; 6],
    this_computer: bool,
}

impl ComparisonRow {
    fn total(&self) -> f64 {
        self.times.iter().sum()
    }
}

/// Reference computers and this computer, fastest total first.
fn comparison_rows(this_computer: Option<&[f64; 6]>) -> Vec<ComparisonRow> {
    let mut rows: Vec<ComparisonRow> = BENCH_REFERENCES
        .iter()
        .map(|reference| ComparisonRow {
            label: reference.label.to_owned(),
            times: reference.times,
            this_computer: false,
        })
        .collect();
    if let Some(times) = this_computer {
        rows.push(ComparisonRow {
            label: "This computer".to_owned(),
            times: *times,
            this_computer: true,
        });
    }
    rows.sort_by(|left, right| left.total().total_cmp(&right.total()));
    rows
}

fn comparison_table(rows: &[ComparisonRow]) -> String {
    let width = rows
        .iter()
        .map(|row| row.label.chars().count())
        .max()
        .unwrap_or(0)
        .max("Computer".len());
    let mut table = format!("{:<width$}", "Computer");
    for task in BenchmarkTask::ORDER {
        table.push_str(&format!("  {:>8}", task.label()));
    }
    table.push_str(&format!("  {:>8}\n", "Total"));
    for row in rows {
        table.push_str(&format!("{:<width$}", row.label));
        for seconds in row.times {
            table.push_str(&format!("  {seconds:>8.4}"));
        }
        table.push_str(&format!("  {:>8.4}\n", row.total()));
    }
    table.push_str("Times are in seconds; shorter is faster. RunMat measured each reference computer with the same tasks.\n");
    table
}

fn quoted(text: &str) -> String {
    format!("'{}'", text.replace('\'', "''"))
}

fn comparison_figure_source(rows: &[ComparisonRow]) -> String {
    // barh draws the first bar at the bottom, so list the slowest first and
    // the fastest computer ends up on top.
    let ordered: Vec<&ComparisonRow> = rows.iter().rev().collect();
    let totals = ordered
        .iter()
        .map(|row| format!("{:.6}", row.total()))
        .collect::<Vec<_>>()
        .join("; ");
    let labels = ordered
        .iter()
        .map(|row| quoted(&row.label))
        .collect::<Vec<_>>()
        .join(", ");
    let mut source = format!(
        "f = figure('Name', 'Computer Type Comparison');\n\
         totals = [{totals}];\n\
         labels = {{{labels}}};\n\
         barh(totals);\n\
         yticks(1:numel(totals));\n\
         yticklabels(labels);\n\
         xlabel('Total time (seconds)');\n\
         title('bench: total time of LU, FFT, ODE, Sparse, 2-D and 3-D (shorter is faster)');\n"
    );
    if let Some(position) = ordered.iter().position(|row| row.this_computer) {
        source.push_str(&format!(
            "hold on;\nhighlight = zeros(size(totals));\nhighlight({}) = totals({});\nbarh(highlight);\nhold off;\n",
            position + 1,
            position + 1
        ));
    }
    source
}

#[cfg(test)]
#[path = "bench/tests.rs"]
mod tests;
