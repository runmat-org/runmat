//! Presentation of admitted supervised-training progress.

use crate::console::{record_console_line, ConsoleStream};

pub(super) fn epoch(
    completed: usize,
    total: usize,
    loss: f64,
    verbose: bool,
) -> crate::BuiltinResult<()> {
    if verbose {
        record_console_line(
            ConsoleStream::Stdout,
            format!("Epoch {completed}/{total}: training loss {loss:.6}"),
        )?;
    }
    Ok(())
}

/// `Plots="training-progress"`: a figure named "Training Progress" with the
/// accuracy (classification) and loss of every iteration and the validation
/// points, drawn through the plotting builtins as any MATLAB figure is.
pub(super) async fn plot(
    history: &super::super::TrainingHistory,
    runtime: Option<&crate::context::RuntimeContext>,
) -> crate::BuiltinResult<()> {
    use runmat_value::{Tensor, Value};
    let text = |value: &str| Value::String(value.into());
    let row = |values: Vec<f64>| {
        let count = values.len();
        Tensor::new(values, vec![1, count])
            .map(Value::Tensor)
            .map_err(|error| {
                crate::builtins::deep_learning::deep_learning_error("trainNetwork", error)
            })
    };
    async fn call(
        runtime: Option<&crate::context::RuntimeContext>,
        name: &str,
        args: Vec<Value>,
    ) -> crate::BuiltinResult<()> {
        match runtime {
            Some(runtime) => crate::call_builtin_async_in_context(runtime, name, &args).await,
            None => crate::call_builtin_async(name, &args).await,
        }
        .map(drop)
    }
    let iterations: Vec<f64> = (1..=history.loss.len()).map(|i| i as f64).collect();
    let validated: Vec<f64> = history
        .validation
        .iter()
        .map(|entry| entry.0 as f64)
        .collect();
    let mut panels = Vec::new();
    if history.classification {
        panels.push((
            "Accuracy (%)",
            history.accuracy.clone(),
            history
                .validation
                .iter()
                .map(|entry| entry.2.unwrap_or(f64::NAN))
                .collect::<Vec<_>>(),
        ));
    }
    panels.push((
        "Loss",
        history.loss.clone(),
        history.validation.iter().map(|entry| entry.1).collect(),
    ));
    // Without a plotting engine (a build with no graphics) training still
    // completes; the figure is replaced by a warning.
    if let Err(error) = call(
        runtime,
        "figure",
        vec![text("Name"), text("Training Progress")],
    )
    .await
    {
        if error.identifier() != Some("RunMat:plot:EngineError") {
            return Err(error);
        }
        return crate::warnings::emit(crate::warnings::WarningRequest {
            builtin: "trainNetwork",
            identifier: "RunMat:trainNetwork:PlotUnavailable",
            message: "The training-progress plot is unavailable: plotting is not available in this session.",
            show_identifier: false,
        });
    }
    let count = panels.len();
    for (index, (label, training, validation)) in panels.into_iter().enumerate() {
        if count > 1 {
            call(
                runtime,
                "subplot",
                vec![
                    Value::Num(count as f64),
                    Value::Num(1.0),
                    Value::Num(index as f64 + 1.0),
                ],
            )
            .await?;
        }
        call(
            runtime,
            "plot",
            vec![row(iterations.clone())?, row(training)?],
        )
        .await?;
        if !validated.is_empty() {
            call(runtime, "hold", vec![text("on")]).await?;
            call(
                runtime,
                "plot",
                vec![row(validated.clone())?, row(validation)?, text("k--o")],
            )
            .await?;
            call(runtime, "hold", vec![text("off")]).await?;
            call(
                runtime,
                "legend",
                vec![text("Training"), text("Validation")],
            )
            .await?;
        }
        if index == 0 {
            call(runtime, "title", vec![text("Training Progress")]).await?;
        }
        call(runtime, "xlabel", vec![text("Iteration")]).await?;
        call(runtime, "ylabel", vec![text(label)]).await?;
    }
    Ok(())
}
