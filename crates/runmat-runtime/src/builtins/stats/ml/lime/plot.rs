//! `plot(results)`: a horizontal bar graph of the simple model's
//! coefficients (linear) or predictor importance (tree), drawn through the
//! `barh`, tick, label and title builtins of the plotting owner.

use runmat_value::{StringArray, Tensor, Value};

use super::data::{level_keys, numeric_matrix};
use super::object::{Fields, PLOT_NAMES, PLOT_VALUES};
use super::options::{FitControls, SimpleKind};
use super::{call, invalid};
use crate::context::RuntimeContext;
use crate::BuiltinResult;

/// Draw `results` into `axes` (or the current axes) and return the figure.
pub(crate) async fn plot_lime(
    runtime: Option<&RuntimeContext>,
    axes: Option<Value>,
    results: &Value,
) -> BuiltinResult<f64> {
    let runtime =
        runtime.ok_or_else(|| invalid("plot of a lime object requires an execution context"))?;
    let fields = Fields::read(results)?;
    if matches!(fields.get("SimpleModel"), Value::Tensor(t) if t.is_empty()) {
        return Err(invalid(
            "the lime object has no simple model; fit one with fit(results,queryPoint,numImportantPredictors)",
        ));
    }
    let controls = FitControls::from_value(fields.get(super::object::OPTIONS))?;
    let names = level_keys(runtime, fields.get(PLOT_NAMES))
        .await
        .unwrap_or_default();
    let values = numeric_matrix(runtime, fields.get(PLOT_VALUES), "plot values")
        .await
        .map(|m| m.2)
        .unwrap_or_default();
    // Largest magnitude at the top: barh draws the first bar at the bottom.
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|a, b| values[*a].abs().total_cmp(&values[*b].abs()));
    let bars: Vec<f64> = order.iter().map(|&i| values[i]).collect();
    let labels: Vec<String> = order
        .iter()
        .map(|&i| names.get(i).cloned().flatten().unwrap_or_default())
        .collect();
    let with_axes = |mut args: Vec<Value>| {
        if let Some(axes) = &axes {
            args.insert(0, axes.clone());
        }
        args
    };
    let count = bars.len();
    let heights = Value::Tensor(Tensor::new(bars, vec![count, 1]).map_err(invalid)?);
    call(runtime, "barh", &with_axes(vec![heights])).await?;
    if count > 0 {
        let ticks: Vec<f64> = (1..=count).map(|i| i as f64).collect();
        let ticks = Value::Tensor(Tensor::new(ticks, vec![1, count]).map_err(invalid)?);
        call(runtime, "yticks", &with_axes(vec![ticks])).await?;
        let labels = Value::StringArray(StringArray::new(labels, vec![1, count]).map_err(invalid)?);
        call(runtime, "yticklabels", &with_axes(vec![labels])).await?;
    }
    let (heading, axis) = match controls.simple {
        SimpleKind::Linear => ("LIME with Linear Model", "Coefficient"),
        SimpleKind::Tree => ("LIME with Decision Tree Model", "Predictor Importance"),
    };
    call(runtime, "xlabel", &with_axes(vec![Value::from(axis)])).await?;
    call(
        runtime,
        "ylabel",
        &with_axes(vec![Value::from("Predictor")]),
    )
    .await?;
    call(runtime, "title", &with_axes(vec![Value::from(heading)])).await?;
    let blackbox = prediction_text(runtime, fields.get("BlackboxFitted")).await?;
    let simple = match (fields.get("SimpleModelFitted"), controls.simple) {
        (Value::Num(sign), SimpleKind::Linear) if is_classification(&fields) => {
            if *sign > 0.0 {
                blackbox.clone()
            } else {
                format!("Not {blackbox}")
            }
        }
        (value, _) => prediction_text(runtime, value).await?,
    };
    let lines = Value::StringArray(
        StringArray::new(
            vec![
                format!("Blackbox Model Prediction: {blackbox}"),
                format!("Simple Model Prediction: {simple}"),
            ],
            vec![2, 1],
        )
        .map_err(invalid)?,
    );
    call(runtime, "subtitle", &with_axes(vec![lines])).await?;
    let figure = call(runtime, "gcf", &[]).await?;
    match figure {
        Value::Num(handle) => Ok(handle),
        other => numeric_matrix(runtime, &other, "figure")
            .await
            .map(|m| m.2.first().copied().unwrap_or(f64::NAN)),
    }
}

fn is_classification(fields: &Fields) -> bool {
    crate::builtins::common::random_args::keyword_of(fields.get("Type"))
        .ok()
        .flatten()
        .is_some_and(|text| text == "classification")
}

async fn prediction_text(runtime: &RuntimeContext, value: &Value) -> BuiltinResult<String> {
    if let Value::Num(number) = value {
        return Ok(format_number(*number));
    }
    Ok(level_keys(runtime, value)
        .await?
        .into_iter()
        .next()
        .flatten()
        .unwrap_or_default())
}

fn format_number(value: f64) -> String {
    if value.fract() == 0.0 && value.abs() < 1e15 {
        format!("{}", value as i64)
    } else {
        format!("{value:.4}")
    }
}
