use super::{default_labels, render_chart, ParsedHeatmap};
use crate::builtins::{
    plotting::{plotting_error, state::ConfusionData, style::value_as_string},
    stats::ml::confusionmat::{chart_counts, chart_labels},
};
use crate::{BuiltinResult, RuntimeError};
use runmat_value::{Tensor, Value};

fn invalid(message: impl Into<String>) -> RuntimeError {
    plotting_error("confusionchart", message)
}
fn text(value: &Value) -> BuiltinResult<String> {
    value_as_string(value)
        .map_err(|e| invalid(e.to_string()))?
        .ok_or_else(|| invalid("expected scalar text"))
}

pub(crate) fn normalization_name(value: &Value) -> BuiltinResult<&'static str> {
    match text(value)?.to_ascii_lowercase().as_str() {
        "absolute" => Ok("absolute"),
        "row-normalized" => Ok("row-normalized"),
        "column-normalized" => Ok("column-normalized"),
        "total-normalized" => Ok("total-normalized"),
        _ => Err(invalid("unknown confusion matrix normalization")),
    }
}

pub(crate) fn normalize_counts(counts: &Tensor, mode: &str) -> BuiltinResult<Tensor> {
    if mode == "absolute" {
        return Ok(counts.clone());
    }
    let n = counts.rows();
    let mut cells = counts.materialize_f64();
    let group = |i: usize| match mode {
        "row-normalized" => i % n,
        "column-normalized" => i / n,
        _ => 0,
    };
    let mut totals = vec![0.; n];
    for (i, x) in cells.iter().enumerate() {
        totals[group(i)] += x;
    }
    for (i, x) in cells.iter_mut().enumerate() {
        let total = totals[group(i)];
        if total != 0.0 {
            *x /= total;
        }
    }
    Tensor::new(cells, vec![n, n]).map_err(invalid)
}

pub(crate) fn summary_name(value: &Value, row: bool) -> BuiltinResult<&'static str> {
    match text(value)?.to_ascii_lowercase().as_str() {
        "off" => Ok("off"),
        "absolute" => Ok("absolute"),
        "total-normalized" => Ok("total-normalized"),
        "row-normalized" if row => Ok("row-normalized"),
        "column-normalized" if !row => Ok("column-normalized"),
        _ => Err(invalid("invalid normalization for this summary axis")),
    }
}

/// Render summaries outside the matrix so ClassLabels and NormalizedValues
/// continue to describe only the original categories.
pub(crate) struct ChartView {
    pub cells: Tensor,
    pub labels: Vec<Vec<String>>,
    pub x: Vec<String>,
    pub y: Vec<String>,
}

impl ConfusionData {
    pub(crate) fn chart_view(
        &self,
        matrix: &Tensor,
        classes: &[String],
    ) -> BuiltinResult<ChartView> {
        let n = self.counts.rows();
        let ticks = |mode| {
            let mut names = classes.to_vec();
            if mode != "off" {
                names.extend(["Correct".to_owned(), "Incorrect".to_owned()]);
            }
            names
        };
        let x = ticks(self.row_summary);
        let y = ticks(self.column_summary);
        let rows = y.len();
        let mut cells = vec![f64::NAN; rows * x.len()];
        let mut labels = vec![vec![String::new(); rows]; x.len()];
        let values = matrix.materialize_f64();
        let counts = self.counts.materialize_f64();
        let total = counts.iter().sum::<f64>();
        for (col, column) in super::heatmap_cell_labels(matrix).into_iter().enumerate() {
            cells[col * rows..col * rows + n].copy_from_slice(&values[col * n..col * n + n]);
            labels[col][..n].clone_from_slice(&column);
        }
        for (row, mode) in [(true, self.row_summary), (false, self.column_summary)] {
            if mode == "off" {
                continue;
            }
            for i in 0..n {
                let correct = counts[i * n + i];
                let wrong = (0..n)
                    .filter(|&j| j != i)
                    .map(|j| counts[if row { j * n + i } else { i * n + j }])
                    .sum::<f64>();
                let divisor = match mode {
                    "absolute" => 1.,
                    "total-normalized" => total,
                    _ => correct + wrong,
                };
                for (side, count) in [correct, wrong].into_iter().enumerate() {
                    let (r, c) = if row { (i, n + side) } else { (n + side, i) };
                    if divisor > 0. {
                        let value = count / divisor;
                        cells[c * rows + r] = value;
                        labels[c][r] = if mode == "absolute" {
                            count.to_string()
                        } else {
                            format!("{:.1}%", 100. * value)
                        };
                    }
                }
            }
        }
        Ok(ChartView {
            cells: Tensor::new(cells, vec![rows, x.len()]).map_err(invalid)?,
            labels,
            x,
            y,
        })
    }
}

pub(super) async fn chart(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<f64> {
    if crate::output_count::current_output_count().is_some_and(|n| n > 1) {
        return Err(invalid("confusionchart returns one chart"));
    }
    use crate::builtins::plotting::{
        op_common::axes_target::prepare_graphics_target, properties::PlotHandle,
    };
    let builtin = "confusionchart";
    // A scalar count can coincide with a numeric figure alias. Only an
    // object in the first position selects a container.
    let mut parent = match args.first() {
        Some(value @ Value::HandleObject(_)) => Some(
            prepare_graphics_target(runtime, builtin, value)?
                .ok_or_else(|| invalid("expected a live figure"))?,
        ),
        _ => None,
    };
    let offset = usize::from(parent.is_some());
    let total = args.len();
    let prefix = if (total - offset).is_multiple_of(2) {
        2
    } else {
        1
    };
    if runmat_builtins::CONFUSIONCHART_DESCRIPTOR
        .option_names(prefix + offset, total)
        .is_none()
    {
        return Err(invalid(
            "provide counts or two label vectors followed by property pairs",
        ));
    }
    let mut args = args.into_iter().skip(offset);
    let first = args.next().expect("checked prefix");
    let second = if prefix == 2 { args.next() } else { None };
    let mut mode = "absolute";
    let mut row_summary = "off";
    let mut column_summary = "off";
    let mut rest = Vec::new();
    while let Some(name) = args.next() {
        let value = args.next().expect("checked pair");
        match text(&name)?.to_ascii_lowercase().as_str() {
            "parent" => {
                if parent.is_some() {
                    return Err(invalid("specify the parent only once"));
                }
                parent = Some(
                    prepare_graphics_target(runtime, builtin, &value)?
                        .ok_or_else(|| invalid("expected a live figure"))?,
                );
            }
            "normalization" => mode = normalization_name(&value)?,
            "rowsummary" => row_summary = summary_name(&value, true)?,
            "columnsummary" => column_summary = summary_name(&value, false)?,
            "title" | "xlabel" | "ylabel" | "fontsize" => rest.extend([name, value]),
            _ => return Err(invalid("unsupported confusion chart property")),
        }
    }
    let target = parent
        .map(|p| {
            if !matches!(p.handle(), PlotHandle::Figure(_)) {
                return Err(invalid("expected a figure parent"));
            }
            p.resolve_axes(builtin)
        })
        .transpose()?;
    let matrix = matches!(&first,Value::Tensor(t) if t.rows()>1 && t.cols()>1);
    let (counts, labels) = match second {
        Some(predicted) if !matrix => chart_counts(first, predicted).await?,
        labels => {
            if !matches!(first, Value::Tensor(_) | Value::Num(_) | Value::Int(_)) {
                return Err(invalid("expected a real square matrix of counts"));
            }
            let raw = Tensor::try_from(&first).map_err(invalid)?;
            let n = raw.rows();
            if n == 0 || n != raw.cols() || raw.shape().iter().skip(2).any(|&d| d != 1) {
                return Err(invalid("expected a nonempty square matrix of counts"));
            }
            let data = raw.materialize_f64();
            if data
                .iter()
                .any(|&x| x < 0. || x.fract() != 0. || x > 9007199254740991.)
            {
                return Err(invalid(
                    "counts must be nonnegative integers representable exactly as doubles",
                ));
            }
            let labels = match labels {
                Some(value) => chart_labels(value)?,
                None => default_labels(n),
            };
            (Tensor::new(data, vec![n, n]).map_err(invalid)?, labels)
        }
    };
    if labels.is_empty()
        || labels.len() != counts.rows()
        || labels
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len()
            != labels.len()
    {
        return Err(invalid("provide one distinct label per class"));
    }
    let color_data = normalize_counts(&counts, mode)?;
    for (key, label) in [("XLabel", "Predicted Class"), ("YLabel", "True Class")] {
        if !rest
            .chunks_exact(2)
            .any(|pair| text(&pair[0]).is_ok_and(|s| s.eq_ignore_ascii_case(key)))
        {
            rest.extend([Value::from(key), Value::from(label)]);
        }
    }
    render_chart(
        ParsedHeatmap {
            x_labels: labels.clone(),
            y_labels: labels,
            color_data,
            rest,
        },
        Some(ConfusionData {
            counts,
            normalization: mode,
            row_summary,
            column_summary,
        }),
        target,
        runtime,
    )
    .await
}
