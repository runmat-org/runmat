//! predict for the regression model objects RunMat builds as lime simple
//! models: `RegressionLinear` (yfit = X*Beta + Bias) and `RegressionTree`
//! (the mean response of the leaf reached through CutPredictor, CutPoint
//! and CutCategories).
//!
//! RegressionLinear: https://www.mathworks.com/help/stats/regressionlinear.predict.html
//! RegressionTree: https://www.mathworks.com/help/stats/compactregressiontree.predict.html

use runmat_value::{ObjectInstance, Tensor, Value};

use super::linear_model::predict_invalid;
use crate::builtins::common::tensor;
use crate::builtins::table::{is_table_value, table_variables};
use crate::context::RuntimeContext;
use crate::BuiltinResult;

pub(crate) const REGRESSION_LINEAR: &str = "RegressionLinear";
pub(crate) const REGRESSION_TREE: &str = "RegressionTree";

pub(crate) fn is_regression_model(object: &ObjectInstance) -> bool {
    let name = object.class_name().to_string();
    name == REGRESSION_LINEAR || name == REGRESSION_TREE
}

pub(crate) async fn predict_regression_object(
    runtime: Option<&RuntimeContext>,
    object: ObjectInstance,
    xnew: Value,
    rest: &[Value],
) -> BuiltinResult<Vec<Value>> {
    if object.class_name().to_string() == REGRESSION_LINEAR {
        predict_linear(&object, xnew, rest)
    } else {
        predict_tree(runtime, &object, xnew, rest).await
    }
}

fn numbers(object: &ObjectInstance, name: &str) -> BuiltinResult<Vec<f64>> {
    match object.properties().get(name) {
        Some(Value::Num(value)) => Ok(vec![*value]),
        Some(Value::Tensor(tensor)) => Ok(tensor::tensor_values_f64(tensor)),
        _ => Err(predict_invalid(format!("predict: model is missing {name}"))),
    }
}

fn texts(value: Option<&Value>) -> Vec<String> {
    match value {
        Some(Value::StringArray(array)) => array
            .data()
            .iter()
            .map(|element| element.as_str().unwrap_or_default().to_string())
            .collect(),
        Some(Value::String(element)) => vec![element.as_str().unwrap_or_default().to_string()],
        _ => Vec::new(),
    }
}

fn text_option(rest: &[Value]) -> BuiltinResult<bool> {
    // Returns true when ObservationsIn is 'columns'.
    let mut columns = false;
    let mut index = 0;
    while index < rest.len() {
        let name = scalar_text(&rest[index]);
        let value = rest.get(index + 1).and_then(scalar_text);
        match (
            name.as_deref().map(str::to_ascii_lowercase).as_deref(),
            value,
        ) {
            (Some("observationsin"), Some(value)) => match value.to_ascii_lowercase().as_str() {
                "rows" => columns = false,
                "columns" => columns = true,
                _ => {
                    return Err(predict_invalid(
                        "predict: ObservationsIn must be 'rows' or 'columns'",
                    ))
                }
            },
            _ => {
                return Err(predict_invalid(
                    "predict: RegressionLinear accepts only the ObservationsIn name-value argument",
                ))
            }
        }
        index += 2;
    }
    Ok(columns)
}

fn scalar_text(value: &Value) -> Option<String> {
    tensor::value_to_string(value)
}

fn predict_linear(
    object: &ObjectInstance,
    xnew: Value,
    rest: &[Value],
) -> BuiltinResult<Vec<Value>> {
    let columns = text_option(rest)?;
    let beta = numbers(object, "Beta")?;
    let bias = numbers(object, "Bias")?.first().copied().unwrap_or(0.0);
    let x = tensor::value_into_tensor_for("predict", xnew)
        .map_err(|err| predict_invalid(format!("predict: {err}")))?;
    let shape = x.shape();
    if shape.len() > 2 {
        return Err(predict_invalid("predict: X must be a matrix"));
    }
    let (rows, cols) = (shape[0], shape.get(1).copied().unwrap_or(1));
    let (observations, predictors) = if columns { (cols, rows) } else { (rows, cols) };
    if predictors != beta.len() {
        return Err(predict_invalid(format!(
            "predict: X must have {} predictor {}",
            beta.len(),
            if columns { "rows" } else { "columns" }
        )));
    }
    let data = tensor::tensor_values_f64(&x);
    let fitted: Vec<f64> = (0..observations)
        .map(|obs| {
            bias + (0..predictors)
                .map(|p| {
                    let value = if columns {
                        data[obs * rows + p]
                    } else {
                        data[p * rows + obs]
                    };
                    value * beta[p]
                })
                .sum::<f64>()
        })
        .collect();
    Ok(vec![Value::Tensor(
        Tensor::new(fitted, vec![observations, 1])
            .map_err(|err| predict_invalid(format!("predict: {err}")))?,
    )])
}

/// One predictor value of one observation.
#[derive(Clone, Debug, PartialEq)]
enum Entry {
    Number(f64),
    Text(Option<String>),
}

async fn predict_tree(
    runtime: Option<&RuntimeContext>,
    object: &ObjectInstance,
    xnew: Value,
    rest: &[Value],
) -> BuiltinResult<Vec<Value>> {
    if !rest.is_empty() {
        return Err(predict_invalid(
            "predict: RegressionTree Subtrees and name-value options are not supported",
        ));
    }
    let names = texts(object.properties().get("PredictorNames"));
    let cut_predictor = texts(object.properties().get("CutPredictor"));
    let cut_point = numbers(object, "CutPoint")?;
    let children = numbers(object, "Children")?;
    let means = numbers(object, "NodeMean")?;
    let count = means.len();
    if cut_predictor.len() != count || cut_point.len() != count || children.len() != 2 * count {
        return Err(predict_invalid("predict: tree metadata is inconsistent"));
    }
    let categories: Vec<(Vec<Entry>, Vec<Entry>)> = match object.properties().get("CutCategories") {
        Some(Value::Cell(cell)) if cell.data().len() == 2 * count => (0..count)
            .map(|node| {
                (
                    entries(&cell.data()[2 * node]),
                    entries(&cell.data()[2 * node + 1]),
                )
            })
            .collect(),
        _ => vec![(Vec::new(), Vec::new()); count],
    };
    let columns = observation_columns(runtime, xnew, &names).await?;
    let observations = columns.first().map_or(0, Vec::len);
    let mut fitted = Vec::with_capacity(observations);
    let mut node_out = Vec::with_capacity(observations);
    for obs in 0..observations {
        let mut node = 0usize;
        for _ in 0..count {
            if cut_predictor[node].is_empty() {
                break;
            }
            let Some(p) = names.iter().position(|name| *name == cut_predictor[node]) else {
                return Err(predict_invalid(
                    "predict: tree cut predictor is not a predictor",
                ));
            };
            let value = &columns[p][obs];
            let left = if cut_point[node].is_finite() {
                match value {
                    Entry::Number(v) if !v.is_nan() => *v < cut_point[node],
                    _ => break,
                }
            } else if categories[node].0.contains(value) {
                true
            } else if categories[node].1.contains(value) {
                false
            } else {
                // Missing or unseen level: the node's mean.
                break;
            };
            let child = children[if left { node } else { count + node }];
            if !(child >= 1.0 && (child as usize) <= count) {
                break;
            }
            node = child as usize - 1;
        }
        fitted.push(means[node]);
        node_out.push(node as f64 + 1.0);
    }
    let column = |data: Vec<f64>| -> BuiltinResult<Value> {
        Ok(Value::Tensor(
            Tensor::new(data, vec![observations, 1])
                .map_err(|err| predict_invalid(format!("predict: {err}")))?,
        ))
    };
    Ok(vec![column(fitted)?, column(node_out)?])
}

fn entries(value: &Value) -> Vec<Entry> {
    match value {
        Value::Num(v) => vec![Entry::Number(*v)],
        Value::Tensor(tensor) => tensor::tensor_values_f64(tensor)
            .into_iter()
            .map(Entry::Number)
            .collect(),
        Value::StringArray(array) => array
            .data()
            .iter()
            .map(|element| Entry::Text(element.as_str().map(str::to_string)))
            .collect(),
        Value::String(element) => vec![Entry::Text(element.as_str().map(str::to_string))],
        _ => Vec::new(),
    }
}

/// Predictor columns of the new data: matrix columns, or table variables by
/// PredictorNames (numeric variables as numbers, others as text keys).
async fn observation_columns(
    runtime: Option<&RuntimeContext>,
    xnew: Value,
    names: &[String],
) -> BuiltinResult<Vec<Vec<Entry>>> {
    if is_table_value(&xnew) {
        let Value::Object(object) = &xnew else {
            unreachable!("table values are objects")
        };
        let variables =
            table_variables(object).map_err(|err| predict_invalid(format!("predict: {err}")))?;
        let mut columns = Vec::with_capacity(names.len());
        for name in names {
            let value = variables
                .fields
                .get(name)
                .ok_or_else(|| predict_invalid(format!("predict: missing predictor '{name}'")))?;
            if let Ok(tensor) = tensor::value_into_tensor_for("predict", value.clone()) {
                columns.push(
                    tensor::tensor_values_f64(&tensor)
                        .into_iter()
                        .map(Entry::Number)
                        .collect(),
                );
                continue;
            }
            let runtime = runtime.ok_or_else(|| {
                predict_invalid("predict: categorical table predictors need an execution context")
            })?;
            let keys = crate::call_builtin_async_in_context(
                runtime,
                "string",
                std::slice::from_ref(value),
            )
            .await?
            .value()
            .clone();
            columns.push(match keys {
                Value::StringArray(array) => array
                    .data()
                    .iter()
                    .map(|element| Entry::Text(element.as_str().map(str::to_string)))
                    .collect(),
                Value::String(element) => vec![Entry::Text(element.as_str().map(str::to_string))],
                _ => {
                    return Err(predict_invalid(format!(
                        "predict: predictor '{name}' must convert to text"
                    )))
                }
            });
        }
        return Ok(columns);
    }
    let x = tensor::value_into_tensor_for("predict", xnew)
        .map_err(|err| predict_invalid(format!("predict: {err}")))?;
    let shape = x.shape();
    let rows = shape.first().copied().unwrap_or(0);
    let cols = shape.get(1).copied().unwrap_or(1);
    if shape.len() > 2 || cols != names.len() {
        return Err(predict_invalid(format!(
            "predict: X must have {} predictor columns",
            names.len()
        )));
    }
    let data = tensor::tensor_values_f64(&x);
    Ok((0..cols)
        .map(|c| {
            data[c * rows..(c + 1) * rows]
                .iter()
                .map(|v| Entry::Number(*v))
                .collect()
        })
        .collect())
}
