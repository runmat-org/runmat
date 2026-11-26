//! The simple model fitted to the weighted synthetic samples.
//!
//! Linear: categorical predictors become dummy variables with the query
//! point's category as the reference group; weighted group orthogonal
//! matching pursuit (one group per predictor) selects at most
//! `numImportantPredictors` predictors. Regression fits the weighted ridge
//! least-squares model (the fitrlinear objective, Lambda = 1/n), solved
//! exactly. Classification fits `fitclinear` one-vs-all: response +1 where
//! the black box predicts the query point's class, -1 elsewhere.
//!
//! Tree: `fitctree` (classification) or the weighted regression tree with
//! `MaxNumSplits = numImportantPredictors`. Predictor importance is the
//! weighted risk decrease of the splits on each predictor divided by the
//! number of branch nodes.

use runmat_value::{StringArray, Tensor, Value};

use super::data::{numeric_matrix, Block, Kind, Schema};
use super::options::{FitControls, SimpleKind};
use super::regression_tree::{self, Rule};
use super::weights::{column, matrix, row};
use super::{call, invalid};
use crate::builtins::stats::ml::predict::explanation::{capture, group_omp};
use crate::builtins::stats::ml::regression_linear::fit_weighted_ridge;
use crate::context::RuntimeContext;
use crate::BuiltinResult;

pub(super) enum Response {
    Numeric(Vec<f64>),
    Labels {
        keys: Vec<Option<String>>,
        query: Option<String>,
        value: Value,
    },
}

pub(super) struct Surrogate {
    pub model: Value,
    pub fitted: Value,
    pub important: Vec<usize>,
    pub plot_names: Vec<String>,
    pub plot_values: Vec<f64>,
}

pub(super) struct Inputs<'a> {
    pub schema: &'a Schema,
    pub samples: &'a Block,
    pub query: &'a [f64],
    pub weights: &'a [f64],
    pub response: &'a Response,
    pub important: usize,
    pub controls: &'a FitControls,
}

pub(super) async fn fit(runtime: &RuntimeContext, inputs: Inputs<'_>) -> BuiltinResult<Surrogate> {
    match inputs.controls.simple {
        SimpleKind::Linear => linear(runtime, &inputs).await,
        SimpleKind::Tree => tree(runtime, &inputs).await,
    }
}

struct Design {
    columns: Vec<Vec<f64>>,
    names: Vec<String>,
    query: Vec<f64>,
    widths: Vec<usize>,
    predictors: Vec<usize>,
}

fn design(inputs: &Inputs<'_>) -> Design {
    let schema = inputs.schema;
    let mut design = Design {
        columns: Vec::new(),
        names: Vec::new(),
        query: Vec::new(),
        widths: Vec::new(),
        predictors: Vec::new(),
    };
    for predictor in 0..schema.len() {
        let values = &inputs.samples.columns[predictor];
        let q = inputs.query[predictor];
        match schema.kinds[predictor] {
            Kind::Continuous => {
                design.columns.push(values.clone());
                design.names.push(schema.names[predictor].clone());
                design.query.push(q);
                design.widths.push(1);
                design.predictors.push(predictor);
            }
            Kind::Categorical => {
                let mut codes: Vec<usize> = values
                    .iter()
                    .filter(|code| !code.is_nan() && **code != q)
                    .map(|code| *code as usize)
                    .collect();
                codes.sort_unstable();
                codes.dedup();
                if codes.is_empty() {
                    continue;
                }
                for code in &codes {
                    design.columns.push(
                        values
                            .iter()
                            .map(|value| f64::from(*value as usize == *code && !value.is_nan()))
                            .collect(),
                    );
                    design.names.push(format!(
                        "{} ({} vs. {})",
                        schema.names[predictor],
                        schema.level_label(predictor, *code as f64),
                        schema.level_label(predictor, q)
                    ));
                    design.query.push(0.0);
                }
                design.widths.push(codes.len());
                design.predictors.push(predictor);
            }
        }
    }
    design
}

fn numeric_response(response: &Response) -> Vec<f64> {
    match response {
        Response::Numeric(values) => values.clone(),
        Response::Labels { keys, query, .. } => keys
            .iter()
            .map(|key| if key == query { 1.0 } else { -1.0 })
            .collect(),
    }
}

async fn linear(runtime: &RuntimeContext, inputs: &Inputs<'_>) -> BuiltinResult<Surrogate> {
    let design = design(inputs);
    if design.widths.is_empty() {
        return Err(invalid("no predictor varies across the synthetic data"));
    }
    let response = numeric_response(inputs.response);
    let allocation = capture(runtime)?;
    let mut ranked = group_omp::select(
        runtime,
        &allocation,
        &design.widths,
        inputs.weights,
        inputs.important.min(design.widths.len()),
        |row, col| Ok(design.columns[col][row]),
        |row| Ok(response[row]),
    )
    .await?;
    ranked.sort_unstable();
    // Design columns of the selected groups, in predictor order.
    let mut starts = Vec::with_capacity(design.widths.len());
    let mut start = 0;
    for width in &design.widths {
        starts.push(start);
        start += width;
    }
    let selected: Vec<usize> = ranked
        .iter()
        .flat_map(|&group| starts[group]..starts[group] + design.widths[group])
        .collect();
    let owner = |index: usize| -> usize {
        let group = starts
            .iter()
            .rposition(|start| *start <= index)
            .unwrap_or(0);
        design.predictors[group]
    };
    let names: Vec<String> = selected.iter().map(|&c| design.names[c].clone()).collect();
    let query: Vec<f64> = selected.iter().map(|&c| design.query[c]).collect();
    let (model, fitted, beta) = match inputs.response {
        Response::Numeric(_) => {
            if selected.is_empty() {
                return Err(invalid(
                    "the black-box predictions do not vary across the synthetic data",
                ));
            }
            let lambda = 1.0 / inputs.samples.rows as f64;
            let fit = fit_weighted_ridge(
                runtime,
                &allocation,
                inputs.weights,
                selected.len(),
                lambda,
                |row, feature| Ok(design.columns[selected[feature]][row]),
                |row| Ok(response[row]),
            )
            .await?;
            let prediction = fit.predict_row(&query)?;
            let beta = fit.beta().to_vec();
            let model = regression_linear_object(runtime, &names, &beta, fit.bias(), lambda)?;
            (model, Value::Num(prediction), beta)
        }
        Response::Labels { .. } => {
            if selected.is_empty() {
                return Err(invalid(
                    "every synthetic sample has the query point's predicted class; the linear simple model needs samples of other classes",
                ));
            }
            let x = matrix(&Block {
                rows: inputs.samples.rows,
                columns: selected
                    .iter()
                    .map(|&c| design.columns[c].clone())
                    .collect(),
            })?;
            let names_value = string_row(&names)?;
            let model = call(
                runtime,
                "fitclinear",
                &[
                    x,
                    column(&response)?,
                    Value::from("Weights"),
                    column(inputs.weights)?,
                    Value::from("BetaTolerance"),
                    Value::Num(inputs.controls.beta_tolerance),
                    Value::from("PredictorNames"),
                    names_value,
                ],
            )
            .await?;
            let fitted = call(runtime, "predict", &[model.clone(), row(&query)?]).await?;
            let beta = match &model {
                Value::Object(object) => match object.properties().get("Beta") {
                    Some(beta) => numeric_matrix(runtime, beta, "Beta").await?.2,
                    None => vec![1.0; selected.len()],
                },
                _ => vec![1.0; selected.len()],
            };
            (model, fitted, beta)
        }
    };
    let mut important: Vec<usize> = (0..selected.len())
        .filter(|&index| beta.get(index).is_some_and(|b| *b != 0.0))
        .map(|index| owner(selected[index]))
        .collect();
    important.dedup();
    // Plot: one bar per important predictor, the largest dummy for categories.
    let mut plot_names = Vec::new();
    let mut plot_values = Vec::new();
    for &predictor in &important {
        let best = (0..selected.len())
            .filter(|&index| owner(selected[index]) == predictor)
            .max_by(|a, b| beta[*a].abs().total_cmp(&beta[*b].abs()));
        if let Some(index) = best {
            plot_names.push(names[index].clone());
            plot_values.push(beta[index]);
        }
    }
    Ok(Surrogate {
        model,
        fitted,
        important,
        plot_names,
        plot_values,
    })
}

async fn tree(runtime: &RuntimeContext, inputs: &Inputs<'_>) -> BuiltinResult<Surrogate> {
    let schema = inputs.schema;
    let samples = inputs.samples;
    let categorical: Vec<bool> = schema
        .kinds
        .iter()
        .map(|kind| *kind == Kind::Categorical)
        .collect();
    let (model, fitted, importance) = match inputs.response {
        Response::Numeric(response) => {
            let tree = regression_tree::fit(
                &samples.columns,
                &categorical,
                response,
                inputs.weights,
                inputs.important,
            )?;
            let fitted = Value::Num(tree.predict(inputs.query));
            let nodes = tree
                .nodes
                .iter()
                .map(|node| node.split.as_ref().map(|(p, _, l, r)| (*p, *l, *r)))
                .collect::<Vec<_>>();
            let paths = (0..samples.rows)
                .map(|r| path_regression(&tree, &samples.row(r)))
                .collect::<Vec<_>>();
            let importance = importance_from_paths(
                &nodes,
                &paths,
                inputs.weights,
                Impurity::Regression(response),
                schema.len(),
            );
            let model = regression_tree_object(runtime, schema, &tree, inputs.important)?;
            (model, fitted, importance)
        }
        Response::Labels { keys, value, .. } => {
            let names = string_row(&schema.names)?;
            let categorical_flags = Value::LogicalArray(
                runmat_value::LogicalArray::new(
                    categorical.iter().map(|flag| u8::from(*flag)).collect(),
                    vec![1, categorical.len()],
                )
                .map_err(invalid)?,
            );
            let model = call(
                runtime,
                "fitctree",
                &[
                    matrix(samples)?,
                    value.clone(),
                    Value::from("Weights"),
                    column(inputs.weights)?,
                    Value::from("MaxNumSplits"),
                    Value::Num(inputs.important as f64),
                    Value::from("PredictorNames"),
                    names,
                    Value::from("CategoricalPredictors"),
                    categorical_flags,
                ],
            )
            .await?;
            let fitted = call(runtime, "predict", &[model.clone(), row(inputs.query)?]).await?;
            let Value::Object(object) = &model else {
                return Err(invalid("fitctree did not return a tree"));
            };
            let read = |name: &str| object.properties().get(name).cloned();
            let (children, predictors, thresholds, sides) = match (
                read("__RunMatTreeChildren"),
                read("__RunMatTreePredictor"),
                read("__RunMatTreeThreshold"),
                read("__RunMatTreeCategorySide"),
            ) {
                (Some(c), Some(p), Some(t), Some(s)) => (
                    numeric_matrix(runtime, &c, "tree").await?.2,
                    numeric_matrix(runtime, &p, "tree").await?.2,
                    numeric_matrix(runtime, &t, "tree").await?.2,
                    numeric_matrix(runtime, &s, "tree").await?.2,
                ),
                _ => return Err(invalid("fitctree did not return its tree structure")),
            };
            // Categorical routing rows: (1-based node, level, side 1 = left).
            let side_rows = sides.len() / 3;
            let side_of = |node: usize, level: f64| -> Option<bool> {
                (0..side_rows)
                    .find(|&r| sides[r] as usize == node + 1 && sides[side_rows + r] == level)
                    .map(|r| sides[2 * side_rows + r] == 1.0)
            };
            let count = predictors.len();
            let nodes: Vec<Option<(usize, usize, usize)>> = (0..count)
                .map(|node| {
                    (predictors[node] > 0.0 && children[node] > 0.0).then(|| {
                        (
                            predictors[node] as usize - 1,
                            children[node] as usize - 1,
                            children[count + node] as usize - 1,
                        )
                    })
                })
                .collect();
            let paths = (0..samples.rows)
                .map(|r| {
                    let x = samples.row(r);
                    let mut node = 0;
                    let mut path = vec![0];
                    while let Some((p, l, rr)) = nodes[node] {
                        if x[p].is_nan() {
                            break;
                        }
                        let left = if thresholds[node].is_nan() {
                            match side_of(node, x[p]) {
                                Some(left) => left,
                                None => break,
                            }
                        } else {
                            x[p] <= thresholds[node]
                        };
                        node = if left { l } else { rr };
                        path.push(node);
                    }
                    path
                })
                .collect::<Vec<_>>();
            let importance = importance_from_paths(
                &nodes,
                &paths,
                inputs.weights,
                Impurity::Classification(keys),
                schema.len(),
            );
            (model, fitted, importance)
        }
    };
    let important: Vec<usize> = (0..schema.len()).filter(|&p| importance[p] > 0.0).collect();
    let mut order = important.clone();
    order.sort_by(|a, b| importance[*b].total_cmp(&importance[*a]));
    Ok(Surrogate {
        model,
        fitted,
        important,
        plot_names: order.iter().map(|&p| schema.names[p].clone()).collect(),
        plot_values: order.iter().map(|&p| importance[p]).collect(),
    })
}

fn path_regression(tree: &regression_tree::Tree, row: &[f64]) -> Vec<usize> {
    let mut node = 0;
    let mut path = vec![0];
    while let Some((predictor, rule, left, right)) = &tree.nodes[node].split {
        let value = row[*predictor];
        if value.is_nan() {
            break;
        }
        node = match rule {
            Rule::Threshold(t) if value <= *t => *left,
            Rule::Left(codes) if codes.contains(&(value as usize)) => *left,
            _ => *right,
        };
        path.push(node);
    }
    path
}

enum Impurity<'a> {
    Regression(&'a [f64]),
    Classification(&'a [Option<String>]),
}

/// predictorImportance: summed risk decrease of each predictor's splits,
/// divided by the number of branch nodes; risk = node weight share times
/// node impurity (weighted MSE, or Gini's diversity index).
fn importance_from_paths(
    nodes: &[Option<(usize, usize, usize)>],
    paths: &[Vec<usize>],
    weights: &[f64],
    impurity: Impurity<'_>,
    predictors: usize,
) -> Vec<f64> {
    let count = nodes.len();
    let mut weight = vec![0.0; count];
    let mut risk = vec![0.0; count];
    match impurity {
        Impurity::Regression(response) => {
            let mut sum = vec![0.0; count];
            let mut squares = vec![0.0; count];
            for (row, path) in paths.iter().enumerate() {
                for &node in path {
                    weight[node] += weights[row];
                    sum[node] += weights[row] * response[row];
                    squares[node] += weights[row] * response[row] * response[row];
                }
            }
            for node in 0..count {
                if weight[node] > 0.0 {
                    let mean = sum[node] / weight[node];
                    risk[node] = (squares[node] - weight[node] * mean * mean).max(0.0);
                }
            }
        }
        Impurity::Classification(keys) => {
            let mut classes: Vec<Option<String>> = keys.to_vec();
            classes.sort();
            classes.dedup();
            let mut counts = vec![vec![0.0; classes.len()]; count];
            for (row, path) in paths.iter().enumerate() {
                let class = classes.binary_search(&keys[row]).unwrap_or(0);
                for &node in path {
                    weight[node] += weights[row];
                    counts[node][class] += weights[row];
                }
            }
            for node in 0..count {
                if weight[node] > 0.0 {
                    let gini: f64 = 1.0
                        - counts[node]
                            .iter()
                            .map(|c| (c / weight[node]).powi(2))
                            .sum::<f64>();
                    risk[node] = weight[node] * gini;
                }
            }
        }
    }
    let total = weight
        .first()
        .copied()
        .unwrap_or(1.0)
        .max(f64::MIN_POSITIVE);
    let branches = nodes.iter().filter(|node| node.is_some()).count().max(1) as f64;
    let mut importance = vec![0.0; predictors];
    for (parent, node) in nodes.iter().enumerate() {
        if let Some((predictor, left, right)) = node {
            let decrease = (risk[parent] - risk[*left] - risk[*right]) / total;
            importance[*predictor] += decrease.max(0.0) / branches;
        }
    }
    importance
}

fn string_row(names: &[String]) -> BuiltinResult<Value> {
    Ok(Value::StringArray(
        StringArray::new(names.to_vec(), vec![1, names.len()]).map_err(invalid)?,
    ))
}

fn regression_linear_object(
    runtime: &RuntimeContext,
    names: &[String],
    beta: &[f64],
    bias: f64,
    lambda: f64,
) -> BuiltinResult<Value> {
    let fields = [
        ("ResponseName", Value::string("Y".to_string())),
        ("PredictorNames", string_row(names)?),
        ("CategoricalPredictors", empty()),
        ("ResponseTransform", Value::string("none".to_string())),
        ("Beta", column(beta)?),
        ("Bias", Value::Num(bias)),
        ("Lambda", Value::Num(lambda)),
        ("Learner", Value::string("leastsquares".to_string())),
        ("Regularization", Value::string("ridge (L2)".to_string())),
        ("FittedLoss", Value::string("mse".to_string())),
    ];
    object(
        runtime,
        &crate::builtins::stats::ml::model_classes::REGRESSION_LINEAR,
        &fields,
    )
}

fn regression_tree_object(
    runtime: &RuntimeContext,
    schema: &Schema,
    tree: &regression_tree::Tree,
    max_splits: usize,
) -> BuiltinResult<Value> {
    let count = tree.nodes.len();
    let mut children = vec![0.0; count * 2];
    let mut cut_categories = Vec::with_capacity(count * 2);
    let mut cut_predictor = Vec::with_capacity(count);
    let mut cut_point = Vec::with_capacity(count);
    let mut is_branch = Vec::with_capacity(count);
    for (index, node) in tree.nodes.iter().enumerate() {
        match &node.split {
            Some((predictor, rule, left, right)) => {
                children[index] = (*left + 1) as f64;
                children[count + index] = (*right + 1) as f64;
                cut_predictor.push(schema.names[*predictor].clone());
                cut_point.push(match rule {
                    Rule::Threshold(t) => *t,
                    Rule::Left(_) => f64::NAN,
                });
                match rule {
                    Rule::Threshold(_) => {
                        cut_categories.push(empty());
                        cut_categories.push(empty());
                    }
                    Rule::Left(codes) => {
                        let levels = schema.levels[*predictor].len();
                        let right: Vec<usize> =
                            (0..levels).filter(|code| !codes.contains(code)).collect();
                        cut_categories.push(level_set(schema, *predictor, codes)?);
                        cut_categories.push(level_set(schema, *predictor, &right)?);
                    }
                }
                is_branch.push(1.0);
            }
            None => {
                cut_predictor.push(String::new());
                cut_point.push(f64::NAN);
                is_branch.push(0.0);
                cut_categories.push(empty());
                cut_categories.push(empty());
            }
        }
    }
    let means: Vec<f64> = tree.nodes.iter().map(|node| node.mean).collect();
    let mut parameters = runmat_value::UnboundedStructValueBuilder::new();
    parameters.insert("MaxNumSplits", Value::Num(max_splits as f64));
    parameters.insert("MinParentSize", Value::Num(10.0));
    parameters.insert("MinLeafSize", Value::Num(1.0));
    parameters.insert("SplitCriterion", Value::string("mse".to_string()));
    let categorical = schema
        .categorical_indices()
        .iter()
        .map(|index| (*index + 1) as f64)
        .collect::<Vec<_>>();
    let fields = [
        ("ResponseName", Value::string("Y".to_string())),
        ("PredictorNames", string_row(&schema.names)?),
        (
            "CategoricalPredictors",
            if categorical.is_empty() {
                empty()
            } else {
                row(&categorical)?
            },
        ),
        ("NumNodes", Value::Num(count as f64)),
        (
            "CutPredictor",
            Value::StringArray(StringArray::new(cut_predictor, vec![count, 1]).map_err(invalid)?),
        ),
        ("CutPoint", column(&cut_point)?),
        (
            "CutCategories",
            Value::Cell(runmat_value::CellArray::new(cut_categories, count, 2).map_err(invalid)?),
        ),
        (
            "Children",
            Value::Tensor(Tensor::new(children, vec![count, 2]).map_err(invalid)?),
        ),
        ("IsBranchNode", column(&is_branch)?),
        ("NodeMean", column(&means)?),
        ("ModelParameters", Value::Struct(parameters.finish())),
    ];
    object(
        runtime,
        &crate::builtins::stats::ml::model_classes::REGRESSION_TREE,
        &fields,
    )
}

/// Category values of a categorical split side: the predictor's numeric
/// level values for matrix data, its level labels for table data.
fn level_set(schema: &Schema, predictor: usize, codes: &[usize]) -> BuiltinResult<Value> {
    if schema.table {
        let labels: Vec<String> = codes
            .iter()
            .filter_map(|code| schema.levels[predictor].get(*code).cloned())
            .collect();
        let width = labels.len();
        Ok(Value::StringArray(
            StringArray::new(labels, vec![1, width]).map_err(invalid)?,
        ))
    } else {
        let values: Vec<f64> = codes
            .iter()
            .filter_map(|code| schema.level_values[predictor].get(*code).copied())
            .collect();
        row(&values)
    }
}

fn object(
    runtime: &RuntimeContext,
    class: &'static crate::class_registry::model_class::ModelClass,
    fields: &[(&str, Value)],
) -> BuiltinResult<Value> {
    let borrowed: Vec<(&str, &Value)> = fields.iter().map(|(name, value)| (*name, value)).collect();
    class.construct(Some(runtime), &borrowed)
}

pub(super) fn empty() -> Value {
    Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).expect("empty"))
}
