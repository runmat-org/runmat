//! Distances from the query point and the squared exponential kernel.
//!
//! Continuous metrics run on `pdist2` (the distance owner) or the custom
//! distance function. The mixed-data metrics goodall3 and ofd have no other
//! owner; they are defined here (Boriah, Chandola and Kumar, "Similarity
//! measures for categorical data", 2008):
//!
//! - goodall3: a matching category contributes p(v)^2 = f(f-1)/(N(N-1)),
//!   small for infrequent values; a mismatch contributes 1.
//! - ofd: a match contributes 0; a mismatch contributes
//!   1 - 1/(1 + log(N/f(x)) log(N/f(q))), larger for less frequent values.
//!
//! In both, a continuous predictor contributes |x - q| / range, the range
//! taken from the predictor data, and the distance is the mean contribution
//! over the p predictors, so each mismatch adds 1/p.

use runmat_value::{Tensor, Value};

use super::data::{numeric_matrix, Block, Kind, Schema};
use super::options::{is_mixed_metric, Distance, FitControls};
use super::{call, invalid};
use crate::context::RuntimeContext;
use crate::BuiltinResult;

/// The metric resolved against the data layout.
#[derive(Clone, Debug)]
pub(super) enum Metric {
    Continuous(&'static str),
    Mixed(&'static str),
    Handle(Value),
}

pub(super) fn resolve(schema: &Schema, controls: &FitControls) -> BuiltinResult<Metric> {
    let mixed = schema.has_categorical();
    match &controls.distance {
        Distance::Default if mixed => Ok(Metric::Mixed("goodall3")),
        Distance::Default => Ok(Metric::Continuous("euclidean")),
        Distance::Named(name) if is_mixed_metric(name) => Ok(Metric::Mixed(name)),
        Distance::Named(name) if mixed => Err(invalid(format!(
            "Distance '{name}' applies to continuous predictors only; use 'goodall3' or 'ofd' for data with categorical predictors"
        ))),
        Distance::Named(name) => Ok(Metric::Continuous(name)),
        Distance::Handle(_) if mixed => Err(invalid(
            "a custom Distance function applies to continuous predictors only; use 'goodall3' or 'ofd' for data with categorical predictors",
        )),
        Distance::Handle(handle) => Ok(Metric::Handle(handle.clone())),
    }
}

/// The metric parameter for `pdist2`/`knnsearch`, when one was given.
pub(super) fn parameter(metric: &str, controls: &FitControls) -> Option<(&'static str, Value)> {
    match metric {
        "seuclidean" => controls.scale.clone().map(|scale| ("Scale", scale)),
        "mahalanobis" => controls.cov.clone().map(|cov| ("Cov", cov)),
        "minkowski" => controls.p.map(|p| ("P", Value::Num(p))),
        _ => None,
    }
}

/// Distances from `query` to every row of `samples`. `reference` is the
/// predictor data that supplies frequencies and ranges for mixed metrics.
pub(super) async fn distances(
    runtime: &RuntimeContext,
    schema: &Schema,
    metric: &Metric,
    controls: &FitControls,
    reference: &Block,
    samples: &Block,
    query: &[f64],
) -> BuiltinResult<Vec<f64>> {
    let distances = match metric {
        Metric::Continuous(name) => {
            let mut args = vec![
                matrix(samples)?,
                row(query)?,
                Value::string((*name).to_string()),
            ];
            if let Some((_, value)) = parameter(name, controls) {
                args.push(value);
            }
            let result = call(runtime, "pdist2", &args).await?;
            numeric_matrix(runtime, &result, "distances").await?.2
        }
        Metric::Handle(handle) => {
            let result = call(
                runtime,
                "feval",
                &[handle.clone(), row(query)?, matrix(samples)?],
            )
            .await?;
            let (rows, cols, values, _) =
                numeric_matrix(runtime, &result, "the Distance function output").await?;
            if rows * cols != samples.rows || (rows != samples.rows && samples.rows > 1) {
                return Err(invalid(
                    "the Distance function must return one distance per observation in a column",
                ));
            }
            values
        }
        Metric::Mixed(name) => mixed(schema, name, reference, samples, query),
    };
    if distances.len() != samples.rows {
        return Err(invalid(
            "the distance computation returned the wrong number of values",
        ));
    }
    Ok(distances)
}

fn mixed(
    schema: &Schema,
    name: &str,
    reference: &Block,
    samples: &Block,
    query: &[f64],
) -> Vec<f64> {
    let p = schema.len() as f64;
    let n = reference.rows as f64;
    let mut out = vec![0.0; samples.rows];
    for (column, kind) in schema.kinds.iter().enumerate() {
        let values = &samples.columns[column];
        let q = query[column];
        match kind {
            Kind::Continuous => {
                let (low, high) = reference.columns[column]
                    .iter()
                    .filter(|v| !v.is_nan())
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                        (lo.min(*v), hi.max(*v))
                    });
                let range = high - low;
                for (distance, value) in out.iter_mut().zip(values) {
                    if range > 0.0 && range.is_finite() {
                        *distance += ((value - q).abs() / range).min(1.0);
                    }
                }
            }
            Kind::Categorical => {
                let levels = schema.levels[column].len() + 1;
                let mut counts = vec![0.0_f64; levels];
                for code in &reference.columns[column] {
                    if !code.is_nan() {
                        counts[(*code as usize).min(levels - 1)] += 1.0;
                    }
                }
                let frequency = |code: f64| counts[(code as usize).min(levels - 1)].max(1.0);
                for (distance, value) in out.iter_mut().zip(values) {
                    *distance += if *value == q {
                        if name == "goodall3" {
                            let f = frequency(q);
                            if n > 1.0 {
                                f * (f - 1.0) / (n * (n - 1.0))
                            } else {
                                0.0
                            }
                        } else {
                            0.0
                        }
                    } else if name == "goodall3" {
                        1.0
                    } else {
                        let ln = |f: f64| (n.max(1.0) / f).ln();
                        1.0 - 1.0 / (1.0 + ln(frequency(*value)) * ln(frequency(q)))
                    };
                }
            }
        }
    }
    out.iter_mut().for_each(|distance| *distance /= p);
    out
}

/// w = exp(-(d / (sqrt(p) * sigma))^2 / 2), one weight per sample.
pub(super) fn kernel(distances: &[f64], predictors: usize, width: f64) -> BuiltinResult<Vec<f64>> {
    let scale = (predictors as f64).sqrt() * width;
    let weights: Vec<f64> = distances
        .iter()
        .map(|d| {
            let r = d / scale;
            if r.is_nan() {
                0.0
            } else {
                (-0.5 * r * r).exp()
            }
        })
        .collect();
    if !weights.iter().any(|w| *w > 0.0) {
        return Err(invalid(
            "every synthetic sample has zero weight; increase KernelWidth or use a scaled Distance",
        ));
    }
    Ok(weights)
}

pub(super) fn matrix(block: &Block) -> BuiltinResult<Value> {
    let mut data = Vec::with_capacity(block.rows * block.columns.len());
    for column in &block.columns {
        data.extend_from_slice(column);
    }
    Ok(Value::Tensor(
        Tensor::new(data, vec![block.rows, block.columns.len()]).map_err(invalid)?,
    ))
}

pub(super) fn row(values: &[f64]) -> BuiltinResult<Value> {
    Ok(Value::Tensor(
        Tensor::new(values.to_vec(), vec![1, values.len()]).map_err(invalid)?,
    ))
}

pub(super) fn column(values: &[f64]) -> BuiltinResult<Value> {
    Ok(Value::Tensor(
        Tensor::new(values.to_vec(), vec![values.len(), 1]).map_err(invalid)?,
    ))
}
