//! Synthetic predictor data.
//!
//! Continuous predictors are drawn together from one multivariate normal
//! distribution with the sample mean and covariance (`mean`, `cov`, then
//! `mvnrnd` on the session stream). Each categorical predictor is drawn from
//! a multinomial distribution with the observed level proportions (`rand`
//! on the session stream, inverted through the cumulative proportions).
//! Global locality estimates the parameters from all predictor data; local
//! locality from the `NumNeighbors` nearest neighbors of the query point.

use runmat_value::Value;

use super::data::{numeric_matrix, Block, Kind, Schema};
use super::options::FitControls;
use super::weights::{self, Metric};
use super::{call, invalid};
use crate::context::RuntimeContext;
use crate::BuiltinResult;

pub(super) async fn generate(
    runtime: &RuntimeContext,
    schema: &Schema,
    source: &Block,
    count: usize,
) -> BuiltinResult<Block> {
    if source.rows == 0 {
        return Err(invalid("the predictor data has no complete observations"));
    }
    let continuous: Vec<usize> = (0..schema.len())
        .filter(|&column| schema.kinds[column] == Kind::Continuous)
        .collect();
    let mut columns = vec![Vec::new(); schema.len()];
    if !continuous.is_empty() {
        let observed = weights::matrix(&Block {
            rows: source.rows,
            columns: continuous
                .iter()
                .map(|&column| source.columns[column].clone())
                .collect(),
        })?;
        let mean = call(runtime, "mean", &[observed.clone(), Value::Num(1.0)]).await?;
        let covariance = if source.rows > 1 {
            call(runtime, "cov", &[observed]).await?
        } else {
            call(
                runtime,
                "zeros",
                &[
                    Value::Num(continuous.len() as f64),
                    Value::Num(continuous.len() as f64),
                ],
            )
            .await?
        };
        let draws = call(
            runtime,
            "mvnrnd",
            &[mean, covariance, Value::Num(count as f64)],
        )
        .await?;
        let (rows, cols, values, _) = numeric_matrix(runtime, &draws, "synthetic data").await?;
        if rows != count || cols != continuous.len() {
            return Err(invalid("mvnrnd returned an unexpected sample size"));
        }
        for (index, &column) in continuous.iter().enumerate() {
            columns[column] = values[index * rows..(index + 1) * rows].to_vec();
        }
    }
    for column in 0..schema.len() {
        if schema.kinds[column] != Kind::Categorical {
            continue;
        }
        let levels = schema.levels[column].len();
        let mut counts = vec![0.0_f64; levels];
        for code in &source.columns[column] {
            if !code.is_nan() && (*code as usize) < levels {
                counts[*code as usize] += 1.0;
            }
        }
        let total: f64 = counts.iter().sum();
        if total == 0.0 {
            return Err(invalid(format!(
                "categorical predictor '{}' has no observed categories",
                schema.names[column]
            )));
        }
        let uniform = call(
            runtime,
            "rand",
            &[Value::Num(count as f64), Value::Num(1.0)],
        )
        .await?;
        let (_, _, uniform, _) = numeric_matrix(runtime, &uniform, "synthetic data").await?;
        let mut cumulative = Vec::with_capacity(levels);
        let mut running = 0.0;
        for value in &counts {
            running += value / total;
            cumulative.push(running);
        }
        columns[column] = uniform
            .iter()
            .map(|u| {
                cumulative
                    .iter()
                    .position(|edge| u < edge)
                    .unwrap_or_else(|| counts.iter().rposition(|c| *c > 0.0).unwrap_or(0))
                    as f64
            })
            .collect();
    }
    Ok(Block {
        rows: count,
        columns,
    })
}

/// Zero-based rows of `source` nearest to the query, at most `k` of them.
pub(super) async fn neighbors(
    runtime: &RuntimeContext,
    schema: &Schema,
    metric: &Metric,
    controls: &FitControls,
    source: &Block,
    query: &[f64],
    k: usize,
) -> BuiltinResult<Vec<usize>> {
    let k = k.min(source.rows);
    if let Metric::Continuous(name) = metric {
        let mut args = vec![
            weights::matrix(source)?,
            weights::row(query)?,
            Value::from("K"),
            Value::Num(k as f64),
            Value::from("Distance"),
            Value::string((*name).to_string()),
        ];
        if let Some((option, value)) = weights::parameter(name, controls) {
            args.push(Value::from(option));
            args.push(value);
        }
        let indices = call(runtime, "knnsearch", &args).await?;
        let (_, _, indices, _) = numeric_matrix(runtime, &indices, "neighbors").await?;
        return Ok(indices.iter().map(|index| *index as usize - 1).collect());
    }
    let distances =
        weights::distances(runtime, schema, metric, controls, source, source, query).await?;
    let mut order: Vec<usize> = (0..source.rows).collect();
    order.sort_by(|left, right| distances[*left].total_cmp(&distances[*right]));
    order.truncate(k);
    Ok(order)
}
