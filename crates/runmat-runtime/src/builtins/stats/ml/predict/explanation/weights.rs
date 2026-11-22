//! Query-local Gaussian weights for continuous Euclidean predictors.

use super::predictors::{scan, Predictors, Schema, VariableClass};
use super::{check, invalid, CapturedHostAllocation, RootedValue, RuntimeContext, RuntimeError};
use crate::builtins::table::table_variables_ref;
use runmat_value::{NumericDType, Tensor, Value};

pub(super) async fn euclidean(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    layout: &Predictors,
    samples: &Value,
    query: &Value,
    width: f64,
) -> Result<RootedValue, RuntimeError> {
    check(runtime, allocation)?;
    let columns = continuous_columns(runtime, allocation, &layout.schema, samples, query).await?;
    let output = euclidean_for_columns(runtime, allocation, &columns, layout.rows, width).await?;
    RootedValue::in_captured_context(Value::Tensor(output), runtime, allocation)
}

pub(super) async fn euclidean_for_columns(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    columns: &[Column<'_>],
    rows: usize,
    width: f64,
) -> Result<Tensor, RuntimeError> {
    let predictors = columns.len();
    let count = rows
        .checked_mul(predictors)
        .ok_or_else(|| invalid("query distance size overflow"))?;
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(rows)
        .map_err(|_| invalid("unable to allocate query weights"))?;

    // MathWorks LIME Algorithms, steps 3–4: d is Euclidean, p is
    // the predictor count, and the kernel uses d / (sqrt(p) * width).
    // Accumulate the norm of normalized differences so neither the
    // unscaled distances nor sqrt(p)*width have to fit in one f64.
    let root_predictors = (predictors as f64).sqrt();
    let mut norm = 0.0_f64;
    scan(runtime, allocation, count, |index| {
        let row = index / predictors;
        let feature = index % predictors;
        let column = &columns[feature];
        let sample = column.samples.at(row)?;
        norm = norm.hypot(normalized_delta(
            sample,
            column.query,
            width,
            root_predictors,
        ));
        if feature + 1 == predictors {
            weights.push((-0.5 * norm * norm).exp());
            norm = 0.0;
        }
        Ok(())
    })
    .await?;
    check(runtime, allocation)?;
    Tensor::new(weights, vec![rows, 1]).map_err(invalid)
}

fn normalized_delta(sample: f64, query: f64, width: f64, root_predictors: f64) -> f64 {
    let delta = (sample - query).abs();
    if delta.is_finite() {
        (delta / width) / root_predictors
    } else {
        // Admitted values are finite; this happens only for opposite signs.
        // Scale each magnitude before adding to preserve large-width results.
        (sample.abs() / width) / root_predictors + (query.abs() / width) / root_predictors
    }
}

pub(super) struct Column<'a> {
    pub(super) samples: FloatingColumn<'a>,
    pub(super) query: f64,
}

pub(super) enum FloatingColumn<'a> {
    Scalar(f64),
    Tensor { tensor: &'a Tensor, start: usize },
}

impl<'a> FloatingColumn<'a> {
    pub(super) fn from_value(value: &'a Value, start: usize) -> Result<Self, RuntimeError> {
        match value {
            Value::Num(number) if start == 0 => Ok(Self::Scalar(*number)),
            Value::Tensor(tensor) => Ok(Self::Tensor { tensor, start }),
            _ => Err(invalid("continuous predictor storage is inconsistent")),
        }
    }

    pub(super) fn at(&self, row: usize) -> Result<f64, RuntimeError> {
        match self {
            Self::Scalar(number) if row == 0 => Some(*number),
            Self::Scalar(_) => None,
            Self::Tensor { tensor, start } => start
                .checked_add(row)
                .and_then(|index| tensor.numeric_value_at(index))
                .map(|value| value.materialize_f64()),
        }
        .ok_or_else(|| invalid("continuous predictor storage is inconsistent"))
    }
}

pub(super) async fn continuous_columns<'a>(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    schema: &Schema,
    samples: &'a Value,
    query: &'a Value,
) -> Result<Vec<Column<'a>>, RuntimeError> {
    let mut projected = Vec::new();
    let columns = schema.len();
    if columns == 0 {
        return Err(invalid("query weights require at least one predictor"));
    }
    projected
        .try_reserve_exact(columns)
        .map_err(|_| invalid("unable to allocate continuous predictor columns"))?;

    match schema {
        Schema::Matrix { .. } => {
            let rows = super::FloatingMatrix::inspect(samples)
                .ok_or_else(|| invalid("continuous sample matrix is inconsistent"))?
                .rows;
            scan(runtime, allocation, columns, |column| {
                let start = column
                    .checked_mul(rows)
                    .ok_or_else(|| invalid("continuous sample matrix is inconsistent"))?;
                projected.push(Column {
                    samples: FloatingColumn::from_value(samples, start)?,
                    query: FloatingColumn::from_value(query, column)?.at(0)?,
                });
                Ok(())
            })
            .await?;
        }
        Schema::Table(variables) => {
            let (Value::Object(samples), Value::Object(query)) = (samples, query) else {
                return Err(invalid(
                    "continuous predictor table storage is inconsistent",
                ));
            };
            let samples = table_variables_ref(samples)?
                .ok_or_else(|| invalid("continuous sample table is missing its variables"))?;
            let query = table_variables_ref(query)?
                .ok_or_else(|| invalid("continuous query table is missing its variables"))?;
            scan(runtime, allocation, columns, |column| {
                let variable = &variables[column];
                if !matches!(variable.class, VariableClass::Numeric(NumericDType::F32 | NumericDType::F64)) {
                    return Err(super::unsupported(
                        "Euclidean weights currently require continuous single or double predictors; mixed or other table metrics are not implemented",
                    ));
                }
                let samples = samples.fields.get(&variable.name)
                    .ok_or_else(|| invalid("continuous sample table is missing a predictor"))?;
                let query = query.fields.get(&variable.name)
                    .ok_or_else(|| invalid("continuous query table is missing a predictor"))?;
                projected.push(Column {
                    samples: FloatingColumn::from_value(samples, 0)?,
                    query: FloatingColumn::from_value(query, 0)?.at(0)?,
                });
                Ok(())
            })
            .await?;
        }
    }
    Ok(projected)
}
