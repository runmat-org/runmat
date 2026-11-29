//! Retained linear regression model for an explicitly selected fit objective.
//!
//! This owner has no language constructor. The supported learner minimizes
//! the normalized weighted squared loss plus a ridge penalty on coefficients
//! in original predictor units. The intercept is not penalized.

use crate::context::host_allocation::{host_allocation_runtime_error, CapturedHostAllocation};
use crate::context::RuntimeContext;
use crate::execution::CpuCooperationBudget;
use crate::{BuiltinResult, RuntimeError};
use nalgebra::{DMatrix, DVector};

/// A fitted squared-loss ridge model. This value keeps no training rows or
/// callback. Coefficients are in the original selected feature order.
#[doc(hidden)]
pub struct RegressionLinear {
    beta: Vec<f64>,
    bias: f64,
    lambda: f64,
}

impl RegressionLinear {
    pub fn beta(&self) -> &[f64] {
        &self.beta
    }

    pub fn bias(&self) -> f64 {
        self.bias
    }

    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    pub fn predict_row(&self, features: &[f64]) -> BuiltinResult<f64> {
        if features.len() != self.beta.len() || features.iter().any(|value| !value.is_finite()) {
            return Err(invalid(
                "predictors must match the original fitted feature layout",
            ));
        }
        evaluate(&self.beta, self.bias, features)
    }
}

pub(super) fn admit_lambda(lambda: f64) -> BuiltinResult<()> {
    if !lambda.is_finite() || lambda <= 0.0 {
        return Err(invalid(
            "the selected ridge penalty must be finite and positive",
        ));
    }
    Ok(())
}

pub(super) async fn fit_weighted_ridge(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    weights: &[f64],
    columns: usize,
    lambda: f64,
    mut sample: impl FnMut(usize, usize) -> BuiltinResult<f64>,
    response: impl FnMut(usize) -> BuiltinResult<f64>,
) -> BuiltinResult<RegressionLinear> {
    admit_lambda(lambda)?;
    let rows = weights.len();
    let cells = rows.checked_mul(columns);
    if rows == 0
        || allocation.is_managed()
        || rows > 200_000
        || cells.is_none_or(|cells| cells > 200_000)
        || columns
            .checked_mul(columns)
            .and_then(|square| square.checked_mul(rows.max(columns)))
            .is_none_or(|terms| terms > 4_000_000)
    {
        return Err(invalid(
            "weighted ridge design exceeds the selected host workspace",
        ));
    }
    let cells = cells.expect("admitted design size");
    let mut work = Work {
        runtime,
        allocation,
        cooperation: runtime.cpu_cooperation(),
    };
    let mut max = 0.0_f64;
    work.scan(rows, |row| {
        let weight = weights[row];
        if !weight.is_finite() || weight < 0.0 {
            return Err(invalid(
                "observation weights must be finite and nonnegative",
            ));
        }
        max = max.max(weight);
        Ok(())
    })
    .await?;
    if max == 0.0 {
        return Err(invalid("no positively weighted observations"));
    }
    let mut roots = reserved(rows)?;
    let mut sum = 0.0;
    work.scan(rows, |row| {
        let root = weights[row].sqrt() / max.sqrt();
        sum += root * root;
        roots.push(root);
        Ok(())
    })
    .await?;
    let norm = sum.sqrt();
    work.scan(rows, |row| {
        roots[row] /= norm;
        Ok(())
    })
    .await?;

    let mut target = reserved(rows)?;
    let response_mean = work.centered(&roots, &mut target, response).await?;
    let mut design = reserved(cells)?;
    let mut means = reserved(columns)?;
    for column in 0..columns {
        let mean = work
            .centered(&roots, &mut design, |row| sample(row, column))
            .await?;
        means.push(mean);
    }
    work.check()?;
    if columns == 0 {
        return Ok(RegressionLinear {
            beta: Vec::new(),
            bias: response_mean,
            lambda,
        });
    }
    let design = DMatrix::from_vec(rows, columns, design);
    let target = DVector::from_vec(target);
    let beta = super::ridge::solve_weighted_centered_ridge(design, &target, lambda)?;
    work.check()?;
    let beta = beta.as_slice().to_vec();
    let bias = -evaluate(&beta, -response_mean, &means)?;
    Ok(RegressionLinear { beta, bias, lambda })
}

fn evaluate(beta: &[f64], bias: f64, features: &[f64]) -> BuiltinResult<f64> {
    let estimate = beta
        .iter()
        .zip(features)
        .fold(bias, |sum, (&coef, &value)| coef.mul_add(value, sum));
    if !estimate.is_finite() {
        return Err(invalid("prediction or intercept is not representable"));
    }
    Ok(estimate)
}

struct Work<'a> {
    runtime: &'a RuntimeContext,
    allocation: &'a CapturedHostAllocation,
    cooperation: CpuCooperationBudget,
}

impl Work<'_> {
    fn check(&self) -> BuiltinResult<()> {
        self.allocation.check(self.runtime).map_err(|error| {
            host_allocation_runtime_error(
                Some(self.runtime),
                "RunMat:RegressionLinear:Allocation",
                "weighted fit lost its original allocation authority",
                error,
            )
        })
    }

    async fn scan(
        &mut self,
        count: usize,
        mut read: impl FnMut(usize) -> BuiltinResult<()>,
    ) -> BuiltinResult<()> {
        for start in (0..count).step_by(1024) {
            self.check()?;
            let batch = (count - start).min(1024);
            for index in start..start + batch {
                read(index)?;
            }
            self.cooperation
                .checkpoint(batch as u64)
                .await
                .map_err(|error| error.into_runtime_error_in_context(Some(self.runtime)))?;
        }
        self.check()
    }

    /// Append one centered, weighted column. Scaling is temporary during
    /// mean calculation; ridge must apply in original (unstandardized) units.
    async fn centered(
        &mut self,
        roots: &[f64],
        output: &mut Vec<f64>,
        mut read: impl FnMut(usize) -> BuiltinResult<f64>,
    ) -> BuiltinResult<f64> {
        let start = output.len();
        let mut scale = 0.0_f64;
        self.scan(roots.len(), |row| {
            let value = if roots[row] == 0.0 { 0.0 } else { read(row)? };
            if !value.is_finite() {
                return Err(invalid(
                    "positively weighted response and predictors must be finite",
                ));
            }
            scale = scale.max(value.abs());
            output.push(value);
            Ok(())
        })
        .await?;
        if scale == 0.0 {
            return Ok(0.0);
        }
        let values = &mut output[start..];
        let mut mean = 0.0;
        self.scan(roots.len(), |row| {
            mean += ((values[row] / scale) * roots[row]) * roots[row];
            Ok(())
        })
        .await?;
        // The weighted mean lies in [-scale, scale]; the final summation
        // roundoff must not turn a finite domain into an infinite mean.
        mean = mean.clamp(-1.0, 1.0);
        self.scan(roots.len(), |row| {
            values[row] = (((values[row] / scale) - mean) * roots[row]) * scale;
            if !values[row].is_finite() {
                return Err(invalid("weighted centered value is not representable"));
            }
            Ok(())
        })
        .await?;
        Ok(mean * scale)
    }
}

fn reserved(len: usize) -> BuiltinResult<Vec<f64>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| invalid("unable to allocate weighted fit workspace"))?;
    Ok(values)
}

fn invalid(detail: &'static str) -> RuntimeError {
    crate::build_runtime_error(format!("RegressionLinear: {detail}"))
        .with_identifier("RunMat:RegressionLinear:SelectedWeightedFit")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
