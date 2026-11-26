//! Selected batch and query prediction for regression LIME.

use std::future::{poll_fn, Future};

use crate::builtins::common::random;
use crate::builtins::stats::random::mvnrnd::ContinuousHostNormal;
use crate::builtins::stats::summary::cov::continuous_observation_moments;
use crate::call::descriptor::{CallableTarget, RepeatableCallable};
use crate::call::BuiltinArguments;
use crate::context::host_allocation::{
    host_allocation_runtime_error, require_unbounded_workspace, CapturedHostAllocation,
};
use crate::context::{RuntimeContext, RuntimeContextLocalId};
use crate::execution::RootedValue;
use crate::RuntimeError;
use runmat_accelerate_api::CovNormalization;
use runmat_value::{NumericDType, Tensor, Value};

#[path = "explanation/group_omp.rs"]
pub(in crate::builtins::stats::ml) mod group_omp;
#[path = "explanation/predictors.rs"]
mod predictors;
#[path = "explanation/weights.rs"]
mod weights;
use super::super::regression_linear::{self, RegressionLinear};
use predictors::{Predictors, Schema};

/// Immutable inputs and observed predictions for the selected regression seed.
/// This is an unfitted regression seed, not a language-level `lime` value
/// or a claim that a surrogate was fitted.
#[doc(hidden)]
pub struct SelectedLimeRegressionSamples {
    session: RuntimeContextLocalId,
    callable: RepeatableCallable,
    blackbox: RootedValue,
    training_data: Option<RootedValue>,
    synthetic_data: RootedValue,
    fitted: RootedValue,
    predictors: Predictors,
}

/// Original, zero-based predictor identities in selection order. Table
/// names borrow the selected sample declaration; numeric columns have no name.
#[doc(hidden)]
pub struct SelectedLimePredictorSelection<'a> {
    ranked: Vec<usize>,
    schema: &'a Schema,
}

impl SelectedLimePredictorSelection<'_> {
    pub fn ranked_predictors(&self) -> impl ExactSizeIterator<Item = (usize, Option<&str>)> + '_ {
        self.ranked
            .iter()
            .map(|&index| (index, self.schema.name(index)))
    }
}

/// One fitted continuous local explanation. The model is retained separately
/// from the black-box predictions and exposes its actual coefficients and
/// prediction operation. The query and its observed prediction stay rooted.
#[doc(hidden)]
pub struct SelectedLimeRegressionFit<'a> {
    selection: SelectedLimePredictorSelection<'a>,
    query: RootedValue,
    blackbox_fitted: RootedValue,
    simple_model: RegressionLinear,
    simple_model_fitted: f64,
}

impl<'a> SelectedLimeRegressionFit<'a> {
    pub fn selection(&self) -> &SelectedLimePredictorSelection<'a> {
        &self.selection
    }

    pub fn query_point(&self) -> &Value {
        self.query.value()
    }

    pub fn blackbox_fitted(&self) -> &Value {
        self.blackbox_fitted.value()
    }

    pub fn simple_model(&self) -> &RegressionLinear {
        &self.simple_model
    }

    pub fn simple_model_fitted(&self) -> f64 {
        self.simple_model_fitted
    }
}

struct SelectedQueryDesign<'a> {
    columns: Vec<weights::Column<'a>>,
    weights: Tensor,
    response: weights::FloatingColumn<'a>,
    ranked: Vec<usize>,
}

impl SelectedLimeRegressionSamples {
    pub fn blackbox_model(&self) -> &Value {
        self.blackbox.value()
    }

    pub fn synthetic_data(&self) -> &Value {
        self.synthetic_data.value()
    }

    /// The original observations for generated samples; custom data has no X.
    pub fn training_data(&self) -> Option<&Value> {
        self.training_data.as_ref().map(RootedValue::value)
    }

    pub fn fitted(&self) -> &Value {
        self.fitted.value()
    }

    pub fn num_synthetic_data(&self) -> usize {
        self.predictors.rows
    }

    /// Compute Gaussian weights in retained sample order for the default
    /// continuous Euclidean metric. `None` uses the documented width of 0.75.
    /// This operation does not call the black box or fit a surrogate.
    #[doc(hidden)]
    pub async fn query_euclidean_weights(
        &self,
        runtime: &RuntimeContext,
        query: Value,
        kernel_width: Option<f64>,
    ) -> Result<RootedValue, RuntimeError> {
        self.require_session(runtime)?;
        let width = selected_kernel_width(kernel_width)?;
        let allocation = capture(runtime)?;
        let scope = runtime.prepare_poll_scope()?;
        let query = RootedValue::in_captured_context(query, runtime, &allocation)?;
        scope
            .construct_result_unboxed(move |runtime| async move {
                Predictors::inspect(
                    &runtime,
                    &allocation,
                    query.value(),
                    Some(&self.predictors.schema),
                )
                .await?;
                weights::euclidean(
                    &runtime,
                    &allocation,
                    &self.predictors,
                    self.synthetic_data.value(),
                    query.value(),
                    width,
                )
                .await
            })
            .await
    }

    /// Rank continuous predictors using the existing query-local Gaussian
    /// weights, then stop at the requested number or exhausted numerical
    /// signal. Each original continuous variable is one group. This does not
    /// fit a surrogate, infer categorical encoding, or replay the black box.
    #[doc(hidden)]
    pub async fn select_query_regression_predictors(
        &self,
        runtime: &RuntimeContext,
        query: Value,
        kernel_width: Option<f64>,
        max_predictors: usize,
    ) -> Result<SelectedLimePredictorSelection<'_>, RuntimeError> {
        self.require_session(runtime)?;
        let width = selected_kernel_width(kernel_width)?;
        let allocation = capture(runtime)?;
        let schema = &self.predictors.schema;
        group_omp::admit_work(self.predictors.rows, schema.len(), max_predictors)?;
        let scope = runtime.prepare_poll_scope()?;
        let query = RootedValue::in_captured_context(query, runtime, &allocation)?;
        let ranked = scope
            .construct_result_unboxed(move |runtime| async move {
                Ok(self
                    .prepare_query_design(
                        &runtime,
                        &allocation,
                        query.value(),
                        width,
                        max_predictors,
                    )
                    .await?
                    .ranked)
            })
            .await?;
        Ok(SelectedLimePredictorSelection { ranked, schema })
    }

    /// Fit a continuous surrogate under the explicitly selected squared-loss
    /// ridge objective. The MATLAB LIME default learner and solver controls
    /// are not inferred from the standalone fitrlinear defaults.
    #[doc(hidden)]
    pub async fn fit_query_regression_least_squares_ridge(
        &self,
        runtime: &RuntimeContext,
        query: Value,
        kernel_width: Option<f64>,
        max_predictors: usize,
        lambda: f64,
    ) -> Result<SelectedLimeRegressionFit<'_>, RuntimeError> {
        self.require_session(runtime)?;
        let width = selected_kernel_width(kernel_width)?;
        let allocation = capture(runtime)?;
        regression_linear::admit_lambda(lambda)?;
        let schema = &self.predictors.schema;
        group_omp::admit_work(self.predictors.rows, schema.len(), max_predictors)?;
        let scope = runtime.prepare_poll_scope()?;
        let query = RootedValue::in_captured_context(query, runtime, &allocation)?;
        scope
            .construct_result_unboxed(move |runtime| async move {
                let (ranked, simple_model, simple_model_fitted) = {
                    let design = self
                        .prepare_query_design(
                            &runtime,
                            &allocation,
                            query.value(),
                            width,
                            max_predictors,
                        )
                        .await?;
                    let model = regression_linear::fit_weighted_ridge(
                        &runtime,
                        &allocation,
                        exact_weights(&design.weights)?,
                        design.ranked.len(),
                        lambda,
                        |row, feature| design.columns[design.ranked[feature]].samples.at(row),
                        |row| design.response.at(row),
                    )
                    .await?;
                    let features = design
                        .ranked
                        .iter()
                        .map(|&index| design.columns[index].query)
                        .collect::<Vec<_>>();
                    let prediction = model.predict_row(&features)?;
                    (design.ranked, model, prediction)
                };
                // Do not start the callback on an invalid or unsolved request.
                // This is the one exact query; the original sample batch stays retained.
                let blackbox_fitted =
                    evaluate(&runtime, &allocation, &self.callable, query.value(), 1).await?;
                Ok(SelectedLimeRegressionFit {
                    selection: SelectedLimePredictorSelection { ranked, schema },
                    query,
                    blackbox_fitted,
                    simple_model,
                    simple_model_fitted,
                })
            })
            .await
    }

    async fn prepare_query_design<'a>(
        &'a self,
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        query: &'a Value,
        width: f64,
        max_predictors: usize,
    ) -> Result<SelectedQueryDesign<'a>, RuntimeError> {
        let rows = self.predictors.rows;
        let schema = &self.predictors.schema;
        check_callable(runtime, allocation, &self.callable)?;
        Predictors::inspect(runtime, allocation, query, Some(schema)).await?;
        let columns = weights::continuous_columns(
            runtime,
            allocation,
            schema,
            self.synthetic_data.value(),
            query,
        )
        .await?;
        let weights =
            weights::euclidean_for_columns(runtime, allocation, &columns, rows, width).await?;
        let response = weights::FloatingColumn::from_value(self.fitted.value(), 0)?;
        let groups = vec![1; columns.len()];
        let ranked = group_omp::select(
            runtime,
            allocation,
            &groups,
            exact_weights(&weights)?,
            max_predictors,
            |row, column| columns[column].samples.at(row),
            |row| response.at(row),
        )
        .await?;
        check_callable(runtime, allocation, &self.callable)?;
        Ok(SelectedQueryDesign {
            columns,
            weights,
            response,
            ranked,
        })
    }

    /// Evaluate one finite matching query row without rebuilding or
    /// replaying the original sample batch.
    pub async fn predict_query(
        &self,
        runtime: &RuntimeContext,
        query: Value,
    ) -> Result<RootedValue, RuntimeError> {
        self.require_session(runtime)?;
        let allocation = capture(runtime)?;
        let scope = runtime.prepare_poll_scope()?;
        let query = RootedValue::in_captured_context(query, runtime, &allocation)?;
        scope
            .construct_result_unboxed(move |runtime| async move {
                Predictors::inspect(
                    &runtime,
                    &allocation,
                    query.value(),
                    Some(&self.predictors.schema),
                )
                .await?;
                evaluate(&runtime, &allocation, &self.callable, query.value(), 1).await
            })
            .await
    }

    fn require_session(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        if runtime.local_identity() == self.session {
            Ok(())
        } else {
            Err(unsupported(
                "the regression predictor belongs to another session",
            ))
        }
    }
}

fn exact_weights(weights: &Tensor) -> Result<&[f64], RuntimeError> {
    weights
        .as_f64_slice()
        .ok_or_else(|| invalid("query weights have no exact host-double storage"))
}

fn selected_kernel_width(kernel_width: Option<f64>) -> Result<f64, RuntimeError> {
    let width = kernel_width.unwrap_or(0.75);
    if !width.is_finite() || width <= 0.0 {
        return Err(invalid("KernelWidth must be finite and positive"));
    }
    Ok(width)
}

impl RuntimeContext {
    /// Actual `CustomSyntheticData` prediction for `Type="regression"` and
    /// an already-bound local callable. The caller supplies the explicit
    /// form, with a real host matrix or an ordinary table with one value per
    /// variable and observation. Nested, sparse, and device predictors and
    /// predictors with missing values are not admitted by this staged path.
    /// It does not register partial language dispatch.
    #[doc(hidden)]
    pub fn prepare_selected_lime_regression_samples(
        &self,
        blackbox: Value,
        synthetic_data: Value,
    ) -> Result<
        impl Future<Output = Result<SelectedLimeRegressionSamples, RuntimeError>>,
        RuntimeError,
    > {
        let allocation = capture(self)?;
        require_local_function(&blackbox)?;
        let scope = self.prepare_poll_scope()?;
        let blackbox = RootedValue::in_captured_context(blackbox, self, &allocation)?;
        let data = RootedValue::in_captured_context(synthetic_data, self, &allocation)?;
        Ok(scope.construct_result_unboxed(move |runtime| async move {
            let predictors = Predictors::inspect(&runtime, &allocation, data.value(), None).await?;
            let callable = select_callable(&runtime, &allocation, &blackbox)?;
            observe_samples(
                &runtime,
                &allocation,
                blackbox,
                callable,
                None,
                data,
                predictors,
            )
            .await
        }))
    }

    /// Unfitted global generation for a selected continuous regression
    /// function. Estimate one multivariate normal from all finite numeric
    /// observation rows, draw from the selected stream, and predict the
    /// generated batch once. The caller supplies covariance normalization
    /// until the reference's exact estimator is verified. Missing-data
    /// fitting, tables, and local generation are not enabled here.
    /// Managed workspaces still fail before capture.
    #[doc(hidden)]
    pub fn prepare_selected_lime_global_regression_samples(
        &self,
        blackbox: Value,
        observations: Value,
        sample_count: Option<usize>,
        normalization: CovNormalization,
    ) -> Result<
        impl Future<Output = Result<SelectedLimeRegressionSamples, RuntimeError>>,
        RuntimeError,
    > {
        let allocation = capture(self)?;
        require_local_function(&blackbox)?;
        let matrix = FloatingMatrix::inspect(&observations).ok_or_else(|| {
            invalid("global numeric sampling requires a host single or double matrix")
        })?;
        let sample_count = sample_count.unwrap_or(5000);
        admit_global_work(matrix, sample_count)?;
        let scope = self.prepare_poll_scope()?;
        let blackbox = RootedValue::in_captured_context(blackbox, self, &allocation)?;
        let observations = RootedValue::in_captured_context(observations, self, &allocation)?;
        Ok(scope.construct_result_unboxed(move |runtime| async move {
            let x = observations.value();
            let layout = Predictors::inspect(&runtime, &allocation, x, None).await?;
            let callable = select_callable(&runtime, &allocation, &blackbox)?;
            let scalar;
            let input = match x {
                Value::Tensor(input) => input,
                Value::Num(number) => {
                    scalar = Tensor::new(vec![*number], vec![1, 1]).map_err(invalid)?;
                    &scalar
                }
                _ => unreachable!("admitted continuous host observations"),
            };
            let (mean, covariance) = continuous_observation_moments(input, normalization)?;
            check(&runtime, &allocation)?;
            let distribution = ContinuousHostNormal::prepare(
                mean,
                &covariance,
                sample_count,
                matrix.dtype == NumericDType::F32,
            )?;
            drop(covariance);
            let samples = {
                check(&runtime, &allocation)?;
                let mut turn = random::acquire_original_turn(Some(&runtime), "lime").await?;
                check_callable(&runtime, &allocation, &callable)?;
                distribution.draw(&mut turn, "lime")?
            };
            check(&runtime, &allocation)?;
            let predictors = Predictors::inspect(&runtime, &allocation, &samples, None).await?;
            if predictors.rows != sample_count || predictors.schema != layout.schema {
                return Err(invalid(
                    "generated predictors do not match the admitted schema",
                ));
            }
            let data = RootedValue::in_captured_context(samples, &runtime, &allocation)?;
            observe_samples(
                &runtime,
                &allocation,
                blackbox,
                callable,
                Some(observations),
                data,
                predictors,
            )
            .await
        }))
    }
}

fn admit_global_work(matrix: FloatingMatrix, count: usize) -> Result<(), RuntimeError> {
    // Bound the existing synchronous covariance, factorization, and draw.
    const MAX_TERMS: usize = 1_000_000;
    let columns = matrix.cols;
    let sides = matrix.rows.max(count).max(columns);
    if count == 0
        || columns
            .checked_mul(columns)
            .and_then(|square| square.checked_mul(sides))
            .is_none_or(|terms| terms > MAX_TERMS)
    {
        return Err(invalid(
            "global sampling count or host work is outside the admitted range",
        ));
    }
    Ok(())
}

fn require_local_function(value: &Value) -> Result<(), RuntimeError> {
    if matches!(value, Value::BoundFunctionHandle(_) | Value::Closure(_)) {
        Ok(())
    } else {
        Err(unsupported(
            "regression sampling requires an already-bound local function",
        ))
    }
}

fn select_callable(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    blackbox: &RootedValue,
) -> Result<RepeatableCallable, RuntimeError> {
    let target = RootedValue::in_captured_context(blackbox.value().clone(), runtime, allocation)?;
    let callable = RepeatableCallable::select_deferred_rooted(Some(runtime), target)?;
    check_callable(runtime, allocation, &callable)?;
    Ok(callable)
}

async fn observe_samples(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    blackbox: RootedValue,
    callable: RepeatableCallable,
    training_data: Option<RootedValue>,
    synthetic_data: RootedValue,
    predictors: Predictors,
) -> Result<SelectedLimeRegressionSamples, RuntimeError> {
    let fitted = evaluate(
        runtime,
        allocation,
        &callable,
        synthetic_data.value(),
        predictors.rows,
    )
    .await?;
    Ok(SelectedLimeRegressionSamples {
        session: runtime.local_identity(),
        callable,
        blackbox,
        training_data,
        synthetic_data,
        fitted,
        predictors,
    })
}

#[derive(Clone, Copy)]
struct FloatingMatrix {
    rows: usize,
    cols: usize,
    dtype: NumericDType,
}

impl FloatingMatrix {
    fn inspect(value: &Value) -> Option<Self> {
        match value {
            Value::Num(_) => Some(Self {
                rows: 1,
                cols: 1,
                dtype: NumericDType::F64,
            }),
            Value::Tensor(tensor) if tensor.validate_shape().is_ok() => {
                let [rows, cols] = tensor.shape() else {
                    return None;
                };
                let dtype = tensor.numeric_dtype();
                (*rows != 0 && *cols != 0 && matches!(dtype, NumericDType::F64 | NumericDType::F32))
                    .then_some(Self {
                        rows: *rows,
                        cols: *cols,
                        dtype,
                    })
            }
            _ => None,
        }
    }
}

fn check_callable(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    callable: &RepeatableCallable,
) -> Result<(), RuntimeError> {
    check(runtime, allocation)?;
    let binding = match callable.selected_target() {
        CallableTarget::Bound(binding) | CallableTarget::BoundLexical { binding, .. } => binding,
        _ => {
            return Err(unsupported(
                "regression predictor has no exact local binding",
            ))
        }
    };
    if !binding.authority.admits_local(&runtime.session_lease())
        || binding.authority.local_lease(binding.function).is_none()
    {
        return Err(unsupported(
            "regression predictor is foreign or no longer live",
        ));
    }
    Ok(())
}

async fn evaluate(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    callable: &RepeatableCallable,
    predictors: &Value,
    rows: usize,
) -> Result<RootedValue, RuntimeError> {
    let check_selected = || check_callable(runtime, allocation, callable);
    check_selected()?;
    let arguments =
        BuiltinArguments::from_borrowed(std::slice::from_ref(predictors), Some(runtime))?;
    let mut call = std::pin::pin!(callable.invoke_retained(Some(runtime), arguments, 1));
    let result = poll_fn(|cx| {
        check_selected()?;
        let result = call.as_mut().poll(cx);
        check_selected()?;
        result
    })
    .await
    .and_then(|result| result.try_into_single())
    .map_err(|mut failure| {
        // A failed callback may already have performed effects. Do not replay it.
        failure.gpu_gather_retry = crate::GpuGatherRetry::Never;
        failure
    })?;
    let shape = FloatingMatrix::inspect(result.value());
    if !shape.is_some_and(|shape| shape.rows == rows && shape.cols == 1) {
        return Err(invalid(
            "a regression function must return one single or double prediction per row in a column",
        ));
    }
    check_finite(
        runtime,
        allocation,
        result.value(),
        "regression predictions",
    )
    .await?;
    check_selected()?;
    Ok(result)
}

async fn check_finite(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    input: &Value,
    label: &str,
) -> Result<(), RuntimeError> {
    let nonfinite = || invalid(format!("{label} contains nonfinite values"));
    check(runtime, allocation)?;
    match input {
        Value::Num(value) if value.is_finite() => {}
        Value::Tensor(tensor) => {
            return predictors::scan(runtime, allocation, tensor.len(), |index| {
                if tensor
                    .numeric_value_at(index)
                    .is_some_and(|value| value.is_finite())
                {
                    Ok(())
                } else {
                    Err(nonfinite())
                }
            })
            .await;
        }
        _ => return Err(nonfinite()),
    }
    check(runtime, allocation)
}

pub(in crate::builtins::stats::ml) fn capture(
    runtime: &RuntimeContext,
) -> Result<CapturedHostAllocation, RuntimeError> {
    require_unbounded_workspace(
        Some(runtime),
        "lime",
        "retained prediction requires an unbounded workspace",
    )?;
    let allocation = CapturedHostAllocation::capture(runtime)
        .map_err(|error| allocation_error(runtime, error))?;
    if allocation.is_managed() {
        return Err(allocation_error(
            runtime,
            crate::context::host_allocation::HostAllocationError::StaleAuthority,
        ));
    }
    Ok(allocation)
}

fn check(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
) -> Result<(), RuntimeError> {
    allocation
        .check(runtime)
        .map_err(|error| allocation_error(runtime, error))
}

fn allocation_error(
    runtime: &RuntimeContext,
    error: crate::context::host_allocation::HostAllocationError,
) -> RuntimeError {
    host_allocation_runtime_error(
        Some(runtime),
        "RunMat:Placement:InsufficientResourceEvidence",
        "lime prediction lost its original allocation authority",
        error,
    )
}

fn invalid(message: impl Into<String>) -> RuntimeError {
    error("RunMat:lime:InvalidArgument", message.into())
}

fn unsupported(message: &str) -> RuntimeError {
    error("RunMat:lime:SelectedPredictorUnavailable", message.into())
}

fn error(identifier: &'static str, message: String) -> RuntimeError {
    crate::build_runtime_error(format!("lime: {message}"))
        .with_builtin("lime")
        .with_identifier(identifier)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
