//! Selected batch and query prediction for custom-data regression LIME.

use std::future::{poll_fn, Future};

use crate::call::descriptor::{CallableTarget, RepeatableCallable};
use crate::call::BuiltinArguments;
use crate::context::host_allocation::{
    host_allocation_runtime_error, require_unbounded_workspace, CapturedHostAllocation,
};
use crate::context::{RuntimeContext, RuntimeContextLocalId};
use crate::execution::RootedValue;
use crate::RuntimeError;
use runmat_value::{NumericDType, Value};

/// Immutable inputs and observed predictions for the custom-data branch.
/// This is an unfitted regression seed, not a language-level `lime` value
/// or a claim that a surrogate was fitted.
#[doc(hidden)]
pub struct SelectedLimeRegressionSamples {
    session: RuntimeContextLocalId,
    callable: RepeatableCallable,
    blackbox: RootedValue,
    synthetic_data: RootedValue,
    fitted: RootedValue,
    shape: FloatingMatrix,
}

impl SelectedLimeRegressionSamples {
    pub fn blackbox_model(&self) -> &Value {
        self.blackbox.value()
    }

    pub fn synthetic_data(&self) -> &Value {
        self.synthetic_data.value()
    }

    pub fn fitted(&self) -> &Value {
        self.fitted.value()
    }

    pub fn num_synthetic_data(&self) -> usize {
        self.shape.rows
    }

    /// Evaluate one finite matching query row without rebuilding or
    /// replaying the original sample batch.
    pub async fn predict_query(
        &self,
        runtime: &RuntimeContext,
        query: Value,
    ) -> Result<RootedValue, RuntimeError> {
        if runtime.local_identity() != self.session {
            return Err(unsupported(
                "the regression predictor belongs to another session",
            ));
        }
        let allocation = capture(runtime)?;
        let scope = runtime.prepare_poll_scope()?;
        let query = RootedValue::in_captured_context(query, runtime, &allocation)?;
        scope
            .construct_result_unboxed(move |runtime| async move {
                let shape = FloatingMatrix::inspect(query.value())
                    .ok_or_else(|| invalid("QueryPoint must be a host single or double row"))?;
                if shape.rows != 1
                    || shape.cols != self.shape.cols
                    || shape.dtype != self.shape.dtype
                {
                    return Err(invalid(
                        "QueryPoint must match the custom data's type and predictors",
                    ));
                }
                check_finite(&runtime, &allocation, query.value(), "QueryPoint").await?;
                evaluate(&runtime, &allocation, &self.callable, query.value(), 1).await
            })
            .await
    }
}

impl RuntimeContext {
    /// Actual `CustomSyntheticData` prediction for `Type="regression"` and
    /// an already-bound local callable. The caller supplies the explicit
    /// form; this host path does not register partial language dispatch.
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
        if !matches!(blackbox, Value::BoundFunctionHandle(_) | Value::Closure(_)) {
            return Err(unsupported(
                "this custom-data path requires an already-bound local regression function",
            ));
        }
        let shape = FloatingMatrix::inspect(&synthetic_data).ok_or_else(|| {
            invalid("CustomSyntheticData must be a nonempty host single or double matrix")
        })?;
        let scope = self.prepare_poll_scope()?;
        let blackbox = RootedValue::in_captured_context(blackbox, self, &allocation)?;
        let data = RootedValue::in_captured_context(synthetic_data, self, &allocation)?;
        Ok(scope.construct_result_unboxed(move |runtime| async move {
            check_finite(&runtime, &allocation, data.value(), "CustomSyntheticData").await?;
            let target =
                RootedValue::in_captured_context(blackbox.value().clone(), &runtime, &allocation)?;
            let callable = RepeatableCallable::select_deferred_rooted(Some(&runtime), target)?;
            let fitted =
                evaluate(&runtime, &allocation, &callable, data.value(), shape.rows).await?;
            Ok(SelectedLimeRegressionSamples {
                session: runtime.local_identity(),
                callable,
                blackbox,
                synthetic_data: data,
                fitted,
                shape,
            })
        }))
    }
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

async fn evaluate(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    callable: &RepeatableCallable,
    predictors: &Value,
    rows: usize,
) -> Result<RootedValue, RuntimeError> {
    check(runtime, allocation)?;
    let binding = match callable.selected_target() {
        CallableTarget::Bound(binding) | CallableTarget::BoundLexical { binding, .. } => binding,
        _ => {
            return Err(unsupported(
                "regression predictor has no exact local binding",
            ))
        }
    };
    let check_selected = || {
        check(runtime, allocation)?;
        if !binding.authority.admits_local(&runtime.session_lease())
            || binding.authority.local_lease(binding.function).is_none()
        {
            return Err(unsupported(
                "regression predictor is foreign or no longer live",
            ));
        }
        Ok(())
    };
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
            let mut cooperation = runtime.cpu_cooperation();
            let len = tensor.len();
            for start in (0..len).step_by(1024) {
                let count = (len - start).min(1024);
                if (start..start + count).any(|index| {
                    !tensor
                        .numeric_value_at(index)
                        .is_some_and(|value| value.is_finite())
                }) {
                    return Err(nonfinite());
                }
                cooperation
                    .checkpoint(count as u64)
                    .await
                    .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
                check(runtime, allocation)?;
            }
        }
        _ => return Err(nonfinite()),
    }
    check(runtime, allocation)
}

fn capture(runtime: &RuntimeContext) -> Result<CapturedHostAllocation, RuntimeError> {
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
