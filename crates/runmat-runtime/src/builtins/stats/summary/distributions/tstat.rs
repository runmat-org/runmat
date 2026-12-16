//! Elementwise Student-t distribution moments.
use super::*;
use crate::context::host_allocation::CapturedHostAllocation;
mod gpu;
mod host;

#[runtime_builtin(
    name = "tstat",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::stats::summary::distributions::tstat"
)]
pub(crate) async fn tstat_context(
    runtime: Option<crate::context::RuntimeContext>,
    nu: Value,
) -> BuiltinResult<Value> {
    evaluate(runtime.as_ref(), nu).await
}

fn admit_workspace(runtime: Option<&crate::context::RuntimeContext>) -> BuiltinResult<()> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime, "tstat",
        "finite host-memory execution is unsupported; moment output and provider restoration storage do not yet have a complete resource bound",
    )
}

async fn evaluate(
    runtime: Option<&crate::context::RuntimeContext>,
    nu: Value,
) -> BuiltinResult<Value> {
    let count = crate::output_count::current_output_count_in(runtime).unwrap_or(1);
    if count > 2 {
        return Err(normal_error("tstat", "tstat: expected at most two outputs"));
    }
    // Reject unsupported classes before gathering a resident payload.
    if !matches!(&nu, Value::Num(_) | Value::Tensor(_) | Value::GpuTensor(_))
        || is_typed_integer_value(&nu)
        || is_logical_value(&nu)
    {
        return Err(normal_error(
            "tstat",
            "tstat: nu must be real single or double",
        ));
    }
    let authority = runtime
        .map(|runtime| {
            CapturedHostAllocation::capture(runtime)
                .map(|authority| (runtime, authority))
                .map_err(|source| host::allocation_error(runtime, source))
        })
        .transpose()?;
    if let Some((runtime, authority)) = &authority {
        if authority.control_owner().is_some() && !matches!(&nu, Value::GpuTensor(_)) {
            return host::evaluate(runtime, authority, &nu, count.max(1)).await;
        }
    }
    // The selected GPU transaction does not yet have a complete managed
    // bound for recipe scratch, provider registration and output metadata.
    admit_workspace(runtime)?;
    let check = || {
        if let Some((runtime, authority)) = &authority {
            authority
                .check(runtime)
                .map_err(|source| host::allocation_error(runtime, source))?;
        }
        Ok::<(), RuntimeError>(())
    };
    let mut cooperation = super::super::inferential::Cooperation::new(runtime);
    cooperation.completed(0).await?;
    check()?;
    if let Value::GpuTensor(input) = &nu {
        if let Some(output) = gpu::evaluate(runtime, input, count, &check).await? {
            return Ok(output);
        }
    }
    numeric_inputs("tstat", &[&nu], NumericShapePolicy::Broadcast)?;
    let rest = crate::call::FunctionArgumentView::from_slice(&[]);
    let (mean_plan, variance_plan) = {
        let _selected = runtime.map(crate::context::RuntimeContext::enter);
        let mean = NormalOutputPlan::inspect("tstat", &nu, rest)?;
        let variance = (count == 2)
            .then(|| NormalOutputPlan::inspect("tstat", &nu, rest))
            .transpose()?;
        (mean, variance)
    };
    let nu = {
        use std::{future::Future, task::Poll};

        // Readback can suspend inside the provider. Recheck the starting host
        // allocation policy before each poll and before accepting its result.
        let mut gather = std::pin::pin!(admission::normal_value_to_tensor_in_context(
            "tstat", "nu", nu, runtime,
        ));
        std::future::poll_fn(|cx| {
            if let Err(error) = check() {
                return Poll::Ready(Err(error));
            }
            gather.as_mut().poll(cx).map(|result| check().and(result))
        })
        .await?
    };
    let shape = nu.shape().to_vec();
    let mut means = Vec::with_capacity(nu.len());
    let mut variances = Vec::with_capacity(if count == 2 { nu.len() } else { 0 });
    let quantum = runtime.map_or(1024, host::scan_quantum);
    for start in (0..nu.len()).step_by(quantum) {
        let end = start.saturating_add(quantum).min(nu.len());
        for index in start..end {
            let value = match nu
                .numeric_value_at(index)
                .expect("validated floating tensor")
            {
                NumericScalar::F64(value) => value,
                NumericScalar::F32(value) => f64::from(value),
                _ => unreachable!("admitted real floating input"),
            };
            let (mean, variance) = moments(value);
            means.push(mean);
            if count == 2 {
                variances.push(variance);
            }
        }
        cooperation.completed(end - start).await?;
        check()?;
    }
    cooperation.completed(0).await?;
    let finish = |plan: NormalOutputPlan, shape, data| {
        check()?;
        let result = {
            let _selected = runtime.map(crate::context::RuntimeContext::enter);
            plan.finish("tstat", shape, data)
        };
        check()?;
        result
    };
    if let Some(variance_plan) = variance_plan {
        let mean = finish(mean_plan, shape.clone(), means)?;
        let variance = finish(variance_plan, shape, variances)?;
        Ok(Value::output_list(vec![mean, variance]))
    } else {
        finish(mean_plan, shape, means)
    }
}

#[cfg(test)]
async fn tstat_builtin(nu: Value) -> BuiltinResult<Value> {
    evaluate(None, nu).await
}

fn moments(nu: f64) -> (f64, f64) {
    let mean = if nu > 1.0 { 0.0 } else { f64::NAN };
    // MATLAB reports undefined variance as NaN, including 1 < nu <= 2.
    // nu = Inf takes the limit of the documented formula: nu/(nu-2) =
    // 1/(1-2/nu) -> 1, the standard normal variance (Inf/Inf would be NaN).
    let variance = if nu == f64::INFINITY {
        1.0
    } else if nu > 2.0 {
        nu / (nu - 2.0)
    } else {
        f64::NAN
    };
    (mean, variance)
}

#[cfg(test)]
mod tests;
