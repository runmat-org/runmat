//! One completely measured workload column on the selected physical clock.

use super::{RuntimeObservationClockMode, RuntimePhysicalObservationClock};
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
        HostAllocationPlan,
    },
    RuntimeContext,
};
use crate::{execution::RootedValue, BuiltinResult, RuntimeError};
use runmat_value::{exact_capacity_vec, NumericDType, Tensor, Value};
use std::{
    future::{poll_fn, Future},
    num::NonZeroUsize,
    ops::AsyncFnMut,
};

/// Measure completed calls from an owning host's immutable workload route.
/// Produce an N-by-1 double array in seconds only after every call succeeds.
/// A caller must establish any provider or rendering completion inside its
/// workload; this function measures a returned call, not GPU hardware time.
pub async fn measure_selected_workload_column<E: From<RuntimeError>>(
    runtime: &RuntimeContext,
    repetitions: NonZeroUsize,
    mut run_completed: impl AsyncFnMut() -> Result<(), E>,
) -> Result<RootedValue, E> {
    let allocation = |cause| allocation_error(runtime, cause);
    let captured = CapturedHostAllocation::capture(runtime).map_err(allocation)?;
    let clock = physical_clock(runtime)?;
    let check = || {
        captured.check(runtime).map_err(allocation)?;
        if physical_clock(runtime)?.domain() != clock.domain() {
            return Err(clock_unavailable("selected performance clock changed"));
        }
        captured.check(runtime).map_err(allocation)
    };
    check()?;
    let shape = [repetitions.get(), 1];
    let bytes =
        HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, &shape).map_err(allocation)?;
    let plan = HostAllocationPlan::new(0, bytes).map_err(allocation)?;
    let receipt = captured.admit(runtime, plan).map_err(allocation)?;
    let mut managed = receipt
        .as_ref()
        .map(|receipt| receipt.exact_output_tensor(runtime, NumericDType::F64, &shape))
        .transpose()
        .map_err(allocation)?;
    let mut ordinary = if managed.is_none() {
        let mut output = exact_capacity_vec(shape[0]).map_err(|cause| allocation(cause.into()))?;
        output.resize(shape[0], 0.);
        output
    } else {
        Vec::new()
    };
    let slots = managed.as_mut().map_or_else(
        || ordinary.as_mut_slice(),
        |tensor| {
            tensor
                .as_f64_slice_mut()
                .expect("admitted double benchmark output")
        },
    );
    let mut cooperation = runtime.cpu_cooperation();
    for slot in slots {
        // Keep unrelated scheduler cooperation outside each measured call.
        let turn = cooperation.checkpoint(1).await;
        check()?;
        turn.map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
        let start = clock
            .observe()
            .ok_or_else(|| clock_unavailable("performance clock did not supply a start sample"))?;
        let mut work = std::pin::pin!(cooperation.await_cancellable(run_completed()));
        poll_fn(|context| {
            check()?;
            let result = work.as_mut().poll(context);
            check()?;
            result.map(|result| {
                result.map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))
            })
        })
        .await??;
        let stop = clock
            .observe()
            .ok_or_else(|| clock_unavailable("performance clock did not supply a stop sample"))?;
        *slot = stop
            .checked_elapsed_since(&start)
            .map_err(|_| clock_unavailable("performance clock samples are not comparable"))?
            .as_secs_f64();
    }
    check()?;
    let tensor = match managed {
        Some(output) => {
            if let Some(receipt) = &receipt {
                receipt.checkpoint(runtime).map_err(allocation)?;
            }
            output
                .into_tensor()
                .map_err(|cause| allocation(cause.into()))?
        }
        None => Tensor::new_2d(ordinary, shape[0], shape[1]).map_err(|cause| {
            crate::build_runtime_error(cause)
                .with_builtin("bench")
                .build()
        })?,
    };
    check()?;
    let output = RootedValue::in_captured_context(Value::Tensor(tensor), runtime, &captured)?;
    check()?;
    Ok(output)
}

fn physical_clock(runtime: &RuntimeContext) -> BuiltinResult<RuntimePhysicalObservationClock> {
    runtime
        .service_ports()
        .physical_observation_clock(RuntimeObservationClockMode::Performance)?
        .ok_or_else(|| {
            clock_unavailable("selected host does not provide physical performance time")
        })
}

fn clock_unavailable(message: &'static str) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin("bench")
        .with_identifier("RunMat:bench:PhysicalClockUnavailable")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn allocation_error(runtime: &RuntimeContext, cause: HostAllocationError) -> RuntimeError {
    host_allocation_runtime_error(
        Some(runtime),
        "RunMat:bench:MeasurementAllocation",
        "bench: exact measurement column admission failed",
        cause,
    )
}
