//! Completed workload runs on the selected physical clock.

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

/// Columns of a complete bench sample, in MATLAB's documented task order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchmarkTask {
    Numerical(NumericalBenchmarkTask),
    Graphics,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumericalBenchmarkTask {
    Lu,
    Fft,
    Ode,
    Sparse,
}

impl NumericalBenchmarkTask {
    pub const ORDER: [Self; 4] = [Self::Lu, Self::Fft, Self::Ode, Self::Sparse];
}

impl BenchmarkTask {
    pub const ORDER: [Self; 5] = [
        Self::Numerical(NumericalBenchmarkTask::Lu),
        Self::Numerical(NumericalBenchmarkTask::Fft),
        Self::Numerical(NumericalBenchmarkTask::Ode),
        Self::Numerical(NumericalBenchmarkTask::Sparse),
        Self::Graphics,
    ];
}

/// Measure completed calls from an owning host's immutable workload route.
/// Produce an N-by-1 double array in seconds only after every call succeeds.
/// A caller must establish any provider or rendering completion inside its
/// workload; this function measures a returned call, not GPU hardware time.
pub async fn measure_selected_workload_column<E: From<RuntimeError>>(
    runtime: &RuntimeContext,
    repetitions: NonZeroUsize,
    mut run_completed: impl AsyncFnMut() -> Result<(), E>,
) -> Result<RootedValue, E> {
    measure_selected_workloads(runtime, repetitions, &[()], async |_| run_completed().await).await
}

/// Run each complete task in order for every sample. The owner must await each
/// task's actual completion. A failure discards the entire N-by-5 result.
pub async fn measure_selected_benchmark<E: From<RuntimeError>>(
    runtime: &RuntimeContext,
    repetitions: NonZeroUsize,
    run_completed: impl AsyncFnMut(BenchmarkTask) -> Result<(), E>,
) -> Result<RootedValue, E> {
    measure_selected_workloads(runtime, repetitions, &BenchmarkTask::ORDER, run_completed).await
}

/// Measure only a named numerical recipe. No graphics slot or comparison
/// figures are issued by this N-by-4 developer result.
pub async fn measure_selected_numerical_benchmark<E: From<RuntimeError>>(
    runtime: &RuntimeContext,
    repetitions: NonZeroUsize,
    run_completed: impl AsyncFnMut(NumericalBenchmarkTask) -> Result<(), E>,
) -> Result<RootedValue, E> {
    measure_selected_workloads(
        runtime,
        repetitions,
        &NumericalBenchmarkTask::ORDER,
        run_completed,
    )
    .await
}

async fn measure_selected_workloads<T: Copy, E: From<RuntimeError>>(
    runtime: &RuntimeContext,
    repetitions: NonZeroUsize,
    tasks: &[T],
    mut run_completed: impl AsyncFnMut(T) -> Result<(), E>,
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
    let shape = [repetitions.get(), tasks.len()];
    let elements = shape[0]
        .checked_mul(shape[1])
        .ok_or_else(|| allocation(HostAllocationError::Overflow))?;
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
        let mut output = exact_capacity_vec(elements).map_err(|cause| allocation(cause.into()))?;
        output.resize(elements, 0.);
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
    for row in 0..shape[0] {
        for (column, &task) in tasks.iter().enumerate() {
            // Keep unrelated scheduler cooperation outside each measured call.
            let turn = cooperation.checkpoint(1).await;
            check()?;
            turn.map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
            let start = clock.observe().ok_or_else(|| {
                clock_unavailable("performance clock did not supply a start sample")
            })?;
            let mut work = std::pin::pin!(cooperation.await_cancellable(run_completed(task)));
            poll_fn(|context| {
                check()?;
                let result = work.as_mut().poll(context);
                check()?;
                result.map(|result| {
                    result.map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))
                })
            })
            .await??;
            let stop = clock.observe().ok_or_else(|| {
                clock_unavailable("performance clock did not supply a stop sample")
            })?;
            slots[column * shape[0] + row] = stop
                .checked_elapsed_since(&start)
                .map_err(|_| clock_unavailable("performance clock samples are not comparable"))?
                .as_secs_f64();
        }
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
        "bench: exact measurement output admission failed",
        cause,
    )
}
