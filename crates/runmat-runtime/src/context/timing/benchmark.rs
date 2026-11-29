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

/// Columns of a complete bench sample, in MATLAB's documented task order:
/// LU, FFT, ODE, Sparse, 2-D and 3-D.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchmarkTask {
    Numerical(NumericalBenchmarkTask),
    Graphics2d,
    Graphics3d,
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

    /// The RunMat-owned script for this task (recipe
    /// `runmat-bench-numerical-v1`). Every program gathers its outputs, so a
    /// returned call has completed on any provider.
    pub fn recipe(self) -> (&'static str, &'static str) {
        match self {
            Self::Lu => ("runmat_bench_v1_lu.m", BENCH_LU),
            Self::Fft => ("runmat_bench_v1_fft.m", BENCH_FFT),
            Self::Ode => ("runmat_bench_v1_ode.m", BENCH_ODE),
            Self::Sparse => ("runmat_bench_v1_sparse.m", BENCH_SPARSE),
        }
    }
}

impl BenchmarkTask {
    pub const ORDER: [Self; 6] = [
        Self::Numerical(NumericalBenchmarkTask::Lu),
        Self::Numerical(NumericalBenchmarkTask::Fft),
        Self::Numerical(NumericalBenchmarkTask::Ode),
        Self::Numerical(NumericalBenchmarkTask::Sparse),
        Self::Graphics2d,
        Self::Graphics3d,
    ];

    /// Column heading used by the comparison table.
    pub fn label(self) -> &'static str {
        match self {
            Self::Numerical(NumericalBenchmarkTask::Lu) => "LU",
            Self::Numerical(NumericalBenchmarkTask::Fft) => "FFT",
            Self::Numerical(NumericalBenchmarkTask::Ode) => "ODE",
            Self::Numerical(NumericalBenchmarkTask::Sparse) => "Sparse",
            Self::Graphics2d => "2-D",
            Self::Graphics3d => "3-D",
        }
    }

    /// The RunMat-owned script for this task: label and source.
    pub fn recipe(self) -> (&'static str, &'static str) {
        match self {
            Self::Numerical(task) => task.recipe(),
            Self::Graphics2d => ("runmat_bench_v1_2d.m", BENCH_2D),
            Self::Graphics3d => ("runmat_bench_v1_3d.m", BENCH_3D),
        }
    }
}

const BENCH_LU: &str = r#"
n = 512;
i = (1:n)';
j = 1:n;
A = mod(i*17 + j*31 + i*j, 257)/257 + n*eye(n);
[L,U,P] = lu(A);
L = gather(L);
U = gather(U);
P = gather(P);
"#;

const BENCH_FFT: &str = r#"
k = (0:65535)';
signal = cos(k*(2*pi/4096)) + sin(k*(2*pi/1024));
spectrum = gather(fft(signal));
"#;

// Based on the MathWorks R2023a van der Pol example, which describes itself
// as inspired by bench rather than its source.
const BENCH_ODE: &str = r#"
vdp = @(time, y) [y(2); (1-y(1)^2)*y(2)-y(1)];
[t,y] = ode45(vdp, [0 400], [2;0]);
t = gather(t);
y = gather(y);
"#;

const BENCH_SPARSE: &str = r#"
n = 4096;
e = ones(n,1);
A = spdiags([-e,4*e,-e], [-1,0,1], n, n);
x = gather(A\e);
"#;

// Line plots: 20 frames of 8 lines with 2,000 points each, each frame
// flushed with drawnow.
const BENCH_2D: &str = r#"
f = figure('Name', 'bench 2-D');
x = linspace(0, 4*pi, 2000)';
for frame = 1:20
    plot(x, sin(x*(1:8) + frame/10));
    title(sprintf('2-D frame %d', frame));
    drawnow;
end
close(f);
"#;

// A 160-by-160 lit surface turned through 24 views, each flushed with drawnow.
const BENCH_3D: &str = r#"
f = figure('Name', 'bench 3-D');
[X, Y, Z] = peaks(160);
surf(X, Y, Z);
for azimuth = 0:15:345
    view(azimuth, 30);
    drawnow;
end
close(f);
"#;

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
/// task's actual completion. A failure discards the entire N-by-6 result.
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
