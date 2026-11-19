//! Immutable numerical benchmark recipes and their selected timing route.

use crate::{
    ExecutableSource, ExecutableUnit, InvocationControl, ProcedureInvocation, RunError,
    RunMatSession,
};
use runmat_runtime::{
    context::{
        measure_selected_numerical_benchmark, measure_selected_workload_column,
        NumericalBenchmarkTask, RuntimeContext,
    },
    execution::RootedValue,
};
use std::{num::NonZeroUsize, ops::AsyncFnMut};

pub const NUMERICAL_BENCHMARK_RECIPE_V1: &str = "runmat-bench-numerical-v1";

/// Immutable Core executables from one RunMat-owned benchmark recipe.
pub struct CompiledNumericalBenchmark {
    lu: ExecutableUnit,
    fft: ExecutableUnit,
    ode: ExecutableUnit,
    sparse: ExecutableUnit,
}

impl CompiledNumericalBenchmark {
    pub fn recipe(&self) -> &'static str {
        NUMERICAL_BENCHMARK_RECIPE_V1
    }

    fn unit(&self, task: NumericalBenchmarkTask) -> &ExecutableUnit {
        match task {
            NumericalBenchmarkTask::Lu => &self.lu,
            NumericalBenchmarkTask::Fft => &self.fft,
            NumericalBenchmarkTask::Ode => &self.ode,
            NumericalBenchmarkTask::Sparse => &self.sparse,
        }
    }
}

fn numerical_source(task: NumericalBenchmarkTask) -> ExecutableSource {
    let (path, text) = match task {
        NumericalBenchmarkTask::Lu => (
            "runmat_bench_v1_lu.m",
            r#"
n = 512;
i = (1:n)';
j = 1:n;
A = mod(i*17 + j*31 + i*j, 257)/257 + n*eye(n);
[L,U,P] = lu(A);
L = gather(L);
U = gather(U);
P = gather(P);
"#,
        ),
        NumericalBenchmarkTask::Fft => (
            "runmat_bench_v1_fft.m",
            r#"
k = (0:65535)';
signal = cos(k*(2*pi/4096)) + sin(k*(2*pi/1024));
spectrum = gather(fft(signal));
"#,
        ),
        NumericalBenchmarkTask::Ode => (
            "runmat_bench_v1_ode.m",
            // Based on the MathWorks R2023a van der Pol example, which
            // describes itself as inspired by bench rather than its source.
            r#"
[t,y] = ode45(@vdp_bench, [0 20000], [2;0]);
t = gather(t);
y = gather(y);

function dy = vdp_bench(time, y)
    dy = [y(2); (1-y(1)^2)*y(2)-y(1)];
end
"#,
        ),
        NumericalBenchmarkTask::Sparse => (
            "runmat_bench_v1_sparse.m",
            r#"
n = 4096;
e = ones(n,1);
A = spdiags([-e,4*e,-e], [-1,0,1], n, n);
x = gather(A\e);
"#,
        ),
    };
    ExecutableSource::new(NUMERICAL_BENCHMARK_RECIPE_V1, path, text)
}

impl RunMatSession {
    /// Compile the four numerical recipe v1 workloads through the normal
    /// executable compiler. Use an empty workspace outside a project so
    /// variables and user functions cannot change the recipe's bindings.
    pub async fn compile_numerical_benchmark(
        &mut self,
    ) -> Result<CompiledNumericalBenchmark, RunError> {
        use NumericalBenchmarkTask::{Fft, Lu, Ode, Sparse};
        reject_nested_benchmark()?;
        if self.project_handoff.is_some()
            || !self.function_registry.names.is_empty()
            || !self.lowering_workspace_bindings().is_empty()
        {
            return Err(runmat_runtime::build_runtime_error(
                "benchmark recipes require a standalone session with no workspace bindings",
            )
            .with_identifier("RunMat:bench:StandaloneRecipeRequired")
            .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
            .build()
            .into());
        }
        Ok(CompiledNumericalBenchmark {
            lu: self.compile_benchmark_task(Lu).await?,
            fft: self.compile_benchmark_task(Fft).await?,
            ode: self.compile_benchmark_task(Ode).await?,
            sparse: self.compile_benchmark_task(Sparse).await?,
        })
    }

    async fn compile_benchmark_task(
        &mut self,
        task: NumericalBenchmarkTask,
    ) -> Result<ExecutableUnit, RunError> {
        let unit = self
            .compile_executable_unit(numerical_source(task), None)
            .await?;
        if unit.source_map().entries().len() != 1 || !unit.original_static_imports().is_empty() {
            return Err(runmat_runtime::build_runtime_error(
                "benchmark recipe selected source outside its own program",
            )
            .with_identifier("RunMat:bench:ExternalRecipeDependency")
            .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
            .build()
            .into());
        }
        Ok(unit)
    }

    /// Run the numerical diagnostic, returning N rows with LU, FFT, ODE and
    /// sparse timings in seconds. Each immutable program gathers its outputs
    /// before returning. This four-column diagnostic has no graphics or
    /// comparison result.
    pub async fn measure_compiled_numerical_benchmark(
        &mut self,
        workloads: &CompiledNumericalBenchmark,
        repetitions: NonZeroUsize,
        control: &InvocationControl,
    ) -> Result<RootedValue, RunError> {
        let (_admission, runtime, nested) = self.admit_compiled_benchmark(control)?;
        measure_selected_numerical_benchmark(&runtime, repetitions, async |task| {
            self.invoke_executable(
                workloads.unit(task),
                ProcedureInvocation::entrypoint(),
                &nested,
            )
            .await?;
            Ok(())
        })
        .await
    }

    /// Root host entry for one compiled workload measurement. Measure this
    /// immutable entrypoint repeatedly, including normal procedure admission
    /// and cleanup, and then await the caller's completion boundary in the
    /// same sample. A synchronous CPU workload can confirm completion at
    /// return. GPU submissions and queued navigation or graphics work need
    /// the owning host's actual completion receipt; if none is available,
    /// the callback must fail the sample. There is no default completion
    /// policy and no release/reference recipe inferred from the filename.
    pub async fn measure_compiled_workload(
        &mut self,
        unit: &ExecutableUnit,
        repetitions: NonZeroUsize,
        control: &InvocationControl,
        mut await_workload_completion: impl AsyncFnMut(&RuntimeContext) -> Result<(), RunError>,
    ) -> Result<RootedValue, RunError> {
        let (_admission, runtime, nested) = self.admit_compiled_benchmark(control)?;
        measure_selected_workload_column(&runtime, repetitions, async || {
            self.invoke_executable(unit, ProcedureInvocation::entrypoint(), &nested)
                .await?;
            await_workload_completion(&runtime).await
        })
        .await
    }

    fn admit_compiled_benchmark(
        &mut self,
        control: &InvocationControl,
    ) -> Result<
        (
            crate::session::cancellation::Admission,
            RuntimeContext,
            InvocationControl,
        ),
        RunError,
    > {
        reject_nested_benchmark()?;
        let admission = self.admit_execution(control.cancellation().as_ref());
        let runtime = self
            .runtime_context
            .clone()
            .with_cancellation_token(admission.token());
        // Nested invocations inherit the outer admission, including the
        // caller's cancellation and deadline, rather than starting a new root.
        let nested = control.inherit_admitted_cancellation();
        Ok((admission, runtime, nested))
    }
}

fn reject_nested_benchmark() -> Result<(), RunError> {
    if runmat_runtime::context::legacy::active().is_some() {
        return Err(runmat_runtime::build_runtime_error(
            "compiled benchmark requires a root host call",
        )
        .with_identifier("RunMat:bench:RootHostRequired")
        .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
        .build()
        .into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn versioned_numerical_benchmark_compiles_four_recipe_workloads() {
        let mut session = RunMatSession::with_options(false, false).unwrap();
        let workloads = session.compile_numerical_benchmark().await.unwrap();
        assert_eq!(workloads.recipe(), "runmat-bench-numerical-v1");
        let expected_paths = [
            "runmat_bench_v1_lu.m",
            "runmat_bench_v1_fft.m",
            "runmat_bench_v1_ode.m",
            "runmat_bench_v1_sparse.m",
        ];
        for (task, expected_path) in NumericalBenchmarkTask::ORDER
            .into_iter()
            .zip(expected_paths)
        {
            let source = workloads.unit(task).source();
            assert_eq!(source.owner_identity, workloads.recipe());
            assert_eq!(source.relative_path, expected_path);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    #[ignore = "offline benchmark qualification: executes all four full numerical workloads"]
    async fn versioned_numerical_benchmark_executes_four_recipe_workloads() {
        let mut session = RunMatSession::with_options(false, false).unwrap();
        let workloads = session.compile_numerical_benchmark().await.unwrap();
        let samples = session
            .measure_compiled_numerical_benchmark(
                &workloads,
                NonZeroUsize::MIN,
                &InvocationControl::default(),
            )
            .await
            .unwrap();
        let runmat_value::Value::Tensor(samples) = samples.value() else {
            panic!("expected a double matrix of numerical benchmark timings");
        };
        assert_eq!(samples.shape(), &[1, NumericalBenchmarkTask::ORDER.len()]);
        let seconds = samples.as_f64_slice().unwrap();
        for (task, seconds) in NumericalBenchmarkTask::ORDER.iter().zip(seconds) {
            assert!(seconds.is_finite() && *seconds >= 0., "{task:?}: {seconds}");
        }
        eprintln!("{} seconds: {seconds:?}", workloads.recipe());
    }
}
