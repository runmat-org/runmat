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
    // One recipe text, shared with the `bench` builtin.
    let (path, text) = task.recipe();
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

    /// Execute a compiled frame update and wait for its presentation on the
    /// selected host. Each sample must change the exact live Figure supplied
    /// by the workload owner. The current figure or a reused numeric handle
    /// cannot stand in for it.
    pub async fn measure_compiled_figure_workload(
        &mut self,
        unit: &ExecutableUnit,
        invocation: &ProcedureInvocation,
        figure: &runmat_value::GraphicsReceiverRef,
        repetitions: NonZeroUsize,
        control: &InvocationControl,
    ) -> Result<RootedValue, RunError> {
        use runmat_runtime::context::RuntimeGraphicsScene;
        let (_admission, runtime, nested) = self.admit_compiled_benchmark(control)?;
        measure_selected_workload_column(&runtime, repetitions, async || {
            let before = {
                let scene = RuntimeGraphicsScene::capture_visible_figure(figure)?;
                scene.admit_selected(&runtime)?;
                // Release the snapshot before mutation; retain only its stamp.
                scene.scene().clone()
            };
            self.invoke_executable(unit, invocation.clone(), &nested)
                .await?;
            let scene = RuntimeGraphicsScene::capture_visible_figure(figure)?;
            if scene.scene().shares_lease(&before) {
                return Err(runmat_runtime::build_runtime_error(
                    "benchmark workload did not update the selected Figure",
                )
                .with_identifier("RunMat:bench:MissingFrameUpdate")
                .build()
                .into());
            }
            scene
                .present_selected(&runtime)
                .await
                .map_err(RunError::from)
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

    /// `bench` through an ordinary session: an N-by-6 result, recipes that
    /// neither see nor change the caller's variables, the comparison table
    /// and figure without outputs, `bench(0)` and argument errors.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn bench_session_command_returns_six_task_times_in_a_private_workspace() {
        use runmat_runtime::{
            context::{
                GraphicsCallbackPolicy, GraphicsCallbackReceipt, GraphicsFlushDisposition,
                GraphicsFlushReceipt, GraphicsFlushRequest, GraphicsPresentation,
                RuntimeGraphicsFlushOperation, RuntimeGraphicsPresentationService,
                RuntimeGraphicsScene, RuntimeGraphicsSceneProposal,
            },
            RuntimeError,
        };
        use std::{
            future::Future,
            pin::Pin,
            rc::Rc,
            task::{Context, Poll},
        };

        /// A host that presents every flush at once, so the 2-D and 3-D
        /// tasks' drawnow calls complete as they do with a figure window.
        struct Presented(bool, GraphicsCallbackReceipt);
        impl Future for Presented {
            type Output = Result<GraphicsFlushReceipt, RuntimeError>;
            fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
                self.0 = true;
                Poll::Ready(Ok(GraphicsFlushReceipt {
                    presentation: GraphicsPresentation::Presented,
                    callbacks: self.1,
                }))
            }
        }
        impl RuntimeGraphicsFlushOperation for Presented {
            fn disposition(&self) -> GraphicsFlushDisposition {
                if self.0 {
                    GraphicsFlushDisposition::Published
                } else {
                    GraphicsFlushDisposition::NotPublished
                }
            }
            fn abandon(self: Pin<&mut Self>) -> GraphicsFlushDisposition {
                self.disposition()
            }
        }
        struct Presenter;
        impl RuntimeGraphicsPresentationService for Presenter {
            fn flush(
                &self,
                request: GraphicsFlushRequest,
            ) -> Pin<Box<dyn RuntimeGraphicsFlushOperation>> {
                let callbacks = match request.callbacks {
                    GraphicsCallbackPolicy::Process => GraphicsCallbackReceipt::Processed,
                    GraphicsCallbackPolicy::Defer => GraphicsCallbackReceipt::Deferred,
                };
                Box::pin(Presented(false, callbacks))
            }
            fn admit_scene_update(
                &self,
                _: &RuntimeGraphicsSceneProposal,
            ) -> Result<(), RuntimeError> {
                Ok(())
            }
            fn present_scene_update(
                &self,
                _: RuntimeGraphicsScene,
            ) -> Result<Pin<Box<dyn RuntimeGraphicsFlushOperation>>, RuntimeError> {
                Ok(Box::pin(Presented(
                    false,
                    GraphicsCallbackReceipt::Deferred,
                )))
            }
        }

        let _plot = runmat_runtime::builtins::plotting::lock_plot_test_context();
        let mut session = RunMatSession::with_options(false, false).unwrap();
        session.install_graphics_presentation_service(Rc::new(Presenter));
        let result = crate::execute_text_request_for_testing(
            &mut session,
            r#"
            lu = 7; fft = 'shadow'; n = -1;
            t = bench(1);
            assert(isequal(size(t), [1 6]) && isa(t, 'double'), 'shape');
            assert(all(isfinite(t(:))) && all(t(:) >= 0), 'finite');
            assert(lu == 7 && strcmp(fft, 'shadow') && n == -1, 'caller variables');
            assert(~exist('A', 'var') && ~exist('spectrum', 'var') && ~exist('f', 'var'), 'no recipe variables');
            bench;
            assert(strcmp(get(gcf, 'Name'), 'Computer Type Comparison'), 'comparison figure');
            z = bench(0);
            assert(isequal(size(z), [0 6]), 'bench(0)');
            % An unsuppressed statement call shows the table and sets no ans.
            text = evalc('bench(0)');
            assert(contains(text, 'Linux cloud VM') && ~contains(text, 'ans'), text);
            codes = {};
            for bad = {-1, 1.5, [1 2], 'x'}
                try
                    bench(bad{1});
                catch err
                    codes{end+1} = err.identifier;
                end
            end
            assert(numel(codes) == 4 && all(strcmp(codes, 'RunMat:bench:InvalidCount')), strjoin(codes, ','));
            try
                bench(1, 2);
            catch err
                assert(strcmp(err.identifier, 'RunMat:bench:TooManyInputs'));
            end
            try
                [a, b] = bench(1);
            catch err
                assert(strcmp(err.identifier, 'RunMat:bench:TooManyOutputs'));
            end
            close all;
            "#,
        )
        .unwrap();
        assert!(result.error.is_none(), "{:?}", result.error);
        let stdout: String = result
            .streams
            .iter()
            .map(|entry| entry.text.as_str().to_owned())
            .collect();
        assert!(stdout.contains("This computer"), "{stdout}");
        for heading in ["LU", "FFT", "ODE", "Sparse", "2-D", "3-D", "Total"] {
            assert!(stdout.contains(heading), "{heading}: {stdout}");
        }
        for reference in runmat_runtime::builtins::timing::timeit::bench::BENCH_REFERENCES {
            assert!(stdout.contains(reference.label), "{stdout}");
        }

        // A session with no presentation host runs every task too: drawnow
        // completes headlessly, as MATLAB -batch does.
        let mut headless = RunMatSession::with_options(false, false).unwrap();
        let result = crate::execute_text_request_for_testing(
            &mut headless,
            "t = bench(1); assert(isequal(size(t), [1 6]) && all(isfinite(t)) && all(t >= 0)); close all;",
        )
        .unwrap();
        assert!(result.error.is_none(), "headless bench: {:?}", result.error);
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

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn measured_figure_requires_a_new_scene_and_its_publication() {
        use runmat_runtime::builtins::plotting::{
            axes_graphics_receiver, close_figure, configure_subplot, current_axes_state,
            figure_graphics_receiver, graphics_receiver_object, lock_plot_test_context,
            new_figure_handle,
        };
        use runmat_runtime::{
            context::{
                legacy, GraphicsCallbackReceipt, GraphicsFlushDisposition, GraphicsFlushReceipt,
                GraphicsFlushRequest, GraphicsPresentation, RuntimeContextLocalId,
                RuntimeGraphicsFlushOperation, RuntimeGraphicsPresentationService,
                RuntimeGraphicsScene, RuntimeGraphicsSceneProposal,
            },
            RuntimeError,
        };
        use runmat_value::{GraphicsReceiverRef, Value};
        use std::{
            cell::Cell,
            future::Future,
            pin::Pin,
            rc::Rc,
            task::{Context, Poll},
        };

        struct Frame(GraphicsPresentation, bool);
        impl Future for Frame {
            type Output = Result<GraphicsFlushReceipt, RuntimeError>;
            fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
                self.1 = true;
                Poll::Ready(Ok(GraphicsFlushReceipt {
                    presentation: self.0,
                    callbacks: GraphicsCallbackReceipt::Deferred,
                }))
            }
        }
        impl RuntimeGraphicsFlushOperation for Frame {
            fn disposition(&self) -> GraphicsFlushDisposition {
                if self.1 && self.0 == GraphicsPresentation::Presented {
                    GraphicsFlushDisposition::Published
                } else {
                    GraphicsFlushDisposition::NotPublished
                }
            }
            fn abandon(self: Pin<&mut Self>) -> GraphicsFlushDisposition {
                self.disposition()
            }
        }
        struct GraphicsHost {
            expected: GraphicsReceiverRef,
            owner: RuntimeContextLocalId,
            receipt: Cell<GraphicsPresentation>,
            frames: Cell<usize>,
        }
        impl RuntimeGraphicsPresentationService for GraphicsHost {
            fn flush(
                &self,
                _: GraphicsFlushRequest,
            ) -> Pin<Box<dyn RuntimeGraphicsFlushOperation>> {
                panic!("benchmark must target its exact scene")
            }
            fn admit_scene_update(
                &self,
                scene: &RuntimeGraphicsSceneProposal,
            ) -> Result<(), RuntimeError> {
                assert!(scene.receiver().shares_lease(&self.expected));
                assert_eq!(legacy::active_local_identity(), Some(self.owner));
                Ok(())
            }
            fn present_scene_update(
                &self,
                scene: RuntimeGraphicsScene,
            ) -> Result<Pin<Box<dyn RuntimeGraphicsFlushOperation>>, RuntimeError> {
                assert!(scene.receiver().shares_lease(&self.expected));
                assert_eq!(legacy::active_local_identity(), Some(self.owner));
                self.frames.set(self.frames.get() + 1);
                Ok(Box::pin(Frame(self.receipt.get(), false)))
            }
        }

        let _plot_lock = lock_plot_test_context();
        let mut session = RunMatSession::with_options(false, false).unwrap();
        let unit = session.compile_executable_unit(
            ExecutableSource::new("benchmark-graphics-fixture", "moveAxes.m", "function moveAxes(ax, upper)\nif upper > 0\nset(ax, 'XLim', [0 upper]);\nend\nend\n"),
            None,
        ).await.unwrap();
        let handle = new_figure_handle();
        struct CloseFigure(runmat_runtime::builtins::plotting::FigureHandle);
        impl Drop for CloseFigure {
            fn drop(&mut self) {
                let _ = close_figure(Some(self.0));
            }
        }
        let _figure = CloseFigure(handle);
        configure_subplot(1, 1, 0).unwrap();
        let figure = figure_graphics_receiver(handle).unwrap().unwrap();
        let axes = axes_graphics_receiver(handle, current_axes_state().active_index)
            .unwrap()
            .unwrap();
        let axes = RootedValue::new(graphics_receiver_object(axes).unwrap().unwrap()).unwrap();
        let host = Rc::new(GraphicsHost {
            expected: figure.clone(),
            owner: session.runtime_context().local_identity(),
            receipt: Cell::new(GraphicsPresentation::NoFigure),
            frames: Cell::new(0),
        });
        session.install_graphics_presentation_service(host.clone());

        for (limit, error, frames) in [
            (0., Some("RunMat:bench:MissingFrameUpdate"), 0),
            (2., Some("RunMat:graphics:InvalidPresentationReceipt"), 1),
            (3., None, 2),
        ] {
            if error.is_none() {
                host.receipt.set(GraphicsPresentation::Presented);
            }
            let invocation = ProcedureInvocation::function(
                "moveAxes",
                vec![axes.value().clone(), Value::Num(limit)],
            );
            let result = session
                .measure_compiled_figure_workload(
                    &unit,
                    &invocation,
                    &figure,
                    NonZeroUsize::MIN,
                    &InvocationControl::default(),
                )
                .await;
            if let Some(id) = error {
                assert!(
                    matches!(result, Err(RunError::Runtime(ref error)) if error.identifier() == Some(id)),
                    "{result:?}"
                );
            } else {
                let result = result.unwrap();
                let Value::Tensor(samples) = result.value() else {
                    panic!("expected a timing matrix")
                };
                assert_eq!(samples.shape(), &[1, 1]);
            }
            assert_eq!(host.frames.get(), frames);
        }
    }
}
