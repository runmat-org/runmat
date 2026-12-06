//! Select the exact object and normalize the property condition for waitfor.

use super::op_common::handles::numeric_handle_scalar;
use super::properties::{
    figure_wait_condition, resolve_plot_handle, select_graphics_property, PlotHandle,
};
use super::state::{
    axes_receiver_retired, figure_graphics_receiver, figure_receiver_retired, invalid_axes,
    GraphicsPropertySelection,
};
use crate::call::BuiltinArguments;
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
use crate::context::FigureWaitOutcome;
use crate::context::{FigureWaitCondition, RuntimeContext};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_value::{GraphicsReceiverKind, Value};

const BUILTIN: &str = "waitfor";

fn invalid_figure() -> RuntimeError {
    invalid_figure_builder().build()
}

fn invalid_figure_builder() -> crate::runtime_error::RuntimeErrorBuilder {
    build_runtime_error("waitfor: expected a Figure handle")
        .with_builtin(BUILTIN)
        .with_identifier("RunMat:waitfor:SelectedFigureRequired")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
}

fn selected_figure(value: &Value) -> BuiltinResult<GraphicsPropertySelection> {
    if let Value::HandleObject(handle) = value {
        if handle.class_name != runmat_types::standard::FIGURE {
            return Err(invalid_figure());
        }
        // The canonical property selector validates the object class and its
        // pointer-exact registry lease; a rejected object is never a number.
        let selected = select_graphics_property(value, BUILTIN)?.ok_or_else(invalid_figure)?;
        if !matches!(
            selected.receiver().kind(),
            GraphicsReceiverKind::Figure { .. }
        ) {
            return Err(invalid_figure());
        }
        return Ok(selected);
    }

    // `figure()` still returns a double in RunMat. Its number locates a
    // candidate only; the selected host must already own the exact lease.
    let alias = numeric_handle_scalar(value)
        .filter(|value| value.fract() == 0.0 && (1.0..=f64::from(u32::MAX)).contains(value))
        .ok_or_else(invalid_figure)?;
    let PlotHandle::Figure(figure) =
        resolve_plot_handle(&Value::Num(alias), BUILTIN).map_err(|_| invalid_figure())?
    else {
        return Err(invalid_figure());
    };
    let receiver = figure_graphics_receiver(figure)
        .map_err(|source| invalid_figure_builder().with_source(source).build())?
        .ok_or_else(invalid_figure)?;
    GraphicsPropertySelection::capture(receiver)
        .map_err(|source| invalid_figure_builder().with_source(source).build())
}

fn handle_graphics_receiver_matches(
    value: &Value,
    matches: impl FnOnce(&runmat_value::HandleRef, &runmat_value::GraphicsReceiverRef) -> bool,
) -> bool {
    let Value::HandleObject(handle) = value else {
        return false;
    };
    runmat_gc::gc_with_value(&handle.target, |target| match target {
        Value::Object(object) if object.class_name() == handle.class_name.as_identity() => object
            .graphics_receiver()
            .is_some_and(|receiver| matches(handle, receiver)),
        _ => false,
    })
    .unwrap_or(false)
}

fn was_issued_and_retired_figure(value: &Value) -> bool {
    // Interaction modes may share the Figure lease but are a different class.
    handle_graphics_receiver_matches(value, |handle, receiver| {
        handle.class_name == runmat_types::standard::FIGURE && figure_receiver_retired(receiver)
    })
}

fn is_axes_class(handle: &runmat_value::HandleRef) -> bool {
    handle.class_name == runmat_types::standard::AXES
        || handle.class_name == runmat_types::standard::UI_AXES
}

fn was_issued_and_retired_axes(value: &Value) -> bool {
    handle_graphics_receiver_matches(value, |handle, receiver| {
        is_axes_class(handle)
            && matches!(receiver.kind(), GraphicsReceiverKind::Axes { .. })
            && axes_receiver_retired(receiver)
    })
}

fn axes_argument(value: &Value) -> BuiltinResult<Option<GraphicsPropertySelection>> {
    if !matches!(value, Value::HandleObject(handle) if is_axes_class(handle)) {
        return Err(invalid_axes("expected an exact Axes or UIAxes handle"));
    }
    match select_graphics_property(value, BUILTIN) {
        Ok(Some(selected))
            if matches!(
                selected.receiver().kind(),
                GraphicsReceiverKind::Axes { .. }
            ) =>
        {
            Ok(Some(selected))
        }
        _ if was_issued_and_retired_axes(value) => Ok(None),
        Err(error) => Err(error),
        _ => Err(invalid_axes("expected an exact Axes or UIAxes handle")),
    }
}

fn axes_condition(
    arguments: &BuiltinArguments,
) -> BuiltinResult<Option<super::properties::axes_wait_condition::AxesWaitCondition>> {
    arguments
        .get(1)
        .map(|property| {
            super::properties::axes_wait_condition::AxesWaitCondition::parse(
                property,
                arguments.get(2),
            )
        })
        .transpose()
        .map(Option::flatten)
}

fn figure_arguments(
    arguments: &BuiltinArguments,
) -> BuiltinResult<(Option<GraphicsPropertySelection>, FigureWaitCondition)> {
    let selected = match selected_figure(&arguments[0]) {
        Ok(selected) => Some(selected),
        Err(_) if was_issued_and_retired_figure(&arguments[0]) => None,
        Err(error) => return Err(error),
    };
    let condition = match arguments.get(1) {
        None => FigureWaitCondition::Close,
        Some(property) => figure_wait_condition(property, arguments.get(2))?,
    };
    Ok((selected, condition))
}

/// A plot child (line, surface, text, patch, image, ...) or a uitable.
#[cfg(runmat_surface_host)]
fn is_child_or_table(value: &Value) -> bool {
    handle_graphics_receiver_matches(value, |_, receiver| {
        matches!(
            receiver.kind(),
            GraphicsReceiverKind::PlotChild { .. } | GraphicsReceiverKind::UiTable { .. }
        )
    })
}

/// `Ok(None)`: the object was deleted before the wait was admitted.
#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
fn child_request(
    runtime: &RuntimeContext,
    arguments: BuiltinArguments,
) -> BuiltinResult<Option<crate::context::ChildWaitRequest>> {
    require_argument_count(&arguments)?;
    crate::context::host_allocation::require_unbounded_workspace(
        Some(runtime),
        BUILTIN,
        "waiting for a graphics object requires an unbounded workspace",
    )?;
    if runtime.is_cancelled() {
        return Err(crate::execution::ExecutionServiceError::Cancelled
            .into_runtime_error_in_context(Some(runtime)));
    }
    let Ok(Some(selected)) = select_graphics_property(&arguments[0], BUILTIN) else {
        return Ok(None);
    };
    crate::context::ChildWaitRequest::prepare(runtime, selected, arguments).map(Some)
}

fn require_argument_count(arguments: &BuiltinArguments) -> BuiltinResult<()> {
    if !(1..=3).contains(&arguments.len()) {
        return Err(build_runtime_error(
            "waitfor: expected a handle and optional property and value",
        )
        .with_builtin(BUILTIN)
        .with_identifier("RunMat:waitfor:InvalidArguments")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build());
    }
    Ok(())
}

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
impl RuntimeContext {
    /// Wait for an Axes or UIAxes through its original native Figure window.
    #[doc(hidden)]
    pub async fn wait_for_selected_axes_arguments(
        &self,
        arguments: BuiltinArguments,
    ) -> BuiltinResult<FigureWaitOutcome> {
        require_argument_count(&arguments)?;
        crate::context::host_allocation::require_unbounded_workspace(
            Some(self),
            BUILTIN,
            "waiting for an Axes requires an unbounded workspace",
        )?;
        if self.is_cancelled() {
            return Err(crate::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(Some(self)));
        }
        if self.execution_assignment().is_some() {
            return Err(invalid_axes(
                "an Axes wait requires the owning interactive session",
            ));
        }
        let condition = axes_condition(&arguments)?;
        let Some(selected) = axes_argument(&arguments[0])? else {
            return Ok(FigureWaitOutcome::Retired);
        };
        let request =
            super::state::NativeAxesWaitRequest::prepare(self, selected, arguments, condition)?;
        let host = self
            .service_ports()
            .require_graphics_presentation(BUILTIN)
            .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
        host.prepare_native_axes_wait(self, request)?.await
    }

    /// Wait for a plot child or uitable through its parent native window.
    #[doc(hidden)]
    pub async fn wait_for_selected_child_arguments(
        &self,
        arguments: BuiltinArguments,
    ) -> BuiltinResult<FigureWaitOutcome> {
        let Some(request) = child_request(self, arguments)? else {
            return Ok(FigureWaitOutcome::Retired);
        };
        let host = self
            .service_ports()
            .require_graphics_presentation(BUILTIN)
            .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
        host.prepare_native_child_wait(self, request)?.await
    }

    /// Observe a control through its existing native window and callback lane.
    /// Catalog registration remains separate until the object forms are complete.
    #[doc(hidden)]
    pub async fn wait_for_selected_app_control_arguments(
        &self,
        arguments: BuiltinArguments,
    ) -> BuiltinResult<FigureWaitOutcome> {
        let Some(request) =
            super::state::app_control::NativeAppControlWaitRequest::prepare(self, arguments)?
        else {
            return Ok(FigureWaitOutcome::Retired);
        };
        let host = self
            .service_ports()
            .require_graphics_presentation(BUILTIN)
            .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
        host.prepare_native_app_control_wait(self, request)?.await
    }

    /// Decode rooted language arguments and enter the selected native Figure
    /// wait. This owner is used by native qualification; it does not expose a
    /// `waitfor` catalog entry or extend authority to other graphics hosts.
    #[doc(hidden)]
    pub async fn wait_for_native_figure_arguments(
        &self,
        arguments: BuiltinArguments,
    ) -> BuiltinResult<FigureWaitOutcome> {
        require_argument_count(&arguments)?;
        crate::context::host_allocation::require_unbounded_workspace(
            Some(self),
            BUILTIN,
            "waiting for a Figure requires an unbounded workspace",
        )?;
        let (selected, condition) = figure_arguments(&arguments)?;
        let Some(selected) = selected else {
            return Ok(FigureWaitOutcome::Retired);
        };
        let host = self
            .service_ports()
            .require_graphics_presentation(BUILTIN)
            .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
        let result = host
            .prepare_native_figure_wait(
                self,
                selected.receiver().clone(),
                selected.scene_lease().clone(),
                condition,
            )?
            .await;
        // The original language object stays rooted for every host poll, even
        // if another invocation closes it or reuses its numeric coordinate.
        drop(arguments);
        result
    }
}

#[cfg(runmat_surface_host)]
impl RuntimeContext {
    /// Language argument ingress for the selected Browser hop. Full builtin
    /// registration remains gated on the remaining object and host forms.
    #[doc(hidden)]
    pub async fn wait_for_browser_arguments(
        &self,
        arguments: BuiltinArguments,
    ) -> BuiltinResult<()> {
        require_argument_count(&arguments)?;
        crate::context::host_allocation::require_unbounded_workspace(
            Some(self),
            BUILTIN,
            "waiting for a Browser handle requires an unbounded workspace",
        )?;
        if self.is_cancelled() {
            return Err(crate::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(Some(self)));
        }
        if self.execution_assignment().is_some() {
            return Err(build_runtime_error(
                "waitfor: the Browser wait requires the original foreground session",
            )
            .with_builtin(BUILTIN)
            .with_identifier("RunMat:waitfor:BrowserForegroundUnavailable")
            .build());
        }
        self.scope(async move {
            let host = || self.service_ports().graphics_presentation().ok_or_else(|| {
                build_runtime_error("waitfor: the live object has no selected Browser canvas")
                    .with_builtin(BUILTIN)
                    .with_identifier("RunMat:waitfor:BrowserSurfaceRetired")
                    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                    .build()
            });
            let receiver = &arguments[0];
            if matches!(receiver, Value::HandleObject(handle) if is_axes_class(handle)) {
                let condition = axes_condition(&arguments)?;
                let Some(selected) = axes_argument(receiver)? else {
                    return Ok(());
                };
                let request = crate::context::AxesWaitRequest::prepare(self, selected, arguments, condition)?;
                return host()?.prepare_web_axes_wait(self, request)?.await.map(|_| ());
            }
            if is_child_or_table(receiver) {
                let Some(request) = child_request(self, arguments)? else {
                    return Ok(());
                };
                return host()?.prepare_web_child_wait(self, request)?.await.map(|_| ());
            }
            if handle_graphics_receiver_matches(receiver, |_, receiver| {
                matches!(receiver.kind(), GraphicsReceiverKind::AppControl { .. })
            }) {
                let Some(request) = crate::context::AppControlWaitRequest::prepare(self, arguments)? else {
                    return Ok(());
                };
                return host()?.prepare_web_app_control_wait(self, request)?.await.map(|_| ());
            }
            if matches!(receiver, Value::HandleObject(handle) if handle.class_name == runmat_types::standard::FIGURE)
                || numeric_handle_scalar(receiver).is_some()
            {
                let (selected, condition) = figure_arguments(&arguments)?;
                let Some(selected) = selected else {
                // Only the exact typed Figure issuer can prove retirement.
                // Losing a canvas does not retire the language object.
                    return Ok(());
                };
                let result = host()?.prepare_web_figure_wait(
                    self,
                    selected.receiver().clone(),
                    selected.scene_lease(),
                    condition,
                )?.await;
                drop(arguments);
                return result.map(|_| ());
            }
            // An ordinary handle waits on the Runtime lane, which returns at
            // once for a deleted handle. A live handle in a Browser run can be
            // released only through foreground page input. A runtime without
            // a Browser callback queue keeps the Runtime-lane wait of every
            // other build.
            let live = matches!(receiver, Value::HandleObject(handle) if runmat_gc::gc_with_value(
                &handle.target,
                |target| matches!(target, Value::Object(object) if crate::object_handle_flag_valid(object)),
            ).unwrap_or(false));
            if live
                && self.service_ports().graphics_callback_queue()
                    .and_then(|queue| queue.upgrade())
                    .is_some_and(|queue| queue.selected_wait_host_input(self).is_none())
            {
                return Err(build_runtime_error(
                    "waitfor: the original Browser foreground input driver is unavailable",
                )
                .with_builtin(BUILTIN)
                .with_identifier("RunMat:waitfor:BrowserForegroundUnavailable")
                .build());
            }
            self.wait_for_selected_ordinary_handle(arguments).await
        }).await
    }
}

#[cfg(all(test, feature = "plot-web", target_arch = "wasm32"))]
mod browser_tests {
    use super::*;
    use crate::builtins::plotting::state::{
        axes_graphics_receiver, clear_figure, close_figure, graphics_receiver_object,
        new_figure_handle,
    };
    use crate::builtins::plotting::tests::lock_plot_registry;
    use crate::execution::RuntimeExecutionService;
    use std::rc::Rc;

    #[wasm_bindgen_test::wasm_bindgen_test]
    async fn browser_wait_selector_distinguishes_canvas_loss_and_exact_retired_receivers() {
        let _guard = lock_plot_registry();
        let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        let figure = new_figure_handle();
        let receiver = figure_graphics_receiver(figure).unwrap().unwrap();
        let object = graphics_receiver_object(receiver.clone()).unwrap().unwrap();
        let axes = graphics_receiver_object(axes_graphics_receiver(figure, 0).unwrap().unwrap())
            .unwrap()
            .unwrap();
        let wait = |values: &[Value]| {
            runtime.wait_for_browser_arguments(
                BuiltinArguments::from_borrowed(values, Some(&runtime)).unwrap(),
            )
        };
        let live = &[
            object.clone(),
            Value::string("Visible"),
            Value::string("on"),
        ];
        assert_eq!(
            wait(live).await.unwrap_err().identifier(),
            Some("RunMat:waitfor:BrowserSurfaceRetired")
        );
        assert!(!figure_receiver_retired(&receiver));
        // An invalid property name waits for close, like `live` above.
        assert_eq!(
            wait(&[object.clone(), Value::string("NoSuchProperty")])
                .await
                .unwrap_err()
                .identifier(),
            Some("RunMat:waitfor:BrowserSurfaceRetired")
        );
        assert_eq!(
            wait(std::slice::from_ref(&axes))
                .await
                .unwrap_err()
                .identifier(),
            Some("RunMat:waitfor:BrowserSurfaceRetired")
        );
        let axes_property = &[axes.clone(), Value::string("FontSize"), Value::Num(14.125)];
        assert_eq!(
            wait(axes_property).await.unwrap_err().identifier(),
            Some("RunMat:waitfor:BrowserSurfaceRetired")
        );
        clear_figure(Some(figure)).unwrap();
        wait(std::slice::from_ref(&axes)).await.unwrap();
        wait(axes_property).await.unwrap();
        assert!(!figure_receiver_retired(&receiver));

        close_figure(Some(figure)).unwrap();
        assert!(figure_receiver_retired(&receiver));
        super::super::state::select_figure(figure);
        wait(live).await.unwrap();
        assert_eq!(
            wait(&[Value::Num(f64::from(figure.as_u32()))])
                .await
                .unwrap_err()
                .identifier(),
            Some("RunMat:waitfor:BrowserSurfaceRetired"),
        );
        close_figure(Some(figure)).unwrap();
    }
}

#[cfg(all(test, feature = "gui", not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::builtins::plotting::state::{
        axes_graphics_receiver, clear_figure, close_figure, graphics_receiver_object,
        select_figure, FigureHandle,
    };
    use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
    use crate::context::{
        GraphicsFlushRequest, NativeAxesWaitRequest, NativeFigureWaitCompletion,
        RuntimeGraphicsFlushOperation, RuntimeGraphicsPresentationService,
    };
    use crate::execution::RuntimeExecutionService;
    use runmat_value::{GraphicsReceiverRef, GraphicsSceneLease};
    use std::cell::Cell;
    use std::future::Future;
    use std::pin::Pin;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::task::{Context, Poll};

    #[derive(Default)]
    struct Wakes(AtomicUsize);

    impl std::task::Wake for Wakes {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    struct FiniteTickLabels(crate::context::host_effect::ManagedHostEffectLedger);

    impl crate::context::RuntimeParallelService for FiniteTickLabels {
        fn supports(&self, _: crate::context::ParallelCapability) -> bool {
            false
        }

        fn placement_resources(&self) -> crate::context::RuntimeParallelResources {
            let resources = self.0.snapshot();
            crate::context::RuntimeParallelResources {
                memory_available_bytes: Some(resources.free_bytes()),
                epoch: resources.epoch,
                ..Default::default()
            }
        }

        fn managed_host_effect_ledger(
            &self,
        ) -> Option<crate::context::host_effect::ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }

    struct FigureWaitHost {
        expected: GraphicsReceiverRef,
        calls: Cell<usize>,
        axes_calls: Cell<usize>,
    }

    impl RuntimeGraphicsPresentationService for FigureWaitHost {
        fn flush(&self, _: GraphicsFlushRequest) -> Pin<Box<dyn RuntimeGraphicsFlushOperation>> {
            panic!("a Figure wait must not open or present a window")
        }

        fn prepare_native_figure_wait<'a>(
            &'a self,
            runtime: &'a RuntimeContext,
            receiver: GraphicsReceiverRef,
            scene: GraphicsSceneLease,
            condition: FigureWaitCondition,
        ) -> Result<NativeFigureWaitCompletion<'a>, RuntimeError> {
            let call = self.calls.get();
            self.calls.set(call + 1);
            assert!(self.expected.shares_lease(&receiver));
            let current = GraphicsPropertySelection::capture(receiver).unwrap();
            assert!(current.scene_lease().shares_lease(&scene));
            assert!(runtime.service_ports().graphics_presentation().is_some());
            Ok(Box::pin(async move {
                Ok(match (call, condition) {
                    (0, FigureWaitCondition::Close) => FigureWaitOutcome::Retired,
                    (1, FigureWaitCondition::Tag(None)) => FigureWaitOutcome::PropertySatisfied,
                    (2, FigureWaitCondition::Visible(Some(true))) => {
                        FigureWaitOutcome::PropertySatisfied
                    }
                    (3, FigureWaitCondition::Position(Some(position))) => {
                        assert_eq!(position, [-20.0, 30.0, 320.0, 240.0]);
                        FigureWaitOutcome::PropertySatisfied
                    }
                    _ => panic!("unexpected Figure wait arguments"),
                })
            }))
        }

        fn prepare_native_axes_wait<'a>(
            &'a self,
            runtime: &'a RuntimeContext,
            request: NativeAxesWaitRequest,
        ) -> Result<NativeFigureWaitCompletion<'a>, RuntimeError> {
            self.axes_calls.set(self.axes_calls.get() + 1);
            let (parent, scene) = request.parent_scene();
            assert!(self.expected.shares_lease(parent));
            assert!(super::super::state::figure_scene_is_current(parent, scene));
            request.check(runtime)?;
            Ok(Box::pin(async move { request.observe(runtime).await }))
        }
    }

    #[test]
    fn language_wait_uses_exact_receiver_and_canonical_property_values() {
        let _guard = lock_plot_registry();
        ensure_plot_test_env();
        let figure = FigureHandle::from(742);
        select_figure(figure);
        let receiver = figure_graphics_receiver(figure).unwrap().unwrap();
        let original = graphics_receiver_object(receiver.clone()).unwrap().unwrap();
        let host = Rc::new(FigureWaitHost {
            expected: receiver.clone(),
            calls: Cell::new(0),
            axes_calls: Cell::new(0),
        });
        let base = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        let ports = base
            .service_ports()
            .clone()
            .with_graphics_presentation(host.clone());
        let runtime = base.with_service_ports(ports);
        let await_args = |args: &[Value]| {
            let arguments = BuiltinArguments::from_borrowed(args, Some(&runtime)).unwrap();
            futures::executor::block_on(runtime.wait_for_native_figure_arguments(arguments))
        };
        assert_eq!(
            await_args(std::slice::from_ref(&original)).unwrap(),
            FigureWaitOutcome::Retired
        );
        assert_eq!(
            await_args(&[Value::Num(742.0), Value::string(" tAg ")]).unwrap(),
            FigureWaitOutcome::PropertySatisfied,
        );
        assert_eq!(
            await_args(&[
                original.clone(),
                Value::string("Visible"),
                Value::string("on")
            ])
            .unwrap(),
            FigureWaitOutcome::PropertySatisfied,
        );
        assert_eq!(
            await_args(&[Value::Num(742.5)]).unwrap_err().identifier(),
            Some("RunMat:waitfor:SelectedFigureRequired")
        );
        let axes_receiver = axes_graphics_receiver(figure, 0).unwrap().unwrap();
        let axes = graphics_receiver_object(axes_receiver.clone())
            .unwrap()
            .unwrap();
        assert_eq!(
            await_args(std::slice::from_ref(&axes))
                .unwrap_err()
                .identifier(),
            Some("RunMat:waitfor:SelectedFigureRequired")
        );
        assert_eq!(
            await_args(&[
                original.clone(),
                Value::string(" Position "),
                Value::Tensor(
                    runmat_value::Tensor::new(vec![-20.0, 30.0, 320.0, 240.0], vec![4, 1]).unwrap(),
                ),
            ])
            .unwrap(),
            FigureWaitOutcome::PropertySatisfied,
        );
        assert!(
            await_args(&[original.clone(), Value::string("Position"), Value::Num(1.0)])
                .unwrap_err()
                .to_string()
                .contains("4-element numeric vector")
        );
        // waitfor.html: an invalid property name keeps execution blocked,
        // so the Figure form waits only for the Figure to close.
        assert!(matches!(
            figure_wait_condition(&Value::string("NoSuchProperty"), Some(&Value::Num(1.0))),
            Ok(FigureWaitCondition::Close)
        ));
        let start_axes_wait = |args: &[Value]| {
            let arguments = BuiltinArguments::from_borrowed(args, Some(&runtime)).unwrap();
            runtime.wait_for_selected_axes_arguments(arguments)
        };
        let wakes = Arc::new(Wakes::default());
        let waker = std::task::Waker::from(wakes.clone());
        let mut cx = Context::from_waker(&waker);
        // waitfor.html: an invalid property name keeps execution blocked
        // with no error. Cancelling the run (Ctrl-C, stop, run cancel) ends it.
        {
            let blocked = runmat_execution::CancellationSource::new();
            let blocked_runtime = runtime.clone().with_cancellation_token(blocked.token());
            let noop = &mut Context::from_waker(futures::task::noop_waker_ref());
            let names = [
                [axes.clone(), Value::string("NoSuchProperty")],
                [axes.clone(), Value::string("Children")],
            ];
            let mut waits: Vec<_> = names
                .iter()
                .map(|args| {
                    let args =
                        BuiltinArguments::from_borrowed(args, Some(&blocked_runtime)).unwrap();
                    Box::pin(blocked_runtime.wait_for_selected_axes_arguments(args))
                })
                .collect();
            for wait in &mut waits {
                assert!(wait.as_mut().poll(noop).is_pending());
            }
            blocked.cancel(runmat_execution::CancellationReason::User);
            for wait in &mut waits {
                assert!(matches!(wait.as_mut().poll(noop), Poll::Ready(Err(_))));
            }
        }

        // Observe the same normalized scalar as canonical get/set and latch
        // the first matching transaction even if it changes back before poll.
        let property_wakes = Arc::new(Wakes::default());
        let property_waker = std::task::Waker::from(property_wakes.clone());
        let property_cx = &mut Context::from_waker(&property_waker);
        let font = 12.123_456_789;
        let mut changed = Box::pin(start_axes_wait(&[axes.clone(), Value::string("FontSize")]));
        let mut equal = Box::pin(start_axes_wait(&[
            axes.clone(),
            Value::string(" fontsize "),
            Value::Num(font),
        ]));
        assert!(changed.as_mut().poll(property_cx).is_pending());
        assert!(equal.as_mut().poll(property_cx).is_pending());
        let set_font = |font| {
            let args = [Value::string("FontSize"), Value::Num(font)];
            futures::executor::block_on(
                super::super::properties::set_receiver_properties_with_runtime(
                    Some(&runtime),
                    &axes,
                    crate::call::FunctionArgumentView::from_slice(&args),
                    "set",
                ),
            )
            .unwrap();
        };
        set_font(font);
        assert_eq!(property_wakes.0.load(Ordering::Relaxed), 2);
        assert_eq!(
            futures::executor::block_on(super::super::properties::get_receiver_properties(
                &axes,
                Some("FontSize"),
                "get",
            ))
            .unwrap(),
            Some(Value::Num(f64::from(font as f32))),
        );
        let mut immediate = Box::pin(start_axes_wait(&[
            axes.clone(),
            Value::string("FontSize"),
            Value::Num(font),
        ]));
        assert!(matches!(
            immediate.as_mut().poll(property_cx),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        set_font(10.0);
        for pending in [&mut changed, &mut equal] {
            assert!(matches!(
                pending.as_mut().poll(property_cx),
                Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
            ));
        }
        let cancelled = runmat_execution::CancellationSource::new();
        let cancelled_runtime = runtime.clone().with_cancellation_token(cancelled.token());
        let args = [axes.clone(), Value::string("FontSize"), Value::Num(font)];
        let args = BuiltinArguments::from_borrowed(&args, Some(&cancelled_runtime)).unwrap();
        let mut cancelled_wait = Box::pin(cancelled_runtime.wait_for_selected_axes_arguments(args));
        assert!(cancelled_wait.as_mut().poll(property_cx).is_pending());
        set_font(font);
        cancelled.cancel(runmat_execution::CancellationReason::User);
        assert!(matches!(
            cancelled_wait.as_mut().poll(property_cx),
            Poll::Ready(Err(_))
        ));
        set_font(10.0);

        let mut until_delete = Box::pin(start_axes_wait(&[
            axes.clone(),
            Value::string("FontSize"),
            Value::Num(font + 1.0),
        ]));
        assert!(until_delete.as_mut().poll(property_cx).is_pending());
        let mut matched_before_delete = Box::pin(start_axes_wait(&[
            axes.clone(),
            Value::string("FontSize"),
            Value::Num(font),
        ]));
        assert!(matched_before_delete
            .as_mut()
            .poll(property_cx)
            .is_pending());
        // Two of these are the cancelled invalid-name waits above.
        assert_eq!(host.axes_calls.get(), 8);

        // A held plot writes without clearing the Axes first. Its exact line
        // receipt must still pass through the same scene commit observer.
        use crate::builtins::plotting::state::{
            append_active_plot, set_hold, HoldMode, PlotRenderOptions,
        };
        let vec2 =
            |lo, hi| Value::Tensor(runmat_value::Tensor::new(vec![lo, hi], vec![1, 2]).unwrap());
        let mut derived = Box::pin(start_axes_wait(&[axes.clone(), Value::string("XLim")]));
        assert!(derived.as_mut().poll(property_cx).is_pending());
        set_hold(HoldMode::On);
        assert!(derived.as_mut().poll(property_cx).is_pending());
        let exact_limit = vec2(-4.0, 6.0);
        futures::executor::block_on(crate::builtins::plotting::plot::plot_builtin(vec![
            axes.clone(),
            exact_limit.clone(),
            vec2(1.0, 2.0),
        ]))
        .unwrap();
        let mut aggregate_change =
            Box::pin(start_axes_wait(&[axes.clone(), Value::string("XLim")]));
        assert!(aggregate_change.as_mut().poll(property_cx).is_pending());
        let mut auto_ticks_changed =
            Box::pin(start_axes_wait(&[axes.clone(), Value::string("XTick")]));
        assert!(auto_ticks_changed.as_mut().poll(property_cx).is_pending());
        let second_line =
            futures::executor::block_on(crate::builtins::plotting::plot::plot_builtin(vec![
                axes.clone(),
                vec2(-20.0, 30.0),
                vec2(1.0, 2.0),
            ]))
            .unwrap();
        assert!(matches!(
            aggregate_change.as_mut().poll(property_cx),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        assert!(matches!(
            auto_ticks_changed.as_mut().poll(property_cx),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        let mut unchanged = Box::pin(start_axes_wait(&[axes.clone(), Value::string("XTick")]));
        assert!(unchanged.as_mut().poll(property_cx).is_pending());
        crate::builtins::plotting::set::set_builtin(vec![
            Value::Num(second_line),
            Value::string("LineWidth"),
            Value::Num(2.5),
        ])
        .unwrap();
        assert!(unchanged.as_mut().poll(property_cx).is_pending());
        drop(unchanged);

        use runmat_plot::core::plot_utils::{PreparedTickLabels, TickLabelSequenceLimits};
        use runmat_plot::plots::figure::AxisTickDimension;
        let label_limits = TickLabelSequenceLimits {
            max_labels: 65,
            max_format_bytes: 64,
            max_precision: 16,
            max_label_bytes: 32,
            max_total_bytes: 2048,
        };
        let projection = runtime
            .prepare_automatic_axis_tick_labels(
                axes_receiver.clone(),
                AxisTickDimension::X,
                None,
                label_limits,
            )
            .unwrap();
        let rendered = futures::executor::block_on(
            super::super::properties::get_receiver_properties(&axes, Some("XTickLabel"), "get"),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            projection.labels(),
            crate::builtins::plotting::axis_tick_labels::label_cell_texts(&rendered).as_slice(),
        );
        projection.ensure_current(&runtime).unwrap();

        let ledger = crate::context::host_effect::ManagedHostEffectLedger::new(65_536);
        let finite = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
            .with_service_ports(
                crate::context::RuntimeServicePorts::default()
                    .with_parallel(Rc::new(FiniteTickLabels(ledger.clone()))),
            );
        assert!(matches!(
            finite.prepare_automatic_axis_tick_labels(
                axes_receiver.clone(), AxisTickDimension::X, None, label_limits,
            ),
            Err(error) if error.identifier() == Some("RunMat:waitfor:PropertyUnavailable")
        ));
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        let authored = || {
            PreparedTickLabels::from_manual(
                vec!["first ".to_owned(), String::new(), String::new()],
                label_limits,
            )
            .unwrap()
        };
        assert!(finite
            .prepare_manual_axis_tick_labels(
                axes_receiver.clone(),
                AxisTickDimension::X,
                authored(),
            )
            .is_err());

        let manual_ticks =
            Value::Tensor(runmat_value::Tensor::new(vec![-29.0, 0.0, 29.0], vec![1, 3]).unwrap());
        let mut exact_ticks = Box::pin(start_axes_wait(&[
            axes.clone(),
            Value::string("XTick"),
            manual_ticks.clone(),
        ]));
        assert!(exact_ticks.as_mut().poll(property_cx).is_pending());
        let set_tick_properties = |args: &[Value]| {
            futures::executor::block_on(
                super::super::properties::set_receiver_properties_with_runtime(
                    Some(&runtime),
                    &axes,
                    crate::call::FunctionArgumentView::from_slice(args),
                    "set",
                ),
            )
            .unwrap();
        };
        let set_ticks = |name, value| set_tick_properties(&[Value::string(name), value]);
        set_ticks("XTick", manual_ticks.clone());
        set_ticks("YTick", manual_ticks.clone());
        assert_eq!(
            projection
                .ensure_current(&runtime)
                .unwrap_err()
                .identifier(),
            Some("RunMat:graphics:StaleTickLabelScene")
        );
        assert_eq!(
            futures::executor::block_on(super::super::properties::get_receiver_properties(
                &axes,
                Some("XTick"),
                "get",
            ))
            .unwrap(),
            Some(manual_ticks.clone()),
        );
        let prepare_labels = || {
            finite
                .prepare_manual_axis_tick_labels(
                    axes_receiver.clone(),
                    AxisTickDimension::X,
                    authored(),
                )
                .unwrap()
        };
        let held = super::super::state::PropertyMutationTarget::alias()
            .figure_snapshot(figure)
            .unwrap();
        let rejected = prepare_labels();
        assert!(ledger.snapshot().live_reserved_bytes > 0);
        assert_eq!(
            rejected.commit_manual(&finite).unwrap_err().identifier(),
            Some("RunMat:waitfor:PropertyUnavailable"),
        );
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        drop(held);

        let retained = prepare_labels();
        retained.ensure_current(&finite).unwrap();
        assert!(retained.ensure_current(&runtime).is_err());
        retained.commit_manual(&finite).unwrap();
        assert!(ledger.snapshot().live_reserved_bytes > 0);
        let rendered = futures::executor::block_on(
            super::super::properties::get_receiver_properties(&axes, Some("XTickLabel"), "get"),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            crate::builtins::plotting::axis_tick_labels::label_cell_texts(&rendered),
            ["first ", "", ""],
        );
        assert!(matches!(
            Box::pin(start_axes_wait(&[
                axes.clone(),
                Value::string("XTickLabel"),
                rendered
            ]))
            .as_mut()
            .poll(property_cx),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        let label_value = |first: &str| {
            Value::StringArray(
                runmat_value::StringArray::new(
                    vec![first.to_owned(), String::new(), String::new()],
                    vec![1, 3],
                )
                .unwrap(),
            )
        };
        // Automatic labels are formatted from the ticks of the same committed
        // scene, so a change to manual labels ends the wait.
        let mut y_automatic = Box::pin(start_axes_wait(&[
            axes.clone(),
            Value::string("YTickLabel"),
        ]));
        assert!(y_automatic.as_mut().poll(property_cx).is_pending());
        let mut x_changed = Box::pin(start_axes_wait(&[
            axes.clone(),
            Value::string("XTickLabel"),
        ]));
        let mut x_match = Box::pin(start_axes_wait(&[
            axes.clone(),
            Value::string("XTickLabel"),
            label_value("matching "),
        ]));
        assert!(x_changed.as_mut().poll(property_cx).is_pending());
        assert!(x_match.as_mut().poll(property_cx).is_pending());
        let previous_scene = super::super::state::PropertyMutationTarget::alias()
            .figure_snapshot(figure)
            .unwrap();
        set_tick_properties(&[
            Value::string("XTickLabel"),
            Value::string("first "),
            Value::string("YTickLabel"),
            Value::string("vertical"),
        ]);
        drop(previous_scene);
        assert!(matches!(
            y_automatic.as_mut().poll(property_cx),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        drop(y_automatic);
        let read = |property| {
            futures::executor::block_on(super::super::properties::get_receiver_properties(
                &axes,
                Some(property),
                "get",
            ))
            .unwrap()
            .unwrap()
        };
        assert_eq!(
            crate::builtins::plotting::axis_tick_labels::label_cell_texts(&read("YTickLabel")),
            ["vertical", "", ""],
        );
        assert_eq!(read("YTickLabelMode"), Value::string("manual"));
        assert_eq!(read("YTick"), manual_ticks);
        assert!(x_changed.as_mut().poll(property_cx).is_pending());
        let mut y_changed = Box::pin(start_axes_wait(&[
            axes.clone(),
            Value::string("YTickLabel"),
        ]));
        assert!(y_changed.as_mut().poll(property_cx).is_pending());
        set_ticks("XTickLabel", Value::string("matching "));
        set_ticks("XTickLabel", Value::string("first "));
        assert!(y_changed.as_mut().poll(property_cx).is_pending());
        set_ticks("YTickLabel", Value::string("changed"));
        let mut x_lost = Box::pin(start_axes_wait(&[
            axes.clone(),
            Value::string("XTickLabel"),
            label_value("never committed"),
        ]));
        assert!(x_lost.as_mut().poll(property_cx).is_pending());
        prepare_labels().commit_manual(&finite).unwrap();
        let retained_figure = super::super::state::clone_figure(figure).unwrap();
        set_ticks("XTickLabelMode", Value::string("auto"));
        set_ticks("YTickLabelMode", Value::string("auto"));
        for pending in [&mut x_changed, &mut x_match, &mut y_changed] {
            assert!(matches!(
                pending.as_mut().poll(property_cx),
                Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
            ));
        }
        // Returning to automatic labels formats new labels; they do not
        // equal the never-committed value.
        assert!(x_lost.as_mut().poll(property_cx).is_pending());
        drop((x_changed, x_match, y_changed, x_lost));
        assert!(
            ledger.snapshot().live_reserved_bytes > 0,
            "an old scene still owns the labels"
        );
        drop(retained_figure);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

        let stale_labels = prepare_labels();
        set_ticks("XLim", vec2(-25.0, 30.0));
        assert_eq!(
            stale_labels
                .commit_manual(&finite)
                .unwrap_err()
                .identifier(),
            Some("RunMat:graphics:StaleTickLabelScene"),
        );
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        let revoked = prepare_labels();
        ledger.revoke();
        assert!(revoked.commit_manual(&finite).is_err());
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        // Move back to auto before polling; the manual match has its own
        // commit and must still win.
        set_ticks("XTickMode", Value::string("auto"));
        assert!(matches!(
            exact_ticks.as_mut().poll(property_cx),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        let mut auto_policy = Box::pin(start_axes_wait(&[axes.clone(), Value::string("XTick")]));
        assert!(auto_policy.as_mut().poll(property_cx).is_pending());
        set_ticks("XLim", vec2(-10.0, 10.0));
        assert!(matches!(
            auto_policy.as_mut().poll(property_cx),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        let defaults = runmat_plot::core::plot_utils::generate_major_ticks(-1.0, 1.0);
        let default_count = defaults.len();
        let empty_ticks =
            Value::Tensor(runmat_value::Tensor::new(defaults, vec![1, default_count]).unwrap());
        let mut cleared_x = Box::pin(start_axes_wait(&[
            axes.clone(),
            Value::string("XTick"),
            empty_ticks.clone(),
        ]));
        let mut cleared_y = Box::pin(start_axes_wait(&[
            axes.clone(),
            Value::string("YTick"),
            empty_ticks.clone(),
        ]));
        assert!(cleared_x.as_mut().poll(property_cx).is_pending());
        assert!(cleared_y.as_mut().poll(property_cx).is_pending());
        set_ticks("XLim", vec2(-6.0, 6.0));
        assert!(cleared_x.as_mut().poll(property_cx).is_pending());
        assert!(cleared_y.as_mut().poll(property_cx).is_pending());
        crate::builtins::plotting::cmds::cla_builtin(vec![axes.clone(), Value::string("reset")])
            .unwrap();
        let after_clear = axes_graphics_receiver(figure, 0).unwrap().unwrap();
        assert!(after_clear.shares_lease(&axes_receiver));
        for property in ["XTick", "YTick"] {
            assert_eq!(
                futures::executor::block_on(super::super::properties::get_receiver_properties(
                    &axes,
                    Some(property),
                    "get"
                ))
                .unwrap(),
                Some(empty_ticks.clone()),
            );
        }
        // Replace the empty geometry before polling either matching wait.
        set_hold(HoldMode::On);
        futures::executor::block_on(crate::builtins::plotting::plot::plot_builtin(vec![
            axes.clone(),
            exact_limit,
            vec2(1.0, 2.0),
        ]))
        .unwrap();
        for cleared in [&mut cleared_x, &mut cleared_y] {
            assert!(matches!(
                cleared.as_mut().poll(property_cx),
                Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
            ));
        }
        let mut derived_missing = Box::pin(start_axes_wait(&[
            axes.clone(),
            Value::string("YLim"),
            vec2(-10.0, 10.0),
        ]));
        assert!(derived_missing.as_mut().poll(property_cx).is_pending());
        let get_limit = futures::executor::block_on(
            super::super::properties::get_receiver_properties(&axes, Some("XLim"), "get"),
        )
        .unwrap()
        .expect("an exact Axes was selected");
        let mut derived_equal = Box::pin(start_axes_wait(&[
            axes.clone(),
            Value::string("XLim"),
            get_limit,
        ]));
        assert!(matches!(
            derived_equal.as_mut().poll(property_cx),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        append_active_plot("plot", PlotRenderOptions::default(), |figure, index| {
            // This route has not prepared its host summary.
            figure.add_line_plot_on_axes(
                runmat_plot::plots::LinePlot::new(vec![1.0, 2.0], vec![3.0, 4.0]).unwrap(),
                index,
            );
            Ok(())
        })
        .unwrap();
        assert!(matches!(
            Box::pin(start_axes_wait(&[axes.clone(), Value::string("XLim")]))
                .as_mut()
                .poll(property_cx),
            Poll::Ready(Err(error))
                if error.identifier() == Some("RunMat:waitfor:PropertyUnavailable")
        ));
        let property_calls = host.axes_calls.get();

        let mut axes_wait = Box::pin(start_axes_wait(std::slice::from_ref(&axes)));
        let mut additional = Box::pin(start_axes_wait(std::slice::from_ref(&axes)));
        let mut abandoned = Box::pin(start_axes_wait(std::slice::from_ref(&axes)));
        assert!(axes_wait.as_mut().poll(&mut cx).is_pending());
        assert!(additional.as_mut().poll(&mut cx).is_pending());
        assert!(abandoned.as_mut().poll(&mut cx).is_pending());
        drop(abandoned);
        let other = FigureHandle::from(743);
        select_figure(other);
        close_figure(Some(other)).unwrap();
        assert!(axes_wait.as_mut().poll(&mut cx).is_pending());
        assert_eq!(wakes.0.load(Ordering::Relaxed), 0);
        set_font(font);
        clear_figure(Some(figure)).unwrap();
        assert_eq!(wakes.0.load(Ordering::Relaxed), 2);
        assert!(matches!(
            until_delete.as_mut().poll(property_cx),
            Poll::Ready(Ok(FigureWaitOutcome::Retired))
        ));
        assert!(matches!(
            matched_before_delete.as_mut().poll(property_cx),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        assert!(matches!(
            derived.as_mut().poll(property_cx),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        assert!(matches!(
            derived_missing.as_mut().poll(property_cx),
            Poll::Ready(Err(error))
                if error.identifier() == Some("RunMat:waitfor:PropertyUnavailable")
        ));
        let successor_axes = axes_graphics_receiver(figure, 0).unwrap().unwrap();
        assert!(!successor_axes.shares_lease(&axes_receiver));
        for wait in [&mut axes_wait, &mut additional] {
            assert!(matches!(
                wait.as_mut().poll(&mut cx),
                Poll::Ready(Ok(FigureWaitOutcome::Retired))
            ));
        }
        assert_eq!(
            futures::executor::block_on(start_axes_wait(std::slice::from_ref(&axes))).unwrap(),
            FigureWaitOutcome::Retired
        );
        let foreign_issuer = runmat_value::GraphicsReceiverIssuer::default();
        let (copy, copy_owner) =
            foreign_issuer.issue(axes_receiver.kind(), axes_receiver.generation());
        drop(copy_owner);
        let class = runmat_types::standard::AXES;
        let target = runmat_gc::gc_allocate(Value::Object(
            runmat_value::ObjectInstance::new(class).with_graphics_receiver(copy),
        ))
        .unwrap();
        assert!(
            futures::executor::block_on(start_axes_wait(&[Value::HandleObject(
                runmat_value::HandleRef {
                    class_name: class.into(),
                    target,
                    valid: true,
                }
            )]))
            .is_err()
        );
        assert_eq!(host.axes_calls.get(), property_calls + 3);
        assert!(figure_graphics_receiver(figure)
            .unwrap()
            .unwrap()
            .shares_lease(&receiver));
        assert!(!was_issued_and_retired_figure(&original));

        let successor = graphics_receiver_object(successor_axes).unwrap().unwrap();
        let mut close_wait = Box::pin(start_axes_wait(std::slice::from_ref(&successor)));
        assert!(close_wait.as_mut().poll(&mut cx).is_pending());
        close_figure(Some(figure)).unwrap();
        assert_eq!(wakes.0.load(Ordering::Relaxed), 3);
        assert!(matches!(
            close_wait.as_mut().poll(&mut cx),
            Poll::Ready(Ok(FigureWaitOutcome::Retired))
        ));
        assert_eq!(host.axes_calls.get(), property_calls + 4);
        select_figure(figure);
        assert_eq!(
            await_args(std::slice::from_ref(&original)).unwrap(),
            FigureWaitOutcome::Retired
        );
        assert_eq!(
            await_args(&[original, Value::string("Tag"), Value::string("done")]).unwrap(),
            FigureWaitOutcome::Retired
        );
        let class = runmat_types::standard::FIGURE;
        let other_issuer = runmat_value::GraphicsReceiverIssuer::default();
        let (lookalike, foreign_owner) = other_issuer.issue(receiver.kind(), receiver.generation());
        drop(foreign_owner);
        let target = runmat_gc::gc_allocate(Value::Object(
            runmat_value::ObjectInstance::new(class).with_graphics_receiver(lookalike),
        ))
        .unwrap();
        assert!(await_args(&[Value::HandleObject(runmat_value::HandleRef {
            class_name: class.into(),
            target,
            valid: true,
        })])
        .is_err());
        assert_eq!(
            host.calls.get(),
            4,
            "unsupported, retired and forged input never entered the presentation owner"
        );
        close_figure(Some(figure)).unwrap();
    }
}

#[cfg(all(test, feature = "gui", not(target_arch = "wasm32")))]
#[path = "waitfor/child_tests.rs"]
mod child_tests;
