//! Language argument adapter for the selected native Figure prerequisite.
//! Catalog registration stays separate until the object forms are complete.

use super::op_common::handles::numeric_handle_scalar;
use super::properties::{
    figure_wait_condition, resolve_plot_handle, select_graphics_property, PlotHandle,
};
use super::state::{figure_graphics_receiver, figure_receiver_retired, GraphicsPropertySelection};
use crate::call::BuiltinArguments;
use crate::context::{FigureWaitCondition, FigureWaitOutcome, RuntimeContext};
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

fn was_issued_and_retired_figure(value: &Value) -> bool {
    let Value::HandleObject(handle) = value else {
        return false;
    };
    // Interaction-mode handles can share a Figure lease, but they are not
    // Figure handles. A numeric alias cannot attest to a previous lifetime.
    if handle.class_name != runmat_types::standard::FIGURE {
        return false;
    }
    runmat_gc::gc_with_value(&handle.target, |target| match target {
        Value::Object(object) if object.class_name() == handle.class_name.as_identity() => object
            .graphics_receiver()
            .is_some_and(figure_receiver_retired),
        _ => false,
    })
    .unwrap_or(false)
}

impl RuntimeContext {
    /// Observe a control through its existing native window and callback lane.
    /// Catalog registration remains separate until the object forms are complete.
    #[doc(hidden)]
    pub async fn wait_for_selected_app_control_arguments(
        &self,
        arguments: BuiltinArguments,
    ) -> BuiltinResult<FigureWaitOutcome> {
        let request =
            super::state::app_control::NativeAppControlWaitRequest::prepare(self, arguments)?;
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
        if !(1..=3).contains(&arguments.len()) {
            return Err(build_runtime_error(
                "waitfor: expected a handle and optional property and value",
            )
            .with_builtin(BUILTIN)
            .with_identifier("RunMat:waitfor:InvalidArguments")
            .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
            .build());
        }
        crate::context::host_allocation::require_unbounded_workspace(
            Some(self),
            BUILTIN,
            "waiting for a Figure requires an unbounded workspace",
        )?;
        let selected = match selected_figure(&arguments[0]) {
            Ok(selected) => Some(selected),
            Err(_) if was_issued_and_retired_figure(&arguments[0]) => None,
            Err(error) => return Err(error),
        };
        let condition = match arguments.get(1) {
            None => FigureWaitCondition::Close,
            Some(property) => figure_wait_condition(property, arguments.get(2))?,
        };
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::plotting::state::{
        axes_graphics_receiver, clear_figure, close_figure, graphics_receiver_object,
        select_figure, FigureHandle,
    };
    use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
    use crate::context::{
        GraphicsFlushRequest, NativeFigureWaitCompletion, RuntimeGraphicsFlushOperation,
        RuntimeGraphicsPresentationService,
    };
    use crate::execution::RuntimeExecutionService;
    use runmat_value::{GraphicsReceiverRef, GraphicsSceneLease};
    use std::cell::Cell;
    use std::pin::Pin;
    use std::rc::Rc;

    struct FigureWaitHost {
        expected: GraphicsReceiverRef,
        calls: Cell<usize>,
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
                    _ => panic!("unexpected Figure wait arguments"),
                })
            }))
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
        let axes = axes_graphics_receiver(figure, 0).unwrap().unwrap();
        let axes = graphics_receiver_object(axes).unwrap().unwrap();
        assert_eq!(
            await_args(&[axes]).unwrap_err().identifier(),
            Some("RunMat:waitfor:SelectedFigureRequired")
        );
        assert_eq!(
            await_args(&[original.clone(), Value::string("Position")])
                .unwrap_err()
                .identifier(),
            Some("RunMat:waitfor:PropertyUnavailable")
        );
        clear_figure(Some(figure)).unwrap();
        assert!(figure_graphics_receiver(figure)
            .unwrap()
            .unwrap()
            .shares_lease(&receiver));
        assert!(!was_issued_and_retired_figure(&original));

        close_figure(Some(figure)).unwrap();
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
            3,
            "unsupported, retired and forged input never entered the presentation owner"
        );
        close_figure(Some(figure)).unwrap();
    }
}
