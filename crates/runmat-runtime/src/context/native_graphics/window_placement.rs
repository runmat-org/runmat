//! Selected Runtime bridge for acknowledged native Figure placement.

use super::{error, source_error, NativeGraphicsAttachment, RuntimeGraphicsPresentationService};
use crate::builtins::plotting::{op_common::handles::handle_from_scalar, properties, state};
use crate::context::{
    graphics_presentation::native_placement_unavailable, host_allocation::CapturedHostAllocation,
    GraphicsCallbackMutationScope, NativeFigurePlacementReceipt, RuntimeContext,
    RuntimeGraphicsScene,
};
use crate::{build_runtime_error, RuntimeError};
use runmat_plot::gui::frame_command::FramePort;
use runmat_plot::gui::host_loop::{
    NativePlacementDisposition, NativePlacementTicket, WindowOpenPort,
};
use runmat_plot::presentation::WindowPlacement;
use runmat_value::{GraphicsReceiverKind, GraphicsReceiverRef, GraphicsSceneLease, Value};
use std::future::{poll_fn, Future};
use std::pin::Pin;
use std::task::Poll;

/// Prepared only by the selected Runtime entry, after exact handle selection
/// and unbounded host-control admission. The allocation capture is not a new grant.
pub struct NativeFigurePlacementRequest {
    owner: CapturedHostAllocation,
    receiver: GraphicsReceiverRef,
    scene: GraphicsSceneLease,
    placement: WindowPlacement,
    callback: Option<(GraphicsCallbackMutationScope, GraphicsSceneLease)>,
}

impl NativeFigurePlacementRequest {
    pub fn receiver(&self) -> &GraphicsReceiverRef {
        &self.receiver
    }

    pub fn placement(&self) -> WindowPlacement {
        self.placement
    }

    pub fn check(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        self.owner
            .check(runtime)
            .map_err(|source| source_error("placement authority changed", source))?;
        if !state::figure_scene_is_current(&self.receiver, &self.scene) {
            return Err(error("the original Figure scene has retired"));
        }
        if let Some((scope, scene)) = &self.callback {
            let original_callback_is_live = runtime
                .graphics_callback_mutation()
                .filter(|selected| scope.same_scope(selected))
                .and_then(|scope| scope.live_scene())
                .is_some_and(|live| live.shares_lease(scene));
            if !original_callback_is_live
                || !state::implicit_native_figure_receiver(Some(scene))
                    .is_some_and(|figure| figure.shares_lease(&self.receiver))
            {
                return Err(error("the original Figure callback selection has retired"));
            }
        }
        Ok(())
    }
}

pub type NativeFigurePlacementCompletion<'a> =
    Pin<Box<dyn Future<Output = Result<NativeFigurePlacementReceipt, RuntimeError>> + 'a>>;

impl RuntimeContext {
    /// Host dispatch for explicit placement of a live Figure on
    /// Windows, macOS and X11 with the native GUI. This does not register a builtin.
    pub async fn place_explicit_native_figure(
        &self,
        target: &Value,
        location: Option<&Value>,
    ) -> Result<NativeFigurePlacementReceipt, RuntimeError> {
        if !WindowOpenPort::supports_placement() {
            return Err(native_placement_unavailable());
        }
        self.dispatch_explicit_native_figure(target, location).await
    }

    /// Native placement call forms for Rust embedding callers.
    pub async fn place_native_figure_call(
        &self,
        arguments: &[Value],
    ) -> Result<NativeFigurePlacementReceipt, RuntimeError> {
        if !WindowOpenPort::supports_placement() {
            return Err(native_placement_unavailable());
        }
        self.dispatch_native_figure_call(arguments).await
    }

    async fn dispatch_native_figure_call(
        &self,
        arguments: &[Value],
    ) -> Result<NativeFigurePlacementReceipt, RuntimeError> {
        self.dispatch_native_figure_operands(arguments.len(), arguments.first(), arguments.get(1))
            .await
    }

    /// Keep the original rooted language arguments during host presentation.
    pub(crate) async fn place_native_figure_arguments(
        &self,
        arguments: crate::call::FunctionArgumentView<'_>,
    ) -> Result<NativeFigurePlacementReceipt, RuntimeError> {
        if !WindowOpenPort::supports_placement() {
            return Err(native_placement_unavailable());
        }
        self.dispatch_native_figure_operands(arguments.len(), arguments.get(0), arguments.get(1))
            .await
    }

    async fn dispatch_native_figure_operands(
        &self,
        count: usize,
        first: Option<&Value>,
        second: Option<&Value>,
    ) -> Result<NativeFigurePlacementReceipt, RuntimeError> {
        let (target, location) = match (count, first, second) {
            (0, None, None) => (None, None),
            (1, Some(figure), None)
                if matches!(figure, Value::HandleObject(_)) || figure_number(figure).is_some() =>
            {
                (Some(figure), None)
            }
            (1, Some(location), None) => (None, Some(location)),
            (2, Some(figure), Some(location)) => (Some(figure), Some(location)),
            _ => return Err(invalid_call("movegui accepts at most two inputs")),
        };
        self.dispatch_native_figure_placement(target, location)
            .await
    }

    async fn dispatch_explicit_native_figure(
        &self,
        target: &Value,
        location: Option<&Value>,
    ) -> Result<NativeFigurePlacementReceipt, RuntimeError> {
        self.dispatch_native_figure_placement(Some(target), location)
            .await
    }

    async fn dispatch_native_figure_placement(
        &self,
        target: Option<&Value>,
        location: Option<&Value>,
    ) -> Result<NativeFigurePlacementReceipt, RuntimeError> {
        let owner = CapturedHostAllocation::capture(self)
            .map_err(|source| source_error("cannot capture placement authority", source))?;
        if owner.is_managed() {
            return Err(error(
                "native Figure placement is not admitted in a finite session",
            ));
        }
        let service = self
            .service_ports()
            .graphics_presentation()
            .ok_or_else(native_placement_unavailable)?;
        let placement = parse_location(location)?;
        let (receiver, callback) = {
            // The standard handle validity check can consult the selected
            // runtime. Never resolve a handle under an ambient caller context.
            let _scope = self.enter();
            if let Some(target) = target {
                (Some(select_explicit_figure(target)?), None)
            } else {
                let callback = self
                    .graphics_callback_mutation()
                    .map(|scope| {
                        let scene = scope
                            .live_scene()
                            .ok_or_else(|| error("the original Figure callback has retired"))?;
                        Ok::<_, RuntimeError>((scope, scene))
                    })
                    .transpose()?;
                let receiver = state::implicit_native_figure_receiver(
                    callback.as_ref().map(|(_, scene)| scene),
                );
                (receiver, callback)
            }
        };
        let Some(receiver) = receiver else {
            // A callback only authorizes its own live selection. A stale or
            // app callback cannot fall through to a different Figure.
            if callback.is_some() {
                return Err(error("the selected callback has no live ordinary Figure"));
            }
            return self
                .open_and_place_native_figure(service.as_ref(), owner, placement)
                .await;
        };
        let scene = state::GraphicsPropertySelection::capture(receiver.clone())
            .map_err(|source| source_error("cannot select the original Figure scene", source))?
            .scene_lease()
            .clone();
        let request = NativeFigurePlacementRequest {
            owner,
            receiver,
            scene,
            placement,
            callback,
        };
        self.complete_native_placement(service.as_ref(), request)
            .await
    }

    async fn complete_native_placement(
        &self,
        service: &dyn RuntimeGraphicsPresentationService,
        request: NativeFigurePlacementRequest,
    ) -> Result<NativeFigurePlacementReceipt, RuntimeError> {
        request.check(self)?;
        let generation = request.owner.cancellation_token();
        let receiver = request.receiver.clone();
        let scene = request.scene.clone();
        let receipt = service
            .prepare_native_figure_placement(self, request)?
            .await?;
        if generation.is_cancelled()
            || !generation.same_generation(&self.cancellation())
            || !state::record_native_window_position(
                &receiver,
                &scene,
                receipt.figure_content_pixels(),
            )
        {
            return Err(placement_failure(
                NativePlacementDisposition::Observed,
                error("the moved Figure retired before position readback"),
            ));
        }
        Ok(receipt)
    }

    async fn open_and_place_native_figure(
        &self,
        service: &dyn RuntimeGraphicsPresentationService,
        owner: CapturedHostAllocation,
        placement: WindowPlacement,
    ) -> Result<NativeFigurePlacementReceipt, RuntimeError> {
        let pending = state::stage_fresh_native_plot(self, service, || {
            owner
                .check(self)
                .map_err(|source| source_error("cannot admit the initial Figure", source))
        })?;
        let scene = pending.scene();
        self.scope(crate::context::complete_selected_graphics(
            self,
            service,
            RuntimeGraphicsScene {
                receiver: scene.receiver.clone(),
                snapshot: scene.snapshot.clone(),
            },
        ))
        .await?;
        let generation = owner.cancellation_token();
        let request = NativeFigurePlacementRequest {
            owner,
            receiver: scene.receiver().clone(),
            scene: scene.scene().clone(),
            placement,
            callback: None,
        };
        let receipt = self.complete_native_placement(service, request).await?;
        pending.publish(|| {
            if generation.is_cancelled() || !generation.same_generation(&self.cancellation()) {
                return Err(error("the placement invocation retired before publication"));
            }
            Ok(())
        })?;
        Ok(receipt)
    }
}

impl NativeGraphicsAttachment {
    pub(super) fn prepare_placement<'a>(
        &'a self,
        runtime: &'a RuntimeContext,
        request: NativeFigurePlacementRequest,
    ) -> Result<NativeFigurePlacementCompletion<'a>, RuntimeError> {
        if !WindowOpenPort::supports_placement() {
            return Err(native_placement_unavailable());
        }
        request.check(runtime)?;
        self.check_selected_window_scope(
            runtime,
            &request.receiver,
            &request.scene,
            &request.owner.cancellation_token(),
        )?;
        Ok(Box::pin(self.present_and_place(runtime, request)))
    }

    async fn present_and_place(
        &self,
        runtime: &RuntimeContext,
        request: NativeFigurePlacementRequest,
    ) -> Result<NativeFigurePlacementReceipt, RuntimeError> {
        let frame = if let Some(frame) = self.placement_frame(runtime, &request)? {
            frame
        } else {
            // Figure creation and property changes can be staged for a later
            // frame. Present only the selected visible Figure and defer the
            // callback queue; placement needs an exact displayed scene.
            let selected = RuntimeGraphicsScene::capture_visible_figure(&request.receiver)?;
            if !selected.scene().shares_lease(&request.scene) {
                return Err(error("the selected Figure changed before presentation"));
            }
            selected.admit_selected(runtime)?;
            selected.present_selected(runtime).await?;
            self.placement_frame(runtime, &request)?
                .ok_or_else(|| error("the selected Figure did not present its requested scene"))?
        };
        let generation = request.owner.cancellation_token();
        let effect_receiver = request.receiver.clone();
        let effect_scene = request.scene.clone();
        let effect_generation = generation.clone();
        let ticket = self
            .0
            .opener
            .place(
                &frame,
                &request.receiver,
                &request.scene,
                request.placement(),
                generation,
                move |claim| {
                    state::claim_native_window_placement(
                        &effect_receiver,
                        &effect_scene,
                        &effect_generation,
                        claim,
                    )
                },
            )
            .map_err(|source| source_error("native Figure placement was refused", source))?;
        self.complete_placement(runtime, request, frame, ticket)
            .await
    }

    fn placement_frame(
        &self,
        runtime: &RuntimeContext,
        request: &NativeFigurePlacementRequest,
    ) -> Result<Option<FramePort>, RuntimeError> {
        request.check(runtime)?;
        self.check_selected_window_scope(
            runtime,
            &request.receiver,
            &request.scene,
            &request.owner.cancellation_token(),
        )?;
        let windows = self
            .0
            .windows
            .try_borrow()
            .map_err(|_| error("native window owner is busy"))?;
        let Some(window) = windows
            .get(&request.scene.figure())
            .filter(|owned| owned.receiver.shares_lease(&request.receiver))
        else {
            return Ok(None);
        };
        let frame = window.receipt.frame_port();
        if !frame.is_live() {
            return Err(error("the selected Figure's native window has retired"));
        }
        Ok(window
            .last_presented_scene
            .as_ref()
            .filter(|scene| scene.shares_lease(&request.scene))
            .map(|_| frame.clone()))
    }

    async fn complete_placement(
        &self,
        runtime: &RuntimeContext,
        request: NativeFigurePlacementRequest,
        frame: FramePort,
        mut ticket: NativePlacementTicket,
    ) -> Result<NativeFigurePlacementReceipt, RuntimeError> {
        let check = || {
            request.check(runtime)?;
            let selected = self.selected_window_port(
                runtime,
                &request.receiver,
                &request.scene,
                &request.owner.cancellation_token(),
            )?;
            if frame.shares_live_window(&selected) {
                Ok(())
            } else {
                Err(error("the original native Figure window has retired"))
            }
        };
        let cpu = runtime.cpu_cooperation();
        let completion = cpu
            .await_cancellable(poll_fn(|cx| {
                if let Err(source) = check() {
                    return Poll::Ready(Err(source));
                }
                match Pin::new(&mut ticket).poll(cx) {
                    Poll::Pending => Poll::Pending,
                    Poll::Ready(result) => Poll::Ready(check().map(|()| result)),
                }
            }))
            .await;

        match completion {
            Ok(Ok(Ok(receipt))) => Ok(receipt),
            Ok(Ok(Err(source))) => Err(placement_failure(ticket.abandon(), source)),
            Ok(Err(source)) => Err(placement_failure(ticket.abandon(), source)),
            Err(source) => Err(placement_failure(ticket.abandon(), source)),
        }
    }
}

fn figure_number(target: &Value) -> Option<f64> {
    match target {
        Value::Num(number) => Some(*number),
        Value::Tensor(tensor) => match tensor.as_f64_slice()? {
            &[number] => Some(number),
            _ => None,
        },
        _ => None,
    }
}

fn select_explicit_figure(target: &Value) -> Result<GraphicsReceiverRef, RuntimeError> {
    if let Some(number) = figure_number(target) {
        if !number.is_finite()
            || number.fract() != 0.0
            || matches!(target, Value::Tensor(tensor) if tensor.validate_shape().is_err())
        {
            return Err(invalid_call("invalid RunMat Figure coordinate"));
        }
        let handle = handle_from_scalar(number, "movegui")?;
        return state::native_figure_coordinate_receiver(handle).ok_or_else(|| {
            invalid_call("the RunMat Figure coordinate has no live ordinary Figure")
        });
    }
    properties::select_graphics_property(target, "movegui")?
        .filter(|selected| {
            matches!(
                selected.receiver().kind(),
                GraphicsReceiverKind::Figure { .. }
            )
        })
        .map(|selected| selected.receiver().clone())
        .ok_or_else(|| {
            invalid_call("placement requires a Figure handle or a RunMat Figure coordinate")
        })
}

fn invalid_call(message: &str) -> RuntimeError {
    build_runtime_error(message)
        .with_builtin("movegui")
        .with_identifier("RunMat:movegui:InvalidInput")
        .build()
}

fn placement_failure(
    disposition: NativePlacementDisposition,
    source: impl crate::runtime_error::RuntimeErrorSourceBound,
) -> RuntimeError {
    let message = match disposition {
        NativePlacementDisposition::NotApplied => "native Figure placement was not applied",
        NativePlacementDisposition::Indeterminate => {
            "native Figure placement may have taken effect"
        }
        NativePlacementDisposition::Observed => {
            "native Figure placement was observed before the invocation retired"
        }
    };
    build_runtime_error(message)
        .with_builtin("movegui")
        .with_identifier("RunMat:graphics:NativeWindowPlacement")
        .with_source(source)
        .build()
}

fn parse_location(location: Option<&Value>) -> Result<WindowPlacement, RuntimeError> {
    let invalid = || {
        build_runtime_error(
            "location must be a placement name or a finite real two-element offset vector",
        )
        .with_builtin("movegui")
        .with_identifier("RunMat:movegui:InvalidLocation")
        .build()
    };
    let Some(location) = location else {
        return Ok(WindowPlacement::Onscreen);
    };
    let name = |name: &str| WindowPlacement::named(name).ok_or_else(invalid);
    match location {
        Value::String(text) => name(text.as_str().ok_or_else(invalid)?),
        Value::StringArray(array) if array.shape() == [1, 1] => {
            array.validate_layout().map_err(|_| invalid())?;
            name(array.data()[0].as_str().ok_or_else(invalid)?)
        }
        Value::CharArray(array) if matches!(array.shape(), [1, 1..=9]) => {
            array.validate_layout().map_err(|_| invalid())?;
            // The longest placement name has nine ASCII letters. Reject
            // everything else before copying or decoding any part of a value.
            let mut ascii = [0u8; 9];
            for (byte, unit) in ascii.iter_mut().zip(array.data()) {
                if !unit.is_ascii() {
                    return Err(invalid());
                }
                *byte = unit.raw() as u8;
            }
            name(std::str::from_utf8(&ascii[..array.data().len()]).map_err(|_| invalid())?)
        }
        Value::Tensor(array) if matches!(array.shape(), [1, 2] | [2, 1]) => {
            array.validate_shape().map_err(|_| invalid())?;
            let offsets = || -> Option<[f64; 2]> {
                if let Some(&[x, y]) = array.as_f64_slice() {
                    Some([x, y])
                } else if let Some(&[x, y]) = array.as_f32_slice() {
                    Some([f64::from(x), f64::from(y)])
                } else {
                    // Bound exact integer offsets to the coordinate width of
                    // this adapter, rather than rounding a wider integer.
                    let integers = array.integer_storage()?;
                    Some([
                        f64::from(integers.value_at(0)?.try_to_i32()?),
                        f64::from(integers.value_at(1)?.try_to_i32()?),
                    ])
                }
            };
            let [x, y] = offsets().ok_or_else(invalid)?;
            if !x.is_finite() || !y.is_finite() {
                return Err(invalid());
            }
            Ok(WindowPlacement::Edges { x, y })
        }
        _ => Err(invalid()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{
        GraphicsFlushRequest, RuntimeGraphicsFlushOperation, RuntimeServicePorts,
    };
    use futures::executor::block_on;
    use runmat_value::{CharArray, IntegerStorage, Tensor};
    use std::{cell::RefCell, rc::Rc};

    #[test]
    fn explicit_placement_dispatches_only_the_selected_live_figure() {
        struct Witness {
            expected: RefCell<(GraphicsReceiverRef, WindowPlacement)>,
            preparations: RefCell<Vec<NativeFigurePlacementRequest>>,
        }
        impl RuntimeGraphicsPresentationService for Witness {
            fn flush(
                &self,
                _: GraphicsFlushRequest,
            ) -> Pin<Box<dyn RuntimeGraphicsFlushOperation>> {
                panic!("explicit placement must not flush other Figures or callbacks")
            }

            fn prepare_native_figure_placement<'a>(
                &'a self,
                runtime: &'a RuntimeContext,
                request: NativeFigurePlacementRequest,
            ) -> Result<NativeFigurePlacementCompletion<'a>, RuntimeError> {
                request.check(runtime)?;
                let expected = self.expected.borrow();
                assert!(request.receiver().shares_lease(&expected.0));
                assert_eq!(request.placement(), expected.1);
                self.preparations.borrow_mut().push(request);
                // This witness proves selection and refusal; it never forges
                // a native window or a final placement receipt.
                Err(native_placement_unavailable())
            }
        }

        let _guard = state::lock_plot_test_registry();
        runmat_gc::gc_test_context(|| {
            state::reset_plot_state();
            let args = crate::call::BuiltinArguments::from_borrowed(&[], None).unwrap();
            let figure = futures::executor::block_on(
                crate::builtins::plotting::uifigure::uifigure_builtin(None, args),
            )
            .unwrap();
            let coordinate = state::current_figure_handle();
            let expected = state::figure_graphics_receiver(coordinate)
                .unwrap()
                .unwrap();
            // A different current Figure must not redirect explicit selection.
            let other = state::new_figure_handle();
            let service = Rc::new(Witness {
                expected: RefCell::new((expected, WindowPlacement::Onscreen)),
                preparations: RefCell::new(Vec::new()),
            });
            let unattached =
                RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
            assert_eq!(
                block_on(unattached.dispatch_explicit_native_figure(figure.value(), None))
                    .unwrap_err()
                    .identifier
                    .as_deref(),
                Some("RunMat:graphics:NativeWindowPlacementUnavailable"),
            );
            let runtime = unattached.with_service_ports(
                RuntimeServicePorts::default().with_graphics_presentation(service.clone()),
            );
            assert!(block_on(runtime.dispatch_explicit_native_figure(
                &Value::Num(f64::from(coordinate.as_u32())),
                None,
            ))
            .is_err());
            assert!(
                block_on(runtime.dispatch_explicit_native_figure(
                    figure.value(),
                    Some(&Value::from("invalid")),
                ))
                .is_err()
            );
            assert!(service.preparations.borrow().is_empty());
            let language = |values: &[Value], outputs| {
                block_on(crate::call_builtin_sequence_async_with_outputs_in_context(
                    &runtime, "movegui", values, outputs,
                ))
            };
            let explicit = std::slice::from_ref(figure.value());
            assert_eq!(
                language(explicit, 1).unwrap_err().identifier.as_deref(),
                Some("RunMat:movegui:TooManyOutputs"),
            );
            assert!(service.preparations.borrow().is_empty());
            let assert_selected = |values: &[Value]| {
                assert_eq!(
                    language(values, 0).unwrap_err().identifier.as_deref(),
                    Some("RunMat:graphics:NativeWindowPlacementUnavailable"),
                );
                if !WindowOpenPort::supports_placement() {
                    assert!(block_on(runtime.dispatch_native_figure_call(values)).is_err());
                }
            };
            assert_selected(explicit);
            assert_eq!(service.preparations.borrow().len(), 1);
            let current = state::figure_graphics_receiver(other).unwrap().unwrap();
            let callback_scene = state::GraphicsPropertySelection::capture(current.clone())
                .unwrap()
                .scene_snapshot_entry()
                .unwrap()
                .scene_lease;
            state::select_current_figure_if_exists(coordinate).unwrap();
            // An admitted callback scene selects its own regular Figure even
            // when the current Figure changed. Same-number candidates never do.
            assert!(
                state::implicit_native_figure_receiver(Some(&callback_scene))
                    .unwrap()
                    .shares_lease(&current)
            );
            let unrelated = GraphicsSceneLease::candidate(other.as_u32());
            assert!(state::implicit_native_figure_receiver(Some(&unrelated)).is_none());
            assert!(state::implicit_native_figure_receiver(None).is_none());
            let number = f64::from(other.as_u32());
            *service.expected.borrow_mut() = (current.clone(), WindowPlacement::Onscreen);
            assert_eq!(
                block_on(runtime.dispatch_native_figure_call(&[Value::Num(number)]))
                    .unwrap_err()
                    .identifier
                    .as_deref(),
                Some("RunMat:graphics:NativeWindowPlacementUnavailable"),
            );
            let location = WindowPlacement::named("west").unwrap();
            *service.expected.borrow_mut() = (current.clone(), location);
            let scalar = Value::Tensor(Tensor::new(vec![number], vec![1, 1]).unwrap());
            assert_selected(&[scalar, Value::from("west")]);
            for invalid in [
                Value::Num(number + 0.25),
                Value::Num(f64::NAN),
                Value::Num(f64::from(u32::MAX) + 1.0),
                Value::from(number.to_string()),
                Value::Int(runmat_value::IntValue::U32(other.as_u32())),
                Value::Tensor(Tensor::from_f32(vec![number as f32], vec![1, 1]).unwrap()),
            ] {
                assert!(block_on(
                    runtime.dispatch_native_figure_call(&[invalid, Value::from("west")])
                )
                .is_err());
            }
            assert_eq!(service.preparations.borrow().len(), 3);
            state::select_current_figure_if_exists(other).unwrap();
            *service.expected.borrow_mut() = (current.clone(), location);
            assert_selected(&[Value::from("west")]);
            *service.expected.borrow_mut() = (current, WindowPlacement::Onscreen);
            assert_selected(&[]);
            assert_eq!(service.preparations.borrow().len(), 5);
            state::close_figure(Some(coordinate)).unwrap();
            state::select_figure(coordinate);
            assert!(
                block_on(runtime.dispatch_explicit_native_figure(figure.value(), None)).is_err()
            );
            assert_eq!(service.preparations.borrow().len(), 5);
            state::close_figure(Some(other)).unwrap();
            state::select_figure(other);
            assert!(
                service.preparations.borrow()[1].check(&runtime).is_err(),
                "an already admitted numeric selection must not retarget a recycled Figure number",
            );
        });
    }

    #[test]
    fn explicit_placement_accepts_bounded_named_and_real_vector_forms() {
        assert_eq!(parse_location(None).unwrap(), WindowPlacement::Onscreen);
        for label in [
            "north",
            "south",
            "east",
            "west",
            "northeast",
            "northwest",
            "southeast",
            "southwest",
            "center",
            "onscreen",
        ] {
            let expected = WindowPlacement::named(label).unwrap();
            assert_eq!(
                parse_location(Some(&Value::String(label.to_owned().into()))).unwrap(),
                expected
            );
            assert_eq!(
                parse_location(Some(&Value::CharArray(CharArray::new_row(label)))).unwrap(),
                expected
            );
        }
        let tensor = Value::Tensor(Tensor::new(vec![-10.5, 20.0], vec![2, 1]).unwrap());
        assert_eq!(
            parse_location(Some(&tensor)).unwrap(),
            WindowPlacement::Edges { x: -10.5, y: 20.0 }
        );
        let integer = Value::Tensor(
            Tensor::new_integer(IntegerStorage::I64(vec![25, -10]), vec![1, 2]).unwrap(),
        );
        assert_eq!(
            parse_location(Some(&integer)).unwrap(),
            WindowPlacement::Edges { x: 25.0, y: -10.0 }
        );
        let wide = Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX, 0]), vec![1, 2]).unwrap(),
        );
        assert!(parse_location(Some(&wide)).is_err());
        let invalid = Value::Tensor(Tensor::new(vec![f64::NAN, 0.0], vec![1, 2]).unwrap());
        assert!(parse_location(Some(&invalid)).is_err());
        assert!(parse_location(Some(&Value::String("centered".to_owned().into()))).is_err());
    }
}
