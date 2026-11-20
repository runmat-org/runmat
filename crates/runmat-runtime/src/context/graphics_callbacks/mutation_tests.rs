//! Real selected invocation contexts, never constructed mutation proofs.
use super::*;
use crate::builtins::plotting::state::{
    axes_graphics_receiver_for_scene, capture_figure_persistence_snapshot,
    figure_graphics_receiver, reset_plot_state, select_figure, FigureHandle,
};
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::execution::RuntimeExecutionService;
use runmat_value::{Tensor, Value};
use std::cell::RefCell;
use std::future::Future;

fn source() -> (
    FigureHandle,
    GraphicsReceiverRef,
    GraphicsCallbackRolePayload,
) {
    reset_plot_state();
    let figure = FigureHandle::from(46);
    select_figure(figure);
    let receiver = figure_graphics_receiver(figure).unwrap().unwrap();
    let snapshot = capture_figure_persistence_snapshot(&[figure], 1, usize::MAX).unwrap();
    let scene = snapshot.entries[0].scene_lease.clone();
    let axes = axes_graphics_receiver_for_scene(&receiver, &scene, 0)
        .unwrap()
        .unwrap();
    let payload = GraphicsCallbackRolePayload::Action {
        figure: receiver.clone(),
        scene,
        axes,
    };
    (figure, receiver, payload)
}

fn owner() -> (RuntimeGraphicsCallbackQueue, RuntimeContext) {
    let base = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let queue = RuntimeGraphicsCallbackQueue::new_for_selected(
        &base,
        NonZeroUsize::new(2).unwrap(),
        NonZeroUsize::new(2).unwrap(),
    );
    let ports = base
        .service_ports()
        .clone()
        .with_graphics_callback_queue(queue.downgrade());
    (queue, base.with_service_ports(ports))
}

#[test]
fn selected_callback_ordinary_mutations_publish_only_their_own_successor() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    for name in ["set", "plot", "cla", "axes"] {
        let (figure, receiver, payload) = source();
        let (queue, selected) = owner();
        let axes = match &payload {
            GraphicsCallbackRolePayload::Action { axes, .. } => axes.clone(),
            _ => unreachable!(),
        };
        let callback: Rc<GraphicsSelectedBoundCallbackResponder> = Rc::new(move |runtime, _, _| {
            let axes = axes.clone();
            Box::pin(async move {
                let args = match name {
                    "set" => vec![
                        crate::builtins::plotting::state::graphics_receiver_object(axes)
                            .unwrap()
                            .unwrap(),
                        Value::String("XLim".into()),
                        Value::Tensor(Tensor::new(vec![0.0, 4.0], vec![1, 2]).unwrap()),
                    ],
                    "plot" => vec![
                        crate::builtins::plotting::state::graphics_receiver_object(axes)
                            .unwrap()
                            .unwrap(),
                        Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap()),
                    ],
                    "cla" | "axes" => vec![
                        crate::builtins::plotting::state::graphics_receiver_object(axes)
                            .unwrap()
                            .unwrap(),
                    ],
                    _ => unreachable!(),
                };
                crate::call_builtin_async_with_outputs_in_context(&runtime, name, &args, 0).await?;
                Ok(GraphicsCallbackResult::Completed)
            })
        });
        let kind = GraphicsCallbackKind::PanActionPre;
        let ingress = queue
            .replace_selected_graphics_bound_property_response(selected, receiver, kind, callback)
            .unwrap();
        let ticket = ingress
            .request_bound(
                GraphicsCallbackHostEvent {
                    figure: figure.as_u32(),
                    kind,
                    position: None,
                },
                payload,
            )
            .unwrap();
        futures::executor::block_on(queue.process())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(
            futures::executor::block_on(ticket),
            Ok(GraphicsCallbackResult::Completed),
            "{name}"
        );
    }
}

#[test]
fn dropping_pending_callback_revokes_retained_invocation_authority() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let (figure, receiver, payload) = source();
    let (queue, selected) = owner();
    let retained = Rc::new(RefCell::new(None));
    let callback: Rc<GraphicsSelectedBoundCallbackResponder> = {
        let retained = retained.clone();
        Rc::new(move |runtime, _, _| {
            *retained.borrow_mut() = Some(runtime);
            Box::pin(futures::future::pending())
        })
    };
    let kind = GraphicsCallbackKind::PanActionPre;
    let ingress = queue
        .replace_selected_graphics_bound_property_response(selected, receiver, kind, callback)
        .unwrap();
    let ticket = ingress
        .request_bound(
            GraphicsCallbackHostEvent {
                figure: figure.as_u32(),
                kind,
                position: None,
            },
            payload,
        )
        .unwrap();
    let mut processing = Box::pin(queue.process());
    futures::executor::block_on(futures::future::poll_fn(|cx| {
        assert!(processing.as_mut().poll(cx).is_pending());
        std::task::Poll::Ready(())
    }));
    let runtime = retained
        .borrow_mut()
        .take()
        .expect("actual selected responder ran");
    drop(processing);
    let property = crate::builtins::plotting::state::PropertyMutationTarget::alias()
        .with_runtime(Some(&runtime));
    assert!(
        crate::builtins::plotting::state::set_current_x_limits_for_property(
            &property,
            Some((0.0, 10.0))
        )
        .is_err()
    );
    assert_eq!(
        ticket.disposition(),
        GraphicsCallbackDisposition::Indeterminate
    );
}

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
#[test]
fn selected_wait_parks_parent_receipt_until_same_figure_callback_settles() {
    use futures::channel::oneshot;
    use runmat_execution::{cancellation::CancellationSource, CancellationReason};
    use std::task::Poll;

    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    for disposition in ["finish", "close", "cancel"] {
        let (figure, receiver, payload) = source();
        let (queue, base) = owner();
        let cancellation = CancellationSource::new();
        let selected = base.with_cancellation_token(cancellation.token());
        let foreground = || queue.drive_selected_graphics_wait(&selected, async { Ok(()) });
        assert_eq!(
            futures::executor::block_on(foreground())
                .unwrap_err()
                .identifier(),
            Some("RunMat:waitfor:CallbackDriverUnavailable"),
        );
        futures::executor::block_on(queue.drive_execution_with_host_callbacks(foreground()))
            .unwrap()
            .unwrap();
        let axes = match &payload {
            GraphicsCallbackRolePayload::Action { axes, .. } => axes.clone(),
            _ => unreachable!(),
        };
        let (matched, wait) = oneshot::channel::<()>();
        let (release_child, child_gate) = oneshot::channel::<()>();
        let parent_wait = Rc::new(RefCell::new(Some(wait)));
        let child = Rc::new(RefCell::new(Some((matched, child_gate))));
        let resumed = Rc::new(Cell::new(false));
        let weak = queue.downgrade();
        let outer: Rc<GraphicsSelectedBoundCallbackResponder> = {
            let resumed = Rc::clone(&resumed);
            let axes = axes.clone();
            let forged = selected.clone();
            Rc::new(move |runtime, _, _| {
                let wait = parent_wait
                    .borrow_mut()
                    .take()
                    .expect("parent only runs once");
                let queue = weak.upgrade().expect("selected queue");
                let forged = forged.clone();
                let resumed = Rc::clone(&resumed);
                let axes = axes.clone();
                Box::pin(async move {
                    let error = queue
                        .drive_selected_graphics_wait(&forged, async { Ok(()) })
                        .await
                        .expect_err("same Runtime without exact callback scope must not drain");
                    assert_eq!(error.identifier(), Some("RunMat:waitfor:CallbackSelection"));
                    queue
                        .drive_selected_graphics_wait(&runtime, async move {
                            wait.await.unwrap();
                            Ok(())
                        })
                        .await?;
                    resumed.set(true);
                    let object = crate::builtins::plotting::state::graphics_receiver_object(axes)
                        .unwrap()
                        .unwrap();
                    let args = [
                        object,
                        Value::String("XLim".into()),
                        Value::Tensor(Tensor::new(vec![0., 10.], vec![1, 2]).unwrap()),
                    ];
                    crate::call_builtin_async_with_outputs_in_context(&runtime, "set", &args, 0)
                        .await?;
                    Ok(GraphicsCallbackResult::Completed)
                })
            })
        };
        let inner: Rc<GraphicsSelectedBoundCallbackResponder> = Rc::new(move |runtime, _, _| {
            let axes = axes.clone();
            let (matched, gate) = child.borrow_mut().take().expect("child only runs once");
            Box::pin(async move {
                let object = crate::builtins::plotting::state::graphics_receiver_object(axes)
                    .unwrap()
                    .unwrap();
                let args = [
                    object,
                    Value::String("XLim".into()),
                    Value::Tensor(Tensor::new(vec![0., 4.], vec![1, 2]).unwrap()),
                ];
                crate::call_builtin_async_with_outputs_in_context(&runtime, "set", &args, 0)
                    .await?;
                matched.send(()).unwrap();
                gate.await.unwrap();
                Ok(GraphicsCallbackResult::Completed)
            })
        });
        let request = |kind, responder| {
            queue
                .replace_selected_graphics_bound_property_response(
                    selected.clone(),
                    receiver.clone(),
                    kind,
                    responder,
                )
                .unwrap()
                .request_bound(
                    GraphicsCallbackHostEvent {
                        figure: figure.as_u32(),
                        kind,
                        position: None,
                    },
                    payload.clone(),
                )
                .unwrap()
        };
        let outer_ticket = request(GraphicsCallbackKind::PanActionPre, outer);
        let inner_ticket = request(GraphicsCallbackKind::PanActionPost, inner);
        let mut drain = Box::pin(queue.process());
        for _ in 0..2 {
            futures::executor::block_on(futures::future::poll_fn(|cx| {
                assert!(drain.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            }));
        }
        assert!(
            !resumed.get(),
            "the matching wait cannot overtake the child receipt"
        );
        assert_eq!(
            outer_ticket.disposition(),
            GraphicsCallbackDisposition::Indeterminate
        );
        assert_eq!(
            inner_ticket.disposition(),
            GraphicsCallbackDisposition::Indeterminate
        );
        match disposition {
            "finish" => {
                release_child.send(()).unwrap();
                futures::executor::block_on(drain).unwrap();
                assert!(resumed.get());
                assert_eq!(
                    futures::executor::block_on(inner_ticket),
                    Ok(GraphicsCallbackResult::Completed)
                );
                assert_eq!(
                    futures::executor::block_on(outer_ticket),
                    Ok(GraphicsCallbackResult::Completed)
                );
            }
            "cancel" | "close" => {
                if disposition == "close" {
                    queue.close();
                } else {
                    cancellation.cancel(CancellationReason::User);
                }
                assert!(futures::executor::block_on(drain).is_err());
                assert!(!resumed.get());
                // Closing also settles any remaining quarantined receipt.
                queue.close();
                assert_eq!(
                    futures::executor::block_on(inner_ticket),
                    Err(GraphicsCallbackHostFailure::Indeterminate)
                );
                assert_eq!(
                    futures::executor::block_on(outer_ticket),
                    Err(GraphicsCallbackHostFailure::Indeterminate)
                );
            }
            _ => unreachable!(),
        }
    }
}
