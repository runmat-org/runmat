//! Selected native close uses the ordinary exact Figure retirement path.

use super::{error, Inner, OwnedWindow, Scene};
use crate::builtins::plotting::state;
use crate::context::{
    GraphicsCallbackHostFailure, GraphicsCallbackRegistration, GraphicsCallbackResult,
    GraphicsCallbackRolePayload, GraphicsSelectedBoundCallbackResponder, RuntimeContext,
    RuntimeGraphicsCallbackQueue,
};
use crate::RuntimeError;
use runmat_plot::gui::frame_command::{FramePort, NativeFigureCloseSink, NativeFigureCloseTicket};
use runmat_value::{GraphicsCallbackIngressFailure, GraphicsReceiverRef, GraphicsSceneLease};
use std::rc::Rc;
use std::sync::Arc;

pub(super) struct CloseBinding {
    _registration: GraphicsCallbackRegistration,
    sink: NativeFigureCloseSink,
}

pub(super) fn frame_close(
    owner: &Rc<Inner>,
    window: &mut OwnedWindow,
    scene: &Scene,
    runtime: Option<&RuntimeContext>,
) -> Option<NativeFigureCloseSink> {
    let queue = owner.callbacks.upgrade()?;
    if !state::app_menu::native_figure_close_selected(queue.selected_owner()?, &scene.receiver) {
        return None;
    }
    if let Some(binding) = window.close_binding.as_ref() {
        return Some(binding.sink.clone());
    }
    let binding = runtime
        .ok_or_else(|| error("selected native close has no session invocation"))
        .and_then(|runtime| {
            bind_close(
                owner,
                &queue,
                window.receipt.frame_port(),
                &scene.receiver,
                runtime,
            )
        });
    match binding {
        Ok(binding) => {
            let sink = binding.sink.clone();
            window.close_binding = Some(binding);
            Some(sink)
        }
        Err(cause) => {
            // This window belongs to the selected session. Failure to reserve
            // callback capacity cannot become an unauthenticated raw close.
            log::warn!("selected native close unavailable: {cause}");
            Some(Arc::new(|_| Err(GraphicsCallbackIngressFailure::Retired)))
        }
    }
}

fn bind_close(
    owner: &Rc<Inner>,
    queue: &RuntimeGraphicsCallbackQueue,
    window: &FramePort,
    receiver: &GraphicsReceiverRef,
    runtime: &RuntimeContext,
) -> Result<CloseBinding, RuntimeError> {
    let selected = runtime
        .background_callback_runtime(false, "close")?
        .with_cancellation_token(owner.retirement.token());
    let original = Rc::downgrade(owner);
    let selected_port = window.clone();
    let callback: Rc<GraphicsSelectedBoundCallbackResponder> =
        Rc::new(move |runtime, _, payload| {
            let original = original.clone();
            let port = selected_port.clone();
            Box::pin(async move {
                let GraphicsCallbackRolePayload::NativeFigureClose { figure, scene } = payload
                else {
                    return Err(error("expected the selected native Figure close"));
                };
                let owner = original
                    .upgrade()
                    .ok_or_else(|| error("native attachment retired"))?;
                admit_window_close(&owner, &port, &runtime, &figure, &scene)?;
                if !state::app_menu::close_owned_figure_menus(&runtime, &figure).await? {
                    let _scope = runtime.enter();
                    state::close_figure_receiver("close", &figure)?;
                }
                if state::graphics_receiver_valid(&figure) || port.is_live() {
                    return Err(error(
                        "the selected close did not retire its Figure and window",
                    ));
                }
                Ok(GraphicsCallbackResult::Completed)
            })
        });
    let (registration, ingress) =
        queue.register_native_figure_close(selected, receiver.clone(), callback)?;
    let port = window.clone();
    let host_queue = queue.host_admission_token();
    let sink: NativeFigureCloseSink = Arc::new(move |request| {
        if !request.belongs_to_window(&port) {
            return Err(GraphicsCallbackIngressFailure::MismatchedScope);
        }
        let ticket = ingress
            .request_native_figure_close(request, &host_queue)
            .map_err(|cause| cause.failure)?;
        let ticket: NativeFigureCloseTicket = Box::pin(async move {
            match ticket.await? {
                GraphicsCallbackResult::Completed => Ok(()),
                _ => Err(GraphicsCallbackHostFailure::InvalidResult),
            }
        });
        Ok(ticket)
    });
    Ok(CloseBinding {
        _registration: registration,
        sink,
    })
}

fn admit_window_close(
    owner: &Inner,
    port: &FramePort,
    runtime: &RuntimeContext,
    figure: &GraphicsReceiverRef,
    scene: &GraphicsSceneLease,
) -> Result<(), RuntimeError> {
    use runmat_value::GraphicsReceiverKind;
    let GraphicsReceiverKind::Figure { figure: number } = figure.kind() else {
        return Err(error("expected the selected native Figure"));
    };
    owner.ensure_available()?;
    if runtime.is_cancelled()
        || !state::app_menu::owns_native_figure_close(runtime, figure)
        || !state::figure_scene_is_current(figure, scene)
        || !owner.windows.borrow().get(&number).is_some_and(|current| {
            current.receiver.shares_lease(figure)
                && current.receipt.frame_port().shares_live_window(port)
        })
    {
        return Err(error(
            "selected native close no longer has its original window",
        ));
    }
    Ok(())
}
