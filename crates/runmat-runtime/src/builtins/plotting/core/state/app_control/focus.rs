//! Exact, selected host authority for the classic `uicontrol(c)` form.

use super::*;
use crate::call::BuiltinArguments;
use crate::execution::await_cancellable_with_token;
use runmat_execution::cancellation::CancellationToken;
use runmat_plot::plots::app_geometry::PresentedAppControlInput;
use std::future::{poll_fn, Future};
use std::rc::{Rc, Weak};
use std::task::Poll;

const NAME: &str = "uicontrol";

/// The exact original receiver and current selected scene. Numeric Figure
/// or slot addresses cannot construct this request.
#[doc(hidden)]
pub struct AppControlFocusRequest {
    selection: GraphicsPropertySelection,
    slot: u32,
    runtime: RuntimeContextLocalId,
    generation: CancellationToken,
    host: Weak<dyn RuntimeGraphicsPresentationService>,
    operation: Rc<()>,
    _arguments: BuiltinArguments,
}

/// A single observed focus result, bound to the request and its renderer's
/// acknowledged input region. It is not a keyboard event or callback grant.
#[doc(hidden)]
pub struct AppControlFocusReceipt {
    operation: Rc<()>,
    presented: PresentedAppControlInput,
}

impl AppControlFocusRequest {
    pub(super) fn prepare(
        runtime: &RuntimeContext,
        arguments: BuiltinArguments,
        host: &Rc<dyn RuntimeGraphicsPresentationService>,
    ) -> BuiltinResult<Self> {
        let Some(Value::HandleObject(handle)) = arguments.first() else {
            return Err(failure(NAME, "focus requires an issued UIControl handle"));
        };
        if arguments.len() != 1 || handle.class_name != runmat_types::standard::UI_CONTROL {
            return Err(failure(NAME, "focus requires one issued UIControl handle"));
        }
        let selection =
            crate::builtins::plotting::properties::select_graphics_property(&arguments[0], NAME)?
                .ok_or_else(|| failure(NAME, "focus requires a live UIControl"))?;
        let GraphicsReceiverKind::AppControl { slot, .. } = selection.receiver().kind() else {
            return Err(failure(NAME, "focus requires a live UIControl"));
        };
        let request = Self {
            selection,
            slot,
            runtime: runtime.local_identity(),
            generation: runtime.cancellation(),
            host: Rc::downgrade(host),
            operation: Rc::new(()),
            _arguments: arguments,
        };
        request.check(runtime)?;
        Ok(request)
    }

    pub fn original_control(&self) -> &GraphicsReceiverRef {
        self.selection.receiver()
    }

    pub fn parent_scene(&self) -> (&GraphicsReceiverRef, &GraphicsSceneLease) {
        (
            self.selection.figure_receiver(),
            self.selection.scene_lease(),
        )
    }

    /// Recheck before entering the physical input owner, after focus is
    /// observed, and before the caller accepts the receipt.
    pub fn check(&self, runtime: &RuntimeContext) -> BuiltinResult<()> {
        if self.runtime != runtime.local_identity()
            || !self.generation.same_generation(&runtime.cancellation())
            || !self.host.upgrade().is_some_and(|selected| {
                runtime
                    .service_ports()
                    .graphics_presentation()
                    .is_some_and(|current| Rc::ptr_eq(&selected, current))
            })
        {
            return Err(failure(
                NAME,
                "the original focus invocation or host retired",
            ));
        }
        CoordinateWork::admit(Some(runtime), NAME)?;
        let guard = registry();
        let state = self
            .selection
            .validate(&guard)
            .map_err(|error| map_figure_error(NAME, error))?;
        let slot = owned_slot(runtime, &self.selection, state, NAME)?;
        let entry = &state.app_controls[&slot];
        let frames = state.figure.app_control_frames();
        if entry.class != runmat_types::standard::UI_CONTROL
            || !entry.is_live_receiver(self.selection.receiver())
            || !state.figure.visible
            || !visible_in_hierarchy(frames, slot)
            || !frames
                .iter()
                .any(|frame| frame.slot == slot && frame.enabled)
        {
            return Err(failure(NAME, "the selected UIControl cannot receive focus"));
        }
        Ok(())
    }

    /// The selected presenter calls this only after observing actual native
    /// or browser keyboard focus on this original widget. Region evidence
    /// alone does not instruct a presenter to move focus.
    pub fn acknowledge_focused(
        &self,
        runtime: &RuntimeContext,
        observed_control: &GraphicsReceiverRef,
        presented: PresentedAppControlInput,
    ) -> BuiltinResult<AppControlFocusReceipt> {
        self.check(runtime)?;
        let (figure, scene) = self.parent_scene();
        if !self.original_control().shares_lease(observed_control)
            || !presented.matches(figure, scene, self.slot)
        {
            return Err(failure(
                NAME,
                "the host acknowledged a different control or scene",
            ));
        }
        Ok(AppControlFocusReceipt {
            operation: self.operation.clone(),
            presented,
        })
    }

    fn finish(
        &self,
        runtime: &RuntimeContext,
        receipt: AppControlFocusReceipt,
    ) -> BuiltinResult<()> {
        self.check(runtime)?;
        let (figure, scene) = self.parent_scene();
        if !Rc::ptr_eq(&self.operation, &receipt.operation)
            || !receipt.presented.matches(figure, scene, self.slot)
        {
            return Err(failure(
                NAME,
                "the focus acknowledgement is no longer current",
            ));
        }
        Ok(())
    }
}

impl RuntimeContext {
    /// Stage the no-output form through the selected graphics host. No
    /// language registration or fallback presenter is installed here.
    #[doc(hidden)]
    pub async fn focus_selected_classic_control_arguments(
        &self,
        arguments: BuiltinArguments,
        requested_outputs: usize,
    ) -> BuiltinResult<()> {
        if requested_outputs != 0 {
            return Err(failure(NAME, "focusing a UIControl returns no output"));
        }
        let host = self
            .service_ports()
            .require_graphics_presentation(NAME)
            .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
        let request = AppControlFocusRequest::prepare(self, arguments, host)?;
        let future = host.prepare_app_control_focus(self, &request)?;
        let mut future = std::pin::pin!(future);
        let receipt = await_cancellable_with_token(
            &request.generation,
            self.scope(poll_fn(|cx| {
                if let Err(error) = request.check(self) {
                    return Poll::Ready(Err(error));
                }
                future.as_mut().poll(cx)
            })),
        )
        .await
        .map_err(|error| error.into_runtime_error_in_context(Some(self)))??;
        request.finish(self, receipt)
    }
}
