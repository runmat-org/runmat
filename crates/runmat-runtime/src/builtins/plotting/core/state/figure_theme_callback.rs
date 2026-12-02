//! Figure ThemeChangedFcn. The callback lives on the Figure's own state, next
//! to its UserData, and runs after a theme edit changes the light or dark
//! palette the Figure shows. The callback receives the Figure and a
//! ThemeChangedData event with Theme, PreviousTheme, Source and EventName.

use super::axes_language::LifecycleAction;
use super::*;
use crate::builtins::plotting::figure::theme;
use crate::context::RuntimeContext;
use runmat_plot::styling::FigureThemeMode;
use runmat_value::Value;

const NAME: &str = "ThemeChangedFcn";
const SOURCE_LABEL: &str = "<figure ThemeChangedFcn>";
const EVENT_CLASS: &str = "matlab.ui.eventdata.ThemeChangedData";

/// A prepared ThemeChangedFcn value; `None` inside clears the callback.
pub(crate) struct ThemeChangedCallback(Option<LifecycleAction>);

impl std::fmt::Debug for ThemeChangedCallback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("ThemeChangedCallback")
            .field(&self.0.is_some())
            .finish()
    }
}

impl ThemeChangedCallback {
    /// Move the callback into a Figure that is being published.
    pub(super) fn install(self, state: &mut FigureState) {
        state.theme_changed = self.0;
    }

    /// Prepare a function handle, cell callback or command text for the
    /// active Runtime. An empty value ('' or []) clears the callback.
    pub(crate) fn prepare(value: &Value, builtin: &'static str) -> BuiltinResult<Self> {
        let runtime = crate::context::legacy::active();
        let Some(runtime) = runtime.as_ref() else {
            let empty = matches!(value, Value::Tensor(tensor) if tensor.is_empty())
                || crate::builtins::plotting::style::value_as_string(value)
                    .ok()
                    .flatten()
                    .is_some_and(|text| text.is_empty());
            return if empty {
                Ok(Self(None))
            } else {
                Err(crate::builtins::plotting::plotting_error(
                    builtin,
                    format!("{builtin}: ThemeChangedFcn requires a Runtime"),
                ))
            };
        };
        LifecycleAction::prepare_optional(runtime, value, NAME, SOURCE_LABEL).map(Self)
    }
}

/// Store a prepared ThemeChangedFcn on the Figure. The replaced callback is
/// released after the registry lock is gone.
pub(crate) fn set_figure_theme_changed_for_property(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    callback: ThemeChangedCallback,
) -> Result<(), FigureError> {
    // `_` releases the replaced callback here, after the registry lock.
    let (_, figure_clone) = with_figure_mut_for_property(property, handle, |state| {
        std::mem::replace(&mut state.theme_changed, callback.0)
    })?;
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok(())
}

/// The authored ThemeChangedFcn value, read in the active Runtime.
pub(super) fn authored(state: &FigureState) -> BuiltinResult<Value> {
    match (&state.theme_changed, crate::context::legacy::active()) {
        // An unset callback reads as MATLAB's '' (0x0).
        (None, _) => runmat_value::CharArray::from_unicode_scalars(Vec::new(), 0, 0)
            .map(Value::CharArray)
            .map_err(|cause| crate::builtins::plotting::plotting_error(NAME, cause)),
        (Some(action), Some(runtime)) => action.authored(&runtime),
        (Some(_), None) => Err(crate::builtins::plotting::plotting_error(
            NAME,
            "ThemeChangedFcn readback requires its Runtime",
        )),
    }
}

/// The light or dark palette the Figure shows now. Capture it before a
/// theme edit and pass it to [`run_theme_changed`] after the edit.
pub(crate) fn figure_palette(handle: FigureHandle) -> Option<FigureThemeMode> {
    let mode = registry().figures.get(&handle)?.figure.theme_mode;
    Some(theme::effective(mode))
}

/// Run the Figure's ThemeChangedFcn when its palette differs from
/// `previous`. Setting the theme the Figure already shows runs nothing.
pub(crate) async fn run_theme_changed(
    runtime: &RuntimeContext,
    handle: FigureHandle,
    previous: FigureThemeMode,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let (mode, action, receiver) = {
        let guard = registry();
        let Some(state) = guard.figures.get(&handle) else {
            return Ok(());
        };
        let Some(action) = state.theme_changed.clone() else {
            return Ok(());
        };
        let Some(receiver) = state.figure_receiver.clone() else {
            return Ok(());
        };
        (state.figure.theme_mode, action, receiver)
    };
    let current = theme::effective(mode);
    if current == previous {
        return Ok(());
    }
    let event: &dyn Fn(&RuntimeContext, &Value) -> BuiltinResult<crate::execution::RootedValue> =
        &move |runtime: &RuntimeContext, source: &Value| {
            let mut event =
                runmat_value::UnboundedObjectBuilder::with_property_capacity(EVENT_CLASS, 4);
            event.insert("Theme".into(), theme::value(current));
            event.insert("PreviousTheme".into(), theme::value(previous));
            event.insert("Source".into(), source.clone());
            event.insert(
                "EventName".into(),
                Value::CharArray(runmat_value::CharArray::new_row("ThemeChanged")),
            );
            crate::execution::RootedValue::in_context(Value::Object(event.finish()), runtime)
        };
    action
        .invoke_with_event(runtime, &receiver, Some(event), |guard, selection| {
            selection
                .validate(guard)
                .map(|_| ())
                .map_err(|cause| map_figure_error(builtin, cause))
        })
        .await
}

/// Host palette changes. A Figure with ThemeMode 'auto' shows the host
/// palette, so a host change of that palette is a theme change the Figure
/// did not make itself. The host raises one request per such Figure through
/// the session's graphics callback queue, and ThemeChangedFcn runs when the
/// session processes the queue, as a button press callback does.
#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
pub(crate) mod host {
    use super::*;
    use crate::context::GraphicsCallbackDisposition;
    use crate::context::{
        GraphicsCallbackHostEvent, GraphicsCallbackHostTicket, GraphicsCallbackIngress,
        GraphicsCallbackKind, GraphicsCallbackResult, GraphicsCallbackRolePayload,
        GraphicsSelectedBoundCallbackResponder,
    };
    use futures::FutureExt as _;
    use runmat_value::GraphicsReceiverKind;
    use std::rc::Rc;

    const KIND: GraphicsCallbackKind = GraphicsCallbackKind::FigureThemeChanged;

    /// The Figure's queue claim. Dropping it revokes the claim and retires
    /// any request that has not started.
    pub(crate) struct ThemeHostClaim {
        ingress: GraphicsCallbackIngress,
        /// The palette the Figure showed before the first host change that
        /// has not run its callback yet.
        previous: Option<FigureThemeMode>,
        /// Requests the queue holds; a started or settled request is pruned.
        tickets: Vec<GraphicsCallbackHostTicket>,
    }

    impl Drop for ThemeHostClaim {
        fn drop(&mut self) {
            self.ingress.revoke();
        }
    }

    impl ThemeHostClaim {
        /// True while one request is queued and has not started.
        fn has_queued_request(&mut self) -> bool {
            self.tickets.retain_mut(|ticket| {
                ticket.disposition() == GraphicsCallbackDisposition::NotPublished
                    && ticket.now_or_never().is_none()
            });
            !self.tickets.is_empty()
        }
    }

    /// Register (or clear) the Figure's queue claim after its
    /// ThemeChangedFcn changed or the Figure was published with one. A
    /// session without a callback queue never presents a host palette.
    pub(crate) fn sync_theme_host_request(
        runtime: &RuntimeContext,
        handle: FigureHandle,
        builtin: &'static str,
    ) -> BuiltinResult<()> {
        let (callable, receiver) = {
            let guard = registry();
            let Some(state) = guard.figures.get(&handle) else {
                return Ok(());
            };
            (
                state
                    .theme_changed
                    .as_ref()
                    .is_some_and(LifecycleAction::is_callable),
                state.figure_receiver.clone(),
            )
        };
        let Some(receiver) = receiver else {
            return Ok(());
        };
        let Some(queue) = runtime
            .service_ports()
            .graphics_callback_queue()
            .and_then(|queue| queue.upgrade())
        else {
            return Ok(());
        };
        let take_claim = |claim: Option<ThemeHostClaim>| -> BuiltinResult<Option<ThemeHostClaim>> {
            let mut guard = registry();
            let state = guard
                .figures
                .get_mut(&handle)
                .filter(|state| {
                    state
                        .figure_receiver
                        .as_ref()
                        .is_some_and(|owner| owner.shares_lease(&receiver))
                })
                .ok_or_else(|| {
                    crate::builtins::plotting::plotting_error(builtin, "Figure retired")
                })?;
            Ok(std::mem::replace(&mut state.theme_host, claim))
        };
        if !callable {
            let old = take_claim(None)?;
            queue.clear_graphics_property_response(&receiver, KIND);
            drop(old);
            return Ok(());
        }
        let responder: Rc<GraphicsSelectedBoundCallbackResponder> =
            Rc::new(|runtime, _event, payload| {
                Box::pin(async move { respond(&runtime, payload).await })
            });
        let old = queue.replace_selected_property_transaction(
            runtime.clone(),
            receiver.clone(),
            KIND,
            responder,
            |ingress| {
                take_claim(Some(ThemeHostClaim {
                    ingress,
                    previous: None,
                    tickets: Vec::new(),
                }))
            },
        )?;
        drop(old);
        Ok(())
    }

    /// Move this session's Figure claims to the runtime's current callback
    /// queue. A session that replaces its queue (a canvas attached or
    /// detached in a browser session) calls this once the new queue is
    /// selected, so a ThemeChangedFcn set earlier keeps running on host
    /// palette changes. Figures whose ThemeChangedFcn belongs to another or
    /// an ended session keep their own claims: the plot registry is shared
    /// by every session on the thread, and this queue runs only its own
    /// session's callbacks.
    pub(crate) fn sync_all_theme_host_requests(runtime: &RuntimeContext) -> BuiltinResult<()> {
        let handles: Vec<FigureHandle> = {
            let guard = registry();
            guard
                .figures
                .iter()
                .filter(|(_, state)| {
                    state
                        .theme_changed
                        .as_ref()
                        .is_some_and(|action| action.is_callable() && action.belongs_to(runtime))
                })
                .map(|(handle, _)| *handle)
                .collect()
        };
        for handle in handles {
            sync_theme_host_request(runtime, handle, NAME)?;
        }
        Ok(())
    }

    /// Run ThemeChangedFcn for one queued host palette change. The Figure's
    /// palette is compared again here: a change the host reverted before the
    /// session ran the request runs nothing.
    async fn respond(
        runtime: &RuntimeContext,
        payload: GraphicsCallbackRolePayload,
    ) -> BuiltinResult<GraphicsCallbackResult> {
        let GraphicsCallbackRolePayload::FigureTheme { figure, .. } = payload else {
            return Err(crate::builtins::plotting::plotting_error(
                NAME,
                "expected the Figure of a host palette change",
            ));
        };
        let GraphicsReceiverKind::Figure { figure: number } = figure.kind() else {
            return Err(crate::builtins::plotting::plotting_error(
                NAME,
                "expected the Figure of a host palette change",
            ));
        };
        let handle = FigureHandle::from(number);
        let previous = {
            let mut guard = registry();
            guard
                .figures
                .get_mut(&handle)
                .and_then(|state| state.theme_host.as_mut())
                .and_then(|claim| claim.previous.take())
        };
        if let Some(previous) = previous {
            run_theme_changed(runtime, handle, previous, NAME).await?;
        }
        Ok(GraphicsCallbackResult::Completed)
    }

    /// The host palette changed from `previous` to `current` (each light or
    /// dark). Queue one ThemeChangedFcn request for every Figure with
    /// ThemeMode 'auto' and a callback. Several changes before the session
    /// runs the request share it, with the palette shown before the first.
    pub(crate) fn request_host_palette_changed(
        previous: FigureThemeMode,
        current: FigureThemeMode,
    ) {
        if previous == current {
            return;
        }
        let mut guard = registry();
        for (handle, state) in guard.figures.iter_mut() {
            if !state.figure.theme_mode.is_auto() {
                continue;
            }
            let Some(receiver) = state.figure_receiver.clone() else {
                continue;
            };
            let scene = state.scene_lease.clone();
            let Some(claim) = state.theme_host.as_mut() else {
                continue;
            };
            claim.previous.get_or_insert(previous);
            if claim.has_queued_request() {
                continue;
            }
            let event = GraphicsCallbackHostEvent {
                figure: handle.as_u32(),
                kind: KIND,
                position: None,
            };
            let payload = GraphicsCallbackRolePayload::FigureTheme {
                figure: receiver,
                scene,
            };
            match claim.ingress.request_bound(event, payload) {
                Ok(ticket) => claim.tickets.push(ticket),
                Err(error) => log::warn!(
                    "ThemeChangedFcn for figure {} was not queued after a host palette change: {:?}",
                    handle.as_u32(),
                    error.failure
                ),
            }
        }
    }
}
