use std::rc::Rc;

#[cfg(runmat_core_surface_host)]
use runmat_runtime::context::{FigureInspectorSnapshot, WebContextPopupPresentation};
use runmat_runtime::context::{RuntimeGraphicsPresentationService, RuntimeHostService};

use super::RunMatSession;

/// Input-only view of the foreground Browser invocation. Retaining a view
/// cannot retain the Runtime or keep its command alive.
#[cfg(runmat_core_surface_host)]
#[doc(hidden)]
#[derive(Clone)]
pub struct WebAppExecutionInput(std::rc::Weak<WebAppExecutionInputOwner>);

#[cfg(runmat_core_surface_host)]
pub(super) struct WebAppExecutionInputOwner {
    runtime: runmat_runtime::context::RuntimeContext,
    ingress: runmat_runtime::context::GraphicsCallbackExecutionIngress,
    presentation: Rc<dyn RuntimeGraphicsPresentationService>,
}

#[cfg(runmat_core_surface_host)]
pub(super) type WebAppExecutionInputPublisher = Box<dyn FnOnce(WebAppExecutionInput)>;

#[cfg(runmat_core_surface_host)]
impl WebAppExecutionInputOwner {
    pub(super) fn publish(
        runtime: runmat_runtime::context::RuntimeContext,
        ingress: runmat_runtime::context::GraphicsCallbackExecutionIngress,
        publish: WebAppExecutionInputPublisher,
    ) -> Result<Rc<Self>, runmat_runtime::RuntimeError> {
        let presentation = runtime
            .service_ports()
            .select_web_app_execution_input(&runtime, &ingress)?;
        let owner = Rc::new(Self {
            runtime,
            ingress,
            presentation,
        });
        publish(WebAppExecutionInput(Rc::downgrade(&owner)));
        Ok(owner)
    }
}

#[cfg(runmat_core_surface_host)]
impl Drop for WebAppExecutionInputOwner {
    fn drop(&mut self) {
        self.presentation
            .retire_web_app_execution_input(&self.ingress);
    }
}

#[cfg(runmat_core_surface_host)]
pub enum WebAppInputEffect {
    Action(bool),
    Context(WebContextPopupPresentation),
}

#[cfg(runmat_core_surface_host)]
impl WebAppInputEffect {
    pub fn applied(&self) -> bool {
        matches!(self, Self::Action(true) | Self::Context(_))
    }
}

#[cfg(runmat_core_surface_host)]
impl WebAppExecutionInput {
    fn selected(&self) -> Result<Rc<WebAppExecutionInputOwner>, runmat_runtime::RuntimeError> {
        self.0
            .upgrade()
            .filter(|owner| !owner.runtime.is_cancelled())
            .ok_or_else(|| {
                runmat_runtime::build_runtime_error(
                    "the selected Browser input execution has retired",
                )
                .with_identifier("RunMat:graphics:WebInputExecutionRetired")
                .build()
            })
    }

    pub fn surface_epoch(&self, surface: u32) -> Result<u32, runmat_runtime::RuntimeError> {
        let owner = self.selected()?;
        owner
            .presentation
            .web_app_execution_input_epoch(&owner.runtime, surface, &owner.ingress)
    }

    pub async fn handle(
        &self,
        surface: u32,
        epoch: u32,
        event: runmat_runtime::context::WebGraphicsInputEvent,
    ) -> Result<bool, runmat_runtime::RuntimeError> {
        self.handle_with_presentation(surface, epoch, event)
            .await
            .map(|effect| effect.applied())
    }

    pub async fn handle_with_presentation(
        &self,
        surface: u32,
        epoch: u32,
        event: runmat_runtime::context::WebGraphicsInputEvent,
    ) -> Result<WebAppInputEffect, runmat_runtime::RuntimeError> {
        use futures::future::{select, Either};
        use runmat_runtime::context::{WebContextLinePickingResult, WebGraphicsInputRequest};
        use std::task::Poll;
        let (input, retirement) = {
            let owner = self.selected()?;
            let input = owner.presentation.request_web_app_execution_input(
                &owner.runtime,
                surface,
                epoch,
                event,
                &owner.ingress,
            )?;
            (input, owner.ingress.retirement())
        };
        let settle = async {
            let opening = match input {
                WebGraphicsInputRequest::NoCallback => return Ok(WebAppInputEffect::Action(false)),
                WebGraphicsInputRequest::ContextPresented(popup) => {
                    return Ok(WebAppInputEffect::Context(*popup))
                }
                WebGraphicsInputRequest::Callback(ticket) => {
                    return settle_web_app_input(ticket)
                        .await
                        .map(WebAppInputEffect::Action);
                }
                WebGraphicsInputRequest::ContextOpening(opening) => opening,
                WebGraphicsInputRequest::ContextPicking(pending) => {
                    let picked = std::future::poll_fn(|cx| {
                        let owner = self.selected()?;
                        owner
                            .presentation
                            .poll_web_context_line(
                                &owner.runtime,
                                surface,
                                epoch,
                                &pending,
                                Some(&owner.ingress),
                                cx,
                            )
                            .map_or_else(|e| Poll::Ready(Err(e)), |receipt| receipt.map(Ok))
                    })
                    .await?;
                    match picked {
                        WebContextLinePickingResult::Settled(painted) => {
                            return Ok(WebAppInputEffect::Action(painted))
                        }
                        WebContextLinePickingResult::Opening(opening) => opening,
                    }
                }
            };
            // The weak input view only observes the original ticket. The
            // running command alone drives the callback queue.
            std::future::poll_fn(|cx| {
                let owner = self.selected()?;
                owner
                    .presentation
                    .poll_web_context_opening(
                        &owner.runtime,
                        surface,
                        epoch,
                        &opening,
                        Some(&owner.ingress),
                        true,
                        cx,
                    )
                    .map_or_else(|e| Poll::Ready(Err(e)), |receipt| receipt.map(Ok))
            })
            .await
            .map(|popup| popup.map_or(WebAppInputEffect::Action(false), WebAppInputEffect::Context))
        };
        futures::pin_mut!(settle, retirement);
        match select(settle, retirement).await {
            Either::Left((result, _)) => result,
            Either::Right(((), _)) => Err(runmat_runtime::build_runtime_error(
                "the selected Browser input execution has retired",
            )
            .with_identifier("RunMat:graphics:WebInputExecutionRetired")
            .build()),
        }
    }

    pub fn retirement(
        &self,
    ) -> Result<impl std::future::Future<Output = ()> + 'static, runmat_runtime::RuntimeError> {
        Ok(self.selected()?.ingress.retirement())
    }

    pub fn begin_editor(
        &self,
        surface: u32,
        epoch: u32,
        point: [f32; 2],
    ) -> Result<Option<runmat_runtime::context::WebAppEditorFocus>, runmat_runtime::RuntimeError>
    {
        let owner = self.selected()?;
        owner.presentation.begin_web_app_execution_editor(
            &owner.runtime,
            surface,
            epoch,
            point,
            &owner.ingress,
        )
    }

    pub async fn handle_editor(
        &self,
        surface: u32,
        epoch: u32,
        generation: u32,
        event: runmat_runtime::context::WebAppEditorInput,
    ) -> Result<Option<runmat_value::GraphicsAppEditorOutcome>, runmat_runtime::RuntimeError> {
        let terminal = web_editor_is_terminal(&event);
        let ticket = {
            let owner = self.selected()?;
            owner.presentation.request_web_app_execution_editor(
                &owner.runtime,
                surface,
                epoch,
                generation,
                event,
                &owner.ingress,
            )?
        };
        // The weak input view and the ticket cannot keep the foreground
        // owner alive, or independently process its callback queue.
        let Some(ticket) = ticket else {
            return Ok(None);
        };
        settle_web_app_editor(ticket, terminal).await
    }
}

#[cfg(runmat_core_surface_host)]
async fn settle_web_app_input(
    ticket: runmat_runtime::context::GraphicsCallbackHostTicket,
) -> Result<bool, runmat_runtime::RuntimeError> {
    use runmat_runtime::{build_runtime_error, context::GraphicsCallbackResult};
    match ticket.await {
        Ok(GraphicsCallbackResult::Completed) => Ok(true),
        Ok(_) => {
            Err(build_runtime_error("selected app gesture returned another callback kind").build())
        }
        Err(cause) => Err(build_runtime_error(format!(
            "selected app gesture did not complete: {cause:?}"
        ))
        .build()),
    }
}

#[cfg(runmat_core_surface_host)]
fn web_editor_is_terminal(event: &runmat_runtime::context::WebAppEditorInput) -> bool {
    matches!(
        event,
        runmat_runtime::context::WebAppEditorInput::Commit { .. }
    )
}

#[cfg(runmat_core_surface_host)]
async fn settle_web_app_editor(
    ticket: runmat_runtime::context::GraphicsCallbackHostTicket,
    terminal: bool,
) -> Result<Option<runmat_value::GraphicsAppEditorOutcome>, runmat_runtime::RuntimeError> {
    use runmat_runtime::{build_runtime_error, context::GraphicsCallbackResult};
    match ticket.await {
        Ok(GraphicsCallbackResult::AppEditor(outcome)) if terminal != outcome.is_draft() => {
            Ok(Some(outcome))
        }
        Ok(_) => Err(build_runtime_error("selected editor returned another callback kind").build()),
        Err(cause) => {
            Err(build_runtime_error(format!("selected editor did not complete: {cause:?}")).build())
        }
    }
}

impl RunMatSession {
    /// Explicit same-worker host selection. The application must have already
    /// bound this exact live surface to a typed Figure. Reset never rebinds it.
    #[cfg(runmat_core_surface_host)]
    pub fn attach_web_graphics_surface(
        &mut self,
        surface: u32,
        gui: &runmat_config::runtime::GuiConfig,
    ) -> Result<(), runmat_runtime::RuntimeError> {
        let port = runmat_runtime::builtins::plotting::web::capture_surface_presentation_port(
            &self.runtime_context,
            surface,
        )?;
        self.install_web_graphics_port(port, gui)
    }

    /// Select an existing, owned unbound canvas for one new App Figure.
    #[cfg(runmat_core_surface_host)]
    pub fn reserve_web_graphics_surface(
        &mut self,
        surface: u32,
        gui: &runmat_config::runtime::GuiConfig,
    ) -> Result<(), runmat_runtime::RuntimeError> {
        let port =
            runmat_runtime::builtins::plotting::web::reserve_fresh_surface_presentation_port(
                &self.runtime_context,
                surface,
            )?;
        self.install_web_graphics_port(port, gui)
    }

    #[cfg(runmat_core_surface_host)]
    fn install_web_graphics_port(
        &mut self,
        port: runmat_runtime::builtins::plotting::web::WebSurfacePresentationPort,
        gui: &runmat_config::runtime::GuiConfig,
    ) -> Result<(), runmat_runtime::RuntimeError> {
        self.install_web_graphics_owner(gui, move |runtime, queue, limit| {
            runmat_runtime::context::WebGraphicsAttachment::new(runtime, port, queue, limit)
        })
    }

    /// Install an inert selected host for future app Figure requests on this
    /// session's own worker. It does not select or mount a canvas.
    #[cfg(runmat_core_surface_host)]
    pub fn install_lazy_web_app_surface_opener(
        &mut self,
        opener: runmat_runtime::context::WebAppSurfaceOpener,
        mode: runmat_runtime::context::WebAppSurfaceMode,
        staged_edit_fields: bool,
        gui: &runmat_config::runtime::GuiConfig,
    ) -> Result<(), runmat_runtime::RuntimeError> {
        if self
            .runtime_context
            .service_ports()
            .graphics_presentation()
            .is_some()
        {
            return Err(runmat_runtime::build_runtime_error(
                "cannot replace an active graphics presentation with a lazy app opener",
            )
            .build());
        }
        self.install_web_graphics_owner(gui, move |runtime, queue, limit| {
            runmat_runtime::context::WebGraphicsAttachment::new_lazy(
                runtime,
                opener,
                mode,
                staged_edit_fields,
                queue,
                limit,
            )
        })
    }

    #[cfg(runmat_core_surface_host)]
    fn install_web_graphics_owner(
        &mut self,
        gui: &runmat_config::runtime::GuiConfig,
        attachment: impl FnOnce(
            &runmat_runtime::context::RuntimeContext,
            runmat_runtime::context::WeakRuntimeGraphicsCallbackQueue,
            std::num::NonZeroUsize,
        ) -> Result<
            runmat_runtime::context::WebGraphicsAttachment,
            runmat_runtime::RuntimeError,
        >,
    ) -> Result<(), runmat_runtime::RuntimeError> {
        use runmat_runtime::context::RuntimeGraphicsCallbackQueue;
        let queue = RuntimeGraphicsCallbackQueue::new_for_selected(
            &self.runtime_context,
            gui.maximum_pending_callbacks,
            gui.maximum_callback_registrations,
        );
        let presentation: Rc<dyn RuntimeGraphicsPresentationService> = Rc::new(attachment(
            &self.runtime_context,
            queue.downgrade(),
            gui.maximum_snapshot_bytes,
        )?);
        let ports = self
            .runtime_context
            .service_ports()
            .clone()
            .with_graphics_callback_queue(queue.downgrade())
            .with_graphics_presentation(presentation.clone());
        let staged = self.runtime_context.clone().with_service_ports(ports);
        if let Err(error) = queue.install_retained_graphics_properties(&staged) {
            presentation.retire();
            queue.close();
            return Err(error);
        }
        let previous = self.runtime_context.service_ports().clone();
        let previous_queue = self.graphics_callbacks.replace(queue);
        self.runtime_context = staged;
        previous.retire_graphics_presentation();
        if let Some(previous) = previous_queue {
            previous.close();
        }
        Ok(())
    }

    /// Detach the canvas host. The session keeps a callback queue of its own
    /// (see `install_web_session_graphics_callbacks`), so host requests such
    /// as ThemeChangedFcn after a host palette change still run at `drawnow`.
    #[cfg(runmat_core_surface_host)]
    pub fn detach_web_graphics_surface(
        &mut self,
        gui: &runmat_config::runtime::GuiConfig,
    ) -> Result<(), runmat_runtime::RuntimeError> {
        self.retire_graphics_host();
        self.graphics_callbacks.take();
        runmat_runtime::context::host_allocation::require_unbounded_workspace(
            Some(&self.runtime_context),
            "detach web graphics",
            "service snapshot replacement requires unrestricted workspace",
        )?;
        let ports = self
            .runtime_context
            .service_ports()
            .clone()
            .without_graphics_presentation();
        self.runtime_context = self.runtime_context.clone().with_service_ports(ports);
        self.install_web_session_graphics_callbacks(gui)
    }

    /// Give a browser session with no attached canvas its own graphics
    /// callback queue. Host requests (a host palette change for a
    /// ThemeMode 'auto' Figure with a ThemeChangedFcn) queue here and run
    /// when `drawnow` flushes through the headless presenter. Attaching a
    /// canvas replaces this queue with the canvas host's queue; detaching
    /// installs a fresh one. Retained Figure callbacks move to each new queue.
    #[cfg(runmat_core_surface_host)]
    pub fn install_web_session_graphics_callbacks(
        &mut self,
        gui: &runmat_config::runtime::GuiConfig,
    ) -> Result<(), runmat_runtime::RuntimeError> {
        use runmat_runtime::context::RuntimeGraphicsCallbackQueue;
        if self
            .runtime_context
            .service_ports()
            .graphics_presentation()
            .is_some()
        {
            return Err(runmat_runtime::build_runtime_error(
                "a session callback queue cannot replace an attached graphics host's queue",
            )
            .build());
        }
        let queue = RuntimeGraphicsCallbackQueue::new_for_selected(
            &self.runtime_context,
            gui.maximum_pending_callbacks,
            gui.maximum_callback_registrations,
        );
        let ports = self
            .runtime_context
            .service_ports()
            .clone()
            .with_graphics_callback_queue(queue.downgrade());
        let staged = self.runtime_context.clone().with_service_ports(ports);
        queue.install_retained_graphics_properties(&staged)?;
        let previous_queue = self.graphics_callbacks.replace(queue);
        self.runtime_context = staged;
        if let Some(previous) = previous_queue {
            previous.close();
        }
        Ok(())
    }

    /// Release one selected Browser surface without changing the session's
    /// graphics services or the execution's shared callback queue.
    #[cfg(runmat_core_surface_host)]
    pub fn retire_web_app_surface(
        &self,
        surface: u32,
        attachment_epoch: u32,
    ) -> Result<(), runmat_runtime::RuntimeError> {
        self.runtime_context
            .service_ports()
            .require_graphics_presentation("retire app surface")
            .map_err(runmat_runtime::context::RuntimeCapabilityError::into_runtime_error)?
            .retire_web_app_surface(&self.runtime_context, surface, attachment_epoch)
    }

    /// Used by the same-worker SDK while it owns this session's foreground
    /// slot. Never run an independent drain concurrently with that caller.
    #[cfg(runmat_core_surface_host)]
    pub fn web_app_input_epoch(&self, surface: u32) -> Result<u32, runmat_runtime::RuntimeError> {
        self.runtime_context
            .service_ports()
            .require_graphics_presentation("selected app input")
            .map_err(runmat_runtime::context::RuntimeCapabilityError::into_runtime_error)?
            .web_app_input_epoch(&self.runtime_context, surface)
    }

    #[cfg(runmat_core_surface_host)]
    pub fn read_web_figure_inspector(
        &self,
        surface: u32,
        attachment_epoch: u32,
    ) -> Result<FigureInspectorSnapshot, runmat_runtime::RuntimeError> {
        self.runtime_context
            .read_web_figure_inspector(surface, attachment_epoch)
    }

    /// Apply one Property Inspector edit from the session owner's panel
    /// while the session is idle. `set` runs on every object the last
    /// `inspect` showed; the result is the refreshed rows for the panel.
    pub async fn apply_property_inspector_edit(
        &self,
        property: &str,
        value: runmat_value::Value,
    ) -> Result<Vec<runmat_runtime::context::PropertyInspectorRow>, runmat_runtime::RuntimeError>
    {
        self.runtime_context
            .apply_property_inspector_edit(property, value)
            .await
    }

    /// Text the surface's focused edit field copied or cut during the last
    /// input, for the host to put on its clipboard. A cut has already
    /// removed the selection from the field.
    #[cfg(runmat_core_surface_host)]
    pub fn take_app_surface_copied_text(&self, surface: u32) -> Option<String> {
        runmat_runtime::builtins::plotting::take_surface_copied_text(surface)
    }

    #[cfg(runmat_core_surface_host)]
    pub async fn handle_web_app_input(
        &mut self,
        surface: u32,
        epoch: u32,
        event: runmat_runtime::context::WebGraphicsInputEvent,
    ) -> Result<bool, runmat_runtime::RuntimeError> {
        self.handle_web_app_input_with_presentation(surface, epoch, event)
            .await
            .map(|effect| effect.applied())
    }

    /// Handle one input on an idle app surface, run the callbacks it queued,
    /// and present the graphics they deferred.
    #[cfg(runmat_core_surface_host)]
    pub async fn handle_web_app_input_with_presentation(
        &mut self,
        surface: u32,
        epoch: u32,
        event: runmat_runtime::context::WebGraphicsInputEvent,
    ) -> Result<WebAppInputEffect, runmat_runtime::RuntimeError> {
        let effect = self.handle_idle_web_app_input(surface, epoch, event).await;
        self.flush_after_app_callback().await;
        effect
    }

    /// When an app callback returns, present the graphics it deferred, as
    /// MATLAB redraws when a callback returns. A callback that only re-plots
    /// (an app's draw function plotting into a `uiaxes`) stages its scene for
    /// the next flush. A failed flush leaves the callback's result unchanged.
    #[cfg(runmat_core_surface_host)]
    async fn flush_after_app_callback(&self) {
        if let Err(error) = self.flush_graphics().await {
            log::warn!("graphics flush after an app callback failed: {error}");
        }
    }

    #[cfg(runmat_core_surface_host)]
    async fn handle_idle_web_app_input(
        &mut self,
        surface: u32,
        epoch: u32,
        event: runmat_runtime::context::WebGraphicsInputEvent,
    ) -> Result<WebAppInputEffect, runmat_runtime::RuntimeError> {
        use runmat_runtime::{
            build_runtime_error,
            context::{WebContextLinePickingResult, WebGraphicsInputRequest},
        };
        let queue = self.graphics_callbacks.as_ref().ok_or_else(|| {
            build_runtime_error("selected app input has no callback queue").build()
        })?;
        let service = self
            .runtime_context
            .service_ports()
            .require_graphics_presentation("selected app input")
            .map_err(runmat_runtime::context::RuntimeCapabilityError::into_runtime_error)?;
        let mut input =
            service.request_web_app_input(&self.runtime_context, surface, epoch, event)?;
        let ticket = loop {
            match input {
                WebGraphicsInputRequest::NoCallback => return Ok(WebAppInputEffect::Action(false)),
                WebGraphicsInputRequest::ContextPresented(popup) => {
                    return Ok(WebAppInputEffect::Context(*popup))
                }
                WebGraphicsInputRequest::Callback(ticket) => break ticket,
                WebGraphicsInputRequest::ContextPicking(handle) => {
                    let runtime = &self.runtime_context;
                    let selected = runtime
                        .cpu_cooperation()
                        .await_cancellable(std::future::poll_fn(|cx| {
                            match service
                                .poll_web_context_line(runtime, surface, epoch, &handle, None, cx)
                            {
                                Ok(observed) => observed.map(Ok),
                                Err(error) => std::task::Poll::Ready(Err(error)),
                            }
                        }))
                        .await
                        .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))??;
                    match selected {
                        WebContextLinePickingResult::Settled(painted) => {
                            return Ok(WebAppInputEffect::Action(painted))
                        }
                        WebContextLinePickingResult::Opening(opening) => {
                            // Only now does the existing callback pump own a
                            // real request. Polling it before the GPU receipt
                            // would leave the later callback without a driver.
                            input = WebGraphicsInputRequest::ContextOpening(opening);
                        }
                    }
                }
                WebGraphicsInputRequest::ContextOpening(handle) => {
                    let result = queue.process().await;
                    let settled = std::future::poll_fn(|cx| {
                        match service.poll_web_context_opening(
                            &self.runtime_context,
                            surface,
                            epoch,
                            &handle,
                            None,
                            result.is_ok(),
                            cx,
                        ) {
                            Ok(poll) => poll.map(Ok),
                            Err(error) => std::task::Poll::Ready(Err(error)),
                        }
                    })
                    .await;
                    result?;
                    return settled.map(|popup| {
                        popup.map_or(WebAppInputEffect::Action(false), WebAppInputEffect::Context)
                    });
                }
            }
        };
        queue.process().await?;
        settle_web_app_input(ticket)
            .await
            .map(WebAppInputEffect::Action)
    }

    /// Resolve one real DOM editor focus against the selected canvas geometry.
    #[cfg(runmat_core_surface_host)]
    pub fn begin_web_app_editor(
        &self,
        surface: u32,
        epoch: u32,
        point: [f32; 2],
    ) -> Result<Option<runmat_runtime::context::WebAppEditorFocus>, runmat_runtime::RuntimeError>
    {
        self.runtime_context
            .service_ports()
            .require_graphics_presentation("selected app editor")
            .map_err(runmat_runtime::context::RuntimeCapabilityError::into_runtime_error)?
            .begin_web_app_editor(&self.runtime_context, surface, epoch, point)
    }

    /// Handle one DOM editor event and present the graphics its callbacks
    /// deferred.
    #[cfg(runmat_core_surface_host)]
    pub async fn handle_web_app_editor(
        &mut self,
        surface: u32,
        epoch: u32,
        generation: u32,
        event: runmat_runtime::context::WebAppEditorInput,
    ) -> Result<Option<runmat_value::GraphicsAppEditorOutcome>, runmat_runtime::RuntimeError> {
        let outcome = self
            .handle_idle_web_app_editor(surface, epoch, generation, event)
            .await;
        self.flush_after_app_callback().await;
        outcome
    }

    #[cfg(runmat_core_surface_host)]
    async fn handle_idle_web_app_editor(
        &mut self,
        surface: u32,
        epoch: u32,
        generation: u32,
        event: runmat_runtime::context::WebAppEditorInput,
    ) -> Result<Option<runmat_value::GraphicsAppEditorOutcome>, runmat_runtime::RuntimeError> {
        use runmat_runtime::build_runtime_error;
        let terminal = web_editor_is_terminal(&event);
        let queue = self.graphics_callbacks.as_ref().ok_or_else(|| {
            build_runtime_error("selected app editor has no callback queue").build()
        })?;
        let service = self
            .runtime_context
            .service_ports()
            .require_graphics_presentation("selected app editor")
            .map_err(runmat_runtime::context::RuntimeCapabilityError::into_runtime_error)?;
        let Some(ticket) = service.request_web_app_editor(
            &self.runtime_context,
            surface,
            epoch,
            generation,
            event,
        )?
        else {
            return Ok(None);
        };
        queue.process().await?;
        settle_web_app_editor(ticket, terminal).await
    }

    pub(super) fn retire_graphics_host(&self) {
        self.runtime_context
            .service_ports()
            .retire_graphics_presentation();
        if let Some(callbacks) = &self.graphics_callbacks {
            callbacks.close();
        }
    }
    /// Join an explicitly supplied local graphics host. Absence never gains
    /// ambient native authority, including process/remote worker construction.
    pub fn attach_graphics_host(
        &mut self,
        host: &SessionGraphicsHost,
    ) -> Result<(), runmat_runtime::RuntimeError> {
        match host {
            SessionGraphicsHost::Unavailable => {}
            #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
            SessionGraphicsHost::Native { opener, gui } => {
                let queue = runmat_runtime::context::RuntimeGraphicsCallbackQueue::new_for_selected(
                    &self.runtime_context,
                    gui.maximum_pending_callbacks,
                    gui.maximum_callback_registrations,
                );
                let presentation: Rc<dyn RuntimeGraphicsPresentationService> =
                    Rc::new(runmat_runtime::context::NativeGraphicsAttachment::new(
                        opener.clone(),
                        queue.downgrade(),
                        gui.maximum_windows,
                        gui.maximum_snapshot_bytes,
                        runmat_runtime::context::NativeWindowConfig {
                            width: gui.width,
                            height: gui.height,
                            vsync: gui.vsync,
                            maximized: gui.maximized,
                            ..Default::default()
                        },
                    )?);
                let ports = self
                    .runtime_context
                    .service_ports()
                    .clone()
                    .with_graphics_callback_queue(queue.downgrade())
                    .with_graphics_presentation(Rc::clone(&presentation));
                let staged = self.runtime_context.clone().with_service_ports(ports);
                if let Err(error) = queue.install_retained_graphics_properties(&staged) {
                    presentation.retire();
                    queue.close();
                    return Err(error);
                }
                let previous_presentation = self
                    .runtime_context
                    .service_ports()
                    .graphics_presentation()
                    .cloned();
                let previous_queue = self.graphics_callbacks.replace(queue);
                self.runtime_context = staged;
                if let Some(previous) = previous_presentation {
                    previous.retire();
                }
                if let Some(previous) = previous_queue {
                    previous.close();
                }
            }
        }
        Ok(())
    }

    /// Explicit host flush for command/idle boundaries, not an invented frame
    /// acknowledgment. The selected service owns the actual operation.
    pub async fn flush_graphics(&self) -> Result<(), runmat_runtime::RuntimeError> {
        use runmat_runtime::context::{
            GraphicsCallbackPolicy, GraphicsFlushRate, GraphicsFlushRequest,
        };
        if let Some(service) = self.runtime_context.service_ports().graphics_presentation() {
            let operation = service.prepare_flush_in_context(
                &self.runtime_context,
                GraphicsFlushRequest {
                    rate: GraphicsFlushRate::Immediate,
                    callbacks: GraphicsCallbackPolicy::Process,
                },
            )?;
            // Retain the canonical poll/drop authority without allocating a
            // second Box around the provider's already admitted operation.
            let operation = self
                .runtime_context
                .prepare_poll_scope()?
                .construct_result_unboxed(move |_| operation);
            #[cfg(not(target_arch = "wasm32"))]
            self.local_tasks.participate_foreground(operation).await??;
            #[cfg(target_arch = "wasm32")]
            operation.await?;
        }
        Ok(())
    }
    /// Install this session's application host, including document interaction.
    ///
    /// The host owns console forwarding, warnings and interactive input as well
    /// as document requests. Other runtime service ports remain unchanged. This
    /// does not grant Desktop capability; the embedding application separately
    /// declares the capabilities it actually supplies.
    pub fn install_host_service(&mut self, service: Rc<dyn RuntimeHostService>) {
        let ports = self
            .runtime_context
            .service_ports()
            .clone()
            .with_host(service);
        self.runtime_context = self.runtime_context.clone().with_service_ports(ports);
    }

    /// Select this session's secret store (getSecret family). Child sessions
    /// created afterwards inherit it.
    pub fn install_secret_vault(
        &mut self,
        vault: Rc<dyn runmat_runtime::context::RuntimeSecretVault>,
    ) {
        let ports = self
            .runtime_context
            .service_ports()
            .clone()
            .with_secret_vault(vault);
        self.runtime_context = self.runtime_context.clone().with_service_ports(ports);
    }

    /// Remove this session's secret store. Cluster runs call this before
    /// they install the server vault, so a run never reads the runner
    /// machine's credential store.
    pub fn clear_secret_vault(&mut self) {
        let ports = self
            .runtime_context
            .service_ports()
            .clone()
            .without_secret_vault();
        self.runtime_context = self.runtime_context.clone().with_service_ports(ports);
    }

    /// Answer the getSecret family from the RunMat Server account vault at
    /// `request_url` (see `runmat_runtime::context::ServerAccountSecretVault`).
    /// Requests run on the session's host driver.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn install_server_secret_vault(
        &mut self,
        request_url: &str,
        authority: runmat_runtime::context::ServerSecretVaultAuthority,
    ) -> Result<(), runmat_runtime::context::SecretVaultError> {
        let driver = super::host_driver::host_driver().map_err(|error| {
            runmat_runtime::context::SecretVaultError::HostFailure(error.to_string())
        })?;
        let vault = runmat_runtime::context::ServerAccountSecretVault::new(
            driver.handle().clone(),
            request_url,
            authority,
        )?;
        self.install_secret_vault(Rc::new(vault));
        Ok(())
    }

    /// Select this session's clipboard (for example the operating-system
    /// clipboard of a local CLI) without replacing console, interaction or
    /// graphics. Worker invocations do not inherit it.
    pub fn install_clipboard_service(
        &mut self,
        service: Rc<dyn runmat_runtime::context::RuntimeClipboardService>,
    ) {
        let ports = self
            .runtime_context
            .service_ports()
            .clone()
            .with_clipboard(service);
        self.runtime_context = self.runtime_context.clone().with_service_ports(ports);
    }

    /// Select a browser launcher without replacing console, interaction or
    /// graphics. Local file launch still requires a separate filesystem grant.
    pub fn install_external_web_service(
        &mut self,
        service: Rc<dyn runmat_runtime::context::RuntimeExternalWebService>,
    ) {
        let ports = self
            .runtime_context
            .service_ports()
            .clone()
            .with_external_web(service);
        self.runtime_context = self.runtime_context.clone().with_service_ports(ports);
    }

    /// Select this session's application viewer without replacing console or
    /// per-invocation interaction. Live tabs belong to this exact presenter.
    pub fn install_web_viewer_service(
        &mut self,
        service: Rc<dyn runmat_runtime::context::RuntimeWebViewerService>,
    ) {
        let ports = self
            .runtime_context
            .service_ports()
            .clone()
            .with_web_viewer(service);
        self.runtime_context = self.runtime_context.clone().with_service_ports(ports);
    }

    /// Search the toolbox folder selected by the application and open the
    /// verified results in this session's viewer. The caller must own the
    /// session while the viewer acknowledges the request.
    pub async fn present_toolbox_documentation_search(
        &mut self,
        folder: &str,
        query: &str,
    ) -> Result<(), runmat_runtime::RuntimeError> {
        self.runtime_context
            .present_toolbox_documentation_search(folder, query)
            .await
    }

    /// Install the owning application's frame-presentation and callback-pump
    /// service. A host must supply actual completion receipts; merely having
    /// a plot registry or numeric figure handle does not grant this port.
    pub fn install_graphics_presentation_service(
        &mut self,
        service: Rc<dyn RuntimeGraphicsPresentationService>,
    ) {
        self.runtime_context
            .service_ports()
            .retire_graphics_presentation();
        let ports = self
            .runtime_context
            .service_ports()
            .clone()
            .with_graphics_presentation(service);
        self.runtime_context = self.runtime_context.clone().with_service_ports(ports);
    }

    /// Retain the callback queue at the session owner, outside the selected
    /// service port and any callback registration's originating context.
    pub fn install_graphics_callback_queue(
        &mut self,
        maximum_pending_events: std::num::NonZeroUsize,
        maximum_registrations: std::num::NonZeroUsize,
    ) -> runmat_runtime::context::RuntimeGraphicsCallbackQueue {
        let queue = runmat_runtime::context::RuntimeGraphicsCallbackQueue::new_for_selected(
            &self.runtime_context,
            maximum_pending_events,
            maximum_registrations,
        );
        let ports = self
            .runtime_context
            .service_ports()
            .clone()
            .with_graphics_callback_queue(queue.downgrade());
        self.runtime_context = self.runtime_context.clone().with_service_ports(ports);
        let previous = self.graphics_callbacks.replace(queue.clone());
        if let Some(previous) = previous {
            previous.close();
        }
        queue
    }

    pub fn graphics_callback_queue(
        &self,
    ) -> Option<&runmat_runtime::context::RuntimeGraphicsCallbackQueue> {
        self.graphics_callbacks.as_ref()
    }
}

/// Local, nonserialized production attachment. GUI builds still require an
/// actual OS-main-thread opener; selecting a feature alone grants nothing.
#[derive(Clone, Default)]
pub enum SessionGraphicsHost {
    #[default]
    Unavailable,
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    Native {
        opener: runmat_runtime::context::NativeWindowOpenPort,
        gui: runmat_config::runtime::GuiConfig,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_runtime::{
        context::{HostInteraction, RuntimeServiceFuture},
        interaction::InteractionResponse,
        RuntimeError,
    };

    struct Host;
    struct Graphics(Rc<std::cell::Cell<usize>>);
    struct ScopedGraphics {
        expected: runmat_runtime::context::RuntimeContextLocalId,
        dropped: Rc<std::cell::Cell<bool>>,
    }
    struct ScopedFlush {
        expected: runmat_runtime::context::RuntimeContextLocalId,
        dropped: Rc<std::cell::Cell<bool>>,
        polled: bool,
    }
    impl std::future::Future for ScopedFlush {
        type Output = Result<runmat_runtime::context::GraphicsFlushReceipt, RuntimeError>;
        fn poll(
            mut self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Self::Output> {
            assert_eq!(
                runmat_runtime::context::legacy::active_local_identity(),
                Some(self.expected)
            );
            self.polled = true;
            std::task::Poll::Ready(Ok(runmat_runtime::context::GraphicsFlushReceipt {
                presentation: runmat_runtime::context::GraphicsPresentation::NoFigure,
                callbacks: runmat_runtime::context::GraphicsCallbackReceipt::Processed,
            }))
        }
    }
    impl Drop for ScopedFlush {
        fn drop(&mut self) {
            assert!(self.polled);
            assert_eq!(
                runmat_runtime::context::legacy::active_local_identity(),
                Some(self.expected)
            );
            self.dropped.set(true);
        }
    }
    impl runmat_runtime::context::RuntimeGraphicsFlushOperation for ScopedFlush {
        fn disposition(&self) -> runmat_runtime::context::GraphicsFlushDisposition {
            if self.polled {
                runmat_runtime::context::GraphicsFlushDisposition::Published
            } else {
                runmat_runtime::context::GraphicsFlushDisposition::NotPublished
            }
        }
        fn abandon(
            self: std::pin::Pin<&mut Self>,
        ) -> runmat_runtime::context::GraphicsFlushDisposition {
            self.disposition()
        }
    }
    impl RuntimeGraphicsPresentationService for ScopedGraphics {
        fn flush(
            &self,
            _: runmat_runtime::context::GraphicsFlushRequest,
        ) -> std::pin::Pin<Box<dyn runmat_runtime::context::RuntimeGraphicsFlushOperation>>
        {
            panic!("Core must use context-aware preparation")
        }
        fn prepare_flush_in_context(
            &self,
            runtime: &runmat_runtime::context::RuntimeContext,
            _: runmat_runtime::context::GraphicsFlushRequest,
        ) -> Result<
            std::pin::Pin<Box<dyn runmat_runtime::context::RuntimeGraphicsFlushOperation>>,
            RuntimeError,
        > {
            assert_eq!(runtime.local_identity(), self.expected);
            Ok(Box::pin(ScopedFlush {
                expected: self.expected,
                dropped: self.dropped.clone(),
                polled: false,
            }))
        }
    }

    impl runmat_runtime::context::RuntimeGraphicsPresentationService for Graphics {
        fn retire(&self) {
            self.0.set(self.0.get() + 1);
        }
        fn flush(
            &self,
            _: runmat_runtime::context::GraphicsFlushRequest,
        ) -> std::pin::Pin<Box<dyn runmat_runtime::context::RuntimeGraphicsFlushOperation>>
        {
            panic!("installing a service must not request a frame")
        }
    }
    fn same_service<T: ?Sized>(before: Option<&Rc<T>>, after: Option<&Rc<T>>) {
        match (before, after) {
            (Some(before), Some(after)) => assert!(Rc::ptr_eq(before, after)),
            (None, None) => {}
            _ => panic!("host installation changed another service port"),
        }
    }
    impl RuntimeHostService for Host {
        fn console(
            &self,
            _: runmat_runtime::console::ConsoleStream,
            _: runmat_runtime::console::ConsoleText,
        ) {
            panic!("installation must not emit console output")
        }
        fn warning(&self, _: runmat_runtime::warning_store::RuntimeWarning) {
            panic!("installation must not emit warnings")
        }
        fn interact(
            &self,
            _: HostInteraction,
        ) -> RuntimeServiceFuture<Result<InteractionResponse, RuntimeError>> {
            panic!("installation must not request input")
        }
    }

    #[test]
    fn host_installation_preserves_existing_session_service_identities() {
        runmat_gc::gc_test_context(|| {
            let mut session = RunMatSession::with_options(false, false).unwrap();
            let before = session.runtime_context.service_ports().clone();
            let host: Rc<dyn RuntimeHostService> = Rc::new(Host);
            session.install_host_service(host.clone());
            let after = session.runtime_context.service_ports();
            assert!(Rc::ptr_eq(after.host().unwrap(), &host));
            same_service(before.call(), after.call());
            same_service(before.acceleration(), after.acceleration());
            same_service(before.placement(), after.placement());
            same_service(before.spmd(), after.spmd());
            same_service(before.distributed(), after.distributed());
        });
    }

    #[test]
    fn graphics_installation_retains_selected_port_without_entering_host_effects() {
        runmat_gc::gc_test_context(|| {
            let mut session = RunMatSession::with_options(false, false).unwrap();
            let before = session.runtime_context.service_ports().clone();
            let retired = Rc::new(std::cell::Cell::new(0));
            let service: Rc<dyn RuntimeGraphicsPresentationService> =
                Rc::new(Graphics(retired.clone()));
            session.install_graphics_presentation_service(service.clone());
            let after = session.runtime_context.service_ports();
            assert!(Rc::ptr_eq(after.graphics_presentation().unwrap(), &service));
            same_service(before.host(), after.host());
            same_service(before.call(), after.call());
            same_service(before.placement(), after.placement());
            same_service(before.distributed(), after.distributed());
            assert_eq!(
                retired.get(),
                0,
                "installation must not retire the new attachment"
            );
            let capacity = std::num::NonZeroUsize::new(2).unwrap();
            let queue = session.install_graphics_callback_queue(capacity, capacity);
            drop(session);
            assert!(queue.is_closed());
            assert_eq!(
                retired.get(),
                1,
                "session drop retires even externally retained services"
            );
            // Synthetic host operation: this checks Core preparation and exact
            // poll/drop scope, not pixels or actual callback acknowledgement.
            let mut scoped = RunMatSession::with_options(false, false).unwrap();
            let dropped = Rc::new(std::cell::Cell::new(false));
            scoped.install_graphics_presentation_service(Rc::new(ScopedGraphics {
                expected: scoped.runtime_context.local_identity(),
                dropped: dropped.clone(),
            }));
            futures::executor::block_on(scoped.flush_graphics()).unwrap();
            assert!(dropped.get());
        });
    }

    #[test]
    fn replacing_or_dropping_session_retires_external_callback_queue_clones() {
        runmat_gc::gc_test_context(|| {
            let mut session = RunMatSession::with_options(false, false).unwrap();
            let capacity = std::num::NonZeroUsize::new(2).unwrap();
            let first = session.install_graphics_callback_queue(capacity, capacity);
            let external = first.clone();
            let second = session.install_graphics_callback_queue(capacity, capacity);
            assert!(first.is_closed());
            assert!(external.is_closed());
            assert!(!second.is_closed());
            drop(session);
            assert!(second.is_closed());
        });
    }

    #[test]
    fn session_composes_one_base_workspace_and_revokes_it_on_drop() {
        runmat_gc::gc_test_context(|| {
            let session = RunMatSession::with_options(false, false).unwrap();
            let ports = session.runtime_context.service_ports();
            let current = ports.workspace().expect("current workspace service");
            let owner = ports
                .base_workspace()
                .expect("base workspace authority")
                .owner();

            current
                .assign("answer", runmat_value::Value::Num(42.0))
                .unwrap();
            assert_eq!(
                owner.lookup("answer").unwrap(),
                Some(runmat_value::Value::Num(42.0))
            );

            drop(session);
            assert!(matches!(
                owner.snapshot(),
                Err(runmat_runtime::workspace::BaseWorkspaceError::Closed)
            ));
        });
    }
}
