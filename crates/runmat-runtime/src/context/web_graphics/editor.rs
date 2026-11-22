//! Focused DOM editor dispatch through the selected Wasm canvas and queue.

use super::*;
use runmat_plot::plots::app_geometry::AppEditorFocus;
use runmat_value::{GraphicsAppEditorCommit, GraphicsReceiverKind};
use serde::Serialize;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WebAppEditorFocus {
    pub generation: u32,
    /// Canvas backing-store pixels: left, top, right, bottom.
    pub bounds: [f32; 4],
    pub value: String,
    pub placeholder: String,
    pub context_menu: bool,
}

pub enum WebAppEditorCommit {
    Enter,
    Blur,
}

/// Events from the active DOM single-line input. Composing input stays in the
/// DOM input until the browser produces compositionend and its final value.
pub enum WebAppEditorInput {
    Draft {
        text: String,
    },
    CompositionStarted,
    CompositionCommitted {
        text: String,
    },
    CompositionCancelled,
    Commit {
        text: String,
        reason: WebAppEditorCommit,
    },
    Cancel,
}

pub(super) struct EditorSession {
    generation: u32,
    focus: AppEditorFocus,
    bounds: [f32; 4],
    composing: bool,
    execution: Option<GraphicsCallbackExecutionIngress>,
}

impl EditorSession {
    fn owns_input(&self, execution: Option<&GraphicsCallbackExecutionIngress>) -> bool {
        match (self.execution.as_ref(), execution) {
            (None, None) => true,
            (Some(original), Some(selected)) => original.shares_flight(selected),
            _ => false,
        }
    }

    pub(super) fn context_focus(
        &self,
        generation: u32,
        contacts: Option<([f32; 2], [f32; 2])>,
        execution: Option<&GraphicsCallbackExecutionIngress>,
    ) -> Option<&AppEditorFocus> {
        let [left, top, right, bottom] = self.bounds;
        let inside = |[x, y]: [f32; 2]| {
            (left..right).contains(&x) && (top..bottom).contains(&y)
        };
        (generation == self.generation && self.owns_input(execution)
            && self.focus.live() && !self.composing
            && contacts.is_none_or(|(press, release)| inside(press) && inside(release)))
            .then_some(&self.focus)
    }
}

impl WebGraphicsAttachment {
    fn editor_queue(
        &self,
        runtime: &RuntimeContext,
        selection: &Rc<Selection>,
        execution: Option<&GraphicsCallbackExecutionIngress>,
    ) -> Result<RuntimeGraphicsCallbackQueue, RuntimeError> {
        let queue = self
            .0
            .callbacks
            .upgrade()
            .filter(|queue| queue.belongs_to(runtime.local_identity()))
            .ok_or_else(|| error("selected editor callback queue retired"))?;
        if execution.is_some_and(|execution| {
            !execution.matches_queue(&queue, runtime)
                || !self.0.accepts_foreground(selection, execution)
                || !self.is_selected(runtime)
        }) {
            return Err(error(
                "editor input belongs to a different or retired execution",
            ));
        }
        Ok(queue)
    }

    pub(super) fn begin_editor(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        epoch: u32,
        point: [f32; 2],
        execution: Option<&GraphicsCallbackExecutionIngress>,
    ) -> Result<Option<WebAppEditorFocus>, RuntimeError> {
        self.0.check(runtime)?;
        let selected = self.0.surface_selection(surface)?;
        if selected.input_epoch != epoch || !point.iter().all(|coordinate| coordinate.is_finite()) {
            return Err(error("editor focus does not select the active app surface"));
        }
        if execution.is_some() {
            self.editor_queue(runtime, &selected, execution)?;
        }
        let Some((focus, bounds)) = selected.port.focus_app_editor(runtime, surface, point)? else {
            return Ok(None);
        };
        let GraphicsReceiverKind::AppControl { slot, .. } = focus.control().kind() else {
            return Err(error("presented editor focus does not own a live control"));
        };
        let scene = RuntimeGraphicsScene::capture_visible_figure(focus.figure())?;
        if !scene.scene().shares_lease(&focus.scene()) {
            return Err(error("presented editor scene changed before focus"));
        }
        let projection = state::app_control::project_editor(&scene, slot)
            .filter(|projection| projection.receiver.shares_lease(focus.control()))
            .ok_or_else(|| error("presented editor has retired"))?;
        if projection.input_mode != runmat_plot::plots::app_control::AppEditorInputMode::SingleLine
            || focus.input_mode() != projection.input_mode
        {
            return Err(error(
                "the selected DOM input cannot present this editor mode",
            ));
        }
        selected.port.check_app_editor(runtime, surface, &focus)?;
        static NEXT_FOCUS: AtomicU32 = AtomicU32::new(1);
        let generation = NEXT_FOCUS
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                value.checked_add(1)
            })
            .map_err(|_| error("browser editor generations exhausted"))?;
        let context_menu = state::app_menu::editor_context_available(runtime, &focus);
        let _previous = selected.editor.replace(Some(EditorSession {
            generation,
            focus,
            bounds,
            composing: false,
            execution: execution.cloned(),
        }));
        Ok(Some(WebAppEditorFocus {
            generation,
            bounds,
            value: projection.committed,
            placeholder: projection.placeholder,
            context_menu,
        }))
    }

    pub(super) fn editor_event(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        epoch: u32,
        generation: u32,
        event: WebAppEditorInput,
        execution: Option<&GraphicsCallbackExecutionIngress>,
    ) -> Result<Option<GraphicsCallbackHostTicket>, RuntimeError> {
        self.0.check(runtime)?;
        let selected = self.0.surface_selection(surface)?;
        if selected.input_epoch != epoch {
            return Err(error(
                "editor input belongs to a retired browser attachment",
            ));
        }
        let queue = self.editor_queue(runtime, &selected, execution)?;
        let mut attached = selected.editor.borrow_mut();
        let editor = attached
            .as_mut()
            .filter(|editor| editor.generation == generation && editor.owns_input(execution))
            .ok_or_else(|| error("editor event belongs to a retired focus generation"))?;
        selected
            .port
            .check_app_editor(runtime, surface, &editor.focus)?;
        let submit = |event| {
            let ingress = state::app_control::presented_editor_ingress(&event)
                .ok_or_else(|| error("selected editor route retired before input admission"))?;
            ingress
                .request_app_editor_with_execution(event, &queue.host_admission_token(), execution)
                .map(Some)
                .map_err(|failure| {
                    build_runtime_error(format!(
                        "selected editor input was not queued: {:?}",
                        failure.error.failure
                    ))
                    .with_identifier("RunMat:graphics:WebEditorNotQueued")
                    .build()
                })
        };
        let draft = |editor: &EditorSession, text: &str| {
            let event = editor
                .focus
                .draft(text)
                .ok_or_else(|| error("draft exceeds the selected editor bounds"))?;
            submit(event)
        };
        match event {
            WebAppEditorInput::CompositionStarted => {
                editor.composing = true;
                Ok(None)
            }
            WebAppEditorInput::CompositionCancelled => {
                editor.composing = false;
                Ok(None)
            }
            WebAppEditorInput::Draft { text } if !editor.composing => draft(editor, &text),
            WebAppEditorInput::CompositionCommitted { text } if editor.composing => {
                let ticket = draft(editor, &text)?;
                editor.composing = false;
                Ok(ticket)
            }
            WebAppEditorInput::Commit { text, reason } if !editor.composing => {
                // Validate text before consuming the selected focus.
                if !editor.focus.input_mode().accepts_text(&text) {
                    return Err(error("commit exceeds the selected editor bounds"));
                }
                let editor = attached.take().expect("exact focused editor was checked");
                let reason = match reason {
                    WebAppEditorCommit::Enter => GraphicsAppEditorCommit::Enter,
                    WebAppEditorCommit::Blur => GraphicsAppEditorCommit::Blur,
                };
                let event = editor
                    .focus
                    .commit(&text, reason)
                    .ok_or_else(|| error("selected editor focus retired before commit"))?;
                submit(event)
            }
            WebAppEditorInput::Cancel => {
                if let Some(editor) = attached.take() {
                    editor.focus.cancel();
                }
                Ok(None)
            }
            _ => Err(error(
                "editor event does not match the active composition phase",
            )),
        }
    }

    pub(super) fn retire_execution_editor(&self, execution: &GraphicsCallbackExecutionIngress) {
        let routes: Vec<_> = self.0.routes.borrow().live_routes().cloned().collect();
        for selected in routes {
            let retired = selected
                .editor
                .borrow_mut()
                .take_if(|editor| editor.owns_input(Some(execution)));
            drop(retired);
        }
    }
}
