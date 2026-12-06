//! Native text editing on a selected surface.
//!
//! The host forwards keyboard, text and composition input from its own
//! focus (Desktop's hidden textarea). The renderer turns that input into egui
//! events for the shared app editor (`overlay::app_editor`), the same editor
//! the CLI windows use, and hands each draft or commit to the Runtime as a
//! [`SelectedAppEditorRequest`].

use super::{AppImeInput, SelectedAppInput};
use crate::core::interaction::Modifiers;
use crate::overlay::app_editor::{AppEditors, NativeAppEditorBinding, NativeAppEditorTicket};
use crate::plots::app_geometry::AppEditorEvent;
use crate::plots::menu_bar::MenuKey;
use futures::channel::oneshot;
use runmat_value::{GraphicsCallbackHostFailure, GraphicsReceiverRef};
use std::sync::{Arc, Mutex};

/// One live edit field of the presented scene, as the Runtime projects it.
pub struct SelectedAppEditor {
    pub receiver: GraphicsReceiverRef,
    /// The editing text of the committed value (a numeric field's number).
    pub committed: String,
    /// What the field shows without focus (a numeric field's display face).
    pub face: String,
    pub placeholder: String,
}

/// A draft or commit the native editor produced. The Runtime submits the
/// event to its callback queue and answers with the queue's ticket. Dropping
/// the request without an answer reports the edit as not confirmed.
pub struct SelectedAppEditorRequest {
    event: AppEditorEvent,
    reply: oneshot::Sender<NativeAppEditorTicket>,
}

impl SelectedAppEditorRequest {
    pub fn event(&self) -> &AppEditorEvent {
        &self.event
    }

    pub fn into_parts(self) -> (AppEditorEvent, SelectedAppEditorReply) {
        (self.event, SelectedAppEditorReply(self.reply))
    }
}

/// Where the Runtime sends the queue ticket for one editor request.
pub struct SelectedAppEditorReply(oneshot::Sender<NativeAppEditorTicket>);

impl SelectedAppEditorReply {
    pub fn send(self, ticket: NativeAppEditorTicket) {
        let _ = self.0.send(ticket);
    }
}

type Outbox = Arc<Mutex<Vec<SelectedAppEditorRequest>>>;

/// Most requests one surface holds before the Runtime drains them. The
/// editor itself refuses further input past its own pending bound.
const MAX_OUTBOX: usize = 256;

#[derive(Default)]
pub(super) struct NativeEditing {
    pub(super) editors: AppEditors,
    pub(super) bindings: Vec<NativeAppEditorBinding>,
    /// Editors of the scene being presented next.
    pub(super) staged: Option<Vec<SelectedAppEditor>>,
    outbox: Outbox,
    pub(super) events: Vec<egui::Event>,
    pub(super) focus_lost: bool,
    pub(super) copied_text: Option<String>,
    pub(super) redraw: bool,
}

impl NativeEditing {
    pub(super) fn set_editors(&mut self, editors: Vec<SelectedAppEditor>) {
        self.bindings = editors
            .into_iter()
            .map(|editor| {
                let outbox = self.outbox.clone();
                NativeAppEditorBinding {
                    receiver: editor.receiver,
                    committed: editor.committed,
                    face: editor.face,
                    placeholder: editor.placeholder,
                    submit: Arc::new(move |event| {
                        let mut outbox = outbox.lock().unwrap_or_else(|poison| poison.into_inner());
                        if outbox.len() >= MAX_OUTBOX {
                            return Err(runmat_value::GraphicsCallbackIngressFailure::Full);
                        }
                        let (reply, ticket) = oneshot::channel::<NativeAppEditorTicket>();
                        outbox.push(SelectedAppEditorRequest { event, reply });
                        let ticket: NativeAppEditorTicket = Box::pin(async move {
                            match ticket.await {
                                Ok(ticket) => ticket.await,
                                Err(_) => Err(GraphicsCallbackHostFailure::Retired),
                            }
                        });
                        Ok(ticket)
                    }),
                }
            })
            .collect();
    }

    pub(super) fn take_requests(&self) -> Vec<SelectedAppEditorRequest> {
        std::mem::take(
            &mut *self
                .outbox
                .lock()
                .unwrap_or_else(|poison| poison.into_inner()),
        )
    }

    /// Alt keys drive the menu bar unless an edit field has focus: a bare
    /// Alt shows or hides mnemonic hints, and Alt with a letter or digit is
    /// a mnemonic. Every other key stays keyboard input.
    pub(super) fn route_key(&self, event: SelectedAppInput) -> SelectedAppInput {
        let SelectedAppInput::Key {
            key,
            code,
            pressed,
            modifiers,
            ..
        } = &event
        else {
            return event;
        };
        if key == "Alt" {
            return SelectedAppInput::Menu(MenuKey::Hints(*pressed));
        }
        if *pressed
            && modifiers.alt
            && !modifiers.ctrl
            && !modifiers.meta
            && !self.editors.captures_escape()
        {
            if let Some(letter) = mnemonic(key, code) {
                return SelectedAppInput::Menu(MenuKey::Mnemonic(letter));
            }
        }
        event
    }

    /// Queue keyboard, text, composition or focus input for the next frame.
    /// Returns false for any other input.
    pub(super) fn push_input(&mut self, event: SelectedAppInput) -> bool {
        match event {
            SelectedAppInput::Key {
                key,
                code,
                pressed,
                repeat,
                modifiers,
            } => self
                .events
                .extend(key_events(&key, &code, pressed, repeat, modifiers)),
            SelectedAppInput::Text(text) => self.events.push(egui::Event::Text(text)),
            SelectedAppInput::Ime(ime) => self.events.push(egui::Event::Ime(match ime {
                AppImeInput::Start => egui::ImeEvent::Enabled,
                AppImeInput::Update { text, .. } => egui::ImeEvent::Preedit(text),
                AppImeInput::Commit(text) => egui::ImeEvent::Commit(text),
                AppImeInput::End => egui::ImeEvent::Disabled,
            })),
            SelectedAppInput::FocusLost => {
                // An open composition ends before the field blurs.
                self.events.push(egui::Event::Ime(egui::ImeEvent::Disabled));
                self.focus_lost = true;
            }
            _ => return false,
        }
        true
    }

    /// Record the text egui copied or cut during the frame.
    pub(super) fn observe_output(&mut self, output: &egui::PlatformOutput) {
        for command in &output.commands {
            if let egui::OutputCommand::CopyText(text) = command {
                self.copied_text = Some(text.clone());
            }
        }
    }
}

fn mnemonic(key: &str, code: &str) -> Option<char> {
    // Prefer the physical key: Alt changes the produced character on macOS.
    let physical = code
        .strip_prefix("Key")
        .or_else(|| code.strip_prefix("Digit"))
        .filter(|rest| rest.chars().count() == 1);
    let mut chars = physical.unwrap_or(key).chars();
    let letter = chars.next()?;
    (chars.next().is_none() && letter.is_alphanumeric()).then(|| letter.to_ascii_lowercase())
}

fn egui_key(name: &str) -> Option<egui::Key> {
    egui::Key::from_name(name)
}

fn key_events(
    key: &str,
    code: &str,
    pressed: bool,
    repeat: bool,
    modifiers: Modifiers,
) -> Vec<egui::Event> {
    let physical = code
        .strip_prefix("Key")
        .or_else(|| code.strip_prefix("Digit"))
        .map_or_else(|| egui_key(code), egui_key);
    let Some(logical) = egui_key(key).or(physical) else {
        return Vec::new();
    };
    let modifiers = crate::core::interaction::egui_modifiers(modifiers);
    let mut events = Vec::with_capacity(2);
    if pressed && modifiers.command && !modifiers.alt {
        match logical {
            egui::Key::C => events.push(egui::Event::Copy),
            egui::Key::X => events.push(egui::Event::Cut),
            _ => {}
        }
    }
    events.push(egui::Event::Key {
        key: logical,
        physical_key: physical,
        pressed,
        repeat,
        modifiers,
    });
    events
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plots::app_control::{AppControlFrame, AppControlKind};
    use crate::plots::app_geometry::{AppFrameGeometry, AppGeometrySurface};
    use runmat_value::{
        GraphicsAppEditorChange, GraphicsAppEditorCommit, GraphicsAppEditorOutcome,
        GraphicsReceiverKind, GraphicsSceneLease,
    };

    /// Host input reaches the shared editor as egui events, edits the
    /// focused field, and leaves as drafts and a blur commit for the Runtime.
    #[test]
    fn host_text_input_edits_the_focused_field_and_commits_on_focus_loss() {
        let figure = GraphicsReceiverRef::issued(GraphicsReceiverKind::Figure { figure: 7 }, 1);
        let receiver =
            GraphicsReceiverRef::issued(GraphicsReceiverKind::AppControl { figure: 7, slot: 3 }, 2);
        let scene = GraphicsSceneLease::candidate(7);
        let surface = AppGeometrySurface::default();
        let ctx = egui::Context::default();
        let mut editing = NativeEditing::default();
        editing.set_editors(vec![SelectedAppEditor {
            receiver: receiver.clone(),
            committed: "old".into(),
            face: "old".into(),
            placeholder: String::new(),
        }]);
        let frame = AppControlFrame::defaults(3, AppControlKind::TextEditField);
        let layer = egui::Id::new("selected-surface-editor");
        let widget = layer.with(("edit-field", frame.slot));
        let viewport = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(300.0, 160.0));
        let field = egui::Rect::from_min_size(egui::pos2(16.0, 16.0), egui::vec2(120.0, 24.0));
        let draw = |editing: &mut NativeEditing, input: Vec<SelectedAppInput>| {
            for event in input {
                let event = editing.route_key(event);
                assert!(
                    editing.push_input(event),
                    "keyboard input stays editor input"
                );
            }
            let attempt = surface.begin(&figure, &scene).unwrap();
            editing
                .editors
                .begin_frame(attempt.editor_epoch(), std::task::Waker::noop(), &ctx);
            let focus_lost = std::mem::take(&mut editing.focus_lost);
            let events = std::mem::take(&mut editing.events);
            let mut geometry = AppFrameGeometry::default();
            let output = ctx.run(
                egui::RawInput {
                    events,
                    focused: !focus_lost,
                    screen_rect: Some(viewport),
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        editing.editors.paint(
                            ui,
                            &frame,
                            field,
                            field,
                            layer,
                            &mut geometry,
                            &editing.bindings,
                        );
                    });
                },
            );
            editing.observe_output(&output.platform_output);
            assert!(surface.presented(attempt, geometry));
            editing
                .editors
                .after_present(&ctx, &surface, &figure, &scene, &editing.bindings);
            if focus_lost {
                ctx.memory_mut(|memory| memory.stop_text_input());
            }
        };
        let command = Modifiers {
            meta: true,
            ..Modifiers::default()
        };
        let changes = |editing: &NativeEditing| -> Vec<GraphicsAppEditorChange> {
            editing
                .take_requests()
                .into_iter()
                .map(|request| {
                    let change = request.event().change().clone();
                    let (_, reply) = request.into_parts();
                    reply.send(Box::pin(futures::future::ready(Ok(
                        GraphicsAppEditorOutcome::DraftUnobserved,
                    ))));
                    change
                })
                .collect()
        };

        draw(&mut editing, vec![]);
        draw(&mut editing, vec![]);
        ctx.memory_mut(|memory| memory.request_focus(widget));
        draw(&mut editing, vec![]);
        assert!(editing.editors.captures_escape(), "the field has focus");

        // Select all, then type over it.
        draw(
            &mut editing,
            vec![
                key("a", "KeyA", command),
                SelectedAppInput::Text("new".into()),
            ],
        );
        assert!(matches!(
            changes(&editing).last(),
            Some(GraphicsAppEditorChange::Draft(text)) if &**text == "new"
        ));

        // A composition drafts only its committed text.
        draw(
            &mut editing,
            vec![
                SelectedAppInput::Ime(AppImeInput::Start),
                SelectedAppInput::Ime(AppImeInput::Update {
                    text: "か".into(),
                    cursor: 1,
                }),
            ],
        );
        assert!(changes(&editing).is_empty(), "a preedit is not a draft");
        draw(
            &mut editing,
            vec![
                SelectedAppInput::Ime(AppImeInput::Commit("仮".into())),
                SelectedAppInput::Ime(AppImeInput::End),
            ],
        );
        assert!(matches!(
            changes(&editing).last(),
            Some(GraphicsAppEditorChange::Draft(text)) if &**text == "new仮"
        ));

        // Alt+F inside the field is a key for the field, not a mnemonic.
        let alt = Modifiers {
            alt: true,
            ..Modifiers::default()
        };
        assert!(matches!(
            editing.route_key(key("ƒ", "KeyF", alt)),
            SelectedAppInput::Key { .. }
        ));

        // Copy hands the selection to the host clipboard.
        draw(
            &mut editing,
            vec![key("a", "KeyA", command), key("c", "KeyC", command)],
        );
        assert_eq!(editing.copied_text.take().as_deref(), Some("new仮"));

        draw(&mut editing, vec![SelectedAppInput::FocusLost]);
        assert!(matches!(
            changes(&editing).last(),
            Some(GraphicsAppEditorChange::Commit {
                text,
                reason: GraphicsAppEditorCommit::Blur,
            }) if &**text == "new仮"
        ));
        draw(&mut editing, vec![]);
        assert!(
            !editing.editors.captures_escape(),
            "a blurred field stays unfocused until a press"
        );
        assert!(matches!(
            editing.route_key(key("ƒ", "KeyF", alt)),
            SelectedAppInput::Menu(MenuKey::Mnemonic('f'))
        ));
    }

    fn key(key: &str, code: &str, modifiers: Modifiers) -> SelectedAppInput {
        SelectedAppInput::Key {
            key: key.into(),
            code: code.into(),
            pressed: true,
            repeat: false,
            modifiers,
        }
    }

    #[test]
    fn alt_keys_become_menu_keys_without_a_focused_field() {
        let editing = NativeEditing::default();
        let alt = Modifiers {
            alt: true,
            ..Modifiers::default()
        };
        assert!(matches!(
            editing.route_key(key("Alt", "AltLeft", alt)),
            SelectedAppInput::Menu(MenuKey::Hints(true))
        ));
        // macOS reports Alt+F as "ƒ"; the physical key names the mnemonic.
        assert!(matches!(
            editing.route_key(key("ƒ", "KeyF", alt)),
            SelectedAppInput::Menu(MenuKey::Mnemonic('f'))
        ));
        assert!(matches!(
            editing.route_key(key("f", "KeyF", Modifiers::default())),
            SelectedAppInput::Key { .. }
        ));
    }

    #[test]
    fn command_keys_copy_and_cut() {
        let command = Modifiers {
            meta: true,
            ..Modifiers::default()
        };
        let copy = key_events("c", "KeyC", true, false, command);
        assert!(matches!(copy[0], egui::Event::Copy));
        assert!(matches!(
            copy[1],
            egui::Event::Key {
                key: egui::Key::C,
                pressed: true,
                ..
            }
        ));
        let cut = key_events("x", "KeyX", true, false, command);
        assert!(matches!(cut[0], egui::Event::Cut));
        let arrow = key_events("ArrowLeft", "ArrowLeft", true, true, Modifiers::default());
        assert!(matches!(
            arrow[..],
            [egui::Event::Key {
                key: egui::Key::ArrowLeft,
                repeat: true,
                ..
            }]
        ));
    }
}
