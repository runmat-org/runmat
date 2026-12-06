//! Selected editors on the shared PlotOverlay, using its real egui focus.
//!
//! The CLI's winit windows and the selected-surface renderer (`web`, used by
//! the browser and by Desktop's Figure pane) both edit text through this one
//! implementation. Each host turns its keyboard, text and IME input into egui
//! events; the TextEdit owns the caret, selection and composition, and the
//! bindings below carry drafts and commits to the Runtime.

use crate::plots::app_control::{
    AppControlFrame, AppEditorInputMode, AppTextAlignment, MAX_APP_CONTROLS_PER_FIGURE,
    MAX_APP_CONTROL_TEXT_BYTES,
};
use crate::plots::app_geometry::{
    AppEditorEvent, AppEditorFocus, AppFrameGeometry, AppGeometrySurface,
};
use egui::{Context, Event, Id, ImeEvent, Key, Rect, TextBuffer};
use runmat_value::{
    GraphicsAppEditorCommit, GraphicsAppEditorOutcome, GraphicsCallbackHostFailure,
    GraphicsCallbackIngressFailure, GraphicsReceiverKind, GraphicsReceiverRef, GraphicsSceneLease,
};
use std::{
    collections::BTreeMap,
    future::Future,
    ops::Range,
    pin::Pin,
    sync::Arc,
    task::{Context as TaskContext, Poll, Waker},
};

/// Live bindings only. FigureScene replay contains no edit authority.
pub struct NativeAppEditorBinding {
    pub receiver: GraphicsReceiverRef,
    /// The editing text of the committed value (a numeric field's number).
    pub committed: String,
    /// What the field shows while it doesn't have focus (a numeric field's
    /// ValueDisplayFormat face). Equal to `committed` for text fields.
    pub face: String,
    pub placeholder: String,
    pub submit: NativeAppEditorSink,
}

pub type NativeAppEditorTicket = Pin<
    Box<dyn Future<Output = Result<GraphicsAppEditorOutcome, GraphicsCallbackHostFailure>> + Send>,
>;
pub type NativeAppEditorSink = Arc<
    dyn Fn(AppEditorEvent) -> Result<NativeAppEditorTicket, GraphicsCallbackIngressFailure>
        + Send
        + Sync,
>;

#[derive(Default)]
pub(crate) struct AppEditors {
    epoch: Option<u64>,
    fields: BTreeMap<u32, Field>,
    focused: Option<Focused>,
    pending: Vec<Pending>,
}

struct Field {
    widget: Id,
    text: BoundedText,
    before_composition: Option<String>,
    observed: bool,
    exit: Option<Exit>,
    problem: Option<&'static str>,
}

struct Focused {
    slot: u32,
    focus: AppEditorFocus,
    last_draft: String,
}

struct Pending {
    epoch: u64,
    slot: u32,
    terminal: bool,
    ticket: NativeAppEditorTicket,
}

#[derive(Clone, Copy)]
enum Exit {
    Cancel,
    Enter,
}

#[derive(Default)]
struct BoundedText {
    buffer: String,
    refused: bool,
    input_mode: AppEditorInputMode,
    /// Editable 'off': selection and copy only.
    read_only: bool,
}

impl TextBuffer for BoundedText {
    fn is_mutable(&self) -> bool {
        !self.read_only
    }

    fn as_str(&self) -> &str {
        &self.buffer
    }

    fn insert_text(&mut self, text: &str, at: usize) -> usize {
        let Some(text) = self.input_mode.normalize_text(text).filter(|text| {
            text.len() <= MAX_APP_CONTROL_TEXT_BYTES.saturating_sub(self.buffer.len())
        }) else {
            self.refused = true;
            return 0;
        };
        self.buffer.insert_text(&text, at)
    }

    fn delete_char_range(&mut self, range: Range<usize>) {
        self.buffer.delete_char_range(range);
    }
}

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
struct Redraw(Arc<winit::window::Window>);

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
impl futures::task::ArcWake for Redraw {
    fn wake_by_ref(arc_self: &Arc<Self>) {
        arc_self.0.request_redraw();
    }
}

impl AppEditors {
    pub(crate) fn captures_escape(&self) -> bool {
        self.focused
            .as_ref()
            .is_some_and(|active| active.focus.live())
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(crate) fn redraw_waker(window: Arc<winit::window::Window>) -> Waker {
        futures::task::waker(Arc::new(Redraw(window)))
    }

    pub(crate) fn begin_frame(&mut self, epoch: Option<u64>, waker: &Waker, ctx: &Context) {
        if self.epoch != epoch {
            if let Some(field) = self
                .focused
                .as_ref()
                .and_then(|active| self.fields.get(&active.slot))
            {
                ctx.memory_mut(|memory| memory.surrender_focus(field.widget));
            }
            self.focused = None;
            self.fields.clear();
            self.epoch = epoch;
        }
        for field in self.fields.values_mut() {
            field.observed = false;
            field.exit = None;
        }
        // Preserve started tickets across the successor's repaint: rendering
        // that successor may itself be part of the selected commit.
        let mut cx = TaskContext::from_waker(waker);
        let fields = &mut self.fields;
        self.pending.retain_mut(|pending| {
            let Poll::Ready(result) = pending.ticket.as_mut().poll(&mut cx) else {
                return true;
            };
            if pending.terminal && epoch == Some(pending.epoch) {
                if let Some(field) = fields.get_mut(&pending.slot) {
                    field.problem = match result {
                        Ok(GraphicsAppEditorOutcome::Rejected) => {
                            Some("Value rejected; previous value restored")
                        }
                        Err(_) => Some("Edit not confirmed; showing the selected value"),
                        _ => None,
                    };
                }
            }
            false
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn paint(
        &mut self,
        ui: &mut egui::Ui,
        frame: &AppControlFrame,
        bounds: Rect,
        clip: Rect,
        layer: Id,
        geometry: &mut AppFrameGeometry,
        bindings: &[NativeAppEditorBinding],
    ) -> bool {
        let Some(binding) = binding(bindings, frame.slot) else {
            return false;
        };
        let widget = layer.with(("edit-field", frame.slot));
        let region = [clip.min.x, clip.min.y, clip.max.x, clip.max.y];
        let input_mode = frame.editor_input;
        let multiline = input_mode == AppEditorInputMode::Multiline;
        let enabled = frame.takes_input()
            && geometry.record_editor_with_mode(binding.receiver.clone(), region, input_mode);
        let interactive = enabled
            && self.epoch.is_some()
            && !self.pending.iter().any(|pending| {
                pending.terminal && Some(pending.epoch) == self.epoch && pending.slot == frame.slot
            });
        if enabled && self.epoch.is_some() {
            geometry.record_input(frame.slot, region);
        }
        let owns_draft = interactive
            && self.focused.as_ref().is_some_and(|active| {
                active.slot == frame.slot
                    && active.focus.input_mode() == input_mode
                    && active.focus.retains_draft_in(region)
            });
        let field = self.fields.entry(frame.slot).or_insert_with(|| Field {
            widget,
            text: BoundedText::default(),
            before_composition: None,
            observed: false,
            exit: None,
            problem: None,
        });
        field.text.input_mode = input_mode;
        field.text.read_only = frame.read_only;
        field.observed = interactive;
        if !owns_draft {
            // Without focus the field shows its display face; with focus it
            // edits the committed value (R2026a numeric ValueDisplayFormat).
            let shown = if ui.memory(|memory| memory.has_focus(widget)) {
                &binding.committed
            } else {
                &binding.face
            };
            field.text.buffer.clone_from(shown);
            field.before_composition = None;
        }
        // egui normally clears keyboard focus during begin_pass on Escape.
        // Keep the selected previous owner for routing that physical event.
        let had_focus = owns_draft || interactive && ui.memory(|memory| memory.has_focus(widget));
        let was_composing = field.before_composition.is_some();
        let mut restore_composition = None;
        let (escape, plain_enter, saw_ime) = if had_focus {
            ui.input(|input| {
                let mut ime = false;
                for event in &input.events {
                    if let Event::Ime(event) = event {
                        ime = true;
                        match event {
                            ImeEvent::Preedit(_) => {
                                if field.before_composition.is_none() {
                                    field.before_composition = Some(field.text.buffer.clone());
                                }
                            }
                            ImeEvent::Commit(_) => field.before_composition = None,
                            ImeEvent::Disabled => {
                                restore_composition = field.before_composition.take()
                            }
                            ImeEvent::Enabled => {}
                        }
                    }
                }
                (
                    input.key_pressed(Key::Escape),
                    input.key_pressed(Key::Enter),
                    ime,
                )
            })
        } else {
            (false, false, false)
        };
        // Leave plain Enter in the multiline widget's input stream. Only a
        // focused, non-composing multiline editor can consume Ctrl+Enter
        // as submit; another widget must still receive its own keys.
        let enter = if multiline {
            owns_draft
                && !was_composing
                && !saw_ime
                && ui.input_mut(|input| input.consume_key(egui::Modifiers::CTRL, Key::Enter))
        } else {
            plain_enter
        };
        let before = field.text.buffer.clone();
        field.text.refused = false;
        let align = match frame.alignment {
            AppTextAlignment::Left => egui::Align::Min,
            AppTextAlignment::Center => egui::Align::Center,
            AppTextAlignment::Right => egui::Align::Max,
        };
        let colors = crate::overlay::app_control::ControlColors::for_visuals(ui.visuals());
        let (background, text_color) = colors.edit_field_colors(frame);
        let mut layouter =
            crate::overlay::app_control::edit_field_layouter(frame, text_color, multiline);
        let response = ui
            .scope_builder(egui::UiBuilder::new().max_rect(bounds), |ui| {
                ui.set_clip_rect(clip);
                // A disabled field fades as the Desktop's disabled inputs do.
                if !frame.enabled {
                    ui.multiply_opacity(0.5);
                }
                colors.apply_field_visuals(ui.visuals_mut());
                let edit = if multiline {
                    egui::TextEdit::multiline(&mut field.text).desired_rows(1)
                } else {
                    egui::TextEdit::singleline(&mut field.text).return_key(None)
                }
                .id(widget)
                .hint_text(binding.placeholder.as_str())
                .font(crate::overlay::app_control::control_font(
                    ui.ctx(),
                    frame,
                    false,
                ))
                .layouter(&mut layouter)
                // Center single-line text in the field box with the Desktop's inset.
                .min_size(bounds.size())
                .vertical_align(
                    if frame.editor_input
                        == crate::plots::app_control::AppEditorInputMode::Multiline
                    {
                        egui::Align::Min
                    } else {
                        egui::Align::Center
                    },
                )
                .margin(egui::Margin::symmetric(8, 2))
                .desired_width(bounds.width())
                .horizontal_align(align)
                .background_color(background)
                .text_color(text_color)
                .interactive(interactive);
                let output = if multiline {
                    egui::ScrollArea::vertical()
                        .id_salt(widget.with("multiline-scroll"))
                        .max_height(bounds.height())
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            let output = edit.show(ui);
                            crate::overlay::app_control::paint_edit_text_fills(
                                ui, frame, &output, text_color,
                            );
                            output
                        })
                        .inner
                } else {
                    let output = edit.show(ui);
                    crate::overlay::app_control::paint_edit_text_fills(
                        ui, frame, &output, text_color,
                    );
                    output
                };
                output.response
            })
            .inner;
        if let Some(before_composition) = restore_composition {
            field.text.buffer = before_composition;
        }
        if field.text.refused {
            // TextEdit can delete a selection before inserting paste/IME
            // data. Restore the whole prior draft instead of committing a
            // partially applied over-limit operation.
            field.text.buffer = before;
            field.problem = Some(if multiline {
                "Edit exceeds the multiline input bounds"
            } else {
                "Edit exceeds the single-line input limit"
            });
            field.exit = Some(Exit::Cancel);
            response.surrender_focus();
        } else if response.changed() && field.before_composition.is_none() {
            field.problem = None;
        }
        if escape && owns_draft {
            field.exit = Some(Exit::Cancel);
            response.surrender_focus();
        } else if enter && owns_draft && !field.text.refused && !was_composing && !saw_ime {
            field.exit = Some(Exit::Enter);
            response.surrender_focus();
        }
        if interactive
            && field.exit.is_none()
            && field.before_composition.is_none()
            && response.has_focus()
        {
            geometry.record_secondary_editor_focus(&binding.receiver, region);
        }
        if let Some(problem) = field.problem {
            response.on_hover_text(problem);
        }
        true
    }

    pub(crate) fn after_present(
        &mut self,
        ctx: &Context,
        surface: &AppGeometrySurface,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        bindings: &[NativeAppEditorBinding],
    ) -> bool {
        let Some(epoch) = self.epoch else {
            return false;
        };
        let mut redraw = false;
        let widget = ctx.memory(|memory| memory.focused());
        let window_focused = ctx.input(|input| input.focused);
        if let Some(mut active) = self.focused.take() {
            let slot = active.slot;
            if !surface.owns_editor_focus(&active.focus) {
                if let Some(field) = self
                    .fields
                    .get(&slot)
                    .filter(|field| widget == Some(field.widget))
                {
                    // A moved, clipped, or replaced receiver cannot regain
                    // focus from egui's old widget ID alone.
                    ctx.memory_mut(|memory| memory.surrender_focus(field.widget));
                    return true;
                }
            } else if let Some(field) = self.fields.get_mut(&slot).filter(|field| field.observed) {
                let leaving =
                    !window_focused || widget != Some(field.widget) || field.exit.is_some();
                redraw |= leaving;
                let composing = field.before_composition.is_some();
                if !(matches!(field.exit, Some(Exit::Cancel)) || leaving && composing) {
                    if !leaving && !composing && active.last_draft != field.text.as_str() {
                        let event = active.focus.draft(field.text.as_str());
                        redraw |= submit(
                            &mut self.pending,
                            epoch,
                            slot,
                            false,
                            field,
                            bindings,
                            event,
                        );
                        active.last_draft.clone_from(&field.text.buffer);
                    }
                    if leaving {
                        let reason = if matches!(field.exit, Some(Exit::Enter)) {
                            GraphicsAppEditorCommit::Enter
                        } else {
                            GraphicsAppEditorCommit::Blur
                        };
                        if binding(bindings, slot)
                            .is_some_and(|binding| binding.committed != field.text.as_str())
                        {
                            let event = active.focus.commit(field.text.as_str(), reason);
                            redraw |= submit(
                                &mut self.pending,
                                epoch,
                                slot,
                                true,
                                field,
                                bindings,
                                event,
                            );
                        }
                    } else {
                        self.focused = Some(active);
                    }
                }
            }
        }
        if window_focused && self.focused.is_none() {
            if let Some((&slot, field)) = self.fields.iter_mut().find(|(_, field)| {
                field.observed && field.exit.is_none() && widget == Some(field.widget)
            }) {
                if let Some(binding) = binding(bindings, slot) {
                    if let Some(focus) =
                        surface.focus_editor(figure, scene, &binding.receiver)
                    {
                        let mut last_draft = binding.committed.clone();
                        // Focus arrived on the display face: edit the value.
                        if binding.face != binding.committed && field.text.as_str() == binding.face
                        {
                            field.text.buffer.clone_from(&binding.committed);
                            redraw = true;
                        }
                        if field.before_composition.is_none() && field.text.as_str() != last_draft {
                            let event = focus.draft(field.text.as_str());
                            redraw |= submit(
                                &mut self.pending,
                                epoch,
                                slot,
                                false,
                                field,
                                bindings,
                                event,
                            );
                            last_draft.clone_from(&field.text.buffer);
                        }
                        self.focused = Some(Focused {
                            slot,
                            focus,
                            last_draft,
                        });
                    }
                }
            }
        }
        redraw
    }
}

fn binding(bindings: &[NativeAppEditorBinding], slot: u32) -> Option<&NativeAppEditorBinding> {
    bindings.iter().find(|binding| matches!(binding.receiver.kind(), GraphicsReceiverKind::AppControl { slot: owned, .. } if slot == owned))
}

fn submit(
    pending: &mut Vec<Pending>,
    epoch: u64,
    slot: u32,
    terminal: bool,
    field: &mut Field,
    bindings: &[NativeAppEditorBinding],
    event: Option<AppEditorEvent>,
) -> bool {
    let Some((binding, event)) = binding(bindings, slot).zip(event) else {
        return false;
    };
    if pending.len() >= MAX_APP_CONTROLS_PER_FIGURE * 2 {
        field.problem = Some("Editor is busy; input was not submitted");
        return true;
    }
    match (binding.submit)(event) {
        Ok(ticket) => pending.push(Pending {
            epoch,
            slot,
            terminal,
            ticket,
        }),
        Err(_) => {
            // No silent success on a full or retired queue. A terminal
            // result restores the value on the next paint, never replays.
            field.problem = Some("Editor is unavailable; input was not submitted");
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::GraphicsAppEditorChange;
    use std::sync::Mutex;

    struct SelectedFrameScene {
        figure: GraphicsReceiverRef,
        scene: GraphicsSceneLease,
    }

    fn key(key: Key) -> Event {
        Event::Key {
            key,
            physical_key: Some(key),
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }
    }

    #[test]
    fn native_editor_uses_real_egui_keys_ime_and_presented_focus() {
        let figure = GraphicsReceiverRef::issued(GraphicsReceiverKind::Figure { figure: 7 }, 1);
        let receiver =
            GraphicsReceiverRef::issued(GraphicsReceiverKind::AppControl { figure: 7, slot: 3 }, 2);
        let scene = std::cell::RefCell::new(SelectedFrameScene {
            figure,
            scene: GraphicsSceneLease::candidate(7),
        });
        let surface = AppGeometrySurface::default();
        let ctx = Context::default();
        let sent = Arc::new(Mutex::new(Vec::new()));
        let observations = sent.clone();
        let owned = receiver.clone();
        let bindings = [NativeAppEditorBinding {
            receiver,
            committed: "old".to_owned(),
            face: "old".to_owned(),
            placeholder: "Input".to_owned(),
            submit: Arc::new(move |event| {
                assert!(event.receipt().control().shares_lease(&owned));
                assert!(event.receipt().is_admissible());
                let outcome = match event.change() {
                    GraphicsAppEditorChange::Draft(_) => GraphicsAppEditorOutcome::DraftUnobserved,
                    GraphicsAppEditorChange::Commit { .. } => GraphicsAppEditorOutcome::Committed,
                    GraphicsAppEditorChange::FinalDraft(_) => {
                        unreachable!("final draft is runtime-local")
                    }
                };
                observations.lock().unwrap().push(event.change().clone());
                let ticket: NativeAppEditorTicket = Box::pin(futures::future::ready(Ok(outcome)));
                Ok(ticket)
            }),
        }];
        let frame =
            AppControlFrame::defaults(3, crate::plots::app_control::AppControlKind::TextEditField);
        let input_mode = std::cell::Cell::new(AppEditorInputMode::SingleLine);
        let mut editors = AppEditors::default();
        let layer = Id::new("native-editor-fixture");
        let id = layer.with(("edit-field", frame.slot));
        let viewport = Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(300.0, 160.0));
        let draw = |editors: &mut AppEditors, events: Vec<Event>, focused: bool| {
            let scene = scene.borrow();
            let mut frame = frame.clone();
            frame.editor_input = input_mode.get();
            let attempt = surface.begin(&scene.figure, &scene.scene).unwrap();
            editors.begin_frame(attempt.editor_epoch(), Waker::noop(), &ctx);
            let mut geometry = AppFrameGeometry::default();
            let _ = ctx.run(
                egui::RawInput {
                    events,
                    focused,
                    screen_rect: Some(viewport),
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        let height = if frame.editor_input == AppEditorInputMode::Multiline {
                            72.0
                        } else {
                            24.0
                        };
                        let field =
                            Rect::from_min_size(egui::pos2(16.0, 16.0), egui::vec2(100.0, height));
                        editors.paint(ui, &frame, field, field, layer, &mut geometry, &bindings);
                    });
                },
            );
            assert!(surface.presented(attempt, geometry));
            editors.after_present(&ctx, &surface, &scene.figure, &scene.scene, &bindings);
        };
        draw(&mut editors, vec![], true);
        draw(&mut editors, vec![], true);
        let focus = |editors: &mut AppEditors| {
            ctx.memory_mut(|memory| memory.request_focus(id));
            draw(editors, vec![], true);
            assert!(editors.captures_escape());
        };

        focus(&mut editors);
        draw(
            &mut editors,
            vec![
                Event::Ime(ImeEvent::Enabled),
                Event::Ime(ImeEvent::Preedit("仮".into())),
            ],
            true,
        );
        assert!(
            sent.lock().unwrap().is_empty(),
            "preedit is not a selected draft"
        );
        draw(
            &mut editors,
            vec![Event::Ime(ImeEvent::Commit("確".into()))],
            true,
        );
        assert!(
            matches!(sent.lock().unwrap().last(), Some(GraphicsAppEditorChange::Draft(text)) if text.contains('確') && !text.contains('仮'))
        );
        let exact = editors
            .focused
            .as_ref()
            .unwrap()
            .focus
            .draft("probe")
            .unwrap();
        let next = GraphicsSceneLease::candidate(7);
        let continued = surface
            .prepare_editor_successor(exact.receipt(), &next)
            .unwrap();
        let cursor = || {
            egui::TextEdit::load_state(&ctx, id)
                .unwrap()
                .cursor
                .char_range()
        };
        let before_cursor = cursor().expect("focused editor has a caret");
        let before_events = sent.lock().unwrap().len();
        scene.borrow_mut().scene = next;
        draw(&mut editors, vec![], true);
        assert!(continued.retained_focus());
        assert!(!exact.receipt().is_live());
        assert_eq!(cursor(), Some(before_cursor));
        assert!(editors.captures_escape());
        assert_eq!(
            sent.lock().unwrap().len(),
            before_events,
            "repaint did not synthesize input"
        );
        draw(&mut editors, vec![key(Key::Escape)], true);
        assert!(!editors.captures_escape());
        assert!(sent
            .lock()
            .unwrap()
            .iter()
            .all(|event| matches!(event, GraphicsAppEditorChange::Draft(_))));

        focus(&mut editors);
        draw(&mut editors, vec![Event::Text("x".into())], true);
        draw(&mut editors, vec![key(Key::Enter)], true);
        assert!(
            matches!(sent.lock().unwrap().last(), Some(GraphicsAppEditorChange::Commit {
            text, reason: GraphicsAppEditorCommit::Enter,
        }) if text.contains('x') && !text.contains('確'))
        );

        draw(&mut editors, vec![], true);
        focus(&mut editors);
        draw(&mut editors, vec![Event::Text("y".into())], true);
        draw(&mut editors, vec![], false);
        assert!(
            matches!(sent.lock().unwrap().last(), Some(GraphicsAppEditorChange::Commit {
            text, reason: GraphicsAppEditorCommit::Blur,
        }) if text.contains('y') && !text.contains('x'))
        );

        input_mode.set(AppEditorInputMode::Multiline);
        scene.borrow_mut().scene = GraphicsSceneLease::candidate(7);
        draw(&mut editors, vec![], true);
        draw(&mut editors, vec![], true);
        focus(&mut editors);
        draw(
            &mut editors,
            vec![Event::Paste("one\r\ntwo".to_owned())],
            true,
        );
        draw(&mut editors, vec![key(Key::Enter)], true);
        assert!(
            editors.captures_escape(),
            "plain Enter inserts a line, not a commit"
        );
        assert!(
            matches!(sent.lock().unwrap().last(), Some(GraphicsAppEditorChange::Draft(text))
            if text.contains("one\ntwo") && text.matches('\n').count() == 2 && !text.contains('\r'))
        );
        let mut submit = key(Key::Enter);
        if let Event::Key { modifiers, .. } = &mut submit {
            *modifiers = egui::Modifiers::CTRL;
        }
        draw(&mut editors, vec![submit], true);
        assert!(
            matches!(sent.lock().unwrap().last(), Some(GraphicsAppEditorChange::Commit {
                text, reason: GraphicsAppEditorCommit::Enter,
            }) if text.matches('\n').count() == 2)
        );
    }
}
