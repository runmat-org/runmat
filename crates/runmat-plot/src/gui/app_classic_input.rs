//! Classic uicontrol ButtonDownFcn and key callbacks, and the selection
//! outline for Selected controls. The painter reports the gesture; the
//! Runtime owner routes it to the control's callback property.

use crate::plots::app_control::AppControlFrame;
use egui::{Event, Key, PointerButton, Rect};
use runmat_value::{GraphicsAppControlChoice, GraphicsAppControlKey};

/// The pointer or key gesture this frame reports for a classic control.
/// `focus` is the control's keyboard focus id. A press reports ButtonDownFcn
/// when it is a right-button press, or a left-button press on a disabled
/// control (R2026a UIControl ButtonDownFcn), and any press on a panel or
/// button group body (R2026a Panel ButtonDownFcn). Keys report only while the
/// control has focus.
pub(super) fn gesture(
    ui: &egui::Ui,
    frame: &AppControlFrame,
    clipped: Rect,
    focus: egui::Id,
) -> Option<GraphicsAppControlChoice> {
    let input = frame.classic_input;
    if input.button_down && !input.hit_test_off {
        let pressed = ui.input(|input| {
            input.events.iter().any(|event| {
                matches!(
                    event,
                    Event::PointerButton { pos, button, pressed: true, .. }
                        if clipped.contains(*pos)
                            && (*button == PointerButton::Secondary
                                || (*button == PointerButton::Primary
                                    && (!frame.takes_input() || frame.kind.has_container_callbacks())))
                )
            })
        });
        // A press on a child control belongs to the child: a panel or button
        // group senses its body as a widget, so the controls painted over it
        // take the pointer first.
        let over = if frame.kind.has_container_callbacks() {
            ui.interact(clipped, focus.with("panel-body"), egui::Sense::click())
                .hovered()
        } else {
            ui.rect_contains_pointer(clipped)
        };
        if pressed && over {
            return Some(GraphicsAppControlChoice::ButtonDown);
        }
    }
    if !(input.key_press || input.key_release) || !ui.memory(|memory| memory.has_focus(focus)) {
        return None;
    }
    ui.input(|state| {
        let typed = state.events.iter().find_map(|event| match event {
            Event::Text(text) => text.chars().next(),
            _ => None,
        });
        state.events.iter().find_map(|event| match event {
            Event::Key {
                key,
                pressed,
                modifiers,
                ..
            } if (*pressed && input.key_press) || (!*pressed && input.key_release) => {
                Some(GraphicsAppControlChoice::Key {
                    released: !*pressed,
                    key: GraphicsAppControlKey {
                        key: key_name(*key),
                        character: typed.or_else(|| key_character(*key, modifiers.shift)),
                        shift: modifiers.shift,
                        control: modifiers.ctrl,
                        alt: modifiers.alt,
                        command: modifiers.mac_cmd,
                    },
                })
            }
            _ => None,
        })
    })
}

/// The MATLAB KeyData `Key` name of an egui key.
pub(super) fn key_name(key: Key) -> &'static str {
    const LETTERS: [&str; 26] = [
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r",
        "s", "t", "u", "v", "w", "x", "y", "z",
    ];
    const FUNCTION: [&str; 12] = [
        "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12",
    ];
    match key {
        Key::ArrowDown => "downarrow",
        Key::ArrowLeft => "leftarrow",
        Key::ArrowRight => "rightarrow",
        Key::ArrowUp => "uparrow",
        Key::Escape => "escape",
        Key::Tab => "tab",
        Key::Backspace => "backspace",
        Key::Enter => "return",
        Key::Insert => "insert",
        Key::Delete => "delete",
        Key::Home => "home",
        Key::End => "end",
        Key::PageUp => "pageup",
        Key::PageDown => "pagedown",
        Key::Space => "space",
        Key::Comma => "comma",
        Key::Minus => "hyphen",
        Key::Period => "period",
        Key::Plus => "add",
        Key::Equals => "equal",
        Key::Semicolon => "semicolon",
        Key::Backslash => "backslash",
        Key::Slash => "slash",
        Key::OpenBracket => "leftbracket",
        Key::CloseBracket => "rightbracket",
        Key::Backtick => "backquote",
        Key::Quote => "quote",
        key => {
            let name = key.name();
            match name.as_bytes() {
                [letter @ b'A'..=b'Z'] => LETTERS[usize::from(letter - b'A')],
                [b'F', digits @ ..] if !digits.is_empty() => name[1..]
                    .parse::<usize>()
                    .ok()
                    .and_then(|n| FUNCTION.get(n.wrapping_sub(1)).copied())
                    .unwrap_or(name),
                _ => name,
            }
        }
    }
}

/// The character a key types when the host sent no text event (a release,
/// or a key that egui does not report as text).
fn key_character(key: Key, shift: bool) -> Option<char> {
    let name = key.name();
    match (key, name.as_bytes()) {
        (_, [letter @ b'A'..=b'Z']) => Some(if shift {
            char::from(*letter)
        } else {
            char::from(letter.to_ascii_lowercase())
        }),
        (_, [digit @ b'0'..=b'9']) if !shift => Some(char::from(*digit)),
        (Key::Space, _) => Some(' '),
        (Key::Enter, _) => Some('\r'),
        (Key::Tab, _) => Some('\t'),
        (Key::Escape, _) => Some('\u{1b}'),
        (Key::Backspace, _) => Some('\u{8}'),
        (Key::Delete, _) => Some('\u{7f}'),
        _ => None,
    }
}

/// The selection outline of a Selected control with SelectionHighlight on:
/// a dashed ring just outside the control, in the focus ring color.
pub(super) fn paint_highlight(painter: &egui::Painter, rect: Rect, color: egui::Color32) {
    let ring = rect.expand(2.0);
    let stroke = egui::Stroke::new(1.5_f32, color);
    let corners = [
        ring.left_top(),
        ring.right_top(),
        ring.right_bottom(),
        ring.left_bottom(),
        ring.left_top(),
    ];
    for edge in corners.windows(2) {
        painter.extend(egui::Shape::dashed_line(edge, stroke, 4.0, 3.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plots::app_control::{AppClassicInput, AppControlKind};

    fn run(
        frame: &AppControlFrame,
        focused: bool,
        events: Vec<Event>,
    ) -> Option<GraphicsAppControlChoice> {
        let ctx = egui::Context::default();
        let focus = egui::Id::new("classic-input-test");
        let mut out = None;
        let mut pass = |events: Vec<Event>| {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(200., 100.),
                )),
                events,
                ..Default::default()
            };
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    if focused {
                        ui.memory_mut(|memory| memory.request_focus(focus));
                    }
                    out = gesture(
                        ui,
                        frame,
                        Rect::from_min_size(egui::pos2(10., 10.), egui::vec2(80., 30.)),
                        focus,
                    );
                });
            });
        };
        pass(vec![Event::PointerMoved(egui::pos2(20., 20.))]);
        pass(events);
        out
    }

    /// A press on a panel body with ButtonDownFcn, with and without a child
    /// control painted over the press point.
    fn panel_press(child_over_press: bool) -> Option<GraphicsAppControlChoice> {
        let mut frame = AppControlFrame::defaults(0, AppControlKind::Panel);
        frame.classic_input = AppClassicInput {
            button_down: true,
            ..Default::default()
        };
        let ctx = egui::Context::default();
        let focus = egui::Id::new("panel-input-test");
        let mut out = None;
        let mut pass = |events: Vec<Event>| {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(200., 100.),
                )),
                events,
                ..Default::default()
            };
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    out = gesture(
                        ui,
                        &frame,
                        Rect::from_min_size(egui::pos2(10., 10.), egui::vec2(150., 80.)),
                        focus,
                    );
                    if child_over_press {
                        let child = Rect::from_min_size(egui::pos2(15., 15.), egui::vec2(30., 20.));
                        let _ = ui.interact(child, egui::Id::new("child"), egui::Sense::click());
                    }
                });
            });
        };
        pass(vec![Event::PointerMoved(egui::pos2(20., 20.))]);
        pass(vec![Event::PointerMoved(egui::pos2(20., 20.))]);
        pass(vec![press(PointerButton::Primary)]);
        out
    }

    #[test]
    fn panel_body_press_reports_button_down_unless_a_child_covers_it() {
        assert_eq!(
            panel_press(false),
            Some(GraphicsAppControlChoice::ButtonDown)
        );
        assert_eq!(panel_press(true), None);
    }

    fn button(input: AppClassicInput, enabled: bool) -> AppControlFrame {
        let mut frame = AppControlFrame::defaults(0, AppControlKind::PushButton);
        frame.position = [10., 10., 80., 30.];
        frame.classic_input = input;
        frame.enabled = enabled;
        frame
    }

    fn press(button: PointerButton) -> Event {
        Event::PointerButton {
            pos: egui::pos2(20., 20.),
            button,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }
    }

    #[test]
    fn button_down_reports_right_presses_and_left_presses_on_disabled_controls() {
        let input = AppClassicInput {
            button_down: true,
            ..Default::default()
        };
        assert_eq!(
            run(
                &button(input, true),
                false,
                vec![press(PointerButton::Secondary)]
            ),
            Some(GraphicsAppControlChoice::ButtonDown)
        );
        assert_eq!(
            run(
                &button(input, true),
                false,
                vec![press(PointerButton::Primary)]
            ),
            None
        );
        assert_eq!(
            run(
                &button(input, false),
                false,
                vec![press(PointerButton::Primary)]
            ),
            Some(GraphicsAppControlChoice::ButtonDown)
        );
        let off = AppClassicInput {
            hit_test_off: true,
            ..input
        };
        assert_eq!(
            run(
                &button(off, false),
                false,
                vec![press(PointerButton::Primary)]
            ),
            None
        );
    }

    #[test]
    fn keys_report_matlab_key_data_only_with_focus() {
        let input = AppClassicInput {
            key_press: true,
            key_release: true,
            ..Default::default()
        };
        let key = |key, pressed| Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers: egui::Modifiers::SHIFT,
        };
        assert_eq!(
            run(&button(input, true), false, vec![key(Key::A, true)]),
            None
        );
        let Some(GraphicsAppControlChoice::Key {
            released,
            key: data,
        }) = run(
            &button(input, true),
            true,
            vec![key(Key::A, true), Event::Text("A".into())],
        )
        else {
            panic!("focused key press reports KeyData");
        };
        assert!(!released);
        assert_eq!(
            (data.key, data.character, data.shift),
            ("a", Some('A'), true)
        );
        let Some(GraphicsAppControlChoice::Key {
            released,
            key: data,
        }) = run(&button(input, true), true, vec![key(Key::ArrowUp, false)])
        else {
            panic!("focused key release reports KeyData");
        };
        assert!(released);
        assert_eq!((data.key, data.character), ("uparrow", None));
        assert_eq!(key_name(Key::F5), "f5");
        assert_eq!(key_name(Key::Enter), "return");
    }
}
