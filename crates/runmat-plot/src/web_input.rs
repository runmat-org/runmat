//! Host input for a selected surface, in the JSON shape every embedding host
//! sends: the browser worker's `appPlotPointer` event and Desktop's
//! `runtime_app_surface_input` event carry the same object.

use super::{AppImeInput, SelectedAppInput};
use crate::core::interaction::{Modifiers, MouseButton};
use crate::core::PlotEvent;
use crate::plots::menu_bar::MenuKey;
use glam::Vec2;
use serde::Deserialize;

/// One pointer, wheel or trackpad event on a plot surface.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlotSurfaceInput {
    pub kind: String,
    pub x: f32,
    pub y: f32,
    #[serde(default)]
    pub dx: f32,
    #[serde(default)]
    pub dy: f32,
    #[serde(default)]
    pub button: i32,
    #[serde(default)]
    pub buttons: u32,
    #[serde(default)]
    pub wheel_delta_x: f32,
    #[serde(default)]
    pub wheel_delta_y: f32,
    #[serde(default)]
    pub wheel_delta_mode: u32,
    #[serde(default)]
    pub trackpad: Option<bool>,
    #[serde(default)]
    pub shift_key: bool,
    #[serde(default)]
    pub ctrl_key: bool,
    #[serde(default)]
    pub alt_key: bool,
    #[serde(default)]
    pub meta_key: bool,
}

impl PlotSurfaceInput {
    pub fn modifiers(&self) -> Modifiers {
        Modifiers {
            shift: self.shift_key,
            ctrl: self.ctrl_key,
            alt: self.alt_key,
            meta: self.meta_key,
        }
    }

    /// The press, release, move or leave this event carries. Wheel and
    /// trackpad events return `None`; camera hosts handle those.
    pub fn pointer_event(&self) -> Option<PlotEvent> {
        let position = Vec2::new(self.x, self.y);
        let button = match self.button {
            2 => MouseButton::Right,
            1 => MouseButton::Middle,
            _ => MouseButton::Left,
        };
        let modifiers = self.modifiers();
        Some(match self.kind.as_str() {
            "mouseDown" => PlotEvent::MousePress {
                position,
                button,
                modifiers,
            },
            "mouseUp" => PlotEvent::MouseRelease {
                position,
                button,
                modifiers,
            },
            "mouseMove" => PlotEvent::MouseMove {
                position,
                delta: Vec2::new(self.dx, self.dy),
                buttons: self.buttons,
                modifiers,
            },
            "mouseLeave" => PlotEvent::MouseLeave,
            _ => return None,
        })
    }
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", deny_unknown_fields)]
enum MenuInput {
    #[serde(rename = "menuHints")]
    Hints { pressed: bool },
    #[serde(rename = "menuMnemonic")]
    Mnemonic { key: char },
    #[serde(rename = "menuAccelerator")]
    Accelerator { key: char },
    #[serde(rename = "menuDismiss")]
    Dismiss,
    #[serde(rename = "menuContext")]
    Context,
}

/// Keyboard, text and composition input for the focused edit field, in the
/// shapes the host's hidden text input forwards.
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
enum TextInput {
    #[serde(rename_all = "camelCase")]
    KeyDown(KeyInput),
    #[serde(rename_all = "camelCase")]
    KeyUp(KeyInput),
    Text {
        text: String,
    },
    ImeStart,
    ImeUpdate {
        text: String,
        cursor: usize,
    },
    ImeCommit {
        text: String,
    },
    ImeEnd,
    FocusLost,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct KeyInput {
    key: String,
    #[serde(default)]
    code: String,
    #[serde(default)]
    repeat: bool,
    #[serde(default)]
    shift_key: bool,
    #[serde(default)]
    ctrl_key: bool,
    #[serde(default)]
    alt_key: bool,
    #[serde(default)]
    meta_key: bool,
}

const TEXT_KINDS: [&str; 8] = [
    "keyDown",
    "keyUp",
    "text",
    "imeStart",
    "imeUpdate",
    "imeCommit",
    "imeEnd",
    "focusLost",
];

/// Longest text one event may carry. Edit fields bound their own drafts;
/// this only refuses a runaway paste before it reaches the painter.
const MAX_TEXT_EVENT_BYTES: usize = 64 * 1024;

const MENU_KINDS: [&str; 5] = [
    "menuHints",
    "menuMnemonic",
    "menuAccelerator",
    "menuDismiss",
    "menuContext",
];

impl SelectedAppInput {
    /// Parse one app-surface input event sent by an embedding host. Menu
    /// keys must be printable; pointer coordinates must be finite and press
    /// buttons must be 0, 1 or 2.
    pub fn from_host_json(value: &serde_json::Value) -> Result<Self, String> {
        let kind = value.get("kind").and_then(serde_json::Value::as_str);
        if kind.is_some_and(|kind| TEXT_KINDS.contains(&kind)) {
            return Self::from_text_input(
                TextInput::deserialize(value).map_err(|error| error.to_string())?,
            );
        }
        if kind.is_some_and(|kind| MENU_KINDS.contains(&kind)) {
            let key = match MenuInput::deserialize(value).map_err(|error| error.to_string())? {
                MenuInput::Hints { pressed } => MenuKey::Hints(pressed),
                MenuInput::Mnemonic { key } if !key.is_control() => MenuKey::Mnemonic(key),
                MenuInput::Accelerator { key } if !key.is_control() => MenuKey::Accelerator(key),
                MenuInput::Dismiss => MenuKey::Dismiss,
                MenuInput::Context => MenuKey::OpenContext,
                _ => return Err("invalid selected menu key".into()),
            };
            return Ok(Self::Menu(key));
        }
        let input = PlotSurfaceInput::deserialize(value).map_err(|error| error.to_string())?;
        if [input.x, input.y, input.dx, input.dy]
            .iter()
            .any(|value| !value.is_finite())
            || (matches!(input.kind.as_str(), "mouseDown" | "mouseUp")
                && !(0..=2).contains(&input.button))
        {
            return Err("invalid selected app pointer input".into());
        }
        input
            .pointer_event()
            .map(Self::Pointer)
            .ok_or_else(|| "invalid selected app input kind".into())
    }

    fn from_text_input(input: TextInput) -> Result<Self, String> {
        let bounded = |text: String| {
            if text.len() > MAX_TEXT_EVENT_BYTES {
                Err("selected app text input is too long".to_owned())
            } else {
                Ok(text)
            }
        };
        let key = |input: KeyInput, pressed: bool| {
            if input.key.is_empty() || input.key.len() > 64 || input.code.len() > 64 {
                return Err("invalid selected app key".to_owned());
            }
            Ok(Self::Key {
                modifiers: Modifiers {
                    shift: input.shift_key,
                    ctrl: input.ctrl_key,
                    alt: input.alt_key,
                    meta: input.meta_key,
                },
                key: input.key,
                code: input.code,
                pressed,
                repeat: input.repeat,
            })
        };
        Ok(match input {
            TextInput::KeyDown(input) => key(input, true)?,
            TextInput::KeyUp(input) => key(input, false)?,
            TextInput::Text { text } => Self::Text(bounded(text)?),
            TextInput::ImeStart => Self::Ime(AppImeInput::Start),
            TextInput::ImeUpdate { text, cursor } => Self::Ime(AppImeInput::Update {
                text: bounded(text)?,
                cursor,
            }),
            TextInput::ImeCommit { text } => Self::Ime(AppImeInput::Commit(bounded(text)?)),
            TextInput::ImeEnd => Self::Ime(AppImeInput::End),
            TextInput::FocusLost => Self::FocusLost,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn host_json_parses_a_press_and_a_menu_key() {
        let press = SelectedAppInput::from_host_json(&json!({
            "kind": "mouseDown", "x": 10.0, "y": 20.0, "button": 0, "shiftKey": true,
        }))
        .unwrap();
        assert!(matches!(
            press,
            SelectedAppInput::Pointer(PlotEvent::MousePress { button: MouseButton::Left, modifiers, .. })
                if modifiers.shift
        ));
        let menu = SelectedAppInput::from_host_json(&json!({ "kind": "menuMnemonic", "key": "f" }))
            .unwrap();
        assert!(matches!(
            menu,
            SelectedAppInput::Menu(MenuKey::Mnemonic('f'))
        ));
    }

    #[test]
    fn host_json_parses_keys_text_ime_and_focus_loss() {
        let down = SelectedAppInput::from_host_json(&json!({
            "kind": "keyDown", "key": "a", "code": "KeyA", "repeat": false,
            "shiftKey": false, "ctrlKey": false, "altKey": true, "metaKey": false,
        }))
        .unwrap();
        assert!(matches!(
            down,
            SelectedAppInput::Key { ref key, ref code, pressed: true, repeat: false, modifiers }
                if key == "a" && code == "KeyA" && modifiers.alt && !modifiers.shift
        ));
        let up =
            SelectedAppInput::from_host_json(&json!({ "kind": "keyUp", "key": "Alt" })).unwrap();
        assert!(matches!(
            up,
            SelectedAppInput::Key { ref key, pressed: false, .. } if key == "Alt"
        ));
        let repeat = SelectedAppInput::from_host_json(&json!({
            "kind": "keyDown", "key": "ArrowLeft", "code": "ArrowLeft", "repeat": true, "metaKey": true,
        }))
        .unwrap();
        assert!(matches!(
            repeat,
            SelectedAppInput::Key { repeat: true, modifiers, .. } if modifiers.meta
        ));
        assert!(matches!(
            SelectedAppInput::from_host_json(&json!({ "kind": "text", "text": "pasted" })).unwrap(),
            SelectedAppInput::Text(ref text) if text == "pasted"
        ));
        assert!(matches!(
            SelectedAppInput::from_host_json(&json!({ "kind": "imeStart" })).unwrap(),
            SelectedAppInput::Ime(AppImeInput::Start)
        ));
        assert!(matches!(
            SelectedAppInput::from_host_json(&json!({ "kind": "imeUpdate", "text": "かな", "cursor": 2 }))
                .unwrap(),
            SelectedAppInput::Ime(AppImeInput::Update { ref text, cursor: 2 }) if text == "かな"
        ));
        assert!(matches!(
            SelectedAppInput::from_host_json(&json!({ "kind": "imeCommit", "text": "仮名" })).unwrap(),
            SelectedAppInput::Ime(AppImeInput::Commit(ref text)) if text == "仮名"
        ));
        assert!(matches!(
            SelectedAppInput::from_host_json(&json!({ "kind": "imeEnd" })).unwrap(),
            SelectedAppInput::Ime(AppImeInput::End)
        ));
        assert!(matches!(
            SelectedAppInput::from_host_json(&json!({ "kind": "focusLost" })).unwrap(),
            SelectedAppInput::FocusLost
        ));
    }

    #[test]
    fn host_json_refuses_invalid_text_input() {
        for value in [
            json!({ "kind": "keyDown" }),
            json!({ "kind": "keyDown", "key": "" }),
            json!({ "kind": "text" }),
            json!({ "kind": "imeUpdate", "text": "a" }),
            json!({ "kind": "imeCommit", "text": 4 }),
            json!({ "kind": "text", "text": "x".repeat(MAX_TEXT_EVENT_BYTES + 1) }),
        ] {
            assert!(SelectedAppInput::from_host_json(&value).is_err(), "{value}");
        }
    }

    #[test]
    fn host_json_refuses_invalid_input() {
        for value in [
            json!({ "kind": "mouseDown", "x": 1.0, "y": 1.0, "button": 3 }),
            json!({ "kind": "wheel", "x": 1.0, "y": 1.0 }),
            json!({ "kind": "menuMnemonic", "key": "\u{7}" }),
        ] {
            assert!(SelectedAppInput::from_host_json(&value).is_err(), "{value}");
        }
    }
}
