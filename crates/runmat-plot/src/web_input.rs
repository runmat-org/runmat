//! Host input for a selected surface, in the JSON shape every embedding host
//! sends: the browser worker's `appPlotPointer` event and Desktop's
//! `runtime_app_surface_input` event carry the same object.

use super::SelectedAppInput;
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
    MenuHints { pressed: bool },
    MenuMnemonic { key: char },
    MenuAccelerator { key: char },
    MenuDismiss,
    MenuContext,
}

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
        if kind.is_some_and(|kind| MENU_KINDS.contains(&kind)) {
            let key = match MenuInput::deserialize(value).map_err(|error| error.to_string())? {
                MenuInput::MenuHints { pressed } => MenuKey::Hints(pressed),
                MenuInput::MenuMnemonic { key } if !key.is_control() => MenuKey::Mnemonic(key),
                MenuInput::MenuAccelerator { key } if !key.is_control() => {
                    MenuKey::Accelerator(key)
                }
                MenuInput::MenuDismiss => MenuKey::Dismiss,
                MenuInput::MenuContext => MenuKey::OpenContext,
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
        let menu =
            SelectedAppInput::from_host_json(&json!({ "kind": "menuMnemonic", "key": "f" }))
                .unwrap();
        assert!(matches!(menu, SelectedAppInput::Menu(MenuKey::Mnemonic('f'))));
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
