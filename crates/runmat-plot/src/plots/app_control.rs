//! Paint state for controls on the existing Figure surface.
//!
//! A frame is data, not a live receiver, callable root or input authority.
//! The Figure/Runtime owners validate control and canvas identity at input.

use serde::{Deserialize, Serialize};

pub const MAX_APP_CONTROL_TEXT_BYTES: usize = 4_096;
pub const MAX_APP_CONTROLS_PER_FIGURE: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum AppControlKind {
    Label,
    PushButton,
    StateButton { value: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AppTextAlignment {
    Left,
    Center,
    Right,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppControlFrame {
    pub slot: u32,
    pub kind: AppControlKind,
    pub position: [f64; 4],
    pub text: String,
    pub points: f64,
    pub font_color: Option<[f64; 3]>,
    pub background_color: Option<[f64; 3]>,
    pub alignment: AppTextAlignment,
    pub wrap: bool,
    pub visible: bool,
    pub enabled: bool,
}

impl AppControlFrame {
    pub fn defaults(slot: u32, kind: AppControlKind) -> Self {
        let (position, text, alignment) = match kind {
            AppControlKind::Label => ([100.0, 100.0, 31.0, 15.0], "Label", AppTextAlignment::Left),
            AppControlKind::PushButton => (
                [100.0, 100.0, 100.0, 22.0],
                "Button",
                AppTextAlignment::Center,
            ),
            AppControlKind::StateButton { .. } => (
                [100.0, 100.0, 100.0, 22.0],
                "State Button",
                AppTextAlignment::Center,
            ),
        };
        Self {
            slot,
            kind,
            position,
            text: text.into(),
            points: 12.0,
            font_color: None,
            background_color: None,
            alignment,
            wrap: false,
            visible: true,
            enabled: true,
        }
    }

    pub fn is_valid(&self) -> bool {
        self.position
            .iter()
            .all(|coordinate| coordinate.is_finite() && coordinate.abs() <= 65_536.0)
            && self.position[2] > 0.0
            && self.position[3] > 0.0
            && self.points.is_finite()
            && 0.0 < self.points
            && self.points <= 512.0
            && self.text.len() <= MAX_APP_CONTROL_TEXT_BYTES
            && [self.font_color, self.background_color]
                .iter()
                .flatten()
                .flatten()
                .all(|component| (0.0..=1.0).contains(component))
    }

    pub fn retained_text_bytes(&self) -> usize {
        self.text.capacity()
    }
}
