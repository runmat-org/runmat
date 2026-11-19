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
    Panel,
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
    /// Slot of the direct container in this Figure. Roots omit the field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_slot: Option<u32>,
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
            AppControlKind::Panel => ([20.0, 20.0, 260.0, 221.0], "", AppTextAlignment::Left),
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
            parent_slot: None,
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
        self.slot < MAX_APP_CONTROLS_PER_FIGURE as u32
            && self
                .position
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

impl AppControlKind {
    pub fn accepts_children(self) -> bool {
        matches!(self, Self::Panel)
    }

    pub fn is_button(self) -> bool {
        matches!(self, Self::PushButton | Self::StateButton { .. })
    }

    /// The same typed relation governs live attachment and replay. None
    /// denotes an app Figure; a leaf can never be a parent.
    pub fn accepts_parent(self, parent: Option<Self>) -> bool {
        match self {
            Self::Panel | Self::Label | Self::PushButton | Self::StateButton { .. } => {
                matches!(parent, None | Some(Self::Panel))
            }
        }
    }
}

/// Validate the complete paint hierarchy in parent-before-child order. A
/// numeric parent slot is never authority: both live selection and playback
/// have to supply a container in the same bounded Figure.
pub(super) fn valid_tree(frames: &[AppControlFrame]) -> bool {
    if frames.len() > MAX_APP_CONTROLS_PER_FIGURE {
        return false;
    }
    let mut slots = [None; MAX_APP_CONTROLS_PER_FIGURE];
    for frame in frames {
        if !frame.is_valid() || slots[frame.slot as usize].is_some() {
            return false;
        }
        let parent = match frame.parent_slot {
            None => None,
            Some(slot) => {
                let Some(parent) = slots.get(slot as usize).copied().flatten() else {
                    return false;
                };
                Some(parent)
            }
        };
        if !frame.kind.accepts_parent(parent) {
            return false;
        }
        slots[frame.slot as usize] = Some(frame.kind);
    }
    true
}

/// Hierarchy walks are bounded independently of input validation. This also
/// makes cancellation cleanup able to remove a whole valid subtree at once.
pub fn is_in_subtree(frames: &[AppControlFrame], mut slot: u32, root: u32) -> bool {
    for _ in 0..MAX_APP_CONTROLS_PER_FIGURE {
        if slot == root {
            return true;
        }
        let Some(parent) = frames
            .iter()
            .find(|frame| frame.slot == slot)
            .and_then(|frame| frame.parent_slot)
        else {
            return false;
        };
        slot = parent;
    }
    false
}

pub fn visible_in_hierarchy(frames: &[AppControlFrame], mut slot: u32) -> bool {
    for _ in 0..MAX_APP_CONTROLS_PER_FIGURE {
        let Some(frame) = frames.iter().find(|frame| frame.slot == slot) else {
            return false;
        };
        if !frame.visible {
            return false;
        }
        match frame.parent_slot {
            Some(parent) => slot = parent,
            None => return true,
        }
    }
    false
}
