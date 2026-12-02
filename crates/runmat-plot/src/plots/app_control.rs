//! Paint state for controls on the existing Figure surface.
//!
//! A frame is data, not a live receiver, callable root or input authority.
//! The Figure/Runtime owners validate control and canvas identity at input.

use super::app_grid::{GridCell, GridSpec};
use runmat_value::GraphicsGridChild;
use serde::{Deserialize, Deserializer, Serialize};
use std::borrow::Cow;

pub const MAX_APP_CONTROL_TEXT_BYTES: usize = 4_096;
pub const MAX_APP_CONTROLS_PER_FIGURE: usize = 64;
/// Largest resolved control coordinate in pixels. R2026a accepts any finite
/// Position, including normalized values far outside [0 1] (for example pixel
/// numbers left in normalized Units); 2^24 keeps every coordinate exact in the
/// painter's f32 space.
pub const MAX_APP_CONTROL_COORDINATE: f64 = 16_777_216.0;
pub const MAX_APP_GRID_CHILDREN: usize =
    MAX_APP_CONTROLS_PER_FIGURE + super::figure::UiTablePresentation::MAX_COMPONENTS;
pub const MAX_APP_LABEL_FONT_NAME_BYTES: usize = 1_024;

/// Live editor behavior shared by the original value, acknowledged frame
/// and focused input lease. Ordinary and modern editors stay single-line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AppEditorInputMode {
    #[default]
    SingleLine,
    Multiline,
}

impl AppEditorInputMode {
    pub fn accepts_text(self, text: &str) -> bool {
        text.len() <= MAX_APP_CONTROL_TEXT_BYTES
            && !text.contains(['\r', '\0'])
            && (self == Self::Multiline || !text.contains('\n'))
    }

    /// Normalize bounded Windows line breaks at input; never accept a lone
    /// carriage return or allocate from an over-limit paste.
    pub fn normalize_text(self, text: &str) -> Option<Cow<'_, str>> {
        if text.len() > MAX_APP_CONTROL_TEXT_BYTES {
            return None;
        }
        let text = if self == Self::Multiline && text.contains("\r\n") {
            Cow::Owned(text.replace("\r\n", "\n"))
        } else {
            Cow::Borrowed(text)
        };
        self.accepts_text(&text).then_some(text)
    }
}

/// A font-family request, never a path or a resource loader.
pub fn valid_app_label_font_name(name: &str) -> bool {
    name.len() <= MAX_APP_LABEL_FONT_NAME_BYTES
        && !name.trim().is_empty()
        && !name.chars().any(char::is_control)
}

pub(crate) fn bounded_app_control_frames<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<AppControlFrame>, D::Error> {
    super::figure::bounded_sequence::<_, _, MAX_APP_CONTROLS_PER_FIGURE>(deserializer)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum AppControlKind {
    Panel,
    ButtonGroup,
    TabGroup {
        location: TabLocation,
        selected_slot: Option<u32>,
    },
    Tab,
    GridLayout,
    Label,
    PushButton,
    StateButton {
        value: bool,
    },
    CheckBox {
        value: bool,
    },
    // The classic radio presenter is selected-only until it is qualified.
    #[serde(skip)]
    RadioButton {
        value: bool,
    },
    // Classic uicontrol styles whose state lives in `AppControlFrame::choice`.
    #[serde(skip)]
    Slider,
    #[serde(skip)]
    ListBox,
    #[serde(skip)]
    PopupMenu,
    // Live selected staging only. No replay or browser wire representation
    // exists until the native and browser editor presenters are enabled.
    #[serde(skip)]
    TextEditField,
    #[serde(skip)]
    NumericEditField,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum TabLocation {
    #[default]
    Top,
    Bottom,
    Left,
    Right,
}

impl TabLocation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Top => "top",
            Self::Bottom => "bottom",
            Self::Left => "left",
            Self::Right => "right",
        }
    }

    pub fn horizontal(self) -> bool {
        matches!(self, Self::Top | Self::Bottom)
    }

    /// Header and body of the RunMat tab skin in lower-left coordinates.
    /// Readback and painting use the same logical layout.
    pub fn regions(self, position: [f64; 4]) -> TabRegions {
        let [x, y, w, h] = position;
        let horizontal = 28.0_f64.min(h);
        let vertical = 104.0_f64.min(w);
        let (header, body) = match self {
            Self::Top => (
                [x, y + h - horizontal, w, horizontal],
                [x, y, w, h - horizontal],
            ),
            Self::Bottom => (
                [x, y, w, horizontal],
                [x, y + horizontal, w, h - horizontal],
            ),
            Self::Left => ([x, y, vertical, h], [x + vertical, y, w - vertical, h]),
            Self::Right => ([x + w - vertical, y, vertical, h], [x, y, w - vertical, h]),
        };
        TabRegions { header, body }
    }
}

pub struct TabRegions {
    pub header: [f64; 4],
    pub body: [f64; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AppTextAlignment {
    Left,
    Center,
    Right,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AppVerticalAlignment {
    Top,
    #[default]
    Center,
    Bottom,
}

impl AppVerticalAlignment {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Top => "top",
            Self::Center => "center",
            Self::Bottom => "bottom",
        }
    }
}

/// Button IconAlignment (R2026a Button properties page). Left, right, top
/// and bottom place the icon next to the text; the margins place it at the
/// button edge; center places it behind the text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AppIconAlignment {
    #[default]
    Left,
    Right,
    Center,
    LeftMargin,
    RightMargin,
    Top,
    Bottom,
}

impl AppIconAlignment {
    pub const ALL: [Self; 7] = [
        Self::Left,
        Self::Right,
        Self::Center,
        Self::LeftMargin,
        Self::RightMargin,
        Self::Top,
        Self::Bottom,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
            Self::Center => "center",
            Self::LeftMargin => "leftmargin",
            Self::RightMargin => "rightmargin",
            Self::Top => "top",
            Self::Bottom => "bottom",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AppFontWeight {
    #[default]
    Normal,
    Bold,
}

impl AppFontWeight {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Bold => "bold",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct AppLabelTextStyle {
    pub vertical_alignment: AppVerticalAlignment,
    pub italic: bool,
    pub font_weight: AppFontWeight,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub font_name: Option<String>,
    /// Text Interpreter (uilabel, uibutton, uicheckbox, uiradiobutton); `None` is the default, 'none'.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interpreter: Option<super::text_markup::TextInterpreter>,
}

impl AppLabelTextStyle {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppControlFrame {
    pub slot: u32,
    /// Slot of the direct container in this Figure. Roots omit the field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_slot: Option<u32>,
    /// Layout declaration only. The host resolves it against its real viewport.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<GridSpec>,
    /// Back-to-front order for the Grid's actual existing mixed children.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "bounded_grid_order"
    )]
    pub grid_child_order: Vec<GraphicsGridChild>,
    /// Position within a grid parent, in one-based inclusive tracks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_cell: Option<GridCell>,
    pub kind: AppControlKind,
    /// Only the live editor presenter consumes this mode. Editors cannot
    /// publish a replay wire frame.
    #[serde(skip)]
    pub editor_input: AppEditorInputMode,
    pub position: [f64; 4],
    pub text: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub tooltip: String,
    /// Edit-field Placeholder. Hosts paint it, muted, while `text` is empty.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub placeholder: String,
    /// FontSize in points. Hosts paint this size only when `font_size_set`;
    /// otherwise they paint their own default control text size.
    pub points: f64,
    /// The user assigned FontSize.
    #[serde(default, skip_serializing_if = "super::app_grid::is_false")]
    pub font_size_set: bool,
    pub font_color: Option<[f64; 3]>,
    pub background_color: Option<[f64; 3]>,
    /// Resolve the authored Grid's default fill from the Figure palette.
    /// With no mode and no RGB, old portable scenes remain transparent.
    #[serde(default, skip_serializing_if = "super::app_grid::is_false")]
    pub grid_background_from_theme: bool,
    pub alignment: AppTextAlignment,
    /// Slider, list box and pop-up menu state. Present exactly for those
    /// classic styles, which are selected-only.
    #[serde(skip)]
    pub choice: Option<AppChoiceState>,
    /// Button Icon: a predefined status icon or prepared pixels. The
    /// Runtime owner resolves files and arrays; hosts paint pixels only.
    #[serde(skip)]
    pub icon: Option<super::figure::UiTableIcon>,
    #[serde(skip)]
    pub icon_alignment: AppIconAlignment,
    /// Classic uicontrol pointer and key routing and selection highlight.
    #[serde(skip)]
    pub classic_input: AppClassicInput,
    #[serde(default, skip_serializing_if = "AppLabelTextStyle::is_default")]
    pub label_text_style: AppLabelTextStyle,
    /// Panel and button group border (BorderType, BorderWidth, BorderColor,
    /// HighlightColor). Other controls keep the default.
    #[serde(default, skip_serializing_if = "AppPanelBorder::is_default")]
    pub panel_border: AppPanelBorder,
    /// Panel Clipping 'off': children paint outside the panel's content box
    /// (clipped to the Figure only).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub children_unclipped: bool,
    /// Units 'normalized': Position as fractions of the parent's content
    /// box. Hosts resolve it against the parent they paint, so the control
    /// follows window and parent resizes; `position` holds the pixel
    /// rectangle at the parent size the Runtime last knew.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalized_position: Option<[f64; 4]>,
    /// Panel Scrollable 'on': the host scrolls the panel's content when its
    /// children extend past the content box.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub scrollable: bool,
    /// Edit field Editable 'off': the text can be selected and copied but
    /// not changed.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub read_only: bool,
    pub wrap: bool,
    pub visible: bool,
    pub enabled: bool,
}

/// R2026a Panel BorderType.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AppBorderType {
    /// A solid line in BorderColor (the default).
    #[default]
    Line,
    None,
    EtchedIn,
    EtchedOut,
    BeveledIn,
    BeveledOut,
}

impl AppBorderType {
    pub const NAMES: [(&'static str, Self); 6] = [
        ("line", Self::Line),
        ("none", Self::None),
        ("etchedin", Self::EtchedIn),
        ("etchedout", Self::EtchedOut),
        ("beveledin", Self::BeveledIn),
        ("beveledout", Self::BeveledOut),
    ];

    pub fn parse(name: &str) -> Option<Self> {
        Self::NAMES
            .iter()
            .find(|(candidate, _)| candidate.eq_ignore_ascii_case(name.trim()))
            .map(|(_, border)| *border)
    }

    pub fn as_str(self) -> &'static str {
        Self::NAMES
            .iter()
            .find(|(_, border)| *border == self)
            .map(|(name, _)| *name)
            .expect("every border type is named")
    }
}

/// Largest BorderWidth in pixels a host paints.
pub const MAX_APP_PANEL_BORDER_WIDTH: f64 = 64.0;

/// A panel's border. `color` (BorderColor) paints 'line' borders and the
/// shadow side of etched and beveled ones; `highlight` (HighlightColor)
/// paints their lit side. `None` colors take the theme border color.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppPanelBorder {
    pub border_type: AppBorderType,
    pub width: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub highlight: Option<[f64; 3]>,
}

impl Default for AppPanelBorder {
    fn default() -> Self {
        Self {
            border_type: AppBorderType::Line,
            width: 1.0,
            color: None,
            highlight: None,
        }
    }
}

impl AppPanelBorder {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn is_valid(&self) -> bool {
        let unit = |color: &Option<[f64; 3]>| {
            color.is_none_or(|rgb| rgb.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)))
        };
        self.width.is_finite()
            && (0.0..=MAX_APP_PANEL_BORDER_WIDTH).contains(&self.width)
            && unit(&self.color)
            && unit(&self.highlight)
    }
}

/// What a classic uicontrol asks its host to report beyond the Callback.
/// The Runtime owner sets the flags from ButtonDownFcn, KeyPressFcn,
/// KeyReleaseFcn, HitTest, Selected and SelectionHighlight.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AppClassicInput {
    /// Report a right-button press, or a left-button press while the
    /// control is disabled (ButtonDownFcn).
    pub button_down: bool,
    /// Report key presses while the control has keyboard focus.
    pub key_press: bool,
    /// Report key releases while the control has keyboard focus.
    pub key_release: bool,
    /// Report the presented size of a panel or button group when it first
    /// shows and when it changes (SizeChangedFcn or ResizeFcn).
    pub size_changed: bool,
    /// HitTest 'off' or PickableParts 'none': pointer presses never select
    /// this control.
    pub hit_test_off: bool,
    /// PickableParts 'all': an invisible control still reports ButtonDown
    /// for presses over its position.
    pub pick_invisible: bool,
    /// Enable 'inactive': the control paints as enabled and takes no
    /// pointer or key input; a left press reports ButtonDown.
    pub inactive: bool,
    /// Selected and SelectionHighlight are both 'on': paint the selection
    /// outline.
    pub highlighted: bool,
}

fn bounded_grid_order<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<GraphicsGridChild>, D::Error> {
    super::figure::bounded_sequence::<_, _, MAX_APP_GRID_CHILDREN>(deserializer)
}

/// Most items a classic list box or pop-up menu presents.
pub const MAX_APP_CHOICE_ITEMS: usize = 4_096;

/// Control text size, in egui points, when FontSize was not assigned: the
/// documented default FontSize (12) of every app component, so MATLAB's
/// default component widths fit their default text. Colors and styling keep
/// the Desktop look; an assigned FontSize overrides this.
pub const DEFAULT_APP_CONTROL_TEXT_POINTS: f32 = 12.0;

/// The documented default uicontrol SliderStep `[minor major]`.
pub const DEFAULT_APP_SLIDER_STEP: [f64; 2] = [0.01, 0.1];

/// State of a classic slider, list box or pop-up menu. The Runtime owner
/// writes it; hosts paint it and turn gestures into an
/// [`runmat_value::GraphicsAppControlChoice`] without changing it.
#[derive(Clone, Debug, PartialEq)]
pub enum AppChoiceState {
    Slider {
        value: f64,
        min: f64,
        max: f64,
        /// SliderStep: minor and major steps as fractions of Max - Min.
        step: [f64; 2],
    },
    List {
        items: Vec<String>,
        /// Zero-based selected items, in the order the language set them.
        selected: Vec<u32>,
        /// Zero-based ListboxTop.
        top: u32,
        /// Max - Min > 1: the list box admits several selected items.
        multiselect: bool,
    },
}

impl AppChoiceState {
    pub fn defaults(kind: AppControlKind) -> Option<Self> {
        match kind {
            AppControlKind::Slider => Some(Self::Slider {
                value: 0.0,
                min: 0.0,
                max: 1.0,
                step: DEFAULT_APP_SLIDER_STEP,
            }),
            AppControlKind::ListBox | AppControlKind::PopupMenu => Some(Self::List {
                items: Vec::new(),
                selected: vec![0],
                top: 0,
                multiselect: false,
            }),
            _ => None,
        }
    }

    fn fits(&self, kind: AppControlKind) -> bool {
        match self {
            Self::Slider {
                value,
                min,
                max,
                step,
            } => {
                kind == AppControlKind::Slider
                    && value.is_finite()
                    && min.is_finite()
                    && max.is_finite()
                    && step.iter().all(|step| step.is_finite() && *step > 1e-6)
                    && step[0] <= step[1]
            }
            Self::List {
                items, selected, ..
            } => {
                matches!(kind, AppControlKind::ListBox | AppControlKind::PopupMenu)
                    && items.len() <= MAX_APP_CHOICE_ITEMS
                    && selected.len() <= MAX_APP_CHOICE_ITEMS
                    && items
                        .iter()
                        .try_fold(0usize, |bytes, item| bytes.checked_add(item.len()))
                        .is_some_and(|bytes| bytes <= MAX_APP_CONTROL_TEXT_BYTES)
            }
        }
    }

    /// The R2026a uicontrol renders a slider only with Min < Max and Min <=
    /// Value <= Max, a list box only with every Value index in range (and
    /// one index unless Max - Min > 1), and a pop-up menu only with a
    /// nonempty String and one Value index in range. Otherwise the control
    /// is not drawn until its properties are consistent again.
    pub fn renderable(&self, kind: AppControlKind) -> bool {
        match self {
            Self::Slider {
                value, min, max, ..
            } => min < max && (*min..=*max).contains(value),
            Self::List {
                items,
                selected,
                multiselect,
                ..
            } => {
                let in_range = selected.iter().all(|&index| (index as usize) < items.len());
                match kind {
                    AppControlKind::PopupMenu => {
                        !items.is_empty() && selected.len() == 1 && in_range
                    }
                    _ => in_range && (*multiselect || selected.len() == 1),
                }
            }
        }
    }

    fn retained_bytes(&self) -> Option<usize> {
        match self {
            Self::Slider { .. } => Some(0),
            Self::List {
                items, selected, ..
            } => items
                .iter()
                .try_fold(
                    crate::plots::clone_budget::vec::<String>(items.capacity())?,
                    |bytes, item| bytes.checked_add(item.capacity()),
                )?
                .checked_add(crate::plots::clone_budget::vec::<u32>(selected.capacity())?),
        }
    }
}

impl AppControlFrame {
    pub fn defaults(slot: u32, kind: AppControlKind) -> Self {
        let (position, text, alignment) = match kind {
            AppControlKind::Panel | AppControlKind::ButtonGroup => {
                ([20.0, 20.0, 260.0, 221.0], "", AppTextAlignment::Left)
            }
            AppControlKind::TabGroup { .. } => {
                ([20.0, 20.0, 260.0, 221.0], "", AppTextAlignment::Center)
            }
            AppControlKind::Tab => ([0.0, 0.0, 1.0, 1.0], "Tab", AppTextAlignment::Center),
            AppControlKind::GridLayout => ([0.0, 0.0, 1.0, 1.0], "", AppTextAlignment::Center),
            AppControlKind::Label => ([100.0, 100.0, 31.0, 22.0], "Label", AppTextAlignment::Left),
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
            AppControlKind::CheckBox { .. } | AppControlKind::RadioButton { .. } => (
                [100.0, 100.0, 84.0, 22.0],
                "Check Box",
                AppTextAlignment::Left,
            ),
            AppControlKind::TextEditField => {
                ([100.0, 100.0, 100.0, 22.0], "", AppTextAlignment::Left)
            }
            AppControlKind::NumericEditField => {
                ([100.0, 100.0, 100.0, 22.0], "0", AppTextAlignment::Right)
            }
            AppControlKind::Slider | AppControlKind::ListBox | AppControlKind::PopupMenu => {
                ([20.0, 20.0, 60.0, 20.0], "", AppTextAlignment::Left)
            }
        };
        Self {
            slot,
            parent_slot: None,
            grid: (kind == AppControlKind::GridLayout).then(GridSpec::default),
            grid_child_order: Vec::new(),
            grid_cell: None,
            kind,
            editor_input: AppEditorInputMode::default(),
            position,
            text: text.into(),
            tooltip: String::new(),
            placeholder: String::new(),
            points: 12.0,
            font_size_set: false,
            font_color: None,
            background_color: None,
            grid_background_from_theme: false,
            alignment,
            choice: AppChoiceState::defaults(kind),
            icon: None,
            icon_alignment: AppIconAlignment::default(),
            classic_input: AppClassicInput::default(),
            label_text_style: AppLabelTextStyle::default(),
            panel_border: AppPanelBorder::default(),
            children_unclipped: false,
            normalized_position: None,
            scrollable: false,
            read_only: false,
            wrap: false,
            visible: true,
            enabled: true,
        }
    }

    /// A panel's content insets in pixels, `[left, top, right, bottom]`:
    /// the border (BorderWidth, doubled for etched borders) plus the title
    /// band when Title is not empty. Hosts place children in this box and the
    /// runtime reports it as InnerPosition.
    pub fn panel_content_insets(&self) -> [f64; 4] {
        let border = match self.panel_border.border_type {
            AppBorderType::None => 0.0,
            AppBorderType::EtchedIn | AppBorderType::EtchedOut => 2.0 * self.panel_border.width,
            _ => self.panel_border.width,
        };
        // The Desktop's 3-pixel content gutter inside a 1-pixel border.
        let inset = 3.0 + border;
        let title = if self.text.is_empty() {
            0.0
        } else {
            let points = if self.font_size_set {
                self.points
            } else {
                f64::from(DEFAULT_APP_CONTROL_TEXT_POINTS)
            };
            points + 8.0
        };
        [inset, inset + title, inset, inset]
    }

    pub fn is_valid(&self) -> bool {
        self.slot < MAX_APP_CONTROLS_PER_FIGURE as u32
            && (!self.grid_background_from_theme
                || (self.kind == AppControlKind::GridLayout && self.background_color.is_none()))
            && match (&self.grid, self.kind) {
                (Some(grid), AppControlKind::GridLayout) => grid.is_valid(),
                (None, AppControlKind::GridLayout) | (Some(_), _) => false,
                (None, _) => true,
            }
            && self.grid_cell.is_none_or(GridCell::is_valid)
            && (self.grid_child_order.is_empty() || self.grid.is_some())
            && self.grid_child_order.len() <= MAX_APP_GRID_CHILDREN
            && self
                .grid_child_order
                .iter()
                .enumerate()
                .all(|(i, child)| !self.grid_child_order[..i].contains(child))
            && (self.kind.has_text_style() || self.label_text_style.is_default())
            && self.panel_border.is_valid()
            && (self.kind.has_panel_body() || self.panel_border.is_default())
            && (self.kind.takes_interpreter() || self.label_text_style.interpreter.is_none())
            && self
                .label_text_style
                .font_name
                .as_deref()
                .is_none_or(valid_app_label_font_name)
            && self.position.iter().all(|coordinate| {
                coordinate.is_finite() && coordinate.abs() <= MAX_APP_CONTROL_COORDINATE
            })
            && self.position[2] > 0.0
            && self.position[3] > 0.0
            && self.normalized_position.is_none_or(|rect| {
                rect.iter()
                    .all(|value| value.is_finite() && value.abs() <= MAX_APP_CONTROL_COORDINATE)
                    && rect[2] >= 0.0
                    && rect[3] >= 0.0
            })
            && (!self.scrollable || self.kind.scrolls())
            && (!self.read_only || self.kind.is_edit_field())
            && self.points.is_finite()
            && 0.0 < self.points
            && self.points <= 512.0
            && self.text.len() <= MAX_APP_CONTROL_TEXT_BYTES
            && self.placeholder.len() <= MAX_APP_CONTROL_TEXT_BYTES
            && (self.placeholder.is_empty() || self.kind.is_edit_field())
            && (self.editor_input == AppEditorInputMode::SingleLine
                || self.kind == AppControlKind::TextEditField)
            && (!self.kind.is_edit_field() || self.editor_input.accepts_text(&self.text))
            && self.tooltip.len() <= MAX_APP_CONTROL_TEXT_BYTES
            && match (&self.choice, self.kind) {
                (Some(choice), kind) => choice.fits(kind),
                (None, kind) => !kind.has_choice(),
            }
            && (self.kind.has_text_style() || self.tooltip.is_empty())
            && [self.font_color, self.background_color]
                .iter()
                .flatten()
                .flatten()
                .all(|component| (0.0..=1.0).contains(component))
    }

    /// Literal colors override the theme only after an explicit property edit.
    pub fn grid_background(&self, palette: impl FnOnce() -> [u8; 3]) -> Option<[f64; 3]> {
        self.background_color.or_else(|| {
            self.grid_background_from_theme
                .then(|| palette().map(|channel| f64::from(channel) / 255.0))
        })
    }

    /// Use the selected Figure palette until the author assigns a color.
    /// Keep authored RGB components at language precision in the scene.
    pub fn label_font_color(&self, palette: impl FnOnce() -> [u8; 3]) -> [f64; 3] {
        debug_assert_eq!(self.kind, AppControlKind::Label);
        self.font_color
            .unwrap_or_else(|| palette().map(|channel| f64::from(channel) / 255.0))
    }

    /// Whether pointer and key gestures reach the control. A disabled or
    /// inactive control takes no input; an inactive one paints as enabled.
    pub fn takes_input(&self) -> bool {
        self.enabled && !self.classic_input.inactive
    }

    pub fn retained_payload_bytes(&self) -> Option<usize> {
        self.text
            .capacity()
            .checked_add(self.tooltip.capacity())?
            .checked_add(crate::plots::clone_budget::vec::<GraphicsGridChild>(
                self.grid_child_order.capacity(),
            )?)?
            .checked_add(
                self.label_text_style
                    .font_name
                    .as_ref()
                    .map_or(0, String::capacity),
            )?
            .checked_add(match &self.grid {
                Some(grid) => grid.retained_bytes()?,
                None => 0,
            })?
            .checked_add(
                self.choice
                    .as_ref()
                    .map_or(Some(0), AppChoiceState::retained_bytes)?,
            )
    }
}

/// Resolve the single mixed stacking order without making either child
/// family borrow the other's identity or changing its placement.
pub fn grid_children_in_paint_order(
    frames: &[AppControlFrame],
    tables: &[super::figure::UiTablePresentation],
    axes: impl Iterator<Item = (usize, super::app_grid::AppGridPlacement)> + Clone,
    parent: u32,
) -> Vec<GraphicsGridChild> {
    let Some(parent) = frames
        .iter()
        .find(|frame| frame.slot == parent && frame.grid.is_some())
    else {
        return Vec::new();
    };
    let belongs = |child: &GraphicsGridChild| match child {
        GraphicsGridChild::AppControl(slot) => frames
            .iter()
            .any(|frame| frame.slot == *slot && frame.parent_slot == Some(parent.slot)),
        GraphicsGridChild::UiTable(id) => tables.iter().any(|table| {
            table.id() == *id
                && table
                    .grid_placement()
                    .is_some_and(|placement| placement.parent_slot == parent.slot)
        }),
        GraphicsGridChild::UiAxes(index) => axes
            .clone()
            .any(|(axis, placement)| axis == *index && placement.parent_slot == parent.slot),
    };
    let mut order = parent
        .grid_child_order
        .iter()
        .filter(|child| belongs(child))
        .copied()
        .collect::<Vec<_>>();
    for child in frames
        .iter()
        .filter(|frame| frame.parent_slot == Some(parent.slot))
        .map(|frame| GraphicsGridChild::AppControl(frame.slot))
        .chain(
            tables
                .iter()
                .filter(|table| {
                    table
                        .grid_placement()
                        .is_some_and(|placement| placement.parent_slot == parent.slot)
                })
                .map(|table| GraphicsGridChild::UiTable(table.id())),
        )
        .chain(
            axes.filter(|(_, placement)| placement.parent_slot == parent.slot)
                .map(|(index, _)| GraphicsGridChild::UiAxes(index)),
        )
    {
        if !order.contains(&child) {
            order.push(child);
        }
    }
    order
}

impl AppControlKind {
    pub fn is_edit_field(self) -> bool {
        matches!(self, Self::TextEditField | Self::NumericEditField)
    }

    pub fn accepts_children(self) -> bool {
        matches!(
            self,
            Self::Panel | Self::ButtonGroup | Self::TabGroup { .. } | Self::Tab | Self::GridLayout
        )
    }

    pub fn is_pressable(self) -> bool {
        self.is_button()
            || self.has_choice()
            || matches!(self, Self::CheckBox { .. } | Self::RadioButton { .. })
    }

    /// Classic slider, list box and pop-up menu: their Value lives in
    /// [`AppChoiceState`], not in the kind.
    pub fn has_choice(self) -> bool {
        matches!(self, Self::Slider | Self::ListBox | Self::PopupMenu)
    }

    pub fn is_button(self) -> bool {
        matches!(self, Self::PushButton | Self::StateButton { .. })
    }

    pub fn value(self) -> Option<bool> {
        match self {
            Self::StateButton { value }
            | Self::CheckBox { value }
            | Self::RadioButton { value } => Some(value),
            _ => None,
        }
    }

    /// Keep a toggle's exact kind when changing its value.
    pub fn with_value(self, value: bool) -> Option<Self> {
        match self {
            Self::StateButton { .. } => Some(Self::StateButton { value }),
            Self::CheckBox { .. } => Some(Self::CheckBox { value }),
            Self::RadioButton { .. } => Some(Self::RadioButton { value }),
            _ => None,
        }
    }

    /// R2026a Label, Button, StateButton, CheckBox and RadioButton take an
    /// `Interpreter` ('none', 'tex', 'latex' or 'html') for their text.
    pub fn takes_interpreter(self) -> bool {
        self.is_button()
            || matches!(
                self,
                Self::Label | Self::CheckBox { .. } | Self::RadioButton { .. }
            )
    }

    pub fn has_styled_text(self) -> bool {
        self.is_button()
            || matches!(
                self,
                Self::Label | Self::CheckBox { .. } | Self::RadioButton { .. }
            )
            || self.has_choice()
    }

    /// Controls whose text takes FontName, FontWeight, FontAngle and a
    /// Tooltip: the styled-text controls, the edit fields, and panel and
    /// button group titles.
    pub fn has_text_style(self) -> bool {
        self.has_styled_text() || self.is_edit_field() || self.has_panel_body()
    }

    /// These controls expose InnerPosition as an alias of Position.
    pub fn has_matching_inner_position(self) -> bool {
        self.is_button()
            || matches!(
                self,
                Self::Label | Self::CheckBox { .. } | Self::RadioButton { .. }
            )
    }

    /// Keeping an ordinary Figure in its original plotting mode does not
    /// grant every app-only control or container permission to live on it.
    pub fn supports_ordinary_figure(self) -> bool {
        self.is_pressable()
            || matches!(
                self,
                Self::Label
                    | Self::Panel
                    | Self::ButtonGroup
                    | Self::GridLayout
                    | Self::TabGroup { .. }
                    | Self::Tab
                    | Self::TextEditField
                    | Self::NumericEditField
            )
    }

    /// The same typed relation governs live attachment and replay. None
    /// denotes a Figure; a leaf can never be a parent.
    pub fn accepts_parent(self, parent: Option<Self>) -> bool {
        match self {
            Self::Tab => matches!(parent, Some(Self::TabGroup { .. })),
            // These children do not participate in a ButtonGroup's exclusive
            // radio/toggle selection. State buttons still toggle themselves.
            Self::CheckBox { .. }
            | Self::Label
            | Self::GridLayout
            | Self::TextEditField
            | Self::NumericEditField
            | Self::PushButton
            | Self::StateButton { .. } => matches!(
                parent,
                None | Some(Self::Panel | Self::ButtonGroup | Self::Tab | Self::GridLayout)
            ),
            Self::TabGroup { .. } => matches!(
                parent,
                None | Some(Self::Panel | Self::ButtonGroup | Self::Tab | Self::GridLayout)
            ),
            Self::Panel | Self::ButtonGroup => {
                matches!(
                    parent,
                    None | Some(Self::Panel | Self::Tab | Self::GridLayout)
                )
            }
            Self::RadioButton { .. } | Self::Slider | Self::ListBox | Self::PopupMenu => {
                matches!(
                    parent,
                    None | Some(Self::Panel | Self::Tab | Self::ButtonGroup)
                )
            }
        }
    }

    pub fn selected_tab(self) -> Option<u32> {
        match self {
            Self::TabGroup { selected_slot, .. } => selected_slot,
            _ => None,
        }
    }

    /// Containers without text style that still keep UserData.
    /// Tab groups and tabs have a Tooltip but no text style.
    pub fn has_tooltip_only(self) -> bool {
        matches!(self, Self::TabGroup { .. } | Self::Tab)
    }

    pub fn keeps_container_user_data(self) -> bool {
        matches!(self, Self::GridLayout | Self::TabGroup { .. } | Self::Tab)
    }

    pub fn has_tab_header(self) -> bool {
        matches!(self, Self::TabGroup { .. })
    }

    pub fn has_panel_title(self) -> bool {
        self.has_panel_body() || self == Self::Tab
    }

    pub fn has_panel_body(self) -> bool {
        matches!(self, Self::Panel | Self::ButtonGroup)
    }

    /// Containers with Scrollable: panels, button groups and tabs.
    pub fn scrolls(self) -> bool {
        self.has_panel_body() || self == Self::Tab
    }

    /// Containers with Units, AutoResizeChildren, ButtonDownFcn and
    /// SizeChangedFcn (R2026a Panel, ButtonGroup, TabGroup and Tab pages).
    pub fn has_container_callbacks(self) -> bool {
        self.has_panel_body() || matches!(self, Self::TabGroup { .. } | Self::Tab)
    }
}

/// Validate the complete paint hierarchy in parent-before-child order. A
/// numeric parent slot is never authority: both live selection and playback
/// have to supply a container in the same bounded Figure.
pub(super) fn valid_tree(frames: &[AppControlFrame]) -> bool {
    if frames.len() > MAX_APP_CONTROLS_PER_FIGURE {
        return false;
    }
    let mut slots: [Option<&AppControlFrame>; MAX_APP_CONTROLS_PER_FIGURE] =
        [None; MAX_APP_CONTROLS_PER_FIGURE];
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
        if !frame.kind.accepts_parent(parent.map(|parent| parent.kind)) {
            return false;
        }
        match (
            parent.and_then(|parent| parent.grid.as_ref()),
            frame.grid_cell,
        ) {
            (Some(grid), Some(cell)) if grid.contains(cell) => {}
            (None, None) => {}
            _ => return false,
        }
        slots[frame.slot as usize] = Some(frame);
    }
    frames.iter().all(|group| {
        if group.kind == AppControlKind::ButtonGroup {
            let mut members = direct_radios(frames, group.slot).peekable();
            return members.peek().is_none()
                || members
                    .filter(|frame| frame.kind.value() == Some(true))
                    .count()
                    == 1;
        }
        let AppControlKind::TabGroup { selected_slot, .. } = group.kind else {
            return true;
        };
        let mut tabs = direct_tabs(frames, group.slot);
        match selected_slot {
            None => tabs.next().is_none(),
            Some(slot) => tabs.any(|tab| tab.slot == slot),
        }
    })
}

/// Radio membership is an immediate ButtonGroup edge. Ordinary child
/// controls and radios in nested containers do not participate.
pub fn direct_radios(
    frames: &[AppControlFrame],
    group: u32,
) -> impl Iterator<Item = &AppControlFrame> {
    frames.iter().filter(move |frame| {
        frame.parent_slot == Some(group) && matches!(frame.kind, AppControlKind::RadioButton { .. })
    })
}

pub fn classic_radio_parent(
    frames: &[AppControlFrame],
    kind: AppControlKind,
    parent: Option<u32>,
) -> Option<u32> {
    if !matches!(kind, AppControlKind::RadioButton { .. }) {
        return None;
    }
    parent.filter(|slot| {
        frames
            .iter()
            .any(|frame| frame.slot == *slot && frame.kind == AppControlKind::ButtonGroup)
    })
}

pub fn direct_tabs(
    frames: &[AppControlFrame],
    group: u32,
) -> impl Iterator<Item = &AppControlFrame> {
    frames
        .iter()
        .filter(move |frame| frame.parent_slot == Some(group) && frame.kind == AppControlKind::Tab)
}

/// Maintain a selected direct child after insertion or subtree deletion.
/// A newly populated group selects its first tab. If that tab is removed,
/// this skin keeps the list usable by selecting its first remaining tab.
pub fn reconcile_tab_selection(frames: &mut [AppControlFrame]) {
    for index in 0..frames.len() {
        let AppControlKind::TabGroup {
            location,
            selected_slot,
        } = frames[index].kind
        else {
            continue;
        };
        let group = frames[index].slot;
        let valid =
            selected_slot.filter(|slot| direct_tabs(frames, group).any(|tab| tab.slot == *slot));
        let selected_slot = valid.or_else(|| direct_tabs(frames, group).next().map(|tab| tab.slot));
        frames[index].kind = AppControlKind::TabGroup {
            location,
            selected_slot,
        };
    }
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
        if frame.kind == AppControlKind::Tab {
            let Some(group) = frame
                .parent_slot
                .and_then(|group| frames.iter().find(|item| item.slot == group))
            else {
                return false;
            };
            if group.kind.selected_tab() != Some(slot) {
                return false;
            }
        }
        match frame.parent_slot {
            Some(parent) => slot = parent,
            None => return true,
        }
    }
    false
}
