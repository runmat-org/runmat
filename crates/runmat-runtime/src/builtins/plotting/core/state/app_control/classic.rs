//! Classic UIControl call forms backed by the selected app-control owner.

use super::{label_text, AppControlKind, BuiltinResult, Value};

/// Classic properties every uicontrol style keeps, as MATLAB does (R2026a
/// uicontrol properties page). Min/Max: toggles use the endpoints as values,
/// editors use their difference to select single-line or multiline input,
/// sliders and list boxes copy them into their choice state.
/// `stored_value` owns Value for push buttons, text and edit controls.
/// `slider_step` and `listbox_top` (zero-based) own SliderStep and ListboxTop
/// for the styles without a choice state; a slider owns its SliderStep, and a
/// list box or pop-up menu its ListboxTop, in [`AppChoiceState`].
///
/// [`AppChoiceState`]: runmat_plot::plots::app_control::AppChoiceState
///
/// The same struct owns the classic language properties that have no painted
/// projection of their own: Units and FontUnits (Position and FontSize stay in
/// pixels and points in the frame), Interruptible and BusyAction (read by
/// the callback dispatcher), HitTest, Selected and SelectionHighlight
/// (projected into [`AppClassicInput`]).
///
/// [`AppClassicInput`]: runmat_plot::plots::app_control::AppClassicInput
#[derive(Clone, Copy)]
pub(super) struct ControlRange {
    pub(super) min: f64,
    pub(super) max: f64,
    pub(super) stored_value: f64,
    pub(super) slider_step: [f64; 2],
    pub(super) listbox_top: u32,
    pub(super) units: Units,
    pub(super) font_units: FontUnits,
    pub(super) interruptible: bool,
    pub(super) busy_cancel: bool,
    pub(super) hit_test: bool,
    pub(super) selected: bool,
    pub(super) selection_highlight: bool,
    /// PickableParts (R2026a UIControl properties): 'visible', 'all' or
    /// 'none'.
    pub(super) pickable_parts: PickableParts,
    /// Enable 'inactive': painted enabled, no input (projected into
    /// `AppClassicInput::inactive`; `frame.enabled` stays true).
    pub(super) inactive: bool,
    /// Panel Scrollable and AutoResizeChildren (panels only). Clipping
    /// lives in the frame (`children_unclipped`), which the host paints.
    pub(super) scrollable: bool,
    pub(super) auto_resize_children: bool,
    /// The parent's size in pixels when this copy was read for an edit
    /// (normalized Units). Not a language property.
    pub(super) parent_size: [f64; 2],
}

impl Default for ControlRange {
    fn default() -> Self {
        Self {
            min: 0.0,
            max: 1.0,
            stored_value: 0.0,
            slider_step: runmat_plot::plots::app_control::DEFAULT_APP_SLIDER_STEP,
            listbox_top: 0,
            units: Units::Pixels,
            font_units: FontUnits::Points,
            interruptible: true,
            busy_cancel: false,
            hit_test: true,
            selected: false,
            selection_highlight: true,
            pickable_parts: PickableParts::Visible,
            inactive: false,
            scrollable: false,
            auto_resize_children: true,
            parent_size: [560.0, 420.0],
        }
    }
}

/// Which clicks a uicontrol can capture: only while visible, also while
/// invisible ('all'), or none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PickableParts {
    Visible,
    All,
    None,
}

impl PickableParts {
    pub(super) fn parse(value: &Value, name: &'static str) -> BuiltinResult<Self> {
        match super::language::text(value, 8, name)?
            .to_ascii_lowercase()
            .as_str()
        {
            "visible" => Ok(Self::Visible),
            "all" => Ok(Self::All),
            "none" => Ok(Self::None),
            _ => Err(super::failure(
                name,
                "PickableParts must be 'visible', 'all' or 'none'",
            )),
        }
    }

    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Visible => "visible",
            Self::All => "all",
            Self::None => "none",
        }
    }
}

/// Pixels per inch. RunMat lays out app controls in logical pixels at 96
/// per inch, as MATLAB does on a standard-resolution display.
const PIXELS_PER_INCH: f64 = 96.0;

/// uicontrol Units (R2026a UIControl properties: Position and Extent units).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Units {
    Pixels,
    Normalized,
    Inches,
    Centimeters,
    Points,
    Characters,
}

impl Units {
    pub(super) fn parse(value: &Value, name: &'static str) -> BuiltinResult<Self> {
        Ok(
            match super::language::text(value, 16, name)?
                .to_ascii_lowercase()
                .as_str()
            {
                "pixels" => Self::Pixels,
                "normalized" => Self::Normalized,
                "inches" => Self::Inches,
                "centimeters" => Self::Centimeters,
                "points" => Self::Points,
                "characters" => Self::Characters,
                _ => {
                    return Err(super::failure(
                        name,
                        "Units must be 'pixels', 'normalized', 'inches', 'centimeters', 'points' or 'characters'",
                    ))
                }
            },
        )
    }

    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Pixels => "pixels",
            Self::Normalized => "normalized",
            Self::Inches => "inches",
            Self::Centimeters => "centimeters",
            Self::Points => "points",
            Self::Characters => "characters",
        }
    }

    /// Pixels per unit along x and y.
    fn scale(self, parent_size: [f64; 2]) -> [f64; 2] {
        match self {
            Self::Pixels => [1.0, 1.0],
            Self::Normalized => parent_size,
            Self::Inches => [PIXELS_PER_INCH; 2],
            Self::Centimeters => [PIXELS_PER_INCH / 2.54; 2],
            Self::Points => [PIXELS_PER_INCH / 72.0; 2],
            Self::Characters => character_size(),
        }
    }

    /// A pixel rectangle `[left bottom width height]` in these units.
    pub(super) fn pixels_in_units(self, rect: [f64; 4], parent_size: [f64; 2]) -> [f64; 4] {
        let [x, y] = self.scale(parent_size);
        [rect[0] / x, rect[1] / y, rect[2] / x, rect[3] / y]
    }

    /// A rectangle in these units as pixels.
    pub(super) fn to_pixels(self, rect: [f64; 4], parent_size: [f64; 2]) -> [f64; 4] {
        let [x, y] = self.scale(parent_size);
        [rect[0] * x, rect[1] * y, rect[2] * x, rect[3] * y]
    }
}

/// uicontrol FontUnits. FontSize is stored in points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FontUnits {
    Points,
    Pixels,
    Inches,
    Centimeters,
    Normalized,
}

impl FontUnits {
    pub(super) fn parse(value: &Value, name: &'static str) -> BuiltinResult<Self> {
        Ok(
            match super::language::text(value, 16, name)?
                .to_ascii_lowercase()
                .as_str()
            {
                "points" => Self::Points,
                "pixels" => Self::Pixels,
                "inches" => Self::Inches,
                "centimeters" => Self::Centimeters,
                "normalized" => Self::Normalized,
                _ => return Err(super::failure(
                    name,
                    "FontUnits must be 'points', 'pixels', 'inches', 'centimeters' or 'normalized'",
                )),
            },
        )
    }

    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Points => "points",
            Self::Pixels => "pixels",
            Self::Inches => "inches",
            Self::Centimeters => "centimeters",
            Self::Normalized => "normalized",
        }
    }

    /// Points per font unit. Normalized sizes are fractions of the control
    /// height.
    fn points(self, control_height_pixels: f64) -> f64 {
        match self {
            Self::Points => 1.0,
            Self::Pixels => 72.0 / PIXELS_PER_INCH,
            Self::Inches => 72.0,
            Self::Centimeters => 72.0 / 2.54,
            Self::Normalized => control_height_pixels * 72.0 / PIXELS_PER_INCH,
        }
    }

    pub(super) fn points_in_units(self, points: f64, control_height_pixels: f64) -> f64 {
        points / self.points(control_height_pixels)
    }

    pub(super) fn to_points(self, size: f64, control_height_pixels: f64) -> f64 {
        size * self.points(control_height_pixels)
    }
}

/// One 'characters' unit: the width of the letter x and the line height of
/// the default UI font at the default control text size.
fn character_size() -> [f64; 2] {
    let size = f64::from(runmat_plot::plots::app_control::DEFAULT_APP_CONTROL_TEXT_POINTS);
    let [width, _] = text_extent("x", size);
    let [_, height] = text_extent("", size);
    [width, height]
}

/// Width and height in pixels of `text` laid out in the UI font (Inter
/// Regular, the face the hosts paint control text with) at `size` pixels
/// per em: the widest line by glyph advances with kerning-free spacing, and
/// one line height per line (ascender - descender + line gap). Empty text
/// has one line.
pub(super) fn text_extent(text: &str, size: f64) -> [f64; 2] {
    let Ok(face) = ttf_parser::Face::parse(runmat_plot::ui_font_data::INTER_REGULAR, 0) else {
        return [0.0, 0.0];
    };
    let scale = size / f64::from(face.units_per_em());
    let line =
        f64::from(face.ascender()) - f64::from(face.descender()) + f64::from(face.line_gap());
    let lines: Vec<&str> = text.split('\n').collect();
    let width = lines
        .iter()
        .map(|line| {
            line.chars()
                .map(|ch| {
                    face.glyph_index(ch)
                        .or_else(|| face.glyph_index('?'))
                        .and_then(|glyph| face.glyph_hor_advance(glyph))
                        .map_or(0.0, f64::from)
                })
                .sum::<f64>()
        })
        .fold(0.0, f64::max);
    [width * scale, line * scale * lines.len() as f64]
}

/// The pixel size of the area a classic control's Position is relative to:
/// the content box of its Panel or ButtonGroup (inside the border and below
/// the title, where hosts place children), its Tab, or the Figure.
pub(super) fn parent_size(state: &super::FigureState, parent_slot: Option<u32>) -> [f64; 2] {
    content_size(state, parent_slot, 0).map(|extent| extent.max(1.0))
}

fn content_size(state: &super::FigureState, slot: Option<u32>, depth: usize) -> [f64; 2] {
    let frame = slot.and_then(|slot| {
        state
            .figure
            .app_control_frames()
            .iter()
            .find(|frame| frame.slot == slot)
    });
    let Some(frame) = frame else {
        let position = state.position_for_property();
        return [position[2], position[3]];
    };
    // A normalized container resolves against its own parent, as hosts do.
    let outer = match frame.normalized_position {
        Some([_, _, width, height])
            if depth < runmat_plot::plots::app_control::MAX_APP_CONTROLS_PER_FIGURE =>
        {
            let [parent_width, parent_height] =
                content_size(state, frame.parent_slot, depth + 1).map(|extent| extent.max(1.0));
            [width * parent_width, height * parent_height]
        }
        _ => [frame.position[2], frame.position[3]],
    };
    if frame.kind.has_panel_body() {
        let [left, top, right, bottom] = frame.panel_content_insets();
        [
            (outer[0] - left - right).max(0.0),
            (outer[1] - top - bottom).max(0.0),
        ]
    } else {
        outer
    }
}

/// Store a Position given in `range.units`. The frame keeps the pixel
/// rectangle at the parent size this edit read and, in normalized Units,
/// the normalized rectangle itself, which hosts resolve at paint time so the
/// control follows parent and window resizes.
pub(super) fn store_position(
    frame: &mut runmat_plot::plots::app_control::AppControlFrame,
    range: &ControlRange,
    rect: [f64; 4],
    name: &'static str,
) -> BuiltinResult<()> {
    let pixels = range.units.to_pixels(rect, range.parent_size);
    if pixels[2] < 0.0 || pixels[3] < 0.0 {
        return Err(super::failure(
            name,
            "Position width and height must be nonnegative",
        ));
    }
    frame.position = pixels;
    frame.normalized_position = (range.units == Units::Normalized).then_some(rect);
    Ok(())
}

/// After a Units change: the displayed rectangle stays where it is, held as
/// a normalized rectangle only in normalized Units.
pub(super) fn retarget_units(
    frame: &mut runmat_plot::plots::app_control::AppControlFrame,
    range: &ControlRange,
) {
    let pixels = pixel_position(frame, range.parent_size);
    frame.position = pixels;
    frame.normalized_position = (range.units == Units::Normalized)
        .then(|| Units::Normalized.pixels_in_units(pixels, range.parent_size));
}

/// The frame's pixel rectangle in a parent of this size.
pub(super) fn pixel_position(
    frame: &runmat_plot::plots::app_control::AppControlFrame,
    parent_size: [f64; 2],
) -> [f64; 4] {
    frame.normalized_position.map_or(frame.position, |rect| {
        Units::Normalized.to_pixels(rect, parent_size)
    })
}

/// Position in the control's Units; a normalized rectangle reads back as
/// it was set.
pub(super) fn position_in_units(
    frame: &runmat_plot::plots::app_control::AppControlFrame,
    range: &ControlRange,
    parent_size: [f64; 2],
) -> [f64; 4] {
    match (range.units, frame.normalized_position) {
        (Units::Normalized, Some(rect)) => rect,
        (units, _) => units.pixels_in_units(pixel_position(frame, parent_size), parent_size),
    }
}

/// The parent size a constructor's normalized Position refers to: the
/// explicit parent (positional or a Parent pair), else the current Figure.
/// An unresolved parent falls back to the default Figure size; the
/// constructor reports the parent error itself.
/// The constructed control's parent content size in pixels, and whether its
/// Figure is an ordinary `figure` (not a `uifigure`).
pub(super) fn construction_parent(
    parent: Option<&Value>,
    args: crate::call::FunctionArgumentView<'_>,
    name: &'static str,
) -> ([f64; 2], bool) {
    // Select the parent before taking the registry: selection reads it.
    let selection = match parent {
        Some(value) => super::super::super::properties::select_graphics_property(value, name)
            .ok()
            .flatten(),
        None => args
            .chunks_exact(2)
            .find(|pair| {
                super::language::text(&pair[0], 32, name)
                    .is_ok_and(|key| key.eq_ignore_ascii_case("Parent"))
            })
            .and_then(|pair| {
                super::super::super::properties::select_graphics_property(&pair[1], name)
                    .ok()
                    .flatten()
            }),
    };
    let guard = super::registry();
    let explicit = selection.and_then(|selection| {
        let state = selection.validate(&guard).ok()?;
        let size = match selection.receiver().kind() {
            runmat_value::GraphicsReceiverKind::AppControl { slot, .. } => {
                parent_size(state, Some(slot))
            }
            _ => parent_size(state, None),
        };
        Some((size, classic_figure(state)))
    });
    explicit
        .or_else(|| {
            guard
                .figures
                .get(&guard.current)
                .map(|state| (parent_size(state, None), classic_figure(state)))
        })
        // With no Figure, the constructor opens an ordinary one.
        .unwrap_or((ControlRange::default().parent_size, true))
}

fn classic_figure(state: &super::FigureState) -> bool {
    state.figure.kind() != runmat_plot::plots::figure::FigureKind::Ui
}

/// Classic properties read through Units, FontUnits and the classic
/// policy fields. Other properties fall through to the shared reader.
pub(super) fn read(
    frame: &runmat_plot::plots::app_control::AppControlFrame,
    range: &ControlRange,
    parent_size: [f64; 2],
    // The authored TooltipString or CData, whichever `property` names.
    tooltip: Option<&super::callbacks::GraphicsValueToken>,
    runtime: &super::RuntimeContext,
    property: &str,
    name: &'static str,
) -> BuiltinResult<Option<Value>> {
    let row = |values: [f64; 4]| {
        runmat_value::Tensor::new(values.to_vec(), vec![1, 4])
            .map(Value::Tensor)
            .map_err(|_| super::failure(name, "control position cannot be materialized"))
    };
    let text = |text: &str| Value::CharArray(runmat_value::CharArray::new_row(text));
    let switch = Value::Bool;
    Ok(Some(match property.to_ascii_lowercase().as_str() {
        "position" | "innerposition" | "outerposition" => {
            row(position_in_units(frame, range, parent_size))?
        }
        "units" => text(range.units.as_str()),
        "fontunits" => text(range.font_units.as_str()),
        "fontsize" => Value::Num(
            range
                .font_units
                .points_in_units(frame.points, frame.position[3]),
        ),
        "extent" => {
            let size = if frame.font_size_set {
                frame.points
            } else {
                f64::from(runmat_plot::plots::app_control::DEFAULT_APP_CONTROL_TEXT_POINTS)
            };
            let [width, height] = text_extent(&frame.text, size);
            row(range
                .units
                .pixels_in_units([0.0, 0.0, width, height], parent_size))?
        }
        "cdata" => match tooltip {
            Some(value) => value.resolve_in_context(Some(runtime)).ok_or_else(|| {
                super::failure(name, "control value belongs to a retired runtime")
            })?,
            None => Value::Tensor(runmat_value::Tensor::zeros(vec![0, 0])),
        },
        "tooltipstring" => match tooltip {
            Some(value) => value.resolve_in_context(Some(runtime)).ok_or_else(|| {
                super::failure(name, "control value belongs to a retired runtime")
            })?,
            None => text(&frame.tooltip),
        },
        "foregroundcolor" => super::color(frame.font_color, name)?,
        // [] when the theme supplies the color, as set accepts.
        "backgroundcolor" => super::color(frame.background_color, name)?,
        "enable" if range.inactive => text("inactive"),
        "enable" => switch(frame.enabled),
        "horizontalalignment" => text(match frame.alignment {
            runmat_plot::plots::app_control::AppTextAlignment::Left => "left",
            runmat_plot::plots::app_control::AppTextAlignment::Center => "center",
            runmat_plot::plots::app_control::AppTextAlignment::Right => "right",
        }),
        "interruptible" => switch(range.interruptible),
        "busyaction" => text(if range.busy_cancel { "cancel" } else { "queue" }),
        "hittest" => switch(range.hit_test),
        "pickableparts" => text(range.pickable_parts.as_str()),
        "selected" => switch(range.selected),
        "selectionhighlight" => switch(range.selection_highlight),
        _ => return Ok(None),
    }))
}

/// Project the classic routing and highlight properties into the frame.
pub(super) fn project_input(
    frame: &mut runmat_plot::plots::app_control::AppControlFrame,
    range: &ControlRange,
    callbacks: [bool; super::activation::INPUT_ROLES],
) {
    frame.classic_input = runmat_plot::plots::app_control::AppClassicInput {
        button_down: callbacks[0],
        key_press: callbacks[1],
        key_release: callbacks[2],
        size_changed: callbacks[3] || callbacks[4],
        hit_test_off: !range.hit_test || range.pickable_parts == PickableParts::None,
        pick_invisible: range.pickable_parts == PickableParts::All,
        highlighted: range.selected && range.selection_highlight,
        inactive: range.inactive,
    };
}

/// After ButtonDownFcn, KeyPressFcn or KeyReleaseFcn changed, publish the
/// frame flags that tell the host which gestures to report.
pub(super) async fn sync_input(
    runtime: &super::RuntimeContext,
    work: &super::CoordinateWork<'_>,
    selection: &super::GraphicsPropertySelection,
    name: &'static str,
) -> BuiltinResult<()> {
    let (range, callbacks) = {
        let guard = super::registry();
        let state = selection
            .validate(&guard)
            .map_err(|error| super::map_figure_error(name, error))?;
        let slot = super::owned_slot(runtime, selection, state, name)?;
        let entry = &state.app_controls[&slot];
        (
            entry.properties.classic_range.unwrap_or_default(),
            std::array::from_fn(|index| entry.input_actions[index].is_some()),
        )
    };
    let defer = runtime.graphics_callback_mutation().is_some();
    let ((), updated) = super::update_frame(
        runtime,
        work,
        selection,
        name,
        |frame| {
            project_input(frame, &range, callbacks);
            Ok(())
        },
        defer,
    )?;
    super::complete_update(runtime, work, updated, defer).await
}

impl ControlRange {
    pub(super) fn value(self, checked: bool) -> f64 {
        if checked {
            self.max
        } else {
            self.min
        }
    }

    pub(super) fn checked(self, value: f64) -> Option<bool> {
        if value == self.min {
            Some(false)
        } else if value == self.max {
            Some(true)
        } else {
            None
        }
    }
}

pub(super) fn style_name(kind: AppControlKind) -> Option<&'static str> {
    match kind {
        AppControlKind::PushButton => Some("pushbutton"),
        AppControlKind::StateButton { .. } => Some("togglebutton"),
        AppControlKind::CheckBox { .. } => Some("checkbox"),
        AppControlKind::RadioButton { .. } => Some("radiobutton"),
        AppControlKind::Label => Some("text"),
        AppControlKind::TextEditField => Some("edit"),
        AppControlKind::Slider => Some("slider"),
        AppControlKind::ListBox => Some("listbox"),
        AppControlKind::PopupMenu => Some("popupmenu"),
        _ => None,
    }
}

pub(super) fn supports_callback(kind: AppControlKind) -> bool {
    kind.is_pressable() || kind == AppControlKind::TextEditField
}

/// The callback role a classic style registers its Callback under. A text
/// control has none: the selected callback queue admits no role for it.
pub(super) fn callback_role(kind: AppControlKind) -> Option<runmat_value::GraphicsCallbackKind> {
    if supports_callback(kind) {
        super::action_role(kind)
    } else {
        None
    }
}

/// Min and Max select single-line or multiline input for an edit control.
pub(super) fn editor_mode(
    range: &ControlRange,
) -> runmat_plot::plots::app_control::AppEditorInputMode {
    use runmat_plot::plots::app_control::AppEditorInputMode;
    if range.max - range.min > 1.0 {
        AppEditorInputMode::Multiline
    } else {
        AppEditorInputMode::SingleLine
    }
}

/// Every classic style has Min, Max, SliderStep and ListboxTop.
pub(super) fn has_range(kind: AppControlKind) -> bool {
    style_name(kind).is_some()
}

pub(super) fn validate_callback(
    kind: AppControlKind,
    value: &Value,
    name: &'static str,
) -> BuiltinResult<()> {
    if kind == AppControlKind::TextEditField
        && !matches!(value, Value::CharArray(_) | Value::String(_))
    {
        return Err(super::failure(
            name,
            "classic edit Callback currently requires command text",
        ));
    }
    Ok(())
}

pub(super) fn display_string(
    kind: AppControlKind,
    value: &Value,
    name: &'static str,
) -> BuiltinResult<String> {
    // R2026a specifies the first array element for button/checkmark faces
    // with character cells or categoricals. It does not split authored
    // elements at newlines, or apply that rule to String arrays or text.
    let first_only = matches!(
        kind,
        AppControlKind::PushButton
            | AppControlKind::StateButton { .. }
            | AppControlKind::CheckBox { .. }
            | AppControlKind::RadioButton { .. }
    ) && (matches!(value, Value::Cell(_))
        || matches!(value, Value::Object(object) if object.is_class(runmat_types::standard::CATEGORICAL)));
    if first_only {
        label_text::display_first(value, name)
    } else {
        label_text::display(value, name)
    }
}

#[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
pub(super) fn style(
    args: crate::call::FunctionArgumentView<'_>,
    name: &'static str,
) -> crate::BuiltinResult<AppControlKind> {
    Ok(requested_style(args, name)?.unwrap_or(AppControlKind::PushButton))
}

/// The Style named in name-value pairs, if any.
pub(super) fn requested_style(
    args: crate::call::FunctionArgumentView<'_>,
    name: &'static str,
) -> crate::BuiltinResult<Option<AppControlKind>> {
    use super::{failure, language::text};

    if !args.len().is_multiple_of(2) || args.len() > 64 {
        return Err(failure(name, "requires bounded name-value pairs"));
    }
    let mut style = None;
    for pair in args.chunks_exact(2) {
        let key = text(&pair[0], 32, name)?;
        if key.eq_ignore_ascii_case("style") {
            if style.is_some() {
                return Err(failure(name, "provide Style once"));
            }
            style = Some(
                match text(&pair[1], 16, name)?.to_ascii_lowercase().as_str() {
                    "pushbutton" => AppControlKind::PushButton,
                    "togglebutton" => AppControlKind::StateButton { value: false },
                    "checkbox" => AppControlKind::CheckBox { value: false },
                    "radiobutton" => AppControlKind::RadioButton { value: false },
                    "text" => AppControlKind::Label,
                    "edit" => AppControlKind::TextEditField,
                    "slider" => AppControlKind::Slider,
                    "listbox" => AppControlKind::ListBox,
                    "popupmenu" => AppControlKind::PopupMenu,
                    _ => {
                        return Err(failure(
                            name,
                            "this UIControl style has no selected presenter",
                        ))
                    }
                },
            );
        }
    }
    Ok(style)
}

#[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
pub(super) fn validate_parent(
    parent: &super::SelectedAppFigure,
    name: &'static str,
) -> crate::BuiltinResult<()> {
    let Some(slot) = parent.parent_slot() else {
        return Ok(());
    };
    if parent.figure().app_control_frames().iter().any(|frame| {
        frame.slot == slot
            && matches!(
                frame.kind,
                AppControlKind::Panel
                    | AppControlKind::ButtonGroup
                    | AppControlKind::Tab
                    | AppControlKind::GridLayout
            )
    }) {
        Ok(())
    } else {
        Err(super::failure(
            name,
            "Parent must be a Figure, Panel, ButtonGroup, Tab or GridLayout",
        ))
    }
}

#[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
pub(super) fn implicit_parent(
    runtime: &super::RuntimeContext,
    kind: AppControlKind,
    class: runmat_types::StaticClassIdentity,
    name: &'static str,
) -> crate::BuiltinResult<Option<super::SelectedAppFigure>> {
    use super::{
        failure, map_figure_error, registry, GraphicsPropertySelection, SelectedAppFigure,
    };

    let selection = {
        let guard = registry();
        let Some(current) = guard.figures.get(&guard.current) else {
            return Ok(None);
        };
        let receiver = current
            .figure_receiver
            .clone()
            .ok_or_else(|| failure(name, "current Figure has no admitted receiver"))?;
        GraphicsPropertySelection::capture_in_registry(receiver, &guard)
            .map_err(|source| map_figure_error(name, source))?
    };
    SelectedAppFigure::capture_child_parent_for_class(selection, runtime, kind, Some(class), name)
        .map(Some)
}
