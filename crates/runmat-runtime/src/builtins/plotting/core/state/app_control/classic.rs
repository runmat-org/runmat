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
#[derive(Clone, Copy)]
pub(super) struct ControlRange {
    pub(super) min: f64,
    pub(super) max: f64,
    pub(super) stored_value: f64,
    pub(super) slider_step: [f64; 2],
    pub(super) listbox_top: u32,
}

impl Default for ControlRange {
    fn default() -> Self {
        Self {
            min: 0.0,
            max: 1.0,
            stored_value: 0.0,
            slider_step: runmat_plot::plots::app_control::DEFAULT_APP_SLIDER_STEP,
            listbox_top: 0,
        }
    }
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
    Ok(style.unwrap_or(AppControlKind::PushButton))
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
                AppControlKind::Panel | AppControlKind::ButtonGroup | AppControlKind::Tab
            )
    }) {
        Ok(())
    } else {
        Err(super::failure(
            name,
            "Parent must be a Figure, Panel, ButtonGroup or Tab",
        ))
    }
}

#[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
pub(super) fn implicit_parent(
    runtime: &super::RuntimeContext,
    kind: AppControlKind,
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
    SelectedAppFigure::capture_child_parent_for_class(
        selection,
        runtime,
        kind,
        Some(runmat_types::standard::UI_CONTROL),
        name,
    )
    .map(Some)
}
