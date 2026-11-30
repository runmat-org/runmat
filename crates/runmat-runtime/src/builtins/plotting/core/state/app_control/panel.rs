//! Panel and button group properties from the R2026a Panel properties page
//! that convert through Units and FontUnits or have no other owner.
//!
//! Panels share the classic property owner ([`classic::ControlRange`]) for
//! Units, FontUnits and the callback-execution and selection policy fields;
//! the border lives in the frame ([`AppPanelBorder`]) so every host paints it.

use super::classic::{self, ControlRange};
use super::language::{number, numeric_row, on_off, parse_color, text};
use crate::BuiltinResult;
use runmat_plot::plots::app_control::{
    AppBorderType, AppControlFrame, AppControlKind, MAX_APP_PANEL_BORDER_WIDTH,
};
use runmat_value::{CharArray, Tensor, Value};

/// A color that also accepts `[]` (the theme color).
fn optional_color(value: &Value, name: &'static str) -> BuiltinResult<Option<[f64; 3]>> {
    match value {
        Value::Tensor(tensor) if tensor.is_empty() => Ok(None),
        _ => parse_color(value, name).map(Some),
    }
}

/// The properties a tab group or tab takes from this owner (R2026a TabGroup
/// and Tab pages). The others (Title, colors, TabLocation, SelectedTab and
/// so on) belong to the tab owner. A tab's Position is read-only and
/// relative to its group's body, so a tab stores only its Units.
fn tab_owned(kind: AppControlKind, key: &str) -> bool {
    match kind {
        AppControlKind::TabGroup { .. } => matches!(
            key,
            "units"
                | "position"
                | "outerposition"
                | "autoresizechildren"
                | "interruptible"
                | "busyaction"
                | "hittest"
        ),
        AppControlKind::Tab => matches!(
            key,
            "units"
                | "scrollable"
                | "autoresizechildren"
                | "interruptible"
                | "busyaction"
                | "hittest"
        ),
        _ => true,
    }
}

/// Apply one panel property. Returns `false` for properties other owners
/// handle (Title, Visible, Tag, the font face, callbacks and so on).
pub(super) fn edit(
    frame: &mut AppControlFrame,
    range: &mut ControlRange,
    key: &str,
    value: &Value,
    name: &'static str,
) -> BuiltinResult<bool> {
    if !tab_owned(frame.kind, key) {
        return Ok(false);
    }
    match key {
        "units" if frame.kind == AppControlKind::Tab => {
            range.units = classic::Units::parse(value, name)?;
        }
        "units" => {
            range.units = classic::Units::parse(value, name)?;
            classic::retarget_units(frame, range);
        }
        "fontunits" => range.font_units = classic::FontUnits::parse(value, name)?,
        // A grid places its child panels; Layout owns their position.
        "position" | "outerposition" if frame.grid_cell.is_some() => return Ok(false),
        "position" | "outerposition" => {
            classic::store_position(frame, range, numeric_row(value, name)?, name)?
        }
        "innerposition" => return Err(super::failure(name, "InnerPosition is read-only")),
        "fontsize" => {
            frame.points = range
                .font_units
                .to_points(number(value, name)?, frame.position[3]);
            frame.font_size_set = true;
        }
        "foregroundcolor" => frame.font_color = optional_color(value, name)?,
        "backgroundcolor" => frame.background_color = optional_color(value, name)?,
        "enable" => frame.enabled = on_off(value, name)?,
        "bordertype" => {
            frame.panel_border.border_type = AppBorderType::parse(&text(value, 16, name)?)
                .ok_or_else(|| {
                    super::failure(
                        name,
                        "BorderType must be 'line', 'none', 'etchedin', 'etchedout', 'beveledin' or 'beveledout'",
                    )
                })?;
        }
        "borderwidth" => {
            let width = number(value, name)?;
            if !(0.0..=MAX_APP_PANEL_BORDER_WIDTH).contains(&width) {
                return Err(super::failure(
                    name,
                    "BorderWidth must be a nonnegative number of pixels",
                ));
            }
            frame.panel_border.width = width;
        }
        "bordercolor" => frame.panel_border.color = optional_color(value, name)?,
        "highlightcolor" => frame.panel_border.highlight = optional_color(value, name)?,
        "interruptible" => range.interruptible = on_off(value, name)?,
        "hittest" => range.hit_test = on_off(value, name)?,
        "selected" => range.selected = on_off(value, name)?,
        "selectionhighlight" => range.selection_highlight = on_off(value, name)?,
        "scrollable" => {
            range.scrollable = on_off(value, name)?;
            frame.scrollable = range.scrollable;
        }
        "autoresizechildren" => range.auto_resize_children = on_off(value, name)?,
        "clipping" => frame.children_unclipped = !on_off(value, name)?,
        "busyaction" => {
            range.busy_cancel = match text(value, 8, name)?.to_ascii_lowercase().as_str() {
                "queue" => false,
                "cancel" => true,
                _ => {
                    return Err(super::failure(
                        name,
                        "BusyAction must be 'queue' or 'cancel'",
                    ))
                }
            }
        }
        "type" | "beingdeleted" => return Err(super::failure(name, "this property is read-only")),
        _ => return Ok(false),
    }
    Ok(true)
}

/// Read one panel property this owner holds; `None` for the others.
pub(super) fn read(
    frame: &AppControlFrame,
    range: &ControlRange,
    parent_size: [f64; 2],
    property: &str,
    name: &'static str,
) -> BuiltinResult<Option<Value>> {
    let row = |values: [f64; 4]| {
        Tensor::new(values.to_vec(), vec![1, 4])
            .map(Value::Tensor)
            .map_err(|_| super::failure(name, "panel position cannot be materialized"))
    };
    let text = |text: &str| Value::CharArray(CharArray::new_row(text));
    let property = property.to_ascii_lowercase();
    if !tab_owned(frame.kind, &property) {
        return Ok(None);
    }
    Ok(Some(match property.as_str() {
        "position" | "outerposition" => row(classic::position_in_units(frame, range, parent_size))?,
        // The content box: inside the border and below the title.
        "innerposition" => {
            let [x, y, width, height] = classic::pixel_position(frame, parent_size);
            let [left, top, right, bottom] = frame.panel_content_insets();
            row(range.units.pixels_in_units(
                [
                    x + left,
                    y + bottom,
                    (width - left - right).max(0.0),
                    (height - top - bottom).max(0.0),
                ],
                parent_size,
            ))?
        }
        "units" => text(range.units.as_str()),
        "fontunits" => text(range.font_units.as_str()),
        "fontsize" => Value::Num(
            range
                .font_units
                .points_in_units(frame.points, frame.position[3]),
        ),
        "foregroundcolor" => super::color(frame.font_color, name)?,
        "backgroundcolor" => super::color(frame.background_color, name)?,
        "enable" => Value::Bool(frame.enabled),
        "bordertype" => text(frame.panel_border.border_type.as_str()),
        "borderwidth" => Value::Num(frame.panel_border.width),
        "bordercolor" => super::color(frame.panel_border.color, name)?,
        "highlightcolor" => super::color(frame.panel_border.highlight, name)?,
        "interruptible" => Value::Bool(range.interruptible),
        "busyaction" => text(if range.busy_cancel { "cancel" } else { "queue" }),
        "hittest" => Value::Bool(range.hit_test),
        "selected" => Value::Bool(range.selected),
        "selectionhighlight" => Value::Bool(range.selection_highlight),
        "scrollable" => Value::Bool(range.scrollable),
        "autoresizechildren" => Value::Bool(range.auto_resize_children),
        "clipping" => Value::Bool(!frame.children_unclipped),
        _ => return Ok(None),
    }))
}
