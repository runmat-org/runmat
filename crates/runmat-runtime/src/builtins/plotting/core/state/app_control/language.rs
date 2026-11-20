//! MATLAB control arguments and properties, backed by the selected Figure.

use super::*;
use crate::call::FunctionArgumentView;
use runmat_plot::plots::app_control::{
    valid_app_label_font_name, AppFontWeight, AppVerticalAlignment, TabLocation,
    MAX_APP_CONTROL_TEXT_BYTES, MAX_APP_LABEL_FONT_NAME_BYTES,
};

#[cfg(test)]
pub(super) async fn create_label(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    runtime
        .scope(construct(runtime, args, AppControlKind::Label, "uilabel"))
        .await
}

#[cfg(test)]
pub(super) async fn create_button(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    runtime
        .scope(construct(
            runtime,
            args,
            AppControlKind::PushButton,
            "uibutton",
        ))
        .await
}

#[cfg(test)]
pub(super) async fn create_check_box(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    runtime
        .scope(construct(
            runtime,
            args,
            AppControlKind::CheckBox { value: false },
            "uicheckbox",
        ))
        .await
}

/// The owned container path. Radio/toggle selection and uibuttongroup's
/// legacy default-Figure selection are separate language features.
#[cfg(test)]
pub(super) async fn create_button_group(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    runtime
        .scope(construct(
            runtime,
            args,
            AppControlKind::ButtonGroup,
            "uibuttongroup",
        ))
        .await
}

/// Construct an explicitly parented panel in an admitted app Figure. The
/// language registration still needs ordinary Figure/default-parent rules.
#[cfg(test)]
pub(super) async fn create_panel(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    runtime
        .scope(construct(runtime, args, AppControlKind::Panel, "uipanel"))
        .await
}

#[cfg(test)]
pub(super) async fn create_tab_group(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    runtime
        .scope(construct(
            runtime,
            args,
            tabs::default_group_kind(),
            "uitabgroup",
        ))
        .await
}

#[cfg(test)]
pub(super) async fn create_tab(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    runtime
        .scope(construct(runtime, args, AppControlKind::Tab, "uitab"))
        .await
}

#[cfg(test)]
pub(super) async fn create_grid_layout(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    runtime
        .scope(construct(
            runtime,
            args,
            AppControlKind::GridLayout,
            "uigridlayout",
        ))
        .await
}

#[cfg(test)]
async fn construct(
    runtime: &RuntimeContext,
    mut args: FunctionArgumentView<'_>,
    mut kind: AppControlKind,
    name: &'static str,
) -> BuiltinResult<RootedValue> {
    let work = CoordinateWork::admit(Some(runtime), name)?;
    let mut parent = if args.first().is_some_and(|value| {
        matches!(value, Value::HandleObject(_) | Value::Object(_))
            || (kind.supports_ordinary_figure()
                && kind.accepts_parent(None)
                && is_ordinary_figure_number(value))
    }) {
        let (parent, properties) = args.split_first().expect("checked parent");
        args = properties;
        Some(parent)
    } else {
        None
    };
    if kind == AppControlKind::Panel && parent.is_none() {
        return Err(failure(
            name,
            "requires an explicit live app Figure or panel",
        ));
    }
    if kind == AppControlKind::PushButton && !args.len().is_multiple_of(2) {
        let (style, properties) = args.split_first().expect("odd arguments");
        kind = match text(style, 8, name)?.to_ascii_lowercase().as_str() {
            "push" => AppControlKind::PushButton,
            "state" => AppControlKind::StateButton { value: false },
            _ => return Err(failure(name, "button style must be 'push' or 'state'")),
        };
        args = properties;
    }
    let mut frame = AppControlFrame::defaults(0, kind);
    if let Some(spec) = frame.grid.as_mut() {
        if !args.len().is_multiple_of(2) {
            let (size, remaining) = args.split_first().expect("odd arguments");
            grid::apply_size(spec, size, name)?;
            args = remaining;
        }
    }
    let edited = edit(&mut frame, args, Some(&mut parent), name)?;
    let parent = parent
        .map(|value| select_control_parent(runtime, value, kind, name))
        .transpose()?;
    let position_supplied = args.chunks_exact(2).any(|pair| {
        text(&pair[0], 32, name).is_ok_and(|key| {
            key.eq_ignore_ascii_case("position")
                || (kind == AppControlKind::Label && key.eq_ignore_ascii_case("innerposition"))
        })
    });
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    retirement.arm();
    let action = activation::prepare(runtime, kind, edited.callback, name)?;
    let properties = edited.prepare_properties(runtime, name)?;
    let prepared = PreparedControl {
        frame,
        properties,
        action,
        position_supplied,
    };
    work.check()?;
    if let Some(parent) = parent {
        return create_with_action(runtime, &work, parent, prepared, name).await;
    }
    if kind.has_tab_header() || kind == AppControlKind::Tab {
        if let Some(parent) = tabs::implicit_parent(runtime, kind, name)? {
            return create_with_action(runtime, &work, parent, prepared, name).await;
        }
        return fresh_passive::create(runtime, &work, prepared, name).await;
    }
    if kind.has_styled_text() || kind == AppControlKind::GridLayout {
        return fresh_passive::create(runtime, &work, prepared, name).await;
    }
    if kind == AppControlKind::ButtonGroup {
        return Err(failure(
            name,
            "ButtonGroup requires an explicit live parent",
        ));
    }

    // Use the real uifigure owner. A host attached to a different Figure
    // can refuse this new surface; no ambient or numeric alias is substituted.
    let parent_and_selection = {
        let _entered = runtime.enter();
        let (initial, tag) = super::super::super::properties::prepare_app_figure(
            FunctionArgumentView::from_slice(&[]),
            name,
        )?;
        let parent = create_app_figure(initial, tag, || work.check())?;
        let selection =
            super::super::super::properties::select_graphics_property(parent.value(), name)?
                .ok_or_else(|| failure(name, "new app figure has no live receiver"))?;
        (parent, selection)
    };
    let (parent, selection) = parent_and_selection;
    let mut cleanup = ProvisionalFigure {
        runtime,
        parent: Some(selection.figure_receiver().clone()),
        name,
    };
    work.check()?;
    let parent = select_control_parent(runtime, parent.value(), kind, name)?;
    let control = create_with_action(runtime, &work, parent, prepared, name).await?;
    let _ = cleanup.parent.take();
    Ok(control)
}

#[cfg(test)]
struct ProvisionalFigure<'a> {
    runtime: &'a RuntimeContext,
    parent: Option<GraphicsReceiverRef>,
    name: &'static str,
}

#[cfg(test)]
impl Drop for ProvisionalFigure<'_> {
    fn drop(&mut self) {
        if let Some(parent) = self.parent.take() {
            let _entered = self.runtime.enter();
            let _ = close_figure_receiver(self.name, &parent);
        }
    }
}

pub(crate) async fn set(
    runtime: Option<&RuntimeContext>,
    selection: &GraphicsPropertySelection,
    args: FunctionArgumentView<'_>,
    name: &'static str,
) -> BuiltinResult<()> {
    let runtime = runtime.ok_or_else(|| failure(name, "requires the original runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), name)?;
    if args.len() == 2
        && text(&args[0], 32, name).is_ok_and(|key| key.eq_ignore_ascii_case("Parent"))
    {
        return reparent::styled_leaf(runtime, &work, selection, &args[1], name).await;
    }
    if args.len() == 2
        && text(&args[0], 32, name).is_ok_and(|key| key.eq_ignore_ascii_case("Layout"))
    {
        return grid::reaccept_layout(runtime, &work, selection, &args[1], name);
    }
    if args.len() == 2
        && text(&args[0], 32, name).is_ok_and(|key| key.eq_ignore_ascii_case("SelectedTab"))
    {
        return tabs::assign(runtime, &work, selection, &args[1], name).await;
    }
    if args.len() == 2 && text(&args[0], 32, name).is_ok_and(|key| is_callback(&key)) {
        let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
        retirement.arm();
        let kind = {
            let guard = registry();
            let state = selection
                .validate(&guard)
                .map_err(|error| map_figure_error(name, error))?;
            let slot = owned_slot(runtime, selection, state, name)?;
            state
                .figure
                .app_control_frames()
                .iter()
                .find(|frame| frame.slot == slot)
                .ok_or_else(|| failure(name, "control retired"))?
                .kind
        };
        let key = text(&args[0], 32, name)?;
        if !callback_matches(&key, kind) {
            return Err(failure(
                name,
                "callback property belongs to another control kind",
            ));
        }
        let action = activation::prepare(runtime, kind, Some(&args[1]), name)?;
        work.check()?;
        selection
            .ensure_current()
            .map_err(|error| map_figure_error(name, error))?;
        return match action {
            Some(action) => {
                activation::install(runtime, selection.receiver().clone(), action, name)
            }
            None => activation::clear_push(runtime, selection, name),
        };
    }
    let defer = runtime.graphics_callback_mutation().is_some();
    let ((), updated) = update_frame_with_properties(
        runtime,
        &work,
        selection,
        name,
        |frame| {
            let edited = edit(frame, args, None, name)?;
            if edited.callback.is_some() {
                return Err(failure(name, "assign a callback property separately"));
            }
            Ok(((), edited.prepare_properties(runtime, name)?))
        },
        defer,
    )?;
    complete_update(runtime, &work, updated, defer).await
}

fn retain_label_value(
    runtime: &RuntimeContext,
    value: Option<&Value>,
    name: &'static str,
) -> BuiltinResult<Option<callbacks::GraphicsValueToken>> {
    value
        .map(|value| {
            let _entered = runtime.enter();
            callbacks::retain_value_in_context(Some(runtime), value.clone(), name)
        })
        .transpose()
}

#[derive(Default)]
struct EditedControl<'a> {
    callback: Option<&'a Value>,
    tag: Option<String>,
    handle_visibility: Option<GraphicsHandleVisibility>,
    label_text: Option<&'a Value>,
    label_tooltip: Option<&'a Value>,
    label_user_data: Option<&'a Value>,
}

impl EditedControl<'_> {
    fn prepare_properties(
        self,
        runtime: &RuntimeContext,
        name: &'static str,
    ) -> BuiltinResult<ControlProperties> {
        if self.label_text.is_none()
            && self.label_tooltip.is_none()
            && self.label_user_data.is_none()
        {
            return Ok(ControlProperties {
                tag: self.tag,
                handle_visibility: self.handle_visibility,
                ..ControlProperties::default()
            });
        }
        // Retire a partial proposal if a later independent root fails.
        let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
        retirement.arm();
        let values = ControlProperties {
            tag: self.tag,
            handle_visibility: self.handle_visibility,
            text: retain_label_value(runtime, self.label_text, name)?,
            tooltip: retain_label_value(runtime, self.label_tooltip, name)?,
            user_data: retain_label_value(runtime, self.label_user_data, name)?,
        };
        retirement.disarm();
        Ok(values)
    }
}

fn edit<'a>(
    frame: &mut AppControlFrame,
    args: FunctionArgumentView<'a>,
    mut construction_parent: Option<&mut Option<&'a Value>>,
    name: &'static str,
) -> BuiltinResult<EditedControl<'a>> {
    if !args.len().is_multiple_of(2) {
        return Err(failure(name, "control properties require name-value pairs"));
    }
    if args.len() > 64 {
        return Err(failure(name, "too many control properties"));
    }
    let mut edited = EditedControl::default();
    for pair in args.chunks_exact(2) {
        let key = text(pair.get(0).expect("property pair"), 32, name)?;
        let value = pair.get(1).expect("property pair");
        let key = key.to_ascii_lowercase();
        if let Some(spec) = frame.grid.as_mut() {
            if grid::edit(spec, &key, value, name)? {
                continue;
            }
        }
        match key.as_str() {
            "tag" => edited.tag = Some(text(value, MAX_APP_CONTROL_TEXT_BYTES, name)?),
            "handlevisibility" => {
                let value = text(value, 16, name)?;
                edited.handle_visibility =
                    Some(GraphicsHandleVisibility::parse(&value).ok_or_else(|| {
                        failure(name, "HandleVisibility must be 'on', 'callback' or 'off'")
                    })?);
            }
            "text" if frame.kind.has_styled_text() => {
                frame.text = label_text::display(value, name)?;
                edited.label_text = Some(value);
            }
            "tooltip" if frame.kind.has_styled_text() => {
                frame.tooltip = label_text::display(value, name)?;
                edited.label_tooltip = Some(value);
            }
            "userdata" if frame.kind.has_styled_text() => {
                edited.label_user_data = Some(value);
            }
            "text" if !frame.kind.accepts_children() => {
                frame.text = text(value, MAX_APP_CONTROL_TEXT_BYTES, name)?
            }
            "title" if frame.kind.has_panel_title() => {
                frame.text = text(value, MAX_APP_CONTROL_TEXT_BYTES, name)?
            }
            "parent"
                if frame.kind.has_styled_text()
                    || frame.kind.has_tab_header()
                    || matches!(
                        frame.kind,
                        AppControlKind::GridLayout | AppControlKind::ButtonGroup | AppControlKind::Tab
                    ) =>
            {
                let parent = construction_parent
                    .as_deref_mut()
                    .ok_or_else(|| failure(name, "assign Parent separately"))?;
                if parent.is_some() {
                    return Err(failure(name, "provide the parent once"));
                }
                *parent = Some(value);
            }
            "position"
                if frame.grid_cell.is_none()
                    && !matches!(frame.kind, AppControlKind::Tab | AppControlKind::GridLayout) =>
            {
                frame.position = numeric_row(value, name)?
            }
            "innerposition" if frame.kind == AppControlKind::Label && frame.grid_cell.is_none() => {
                frame.position = numeric_row(value, name)?
            }
            "fontsize"
                if !frame.kind.has_tab_header()
                    && !matches!(frame.kind, AppControlKind::Tab | AppControlKind::GridLayout) =>
            {
                frame.points = number(value, name)?
            }
            "fontcolor" if !frame.kind.accepts_children() => {
                frame.font_color = Some(parse_color(value, name)?)
            }
            "foregroundcolor" if frame.kind.has_panel_title() => {
                frame.font_color = Some(parse_color(value, name)?)
            }
            "backgroundcolor" if !frame.kind.has_tab_header() => {
                frame.background_color = if text(value, 64, name)
                    .is_ok_and(|s| s.eq_ignore_ascii_case("none"))
                    && frame.kind == AppControlKind::Label
                {
                    None
                } else {
                    Some(parse_color(value, name)?)
                };
            }
            "horizontalalignment"
                if !frame.kind.accepts_children()
                    && !matches!(frame.kind, AppControlKind::CheckBox { .. }) =>
            {
                frame.alignment = match text(value, 8, name)?.to_ascii_lowercase().as_str() {
                    "left" => AppTextAlignment::Left,
                    "center" => AppTextAlignment::Center,
                    "right" => AppTextAlignment::Right,
                    _ => {
                        return Err(failure(
                            name,
                            "alignment must be 'left', 'center' or 'right'",
                        ))
                    }
                };
            }
            "verticalalignment" if frame.kind == AppControlKind::Label => {
                frame.label_text_style.vertical_alignment =
                    match text(value, 6, name)?.to_ascii_lowercase().as_str() {
                        "top" => AppVerticalAlignment::Top,
                        "center" => AppVerticalAlignment::Center,
                        "bottom" => AppVerticalAlignment::Bottom,
                        _ => {
                            return Err(failure(
                                name,
                                "VerticalAlignment must be 'top', 'center' or 'bottom'",
                            ))
                        }
                    };
            }
            "fontangle" if frame.kind.has_styled_text() => {
                frame.label_text_style.italic =
                    match text(value, 6, name)?.to_ascii_lowercase().as_str() {
                        "normal" => false,
                        "italic" => true,
                        _ => return Err(failure(name, "FontAngle must be 'normal' or 'italic'")),
                    };
            }
            "fontweight" if frame.kind.has_styled_text() => {
                frame.label_text_style.font_weight =
                    match text(value, 6, name)?.to_ascii_lowercase().as_str() {
                        "normal" => AppFontWeight::Normal,
                        "bold" => AppFontWeight::Bold,
                        _ => return Err(failure(name, "FontWeight must be 'normal' or 'bold'")),
                    };
            }
            "fontname" if frame.kind.has_styled_text() => {
                let font = text(value, MAX_APP_LABEL_FONT_NAME_BYTES, name)?;
                if !valid_app_label_font_name(&font) {
                    return Err(failure(
                        name,
                        "FontName must be a nonempty font family name",
                    ));
                }
                frame.label_text_style.font_name = Some(font);
            }
            "titleposition" if frame.kind.has_panel_body() => {
                frame.alignment = match text(value, 9, name)?.to_ascii_lowercase().as_str() {
                    "lefttop" => AppTextAlignment::Left,
                    "centertop" => AppTextAlignment::Center,
                    "righttop" => AppTextAlignment::Right,
                    _ => return Err(failure(name, "unsupported panel title position")),
                };
            }
            "wordwrap" if !frame.kind.accepts_children() => frame.wrap = on_off(value, name)?,
            "visible" if frame.kind != AppControlKind::Tab => frame.visible = on_off(value, name)?,
            "enable" if frame.kind.is_pressable() || frame.kind == AppControlKind::Label => {
                frame.enabled = on_off(value, name)?
            }
            "value" if frame.kind.value().is_some() => {
                let value = if matches!(frame.kind, AppControlKind::CheckBox { .. }) {
                    check_box_value(value, name)?
                } else {
                    on_off(value, name)?
                };
                frame.kind = frame.kind.with_value(value).expect("validated toggle");
            }
            "tablocation" if frame.kind.has_tab_header() => {
                let location = match text(value, 6, name)?.to_ascii_lowercase().as_str() {
                    "top" => TabLocation::Top,
                    "bottom" => TabLocation::Bottom,
                    "left" => TabLocation::Left,
                    "right" => TabLocation::Right,
                    _ => {
                        return Err(failure(
                            name,
                            "TabLocation must be top, bottom, left or right",
                        ))
                    }
                };
                frame.kind = AppControlKind::TabGroup {
                    location,
                    selected_slot: frame.kind.selected_tab(),
                };
            }
            key if callback_matches(key, frame.kind) => edited.callback = Some(value),
            _ => return Err(failure(name, "unsupported control property")),
        }
    }
    if !frame.is_valid() {
        return Err(failure(
            name,
            "control properties are outside the admitted bounds",
        ));
    }
    Ok(edited)
}

fn is_callback(key: &str) -> bool {
    key.eq_ignore_ascii_case("ButtonPushedFcn")
        || key.eq_ignore_ascii_case("ValueChangedFcn")
        || key.eq_ignore_ascii_case("SelectionChangedFcn")
}

fn callback_matches(key: &str, kind: AppControlKind) -> bool {
    (key.eq_ignore_ascii_case("ButtonPushedFcn") && kind == AppControlKind::PushButton)
        || (key.eq_ignore_ascii_case("ValueChangedFcn") && kind.value().is_some())
        || (key.eq_ignore_ascii_case("SelectionChangedFcn") && kind.has_tab_header())
}

pub(super) fn text(value: &Value, max: usize, name: &'static str) -> BuiltinResult<String> {
    match value {
        Value::CharArray(chars)
            if matches!(chars.shape(), [1, _] | [0, 0]) && chars.data().len() <= max => {}
        Value::String(runmat_value::StringElement::Text(text)) if text.as_str().len() <= max => {}
        _ => return Err(failure(name, "expected bounded scalar text")),
    }
    super::super::super::style::value_as_string(value)
        .ok()
        .flatten()
        .filter(|value| value.len() <= max)
        .ok_or_else(|| failure(name, "expected bounded scalar text"))
}

pub(super) fn number(value: &Value, name: &'static str) -> BuiltinResult<f64> {
    match value {
        Value::Num(value) => Some(*value),
        Value::Int(value) => Some(value.to_f64()),
        Value::Tensor(value) if value.len() == 1 => value
            .numeric_value_at(0)
            .map(runmat_value::NumericScalar::materialize_f64),
        _ => None,
    }
    .filter(|value| value.is_finite())
    .ok_or_else(|| failure(name, "expected a finite numeric scalar"))
}

pub(super) fn numeric_row<const N: usize>(
    value: &Value,
    name: &'static str,
) -> BuiltinResult<[f64; N]> {
    let Value::Tensor(tensor) = value else {
        return Err(failure(name, "expected a real numeric row vector"));
    };
    if tensor.shape() != [1, N] {
        return Err(failure(name, "unexpected property vector shape"));
    }
    let mut result = [0.0; N];
    for (index, output) in result.iter_mut().enumerate() {
        *output = tensor
            .numeric_value_at(index)
            .map(runmat_value::NumericScalar::materialize_f64)
            .filter(|value| value.is_finite())
            .ok_or_else(|| failure(name, "property vector must be finite"))?;
    }
    Ok(result)
}

fn parse_color(value: &Value, name: &'static str) -> BuiltinResult<[f64; 3]> {
    if matches!(value, Value::CharArray(_) | Value::String(_)) {
        let text = text(value, 32, name)?;
        return super::super::super::style::color_from_name_or_token(&text)
            .map(|color| [color.x, color.y, color.z].map(f64::from))
            .ok_or_else(|| failure(name, "unsupported control color"));
    }
    let color: [f64; 3] = numeric_row(value, name)?;
    if color.iter().all(|value| (0.0..=1.0).contains(value)) {
        Ok(color)
    } else {
        Err(failure(name, "RGB components must be in [0, 1]"))
    }
}

pub(super) fn on_off(value: &Value, name: &'static str) -> BuiltinResult<bool> {
    match value {
        Value::Bool(value) => return Ok(*value),
        Value::LogicalArray(value) if value.data.len() == 1 => return Ok(value.data[0] != 0),
        Value::CharArray(_) | Value::String(_) => {
            match text(value, 3, name)?.to_ascii_lowercase().as_str() {
                "on" => return Ok(true),
                "off" => return Ok(false),
                _ => {}
            }
        }
        _ => match number(value, name)? {
            0.0 => return Ok(false),
            1.0 => return Ok(true),
            _ => {}
        },
    }
    Err(failure(
        name,
        "expected 'on', 'off', a logical, or numeric zero or one",
    ))
}

fn check_box_value(value: &Value, name: &'static str) -> BuiltinResult<bool> {
    match value {
        Value::Bool(value) => Ok(*value),
        Value::LogicalArray(value) if value.data.len() == 1 => Ok(value.data[0] != 0),
        _ => match number(value, name) {
            Ok(0.0) => Ok(false),
            Ok(1.0) => Ok(true),
            _ => Err(failure(
                name,
                "CheckBox.Value must be logical or numeric zero or one",
            )),
        },
    }
}
