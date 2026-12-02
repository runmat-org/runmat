//! MATLAB control arguments and properties, backed by the selected Figure.

use super::*;
use crate::call::FunctionArgumentView;
use runmat_plot::plots::app_control::{
    valid_app_label_font_name, AppEditorInputMode, AppFontWeight, AppVerticalAlignment,
    TabLocation, MAX_APP_CONTROL_TEXT_BYTES, MAX_APP_LABEL_FONT_NAME_BYTES,
};

#[cfg(test)]
const EDIT_FIELD_NAME: &str = "uieditfield";

#[cfg(any(
    test,
    all(
        feature = "menu-qualification",
        any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        )
    )
))]
pub(in super::super) async fn create_label(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    runtime
        .scope(async {
            let label = construct(runtime, args, AppControlKind::Label, "uilabel").await?;
            lifecycle::created(runtime, label.value(), "uilabel").await?;
            Ok(label)
        })
        .await
}

#[cfg(any(test, feature = "menu-qualification"))]
pub(in super::super) async fn create_button(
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
pub(super) async fn create_classic_control(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    runtime
        .scope(construct(
            runtime,
            args,
            AppControlKind::PushButton,
            "uicontrol",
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

/// Scene fixtures construct edit fields directly.
#[cfg(test)]
pub(super) async fn create_edit_field(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    runtime
        .scope(construct(
            runtime,
            args,
            AppControlKind::TextEditField,
            EDIT_FIELD_NAME,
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
    create_tab_control(runtime, args, tabs::default_group_kind(), "uitabgroup").await
}

#[cfg(test)]
pub(super) async fn create_tab(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    create_tab_control(runtime, args, AppControlKind::Tab, "uitab").await
}

#[cfg(any(
    test,
    all(
        feature = "menu-qualification",
        any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        )
    )
))]
async fn create_tab_control(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
    kind: AppControlKind,
    name: &'static str,
) -> BuiltinResult<RootedValue> {
    runtime
        .scope(async {
            let tab = construct(runtime, args, kind, name).await?;
            lifecycle::created(runtime, tab.value(), name).await?;
            Ok(tab)
        })
        .await
}

#[cfg(all(
    feature = "menu-qualification",
    any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    )
))]
pub(in super::super) async fn create_grid_parent_container(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
    name: &'static str,
) -> BuiltinResult<RootedValue> {
    let kind = match name {
        "uipanel" => AppControlKind::Panel,
        "uibuttongroup" => AppControlKind::ButtonGroup,
        "uitabgroup" => {
            return create_tab_control(runtime, args, tabs::default_group_kind(), name).await;
        }
        "uitab" => return create_tab_control(runtime, args, AppControlKind::Tab, name).await,
        _ => return Err(failure(name, "not a selected app container constructor")),
    };
    runtime.scope(construct(runtime, args, kind, name)).await
}

#[cfg(any(
    test,
    all(
        feature = "menu-qualification",
        any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        )
    )
))]
pub(in super::super) async fn create_grid_layout(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    runtime
        .scope(async {
            const NAME: &str = "uigridlayout";
            let grid = construct(runtime, args, AppControlKind::GridLayout, NAME).await?;
            lifecycle::created(runtime, grid.value(), NAME).await?;
            Ok(grid)
        })
        .await
}

/// Public language constructors for the app control family. Each one runs
/// the shared constructor on the selected presenter and then the control's
/// `CreateFcn`, so every script-visible control has the same lifecycle.
#[cfg(all(test, feature = "app-ui"))]
pub(crate) const PUBLIC_CONTROL_CONSTRUCTORS: &[&str] = &[
    "uilabel",
    "uibutton",
    "uicheckbox",
    "uieditfield",
    "uicontrol",
    "uitabgroup",
    "uitab",
    "uigridlayout",
    "uipanel",
    "uibuttongroup",
];

/// The error every app constructor reports when the session has no
/// presenter that hosts app controls, such as a headless batch run.
#[cfg(feature = "app-ui")]
pub(crate) fn host_unavailable(name: &'static str) -> crate::RuntimeError {
    crate::build_runtime_error(format!(
        "{name}: app controls require a native or browser graphics host"
    ))
    .with_builtin(name)
    .with_identifier("RunMat:graphics:AppHostUnavailable")
    .build()
}

#[cfg(feature = "app-ui")]
pub(crate) async fn create_public_control(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
    name: &'static str,
) -> BuiltinResult<RootedValue> {
    let kind = match name {
        "uilabel" => AppControlKind::Label,
        "uibutton" => AppControlKind::PushButton,
        "uicheckbox" => AppControlKind::CheckBox { value: false },
        "uieditfield" => AppControlKind::TextEditField,
        // `classic::style` replaces the kind from the Style property.
        "uicontrol" => AppControlKind::PushButton,
        "uitabgroup" => tabs::default_group_kind(),
        "uitab" => AppControlKind::Tab,
        "uigridlayout" => AppControlKind::GridLayout,
        "uipanel" => AppControlKind::Panel,
        "uibuttongroup" => AppControlKind::ButtonGroup,
        _ => return Err(failure(name, "is not an app control constructor")),
    };
    if !runtime.admits_app_controls(name) {
        return Err(host_unavailable(name));
    }
    runtime
        .scope(async {
            let control = construct(runtime, args, kind, name).await?;
            lifecycle::created(runtime, control.value(), name).await?;
            Ok(control)
        })
        .await
}

#[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
async fn construct(
    runtime: &RuntimeContext,
    mut args: FunctionArgumentView<'_>,
    mut kind: AppControlKind,
    name: &'static str,
) -> BuiltinResult<RootedValue> {
    let work = CoordinateWork::admit(Some(runtime), name)?;
    let classic = name == "uicontrol";
    let mut parent = if args.first().is_some_and(|value| {
        matches!(value, Value::HandleObject(_) | Value::Object(_))
            || (kind.supports_ordinary_figure()
                && kind.accepts_parent(None)
                && (kind != AppControlKind::GridLayout
                    || !matches!(value, Value::Tensor(tensor) if tensor.len() != 1))
                && is_ordinary_figure_number(value))
    }) {
        let (parent, properties) = args.split_first().expect("checked parent");
        args = properties;
        Some(parent)
    } else {
        None
    };
    let mut modern_editor = None;
    if classic {
        kind = classic::style(args, name)?;
    } else if name == "uieditfield" {
        if !args.len().is_multiple_of(2) {
            let (style, properties) = args.split_first().expect("odd arguments");
            kind = match text(style, 8, name)?.to_ascii_lowercase().as_str() {
                "text" => AppControlKind::TextEditField,
                "numeric" => AppControlKind::NumericEditField,
                _ => {
                    return Err(failure(
                        name,
                        "edit field style must be 'text' or 'numeric'",
                    ));
                }
            };
            args = properties;
        }
        modern_editor = Some(if kind == AppControlKind::TextEditField {
            edit_field::EditFieldState::text()
        } else {
            edit_field::EditFieldState::numeric()
        });
    } else if kind == AppControlKind::PushButton && !args.len().is_multiple_of(2) {
        let (style, properties) = args.split_first().expect("odd arguments");
        kind = match text(style, 8, name)?.to_ascii_lowercase().as_str() {
            "push" => AppControlKind::PushButton,
            "state" => AppControlKind::StateButton { value: false },
            _ => return Err(failure(name, "button style must be 'push' or 'state'")),
        };
        args = properties;
    }
    let mut frame = AppControlFrame::defaults(0, kind);
    // Only a live language constructor opts into the themed default.
    frame.grid_background_from_theme = kind == AppControlKind::GridLayout;
    if classic {
        frame.position = [20.0, 20.0, 60.0, 20.0];
        frame.text.clear();
    }
    if let Some(spec) = frame.grid.as_mut() {
        if !args.len().is_multiple_of(2) {
            let (size, remaining) = args.split_first().expect("odd arguments");
            grid::apply_size(spec, size, name)?;
            args = remaining;
        }
    }
    let icon = super::button::prepare_icon(runtime, &work, args, classic, name).await?;
    let classic_start = (classic || kind.has_container_callbacks()).then(|| {
        let (parent_size, classic_figure) = classic::construction_parent(parent, args, name);
        let mut range = classic::ControlRange {
            parent_size,
            ..Default::default()
        };
        // R2026a Panel and ButtonGroup: in a `figure` the default Units are
        // 'normalized' and Position [0 0 1 1] fills the parent; a `uifigure`
        // keeps pixels.
        if kind.has_panel_body() && classic_figure {
            range.units = classic::Units::Normalized;
            frame.position = [0.0, 0.0, parent_size[0], parent_size[1]];
            frame.normalized_position = Some([0.0, 0.0, 1.0, 1.0]);
        }
        range
    });
    let edited = edit(
        &mut frame,
        args,
        Some(&mut parent),
        name,
        classic_start,
        modern_editor,
    )?;
    if let Some(start) = classic_start {
        let callbacks = std::array::from_fn(|index| {
            edited.input_callbacks.iter().any(|(role, value)| {
                activation::input_index(*role) == Some(index) && !activation::is_empty(value)
            })
        });
        classic::project_input(
            &mut frame,
            &edited.classic_range.unwrap_or(start),
            callbacks,
        );
    }
    if let Some(icon) = icon {
        frame.icon = icon;
    }
    require_editor_input(runtime, frame.editor_input, name)?;
    require_grid_scroll(runtime, &frame, name)?;
    let class = if classic {
        runmat_types::standard::UI_CONTROL
    } else {
        modern_class(kind)
    };
    let parent = parent
        .map(|value| select_control_parent_for_class(runtime, value, kind, Some(class), name))
        .transpose()?;
    #[cfg(any(
        test,
        all(
            feature = "app-ui",
            any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            )
        )
    ))]
    let context_menu = edited
        .context_menu
        .map(super::super::app_menu::prepare_control_attachment)
        .transpose()?
        .flatten();
    #[cfg(any(
        test,
        all(
            feature = "app-ui",
            any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            )
        )
    ))]
    if context_menu.is_some() && parent.is_none() {
        return Err(failure(
            name,
            "ContextMenu requires an explicit parent in its Figure",
        ));
    }
    if classic {
        if let Some(parent) = &parent {
            classic::validate_parent(parent, name)?;
        }
    }
    let grouped_radio = parent.as_ref().is_some_and(|parent| {
        radio_group::group_slot(
            parent.figure().app_control_frames(),
            kind,
            parent.parent_slot(),
        )
        .is_some()
    });
    if grouped_radio
        && (edited.callback.is_some()
            || args.chunks_exact(2).any(|pair| {
                text(&pair[0], 32, name).is_ok_and(|key| key.eq_ignore_ascii_case("Value"))
            }))
    {
        return Err(failure(
            name,
            "create the grouped radio without Value or Callback, then select it through the group",
        ));
    }
    // A classic control keeps its default Position, except in a grid cell:
    // the GridLayout owns the Position of its children (R2026a uigridlayout).
    let grid_parent = parent.as_ref().is_some_and(|parent| {
        parent.parent_slot().is_some_and(|slot| {
            parent
                .figure()
                .app_control_frames()
                .iter()
                .any(|frame| frame.slot == slot && frame.grid.is_some())
        })
    });
    let position_supplied = (classic && !grid_parent)
        || args.chunks_exact(2).any(|pair| {
            text(&pair[0], 32, name).is_ok_and(|key| {
                key.eq_ignore_ascii_case("position")
                    || ((kind.has_matching_inner_position() || (kind.is_edit_field() && !classic))
                        && key.eq_ignore_ascii_case("innerposition"))
            })
        });
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    retirement.arm();
    let mut parked_callback = None;
    let action = if grouped_radio {
        None
    } else if classic {
        match classic::callback_role(kind) {
            Some(role) => activation::prepare_role(runtime, role, edited.callback, name)?,
            None => {
                parked_callback = activation::retain_callback(runtime, edited.callback, name)?;
                None
            }
        }
    } else {
        activation::prepare(runtime, kind, edited.callback, name)?
    };
    let draft_action = activation::prepare_role(
        runtime,
        GraphicsCallbackKind::AppEditorDraft,
        edited.editor_draft_callback,
        name,
    )?;
    let input_actions = edited
        .input_callbacks
        .iter()
        .map(|(role, value)| activation::prepare_role(runtime, *role, Some(value), name))
        .filter_map(Result::transpose)
        .collect::<BuiltinResult<Vec<_>>>()?;
    let mut properties = edited.prepare_properties(runtime, name)?;
    properties.parked_callback = parked_callback;
    let prepared = PreparedControl {
        class,
        frame,
        properties,
        action,
        draft_action,
        input_actions,
        position_supplied,
        #[cfg(any(
            test,
            all(
                feature = "app-ui",
                any(
                    all(feature = "gui", not(target_arch = "wasm32")),
                    all(feature = "plot-web", target_arch = "wasm32")
                )
            )
        ))]
        context_menu,
    };
    work.check()?;
    if let Some(parent) = parent {
        return create_with_action(runtime, &work, parent, prepared, name).await;
    }
    // A uicontrol, uipanel or uibuttongroup without a Parent goes into the
    // current Figure, or a new ordinary Figure when there is none (R2026a
    // uicontrol, uipanel and uibuttongroup pages).
    if classic || matches!(kind, AppControlKind::Panel | AppControlKind::ButtonGroup) {
        if let Some(parent) = classic::implicit_parent(runtime, kind, class, name)? {
            return create_with_action(runtime, &work, parent, prepared, name).await;
        }
        return fresh_passive::create(runtime, &work, prepared, name).await;
    }
    if kind.has_tab_header() || kind == AppControlKind::Tab {
        if let Some(parent) = tabs::implicit_parent(runtime, kind, name)? {
            return create_with_action(runtime, &work, parent, prepared, name).await;
        }
        return fresh_passive::create(runtime, &work, prepared, name).await;
    }
    fresh_passive::create(runtime, &work, prepared, name).await
}

pub(crate) async fn set(
    runtime: Option<&RuntimeContext>,
    selection: &GraphicsPropertySelection,
    args: FunctionArgumentView<'_>,
    name: &'static str,
) -> BuiltinResult<()> {
    let runtime = runtime.ok_or_else(|| failure(name, "requires the original runtime"))?;
    let work = CoordinateWork::admit(Some(runtime), name)?;
    #[cfg(any(test, feature = "app-ui"))]
    lifecycle::require_live(runtime, selection, name)?;
    let input_callbacks: [bool; activation::INPUT_ROLES];
    let panel_range: Option<classic::ControlRange>;
    let container_kind: Option<AppControlKind>;
    let (classic_range, modern_editor) = {
        let guard = registry();
        let state = selection
            .validate(&guard)
            .map_err(|error| map_figure_error(name, error))?;
        let slot = owned_slot(runtime, selection, state, name)?;
        let entry = &state.app_controls[&slot];
        let classic = entry.class == runmat_types::standard::UI_CONTROL;
        let own_frame = state
            .figure
            .app_control_frames()
            .iter()
            .find(|frame| frame.slot == slot);
        let parent_slot = own_frame.and_then(|frame| frame.parent_slot);
        let panel = own_frame.is_some_and(|frame| frame.kind.has_container_callbacks());
        container_kind = own_frame
            .map(|frame| frame.kind)
            .filter(|kind| kind.has_container_callbacks());
        panel_range = panel.then(|| classic::ControlRange {
            parent_size: classic::parent_size(state, parent_slot),
            ..entry.properties.classic_range.unwrap_or_default()
        });
        input_callbacks = std::array::from_fn(|index| entry.input_actions[index].is_some());
        (
            classic.then(|| classic::ControlRange {
                parent_size: classic::parent_size(state, parent_slot),
                ..entry.properties.classic_range.unwrap_or_default()
            }),
            (!classic)
                .then(|| entry.properties.edit_field.clone())
                .flatten(),
        )
    };
    if args.len() == 2
        && text(&args[0], 32, name).is_ok_and(|key| key.eq_ignore_ascii_case("Parent"))
    {
        return reparent::selected(runtime, &work, selection, &args[1], name).await;
    }
    if args.len() == 2
        && text(&args[0], 32, name).is_ok_and(|key| key.eq_ignore_ascii_case("Layout"))
    {
        return grid::reaccept_layout(runtime, &work, selection, &args[1], name);
    }
    if args.len() == 2
        && text(&args[0], 32, name).is_ok_and(|key| key.eq_ignore_ascii_case("Children"))
    {
        // A uicontrol has no children: Children reads empty, and setting
        // that same empty value changes nothing.
        if classic_range.is_some() {
            return match &args[1] {
                Value::Tensor(tensor) if tensor.is_empty() => Ok(()),
                _ => Err(failure(name, "a uicontrol has no children")),
            };
        }
        return grid::reorder_children(runtime, &work, selection, &args[1], name).await;
    }
    if args.len() == 2
        && text(&args[0], 32, name).is_ok_and(|key| key.eq_ignore_ascii_case("SelectedTab"))
    {
        return tabs::assign(runtime, &work, selection, &args[1], name).await;
    }
    if args.len() == 2
        && text(&args[0], 32, name).is_ok_and(|key| key.eq_ignore_ascii_case("SelectedObject"))
    {
        return radio_group::assign(runtime, &work, selection, &args[1], name).await;
    }
    if args.len() == 2
        && classic_range.is_none()
        && text(&args[0], 32, name).is_ok_and(|key| key.eq_ignore_ascii_case("Value"))
        && edit_field::assign_selected_value(runtime, &work, selection, &args[1]).await?
    {
        return Ok(());
    }
    if let Some(role) = (args.len() == 2 && (classic_range.is_some() || panel_range.is_some()))
        .then(|| text(&args[0], 32, name).ok())
        .flatten()
        .and_then(|key| activation::input_role(&key))
        .filter(|role| activation::has_input_role(classic_range.is_some(), container_kind, *role))
    {
        let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
        retirement.arm();
        let action = activation::prepare_role(runtime, role, Some(&args[1]), name)?;
        work.check()?;
        selection
            .ensure_current()
            .map_err(|error| map_figure_error(name, error))?;
        match action {
            Some(action) => {
                activation::install(runtime, selection.receiver().clone(), action, name)?
            }
            None => activation::clear_action(runtime, selection, role, name)?,
        }
        return classic::sync_input(runtime, &work, selection, name).await;
    }
    if args.len() == 2
        && text(&args[0], 32, name).is_ok_and(|key| {
            is_callback(&key) || (classic_range.is_some() && key.eq_ignore_ascii_case("Callback"))
        })
    {
        let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
        retirement.arm();
        let (kind, grouped_radio) = {
            let guard = registry();
            let state = selection
                .validate(&guard)
                .map_err(|error| map_figure_error(name, error))?;
            let slot = owned_slot(runtime, selection, state, name)?;
            let frames = state.figure.app_control_frames();
            let frame = frames
                .iter()
                .find(|frame| frame.slot == slot)
                .ok_or_else(|| failure(name, "control retired"))?;
            (
                frame.kind,
                radio_group::group_slot(frames, frame.kind, frame.parent_slot).is_some(),
            )
        };
        let key = text(&args[0], 32, name)?;
        let classic_callback = classic_range.is_some()
            && key.eq_ignore_ascii_case("Callback")
            && classic::supports_callback(kind);
        // A classic text control holds its Callback with no queue role.
        if classic_range.is_some()
            && key.eq_ignore_ascii_case("Callback")
            && classic::callback_role(kind).is_none()
        {
            let token = activation::retain_callback(runtime, Some(&args[1]), name)?;
            work.check()?;
            selection
                .ensure_current()
                .map_err(|error| map_figure_error(name, error))?;
            return activation::park(runtime, selection, token, name);
        }
        let modern_callback =
            (classic_range.is_none() || !kind.is_edit_field()) && callback_matches(&key, kind);
        if !classic_callback && !modern_callback {
            return Err(failure(
                name,
                "callback property belongs to another control kind",
            ));
        }
        if classic_callback {
            if grouped_radio {
                return Err(failure(
                    name,
                    "a grouped classic radio has no individual Callback",
                ));
            }
            classic::validate_callback(kind, &args[1], name)?;
        }
        let role = if key.eq_ignore_ascii_case("ValueChangingFcn") {
            GraphicsCallbackKind::AppEditorDraft
        } else if classic_callback {
            classic::callback_role(kind).expect("caller checked the classic Callback")
        } else {
            action_role(kind).expect("caller checked the control callback property")
        };
        let action = activation::prepare_role(runtime, role, Some(&args[1]), name)?;
        work.check()?;
        selection
            .ensure_current()
            .map_err(|error| map_figure_error(name, error))?;
        return match action {
            Some(action) => {
                activation::install(runtime, selection.receiver().clone(), action, name)
            }
            None => activation::clear_action(runtime, selection, role, name),
        };
    }
    let icon =
        super::button::prepare_icon(runtime, &work, args, classic_range.is_some(), name).await?;
    let restyle = match classic_range {
        Some(_) => restyle::Restyle::prepare(runtime, selection, args, name)?,
        None => None,
    };
    let defer = runtime.graphics_callback_mutation().is_some();
    let ((), updated) = update_frame_with_properties(
        runtime,
        &work,
        selection,
        name,
        |frame| {
            let mut classic_range = classic_range;
            if let (Some(restyle), Some(range)) = (&restyle, classic_range.as_mut()) {
                restyle.apply(frame, range, name)?;
            }
            let mut edited = edit(
                frame,
                args,
                None,
                name,
                classic_range.or(panel_range),
                modern_editor,
            )?;
            let mut drop_edit_field = false;
            if let Some(restyle) = &restyle {
                // The range carries Value, SliderStep and ListboxTop from
                // the old style's owners.
                edited.classic_range = edited.classic_range.or(classic_range);
                (edited.edit_field, drop_edit_field) =
                    restyle.edit_field(frame, edited.edit_field.take(), name)?;
            }
            if let Some(range) = edited.classic_range.or(classic_range) {
                classic::project_input(frame, &range, input_callbacks);
            }
            if let Some(icon) = icon {
                frame.icon = icon;
            }
            require_editor_input(runtime, frame.editor_input, name)?;
            require_grid_scroll(runtime, frame, name)?;
            if edited.callback.is_some() || edited.editor_draft_callback.is_some() {
                return Err(failure(name, "assign a callback property separately"));
            }
            let mut properties = edited.prepare_properties(runtime, name)?;
            properties.drop_edit_field = drop_edit_field;
            Ok(((), properties))
        },
        defer,
    )?;
    complete_update(runtime, &work, updated, defer).await?;
    let Some(restyle) = restyle else {
        return Ok(());
    };
    // The update moved the Figure to a new scene: select the control again.
    let current = GraphicsPropertySelection::capture(selection.receiver().clone())
        .map_err(|error| map_figure_error(name, error))?;
    if !restyle.register(runtime, &current, name)? {
        return Ok(());
    }
    // Hosts project editor and gesture bindings from the registration when
    // a scene is presented: present the new style's registration.
    let ((), updated) = update_frame(runtime, &work, &current, name, |_| Ok(()), defer)?;
    complete_update(runtime, &work, updated, defer).await
}

fn require_editor_input(
    runtime: &RuntimeContext,
    mode: AppEditorInputMode,
    name: &'static str,
) -> BuiltinResult<()> {
    if mode == AppEditorInputMode::Multiline
        && !runtime
            .service_ports()
            .graphics_presentation()
            .is_some_and(|host| host.supports_app_editor_input(mode))
    {
        return Err(failure(
            name,
            "the selected graphics host cannot present multiline editor input",
        ));
    }
    Ok(())
}

fn require_grid_scroll(
    runtime: &RuntimeContext,
    frame: &AppControlFrame,
    name: &'static str,
) -> BuiltinResult<()> {
    if frame.grid.as_ref().is_some_and(|grid| grid.scrollable) {
        #[cfg(feature = "app-ui")]
        if runtime
            .service_ports()
            .graphics_presentation()
            .is_some_and(|host| host.supports_app_grid_scroll(runtime))
        {
            return Ok(());
        }
        #[cfg(not(feature = "app-ui"))]
        let _ = runtime;
        return Err(failure(
            name,
            "the selected graphics host cannot present GridLayout scrolling",
        ));
    }
    Ok(())
}

pub(super) fn retain_label_value(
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
    /// Classic ButtonDownFcn, KeyPressFcn and KeyReleaseFcn at construction.
    input_callbacks: Vec<(GraphicsCallbackKind, &'a Value)>,
    editor_draft_callback: Option<&'a Value>,
    tag: Option<String>,
    handle_visibility: Option<GraphicsHandleVisibility>,
    label_text: Option<&'a Value>,
    label_tooltip: Option<&'a Value>,
    label_user_data: Option<&'a Value>,
    label_icon: Option<&'a Value>,
    classic_range: Option<classic::ControlRange>,
    interruptible: Option<bool>,
    busy_cancel: Option<bool>,
    edit_field: Option<edit_field::EditFieldState>,
    #[cfg(any(test, feature = "app-ui"))]
    create_action: Option<(&'a Value, &'static str)>,
    #[cfg(any(test, feature = "app-ui"))]
    delete_action: Option<(&'a Value, &'static str)>,
    #[cfg(all(
        feature = "app-ui",
        any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32"),
        )
    ))]
    grid_interruptible: Option<bool>,
    #[cfg(any(
        test,
        all(
            feature = "app-ui",
            any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            )
        )
    ))]
    context_menu: Option<&'a Value>,
}

impl EditedControl<'_> {
    fn prepare_properties(
        self,
        runtime: &RuntimeContext,
        name: &'static str,
    ) -> BuiltinResult<ControlProperties> {
        #[cfg(all(
            feature = "app-ui",
            any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32"),
            )
        ))]
        if self.grid_interruptible.is_some()
            && (!runtime
                .service_ports()
                .graphics_callback_queue()
                .and_then(crate::context::WeakRuntimeGraphicsCallbackQueue::upgrade)
                .is_some_and(|queue| queue.belongs_to(runtime.local_identity()))
                || !runtime
                    .service_ports()
                    .require_fresh_app_figure_presentation(name)
                    .is_ok_and(|host| host.admits_app_controls(runtime)))
        {
            return Err(failure(
                name,
                "GridLayout Interruptible requires its selected callback owner",
            ));
        }
        let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
        retirement.arm();
        #[cfg(any(test, feature = "app-ui"))]
        let lifecycle = {
            use callbacks::lifecycle::LifecycleAction;
            lifecycle::Properties {
                create: self
                    .create_action
                    .map(|(body, label)| {
                        LifecycleAction::prepare(runtime, body, "CreateFcn", label)
                    })
                    .transpose()?,
                delete: self
                    .delete_action
                    .map(|(body, label)| {
                        LifecycleAction::prepare(runtime, body, "DeleteFcn", label)
                    })
                    .transpose()?,
                #[cfg(all(
                    feature = "app-ui",
                    any(
                        all(feature = "gui", not(target_arch = "wasm32")),
                        all(feature = "plot-web", target_arch = "wasm32"),
                    )
                ))]
                interruptible: self.grid_interruptible,
            }
        };
        if self.label_text.is_none()
            && self.label_tooltip.is_none()
            && self.label_user_data.is_none()
            && self.label_icon.is_none()
        {
            retirement.disarm();
            return Ok(ControlProperties {
                tag: self.tag,
                handle_visibility: self.handle_visibility,
                classic_range: self.classic_range,
                interruptible: self.interruptible,
                busy_cancel: self.busy_cancel,
                edit_field: self.edit_field,
                #[cfg(any(test, feature = "app-ui"))]
                lifecycle,
                ..ControlProperties::default()
            });
        }
        // Retire a partial proposal if a later independent root fails.
        let values = ControlProperties {
            tag: self.tag,
            handle_visibility: self.handle_visibility,
            text: retain_label_value(runtime, self.label_text, name)?,
            tooltip: retain_label_value(runtime, self.label_tooltip, name)?,
            user_data: retain_label_value(runtime, self.label_user_data, name)?,
            icon: retain_label_value(runtime, self.label_icon, name)?,
            classic_range: self.classic_range,
            interruptible: self.interruptible,
            busy_cancel: self.busy_cancel,
            // Set by the constructor, or by `activation::park`.
            parked_callback: None,
            edit_field: self.edit_field,
            drop_edit_field: false,
            #[cfg(any(test, feature = "app-ui"))]
            lifecycle,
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
    mut classic_range: Option<classic::ControlRange>,
    mut modern_editor: Option<edit_field::EditFieldState>,
) -> BuiltinResult<EditedControl<'a>> {
    if !args.len().is_multiple_of(2) {
        return Err(failure(name, "control properties require name-value pairs"));
    }
    if args.len() > 64 {
        return Err(failure(name, "too many control properties"));
    }
    let mut edited = EditedControl::default();
    // Panels and button groups share the classic property owner for Units,
    // FontUnits and the policy fields (`panel::edit`), not the uicontrol
    // properties.
    let mut panel_range = if frame.kind.has_container_callbacks() {
        classic_range.take()
    } else {
        None
    };
    // A constructed panel keeps its starting range (the default Units of its
    // Figure family) even when no Units-owned property is given.
    let mut panel_range_changed = construction_parent.is_some() && panel_range.is_some();
    let classic = classic_range.is_some();
    let classic_editor = classic && frame.kind == AppControlKind::TextEditField;
    let is_modern_editor = modern_editor.is_some();
    let previously_rounding = modern_editor
        .as_ref()
        .is_some_and(edit_field::EditFieldState::rounds_fractional);
    let mut editor_changed = is_modern_editor && construction_parent.is_some();
    let mut editor_value = None;
    let mut classic_value = None;
    let mut classic_range_changed = false;
    for pair in args.chunks_exact(2) {
        let key = text(pair.get(0).expect("property pair"), 32, name)?;
        let value = pair.get(1).expect("property pair");
        let key = key.to_ascii_lowercase();
        if let Some(range) = panel_range.as_mut() {
            if super::panel::edit(frame, range, &key, value, name)? {
                panel_range_changed = true;
                continue;
            }
        }
        if let Some(editor) = &mut modern_editor {
            match key.as_str() {
                "value" => {
                    editor_value = Some(value);
                    editor_changed = true;
                    continue;
                }
                "valuechangingfcn" if frame.kind.is_edit_field() => {
                    edited.editor_draft_callback = Some(value);
                    continue;
                }
                _ if editor.configure(&key, value)? => {
                    editor_changed = true;
                    continue;
                }
                _ => {}
            }
        }
        if let Some(spec) = frame.grid.as_mut() {
            if grid::edit(spec, &key, value, name)? {
                continue;
            }
        }
        match key.as_str() {
            // The caller prepared the Icon through the uistyle ingress.
            "icon" if !classic && super::button::has_icon_kind(frame.kind) => {
                edited.label_icon = Some(value);
            }
            "iconalignment" if !classic && super::button::has_icon_kind(frame.kind) => {
                frame.icon_alignment = super::button::parse_alignment(value, name)?;
            }
            // Classic Style was selected and validated before editing the
            // shared frame: by the constructor, or by `restyle` on set.
            "style" if classic => {}
            // Classic properties that convert through Units and FontUnits or
            // have no painted projection (R2026a UIControl properties).
            "units" if classic => {
                let range = classic_range.as_mut().expect("classic control has a range");
                range.units = classic::Units::parse(value, name)?;
                classic::retarget_units(frame, range);
                classic_range_changed = true;
            }
            "fontunits" if classic => {
                classic_range
                    .as_mut()
                    .expect("classic control has a range")
                    .font_units = classic::FontUnits::parse(value, name)?;
                classic_range_changed = true;
            }
            "position" | "innerposition" | "outerposition" if classic => {
                let range = classic_range.as_ref().expect("classic control has a range");
                classic::store_position(frame, range, numeric_row(value, name)?, name)?;
            }
            "fontsize" if classic => {
                let size = number(value, name)?;
                let range = classic_range.as_ref().expect("classic control has a range");
                frame.points = range.font_units.to_points(size, frame.position[3]);
                frame.font_size_set = true;
            }
            // The caller prepared CData through the uistyle icon ingress.
            "cdata" if classic => {
                frame.icon_alignment = runmat_plot::plots::app_control::AppIconAlignment::Center;
                edited.label_icon = Some(value);
            }
            "tooltipstring" if classic => {
                frame.tooltip = label_text::display(value, name)?;
                edited.label_tooltip = Some(value);
            }
            "foregroundcolor" | "backgroundcolor" if classic => {
                // [] restores the theme color the host paints by default.
                let color = match value {
                    Value::Tensor(tensor) if tensor.is_empty() => None,
                    _ => Some(parse_color(value, name)?),
                };
                if key == "foregroundcolor" {
                    frame.font_color = color;
                } else {
                    frame.background_color = color;
                }
            }
            // R2026a UIControl Enable: 'on', 'off' or 'inactive' (painted
            // as enabled, takes no input).
            "enable" if classic => {
                let range = classic_range.as_mut().expect("classic control has a range");
                range.inactive =
                    text(value, 8, name).is_ok_and(|text| text.eq_ignore_ascii_case("inactive"));
                frame.enabled = range.inactive || on_off(value, name)?;
                classic_range_changed = true;
            }
            "horizontalalignment" if classic => {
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
            "interruptible" | "hittest" | "selected" | "selectionhighlight" if classic => {
                let on = on_off(value, name)?;
                let range = classic_range.as_mut().expect("classic control has a range");
                match key.as_str() {
                    "interruptible" => range.interruptible = on,
                    "hittest" => range.hit_test = on,
                    "selected" => range.selected = on,
                    _ => range.selection_highlight = on,
                }
                classic_range_changed = true;
            }
            "pickableparts" if classic => {
                classic_range
                    .as_mut()
                    .expect("classic control has a range")
                    .pickable_parts = classic::PickableParts::parse(value, name)?;
                classic_range_changed = true;
            }
            "busyaction" if classic => {
                classic_range
                    .as_mut()
                    .expect("classic control has a range")
                    .busy_cancel = match text(value, 8, name)?.to_ascii_lowercase().as_str() {
                    "queue" => false,
                    "cancel" => true,
                    _ => return Err(failure(name, "BusyAction must be 'queue' or 'cancel'")),
                };
                classic_range_changed = true;
            }
            // A UI component's own policy (classic controls, panels and grid
            // layouts keep theirs elsewhere).
            "interruptible"
                if !classic
                    && panel_range.is_none()
                    && frame.kind != AppControlKind::GridLayout =>
            {
                edited.interruptible = Some(on_off(value, name)?);
            }
            "busyaction" if !classic && panel_range.is_none() => {
                edited.busy_cancel =
                    Some(match text(value, 8, name)?.to_ascii_lowercase().as_str() {
                        "queue" => false,
                        "cancel" => true,
                        _ => return Err(failure(name, "BusyAction must be 'queue' or 'cancel'")),
                    });
            }
            "buttondownfcn" | "keypressfcn" | "keyreleasefcn" | "sizechangedfcn" | "resizefcn"
                if construction_parent.is_some()
                    && activation::input_role(&key).is_some_and(|role| {
                        activation::has_input_role(classic, Some(frame.kind), role)
                    }) =>
            {
                let role = activation::input_role(&key).expect("input callback name");
                edited.input_callbacks.push((role, value));
            }
            "extent" | "type" | "beingdeleted" if classic => {
                return Err(failure(name, "this property is read-only"));
            }
            "string" if classic => {
                if !super::choice::set_items(frame, value, name)? {
                    frame.text = classic::display_string(frame.kind, value, name)?;
                }
                edited.label_text = Some(value);
            }
            "value" if classic && frame.kind.has_choice() => {
                super::choice::set_value(frame, value, name)?;
            }
            "sliderstep" if classic => {
                let step = super::choice::parse_slider_step(value, name)?;
                if !super::choice::set_slider_step(frame, step) {
                    classic_range
                        .as_mut()
                        .expect("classic control has a range")
                        .slider_step = step;
                    classic_range_changed = true;
                }
            }
            "listboxtop" if classic => {
                let first = super::choice::parse_listbox_top(value, name)?;
                if !super::choice::set_listbox_top(frame, first) {
                    classic_range
                        .as_mut()
                        .expect("classic control has a range")
                        .listbox_top = first;
                    classic_range_changed = true;
                }
            }
            "callback" if classic && activation::is_empty(value) => {}
            "callback" if classic && classic::style_name(frame.kind).is_some() => {
                classic::validate_callback(frame.kind, value, name)?;
                edited.callback = Some(value);
            }
            "min" | "max" if classic && classic::has_range(frame.kind) => {
                let next = number(value, name)?;
                let range = classic_range.as_mut().expect("classic control has a range");
                if key == "min" {
                    range.min = next;
                } else {
                    range.max = next;
                }
                classic_range_changed = true;
            }
            "tag" => edited.tag = Some(text(value, MAX_APP_CONTROL_TEXT_BYTES, name)?),
            "handlevisibility" => edited.handle_visibility = Some(handle_visibility(value, name)?),
            "text" if frame.kind.has_styled_text() => {
                frame.text = label_text::display(value, name)?;
                edited.label_text = Some(value);
            }
            "tooltip" if frame.kind.has_text_style() || frame.kind.has_tooltip_only() => {
                frame.tooltip = label_text::display(value, name)?;
                edited.label_tooltip = Some(value);
            }
            "userdata" if frame.kind.has_text_style() || frame.kind.keeps_container_user_data() => {
                edited.label_user_data = Some(value);
            }
            #[cfg(all(
                feature = "app-ui",
                any(
                    all(feature = "gui", not(target_arch = "wasm32")),
                    all(feature = "plot-web", target_arch = "wasm32"),
                )
            ))]
            "interruptible" if frame.kind == AppControlKind::GridLayout => {
                edited.grid_interruptible = Some(on_off(value, name)?);
            }
            #[cfg(any(test, feature = "app-ui"))]
            "createfcn" | "deletefcn" => {
                let (create, delete) = lifecycle::source_labels(frame.kind).ok_or_else(|| {
                    failure(name, "this control has no selected lifecycle callback")
                })?;
                if key == "createfcn" {
                    edited.create_action = Some((value, create));
                } else {
                    edited.delete_action = Some((value, delete));
                }
            }
            #[cfg(any(
                test,
                all(
                    feature = "app-ui",
                    any(
                        all(feature = "gui", not(target_arch = "wasm32")),
                        all(feature = "plot-web", target_arch = "wasm32")
                    )
                )
            ))]
            "contextmenu"
                if matches!(
                    frame.kind,
                    AppControlKind::Label | AppControlKind::GridLayout
                ) && construction_parent.is_some() =>
            {
                if edited.context_menu.replace(value).is_some() {
                    return Err(failure(name, "provide ContextMenu once"));
                }
            }
            "text" if !frame.kind.accepts_children() && !frame.kind.is_edit_field() => {
                frame.text = text(value, MAX_APP_CONTROL_TEXT_BYTES, name)?
            }
            "title" if frame.kind == AppControlKind::Tab => {
                frame.text = label_text::tab_title(value, name)?;
            }
            "title" if frame.kind.has_panel_title() => {
                frame.text = text(value, MAX_APP_CONTROL_TEXT_BYTES, name)?
            }
            "parent"
                if classic_editor
                    || is_modern_editor
                    || frame.kind.has_styled_text()
                    || frame.kind.is_pressable()
                    || frame.kind.has_tab_header()
                    || matches!(
                        frame.kind,
                        AppControlKind::GridLayout
                            | AppControlKind::Panel
                            | AppControlKind::ButtonGroup
                            | AppControlKind::Tab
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
            "innerposition"
                if (frame.kind.has_matching_inner_position() || is_modern_editor)
                    && frame.grid_cell.is_none() =>
            {
                frame.position = numeric_row(value, name)?
            }
            "fontsize"
                if !frame.kind.has_tab_header()
                    && !matches!(frame.kind, AppControlKind::Tab | AppControlKind::GridLayout) =>
            {
                frame.points = number(value, name)?;
                frame.font_size_set = true;
            }
            "fontcolor" if !frame.kind.accepts_children() => {
                frame.font_color = parse_optional_color(value, name)?
            }
            "foregroundcolor"
                if frame.kind.has_panel_title()
                    || matches!(frame.kind, AppControlKind::RadioButton { .. })
                    || frame.kind.has_choice() =>
            {
                frame.font_color = parse_optional_color(value, name)?
            }
            "backgroundcolor" if !frame.kind.has_tab_header() => {
                frame.background_color = if text(value, 64, name)
                    .is_ok_and(|s| s.eq_ignore_ascii_case("none"))
                    && frame.kind == AppControlKind::Label
                {
                    None
                } else {
                    parse_optional_color(value, name)?
                };
                frame.grid_background_from_theme = false;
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
            "verticalalignment"
                if frame.kind.is_button() || frame.kind == AppControlKind::Label =>
            {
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
            // R2026a Interpreter (uilabel, uibutton, uicheckbox, uiradiobutton):
            // 'none', 'tex', 'latex' or 'html'.
            "interpreter" if !classic && frame.kind.takes_interpreter() => {
                use runmat_plot::plots::text_markup::TextInterpreter;
                frame.label_text_style.interpreter =
                    match TextInterpreter::parse(&text(value, 8, name)?) {
                        Some(TextInterpreter::None) => None,
                        Some(
                            interpreter @ (TextInterpreter::Tex
                            | TextInterpreter::Latex
                            | TextInterpreter::Html),
                        ) => Some(interpreter),
                        None => {
                            return Err(failure(
                                name,
                                "Interpreter must be 'none', 'tex', 'latex' or 'html'",
                            ))
                        }
                    };
            }
            "fontangle" if frame.kind.has_text_style() => {
                frame.label_text_style.italic =
                    match text(value, 6, name)?.to_ascii_lowercase().as_str() {
                        "normal" => false,
                        "italic" => true,
                        _ => return Err(failure(name, "FontAngle must be 'normal' or 'italic'")),
                    };
            }
            "fontweight" if frame.kind.has_text_style() => {
                frame.label_text_style.font_weight =
                    match text(value, 6, name)?.to_ascii_lowercase().as_str() {
                        "normal" => AppFontWeight::Normal,
                        "bold" => AppFontWeight::Bold,
                        _ => return Err(failure(name, "FontWeight must be 'normal' or 'bold'")),
                    };
            }
            "fontname" if frame.kind.has_text_style() => {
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
            "wordwrap" if !frame.kind.accepts_children() && !frame.kind.is_edit_field() => {
                frame.wrap = on_off(value, name)?
            }
            "visible" if frame.kind != AppControlKind::Tab => frame.visible = on_off(value, name)?,
            "enable"
                if frame.kind.is_pressable()
                    || frame.kind == AppControlKind::Label
                    || frame.kind.is_edit_field() =>
            {
                frame.enabled = on_off(value, name)?
            }
            // EditField Editable: 'off' keeps the text selectable, unchangeable.
            "editable" if !classic && frame.kind.is_edit_field() => {
                frame.read_only = !on_off(value, name)?
            }
            "value" if classic && frame.kind.value().is_some() => {
                classic_value = Some(number(value, name)?);
            }
            // A push button, text or edit control keeps Value as data.
            "value" if classic => {
                classic_range
                    .as_mut()
                    .expect("classic control has a range")
                    .stored_value = number(value, name)?;
                classic_range_changed = true;
            }
            "value" if frame.kind.value().is_some() => {
                let value = toggle_value(value, name)?;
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
            key if !classic_editor && callback_matches(key, frame.kind) => {
                edited.callback = Some(value);
            }
            _ => return Err(failure(name, "unsupported control property")),
        }
    }
    if let Some(editor) = modern_editor.filter(|_| editor_changed) {
        let editor = editor.finish_configuration(editor_value, previously_rounding)?;
        frame.text = editor.display()?;
        frame.placeholder = editor.placeholder().to_owned();
        edited.edit_field = Some(editor);
    }
    if let Some(range) = classic_range.filter(|_| classic::has_range(frame.kind)) {
        if classic_editor {
            let mode = classic::editor_mode(&range);
            if construction_parent.is_some()
                || edited.label_text.is_some()
                || frame.editor_input != mode
            {
                let field = edit_field::EditFieldState::classic_text(&frame.text, mode, name)?;
                frame.editor_input = mode;
                frame.text = field.display()?;
                edited.edit_field = Some(field);
            }
        }
        super::choice::sync_range(frame, range);
        // A slider with Min >= Max keeps its properties and is not drawn.
        if frame.kind.value().is_some() && range.min >= range.max {
            return Err(failure(name, "classic toggle Min must be less than Max"));
        }
        if let Some(value) = classic_value {
            let checked = range
                .checked(value)
                .ok_or_else(|| failure(name, "classic toggle Value must equal Min or Max"))?;
            frame.kind = frame.kind.with_value(checked).expect("validated toggle");
        }
        if classic_range_changed {
            edited.classic_range = Some(range);
        }
    }
    if panel_range_changed {
        edited.classic_range = panel_range;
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
        || key.eq_ignore_ascii_case("ValueChangingFcn")
        || key.eq_ignore_ascii_case("SelectionChangedFcn")
}

pub(super) fn callback_matches(key: &str, kind: AppControlKind) -> bool {
    // This paint kind belongs to the nominal classic UIControl, which
    // exposes Callback rather than a modern ValueChangedFcn.
    if matches!(kind, AppControlKind::RadioButton { .. }) {
        return false;
    }
    (key.eq_ignore_ascii_case("ButtonPushedFcn") && kind == AppControlKind::PushButton)
        || (key.eq_ignore_ascii_case("ValueChangedFcn")
            && (kind.value().is_some() || kind.is_edit_field()))
        || (key.eq_ignore_ascii_case("ValueChangingFcn") && kind.is_edit_field())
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

/// A component color, or `[]` for the theme color an unset color reads as.
/// Setting back what `get` returned restores the theme color.
fn parse_optional_color(value: &Value, name: &'static str) -> BuiltinResult<Option<[f64; 3]>> {
    match value {
        Value::Tensor(tensor) if tensor.is_empty() => Ok(None),
        _ => parse_color(value, name).map(Some),
    }
}

pub(in super::super) fn parse_color(value: &Value, name: &'static str) -> BuiltinResult<[f64; 3]> {
    if matches!(value, Value::CharArray(_) | Value::String(_)) {
        let text = text(value, 32, name)?;
        return super::super::super::style::rgb_from_name_or_token(&text)
            .ok_or_else(|| failure(name, "unsupported control color"));
    }
    let color: [f64; 3] = numeric_row(value, name)?;
    if color.iter().all(|value| (0.0..=1.0).contains(value)) {
        Ok(color)
    } else {
        Err(failure(name, "RGB components must be in [0, 1]"))
    }
}

pub(super) fn handle_visibility(
    value: &Value,
    name: &'static str,
) -> BuiltinResult<GraphicsHandleVisibility> {
    let value = text(value, 16, name)?;
    GraphicsHandleVisibility::parse(&value)
        .ok_or_else(|| failure(name, "HandleVisibility must be 'on', 'callback' or 'off'"))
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

fn toggle_value(value: &Value, name: &'static str) -> BuiltinResult<bool> {
    match value {
        Value::Bool(value) => Ok(*value),
        Value::LogicalArray(value) if value.data.len() == 1 => Ok(value.data[0] != 0),
        _ => match number(value, name) {
            Ok(0.0) => Ok(false),
            Ok(1.0) => Ok(true),
            _ => Err(failure(
                name,
                "Value must be logical or numeric zero or one",
            )),
        },
    }
}
