//! Figure property rendering from one selected metadata snapshot.

use super::super::state::{FigurePropertySnapshot, GraphicsPropertySelection};
use super::*;
use crate::builtins::plotting::figure::theme;
use crate::execution::RootedValue;
use runmat_plot::plots::figure::FigureKind;

/// A figure's Parent is the graphics root (`groot`, handle 0), as in MATLAB.
const ROOT_HANDLE: f64 = 0.0;

pub(super) fn name(figure: &runmat_plot::plots::Figure) -> &str {
    figure.name.as_deref().unwrap_or_default()
}

pub(super) fn get_compatibility(
    handle: FigureHandle,
    property: Option<&str>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    let mut snapshot =
        super::super::state::figure_property_snapshot_alias(handle, reads_sg_title(property))
            .map_err(|error| map_figure_error(builtin, error))?;
    if snapshot
        .selection
        .as_ref()
        .is_some_and(|selection| observe_window_size(selection, property))
    {
        snapshot =
            super::super::state::figure_property_snapshot_alias(handle, reads_sg_title(property))
                .map_err(|error| map_figure_error(builtin, error))?;
    }
    if (snapshot.has_menus
        || (snapshot.figure.kind() == FigureKind::Plot
            && !snapshot.figure.app_control_frames().is_empty()))
        && reads_children(property)
    {
        return get_selected(
            snapshot
                .selection
                .as_ref()
                .ok_or_else(|| super::receiver::property_unavailable(builtin))?,
            property,
            builtin,
        );
    }
    render(snapshot, property, None, builtin)
}

fn reads_children(property: Option<&str>) -> bool {
    matches!(
        property.map(canonical_property_name).as_deref(),
        None | Some("children")
    )
}

fn reads_sg_title(property: Option<&str>) -> bool {
    matches!(
        property.map(canonical_property_name).as_deref(),
        None | Some("children" | "sgtitle")
    )
}

/// A Position read first takes the window size the host presented, so a
/// user resize reads back (R2026a Figure Position).
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
fn observe_window_size(selection: &GraphicsPropertySelection, property: Option<&str>) -> bool {
    if !matches!(
        property.map(canonical_property_name).as_deref(),
        None | Some("position" | "innerposition" | "outerposition")
    ) {
        return false;
    }
    let Some(runtime) = crate::context::legacy::active() else {
        return false;
    };
    let Ok(service) = runtime.service_ports().require_graphics_presentation("get") else {
        return false;
    };
    let Ok(Some(size)) = service.presented_figure_size(
        &runtime,
        selection.figure_receiver(),
        selection.scene_lease(),
    ) else {
        return false;
    };
    super::super::state::observe_presented_figure_size(
        selection.figure_receiver(),
        selection.scene_lease(),
        size,
    )
}

#[cfg(not(all(feature = "gui", not(target_arch = "wasm32"))))]
fn observe_window_size(_selection: &GraphicsPropertySelection, _property: Option<&str>) -> bool {
    false
}

pub(super) fn get_selected(
    selection: &GraphicsPropertySelection,
    property: Option<&str>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    observe_window_size(selection, property);
    let snapshot = selection
        .figure_snapshot(reads_sg_title(property))
        .map_err(|error| map_figure_error(builtin, error))?;
    let app_children = if reads_children(property)
        && (snapshot.figure.kind() == FigureKind::Ui
            || snapshot.has_menus
            || !snapshot.figure.app_control_frames().is_empty())
    {
        let runtime = crate::context::legacy::active()
            .ok_or_else(|| super::receiver::property_unavailable(builtin))?;
        super::super::state::app_control::read_figure_children(&runtime, selection, builtin)?
    } else if reads_children(property)
        && snapshot.figure.annotations.is_empty()
        && snapshot.sg_title.is_none()
    {
        let runtime = crate::context::legacy::active();
        super::super::state::app_control::resolve_children(
            runtime.as_ref(),
            &snapshot.axes,
            builtin,
        )?
    } else {
        None
    };
    render(snapshot, property, app_children, builtin)
}

fn render(
    snapshot: FigurePropertySnapshot,
    property: Option<&str>,
    app_children: Option<RootedValue>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    let FigurePropertySnapshot {
        selection,
        handle,
        figure,
        position,
        axes,
        current_axes,
        sg_title,
        has_menus: _,
        tag,
        user_data,
        theme_changed_fcn,
        units,
        waitbar,
    } = snapshot;
    let empty = || Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).expect("empty property"));
    let number = || {
        if figure.kind() == FigureKind::Ui {
            empty()
        } else {
            Value::Num(handle.as_u32() as f64)
        }
    };
    let current = || current_axes.map_or_else(empty, Value::Num);
    let children = |mut axes: Vec<f64>| {
        if let Some(app_children) = &app_children {
            return app_children.value().clone();
        }
        axes.extend(figure.annotations.iter().rev().map(|a| a.id as f64));
        axes.extend(sg_title);
        handles_value(axes)
    };
    let result = match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = runmat_value::UnboundedStructValueBuilder::new();
            st.insert("Handle", Value::Num(handle.as_u32() as f64));
            st.insert("Number", number());
            st.insert("Type", Value::String("figure".into()));
            st.insert("CurrentAxes", current());
            st.insert("Children", children(axes));
            st.insert("Parent", Value::Num(ROOT_HANDLE));
            st.insert("Name", Value::string(name(figure.as_ref())));
            st.insert("HandleVisibility", Value::string(figure.handle_visibility));
            st.insert("NumberTitle", Value::Bool(figure.number_title));
            st.insert("Visible", Value::Bool(figure.visible));
            st.insert(
                "Position",
                figure_position_value(units.pixels_in_units(position)),
            );
            st.insert("Color", rgb_triplet_value(figure.background_color));
            st.insert("Tag", Value::string(tag));
            st.insert("UserData", user_data.unwrap_or_else(empty));
            st.insert("Units", Value::string(units.as_str()));
            st.insert("ThemeChangedFcn", theme_changed_fcn?);
            if let Some(waitbar) = waitbar {
                st.insert("WaitbarProgress", Value::Num(waitbar.progress));
                st.insert("WaitbarMessage", Value::string(waitbar.message));
            }
            st.insert("SGTitle", sg_title.map_or_else(empty, Value::Num));
            Ok(Value::Struct(st.finish()))
        }
        Some("number") => Ok(number()),
        Some("type") => Ok(Value::String("figure".into())),
        Some("currentaxes") => Ok(current()),
        Some("children") => Ok(children(axes)),
        Some("parent") => Ok(Value::Num(ROOT_HANDLE)),
        Some("name") => Ok(Value::string(name(figure.as_ref()))),
        Some("handlevisibility") => Ok(Value::string(figure.handle_visibility)),
        Some("numbertitle") => Ok(Value::Bool(figure.number_title)),
        Some("visible") => Ok(Value::Bool(figure.visible)),
        Some("position") => Ok(figure_position_value(units.pixels_in_units(position))),
        Some("color") => Ok(rgb_triplet_value(figure.background_color)),
        Some("theme") => {
            theme::admit_property_read(builtin)?;
            Ok(theme::value(figure.theme_mode))
        }
        Some("thememode") => {
            theme::admit_property_read(builtin)?;
            Ok(theme::mode_value(figure.theme_mode))
        }
        Some("themechangedfcn") => theme_changed_fcn,
        Some("waitbarprogress") => Ok(Value::Num(
            waitbar.map(|state| state.progress).unwrap_or(f64::NAN),
        )),
        Some("waitbarmessage") => Ok(Value::string(
            waitbar.map(|state| state.message).unwrap_or_default(),
        )),
        Some("tag") => Ok(Value::string(tag)),
        Some("userdata") => Ok(user_data.unwrap_or_else(empty)),
        Some("units") => Ok(Value::string(units.as_str())),
        Some("sgtitle") => Ok(sg_title.map_or_else(empty, Value::Num)),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported figure property `{other}`"),
        )),
    };
    let value = result?;
    if let Some(selection) = selection {
        selection
            .ensure_current()
            .map_err(|error| map_figure_error(builtin, error))?;
    }
    Ok(value)
}
