#[path = "properties/text_input.rs"]
mod text_input;
#[path = "properties/ui_style.rs"]
pub(crate) mod ui_style;
use runmat_plot::plots::figure::{AxesNextPlot, AxisTickDimension};
use runmat_plot::plots::{
    ColorMap, LegendStyle, NumericPlotData, PolarHistogramDisplayStyle, ShadingMode, TextStyle,
};
use runmat_value::{
    CellArray, CharArray, NumericScalar, StringArray, Tensor, UnboundedStructValueBuilder, Value,
};
use std::borrow::Cow;
use text_input::{ValidatedStylePairs, ValidatedStyleValue};

#[path = "properties/async_readback.rs"]
mod async_readback;
#[path = "properties/scatter3_data.rs"]
mod scatter3_data;
#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
pub(crate) use async_readback::get_child_property_from_snapshot;
pub use async_readback::get_properties_async;
pub(crate) use async_readback::set_properties_async_with_runtime;
#[path = "properties/read_source.rs"]
mod read_source;
use read_source::PropertyReadSource;
#[path = "properties/axes_read.rs"]
mod axes_read;
#[path = "properties/axes_stored.rs"]
pub(crate) mod axes_stored;
#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
#[path = "properties/axes_wait_condition.rs"]
pub(crate) mod axes_wait_condition;
#[path = "properties/app_axes_plan.rs"]
mod app_axes_plan;
pub(crate) use app_axes_plan::{prepare_app_axes, AppAxesEdits};
#[path = "properties/figure_plan.rs"]
mod figure_plan;
#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
pub(crate) use figure_plan::figure_wait_condition;
pub(crate) use figure_plan::prepare_app_figure;
#[path = "properties/figure_read.rs"]
mod figure_read;
#[path = "properties/inspector.rs"]
mod inspector;
pub use inspector::{
    FigureInspectorEdit, FigureInspectorSnapshot, GraphicsInspectorValue, SelectedFigureInspection,
    SelectedFigureInspector, SelectedGraphicsInspection, SelectedGraphicsInspector,
};
#[path = "properties/receiver.rs"]
mod receiver;
#[path = "properties/set_target.rs"]
mod set_target;
pub(crate) use receiver::select as select_graphics_property;
pub(crate) use receiver::{get_receiver_properties, set_receiver_properties_with_runtime};
use set_target::PropertySetHandle;
pub(crate) use set_target::PropertySetOutcome;
#[path = "properties/set_preflight.rs"]
mod set_preflight;
use set_preflight::{
    prepare_line3_data_updates, prepare_line_data_updates, prepare_scatter_data_updates,
    Line3DataUpdates, LineDataUpdates, ScatterDataUpdates,
};

use super::point::{marker_area_points2_to_diameter_px, marker_diameter_px_to_area_points2};
use super::state::{
    axes_handle_exists, axes_metadata_snapshot, decode_axes_handle, figure_handle_exists,
    legend_entries_snapshot, present_figure_update, root_default_properties, root_default_property,
    root_show_hidden_handles, root_units, set_root_default_property, set_root_show_hidden_handles,
    set_root_units, FigureHandle, PlotObjectKind, RootPropertyValue,
};
use super::style::{
    color_from_name_or_token, parse_color_value, parse_handle_visibility, value_as_bool,
    value_as_f64, value_as_string, LineStyleParseOptions,
};
use super::{plotting_error, plotting_error_with_source};
use crate::builtins::common::tensor;
use crate::builtins::plotting::axis_scale::scale_mode_from_value;
use crate::builtins::plotting::histogram2;
use crate::builtins::plotting::op_common::limits::limit_value;
use crate::builtins::plotting::op_common::value_as_text_string;
use crate::builtins::stats::summary::binscatter;
use crate::object::handle_validity::graphics_handle_lease;
use crate::BuiltinResult;

const MAX_AXES_FONT_SIZE_POINTS: f64 = 512.0;
#[path = "properties/colorbar.rs"]
mod colorbar;

#[derive(Clone, Debug)]
pub enum PlotHandle {
    Root,
    Figure(FigureHandle),
    Axes(FigureHandle, usize),
    Ruler(FigureHandle, usize, PlotObjectKind),
    Text(FigureHandle, usize, PlotObjectKind),
    Legend(FigureHandle, usize),
    PlotChild(f64, Box<super::state::PlotChildHandleState>),
}

pub fn resolve_plot_handle(value: &Value, builtin: &'static str) -> BuiltinResult<PlotHandle> {
    if let Value::HandleObject(handle) = value {
        if let Some(receiver) = graphics_handle_lease(handle) {
            if !crate::is_handle_valid(handle) || !super::state::graphics_receiver_valid(&receiver)
            {
                return Err(crate::build_runtime_error("graphics object is retired")
                    .with_builtin(builtin)
                    .with_identifier("RunMat:graphics:ReceiverRetired")
                    .build());
            }
            // An exact lease cannot be erased to a numeric PlotHandle: another
            // session could close and reuse that number before the property
            // owner reacquires the registry. Until a lease-bearing operation
            // is admitted, reject this object without touching the new owner.
            return Err(crate::build_runtime_error(
                "graphics object property access requires a lease-bearing operation",
            )
            .with_builtin(builtin)
            .with_identifier("RunMat:graphics:ReceiverPropertyUnavailable")
            .build());
        }
    }
    let scalar = handle_scalar(value, builtin)?;
    if scalar == 0.0 {
        return Ok(PlotHandle::Root);
    }
    if !scalar.is_finite() || scalar < 0.0 {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported or invalid plotting handle"),
        ));
    }
    if super::state::is_decoration_alias(scalar) {
        if super::state::live_decoration_receiver(scalar).is_some() {
            if let Ok(state) = super::state::plot_child_handle_snapshot(scalar) {
                return Ok(PlotHandle::PlotChild(scalar, Box::new(state)));
            }
        }
        return Err(crate::build_runtime_error("graphics object is retired")
            .with_builtin(builtin)
            .with_identifier("RunMat:graphics:ReceiverRetired")
            .build());
    }
    if let Ok(state) = super::state::plot_child_handle_snapshot(scalar) {
        return Ok(PlotHandle::PlotChild(scalar.round(), Box::new(state)));
    }
    if let Ok((handle, axes_index)) = decode_axes_handle(scalar) {
        if axes_handle_exists(handle, axes_index) {
            return Ok(PlotHandle::Axes(handle, axes_index));
        }
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid axes handle"),
        ));
    }
    if scalar.round() <= f64::from(u32::MAX) {
        let figure = FigureHandle::from(scalar.round() as u32);
        if figure_handle_exists(figure) {
            return Ok(PlotHandle::Figure(figure));
        }
    }
    Err(plotting_error(
        builtin,
        format!("{builtin}: unsupported or invalid plotting handle"),
    ))
}

pub fn get_properties(
    handle: PlotHandle,
    property: Option<&str>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    match handle {
        PlotHandle::Root => get_root_property(property, builtin),
        PlotHandle::Axes(handle, axes_index) => {
            get_axes_property(handle, axes_index, property, builtin)
        }
        PlotHandle::Ruler(handle, axes_index, kind) => {
            get_ruler_property(handle, axes_index, kind, property, builtin)
        }
        PlotHandle::Text(handle, axes_index, kind) => {
            get_text_property(handle, axes_index, kind, property, builtin)
        }
        PlotHandle::Legend(handle, axes_index) => {
            get_legend_property(handle, axes_index, property, builtin)
        }
        PlotHandle::Figure(handle) => get_figure_property(handle, property, builtin),
        PlotHandle::PlotChild(id, state) => {
            if let super::state::PlotChildHandleState::Decoration(decoration) = state.as_ref() {
                let selection = receiver::select(&Value::Num(id), builtin)?
                    .ok_or_else(|| receiver::property_unavailable(builtin))?;
                return get_decoration_property(&selection, decoration, property, builtin);
            }
            get_plot_child_property(
                &state,
                property,
                builtin,
                PropertyReadSource::CompatibilityAlias,
            )
        }
    }
}

pub fn set_properties(
    handle: PlotHandle,
    args: &[Value],
    builtin: &'static str,
) -> BuiltinResult<()> {
    set_properties_with_runtime(
        None,
        handle,
        crate::call::FunctionArgumentView::from_slice(args),
        builtin,
    )
}

pub(crate) fn set_properties_with_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    handle: PlotHandle,
    args: crate::call::FunctionArgumentView<'_>,
    builtin: &'static str,
) -> BuiltinResult<()> {
    set_properties_with_authority(
        &super::state::PropertyMutationTarget::alias().with_runtime(runtime),
        handle,
        args,
        builtin,
        runtime,
    )
}

/// Direct callers have no session presenter. Keep the original selection
/// through mutation, then present the snapshot to the standalone backend.
pub(crate) fn set_standalone_figure_properties(
    selection: super::state::GraphicsPropertySelection,
    args: crate::call::FunctionArgumentView<'_>,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let handle = selection.figure_handle();
    let authority = super::state::PropertyMutationTarget::selected(selection);
    match figure_plan::PreparedFigureProperties::new(handle, args, builtin)?
        .apply(&authority, handle, builtin)?
    {
        PropertySetOutcome::Complete => Ok(()),
        PropertySetOutcome::Presentation(set_target::PropertyPresentation::Selected {
            selection,
            figure,
        }) => present_figure_update(builtin, selection.figure_handle(), figure.as_ref().clone())
            .map(|_| ()),
        _ => Err(receiver::property_unavailable(builtin)),
    }
}

pub(crate) fn set_properties_with_authority(
    authority: &super::state::PropertyMutationTarget,
    handle: PlotHandle,
    args: crate::call::FunctionArgumentView<'_>,
    builtin: &'static str,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<()> {
    set_properties_for_target(authority, (&handle).into(), args, builtin, runtime)?
        .complete_compatibility(builtin)
}

fn set_properties_for_target(
    authority: &super::state::PropertyMutationTarget,

    handle: PropertySetHandle<'_>,
    args: crate::call::FunctionArgumentView<'_>,
    builtin: &'static str,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<PropertySetOutcome> {
    if args.is_empty() || !args.len().is_multiple_of(2) {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: property/value arguments must come in pairs"),
        ));
    }
    match handle {
        PropertySetHandle::Root => {
            for pair in args.chunks_exact(2) {
                let raw_key = property_name_text(&pair[0], builtin)?;
                let key = canonical_property_name(raw_key.trim()).into_owned();
                apply_root_property(authority, &key, raw_key.trim(), &pair[1], builtin)?;
            }
            Ok(PropertySetOutcome::Complete)
        }
        PropertySetHandle::Figure(handle) => {
            figure_plan::PreparedFigureProperties::new(handle, args, builtin)?
                .apply(authority, handle, builtin)
        }
        PropertySetHandle::Axes(handle, axes_index) => {
            for pair in args.chunks_exact(2) {
                let key = property_name(&pair[0], builtin)?;
                apply_axes_property_with_runtime(
                    authority, handle, axes_index, &key, &pair[1], builtin, runtime,
                )?;
            }
            Ok(PropertySetOutcome::Complete)
        }
        PropertySetHandle::Ruler(handle, axes_index, kind) => {
            for pair in args.chunks_exact(2) {
                let key = property_name(&pair[0], builtin)?;
                apply_ruler_property(authority, handle, axes_index, kind, &key, &pair[1], builtin)?;
            }
            Ok(PropertySetOutcome::Complete)
        }
        PropertySetHandle::Text(handle, axes_index, kind) => {
            let mut text: Option<String> = None;
            let mut style = if matches!(kind, PlotObjectKind::SuperTitle) {
                authority
                    .figure_snapshot(handle)
                    .map_err(|err| map_figure_error(builtin, err))?
                    .sg_title_style
                    .clone()
            } else {
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?
                    .text_style_for(kind)
            };
            for pair in args.chunks_exact(2) {
                let key = property_name(&pair[0], builtin)?;
                apply_text_property(&mut text, &mut style, &key, &pair[1], builtin)?;
            }
            if matches!(kind, PlotObjectKind::SuperTitle) {
                super::state::set_sg_title_properties_for_figure_for_property(
                    authority,
                    handle,
                    text,
                    Some(style),
                )
                .map_err(|err| map_figure_error(builtin, err))?;
            } else {
                super::state::set_text_properties_for_axes_for_property(
                    authority,
                    handle,
                    axes_index,
                    kind,
                    text,
                    Some(style),
                )
                .map_err(|err| map_figure_error(builtin, err))?;
            }
            Ok(PropertySetOutcome::Complete)
        }
        PropertySetHandle::Legend(handle, axes_index) => {
            let snapshot =
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?;
            let mut style = snapshot.legend_style;
            let mut labels: Option<Vec<String>> = None;
            for pair in args.chunks_exact(2) {
                let key = property_name(&pair[0], builtin)?;
                apply_legend_property(&mut style, &mut labels, &key, &pair[1], builtin)?;
            }
            super::state::set_legend_for_axes_for_property(
                authority,
                handle,
                axes_index,
                super::state::LegendEdit::Update,
                labels.as_deref(),
                Some(style),
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(PropertySetOutcome::Complete)
        }
        PropertySetHandle::PlotChild(handle, state) => {
            if let super::state::PlotChildHandleState::Decoration(decoration) = state {
                let selection = receiver::select(&Value::Num(handle), builtin)?
                    .ok_or_else(|| receiver::property_unavailable(builtin))?;
                let authority = authority.selecting(selection);
                return set_properties_for_target(
                    &authority,
                    decoration_target(decoration),
                    args,
                    builtin,
                    runtime,
                );
            }
            apply_plot_child_properties(authority, handle, state, args, builtin)
                .map(|_| PropertySetOutcome::Complete)
        }
    }
}

fn decoration_target(decoration: &super::state::PlotDecoration) -> PropertySetHandle<'static> {
    let (figure, axes, kind) = (decoration.figure, decoration.axes, decoration.kind);
    match kind {
        PlotObjectKind::Legend => PropertySetHandle::Legend(figure, axes),
        PlotObjectKind::XAxis | PlotObjectKind::YAxis => {
            PropertySetHandle::Ruler(figure, axes, kind)
        }
        _ => PropertySetHandle::Text(figure, axes, kind),
    }
}

fn selected_decoration_source(
    value: &Value,
    kind: PlotObjectKind,
    builtin: &'static str,
) -> BuiltinResult<super::state::GraphicsPropertySnapshot> {
    let invalid = || {
        plotting_error(
            builtin,
            format!(
                "{builtin}: expected a matching text handle for `{}`",
                key_name(kind),
            ),
        )
    };
    let selection = receiver::select(value, builtin)?.ok_or_else(invalid)?;
    let source = selection
        .child_snapshot()
        .map_err(|err| map_figure_error(builtin, err))?;
    if !matches!(source.child.as_ref(), super::state::PlotChildHandleState::Decoration(dec) if dec.kind == kind)
    {
        return Err(invalid());
    }
    Ok(source)
}

fn get_decoration_property(
    selection: &super::state::GraphicsPropertySelection,
    decoration: &super::state::PlotDecoration,
    property: Option<&str>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    let snapshot = selection
        .child_snapshot()
        .map_err(|err| map_figure_error(builtin, err))?;
    let (figure, axes, kind) = (decoration.figure, decoration.axes, decoration.kind);
    let result = match kind {
        PlotObjectKind::Legend => {
            get_legend_property_from(figure, axes, property, builtin, Some(&snapshot.figure))
        }
        PlotObjectKind::XAxis | PlotObjectKind::YAxis => get_ruler_property_from(
            figure,
            axes,
            kind,
            property,
            builtin,
            Some(&snapshot.figure),
        ),
        _ => get_text_property_from(
            figure,
            axes,
            kind,
            property,
            builtin,
            Some(&snapshot.figure),
        ),
    }?;
    selection
        .ensure_current()
        .map_err(|err| map_figure_error(builtin, err))?;
    Ok(result)
}

pub fn parse_text_style_pairs(
    builtin: &'static str,
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<TextStyle> {
    if args.is_empty() {
        return Ok(TextStyle::default());
    }
    if !args.len().is_multiple_of(2) {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: property/value arguments must come in pairs"),
        ));
    }
    let mut style = TextStyle::default();
    let mut text = None;
    for pair in args.chunks_exact(2) {
        let key = property_name(&pair[0], builtin)?;
        if builtin == "text" && key == "rotation" {
            style.rotation = Some(finite_angle_from_value(&pair[1], builtin, "Rotation")?);
        } else {
            apply_text_property(&mut text, &mut style, &key, &pair[1], builtin)?;
        }
    }
    Ok(style)
}

pub fn validate_heatmap_property_pairs(
    args: &[Value],
    x_label_len: usize,
    y_label_len: usize,
    builtin: &'static str,
) -> BuiltinResult<()> {
    if args.is_empty() {
        return Ok(());
    }
    if !args.len().is_multiple_of(2) {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: property/value arguments must come in pairs"),
        ));
    }
    for pair in args.chunks_exact(2) {
        let key = property_name(&pair[0], builtin)?;
        match key.as_str() {
            "title" => validate_axes_text_alias(PlotObjectKind::Title, &pair[1], builtin)?,
            "subtitle" => validate_axes_text_alias(PlotObjectKind::Subtitle, &pair[1], builtin)?,
            "xlabel" => validate_axes_text_alias(PlotObjectKind::XLabel, &pair[1], builtin)?,
            "ylabel" => validate_axes_text_alias(PlotObjectKind::YLabel, &pair[1], builtin)?,
            "colorbar" | "colorbarvisible" => {
                heatmap_on_off_value(&pair[1]).ok_or_else(|| {
                    plotting_error(
                        builtin,
                        format!("{builtin}: ColorbarVisible must be 'on', 'off', 0, or 1"),
                    )
                })?;
            }
            "gridvisible" => {
                heatmap_on_off_value(&pair[1]).ok_or_else(|| {
                    plotting_error(
                        builtin,
                        format!("{builtin}: GridVisible must be 'on', 'off', 0, or 1"),
                    )
                })?;
            }
            "fontsize" => {
                let font_size = heatmap_numeric_scalar_f64(&pair[1]).ok_or_else(|| {
                    plotting_error(
                        builtin,
                        format!("{builtin}: FontSize must be a numeric scalar"),
                    )
                })?;
                if !font_size.is_finite()
                    || font_size <= 0.0
                    || font_size > MAX_AXES_FONT_SIZE_POINTS
                {
                    return Err(plotting_error(
                        builtin,
                        format!(
                            "{builtin}: FontSize must be a positive finite value no larger than {MAX_AXES_FONT_SIZE_POINTS}"
                        ),
                    ));
                }
            }
            "colorlimits" => {
                if !heatmap_exact_integer_limits_are_ordered(&pair[1]) {
                    crate::builtins::plotting::op_common::limits::limits_from_value(
                        &pair[1], builtin,
                    )?;
                }
            }
            "colormap" => {
                let name = value_as_string(&pair[1])
                    .map_err(|source| {
                        crate::builtins::plotting::plotting_error_with_source(
                            builtin,
                            source.to_string(),
                            source,
                        )
                    })?
                    .ok_or_else(|| {
                        plotting_error(builtin, format!("{builtin}: Colormap must be a string"))
                    })?;
                parse_colormap_name(&name, builtin)?;
            }
            "xdisplaylabels" => {
                let labels = label_strings_from_value(&pair[1], builtin, "labels")?;
                if labels.len() != x_label_len {
                    return Err(plotting_error(
                        builtin,
                        format!("{builtin}: XDisplayLabels length must match heatmap columns"),
                    ));
                }
            }
            "ydisplaylabels" => {
                let labels = label_strings_from_value(&pair[1], builtin, "labels")?;
                if labels.len() != y_label_len {
                    return Err(plotting_error(
                        builtin,
                        format!("{builtin}: YDisplayLabels length must match heatmap rows"),
                    ));
                }
            }
            other => {
                return Err(plotting_error(
                    builtin,
                    format!("{builtin}: unsupported heatmap property `{other}`"),
                ));
            }
        }
    }
    Ok(())
}

fn heatmap_exact_integer_limits_are_ordered(value: &Value) -> bool {
    let Ok(tensor) = Tensor::try_from(value) else {
        return false;
    };
    if tensor.len() != 2 {
        return false;
    }
    let Some(lower) = tensor.numeric_value_at(0) else {
        return false;
    };
    let Some(upper) = tensor.numeric_value_at(1) else {
        return false;
    };
    match (lower, upper) {
        (NumericScalar::I8(lower), NumericScalar::I8(upper)) => lower < upper,
        (NumericScalar::I16(lower), NumericScalar::I16(upper)) => lower < upper,
        (NumericScalar::I32(lower), NumericScalar::I32(upper)) => lower < upper,
        (NumericScalar::I64(lower), NumericScalar::I64(upper)) => lower < upper,
        (NumericScalar::U8(lower), NumericScalar::U8(upper)) => lower < upper,
        (NumericScalar::U16(lower), NumericScalar::U16(upper)) => lower < upper,
        (NumericScalar::U32(lower), NumericScalar::U32(upper)) => lower < upper,
        (NumericScalar::U64(lower), NumericScalar::U64(upper)) => lower < upper,
        _ => false,
    }
}

pub fn split_legend_style_pairs<'a>(
    builtin: &'static str,
    args: crate::call::FunctionArgumentView<'a>,
) -> BuiltinResult<(crate::call::FunctionArgumentView<'a>, LegendStyle)> {
    let mut style = LegendStyle::default();
    let mut labels = None;
    let mut split = args.len();
    while split >= 2 {
        let key_idx = split - 2;
        let Ok(key) = property_name(&args[key_idx], builtin) else {
            break;
        };
        if !matches!(
            key.as_str(),
            "location"
                | "fontsize"
                | "fontweight"
                | "fontangle"
                | "interpreter"
                | "textcolor"
                | "color"
                | "visible"
                | "string"
                | "box"
                | "orientation"
        ) {
            break;
        }
        apply_legend_property(&mut style, &mut labels, &key, &args[key_idx + 1], builtin)?;
        split -= 2;
    }
    Ok((args.range(..split)?, style))
}

pub fn map_figure_error(
    builtin: &'static str,
    err: impl crate::runtime_error::RuntimeErrorSourceBound,
) -> crate::RuntimeError {
    let message = format!("{builtin}: {err}");
    plotting_error_with_source(builtin, message, err)
}

fn get_figure_property(
    handle: FigureHandle,
    property: Option<&str>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    figure_read::get_compatibility(handle, property, builtin)
}

fn get_root_property(property: Option<&str>, builtin: &'static str) -> BuiltinResult<Value> {
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = runmat_value::UnboundedStructValueBuilder::new();
            st.insert("Handle", Value::Num(0.0));
            st.insert("Type", Value::String("root".into()));
            st.insert("CurrentFigure", root_figures(true, builtin)?);
            st.insert("Children", root_figures(false, builtin)?);
            st.insert("Parent", empty_handle_value());
            st.insert("ScreenSize", root_screen_size_value());
            st.insert("MonitorPositions", root_screen_size_value());
            st.insert("Units", Value::string(root_units()));
            st.insert(
                "ShowHiddenHandles",
                Value::String(on_off(root_show_hidden_handles()).into()),
            );
            for (name, value) in root_default_properties() {
                st.insert(name, root_property_value_to_value(value));
            }
            Ok(Value::Struct(st.finish()))
        }
        Some("handle") => Ok(Value::Num(0.0)),
        Some("type") => Ok(Value::String("root".into())),
        Some("currentfigure") => root_figures(true, builtin),
        Some("children") => root_figures(false, builtin),
        Some("parent") => Ok(empty_handle_value()),
        Some("screensize") => Ok(root_screen_size_value()),
        Some("monitorpositions") => Ok(root_screen_size_value()),
        Some("units") => Ok(Value::string(root_units())),
        Some("showhiddenhandles") => Ok(Value::String(on_off(root_show_hidden_handles()).into())),
        Some(default) if is_root_default_property(default) => Ok(root_default_property(default)
            .map(root_property_value_to_value)
            .unwrap_or_else(|| Value::string(String::new()))),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported root property `{other}`"),
        )),
    }
}

fn apply_root_property(
    authority: &super::state::PropertyMutationTarget,

    key: &str,
    display_key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    match key {
        "currentfigure" => {
            if let Some(selection) = receiver::select(value, builtin)? {
                if !matches!(
                    selection.receiver().kind(),
                    runmat_value::GraphicsReceiverKind::Figure { .. }
                ) {
                    return Err(plotting_error(
                        builtin,
                        format!("{builtin}: CurrentFigure must be a figure handle"),
                    ));
                }
                let handle = selection.figure_handle();
                return super::state::select_current_figure_if_exists_for_property(
                    &authority.selecting(selection),
                    handle,
                )
                .map_err(|err| map_figure_error(builtin, err));
            }
            let resolved = resolve_plot_handle(value, builtin)?;
            let PlotHandle::Figure(handle) = resolved else {
                return Err(plotting_error(
                    builtin,
                    format!("{builtin}: CurrentFigure must be a figure handle"),
                ));
            };
            super::state::select_current_figure_if_exists_for_property(authority, handle)
                .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "units" => {
            let units = value_as_text_string(value)
                .map_err(|source| {
                    crate::builtins::plotting::plotting_error_with_source(
                        builtin,
                        source.to_string(),
                        source,
                    )
                })?
                .ok_or_else(|| plotting_error(builtin, format!("{builtin}: Units must be text")))?
                .trim()
                .to_ascii_lowercase();
            if !matches!(
                units.as_str(),
                "pixels" | "normalized" | "inches" | "centimeters" | "points" | "characters"
            ) {
                return Err(plotting_error(
                    builtin,
                    format!("{builtin}: unsupported root Units `{units}`"),
                ));
            }
            set_root_units(units);
            Ok(())
        }
        "showhiddenhandles" => {
            let enabled = value_as_bool(value).ok_or_else(|| {
                plotting_error(
                    builtin,
                    format!("{builtin}: ShowHiddenHandles must be 'on' or 'off'"),
                )
            })?;
            set_root_show_hidden_handles(enabled);
            Ok(())
        }
        "handle" | "type" | "children" | "parent" | "screensize" | "monitorpositions" => {
            Err(plotting_error(
                builtin,
                format!("{builtin}: root property `{key}` is read-only"),
            ))
        }
        default if is_root_default_property(default) => {
            let stored = root_property_value_from_value(value, builtin)?;
            set_root_default_property(default.to_string(), display_key.to_string(), stored);
            Ok(())
        }
        other => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported root property `{other}`"),
        )),
    }
}

fn root_figures(current_only: bool, builtin: &'static str) -> BuiltinResult<Value> {
    let receivers = super::state::root_figure_receivers(current_only, builtin)?;
    if receivers.is_empty() {
        return Ok(empty_handle_value());
    }
    super::state::figure_objects(
        receivers,
        true,
        crate::context::legacy::active().as_ref(),
        builtin,
    )
}

fn root_screen_size_value() -> Value {
    let [width, height] = super::state::screen_size_pixels();
    tensor_from_vec(vec![1.0, 1.0, width, height])
}

fn empty_handle_value() -> Value {
    Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).expect("empty tensor shape is valid"))
}

fn on_off(value: bool) -> &'static str {
    if value {
        "on"
    } else {
        "off"
    }
}

fn is_root_default_property(name: &str) -> bool {
    name.starts_with("default") && name.len() > "default".len()
}

fn root_property_value_from_value(
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<RootPropertyValue> {
    match value {
        Value::Bool(value) => Ok(RootPropertyValue::Bool(*value)),
        Value::Num(value) => Ok(RootPropertyValue::Num(*value)),
        Value::Int(value) => Ok(RootPropertyValue::Num(value.to_f64())),
        Value::String(runmat_value::StringElement::Text(value)) => {
            Ok(RootPropertyValue::String(value.as_str().to_owned()))
        }
        Value::CharArray(value) => Ok(RootPropertyValue::String(
            runmat_value::decode_utf16_code_units(value.data()).map_err(|source| {
                crate::builtins::plotting::plotting_error_with_source(
                    builtin,
                    source.to_string(),
                    source,
                )
            })?,
        )),
        Value::Tensor(value) => Ok(RootPropertyValue::Tensor(value.clone())),
        Value::StringArray(value) => Ok(RootPropertyValue::StringArray(value.clone())),
        _ => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported root default property value"),
        )),
    }
}

fn root_property_value_to_value(value: RootPropertyValue) -> Value {
    match value {
        RootPropertyValue::Bool(value) => Value::Bool(value),
        RootPropertyValue::Num(value) => Value::Num(value),
        RootPropertyValue::String(value) => Value::string(value),
        RootPropertyValue::Tensor(value) => Value::Tensor(value),
        RootPropertyValue::StringArray(value) => Value::StringArray(value),
    }
}

fn get_axes_property(
    handle: FigureHandle,
    axes_index: usize,
    property: Option<&str>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    axes_read::get_compatibility(handle, axes_index, property, builtin)
}

fn get_text_property(
    handle: FigureHandle,
    axes_index: usize,
    kind: PlotObjectKind,
    property: Option<&str>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    get_text_property_from(handle, axes_index, kind, property, builtin, None)
}

fn get_text_property_from(
    handle: FigureHandle,
    axes_index: usize,
    kind: PlotObjectKind,
    property: Option<&str>,
    builtin: &'static str,
    source: Option<&runmat_plot::plots::Figure>,
) -> BuiltinResult<Value> {
    let (text, style) = match kind {
        PlotObjectKind::SuperTitle => {
            if let Some(figure) = source {
                (figure.sg_title.clone(), figure.sg_title_style.clone())
            } else {
                let figure = super::state::clone_figure(handle)
                    .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid figure")))?;
                (figure.sg_title, figure.sg_title_style)
            }
        }
        PlotObjectKind::Title
        | PlotObjectKind::Subtitle
        | PlotObjectKind::XLabel
        | PlotObjectKind::YLabel
        | PlotObjectKind::ZLabel => {
            let meta = decoration_axes_metadata(source, handle, axes_index, builtin)?;
            match kind {
                PlotObjectKind::Title => (meta.title, meta.title_style),
                PlotObjectKind::Subtitle => (meta.subtitle, meta.subtitle_style),
                PlotObjectKind::XLabel => (meta.x_label, meta.x_label_style),
                PlotObjectKind::YLabel => (meta.y_label, meta.y_label_style),
                PlotObjectKind::ZLabel => (meta.z_label, meta.z_label_style),
                PlotObjectKind::Legend
                | PlotObjectKind::SuperTitle
                | PlotObjectKind::XAxis
                | PlotObjectKind::YAxis => unreachable!(),
            }
        }
        PlotObjectKind::Legend | PlotObjectKind::XAxis | PlotObjectKind::YAxis => unreachable!(),
    };
    let parent = if matches!(kind, PlotObjectKind::SuperTitle) {
        Value::Num(handle.as_u32() as f64)
    } else {
        Value::Num(super::state::encode_axes_handle(handle, axes_index))
    };
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = runmat_value::UnboundedStructValueBuilder::new();
            st.insert("Type", Value::String("text".into()));
            st.insert("Parent", parent.clone());
            st.insert("Children", handles_value(Vec::new()));
            st.insert("String", text_value(text));
            st.insert("Visible", Value::Bool(style.visible));
            if let Some(size) = style.font_size {
                st.insert("FontSize", Value::Num(size as f64));
            }
            if let Some(weight) = style.font_weight {
                st.insert("FontWeight", Value::string(weight));
            }
            if let Some(angle) = style.font_angle {
                st.insert("FontAngle", Value::string(angle));
            }
            if let Some(interpreter) = style.interpreter {
                st.insert("Interpreter", Value::string(interpreter));
            }
            if let Some(color) = style.color {
                st.insert("Color", rgb_triplet_value(color));
            }
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("text".into())),
        Some("parent") => Ok(parent),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("string") => Ok(text_value(text)),
        Some("visible") => Ok(Value::Bool(style.visible)),
        Some("fontsize") => Ok(style
            .font_size
            .map(|v| Value::Num(v as f64))
            .unwrap_or(Value::Num(f64::NAN))),
        Some("fontweight") => Ok(style
            .font_weight
            .map(Value::string)
            .unwrap_or_else(|| Value::string(String::new()))),
        Some("fontangle") => Ok(style
            .font_angle
            .map(Value::string)
            .unwrap_or_else(|| Value::string(String::new()))),
        Some("interpreter") => Ok(style
            .interpreter
            .map(Value::string)
            .unwrap_or_else(|| Value::string(String::new()))),
        Some("color") => Ok(style
            .color
            .map(|c| rgb_triplet_value(c))
            .unwrap_or_else(|| Value::string(String::new()))),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported text property `{other}`"),
        )),
    }
}

fn get_ruler_property(
    handle: FigureHandle,
    axes_index: usize,
    kind: PlotObjectKind,
    property: Option<&str>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    get_ruler_property_from(handle, axes_index, kind, property, builtin, None)
}

fn get_ruler_property_from(
    handle: FigureHandle,
    axes_index: usize,
    kind: PlotObjectKind,
    property: Option<&str>,
    builtin: &'static str,
    source: Option<&runmat_plot::plots::Figure>,
) -> BuiltinResult<Value> {
    let meta = decoration_axes_metadata(source, handle, axes_index, builtin)?;
    let (axis_name, format, rotation) = match kind {
        PlotObjectKind::XAxis => (
            "x",
            meta.x_tick_format.as_deref(),
            meta.x_tick_label_rotation,
        ),
        PlotObjectKind::YAxis => (
            "y",
            meta.y_tick_format.as_deref(),
            meta.y_tick_label_rotation,
        ),
        _ => {
            return Err(plotting_error(
                builtin,
                format!("{builtin}: invalid ruler handle"),
            ))
        }
    };
    let parent = Value::Num(super::state::encode_axes_handle(handle, axes_index));
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = runmat_value::UnboundedStructValueBuilder::new();
            st.insert("Type", Value::String("numericruler".into()));
            st.insert("Parent", parent);
            st.insert("Children", handles_value(Vec::new()));
            st.insert("Axis", Value::String(axis_name.into()));
            st.insert(
                "TickLabelFormat",
                Value::string(tick_format_or_default(format)),
            );
            st.insert("TickLabelRotation", Value::Num(rotation.unwrap_or(0.0)));
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("numericruler".into())),
        Some("parent") => Ok(parent),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("axis") => Ok(Value::String(axis_name.into())),
        Some("ticklabelformat") => Ok(Value::string(tick_format_or_default(format))),
        Some("ticklabelrotation") => Ok(Value::Num(rotation.unwrap_or(0.0))),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported ruler property `{other}`"),
        )),
    }
}

fn get_legend_property(
    handle: FigureHandle,
    axes_index: usize,
    property: Option<&str>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    get_legend_property_from(handle, axes_index, property, builtin, None)
}

fn decoration_axes_metadata(
    source: Option<&runmat_plot::plots::Figure>,
    handle: FigureHandle,
    axes_index: usize,
    builtin: &'static str,
) -> BuiltinResult<runmat_plot::plots::AxesMetadata> {
    if let Some(figure) = source {
        return super::state::axes_metadata_for_read(figure, axes_index).ok_or_else(|| {
            map_figure_error(builtin, super::state::FigureError::InvalidAxesHandle)
        });
    }
    axes_metadata_snapshot(handle, axes_index).map_err(|err| map_figure_error(builtin, err))
}

fn get_legend_property_from(
    handle: FigureHandle,
    axes_index: usize,
    property: Option<&str>,
    builtin: &'static str,
    source: Option<&runmat_plot::plots::Figure>,
) -> BuiltinResult<Value> {
    let meta = decoration_axes_metadata(source, handle, axes_index, builtin)?;
    let entries = if let Some(figure) = source {
        figure.legend_entries_for_axes(axes_index)
    } else {
        legend_entries_snapshot(handle, axes_index).map_err(|err| map_figure_error(builtin, err))?
    };
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = runmat_value::UnboundedStructValueBuilder::new();
            st.insert("Type", Value::String("legend".into()));
            st.insert(
                "Parent",
                Value::Num(super::state::encode_axes_handle(handle, axes_index)),
            );
            st.insert("Children", handles_value(Vec::new()));
            st.insert(
                "Visible",
                Value::Bool(meta.legend_enabled && meta.legend_style.visible),
            );
            st.insert(
                "String",
                legend_labels_value(entries.iter().map(|e| e.label.clone()).collect()),
            );
            if let Some(location) = meta.legend_style.location {
                st.insert("Location", Value::string(location));
            }
            if let Some(size) = meta.legend_style.font_size {
                st.insert("FontSize", Value::Num(size as f64));
            }
            if let Some(weight) = meta.legend_style.font_weight {
                st.insert("FontWeight", Value::string(weight));
            }
            if let Some(angle) = meta.legend_style.font_angle {
                st.insert("FontAngle", Value::string(angle));
            }
            if let Some(interpreter) = meta.legend_style.interpreter {
                st.insert("Interpreter", Value::string(interpreter));
            }
            if let Some(box_visible) = meta.legend_style.box_visible {
                st.insert("Box", Value::Bool(box_visible));
            }
            if let Some(orientation) = meta.legend_style.orientation {
                st.insert("Orientation", Value::string(orientation));
            }
            if let Some(color) = meta.legend_style.text_color {
                st.insert("TextColor", rgb_triplet_value(color));
            }
            Ok(Value::Struct(st.finish()))
        }
        Some("visible") => Ok(Value::Bool(
            meta.legend_enabled && meta.legend_style.visible,
        )),
        Some("type") => Ok(Value::String("legend".into())),
        Some("parent") => Ok(Value::Num(super::state::encode_axes_handle(
            handle, axes_index,
        ))),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("string") => Ok(legend_labels_value(
            entries.into_iter().map(|e| e.label).collect(),
        )),
        Some("location") => Ok(meta
            .legend_style
            .location
            .map(Value::string)
            .unwrap_or_else(|| Value::string(String::new()))),
        Some("fontsize") => Ok(meta
            .legend_style
            .font_size
            .map(|v| Value::Num(v as f64))
            .unwrap_or(Value::Num(f64::NAN))),
        Some("fontweight") => Ok(meta
            .legend_style
            .font_weight
            .map(Value::string)
            .unwrap_or_else(|| Value::string(String::new()))),
        Some("fontangle") => Ok(meta
            .legend_style
            .font_angle
            .map(Value::string)
            .unwrap_or_else(|| Value::string(String::new()))),
        Some("interpreter") => Ok(meta
            .legend_style
            .interpreter
            .map(Value::string)
            .unwrap_or_else(|| Value::string(String::new()))),
        Some("box") => Ok(meta
            .legend_style
            .box_visible
            .map(Value::Bool)
            .unwrap_or(Value::Bool(true))),
        Some("orientation") => Ok(meta
            .legend_style
            .orientation
            .map(Value::string)
            .unwrap_or_else(|| Value::string(String::new()))),
        Some("textcolor") | Some("color") => Ok(meta
            .legend_style
            .text_color
            .map(|c| rgb_triplet_value(c))
            .unwrap_or_else(|| Value::string(String::new()))),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported legend property `{other}`"),
        )),
    }
}

fn property_name(value: &Value, builtin: &'static str) -> BuiltinResult<String> {
    property_name_text(value, builtin).map(|s| canonical_property_name(s.trim()).into_owned())
}

pub(crate) fn is_heatmap_property_name(value: &Value) -> bool {
    [
        "title",
        "subtitle",
        "xlabel",
        "ylabel",
        "colorbar",
        "colorbarvisible",
        "gridvisible",
        "fontsize",
        "colorlimits",
        "colormap",
        "xdisplaylabels",
        "ydisplaylabels",
    ]
    .into_iter()
    .any(|key| crate::builtins::plotting::style::value_text_equals_ascii(value, key, true))
}

pub(crate) fn set_get_members(value: &Value, writing: bool) -> BuiltinResult<Option<Vec<String>>> {
    let Value::HandleObject(handle) = value else {
        return Ok(None);
    };
    let base = runmat_types::standard::MIXIN_SET_GET.owned();
    let supported =
        if let Some(facts) = crate::object::protocol::selected_graph_receiver_facts(value)? {
            facts.ancestry().iter().any(|parent| parent == &base)
        } else {
            crate::class_registry::is_class_or_subclass(&handle.class_name, &base)
        };
    if !supported {
        return Ok(None);
    }
    crate::builtins::introspection::superclasses::visible_members(
        value,
        &runmat_builtins::PROPERTIES_CATALOG_ENTRY,
        writing,
    )
    .map(Some)
}

pub(crate) fn set_get_name(
    names: &[String],
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<String> {
    let text = property_name_text(value, builtin)?;
    if let Some(name) = names.iter().find(|name| **name == text) {
        return Ok(name.clone());
    }
    let prefix = text.to_lowercase();
    if !prefix.is_empty() {
        for exact in [true, false] {
            let mut matches = names.iter().filter(|name| {
                if exact {
                    name.to_lowercase() == prefix
                } else {
                    name.to_lowercase().starts_with(&prefix)
                }
            });
            if let Some(first) = matches.next() {
                if matches.next().is_none() {
                    return Ok(first.clone());
                }
                break;
            }
        }
    }
    Err(
        crate::build_runtime_error(format!("{builtin}: unknown or ambiguous property '{text}'"))
            .with_builtin(builtin)
            .with_identifier("MATLAB:noSuchMethodOrField")
            .build(),
    )
}

pub(crate) fn property_name_text(value: &Value, builtin: &'static str) -> BuiltinResult<String> {
    if !crate::builtins::common::validation::value_is_text_scalar(value) {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: property names must be scalar strings or character rows"),
        ));
    }
    let text = match value {
        Value::String(runmat_value::StringElement::Text(text)) => text.as_str().to_owned(),
        Value::StringArray(strings) => strings.data()[0]
            .as_str()
            .ok_or_else(|| {
                plotting_error(
                    builtin,
                    format!("{builtin}: property names must be scalar strings or character rows"),
                )
            })?
            .to_owned(),
        Value::CharArray(chars) => {
            runmat_value::decode_utf16_code_units(chars.data()).map_err(|source| {
                crate::builtins::plotting::plotting_error_with_source(
                    builtin,
                    source.to_string(),
                    source,
                )
            })?
        }
        _ => {
            return Err(plotting_error(
                builtin,
                format!("{builtin}: property names must be scalar strings or character rows"),
            ))
        }
    };
    Ok(text.trim().to_string())
}

pub(crate) fn data_aspect_ratio_from_value(
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<[f64; 3]> {
    let tensor =
        Tensor::try_from(value).map_err(|e| plotting_error(builtin, format!("{builtin}: {e}")))?;
    let data = tensor::tensor_values_f64(&tensor);
    if data.len() != 3 || data.iter().any(|value| !value.is_finite() || *value <= 0.0) {
        return Err(plotting_error(
            builtin,
            format!(
                "{builtin}: DataAspectRatio must be a 3-element positive finite numeric vector"
            ),
        ));
    }
    Ok([data[0], data[1], data[2]])
}

pub(crate) fn data_aspect_ratio_mode_from_value(
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<&'static str> {
    let mode = value_as_string(value)
        .map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                builtin,
                source.to_string(),
                source,
            )
        })?
        .ok_or_else(|| {
            plotting_error(
                builtin,
                format!("{builtin}: DataAspectRatioMode must be text"),
            )
        })?;
    match mode.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok("auto"),
        "manual" => Ok("manual"),
        other => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported DataAspectRatioMode `{other}`"),
        )),
    }
}

fn canonical_property_name(name: &str) -> Cow<'_, str> {
    match name.to_ascii_lowercase().as_str() {
        "textcolor" => Cow::Borrowed("textcolor"),
        "color" | "backgroundcolor" => Cow::Borrowed("color"),
        "fontsize" => Cow::Borrowed("fontsize"),
        "fontweight" => Cow::Borrowed("fontweight"),
        "fontangle" => Cow::Borrowed("fontangle"),
        "interpreter" => Cow::Borrowed("interpreter"),
        "visible" => Cow::Borrowed("visible"),
        "location" => Cow::Borrowed("location"),
        "box" => Cow::Borrowed("box"),
        "orientation" => Cow::Borrowed("orientation"),
        "string" => Cow::Borrowed("string"),
        "title" => Cow::Borrowed("title"),
        "xlabel" => Cow::Borrowed("xlabel"),
        "ylabel" => Cow::Borrowed("ylabel"),
        "zlabel" => Cow::Borrowed("zlabel"),
        "xaxis" => Cow::Borrowed("xaxis"),
        "yaxis" => Cow::Borrowed("yaxis"),
        "axis" => Cow::Borrowed("axis"),
        "view" => Cow::Borrowed("view"),
        "grid" => Cow::Borrowed("grid"),
        "xgrid" => Cow::Borrowed("xgrid"),
        "ygrid" => Cow::Borrowed("ygrid"),
        "zgrid" => Cow::Borrowed("zgrid"),
        "minorgrid" | "xminorgrid" | "yminorgrid" | "zminorgrid" => Cow::Borrowed("minorgrid"),
        "axisequal" => Cow::Borrowed("axisequal"),
        "colorbar" => Cow::Borrowed("colorbar"),
        "colorbarvisible" => Cow::Borrowed("colorbarvisible"),
        "gridvisible" => Cow::Borrowed("gridvisible"),
        "colormap" => Cow::Borrowed("colormap"),
        "xdisplaylabels" => Cow::Borrowed("xdisplaylabels"),
        "ydisplaylabels" => Cow::Borrowed("ydisplaylabels"),
        "colordata" | "cdata" => Cow::Borrowed("colordata"),
        "colorlimits" => Cow::Borrowed("colorlimits"),
        "xlim" => Cow::Borrowed("xlim"),
        "ylim" => Cow::Borrowed("ylim"),
        "zlim" => Cow::Borrowed("zlim"),
        "clim" | "caxis" => Cow::Borrowed("clim"),
        "xtick" => Cow::Borrowed("xtick"),
        "ytick" => Cow::Borrowed("ytick"),
        "xtickmode" => Cow::Borrowed("xtickmode"),
        "ytickmode" => Cow::Borrowed("ytickmode"),
        "xticklabel" => Cow::Borrowed("xticklabel"),
        "yticklabel" => Cow::Borrowed("yticklabel"),
        "xticklabelmode" => Cow::Borrowed("xticklabelmode"),
        "yticklabelmode" => Cow::Borrowed("yticklabelmode"),
        "xticklabelformat" => Cow::Borrowed("xticklabelformat"),
        "yticklabelformat" => Cow::Borrowed("yticklabelformat"),
        "ticklabelformat" => Cow::Borrowed("ticklabelformat"),
        "xticklabelrotation" => Cow::Borrowed("xticklabelrotation"),
        "yticklabelrotation" => Cow::Borrowed("yticklabelrotation"),
        "ticklabelrotation" => Cow::Borrowed("ticklabelrotation"),
        "ticklabelinterpreter" => Cow::Borrowed("ticklabelinterpreter"),
        "hiddenlineremoval" => Cow::Borrowed("hiddenlineremoval"),
        "xscale" => Cow::Borrowed("xscale"),
        "yscale" => Cow::Borrowed("yscale"),
        "yaxislocation" => Cow::Borrowed("yaxislocation"),
        "ydir" => Cow::Borrowed("ydir"),
        "currentaxes" => Cow::Borrowed("currentaxes"),
        "currentfigure" => Cow::Borrowed("currentfigure"),
        "sgtitle" | "supertitle" => Cow::Borrowed("sgtitle"),
        "children" => Cow::Borrowed("children"),
        "handle" => Cow::Borrowed("handle"),
        "parent" => Cow::Borrowed("parent"),
        "type" => Cow::Borrowed("type"),
        "screensize" => Cow::Borrowed("screensize"),
        "monitorpositions" => Cow::Borrowed("monitorpositions"),
        "units" => Cow::Borrowed("units"),
        "showhiddenhandles" => Cow::Borrowed("showhiddenhandles"),
        "number" => Cow::Borrowed("number"),
        "name" => Cow::Borrowed("name"),
        "numbertitle" => Cow::Borrowed("numbertitle"),
        "legend" => Cow::Borrowed("legend"),
        "legendvisible" => Cow::Borrowed("legendvisible"),
        "autoscalefactor" => Cow::Borrowed("autoscalefactor"),
        "barwidth" => Cow::Borrowed("barwidth"),
        "baseline" => Cow::Borrowed("baseline"),
        "basevalue" => Cow::Borrowed("basevalue"),
        "bincounts" => Cow::Borrowed("bincounts"),
        "binedges" => Cow::Borrowed("binedges"),
        "capsize" => Cow::Borrowed("capsize"),
        "cdatamapping" => Cow::Borrowed("cdatamapping"),
        "displayname" => Cow::Borrowed("displayname"),
        "edgealpha" => Cow::Borrowed("edgealpha"),
        "edgecolor" => Cow::Borrowed("edgecolor"),
        "facealpha" => Cow::Borrowed("facealpha"),
        "facecolor" => Cow::Borrowed("facecolor"),
        "faces" => Cow::Borrowed("faces"),
        "filled" => Cow::Borrowed("filled"),
        "label" => Cow::Borrowed("label"),
        "labelorientation" => Cow::Borrowed("labelorientation"),
        "linestyle" => Cow::Borrowed("linestyle"),
        "linewidth" => Cow::Borrowed("linewidth"),
        "marker" => Cow::Borrowed("marker"),
        "markeredgecolor" => Cow::Borrowed("markeredgecolor"),
        "markerfacecolor" => Cow::Borrowed("markerfacecolor"),
        "markersize" => Cow::Borrowed("markersize"),
        "maxheadsize" => Cow::Borrowed("maxheadsize"),
        "normalization" => Cow::Borrowed("normalization"),
        "numbins" => Cow::Borrowed("numbins"),
        "position" => Cow::Borrowed("position"),
        "sizedata" => Cow::Borrowed("sizedata"),
        "value" => Cow::Borrowed("value"),
        "vertices" => Cow::Borrowed("vertices"),
        "xdata" => Cow::Borrowed("xdata"),
        "ydata" => Cow::Borrowed("ydata"),
        "zdata" => Cow::Borrowed("zdata"),
        other => Cow::Owned(other.to_string()),
    }
}

fn apply_text_property(
    text: &mut Option<String>,
    style: &mut TextStyle,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let text_input = ValidatedStyleValue::new(value, builtin)?;
    let opts = LineStyleParseOptions::generic(builtin);
    match key {
        "string" => {
            *text = Some(
                value_as_text_string(value)
                    .map_err(|source| {
                        crate::builtins::plotting::plotting_error_with_source(
                            builtin,
                            source.to_string(),
                            source,
                        )
                    })?
                    .ok_or_else(|| {
                        plotting_error(builtin, format!("{builtin}: String must be text"))
                    })?,
            );
        }
        "color" => style.color = Some(parse_color_value(&opts, value)?),
        "fontsize" => {
            let font_size = parse_plot_font_size(value, builtin)?;
            style.font_size = Some(font_size);
        }
        "fontname" => {
            style.font_name = Some(
                text_input
                    .text()
                    .filter(|name| !name.trim().is_empty())
                    .ok_or_else(|| {
                        plotting_error(
                            builtin,
                            format!("{builtin}: FontName must be nonempty text"),
                        )
                    })?,
            );
        }
        "fontweight" => {
            style.font_weight = Some(text_input.text().ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: FontWeight must be a string"))
            })?)
        }
        "fontangle" => {
            style.font_angle = Some(text_input.text().ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: FontAngle must be a string"))
            })?)
        }
        "interpreter" => {
            style.interpreter = Some(text_input.text().ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: Interpreter must be a string"))
            })?)
        }
        "visible" => {
            style.visible = value_as_bool(value).ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: Visible must be logical"))
            })?
        }
        // MATLAB's text anchors: where the point sits on the text's box.
        "horizontalalignment" => {
            style.horizontal_alignment = Some(text_alignment(
                &text_input,
                builtin,
                "HorizontalAlignment",
                &["left", "center", "right"],
            )?)
        }
        "verticalalignment" => {
            style.vertical_alignment = Some(text_alignment(
                &text_input,
                builtin,
                "VerticalAlignment",
                &["middle", "top", "bottom", "baseline", "cap"],
            )?)
        }
        other => {
            return Err(plotting_error(
                builtin,
                format!("{builtin}: unsupported property `{other}`"),
            ))
        }
    }
    Ok(())
}

/// A text alignment value, lowercased, from MATLAB's set for `name`.
fn text_alignment(
    input: &ValidatedStyleValue<'_>,
    builtin: &'static str,
    name: &str,
    allowed: &[&str],
) -> BuiltinResult<String> {
    let value = input.text().map(|t| t.trim().to_ascii_lowercase());
    match value {
        Some(v) if allowed.contains(&v.as_str()) => Ok(v),
        _ => Err(plotting_error(
            builtin,
            format!("{builtin}: {name} must be one of {}", allowed.join(", ")),
        )),
    }
}

fn apply_legend_property(
    style: &mut LegendStyle,
    labels: &mut Option<Vec<String>>,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let text_input = ValidatedStyleValue::new(value, builtin)?;
    let opts = LineStyleParseOptions::generic(builtin);
    match key {
        "string" => *labels = Some(collect_label_strings(builtin, std::slice::from_ref(value))?),
        "location" => {
            style.location = Some(
                text_input
                    .text()
                    .ok_or_else(|| plotting_error(builtin, "legend: Location must be a string"))?,
            )
        }
        "fontsize" => {
            style.font_size = Some(
                value_as_f64(value)
                    .ok_or_else(|| plotting_error(builtin, "legend: FontSize must be numeric"))?
                    as f32,
            )
        }
        "fontweight" => {
            style.font_weight =
                Some(text_input.text().ok_or_else(|| {
                    plotting_error(builtin, "legend: FontWeight must be a string")
                })?)
        }
        "fontangle" => {
            style.font_angle = Some(
                text_input
                    .text()
                    .ok_or_else(|| plotting_error(builtin, "legend: FontAngle must be a string"))?,
            )
        }
        "interpreter" => {
            style.interpreter =
                Some(text_input.text().ok_or_else(|| {
                    plotting_error(builtin, "legend: Interpreter must be a string")
                })?)
        }
        "textcolor" | "color" => style.text_color = Some(parse_color_value(&opts, value)?),
        "visible" => {
            let visible = value_as_bool(value)
                .ok_or_else(|| plotting_error(builtin, "legend: Visible must be logical"))?;
            style.visible = visible;
        }
        "box" => {
            style.box_visible = Some(
                value_as_bool(value)
                    .ok_or_else(|| plotting_error(builtin, "legend: Box must be logical"))?,
            )
        }
        "orientation" => {
            style.orientation =
                Some(text_input.text().ok_or_else(|| {
                    plotting_error(builtin, "legend: Orientation must be a string")
                })?)
        }
        other => {
            return Err(plotting_error(
                builtin,
                format!("{builtin}: unsupported property `{other}`"),
            ))
        }
    }
    Ok(())
}

/// The camera stores binary32 angles; finite host input must remain finite
/// after crossing that representation boundary.
pub(crate) fn finite_camera_angle(value: f64) -> Option<f32> {
    let angle = value as f32;
    angle.is_finite().then_some(angle)
}

fn apply_axes_property(
    authority: &super::state::PropertyMutationTarget,

    handle: FigureHandle,
    axes_index: usize,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    apply_axes_property_with_runtime(authority, handle, axes_index, key, value, builtin, None)
}

fn apply_axes_property_with_runtime(
    authority: &super::state::PropertyMutationTarget,
    handle: FigureHandle,
    axes_index: usize,
    key: &str,
    value: &Value,
    builtin: &'static str,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<()> {
    let text_input = ValidatedStyleValue::new(value, builtin)?;
    match key {
        "nextplot" => {
            let next = parse_axes_next_plot(text_input, builtin)?;
            super::state::set_axes_next_plot_for_property(authority, handle, axes_index, next)
                .map_err(|error| map_figure_error(builtin, error))
        }
        "legendvisible" => {
            let visible = value_as_bool(value).ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: LegendVisible must be logical"))
            })?;
            super::state::set_legend_for_axes_for_property(
                authority,
                handle,
                axes_index,
                if visible {
                    super::state::LegendEdit::Show
                } else {
                    super::state::LegendEdit::Hide
                },
                None,
                None,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "title" => apply_axes_text_alias(
            authority,
            handle,
            axes_index,
            PlotObjectKind::Title,
            value,
            builtin,
        ),
        "subtitle" => apply_axes_text_alias(
            authority,
            handle,
            axes_index,
            PlotObjectKind::Subtitle,
            value,
            builtin,
        ),
        "xlabel" => apply_axes_text_alias(
            authority,
            handle,
            axes_index,
            PlotObjectKind::XLabel,
            value,
            builtin,
        ),
        "ylabel" => apply_axes_text_alias(
            authority,
            handle,
            axes_index,
            PlotObjectKind::YLabel,
            value,
            builtin,
        ),
        "zlabel" => apply_axes_text_alias(
            authority,
            handle,
            axes_index,
            PlotObjectKind::ZLabel,
            value,
            builtin,
        ),
        "view" => {
            let [azimuth, elevation] = axes_stored::view_angles(value, builtin)?;
            super::state::set_view_for_axes_for_property(
                authority, handle, axes_index, azimuth, elevation,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "grid" | "xgrid" | "ygrid" | "zgrid" => {
            let enabled = value_as_bool(value).ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: Grid must be logical"))
            })?;
            super::state::set_grid_enabled_for_axes_for_property(
                authority,
                handle,
                axes_index,
                enabled,
                match key {
                    "xgrid" => Some(0),
                    "ygrid" => Some(1),
                    "zgrid" => Some(2),
                    _ => None,
                },
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "minorgrid" => {
            let enabled = value_as_bool(value).ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: MinorGrid must be logical"))
            })?;
            super::state::set_minor_grid_enabled_for_axes_for_property(
                authority, handle, axes_index, enabled,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "box" => {
            let enabled = value_as_bool(value).ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: Box must be logical"))
            })?;
            super::state::set_box_enabled_for_axes_for_property(
                authority, handle, axes_index, enabled,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "hiddenlineremoval" => {
            let enabled = value_as_bool(value).ok_or_else(|| {
                plotting_error(
                    builtin,
                    format!("{builtin}: HiddenLineRemoval must be 'on' or 'off'"),
                )
            })?;
            super::state::set_hidden_line_removal_for_axes_for_property(
                authority, handle, axes_index, enabled,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "axisequal" => {
            let enabled = value_as_bool(value).ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: AxisEqual must be logical"))
            })?;
            super::state::set_axis_equal_for_axes_for_property(
                authority, handle, axes_index, enabled,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "dataaspectratio" => {
            let ratio = data_aspect_ratio_from_value(value, builtin)?;
            super::state::set_data_aspect_ratio_for_axes_for_property(
                authority, handle, axes_index, ratio, "manual",
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "dataaspectratiomode" => {
            let mode = data_aspect_ratio_mode_from_value(value, builtin)?;
            let (ratio, _) = super::state::data_aspect_ratio_snapshot_for_axes_for_property(
                authority, handle, axes_index,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            super::state::set_data_aspect_ratio_for_axes_for_property(
                authority, handle, axes_index, ratio, mode,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "colorbar" => {
            let enabled = value_as_bool(value).ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: Colorbar must be logical"))
            })?;
            super::state::set_colorbar_enabled_for_axes_for_property(
                authority, handle, axes_index, enabled,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "colormap" => {
            let name = text_input.text().ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: Colormap must be a string"))
            })?;
            let cmap = parse_colormap_name(&name, builtin)?;
            super::state::set_colormap_for_axes_for_property(authority, handle, axes_index, cmap)
                .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "fontsize" => {
            let font_size = parse_plot_font_size(value, builtin)?;
            let meta =
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?;
            let mut style = meta.axes_style;
            style.font_size = Some(font_size);
            super::state::set_axes_style_for_axes_for_property(
                authority, handle, axes_index, style,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "visible" => {
            let visible = value_as_bool(value).ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: Visible must be logical"))
            })?;
            let meta =
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?;
            let mut style = meta.axes_style;
            style.visible = visible;
            super::state::set_axes_style_for_axes_for_property(
                authority, handle, axes_index, style,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "xlim" => {
            let limits = limits_from_optional_value(value, builtin)?;
            let meta =
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?;
            super::state::set_axis_manual_limits_for_axes_for_property(
                authority,
                handle,
                axes_index,
                limits,
                meta.y_limits,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "ylim" => {
            let limits = limits_from_optional_value(value, builtin)?;
            let meta =
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?;
            super::state::set_axis_manual_limits_for_axes_for_property(
                authority,
                handle,
                axes_index,
                meta.x_limits,
                limits,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "zlim" => {
            let limits = limits_from_optional_value(value, builtin)?;
            super::state::set_axis_z_limits_preserving_selection_for_property(
                authority, handle, axes_index, limits,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "clim" => {
            let limits = limits_from_optional_value(value, builtin)?;
            super::state::set_axis_color_limits_preserving_selection_for_property(
                authority, handle, axes_index, limits,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "xtick" => {
            let ticks = ticks_from_value(value, builtin)?;
            let meta =
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?;
            super::state::set_axis_ticks_for_axes_for_property(
                authority,
                handle,
                axes_index,
                Some(ticks.into()),
                meta.y_ticks,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "ytick" => {
            let ticks = ticks_from_value(value, builtin)?;
            let meta =
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?;
            super::state::set_axis_ticks_for_axes_for_property(
                authority,
                handle,
                axes_index,
                meta.x_ticks,
                Some(ticks.into()),
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "xtickmode" => {
            let mode = tick_mode_from_value(value, builtin, "XTickMode")?;
            let meta =
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?;
            let display_bounds = super::state::axis_display_bounds_snapshot_for_axes_for_property(
                authority, handle, axes_index,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            let x = match mode {
                TickMode::Auto => None,
                TickMode::Manual => {
                    Some(ticks_or_auto(meta.x_ticks.as_deref(), x_bounds(display_bounds)).into())
                }
            };
            super::state::set_axis_ticks_for_axes_for_property(
                authority,
                handle,
                axes_index,
                x,
                meta.y_ticks,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "ytickmode" => {
            let mode = tick_mode_from_value(value, builtin, "YTickMode")?;
            let meta =
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?;
            let display_bounds = super::state::axis_display_bounds_snapshot_for_axes_for_property(
                authority, handle, axes_index,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            let y = match mode {
                TickMode::Auto => None,
                TickMode::Manual => {
                    Some(ticks_or_auto(meta.y_ticks.as_deref(), y_bounds(display_bounds)).into())
                }
            };
            super::state::set_axis_ticks_for_axes_for_property(
                authority,
                handle,
                axes_index,
                meta.x_ticks,
                y,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "xticklabel" => set_manual_tick_labels(
            authority,
            handle,
            axes_index,
            AxisTickDimension::X,
            value,
            builtin,
            runtime,
        ),
        "yticklabel" => set_manual_tick_labels(
            authority,
            handle,
            axes_index,
            AxisTickDimension::Y,
            value,
            builtin,
            runtime,
        ),
        "xticklabelmode" => {
            let mode = tick_mode_from_value(value, builtin, "XTickLabelMode")?;
            let meta =
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?;
            let display_bounds = super::state::axis_display_bounds_snapshot_for_axes_for_property(
                authority, handle, axes_index,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            let x_labels = match mode {
                TickMode::Auto => None,
                TickMode::Manual => Some(tick_labels_or_auto(
                    meta.x_tick_labels.as_deref(),
                    meta.x_ticks.as_deref(),
                    x_bounds(display_bounds),
                    meta.x_tick_format.as_deref(),
                )),
            };
            if matches!(mode, TickMode::Manual) {
                let ticks = ticks_or_auto(meta.x_ticks.as_deref(), x_bounds(display_bounds));
                super::state::set_axis_ticks_for_axes_for_property(
                    authority,
                    handle,
                    axes_index,
                    Some(ticks.into()),
                    meta.y_ticks,
                )
                .map_err(|err| map_figure_error(builtin, err))?;
            }
            super::state::set_axis_tick_labels_for_axes_for_property(
                authority,
                handle,
                axes_index,
                x_labels.map(Into::into),
                meta.y_tick_labels,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "yticklabelmode" => {
            let mode = tick_mode_from_value(value, builtin, "YTickLabelMode")?;
            let meta =
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?;
            let display_bounds = super::state::axis_display_bounds_snapshot_for_axes_for_property(
                authority, handle, axes_index,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            let y_labels = match mode {
                TickMode::Auto => None,
                TickMode::Manual => Some(tick_labels_or_auto(
                    meta.y_tick_labels.as_deref(),
                    meta.y_ticks.as_deref(),
                    y_bounds(display_bounds),
                    meta.y_tick_format.as_deref(),
                )),
            };
            if matches!(mode, TickMode::Manual) {
                let ticks = ticks_or_auto(meta.y_ticks.as_deref(), y_bounds(display_bounds));
                super::state::set_axis_ticks_for_axes_for_property(
                    authority,
                    handle,
                    axes_index,
                    meta.x_ticks,
                    Some(ticks.into()),
                )
                .map_err(|err| map_figure_error(builtin, err))?;
            }
            super::state::set_axis_tick_labels_for_axes_for_property(
                authority,
                handle,
                axes_index,
                meta.x_tick_labels,
                y_labels.map(Into::into),
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "xticklabelformat" => {
            let format = tick_format_from_value(value, builtin, "XTickLabelFormat")?;
            let meta =
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?;
            super::state::set_axis_tick_formats_for_axes_for_property(
                authority,
                handle,
                axes_index,
                Some(format),
                meta.y_tick_format,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "yticklabelformat" => {
            let format = tick_format_from_value(value, builtin, "YTickLabelFormat")?;
            let meta =
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?;
            super::state::set_axis_tick_formats_for_axes_for_property(
                authority,
                handle,
                axes_index,
                meta.x_tick_format,
                Some(format),
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "ticklabelinterpreter" => {
            let interpreter = tick_label_interpreter_from_value(value, builtin)?;
            super::state::set_tick_label_interpreter_for_axes_for_property(
                authority,
                handle,
                axes_index,
                Some(interpreter),
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "xticklabelrotation" => {
            let angle = finite_angle_from_value(value, builtin, "XTickLabelRotation")?;
            let meta =
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?;
            super::state::set_axis_tick_angles_for_axes_for_property(
                authority,
                handle,
                axes_index,
                Some(angle),
                meta.y_tick_label_rotation,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "yticklabelrotation" => {
            let angle = finite_angle_from_value(value, builtin, "YTickLabelRotation")?;
            let meta =
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?;
            super::state::set_axis_tick_angles_for_axes_for_property(
                authority,
                handle,
                axes_index,
                meta.x_tick_label_rotation,
                Some(angle),
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "xscale" => {
            let mode = scale_mode_from_value(value, builtin)?;
            let meta =
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?;
            super::state::set_log_modes_for_axes_for_property(
                authority,
                handle,
                axes_index,
                mode.is_log(),
                meta.y_log,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "yscale" => {
            let mode = scale_mode_from_value(value, builtin)?;
            let meta =
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?;
            super::state::set_log_modes_for_axes_for_property(
                authority,
                handle,
                axes_index,
                meta.x_log,
                mode.is_log(),
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "ydir" => {
            let direction = axes_stored::y_direction(text_input, builtin)?;
            super::state::set_y_direction_for_axes_for_property(
                authority, handle, axes_index, direction,
            )
            .map_err(|err| map_figure_error(builtin, err))
        }
        "color" | "xcolor" | "ycolor" | "xdir" | "tickdir" | "fontname" | "gridlinestyle"
        | "linewidth" | "positionconstraint" => {
            let edit = axes_stored::ruler_edit(key, value, text_input, builtin)?;
            super::state::set_ruler_style_for_axes_for_property(authority, handle, axes_index, edit)
                .map_err(|err| map_figure_error(builtin, err))
        }
        "colororder" => {
            let colors = crate::builtins::plotting::colororder::parse_color_order(value)?;
            super::state::set_color_order_for_axes_for_property(
                authority, handle, axes_index, &colors,
            )
            .map_err(|err| map_figure_error(builtin, err))
        }
        "toolbar" | "interactions" => Err(plotting_error(
            builtin,
            format!(
                "{builtin}: setting axes {} is not yet in this release",
                if key == "toolbar" {
                    "Toolbar"
                } else {
                    "Interactions"
                }
            ),
        )),
        "yaxislocation" => {
            let location = axes_stored::y_axis_location(text_input, builtin)?;
            if super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                .map_err(|error| map_figure_error(builtin, error))?
                .alternate_y
                .is_some()
            {
                return Err(plotting_error(builtin, "YAxisLocation is read-only on dual-y axes. Select the active side with yyaxis."));
            }
            super::state::set_y_axis_location_for_axes_for_property(
                authority, handle, axes_index, location,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "position" | "outerposition" => {
            if key == "outerposition"
                && super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|error| map_figure_error(builtin, error))?
                    .presentation
                    != runmat_plot::plots::figure::AxesPresentation::Ui
            {
                return Err(plotting_error(
                    builtin,
                    format!("{builtin}: unsupported axes property `{key}`"),
                ));
            }
            let position = parse_figure_position(value, builtin)?;
            super::state::set_axes_position_for_axes_for_property(
                authority, handle, axes_index, position,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "units" => {
            let units = parse_axes_units(text_input, builtin)?;
            super::state::set_axes_units_for_axes_for_property(
                authority, handle, axes_index, units,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        other => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported axes property `{other}`"),
        )),
    }
}

fn apply_ruler_property(
    authority: &super::state::PropertyMutationTarget,

    handle: FigureHandle,
    axes_index: usize,
    kind: PlotObjectKind,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    match key {
        "ticklabelformat" => {
            let format = tick_format_from_value(value, builtin, "TickLabelFormat")?;
            let meta =
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?;
            let (x_format, y_format) = match kind {
                PlotObjectKind::XAxis => (Some(format), meta.y_tick_format),
                PlotObjectKind::YAxis => (meta.x_tick_format, Some(format)),
                _ => {
                    return Err(plotting_error(
                        builtin,
                        format!("{builtin}: invalid ruler handle"),
                    ))
                }
            };
            super::state::set_axis_tick_formats_for_axes_for_property(
                authority, handle, axes_index, x_format, y_format,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "ticklabelrotation" => {
            let angle = finite_angle_from_value(value, builtin, "TickLabelRotation")?;
            let meta =
                super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?;
            let (x_angle, y_angle) = match kind {
                PlotObjectKind::XAxis => (Some(angle), meta.y_tick_label_rotation),
                PlotObjectKind::YAxis => (meta.x_tick_label_rotation, Some(angle)),
                _ => {
                    return Err(plotting_error(
                        builtin,
                        format!("{builtin}: invalid ruler handle"),
                    ))
                }
            };
            super::state::set_axis_tick_angles_for_axes_for_property(
                authority, handle, axes_index, x_angle, y_angle,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        other => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported ruler property `{other}`"),
        )),
    }
}

pub(crate) fn validate_figure_property_value(
    key_value: &Value,
    property_value: &Value,
    target_figure: Option<FigureHandle>,
    builtin: &'static str,
) -> BuiltinResult<()> {
    validate_figure_property_value_for_target(
        &super::state::PropertyMutationTarget::alias(),
        key_value,
        property_value,
        target_figure,
        builtin,
    )
}

fn validate_figure_property_value_for_target(
    _authority: &super::state::PropertyMutationTarget,
    key_value: &Value,
    property_value: &Value,
    target_figure: Option<FigureHandle>,
    builtin: &'static str,
) -> BuiltinResult<()> {
    figure_plan::validate(key_value, property_value, target_figure, builtin)
}

fn get_histogram_property(
    hist: &super::state::HistogramHandleState,
    property: Option<&str>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = runmat_value::UnboundedStructValueBuilder::new();
            st.insert("Type", Value::String("histogram".into()));
            st.insert(
                "Parent",
                Value::Num(super::state::encode_axes_handle(
                    hist.figure,
                    hist.axes_index,
                )),
            );
            st.insert("Children", handles_value(Vec::new()));
            st.insert("BinEdges", tensor_from_vec(hist.bin_edges.clone()));
            st.insert("BinCounts", tensor_from_vec(hist.raw_counts.clone()));
            st.insert(
                "Values",
                tensor_from_vec(apply_histogram_normalization(
                    &hist.raw_counts,
                    &hist.bin_edges,
                    &hist.normalization,
                    hist.normalization_denominator,
                )),
            );
            if let Some(data) = &hist.metadata.data {
                st.insert("Data", Value::Tensor(data.clone()));
            }
            st.insert("Normalization", Value::string(hist.normalization.clone()));
            st.insert("NumBins", Value::Num(hist.raw_counts.len() as f64));
            st.insert("BinWidth", Value::Num(hist.metadata.bin_width));
            st.insert(
                "BinLimits",
                tensor_from_vec(vec![hist.metadata.bin_limits.0, hist.metadata.bin_limits.1]),
            );
            st.insert("FaceColor", Value::string(hist.metadata.face_color.clone()));
            st.insert("FaceAlpha", Value::Num(hist.metadata.face_alpha));
            st.insert("EdgeColor", Value::string(hist.metadata.edge_color.clone()));
            st.insert(
                "DisplayStyle",
                Value::string(hist.metadata.display_style.clone()),
            );
            st.insert(
                "DisplayName",
                Value::string(hist.display_name.clone().unwrap_or_default()),
            );
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("histogram".into())),
        Some("parent") => Ok(Value::Num(super::state::encode_axes_handle(
            hist.figure,
            hist.axes_index,
        ))),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("binedges") => Ok(tensor_from_vec(hist.bin_edges.clone())),
        Some("bincounts") => Ok(tensor_from_vec(hist.raw_counts.clone())),
        Some("values") => Ok(tensor_from_vec(apply_histogram_normalization(
            &hist.raw_counts,
            &hist.bin_edges,
            &hist.normalization,
            hist.normalization_denominator,
        ))),
        Some("data") => Ok(Value::Tensor(hist.metadata.data.clone().unwrap_or_else(
            || Tensor::new(Vec::new(), vec![0, 0]).expect("valid empty tensor"),
        ))),
        Some("normalization") => Ok(Value::string(hist.normalization.clone())),
        Some("numbins") => Ok(Value::Num(hist.raw_counts.len() as f64)),
        Some("binwidth") => Ok(Value::Num(hist.metadata.bin_width)),
        Some("binlimits") => Ok(tensor_from_vec(vec![
            hist.metadata.bin_limits.0,
            hist.metadata.bin_limits.1,
        ])),
        Some("facecolor") => Ok(Value::string(hist.metadata.face_color.clone())),
        Some("facealpha") => Ok(Value::Num(hist.metadata.face_alpha)),
        Some("edgecolor") => Ok(Value::string(hist.metadata.edge_color.clone())),
        Some("displaystyle") => Ok(Value::string(hist.metadata.display_style.clone())),
        Some("displayname") => Ok(Value::string(hist.display_name.clone().unwrap_or_default())),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported histogram property `{other}`"),
        )),
    }
}

fn get_histogram2_property(
    hist: &super::state::Histogram2HandleState,
    property: Option<&str>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = child_base_struct("histogram2", hist.figure, hist.axes_index);
            st.insert("Values", Value::Tensor(hist.values.clone()));
            st.insert("BinCounts", Value::Tensor(hist.raw_counts.clone()));
            if let Some(data) = &hist.data {
                st.insert("Data", Value::Tensor(data.clone()));
            }
            st.insert("XBinEdges", tensor_from_vec(hist.x_bin_edges.clone()));
            st.insert("YBinEdges", tensor_from_vec(hist.y_bin_edges.clone()));
            st.insert("NumBins", tensor_from_vec(histogram2_num_bins(hist)));
            st.insert("Normalization", Value::string(hist.normalization.clone()));
            st.insert(
                "DisplayStyle",
                Value::String(hist.display_style.as_str().into()),
            );
            st.insert("ShowEmptyBins", Value::Bool(hist.show_empty_bins));
            st.insert("FaceAlpha", Value::Num(hist.face_alpha));
            st.insert(
                "DisplayName",
                Value::string(hist.display_name.clone().unwrap_or_default()),
            );
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("histogram2".into())),
        Some("parent") => Ok(child_parent_handle(hist.figure, hist.axes_index)),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("values") => Ok(Value::Tensor(hist.values.clone())),
        Some("bincounts") => Ok(Value::Tensor(hist.raw_counts.clone())),
        Some("bindata") => Ok(Value::Tensor(hist.values.clone())),
        Some("data") => Ok(Value::Tensor(hist.data.clone().unwrap_or_else(|| {
            Tensor::new(Vec::new(), vec![0, 0]).expect("valid empty tensor")
        }))),
        Some("xbinedges") => Ok(tensor_from_vec(hist.x_bin_edges.clone())),
        Some("ybinedges") => Ok(tensor_from_vec(hist.y_bin_edges.clone())),
        Some("numbins") => Ok(tensor_from_vec(histogram2_num_bins(hist))),
        Some("normalization") => Ok(Value::string(hist.normalization.clone())),
        Some("displaystyle") => Ok(Value::String(hist.display_style.as_str().into())),
        Some("showemptybins") => Ok(Value::Bool(hist.show_empty_bins)),
        Some("facealpha") => Ok(Value::Num(hist.face_alpha)),
        Some("displayname") => Ok(Value::string(hist.display_name.clone().unwrap_or_default())),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported histogram2 property `{other}`"),
        )),
    }
}

fn histogram2_num_bins(hist: &super::state::Histogram2HandleState) -> Vec<f64> {
    vec![
        hist.x_bin_edges.len().saturating_sub(1) as f64,
        hist.y_bin_edges.len().saturating_sub(1) as f64,
    ]
}

fn get_binscatter_property(
    binscatter: &super::state::BinscatterHandleState,
    property: Option<&str>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = child_base_struct("binscatter", binscatter.figure, binscatter.axes_index);
            st.insert("Values", Value::Tensor(binscatter.values.clone()));
            st.insert("XData", Value::Tensor(binscatter.x_data.clone()));
            st.insert("YData", Value::Tensor(binscatter.y_data.clone()));
            st.insert("XBinEdges", tensor_from_vec(binscatter.x_bin_edges.clone()));
            st.insert("YBinEdges", tensor_from_vec(binscatter.y_bin_edges.clone()));
            st.insert("NumBins", tensor_from_vec(num_bins_value(binscatter)));
            st.insert("XLimits", binscatter_x_limits(binscatter));
            st.insert("YLimits", binscatter_y_limits(binscatter));
            st.insert("ShowEmptyBins", Value::Bool(binscatter.show_empty_bins));
            st.insert("FaceAlpha", Value::Num(binscatter.face_alpha));
            st.insert(
                "DisplayName",
                Value::string(binscatter.display_name.clone().unwrap_or_default()),
            );
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("binscatter".into())),
        Some("parent") => Ok(child_parent_handle(
            binscatter.figure,
            binscatter.axes_index,
        )),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("values") | Some("bindata") => Ok(Value::Tensor(binscatter.values.clone())),
        Some("xdata") => Ok(Value::Tensor(binscatter.x_data.clone())),
        Some("ydata") => Ok(Value::Tensor(binscatter.y_data.clone())),
        Some("xbinedges") => Ok(tensor_from_vec(binscatter.x_bin_edges.clone())),
        Some("ybinedges") => Ok(tensor_from_vec(binscatter.y_bin_edges.clone())),
        Some("numbins") => Ok(tensor_from_vec(num_bins_value(binscatter))),
        Some("xlimits") => Ok(binscatter_x_limits(binscatter)),
        Some("ylimits") => Ok(binscatter_y_limits(binscatter)),
        Some("showemptybins") => Ok(Value::Bool(binscatter.show_empty_bins)),
        Some("facealpha") => Ok(Value::Num(binscatter.face_alpha)),
        Some("displayname") => Ok(Value::string(
            binscatter.display_name.clone().unwrap_or_default(),
        )),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported binscatter property `{other}`"),
        )),
    }
}

fn num_bins_value(binscatter: &super::state::BinscatterHandleState) -> Vec<f64> {
    vec![binscatter.num_bins[0] as f64, binscatter.num_bins[1] as f64]
}

fn binscatter_x_limits(binscatter: &super::state::BinscatterHandleState) -> Value {
    binscatter
        .x_limits_option
        .clone()
        .map(Value::Tensor)
        .unwrap_or_else(|| tensor_from_vec(vec![binscatter.x_limits.0, binscatter.x_limits.1]))
}

fn binscatter_y_limits(binscatter: &super::state::BinscatterHandleState) -> Value {
    binscatter
        .y_limits_option
        .clone()
        .map(Value::Tensor)
        .unwrap_or_else(|| tensor_from_vec(vec![binscatter.y_limits.0, binscatter.y_limits.1]))
}

fn get_plot_child_property(
    state: &super::state::PlotChildHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    match state {
        super::state::PlotChildHandleState::Decoration(decoration) => {
            let PropertyReadSource::Selected(snapshot) = source else {
                return Err(receiver::property_unavailable(builtin));
            };
            get_decoration_property(&snapshot.selection, decoration, property, builtin)
        }
        super::state::PlotChildHandleState::ColorBar(bar) => colorbar::get(bar, property, builtin),
        super::state::PlotChildHandleState::Histogram(hist) => {
            get_histogram_property(hist, property, builtin)
        }
        super::state::PlotChildHandleState::Histogram2(hist) => {
            get_histogram2_property(hist, property, builtin)
        }
        super::state::PlotChildHandleState::PolarCompassPlot(handle) => {
            let plot = get_simple_plot_from_source(handle, builtin, source)?;
            let runmat_plot::plots::figure::PlotElement::Line(line) = plot.as_ref() else {
                return Err(plotting_error(builtin, "invalid compass handle"));
            };
            let data = line
                .compass
                .as_deref()
                .ok_or_else(|| plotting_error(builtin, "missing compass coordinates"))?;
            let mut st = child_base_struct("polarcompassplot", handle.figure, handle.axes_index);
            st.insert("ThetaData", tensor_from_vec(data.theta.clone()));
            st.insert("RData", tensor_from_vec(data.radius.clone()));
            st.insert(
                "ThetaVariable",
                Value::string(data.theta_variable.clone().unwrap_or_default()),
            );
            st.insert(
                "RVariable",
                Value::string(data.radius_variable.clone().unwrap_or_default()),
            );
            st.insert("SeriesIndex", Value::Num(data.series as f64));
            st.insert("Color", rgb_triplet_value(line.color));
            st.insert("LineWidth", Value::Num(line.line_width as f64));
            st.insert(
                "LineStyle",
                Value::String(line_style_name(line.line_style).into()),
            );
            st.insert(
                "DisplayName",
                Value::string(line.label.clone().unwrap_or_default()),
            );
            st.insert("Visible", Value::String(on_off(line.visible).into()));
            let props = st.finish();
            if let Some(name) = property {
                let key = canonical_property_name(name);
                return props
                    .fields
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(&key))
                    .map(|(_, v)| v.clone())
                    .ok_or_else(|| {
                        plotting_error(builtin, format!("unknown compass property {name}"))
                    });
            }
            Ok(Value::Struct(props))
        }
        super::state::PlotChildHandleState::Line(plot) => {
            get_line_property(plot, property, builtin, source)
        }
        super::state::PlotChildHandleState::AnimatedLine(plot) => {
            get_animated_line_property(plot, property, builtin, source)
        }
        super::state::PlotChildHandleState::Scatter(plot)
        | super::state::PlotChildHandleState::Bubble(plot) => {
            get_scatter_property(plot, property, builtin, source)
        }
        super::state::PlotChildHandleState::BarBaseline(state) => {
            let plot = get_simple_plot_from_source(state, builtin, source)?;
            let runmat_plot::plots::figure::PlotElement::Bar(bar) = plot.as_ref() else {
                return Err(plotting_error(builtin, "invalid bar baseline"));
            };
            let line = bar
                .baseline
                .as_ref()
                .ok_or_else(|| plotting_error(builtin, "missing bar baseline"))?;
            let color = if line.color.w == 0. {
                Value::from("none")
            } else {
                rgb_triplet_value(line.color)
            };
            match property.map(canonical_property_name).as_deref() {
                Some("color") => Ok(color),
                Some("type") => Ok(Value::from("baseline")),
                None => {
                    let mut st = child_base_struct("baseline", state.figure, state.axes_index);
                    st.insert("Color", color);
                    Ok(Value::Struct(st.finish()))
                }
                _ => Err(plotting_error(builtin, "unsupported bar baseline property")),
            }
        }
        super::state::PlotChildHandleState::Bar(plot) => {
            get_bar_property(plot, property, builtin, source)
        }
        super::state::PlotChildHandleState::Stem(stem) => {
            get_stem_property(stem, property, builtin, source)
        }
        super::state::PlotChildHandleState::ErrorBar(errorbar) => {
            get_errorbar_property(errorbar, property, builtin, source)
        }
        super::state::PlotChildHandleState::Stairs(plot) => {
            get_stairs_property(plot, property, builtin, source)
        }
        super::state::PlotChildHandleState::Quiver(quiver) => {
            get_quiver_property(quiver, property, builtin, source)
        }
        super::state::PlotChildHandleState::Image(image) => {
            get_image_property(image, property, builtin, source)
        }
        super::state::PlotChildHandleState::Heatmap(heatmap) => {
            get_heatmap_property(heatmap, property, builtin, source)
        }
        super::state::PlotChildHandleState::Binscatter(binscatter) => {
            get_binscatter_property(binscatter, property, builtin)
        }
        super::state::PlotChildHandleState::FunctionSurface(function_surface) => {
            get_function_surface_property(function_surface, property, builtin, source)
        }
        super::state::PlotChildHandleState::FunctionContour(function_contour) => {
            get_function_contour_property(function_contour, property, builtin, source)
        }
        super::state::PlotChildHandleState::Area(area) => {
            get_area_property(area, property, builtin, source)
        }
        super::state::PlotChildHandleState::Surface(plot) => {
            get_surface_property(plot, property, builtin, source)
        }
        super::state::PlotChildHandleState::Rectangle(plot)
        | super::state::PlotChildHandleState::Patch(plot) => {
            get_patch_property(plot, property, builtin, source)
        }
        super::state::PlotChildHandleState::Line3(plot) => {
            get_line3_property(plot, property, builtin, source)
        }
        super::state::PlotChildHandleState::Scatter3(plot) => {
            get_scatter3_property(plot, property, builtin, source)
        }
        super::state::PlotChildHandleState::Contour(plot) => {
            get_contour_property(plot, property, builtin, source)
        }
        super::state::PlotChildHandleState::ContourFill(plot) => {
            get_contour_fill_property(plot, property, builtin, source)
        }
        super::state::PlotChildHandleState::ConstantRegion(plot)
        | super::state::PlotChildHandleState::ReferenceLine(plot) => {
            get_reference_line_property(plot, property, builtin, source)
        }
        super::state::PlotChildHandleState::Pie(plot) => {
            get_pie_property(plot, property, builtin, source)
        }
        super::state::PlotChildHandleState::Canvas { figure, id, .. } => {
            let snapshot = source
                .figure(*figure)
                .ok_or_else(|| plotting_error(builtin, "invalid figure"))?;
            let a = snapshot
                .annotations
                .iter()
                .find(|a| a.id == *id)
                .ok_or_else(|| plotting_error(builtin, "invalid annotation"))?;
            super::annotation::read(
                a,
                *figure,
                property.map(canonical_property_name).as_deref(),
                builtin,
            )
        }
        super::state::PlotChildHandleState::Text(text) => {
            get_world_text_property(text, property, builtin, source)
        }
        super::state::PlotChildHandleState::TextScatter(textscatter) => {
            crate::builtins::plotting::textscatter::get_textscatter_property(
                textscatter,
                property,
                builtin,
            )
        }
        super::state::PlotChildHandleState::WordCloud(wordcloud) => {
            crate::builtins::plotting::wordcloud::get_wordcloud_property(
                wordcloud, property, builtin,
            )
        }
        super::state::PlotChildHandleState::BoxChart(chart) => {
            let data = &chart.data;
            let fields = [
                ("YData", Value::Tensor(data.samples.clone())),
                (
                    "XData",
                    data.groups
                        .as_ref()
                        .map(|x| match x {
                            super::state::BoxChartGroups::Numeric(x) => Value::Tensor(x.clone()),
                            super::state::BoxChartGroups::Categories(x) => x.value(),
                        })
                        .unwrap_or_else(|| handles_value(Vec::new())),
                ),
                ("BoxWidth", Value::Num(data.width)),
                ("BoxFaceColor", rgb_triplet_value(data.face)),
                (
                    "Orientation",
                    Value::from(if data.horizontal {
                        "horizontal"
                    } else {
                        "vertical"
                    }),
                ),
            ];
            if let Some(name) = property {
                return match name.to_ascii_lowercase().as_str() {
                    "type" => Ok(Value::from("boxchart")),
                    "parent" => Ok(child_parent_handle(chart.figure, chart.axes_index)),
                    "children" => Ok(handles_value(Vec::new())),
                    _ => fields
                        .into_iter()
                        .find(|(field, _)| field.eq_ignore_ascii_case(name))
                        .map(|(_, v)| v)
                        .ok_or_else(|| {
                            plotting_error(builtin, format!("unknown boxchart property {name}"))
                        }),
                };
            }
            let mut st = child_base_struct("boxchart", chart.figure, chart.axes_index);
            for (field, v) in fields {
                st.insert(field, v);
            }
            Ok(Value::Struct(st.finish()))
        }
        super::state::PlotChildHandleState::StackedPlot(stacked) => {
            crate::builtins::plotting::stackedplot::get_stackedplot_property(
                stacked, property, builtin,
            )
        }
    }
}

fn apply_plot_child_property(
    authority: &super::state::PropertyMutationTarget,

    handle: f64,
    state: &super::state::PlotChildHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    match state {
        super::state::PlotChildHandleState::Decoration(_) => {
            Err(receiver::property_unavailable(builtin))
        }
        super::state::PlotChildHandleState::ColorBar(_) => {
            colorbar::set(authority, handle, key, value, builtin)
        }
        super::state::PlotChildHandleState::Histogram(hist) => {
            apply_histogram_property(authority, hist, key, value, builtin)
        }
        super::state::PlotChildHandleState::Histogram2(hist) => {
            apply_histogram2_property(authority, hist, key, value, builtin)
        }
        super::state::PlotChildHandleState::PolarCompassPlot(plot) => {
            apply_compass_properties(authority, plot, &[(key.to_owned(), value)], builtin)
        }
        super::state::PlotChildHandleState::Line(plot) => {
            apply_line_property(authority, plot, key, value, builtin)
        }
        super::state::PlotChildHandleState::AnimatedLine(plot) => {
            apply_animated_line_property(authority, plot, key, value, builtin)
        }
        super::state::PlotChildHandleState::Scatter(plot)
        | super::state::PlotChildHandleState::Bubble(plot) => {
            apply_scatter_property(authority, plot, key, value, builtin)
        }
        super::state::PlotChildHandleState::BarBaseline(state) => {
            if key != "color" {
                return Err(plotting_error(builtin, "unsupported bar baseline property"));
            }
            let color = if ValidatedStyleValue::new(value, builtin)?
                .text()
                .is_some_and(|s| s.eq_ignore_ascii_case("none"))
            {
                glam::Vec4::ZERO
            } else {
                parse_color_value(&LineStyleParseOptions::generic(builtin), value)?
            };
            super::state::update_plot_element_for_property(
                authority,
                state.figure,
                state.plot_index,
                |plot| {
                    if let runmat_plot::plots::figure::PlotElement::Bar(bar) = plot {
                        if let Some(line) = bar.baseline.as_mut() {
                            line.color = color;
                        }
                    }
                },
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        super::state::PlotChildHandleState::Bar(plot) => {
            apply_bar_property(authority, plot, key, value, builtin)
        }
        super::state::PlotChildHandleState::Stem(stem) => {
            apply_stem_property(authority, stem, key, value, builtin)
        }
        super::state::PlotChildHandleState::ErrorBar(errorbar) => {
            apply_errorbar_property(authority, errorbar, key, value, builtin)
        }
        super::state::PlotChildHandleState::Stairs(plot) => {
            apply_stairs_property(authority, plot, key, value, builtin)
        }
        super::state::PlotChildHandleState::Quiver(quiver) => {
            apply_quiver_property(authority, quiver, key, value, builtin)
        }
        super::state::PlotChildHandleState::Image(image) => {
            apply_image_property(authority, image, key, value, builtin)
        }
        super::state::PlotChildHandleState::Heatmap(heatmap) => {
            apply_heatmap_property(authority, handle, heatmap, key, value, builtin)
        }
        super::state::PlotChildHandleState::Binscatter(binscatter) => {
            apply_binscatter_property(authority, binscatter, key, value, builtin)
        }
        super::state::PlotChildHandleState::FunctionSurface(function_surface) => {
            apply_function_surface_property(authority, function_surface, key, value, builtin)
        }
        super::state::PlotChildHandleState::FunctionContour(function_contour) => {
            apply_function_contour_property(authority, function_contour, key, value, builtin)
        }
        super::state::PlotChildHandleState::Area(area) => {
            apply_area_property(authority, area, key, value, builtin)
        }
        super::state::PlotChildHandleState::Surface(plot) => {
            apply_surface_property(authority, plot, key, value, builtin)
        }
        super::state::PlotChildHandleState::Patch(plot) => {
            apply_patch_property(authority, plot, key, value, builtin)
        }
        super::state::PlotChildHandleState::Rectangle(plot) => {
            super::state::try_update_plot_element_for_property(
                authority,
                plot.figure,
                plot.plot_index,
                |elem| {
                    let runmat_plot::plots::figure::PlotElement::Patch(patch) = elem else {
                        return Err(plotting_error(builtin, "invalid rectangle handle"));
                    };
                    super::rectangle::update(patch, key, value, builtin)
                },
            )
            .map_err(|error| map_figure_error(builtin, error))?
        }
        super::state::PlotChildHandleState::Line3(plot) => {
            apply_line3_property(authority, plot, key, value, builtin)
        }
        super::state::PlotChildHandleState::Scatter3(plot) => {
            apply_scatter3_property(authority, plot, key, value, builtin)
        }
        super::state::PlotChildHandleState::Contour(plot) => {
            apply_contour_property(authority, plot, key, value, builtin)
        }
        super::state::PlotChildHandleState::ContourFill(plot) => {
            apply_contour_fill_property(authority, plot, key, value, builtin)
        }
        super::state::PlotChildHandleState::ConstantRegion(plot) => {
            super::state::try_update_plot_element_for_property(
                authority,
                plot.figure,
                plot.plot_index,
                |elem| {
                    let runmat_plot::plots::figure::PlotElement::ReferenceLine(line) = elem else {
                        return Err(plotting_error(builtin, "invalid region handle"));
                    };
                    super::regions::update(line, key, value, builtin)
                },
            )
            .map_err(|error| map_figure_error(builtin, error))?
        }
        super::state::PlotChildHandleState::ReferenceLine(plot) => {
            apply_reference_line_property(authority, plot, key, value, builtin)
        }
        super::state::PlotChildHandleState::Pie(plot) => {
            apply_pie_property(authority, plot, key, value, builtin)
        }
        super::state::PlotChildHandleState::Canvas { figure, id, .. } => {
            let snapshot = authority
                .figure_snapshot(*figure)
                .map_err(|e| map_figure_error(builtin, e))?;
            let mut a = snapshot
                .annotations
                .iter()
                .find(|a| a.id == *id)
                .cloned()
                .ok_or_else(|| plotting_error(builtin, "invalid annotation"))?;
            super::annotation::update(&mut a, key, value, builtin)?;
            super::state::update_canvas_shape(authority, *figure, a)
                .map_err(|e| map_figure_error(builtin, e))
        }
        super::state::PlotChildHandleState::Text(text) => {
            apply_world_text_property(authority, text, key, value, builtin)
        }
        super::state::PlotChildHandleState::TextScatter(textscatter) => {
            crate::builtins::plotting::textscatter::apply_textscatter_property_for_property(
                authority,
                handle,
                textscatter,
                key,
                value,
                builtin,
            )
        }
        super::state::PlotChildHandleState::WordCloud(wordcloud) => {
            crate::builtins::plotting::wordcloud::apply_wordcloud_property_for_property(
                authority, handle, wordcloud, key, value, builtin,
            )
        }
        super::state::PlotChildHandleState::BoxChart(_) => {
            if key != "boxfacecolor" {
                return Err(plotting_error(
                    builtin,
                    format!("unsupported boxchart property change {key}"),
                ));
            }
            let color = super::style::parse_color_value(
                &super::style::LineStyleParseOptions::generic(builtin),
                value,
            )?;
            super::state::set_box_face_color(authority, handle, color)
                .map_err(|err| map_figure_error(builtin, err))
        }
        super::state::PlotChildHandleState::StackedPlot(stacked) => {
            crate::builtins::plotting::stackedplot::apply_stackedplot_property_for_property(
                authority, handle, stacked, key, value, builtin,
            )
        }
    }
}

fn apply_plot_child_properties(
    authority: &super::state::PropertyMutationTarget,

    handle: f64,
    state: &super::state::PlotChildHandleState,
    args: crate::call::FunctionArgumentView<'_>,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let mut pairs = Vec::with_capacity(args.len() / 2);
    for pair in args.chunks_exact(2) {
        pairs.push((
            property_name(&pair[0], builtin)?,
            pair.get(1).expect("paired property value"),
        ));
    }
    match state {
        super::state::PlotChildHandleState::PolarCompassPlot(plot) => {
            apply_compass_properties(authority, plot, &pairs, builtin)
        }
        super::state::PlotChildHandleState::Line(plot) => {
            apply_line_properties(authority, plot, &pairs, builtin)
        }
        super::state::PlotChildHandleState::AnimatedLine(plot) => {
            apply_animated_line_properties(authority, plot, &pairs, builtin)
        }
        super::state::PlotChildHandleState::Line3(plot) => {
            apply_line3_properties(authority, plot, &pairs, builtin)
        }
        super::state::PlotChildHandleState::Histogram2(hist) => {
            apply_histogram2_properties(authority, hist, &pairs, builtin)
        }
        super::state::PlotChildHandleState::Scatter(plot)
        | super::state::PlotChildHandleState::Bubble(plot) => {
            apply_scatter_properties(authority, plot, &pairs, builtin)
        }
        super::state::PlotChildHandleState::Scatter3(plot) => {
            scatter3_data::apply(authority, plot, &pairs, builtin)
        }
        _ => {
            for (key, value) in pairs {
                if let Some(selection) = authority
                    .selection()
                    .map_err(|error| map_figure_error(builtin, error))?
                {
                    let snapshot = selection
                        .child_snapshot()
                        .map_err(|error| map_figure_error(builtin, error))?;
                    apply_plot_child_property(
                        authority,
                        handle,
                        &snapshot.child,
                        &key,
                        value,
                        builtin,
                    )?;
                } else {
                    apply_plot_child_property(authority, handle, state, &key, value, builtin)?;
                }
            }
            Ok(())
        }
    }
}

fn child_parent_handle(figure: FigureHandle, axes_index: usize) -> Value {
    Value::Num(super::state::encode_axes_handle(figure, axes_index))
}

fn child_base_struct(
    kind: &str,
    figure: FigureHandle,
    axes_index: usize,
) -> UnboundedStructValueBuilder {
    let mut st = UnboundedStructValueBuilder::new();
    st.insert("Type", Value::String(kind.into()));
    st.insert("Parent", child_parent_handle(figure, axes_index));
    st.insert("Children", handles_value(Vec::new()));
    st
}

fn figure_position_value(position: [f64; 4]) -> Value {
    Value::Tensor(Tensor::new(position.to_vec(), vec![1, 4]).expect("figure position vector"))
}

fn parse_figure_position(value: &Value, builtin: &'static str) -> BuiltinResult<[f64; 4]> {
    let values = match value {
        Value::Tensor(t)
            if tensor::tensor_element_len(t) == 4 && is_figure_position_vector_shape(t) =>
        {
            tensor::tensor_values_f64(t)
        }
        _ => {
            return Err(plotting_error(
                builtin,
                format!("{builtin}: Position must be a 4-element numeric vector"),
            ))
        }
    };
    let mut position = [0.0; 4];
    position.copy_from_slice(&values);
    if !position.iter().all(|value| value.is_finite()) {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: Position values must be finite"),
        ));
    }
    if position[2] <= 0.0 || position[3] <= 0.0 {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: Position width and height must be positive"),
        ));
    }
    Ok(position)
}

fn is_figure_position_vector_shape(tensor: &Tensor) -> bool {
    tensor.shape().len() <= 1
        || (tensor.shape().len() == 2 && (tensor.rows() == 1 || tensor.cols() == 1))
}

fn parse_plot_font_size(value: &Value, builtin: &'static str) -> BuiltinResult<f32> {
    let size = value_as_f64(value)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: FontSize must be numeric")))?;
    if !size.is_finite() || size <= 0.0 || size > MAX_AXES_FONT_SIZE_POINTS {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: FontSize must be a positive finite value no larger than {MAX_AXES_FONT_SIZE_POINTS}"),
        ));
    }
    Ok(size as f32)
}

fn parse_axes_units(
    value: ValidatedStyleValue<'_>,
    builtin: &'static str,
) -> BuiltinResult<String> {
    let units = value
        .text()
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: Units must be text")))?
        .trim()
        .to_ascii_lowercase();
    if matches!(
        units.as_str(),
        "normalized" | "pixels" | "inches" | "centimeters" | "points" | "characters"
    ) {
        Ok(units)
    } else {
        Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported axes Units `{units}`"),
        ))
    }
}

fn parse_axes_next_plot(
    value: ValidatedStyleValue<'_>,
    builtin: &'static str,
) -> BuiltinResult<AxesNextPlot> {
    value.text().and_then(|text| AxesNextPlot::parse(text.trim())).ok_or_else(|| {
        plotting_error(builtin, format!("{builtin}: NextPlot must be 'add', 'replacechildren', 'replace', or 'replaceall'"))
    })
}

fn text_position_value(position: glam::Vec3) -> Value {
    Value::Tensor(
        Tensor::new(
            vec![position.x as f64, position.y as f64, position.z as f64],
            vec![1, 3],
        )
        .expect("text position vector"),
    )
}

#[cfg(test)]
fn parse_text_position(value: &Value, builtin: &'static str) -> BuiltinResult<glam::Vec3> {
    match value {
        Value::Tensor(t) if matches!(tensor::tensor_element_len(t), 2 | 3) => {
            let data = tensor::tensor_values_f64(t);
            Ok(glam::Vec3::new(
                data[0] as f32,
                data[1] as f32,
                data.get(2).copied().unwrap_or(0.0) as f32,
            ))
        }
        _ => Err(plotting_error(
            builtin,
            format!("{builtin}: Position must be a 2-element or 3-element vector"),
        )),
    }
}

fn text_position_source(value: &Value, builtin: &'static str) -> BuiltinResult<NumericPlotData> {
    let tensor = Tensor::try_from(value).map_err(|err| {
        plotting_error(
            builtin,
            format!("{builtin}: Position must be a numeric vector: {err}"),
        )
    })?;
    if !matches!(tensor::tensor_element_len(&tensor), 2 | 3) {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: Position must be a 2-element or 3-element vector"),
        ));
    }
    let mut storage = tensor
        .into_numeric_storage()
        .map_err(|err| plotting_error(builtin, err))?;
    if storage.len() == 2 {
        let dtype = storage.numeric_dtype();
        let mut expanded = runmat_value::NumericStorage::zeros(dtype, 3);
        expanded
            .set_value(0, storage.value_at(0).expect("two-element position"))
            .map_err(|err| plotting_error(builtin, err))?;
        expanded
            .set_value(1, storage.value_at(1).expect("two-element position"))
            .map_err(|err| plotting_error(builtin, err))?;
        storage = expanded;
    }
    NumericPlotData::new(storage, vec![1, 3]).map_err(|err| plotting_error(builtin, err))
}

fn world_text_position_value(
    handle: &super::state::TextAnnotationHandleState,
    rendered: glam::Vec3,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    match handle.position_source.as_ref() {
        Some(source) => super::common::numeric_plot_data_value(source, builtin),
        None => Ok(text_position_value(rendered)),
    }
}

fn get_world_text_property(
    handle: &super::state::TextAnnotationHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let figure = source
        .figure(handle.figure)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid text figure")))?;
    let annotation = figure
        .axes_text_annotation(handle.axes_index, handle.annotation_index)
        .cloned()
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid text handle")))?;
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = child_base_struct("text", handle.figure, handle.axes_index);
            st.insert("String", Value::string(annotation.text.clone()));
            st.insert(
                "Position",
                world_text_position_value(handle, annotation.position, builtin)?,
            );
            if let Some(weight) = annotation.style.font_weight.clone() {
                st.insert("FontWeight", Value::string(weight));
            }
            if let Some(angle) = annotation.style.font_angle.clone() {
                st.insert("FontAngle", Value::string(angle));
            }
            if let Some(interpreter) = annotation.style.interpreter.clone() {
                st.insert("Interpreter", Value::string(interpreter));
            }
            if let Some(color) = annotation.style.color {
                st.insert("Color", rgb_triplet_value(color));
            }
            if let Some(font_size) = annotation.style.font_size {
                st.insert("FontSize", Value::Num(font_size as f64));
            }
            st.insert(
                "FontName",
                Value::string(
                    annotation
                        .style
                        .font_name
                        .clone()
                        .unwrap_or_else(|| "Helvetica".to_string()),
                ),
            );
            st.insert(
                "HorizontalAlignment",
                Value::string(
                    annotation
                        .style
                        .horizontal_alignment
                        .clone()
                        .unwrap_or_else(|| "left".to_string()),
                ),
            );
            st.insert(
                "VerticalAlignment",
                Value::string(
                    annotation
                        .style
                        .vertical_alignment
                        .clone()
                        .unwrap_or_else(|| "middle".to_string()),
                ),
            );
            st.insert(
                "Rotation",
                Value::Num(annotation.style.rotation.unwrap_or(0.)),
            );
            st.insert("Visible", Value::Bool(annotation.style.visible));
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("text".into())),
        Some("parent") => Ok(child_parent_handle(handle.figure, handle.axes_index)),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("rotation") => Ok(Value::Num(annotation.style.rotation.unwrap_or(0.))),
        Some("string") => Ok(Value::string(annotation.text)),
        Some("position") => world_text_position_value(handle, annotation.position, builtin),
        Some("fontweight") => Ok(annotation
            .style
            .font_weight
            .map(Value::string)
            .unwrap_or_else(|| Value::string(String::new()))),
        Some("fontangle") => Ok(annotation
            .style
            .font_angle
            .map(Value::string)
            .unwrap_or_else(|| Value::string(String::new()))),
        Some("interpreter") => Ok(annotation
            .style
            .interpreter
            .map(Value::string)
            .unwrap_or_else(|| Value::string(String::new()))),
        Some("color") => Ok(annotation
            .style
            .color
            .map(|c| rgb_triplet_value(c))
            .unwrap_or_else(|| Value::string(String::new()))),
        Some("fontsize") => Ok(Value::Num(
            annotation.style.font_size.unwrap_or_default() as f64
        )),
        Some("fontname") => Ok(Value::string(
            annotation
                .style
                .font_name
                .unwrap_or_else(|| "Helvetica".to_string()),
        )),
        Some("visible") => Ok(Value::Bool(annotation.style.visible)),
        // R2026a Text properties: HorizontalAlignment defaults to 'left' and
        // VerticalAlignment to 'middle'.
        Some("horizontalalignment") => Ok(Value::string(
            annotation
                .style
                .horizontal_alignment
                .unwrap_or_else(|| "left".to_string()),
        )),
        Some("verticalalignment") => Ok(Value::string(
            annotation
                .style
                .vertical_alignment
                .unwrap_or_else(|| "middle".to_string()),
        )),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported text property `{other}`"),
        )),
    }
}

fn apply_world_text_property(
    authority: &super::state::PropertyMutationTarget,

    handle: &super::state::TextAnnotationHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let figure = authority
        .figure_snapshot(handle.figure)
        .map_err(|err| map_figure_error(builtin, err))?;
    let annotation = figure
        .axes_text_annotation(handle.axes_index, handle.annotation_index)
        .cloned()
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid text handle")))?;
    let mut text = None;
    let mut position = None;
    let mut position_source = None;
    let mut style = annotation.style;
    match canonical_property_name(key).as_ref() {
        "string" => {
            text = Some(
                value_as_text_string(value)
                    .map_err(|source| {
                        crate::builtins::plotting::plotting_error_with_source(
                            builtin,
                            source.to_string(),
                            source,
                        )
                    })?
                    .ok_or_else(|| {
                        plotting_error(builtin, format!("{builtin}: String must be text"))
                    })?,
            );
        }
        "position" => {
            let source = text_position_source(value, builtin)?;
            let rendered = source.materialize_f64();
            position = Some(glam::Vec3::new(
                rendered[0] as f32,
                rendered[1] as f32,
                rendered[2] as f32,
            ));
            position_source = Some(source);
        }
        "rotation" => style.rotation = Some(finite_angle_from_value(value, builtin, "Rotation")?),
        other => apply_text_property(&mut text, &mut style, other, value, builtin)?,
    }
    super::state::set_text_annotation_properties_for_axes_for_property(
        authority,
        handle.figure,
        handle.axes_index,
        handle.annotation_index,
        text,
        position,
        Some(style),
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    if let Some(source) = position_source {
        super::state::update_text_annotation_position_source_for_property(
            authority,
            handle.figure,
            handle.axes_index,
            handle.annotation_index,
            source,
        )
        .map_err(|err| map_figure_error(builtin, err))?;
    }
    Ok(())
}

fn get_simple_plot_from_source<'a>(
    plot: &super::state::SimplePlotHandleState,
    builtin: &'static str,
    source: PropertyReadSource<'a>,
) -> BuiltinResult<Cow<'a, runmat_plot::plots::figure::PlotElement>> {
    let resolved = source
        .plot(plot.figure, plot.plot_index)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid plot handle")))?;
    Ok(resolved)
}

fn get_line_property(
    line_handle: &super::state::SimplePlotHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let plot = get_simple_plot_from_source(line_handle, builtin, source)?;
    let runmat_plot::plots::figure::PlotElement::Line(line) = plot.as_ref() else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid line handle"),
        ));
    };
    let (x_data, y_data) = line_xy_data_for_properties(line, builtin)?;
    line_property_with_data(line_handle, property, builtin, line, x_data, y_data)
}

fn line_x_value(
    line: &runmat_plot::plots::LinePlot,
    data: &NumericPlotData,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    use runmat_plot::plots::line::DateCoordinates;
    match line.datetime_x.as_deref() {
        None => Ok(numeric_plot_data_value(data)),
        Some(DateCoordinates::Civil {
            shape,
            format,
            serials,
        }) => {
            let tensor = runmat_value::Tensor::new(serials.clone(), shape.clone())
                .map_err(|e| plotting_error(builtin, e))?;
            crate::builtins::datetime::datetime_object_from_serial_tensor(
                None,
                tensor,
                format.clone(),
            )
        }
        Some(DateCoordinates::Zoned {
            shape,
            format,
            zone,
            instants,
        }) => {
            let mut output =
                runmat_value::zoned_datetime::ZonedArrayAllocation::new(instants.len());
            for (i, instant) in instants.iter().enumerate() {
                output.set(i, *instant);
            }
            let fields = output
                .finish(shape)
                .map_err(|e| plotting_error(builtin, e))?;
            let format = Value::string(format.clone());
            let zone = Value::string(zone.clone());
            let properties = fields.iter().map(|(name, v)| (*name, v)).chain([
                ("Format", &format),
                (runmat_types::standard::DATETIME_TIME_ZONE_PROPERTY, &zone),
            ]);
            let object = crate::execution::object::construct_object_from_borrowed_fields(
                None,
                runmat_types::standard::DATETIME.display_name(),
                properties,
            )?;
            Ok(object.into_value_and_lease().0)
        }
    }
}
fn line_property_with_data(
    line_handle: &super::state::SimplePlotHandleState,
    property: Option<&str>,
    builtin: &'static str,
    line: &runmat_plot::plots::LinePlot,
    x_data: NumericPlotData,
    y_data: NumericPlotData,
) -> BuiltinResult<Value> {
    if let SourcePropertyRead::Ready(value) =
        line_property_without_data(line_handle, property, builtin, line)?
    {
        return Ok(value);
    }
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = child_base_struct("line", line_handle.figure, line_handle.axes_index);
            if let Some(geo) = &line.geographic {
                st.insert("LatitudeData", numeric_plot_data_value(&geo.latitude));
                st.insert("LongitudeData", numeric_plot_data_value(&geo.longitude));
            }
            st.insert("XData", line_x_value(line, &x_data, builtin)?);
            st.insert("YData", numeric_plot_data_value(&y_data));
            st.insert("Color", rgb_triplet_value(line.color));
            st.insert("LineWidth", Value::Num(line.line_width as f64));
            st.insert(
                "LineStyle",
                Value::String(line_style_name(line.line_style).into()),
            );
            st.insert(
                "DisplayName",
                Value::string(line.label.clone().unwrap_or_default()),
            );
            st.insert(
                "HandleVisibility",
                Value::string(line.handle_visibility.clone()),
            );
            st.insert(
                "Visible",
                Value::String(if line.visible { "on" } else { "off" }.into()),
            );
            insert_line_marker_struct_props(&mut st, line.marker.as_ref());
            Ok(Value::Struct(st.finish()))
        }
        Some("xdata") => Ok(line_x_value(line, &x_data, builtin)?),
        Some("ydata") => Ok(numeric_plot_data_value(&y_data)),
        Some(name) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported line property `{name}`"),
        )),
    }
}

/// Metadata-only queries do not need access to resident source buffers.
enum SourcePropertyRead {
    Ready(Value),
    RequiresCoordinates,
}

fn line_property_without_data(
    line_handle: &super::state::SimplePlotHandleState,
    property: Option<&str>,
    builtin: &'static str,
    line: &runmat_plot::plots::LinePlot,
) -> BuiltinResult<SourcePropertyRead> {
    let value = match property.map(canonical_property_name).as_deref() {
        None | Some("xdata" | "ydata") => return Ok(SourcePropertyRead::RequiresCoordinates),
        Some("latitudedata" | "longitudedata") if line.geographic.is_some() => {
            let geo = line.geographic.as_ref().expect("checked geographic series");
            numeric_plot_data_value(
                if property.is_some_and(|name| name.eq_ignore_ascii_case("LatitudeData")) {
                    &geo.latitude
                } else {
                    &geo.longitude
                },
            )
        }
        Some("type") => Value::String("line".into()),
        Some("parent") => child_parent_handle(line_handle.figure, line_handle.axes_index),
        Some("children") => handles_value(Vec::new()),
        Some("color") => rgb_triplet_value(line.color),
        Some("linewidth") => Value::Num(line.line_width as f64),
        Some("linestyle") => Value::String(line_style_name(line.line_style).into()),
        Some("displayname") => Value::string(line.label.clone().unwrap_or_default()),
        Some("handlevisibility") => Value::string(line.handle_visibility.clone()),
        Some("visible") => Value::String(if line.visible { "on" } else { "off" }.into()),
        Some(name) => line_marker_property_value(&line.marker, name, builtin)?,
    };
    Ok(SourcePropertyRead::Ready(value))
}

fn get_animated_line_property(
    line_handle: &super::state::AnimatedLineHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let simple = animated_line_simple_state(line_handle);
    let plot = get_simple_plot_from_source(&simple, builtin, source)?;
    let property = property.map(canonical_property_name);
    match plot.as_ref() {
        runmat_plot::plots::figure::PlotElement::Line(line) => {
            let (x_data, y_data) = line_xy_data_for_properties(line, builtin)?;
            match property.as_deref() {
                None => {
                    let mut st = child_base_struct(
                        "animatedline",
                        line_handle.figure,
                        line_handle.axes_index,
                    );
                    st.insert("XData", numeric_plot_data_value(&x_data));
                    st.insert("YData", numeric_plot_data_value(&y_data));
                    st.insert("Color", rgb_triplet_value(line.color));
                    st.insert("LineWidth", Value::Num(line.line_width as f64));
                    st.insert(
                        "LineStyle",
                        Value::String(line_style_name(line.line_style).into()),
                    );
                    st.insert(
                        "DisplayName",
                        Value::string(line.label.clone().unwrap_or_default()),
                    );
                    st.insert(
                        "Visible",
                        Value::String(if line.visible { "on" } else { "off" }.into()),
                    );
                    st.insert(
                        "MaximumNumPoints",
                        animated_line_maximum_value(line_handle.maximum_num_points),
                    );
                    insert_line_marker_struct_props(&mut st, line.marker.as_ref());
                    Ok(Value::Struct(st.finish()))
                }
                Some("type") => Ok(Value::String("animatedline".into())),
                Some("parent") => Ok(child_parent_handle(
                    line_handle.figure,
                    line_handle.axes_index,
                )),
                Some("children") => Ok(handles_value(Vec::new())),
                Some("xdata") => Ok(numeric_plot_data_value(&x_data)),
                Some("ydata") => Ok(numeric_plot_data_value(&y_data)),
                Some("zdata") => Ok(tensor_from_vec(Vec::new())),
                Some("color") => Ok(rgb_triplet_value(line.color)),
                Some("linewidth") => Ok(Value::Num(line.line_width as f64)),
                Some("linestyle") => Ok(Value::String(line_style_name(line.line_style).into())),
                Some("displayname") => Ok(Value::string(line.label.clone().unwrap_or_default())),
                Some("visible") => Ok(Value::String(
                    if line.visible { "on" } else { "off" }.into(),
                )),
                Some("maximumnumpoints") => {
                    Ok(animated_line_maximum_value(line_handle.maximum_num_points))
                }
                Some(name) => line_marker_property_value(&line.marker, name, builtin),
            }
        }
        runmat_plot::plots::figure::PlotElement::Line3(line) => {
            let (x_data, y_data, z_data) = line_xyz_data_for_properties(line, builtin)?;
            match property.as_deref() {
                None => {
                    let mut st = child_base_struct(
                        "animatedline",
                        line_handle.figure,
                        line_handle.axes_index,
                    );
                    st.insert("XData", numeric_plot_data_value(&x_data));
                    st.insert("YData", numeric_plot_data_value(&y_data));
                    st.insert("ZData", numeric_plot_data_value(&z_data));
                    st.insert("Color", rgb_triplet_value(line.color));
                    st.insert("LineWidth", Value::Num(line.line_width as f64));
                    st.insert(
                        "LineStyle",
                        Value::String(line_style_name(line.line_style).into()),
                    );
                    st.insert(
                        "DisplayName",
                        Value::string(line.label.clone().unwrap_or_default()),
                    );
                    st.insert(
                        "Visible",
                        Value::String(if line.visible { "on" } else { "off" }.into()),
                    );
                    st.insert(
                        "MaximumNumPoints",
                        animated_line_maximum_value(line_handle.maximum_num_points),
                    );
                    Ok(Value::Struct(st.finish()))
                }
                Some("type") => Ok(Value::String("animatedline".into())),
                Some("parent") => Ok(child_parent_handle(
                    line_handle.figure,
                    line_handle.axes_index,
                )),
                Some("children") => Ok(handles_value(Vec::new())),
                Some("xdata") => Ok(numeric_plot_data_value(&x_data)),
                Some("ydata") => Ok(numeric_plot_data_value(&y_data)),
                Some("zdata") => Ok(numeric_plot_data_value(&z_data)),
                Some("color") => Ok(rgb_triplet_value(line.color)),
                Some("linewidth") => Ok(Value::Num(line.line_width as f64)),
                Some("linestyle") => Ok(Value::String(line_style_name(line.line_style).into())),
                Some("displayname") => Ok(Value::string(line.label.clone().unwrap_or_default())),
                Some("visible") => Ok(Value::String(
                    if line.visible { "on" } else { "off" }.into(),
                )),
                Some("maximumnumpoints") => {
                    Ok(animated_line_maximum_value(line_handle.maximum_num_points))
                }
                Some(other) => Err(plotting_error(
                    builtin,
                    format!("{builtin}: unsupported animatedline property `{other}`"),
                )),
            }
        }
        _ => Err(plotting_error(
            builtin,
            format!("{builtin}: invalid animatedline handle"),
        )),
    }
}

fn animated_line_maximum_value(maximum: Option<usize>) -> Value {
    match maximum {
        Some(value) => Value::Num(value as f64),
        None => Value::Num(f64::INFINITY),
    }
}

fn animated_line_simple_state(
    line_handle: &super::state::AnimatedLineHandleState,
) -> super::state::SimplePlotHandleState {
    super::state::SimplePlotHandleState {
        figure: line_handle.figure,
        axes_index: line_handle.axes_index,
        plot_index: line_handle.plot_index,
    }
}

fn get_reference_line_property(
    line_handle: &super::state::SimplePlotHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let plot = get_simple_plot_from_source(line_handle, builtin, source)?;
    let runmat_plot::plots::figure::PlotElement::ReferenceLine(line) = plot.as_ref() else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid reference line handle"),
        ));
    };
    if let Some(region) = line.region {
        let mut st =
            child_base_struct("constantregion", line_handle.figure, line_handle.axes_index);
        let axis = match line.orientation {
            runmat_plot::plots::ReferenceLineOrientation::Vertical => "x",
            runmat_plot::plots::ReferenceLineOrientation::Horizontal => "y",
        };
        st.insert("InterceptAxis", Value::String(axis.into()));
        st.insert(
            "Layer",
            Value::String(if region.top { "top" } else { "bottom" }.into()),
        );
        st.insert(
            "Value",
            Value::Tensor(Tensor::new(region.bounds.to_vec(), vec![1, 2]).expect("region bounds")),
        );
        st.insert(
            "FaceColor",
            if region.face {
                rgb_triplet_value(line.color)
            } else {
                Value::String("none".into())
            },
        );
        st.insert(
            "EdgeColor",
            match region.edge {
                Some([r, g, b]) => rgb_triplet_value(glam::Vec4::new(r, g, b, 1.)),
                None => Value::String("none".into()),
            },
        );
        st.insert("FaceAlpha", Value::Num(line.color.w as f64));
        st.insert("EdgeAlpha", Value::Num(region.edge_alpha as f64));
        st.insert("LineWidth", Value::Num(line.line_width as f64));
        st.insert(
            "LineStyle",
            Value::String(line_style_name(line.line_style).into()),
        );
        st.insert(
            "DisplayName",
            Value::string(line.display_name.clone().unwrap_or_default()),
        );
        st.insert("Visible", Value::String(on_off(line.visible).into()));
        let props = st.finish();
        if let Some(name) = property {
            let key = canonical_property_name(name);
            return props
                .fields
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(&key))
                .map(|(_, v)| v.clone())
                .ok_or_else(|| plotting_error(builtin, format!("unknown region property {name}")));
        }
        return Ok(Value::Struct(props));
    }
    let orientation = match line.orientation {
        runmat_plot::plots::ReferenceLineOrientation::Vertical => "vertical",
        runmat_plot::plots::ReferenceLineOrientation::Horizontal => "horizontal",
    };
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st =
                child_base_struct("constantline", line_handle.figure, line_handle.axes_index);
            st.insert("Value", Value::Num(line.value));
            st.insert("Orientation", Value::String(orientation.into()));
            st.insert("Color", rgb_triplet_value(line.color));
            st.insert("LineWidth", Value::Num(line.line_width as f64));
            st.insert(
                "LineStyle",
                Value::String(line_style_name(line.line_style).into()),
            );
            st.insert(
                "Label",
                Value::string(line.label.clone().unwrap_or_default()),
            );
            st.insert(
                "LabelOrientation",
                Value::string(line.label_orientation.clone()),
            );
            st.insert(
                "DisplayName",
                Value::string(line.display_name.clone().unwrap_or_default()),
            );
            st.insert(
                "Visible",
                Value::String(if line.visible { "on" } else { "off" }.into()),
            );
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("constantline".into())),
        Some("parent") => Ok(child_parent_handle(
            line_handle.figure,
            line_handle.axes_index,
        )),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("value") => Ok(Value::Num(line.value)),
        Some("orientation") => Ok(Value::String(orientation.into())),
        Some("color") => Ok(rgb_triplet_value(line.color)),
        Some("linewidth") => Ok(Value::Num(line.line_width as f64)),
        Some("linestyle") => Ok(Value::String(line_style_name(line.line_style).into())),
        Some("label") => Ok(Value::string(line.label.clone().unwrap_or_default())),
        Some("labelorientation") => Ok(Value::string(line.label_orientation.clone())),
        Some("displayname") => Ok(Value::string(
            line.display_name.as_deref().unwrap_or_default().to_owned(),
        )),
        Some("visible") => Ok(Value::String(
            if line.visible { "on" } else { "off" }.into(),
        )),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported reference line property `{other}`"),
        )),
    }
}

fn get_stairs_property(
    stairs_handle: &super::state::SimplePlotHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let plot = get_simple_plot_from_source(stairs_handle, builtin, source)?;
    let runmat_plot::plots::figure::PlotElement::Stairs(stairs) = plot.as_ref() else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid stairs handle"),
        ));
    };
    let x_data = stairs
        .x_source
        .as_ref()
        .map(numeric_plot_data_value)
        .unwrap_or_else(|| tensor_from_vec(stairs.x.clone()));
    let y_data = stairs
        .y_source
        .as_ref()
        .map(numeric_plot_data_value)
        .unwrap_or_else(|| tensor_from_vec(stairs.y.clone()));
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st =
                child_base_struct("stairs", stairs_handle.figure, stairs_handle.axes_index);
            st.insert("XData", x_data.clone());
            st.insert("YData", y_data.clone());
            st.insert("Color", rgb_triplet_value(stairs.color));
            st.insert("LineWidth", Value::Num(stairs.line_width as f64));
            st.insert(
                "LineStyle",
                Value::String(line_style_name(stairs.line_style).into()),
            );
            if let Some(label) = stairs.label.clone() {
                st.insert("DisplayName", Value::string(label));
            }
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("stairs".into())),
        Some("parent") => Ok(child_parent_handle(
            stairs_handle.figure,
            stairs_handle.axes_index,
        )),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("xdata") => Ok(x_data),
        Some("ydata") => Ok(y_data),
        Some("color") => Ok(rgb_triplet_value(stairs.color)),
        Some("linewidth") => Ok(Value::Num(stairs.line_width as f64)),
        Some("linestyle") => Ok(Value::String(line_style_name(stairs.line_style).into())),
        Some("displayname") => Ok(Value::string(stairs.label.clone().unwrap_or_default())),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported stairs property `{other}`"),
        )),
    }
}

fn get_scatter_property(
    scatter_handle: &super::state::SimplePlotHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let plot = get_simple_plot_from_source(scatter_handle, builtin, source)?;
    let runmat_plot::plots::figure::PlotElement::Scatter(scatter) = plot.as_ref() else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid scatter handle"),
        ));
    };
    let (x_data, y_data) = scatter_xy_data_for_properties(scatter, builtin)?;
    scatter_property_with_data(scatter_handle, property, builtin, scatter, x_data, y_data)
}

fn scatter_property_with_data(
    scatter_handle: &super::state::SimplePlotHandleState,
    property: Option<&str>,
    builtin: &'static str,
    scatter: &runmat_plot::plots::ScatterPlot,
    x_data: NumericPlotData,
    y_data: NumericPlotData,
) -> BuiltinResult<Value> {
    if let SourcePropertyRead::Ready(value) =
        scatter_property_without_data(scatter_handle, property, builtin, scatter)?
    {
        return Ok(value);
    }
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = child_base_struct(
                scatter.chart_type(),
                scatter_handle.figure,
                scatter_handle.axes_index,
            );
            st.insert("XData", numeric_plot_data_value(&x_data));
            st.insert("YData", numeric_plot_data_value(&y_data));
            if let Some(theta) = scatter.theta_data.clone() {
                st.insert("ThetaData", tensor_from_vec(theta));
            }
            if let Some(r) = scatter.r_data.clone() {
                st.insert("RData", tensor_from_vec(r));
            }
            st.insert(
                "Marker",
                Value::String(marker_style_name(scatter.marker_style).into()),
            );
            st.insert("SizeData", scatter_size_data_value(scatter));
            st.insert("CData", scatter_color_data(scatter));
            st.insert("MarkerFaceAlpha", Value::Num(scatter.color.w as f64));
            st.insert("MarkerEdgeAlpha", Value::Num(scatter.edge_color.w as f64));
            st.insert("Visible", Value::string(on_off(scatter.visible)));
            st.insert("MarkerFaceColor", rgb_triplet_value(scatter.color));
            st.insert("MarkerEdgeColor", rgb_triplet_value(scatter.edge_color));
            st.insert("LineWidth", Value::Num(scatter.edge_thickness as f64));
            if let Some(label) = scatter.label.clone() {
                st.insert("DisplayName", Value::string(label));
            }
            Ok(Value::Struct(st.finish()))
        }
        Some("xdata") => Ok(numeric_plot_data_value(&x_data)),
        Some("ydata") => Ok(numeric_plot_data_value(&y_data)),
        Some("thetadata") => Ok(tensor_from_vec(scatter.theta_data.clone().unwrap_or_else(
            || cartesian_theta(&x_data.materialize_f64(), &y_data.materialize_f64()),
        ))),
        Some("rdata") => Ok(tensor_from_vec(scatter.r_data.clone().unwrap_or_else(
            || cartesian_radius(&x_data.materialize_f64(), &y_data.materialize_f64()),
        ))),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported scatter property `{other}`"),
        )),
    }
}

fn rgb_rows(colors: &[glam::Vec4]) -> Value {
    let data = (0..3)
        .flat_map(|channel| colors.iter().map(move |c| c[channel] as f64))
        .collect();
    Value::Tensor(Tensor::new(data, vec![colors.len(), 3]).expect("RGB rows"))
}

fn scatter_color_data(scatter: &runmat_plot::plots::ScatterPlot) -> Value {
    if let Some(values) = &scatter.color_values {
        return Value::Tensor(
            Tensor::new(values.clone(), vec![values.len(), 1]).expect("scalar color column"),
        );
    }
    if let Some(colors) = &scatter.per_point_colors {
        return rgb_rows(colors);
    }
    rgb_triplet_value(scatter.color)
}
fn scatter_property_without_data(
    scatter_handle: &super::state::SimplePlotHandleState,
    property: Option<&str>,
    builtin: &'static str,
    scatter: &runmat_plot::plots::ScatterPlot,
) -> BuiltinResult<SourcePropertyRead> {
    let value = match property.map(canonical_property_name).as_deref() {
        None | Some("xdata" | "ydata") => return Ok(SourcePropertyRead::RequiresCoordinates),
        Some("thetadata") if scatter.theta_data.is_none() => {
            return Ok(SourcePropertyRead::RequiresCoordinates)
        }
        Some("rdata") if scatter.r_data.is_none() => {
            return Ok(SourcePropertyRead::RequiresCoordinates)
        }
        Some("type") => Value::String(scatter.chart_type().into()),
        Some("parent") => child_parent_handle(scatter_handle.figure, scatter_handle.axes_index),
        Some("children") => handles_value(Vec::new()),
        Some("thetadata") => tensor_from_vec(scatter.theta_data.clone().unwrap_or_default()),
        Some("rdata") => tensor_from_vec(scatter.r_data.clone().unwrap_or_default()),
        Some("marker") => Value::String(marker_style_name(scatter.marker_style).into()),
        Some("sizedata") => scatter_size_data_value(scatter),
        Some("colordata") => scatter_color_data(scatter),
        Some("markerfacealpha") => Value::Num(scatter.color.w as f64),
        Some("markeredgealpha") => Value::Num(scatter.edge_color.w as f64),
        Some("visible") => Value::string(on_off(scatter.visible)),
        Some("markerfacecolor") => rgb_triplet_value(scatter.color),
        Some("markeredgecolor") => rgb_triplet_value(scatter.edge_color),
        Some("linewidth") => Value::Num(scatter.edge_thickness as f64),
        Some("displayname") => Value::string(scatter.label.clone().unwrap_or_default()),
        Some(other) => {
            return Err(plotting_error(
                builtin,
                format!("{builtin}: unsupported scatter property `{other}`"),
            ))
        }
    };
    Ok(SourcePropertyRead::Ready(value))
}

fn get_bar_property(
    bar_handle: &super::state::SimplePlotHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let plot = get_simple_plot_from_source(bar_handle, builtin, source)?;
    let runmat_plot::plots::figure::PlotElement::Bar(bar) = plot.as_ref() else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid bar handle"),
        ));
    };
    bar_property_with_values(bar_handle, property, builtin, bar, bar.values())
}

fn bar_property_with_values(
    bar_handle: &super::state::SimplePlotHandleState,
    property: Option<&str>,
    builtin: &'static str,
    bar: &runmat_plot::plots::BarChart,
    values: Option<&[f64]>,
) -> BuiltinResult<Value> {
    let baseline = || {
        if bar.baseline.is_none() && bar.series_offset == 0 {
            return empty_handle_value();
        }
        super::state::bar_baseline_handle(bar_handle, bar.series_offset)
            .map(Value::Num)
            .unwrap_or_else(empty_handle_value)
    };
    let x = || {
        tensor_from_vec(if let Some(positions) = bar.positions() {
            positions.to_vec()
        } else if let Some(edges) = bar.histogram_bin_edges() {
            edges.windows(2).map(|e| e[0].midpoint(e[1])).collect()
        } else {
            (1..=bar.bar_count()).map(|i| i as f64).collect()
        })
    };
    let y = || {
        values.map(|v| tensor_from_vec(v.to_vec())).ok_or_else(|| {
            plotting_error(
                builtin,
                format!("{builtin}: bar source data requires async property access"),
            )
        })
    };
    let face = || {
        if bar.per_bar_colors().is_some() {
            Value::from("flat")
        } else {
            rgb_triplet_value(bar.color)
        }
    };
    let edge = || {
        bar.outline_color
            .map(rgb_triplet_value)
            .unwrap_or_else(|| Value::from("none"))
    };
    let colors = || {
        bar.per_bar_colors()
            .map(rgb_rows)
            .unwrap_or_else(|| rgb_rows(&vec![bar.color; bar.bar_count()]))
    };
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = child_base_struct("bar", bar_handle.figure, bar_handle.axes_index);
            st.insert("BaseLine", baseline());
            st.insert("FaceColor", face());
            st.insert("EdgeColor", edge());
            st.insert("CData", colors());
            st.insert("LineStyle", Value::from(line_style_name(bar.outline_style)));
            st.insert("XData", x());
            st.insert("YData", y()?);
            st.insert("BarWidth", Value::Num(bar.bar_width as f64));
            if let Some(label) = bar.label.clone() {
                st.insert("DisplayName", Value::string(label));
            }
            Ok(Value::Struct(st.finish()))
        }
        Some("baseline") => Ok(baseline()),
        Some("type") => Ok(Value::String("bar".into())),
        Some("parent") => Ok(child_parent_handle(
            bar_handle.figure,
            bar_handle.axes_index,
        )),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("facecolor") | Some("color") => Ok(face()),
        Some("edgecolor") => Ok(edge()),
        Some("colordata") => Ok(colors()),
        Some("linestyle") => Ok(Value::from(line_style_name(bar.outline_style))),
        Some("xdata") => Ok(x()),
        Some("ydata") => y(),
        Some("barwidth") => Ok(Value::Num(bar.bar_width as f64)),
        Some("displayname") => Ok(Value::string(bar.label.clone().unwrap_or_default())),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported bar property `{other}`"),
        )),
    }
}

fn get_surface_property(
    surface_handle: &super::state::SimplePlotHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let plot = get_simple_plot_from_source(surface_handle, builtin, source)?;
    let runmat_plot::plots::figure::PlotElement::Surface(surface) = plot.as_ref() else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid surface handle"),
        ));
    };
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st =
                child_base_struct("surface", surface_handle.figure, surface_handle.axes_index);
            st.insert("XData", surface_x_data_value(surface));
            st.insert("YData", surface_y_data_value(surface));
            st.insert("ZData", surface_z_data_value(surface));
            st.insert("CData", surface_c_data_value(surface));
            st.insert(
                "CDataMapping",
                Value::String(surface_color_mapping_name(surface.color_mapping).into()),
            );
            st.insert("FaceAlpha", Value::Num(surface.alpha as f64));
            st.insert("FaceColor", surface_face_color_value(surface));
            st.insert("EdgeColor", surface_edge_color_value(surface));
            st.insert(
                "Shading",
                Value::String(surface_shading_name(surface.shading_mode).into()),
            );
            st.insert(
                "Lighting",
                Value::String(surface_lighting_name(surface.lighting_enabled).into()),
            );
            st.insert("Visible", Value::Bool(surface.visible));
            st.insert(
                "DisplayName",
                Value::string(surface.label.clone().unwrap_or_default()),
            );
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("surface".into())),
        Some("parent") => Ok(child_parent_handle(
            surface_handle.figure,
            surface_handle.axes_index,
        )),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("xdata") => Ok(surface_x_data_value(surface)),
        Some("ydata") => Ok(surface_y_data_value(surface)),
        Some("zdata") => Ok(surface_z_data_value(surface)),
        Some("colordata") => Ok(surface_c_data_value(surface)),
        Some("cdatamapping") => Ok(Value::String(
            surface_color_mapping_name(surface.color_mapping).into(),
        )),
        Some("facealpha") => Ok(Value::Num(surface.alpha as f64)),
        Some("facecolor") | Some("color") => Ok(surface_face_color_value(surface)),
        Some("edgecolor") => Ok(surface_edge_color_value(surface)),
        Some("shading") => Ok(Value::String(
            surface_shading_name(surface.shading_mode).into(),
        )),
        Some("lighting") => Ok(Value::String(
            surface_lighting_name(surface.lighting_enabled).into(),
        )),
        Some("visible") => Ok(Value::Bool(surface.visible)),
        Some("displayname") => Ok(Value::string(surface.label.clone().unwrap_or_default())),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported surface property `{other}`"),
        )),
    }
}

fn get_function_surface_property(
    function_surface: &super::state::FunctionSurfaceHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let surface_handle = super::state::SimplePlotHandleState {
        figure: function_surface.figure,
        axes_index: function_surface.axes_index,
        plot_index: function_surface.plot_index,
    };
    let plot = get_simple_plot_from_source(&surface_handle, builtin, source)?;
    let runmat_plot::plots::figure::PlotElement::Surface(surface) = plot.as_ref() else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid function surface handle"),
        ));
    };
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = child_base_struct(
                "functionsurface",
                function_surface.figure,
                function_surface.axes_index,
            );
            insert_function_surface_metadata(&mut st, function_surface, builtin)?;
            st.insert("XData", surface_x_data_value(surface));
            st.insert("YData", surface_y_data_value(surface));
            st.insert("ZData", surface_z_data_value(surface));
            st.insert("FaceAlpha", Value::Num(surface.alpha as f64));
            st.insert("FaceColor", surface_face_color_value(surface));
            st.insert("EdgeColor", surface_edge_color_value(surface));
            st.insert(
                "Shading",
                Value::String(surface_shading_name(surface.shading_mode).into()),
            );
            st.insert(
                "Lighting",
                Value::String(surface_lighting_name(surface.lighting_enabled).into()),
            );
            st.insert("Visible", Value::Bool(surface.visible));
            st.insert(
                "DisplayName",
                Value::string(surface.label.clone().unwrap_or_default()),
            );
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("functionsurface".into())),
        Some("parent") => Ok(child_parent_handle(
            function_surface.figure,
            function_surface.axes_index,
        )),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("function") => match &function_surface.function {
            super::state::FunctionSurfaceFunctionState::Explicit(function) => {
                function_surface_function_value(function, builtin)
            }
            super::state::FunctionSurfaceFunctionState::Parametric { .. } => Err(plotting_error(
                builtin,
                format!(
                    "{builtin}: parametric function surfaces use XFunction/YFunction/ZFunction"
                ),
            )),
        },
        Some("xfunction") => match &function_surface.function {
            super::state::FunctionSurfaceFunctionState::Parametric { x, .. } => {
                function_surface_function_value(x, builtin)
            }
            super::state::FunctionSurfaceFunctionState::Explicit(_) => Err(plotting_error(
                builtin,
                format!("{builtin}: non-parametric function surfaces use Function"),
            )),
        },
        Some("yfunction") => match &function_surface.function {
            super::state::FunctionSurfaceFunctionState::Parametric { y, .. } => {
                function_surface_function_value(y, builtin)
            }
            super::state::FunctionSurfaceFunctionState::Explicit(_) => Err(plotting_error(
                builtin,
                format!("{builtin}: non-parametric function surfaces use Function"),
            )),
        },
        Some("zfunction") => match &function_surface.function {
            super::state::FunctionSurfaceFunctionState::Parametric { z, .. } => {
                function_surface_function_value(z, builtin)
            }
            super::state::FunctionSurfaceFunctionState::Explicit(_) => Err(plotting_error(
                builtin,
                format!("{builtin}: non-parametric function surfaces use Function"),
            )),
        },
        Some("meshdensity") => Ok(Value::Num(function_surface.mesh_density as f64)),
        Some("xrange") => Ok(tensor_from_vec(vec![
            function_surface.x_range.0,
            function_surface.x_range.1,
        ])),
        Some("yrange") => Ok(tensor_from_vec(vec![
            function_surface.y_range.0,
            function_surface.y_range.1,
        ])),
        Some("xdata") => Ok(surface_x_data_value(surface)),
        Some("ydata") => Ok(surface_y_data_value(surface)),
        Some("zdata") => Ok(surface_z_data_value(surface)),
        Some("facealpha") => Ok(Value::Num(surface.alpha as f64)),
        Some("facecolor") | Some("color") => Ok(surface_face_color_value(surface)),
        Some("edgecolor") => Ok(surface_edge_color_value(surface)),
        Some("shading") => Ok(Value::String(
            surface_shading_name(surface.shading_mode).into(),
        )),
        Some("lighting") => Ok(Value::String(
            surface_lighting_name(surface.lighting_enabled).into(),
        )),
        Some("visible") => Ok(Value::Bool(surface.visible)),
        Some("displayname") => Ok(Value::string(surface.label.clone().unwrap_or_default())),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported functionsurface property `{other}`"),
        )),
    }
}

fn insert_function_surface_metadata(
    st: &mut UnboundedStructValueBuilder,
    function_surface: &super::state::FunctionSurfaceHandleState,
    builtin: &'static str,
) -> BuiltinResult<()> {
    st.insert(
        "MeshDensity",
        Value::Num(function_surface.mesh_density as f64),
    );
    st.insert(
        "XRange",
        tensor_from_vec(vec![function_surface.x_range.0, function_surface.x_range.1]),
    );
    st.insert(
        "YRange",
        tensor_from_vec(vec![function_surface.y_range.0, function_surface.y_range.1]),
    );
    match &function_surface.function {
        super::state::FunctionSurfaceFunctionState::Explicit(function) => {
            st.insert(
                "Function",
                function_surface_function_value(function, builtin)?,
            );
        }
        super::state::FunctionSurfaceFunctionState::Parametric { x, y, z } => {
            st.insert("XFunction", function_surface_function_value(x, builtin)?);
            st.insert("YFunction", function_surface_function_value(y, builtin)?);
            st.insert("ZFunction", function_surface_function_value(z, builtin)?);
        }
    }
    Ok(())
}

fn function_surface_function_value(
    function: &super::state::FunctionSurfaceFunctionRef,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    Ok(match function {
        super::state::FunctionSurfaceFunctionRef::FunctionHandle(name) => {
            Value::function_handle(name.clone())
        }
        super::state::FunctionSurfaceFunctionRef::ExternalFunctionHandle(name) => {
            Value::external_function_handle(name.clone())
        }
        super::state::FunctionSurfaceFunctionRef::MethodFunctionHandle(name) => {
            Value::method_function_handle(name.clone())
        }
        super::state::FunctionSurfaceFunctionRef::OwnedCallable(token) => {
            return super::state::callbacks::resolve(token, builtin);
        }
    })
}

fn get_function_contour_property(
    function_contour: &super::state::FunctionContourHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let contour_handle = super::state::SimplePlotHandleState {
        figure: function_contour.figure,
        axes_index: function_contour.axes_index,
        plot_index: function_contour.plot_index,
    };
    let plot = get_simple_plot_from_source(&contour_handle, builtin, source)?;
    let runmat_plot::plots::figure::PlotElement::Contour(contour) = plot.as_ref() else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid function contour handle"),
        ));
    };
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = child_base_struct(
                "functioncontour",
                function_contour.figure,
                function_contour.axes_index,
            );
            st.insert(
                "Function",
                function_surface_function_value(&function_contour.function, builtin)?,
            );
            st.insert(
                "MeshDensity",
                Value::Num(function_contour.mesh_density as f64),
            );
            st.insert(
                "XRange",
                tensor_from_vec(vec![function_contour.x_range.0, function_contour.x_range.1]),
            );
            st.insert(
                "YRange",
                tensor_from_vec(vec![function_contour.y_range.0, function_contour.y_range.1]),
            );
            st.insert("Fill", Value::Bool(function_contour.fill));
            st.insert("LineWidth", Value::Num(contour.line_width as f64));
            st.insert(
                "DisplayName",
                Value::string(contour.label.clone().unwrap_or_default()),
            );
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("functioncontour".into())),
        Some("parent") => Ok(child_parent_handle(
            function_contour.figure,
            function_contour.axes_index,
        )),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("function") => function_surface_function_value(&function_contour.function, builtin),
        Some("meshdensity") => Ok(Value::Num(function_contour.mesh_density as f64)),
        Some("xrange") => Ok(tensor_from_vec(vec![
            function_contour.x_range.0,
            function_contour.x_range.1,
        ])),
        Some("yrange") => Ok(tensor_from_vec(vec![
            function_contour.y_range.0,
            function_contour.y_range.1,
        ])),
        Some("fill") => Ok(Value::Bool(function_contour.fill)),
        Some("linewidth") => Ok(Value::Num(contour.line_width as f64)),
        Some("displayname") => Ok(Value::string(contour.label.clone().unwrap_or_default())),
        Some("zdata") => Ok(Value::Num(contour.base_z as f64)),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported functioncontour property `{other}`"),
        )),
    }
}

fn get_patch_property(
    patch_handle: &super::state::SimplePlotHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let plot = get_simple_plot_from_source(patch_handle, builtin, source)?;
    let runmat_plot::plots::figure::PlotElement::Patch(patch) = plot.as_ref() else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid patch handle"),
        ));
    };
    if let Some((position, curvature)) = patch.rectangle_geometry() {
        let fields = [
            ("Position", tensor_from_vec(position.to_vec())),
            ("Curvature", tensor_from_vec(curvature.to_vec())),
            (
                "FaceColor",
                patch_color_property(patch.face_color_mode(), patch.face_color()),
            ),
            (
                "EdgeColor",
                patch_edge_color_property(patch.edge_color_mode(), patch.edge_color()),
            ),
            ("LineWidth", Value::Num(patch.line_width() as f64)),
            ("FaceAlpha", Value::Num(patch.face_alpha() as f64)),
            ("EdgeAlpha", Value::Num(patch.edge_alpha() as f64)),
            ("Visible", Value::Bool(patch.is_visible())),
            (
                "DisplayName",
                Value::string(patch.label().unwrap_or_default().to_owned()),
            ),
        ];
        let Some(property) = property else {
            let mut st =
                child_base_struct("rectangle", patch_handle.figure, patch_handle.axes_index);
            for (key, value) in fields {
                st.insert(key, value);
            }
            return Ok(Value::Struct(st.finish()));
        };
        let key = canonical_property_name(property);
        return match key.as_ref() {
            "type" => Ok(Value::string("rectangle")),
            "parent" => Ok(child_parent_handle(
                patch_handle.figure,
                patch_handle.axes_index,
            )),
            "children" => Ok(handles_value(Vec::new())),
            _ => fields
                .into_iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(&key))
                .map(|(_, v)| v)
                .ok_or_else(|| {
                    plotting_error(builtin, format!("unsupported rectangle property {key}"))
                }),
        };
    }
    let (source_x, source_y, source_z, source_c, source_faces, source_vertices) =
        patch.source_data();
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = child_base_struct("patch", patch_handle.figure, patch_handle.axes_index);
            st.insert(
                "Faces",
                source_faces
                    .map(numeric_plot_data_value)
                    .unwrap_or_else(|| faces_tensor(patch.faces())),
            );
            st.insert(
                "Vertices",
                source_vertices
                    .map(numeric_plot_data_value)
                    .unwrap_or_else(|| vertices_tensor(patch.vertices())),
            );
            st.insert("XData", patch_source_or_vertices(source_x, patch, 0));
            st.insert("YData", patch_source_or_vertices(source_y, patch, 1));
            st.insert("ZData", patch_source_or_vertices(source_z, patch, 2));
            let colors = source_c
                .map(patch_data_value)
                .unwrap_or_else(|| Value::Tensor(Tensor::zeros(vec![0, 0])));
            st.insert("CData", colors.clone());
            st.insert("FaceVertexCData", colors);
            st.insert(
                "CDataMapping",
                Value::String(surface_color_mapping_name(patch.color_mapping()).into()),
            );
            st.insert(
                "FaceColor",
                patch_color_property(patch.face_color_mode(), patch.face_color()),
            );
            st.insert(
                "EdgeColor",
                patch_edge_color_property(patch.edge_color_mode(), patch.edge_color()),
            );
            st.insert("FaceAlpha", Value::Num(patch.face_alpha() as f64));
            st.insert("EdgeAlpha", Value::Num(patch.edge_alpha() as f64));
            st.insert("LineWidth", Value::Num(patch.line_width() as f64));
            st.insert("Visible", Value::Bool(patch.is_visible()));
            if let Some(label) = patch.label() {
                st.insert("DisplayName", Value::string(label.to_string()));
            }
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("patch".into())),
        Some("parent") => Ok(child_parent_handle(
            patch_handle.figure,
            patch_handle.axes_index,
        )),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("faces") => Ok(source_faces
            .map(numeric_plot_data_value)
            .unwrap_or_else(|| faces_tensor(patch.faces()))),
        Some("vertices") => Ok(source_vertices
            .map(numeric_plot_data_value)
            .unwrap_or_else(|| vertices_tensor(patch.vertices()))),
        Some("xdata") => Ok(patch_source_or_vertices(source_x, patch, 0)),
        Some("ydata") => Ok(patch_source_or_vertices(source_y, patch, 1)),
        Some("zdata") => Ok(patch_source_or_vertices(source_z, patch, 2)),
        Some("cdata") | Some("colordata") | Some("facevertexcdata") => Ok(source_c
            .map(patch_data_value)
            .unwrap_or_else(|| Value::Tensor(Tensor::zeros(vec![0, 0])))),
        Some("cdatamapping") => Ok(Value::String(
            surface_color_mapping_name(patch.color_mapping()).into(),
        )),
        Some("facecolor") | Some("color") => Ok(patch_color_property(
            patch.face_color_mode(),
            patch.face_color(),
        )),
        Some("edgecolor") => Ok(patch_edge_color_property(
            patch.edge_color_mode(),
            patch.edge_color(),
        )),
        Some("facealpha") => Ok(Value::Num(patch.face_alpha() as f64)),
        Some("edgealpha") => Ok(Value::Num(patch.edge_alpha() as f64)),
        Some("linewidth") => Ok(Value::Num(patch.line_width() as f64)),
        Some("displayname") => Ok(Value::string(patch.label().unwrap_or_default().to_string())),
        Some("visible") => Ok(Value::Bool(patch.is_visible())),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported patch property `{other}`"),
        )),
    }
}

fn patch_source_or_vertices(
    source: Option<&NumericPlotData>,
    patch: &runmat_plot::plots::PatchPlot,
    component: usize,
) -> Value {
    source.map(patch_data_value).unwrap_or_else(|| {
        tensor_from_vec(
            patch
                .vertices()
                .iter()
                .map(|point| match component {
                    0 => point.x as f64,
                    1 => point.y as f64,
                    _ => point.z as f64,
                })
                .collect(),
        )
    })
}

fn patch_data_value(data: &NumericPlotData) -> Value {
    numeric_plot_data_value(data)
}

fn get_line3_property(
    line_handle: &super::state::SimplePlotHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let plot = get_simple_plot_from_source(line_handle, builtin, source)?;
    let runmat_plot::plots::figure::PlotElement::Line3(line) = plot.as_ref() else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid plot3 handle"),
        ));
    };
    let data = if line3_property_needs_data(property) {
        Some(line_xyz_data_for_properties(line, builtin)?)
    } else {
        None
    };
    line3_property_with_data(line_handle, property, builtin, line, data)
}

fn line3_property_needs_data(property: Option<&str>) -> bool {
    matches!(
        property.map(canonical_property_name).as_deref(),
        None | Some("xdata" | "ydata" | "zdata")
    )
}

fn line3_property_with_data(
    line_handle: &super::state::SimplePlotHandleState,
    property: Option<&str>,
    builtin: &'static str,
    line: &runmat_plot::plots::Line3Plot,
    data: Option<(NumericPlotData, NumericPlotData, NumericPlotData)>,
) -> BuiltinResult<Value> {
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = child_base_struct("line", line_handle.figure, line_handle.axes_index);
            let (x_data, y_data, z_data) = data.as_ref().ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: plot3 has no source data"))
            })?;
            st.insert("XData", numeric_plot_data_value(x_data));
            st.insert("YData", numeric_plot_data_value(y_data));
            st.insert("ZData", numeric_plot_data_value(z_data));
            st.insert("Color", rgb_triplet_value(line.color));
            st.insert("LineWidth", Value::Num(line.line_width as f64));
            st.insert(
                "LineStyle",
                Value::String(line_style_name(line.line_style).into()),
            );
            st.insert(
                "DisplayName",
                Value::string(line.label.clone().unwrap_or_default()),
            );
            st.insert(
                "Visible",
                Value::String(if line.visible { "on" } else { "off" }.into()),
            );
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("line".into())),
        Some("parent") => Ok(child_parent_handle(
            line_handle.figure,
            line_handle.axes_index,
        )),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("xdata") => {
            let (x, _, _) = data.as_ref().ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: plot3 has no source data"))
            })?;
            Ok(numeric_plot_data_value(x))
        }
        Some("ydata") => {
            let (_, y, _) = data.as_ref().ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: plot3 has no source data"))
            })?;
            Ok(numeric_plot_data_value(y))
        }
        Some("zdata") => {
            let (_, _, z) = data.as_ref().ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: plot3 has no source data"))
            })?;
            Ok(numeric_plot_data_value(z))
        }
        Some("color") => Ok(rgb_triplet_value(line.color)),
        Some("linewidth") => Ok(Value::Num(line.line_width as f64)),
        Some("linestyle") => Ok(Value::String(line_style_name(line.line_style).into())),
        Some("displayname") => Ok(Value::string(line.label.clone().unwrap_or_default())),
        Some("visible") => Ok(Value::String(
            if line.visible { "on" } else { "off" }.into(),
        )),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported plot3 property `{other}`"),
        )),
    }
}

fn get_scatter3_property(
    scatter_handle: &super::state::SimplePlotHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    scatter3_data::get(scatter_handle, property, builtin, source)
}

fn get_pie_property(
    pie_handle: &super::state::SimplePlotHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let plot = get_simple_plot_from_source(pie_handle, builtin, source)?;
    let runmat_plot::plots::figure::PlotElement::Pie(pie) = plot.as_ref() else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid pie handle"),
        ));
    };
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = child_base_struct("pie", pie_handle.figure, pie_handle.axes_index);
            if let Some(label) = pie.label.clone() {
                st.insert("DisplayName", Value::string(label));
            }
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("pie".into())),
        Some("parent") => Ok(child_parent_handle(
            pie_handle.figure,
            pie_handle.axes_index,
        )),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("displayname") => Ok(Value::string(pie.label.clone().unwrap_or_default())),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported pie property `{other}`"),
        )),
    }
}

fn get_contour_property(
    contour_handle: &super::state::SimplePlotHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let plot = get_simple_plot_from_source(contour_handle, builtin, source)?;
    let runmat_plot::plots::figure::PlotElement::Contour(contour) = plot.as_ref() else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid contour handle"),
        ));
    };
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st =
                child_base_struct("contour", contour_handle.figure, contour_handle.axes_index);
            st.insert("ZData", Value::Num(contour.base_z as f64));
            if let Some(label) = contour.label.clone() {
                st.insert("DisplayName", Value::string(label));
            }
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("contour".into())),
        Some("parent") => Ok(child_parent_handle(
            contour_handle.figure,
            contour_handle.axes_index,
        )),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("zdata") => Ok(Value::Num(contour.base_z as f64)),
        Some("displayname") => Ok(Value::string(contour.label.clone().unwrap_or_default())),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported contour property `{other}`"),
        )),
    }
}

fn get_contour_fill_property(
    fill_handle: &super::state::SimplePlotHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let plot = get_simple_plot_from_source(fill_handle, builtin, source)?;
    let runmat_plot::plots::figure::PlotElement::ContourFill(fill) = plot.as_ref() else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid contourf handle"),
        ));
    };
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = child_base_struct("contour", fill_handle.figure, fill_handle.axes_index);
            if let Some(label) = fill.label.clone() {
                st.insert("DisplayName", Value::string(label));
            }
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("contour".into())),
        Some("parent") => Ok(child_parent_handle(
            fill_handle.figure,
            fill_handle.axes_index,
        )),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("displayname") => Ok(Value::string(fill.label.clone().unwrap_or_default())),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported contourf property `{other}`"),
        )),
    }
}

fn get_stem_property(
    stem_handle: &super::state::StemHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let figure = source
        .figure(stem_handle.figure)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid stem figure")))?;
    let plot = figure
        .plots()
        .nth(stem_handle.plot_index)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid stem handle")))?;
    let runmat_plot::plots::figure::PlotElement::Stem(stem) = plot else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid stem handle"),
        ));
    };
    let x_data = stem
        .x_source
        .as_ref()
        .map(numeric_plot_data_value)
        .unwrap_or_else(|| tensor_from_vec(stem.x.clone()));
    let y_data = stem
        .y_source
        .as_ref()
        .map(numeric_plot_data_value)
        .unwrap_or_else(|| tensor_from_vec(stem.y.clone()));
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = runmat_value::UnboundedStructValueBuilder::new();
            st.insert("Type", Value::String("stem".into()));
            st.insert(
                "Parent",
                Value::Num(super::state::encode_axes_handle(
                    stem_handle.figure,
                    stem_handle.axes_index,
                )),
            );
            st.insert("Children", handles_value(Vec::new()));
            st.insert("XData", x_data.clone());
            st.insert("YData", y_data.clone());
            if let Some(z) = stem.heights() {
                st.insert("ZData", numeric_plot_data_value(z));
            }
            st.insert("Visible", Value::String(on_off(stem.visible).into()));
            st.insert(
                "DisplayName",
                Value::String(stem.label.clone().unwrap_or_default().into()),
            );
            st.insert("BaseValue", Value::Num(stem.baseline));
            st.insert("BaseLine", Value::Bool(stem.baseline_visible));
            st.insert("LineWidth", Value::Num(stem.line_width as f64));
            st.insert(
                "LineStyle",
                Value::String(line_style_name(stem.line_style).into()),
            );
            st.insert("Color", rgb_triplet_value(stem.color));
            if let Some(marker) = &stem.marker {
                st.insert(
                    "Marker",
                    Value::String(marker_style_name(marker.kind).into()),
                );
                st.insert("MarkerSize", Value::Num(marker.size as f64));
                st.insert(
                    "MarkerFaceColor",
                    if marker.filled {
                        rgb_triplet_value(marker.face_color)
                    } else {
                        Value::String("none".into())
                    },
                );
                st.insert("MarkerEdgeColor", rgb_triplet_value(marker.edge_color));
                st.insert("Filled", Value::Bool(marker.filled));
            }
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("stem".into())),
        Some("parent") => Ok(Value::Num(super::state::encode_axes_handle(
            stem_handle.figure,
            stem_handle.axes_index,
        ))),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("xdata") => Ok(x_data),
        Some("ydata") => Ok(y_data),
        Some("zdata") => Ok(stem
            .heights()
            .map(numeric_plot_data_value)
            .unwrap_or_else(empty_handle_value)),
        Some("visible") => Ok(Value::String(on_off(stem.visible).into())),
        Some("displayname") => Ok(Value::String(stem.label.clone().unwrap_or_default().into())),
        Some("basevalue") => Ok(Value::Num(stem.baseline)),
        Some("baseline") => Ok(Value::Bool(stem.baseline_visible)),
        Some("linewidth") => Ok(Value::Num(stem.line_width as f64)),
        Some("linestyle") => Ok(Value::String(line_style_name(stem.line_style).into())),
        Some("color") => Ok(rgb_triplet_value(stem.color)),
        Some("marker") => Ok(Value::String(
            stem.marker
                .as_ref()
                .map(|m| marker_style_name(m.kind).to_string())
                .unwrap_or("none".into())
                .into(),
        )),
        Some("markersize") => Ok(Value::Num(
            stem.marker.as_ref().map(|m| m.size as f64).unwrap_or(0.0),
        )),
        Some("markerfacecolor") => Ok(stem
            .marker
            .as_ref()
            .filter(|m| m.filled)
            .map(|m| rgb_triplet_value(m.face_color))
            .unwrap_or_else(|| Value::String("none".into()))),
        Some("markeredgecolor") => Ok(stem
            .marker
            .as_ref()
            .map(|m| rgb_triplet_value(m.edge_color))
            .unwrap_or_else(|| Value::String("none".into()))),
        Some("filled") => Ok(Value::Bool(
            stem.marker.as_ref().map(|m| m.filled).unwrap_or(false),
        )),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported stem property `{other}`"),
        )),
    }
}

fn get_errorbar_property(
    error_handle: &super::state::ErrorBarHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let figure = source
        .figure(error_handle.figure)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid errorbar figure")))?;
    let plot = figure
        .plots()
        .nth(error_handle.plot_index)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid errorbar handle")))?;
    let runmat_plot::plots::figure::PlotElement::ErrorBar(errorbar) = plot else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid errorbar handle"),
        ));
    };
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = runmat_value::UnboundedStructValueBuilder::new();
            st.insert("Type", Value::String("errorbar".into()));
            st.insert(
                "Parent",
                Value::Num(super::state::encode_axes_handle(
                    error_handle.figure,
                    error_handle.axes_index,
                )),
            );
            st.insert("Children", handles_value(Vec::new()));
            st.insert("LineWidth", Value::Num(errorbar.line_width as f64));
            st.insert(
                "LineStyle",
                Value::String(line_style_name(errorbar.line_style).into()),
            );
            st.insert("Color", rgb_triplet_value(errorbar.color));
            st.insert("CapSize", Value::Num(errorbar.cap_size as f64));
            if let Some(marker) = &errorbar.marker {
                st.insert(
                    "Marker",
                    Value::String(marker_style_name(marker.kind).into()),
                );
                st.insert("MarkerSize", Value::Num(marker.size as f64));
            }
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("errorbar".into())),
        Some("parent") => Ok(Value::Num(super::state::encode_axes_handle(
            error_handle.figure,
            error_handle.axes_index,
        ))),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("linewidth") => Ok(Value::Num(errorbar.line_width as f64)),
        Some("linestyle") => Ok(Value::String(line_style_name(errorbar.line_style).into())),
        Some("color") => Ok(rgb_triplet_value(errorbar.color)),
        Some("capsize") => Ok(Value::Num(errorbar.cap_size as f64)),
        Some("marker") => Ok(Value::string(
            errorbar
                .marker
                .as_ref()
                .map(|m| marker_style_name(m.kind).to_string())
                .unwrap_or("none".into()),
        )),
        Some("markersize") => Ok(Value::Num(
            errorbar
                .marker
                .as_ref()
                .map(|m| m.size as f64)
                .unwrap_or(0.0),
        )),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported errorbar property `{other}`"),
        )),
    }
}

fn get_quiver_property(
    quiver_handle: &super::state::QuiverHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let figure = source
        .figure(quiver_handle.figure)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid quiver figure")))?;
    let plot = figure
        .plots()
        .nth(quiver_handle.plot_index)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid quiver handle")))?;
    let runmat_plot::plots::figure::PlotElement::Quiver(quiver) = plot else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid quiver handle"),
        ));
    };
    let has_cpu_data = quiver.has_cpu_vector_data();
    let source = quiver.source_data();
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = runmat_value::UnboundedStructValueBuilder::new();
            st.insert("Type", Value::String("quiver".into()));
            st.insert(
                "Parent",
                Value::Num(super::state::encode_axes_handle(
                    quiver_handle.figure,
                    quiver_handle.axes_index,
                )),
            );
            st.insert("Children", handles_value(Vec::new()));
            st.insert("Color", rgb_triplet_value(quiver.color));
            st.insert("LineWidth", Value::Num(quiver.line_width as f64));
            st.insert("AutoScaleFactor", Value::Num(quiver.scale as f64));
            st.insert("MaxHeadSize", Value::Num(quiver.head_size as f64));
            if let Some((x, y, z, u, v, w)) = source {
                st.insert("XData", numeric_plot_data_value(x));
                st.insert("YData", numeric_plot_data_value(y));
                if quiver_handle.is_3d {
                    st.insert(
                        "ZData",
                        numeric_plot_data_value(z.expect("3-D source ZData")),
                    );
                    st.insert(
                        "WData",
                        numeric_plot_data_value(w.expect("3-D source WData")),
                    );
                }
                st.insert("UData", numeric_plot_data_value(u));
                st.insert("VData", numeric_plot_data_value(v));
            } else if has_cpu_data {
                st.insert("XData", tensor_from_vec(quiver.x.clone()));
                st.insert("YData", tensor_from_vec(quiver.y.clone()));
                if quiver_handle.is_3d {
                    st.insert(
                        "ZData",
                        tensor_from_vec(quiver.z.clone().unwrap_or_default()),
                    );
                    st.insert(
                        "WData",
                        tensor_from_vec(quiver.w.clone().unwrap_or_default()),
                    );
                }
                st.insert("UData", tensor_from_vec(quiver.u.clone()));
                st.insert("VData", tensor_from_vec(quiver.v.clone()));
            }
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("quiver".into())),
        Some("parent") => Ok(Value::Num(super::state::encode_axes_handle(
            quiver_handle.figure,
            quiver_handle.axes_index,
        ))),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("color") => Ok(rgb_triplet_value(quiver.color)),
        Some("linewidth") => Ok(Value::Num(quiver.line_width as f64)),
        Some("autoscalefactor") => Ok(Value::Num(quiver.scale as f64)),
        Some("maxheadsize") => Ok(Value::Num(quiver.head_size as f64)),
        Some("xdata") if source.is_some() => Ok(numeric_plot_data_value(source.unwrap().0)),
        Some("ydata") if source.is_some() => Ok(numeric_plot_data_value(source.unwrap().1)),
        Some("xdata") if has_cpu_data => Ok(tensor_from_vec(quiver.x.clone())),
        Some("ydata") if has_cpu_data => Ok(tensor_from_vec(quiver.y.clone())),
        Some("zdata") if quiver_handle.is_3d => {
            if let Some((_, _, Some(z), _, _, _)) = source {
                Ok(numeric_plot_data_value(z))
            } else if has_cpu_data {
                Ok(tensor_from_vec(quiver.z.clone().unwrap_or_default()))
            } else {
                Err(quiver_data_unavailable_error(builtin))
            }
        }
        Some("udata") if source.is_some() => Ok(numeric_plot_data_value(source.unwrap().3)),
        Some("vdata") if source.is_some() => Ok(numeric_plot_data_value(source.unwrap().4)),
        Some("udata") if has_cpu_data => Ok(tensor_from_vec(quiver.u.clone())),
        Some("vdata") if has_cpu_data => Ok(tensor_from_vec(quiver.v.clone())),
        Some("wdata") if quiver_handle.is_3d => {
            if let Some((_, _, _, _, _, Some(w))) = source {
                Ok(numeric_plot_data_value(w))
            } else if has_cpu_data {
                Ok(tensor_from_vec(quiver.w.clone().unwrap_or_default()))
            } else {
                Err(quiver_data_unavailable_error(builtin))
            }
        }
        Some("xdata") | Some("ydata") | Some("udata") | Some("vdata") => {
            Err(quiver_data_unavailable_error(builtin))
        }
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported quiver property `{other}`"),
        )),
    }
}

fn quiver_data_unavailable_error(builtin: &'static str) -> crate::RuntimeError {
    plotting_error(
        builtin,
        format!("{builtin}: quiver data properties are unavailable for GPU-backed quiver handles"),
    )
}

fn get_image_property(
    image_handle: &super::state::ImageHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let figure = source
        .figure(image_handle.figure)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid image figure")))?;
    let plot = figure
        .plots()
        .nth(image_handle.plot_index)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid image handle")))?;
    let runmat_plot::plots::figure::PlotElement::Surface(surface) = plot else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid image handle"),
        ));
    };
    if !surface.image_mode {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: handle does not reference an image plot"),
        ));
    }
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = runmat_value::UnboundedStructValueBuilder::new();
            st.insert("Type", Value::String("image".into()));
            st.insert(
                "Parent",
                Value::Num(super::state::encode_axes_handle(
                    image_handle.figure,
                    image_handle.axes_index,
                )),
            );
            st.insert("Children", handles_value(Vec::new()));
            st.insert("XData", tensor_from_vec(surface.x_data.clone()));
            st.insert("YData", tensor_from_vec(surface.y_data.clone()));
            if let Some(c_data) = &image_handle.c_data {
                st.insert("CData", Value::Tensor(c_data.clone()));
            }
            st.insert(
                "CDataMapping",
                Value::string(image_handle.c_data_mapping.clone()),
            );
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("image".into())),
        Some("parent") => Ok(Value::Num(super::state::encode_axes_handle(
            image_handle.figure,
            image_handle.axes_index,
        ))),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("xdata") => Ok(tensor_from_vec(surface.x_data.clone())),
        Some("ydata") => Ok(tensor_from_vec(surface.y_data.clone())),
        Some("colordata") => Ok(Value::Tensor(image_handle.c_data.clone().unwrap_or_else(
            || Tensor::new(Vec::new(), vec![0, 0]).expect("valid empty tensor"),
        ))),
        Some("cdatamapping") => Ok(Value::string(image_handle.c_data_mapping.clone())),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported image property `{other}`"),
        )),
    }
}

fn get_heatmap_property(
    heatmap_handle: &super::state::HeatmapHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let figure = source
        .figure(heatmap_handle.figure)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid heatmap figure")))?;
    let plot = figure
        .plots()
        .nth(heatmap_handle.plot_index)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid heatmap handle")))?;
    let runmat_plot::plots::figure::PlotElement::Surface(surface) = plot else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid heatmap handle"),
        ));
    };
    if !surface.image_mode {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: handle does not reference a heatmap plot"),
        ));
    }
    let meta = figure
        .axes_metadata(heatmap_handle.axes_index)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid heatmap axes")))?;
    let parent = if heatmap_handle.confusion.is_some() {
        Value::Num(f64::from(heatmap_handle.figure.as_u32()))
    } else {
        Value::Num(super::state::encode_axes_handle(
            heatmap_handle.figure,
            heatmap_handle.axes_index,
        ))
    };
    let chart_type = if heatmap_handle.confusion.is_some() {
        "confusionmatrixchart"
    } else {
        "heatmap"
    };
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = runmat_value::UnboundedStructValueBuilder::new();
            st.insert("Type", Value::String(chart_type.into()));
            if let Some(data) = &heatmap_handle.confusion {
                st.insert("Normalization", Value::from(data.normalization));
                st.insert("RowSummary", Value::from(data.row_summary));
                st.insert("ColumnSummary", Value::from(data.column_summary));
                st.insert(
                    "NormalizedValues",
                    Value::Tensor(heatmap_handle.color_data.clone()),
                );
                st.insert(
                    "ClassLabels",
                    string_array_from_vec(heatmap_handle.x_labels.clone())?,
                );
            }
            st.insert("Parent", parent);
            st.insert("Children", handles_value(Vec::new()));
            st.insert(
                "Title",
                Value::string(meta.title.clone().unwrap_or_default()),
            );
            st.insert(
                "XLabel",
                Value::string(meta.x_label.clone().unwrap_or_default()),
            );
            st.insert(
                "YLabel",
                Value::string(meta.y_label.clone().unwrap_or_default()),
            );
            st.insert(
                "XDisplayLabels",
                string_array_from_vec(heatmap_handle.x_labels.clone())?,
            );
            st.insert(
                "YDisplayLabels",
                string_array_from_vec(heatmap_handle.y_labels.clone())?,
            );
            st.insert(
                "ColorData",
                Value::Tensor(heatmap_handle.color_data.clone()),
            );
            st.insert("ColorbarVisible", Value::Bool(meta.colorbar_enabled));
            st.insert("GridVisible", Value::Bool(meta.grid_enabled));
            st.insert(
                "FontSize",
                Value::Num(meta.axes_style.font_size.unwrap_or(10.0) as f64),
            );
            st.insert(
                "Colormap",
                Value::string(format!("{:?}", meta.colormap).to_ascii_lowercase()),
            );
            st.insert(
                "ColorLimits",
                heatmap_handle
                    .color_limits
                    .clone()
                    .map(Value::Tensor)
                    .unwrap_or_else(|| {
                        crate::builtins::plotting::op_common::limits::limit_value(meta.color_limits)
                    }),
            );
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String(chart_type.into())),
        Some("rowsummary") if heatmap_handle.confusion.is_some() => Ok(Value::from(
            heatmap_handle.confusion.as_ref().unwrap().row_summary,
        )),
        Some("columnsummary") if heatmap_handle.confusion.is_some() => Ok(Value::from(
            heatmap_handle.confusion.as_ref().unwrap().column_summary,
        )),
        Some("normalizedvalues") if heatmap_handle.confusion.is_some() => {
            Ok(Value::Tensor(heatmap_handle.color_data.clone()))
        }
        Some("normalization") if heatmap_handle.confusion.is_some() => Ok(Value::from(
            heatmap_handle.confusion.as_ref().unwrap().normalization,
        )),
        Some("classlabels") if heatmap_handle.confusion.is_some() => {
            string_array_from_vec(heatmap_handle.x_labels.clone())
        }
        Some("parent") => Ok(parent),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("title") => Ok(Value::string(meta.title.clone().unwrap_or_default())),
        Some("xlabel") => Ok(Value::string(meta.x_label.clone().unwrap_or_default())),
        Some("ylabel") => Ok(Value::string(meta.y_label.clone().unwrap_or_default())),
        Some("xdisplaylabels") => string_array_from_vec(heatmap_handle.x_labels.clone()),
        Some("ydisplaylabels") => string_array_from_vec(heatmap_handle.y_labels.clone()),
        Some("colordata") => Ok(Value::Tensor(heatmap_handle.color_data.clone())),
        Some("colorbarvisible") | Some("colorbar") => Ok(Value::Bool(meta.colorbar_enabled)),
        Some("gridvisible") => Ok(Value::Bool(meta.grid_enabled)),
        Some("fontsize") => Ok(Value::Num(meta.axes_style.font_size.unwrap_or(10.0) as f64)),
        Some("colormap") => Ok(Value::string(
            format!("{:?}", meta.colormap).to_ascii_lowercase(),
        )),
        Some("colorlimits") => Ok(heatmap_handle
            .color_limits
            .clone()
            .map(Value::Tensor)
            .unwrap_or_else(|| {
                crate::builtins::plotting::op_common::limits::limit_value(meta.color_limits)
            })),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported heatmap property `{other}`"),
        )),
    }
}

fn get_area_property(
    area_handle: &super::state::AreaHandleState,
    property: Option<&str>,
    builtin: &'static str,
    source: PropertyReadSource<'_>,
) -> BuiltinResult<Value> {
    let figure = source
        .figure(area_handle.figure)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid area figure")))?;
    let plot = figure
        .plots()
        .nth(area_handle.plot_index)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid area handle")))?;
    let runmat_plot::plots::figure::PlotElement::Area(area) = plot else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid area handle"),
        ));
    };
    match property.map(canonical_property_name).as_deref() {
        None => {
            let mut st = runmat_value::UnboundedStructValueBuilder::new();
            st.insert("Type", Value::String("area".into()));
            st.insert(
                "Parent",
                Value::Num(super::state::encode_axes_handle(
                    area_handle.figure,
                    area_handle.axes_index,
                )),
            );
            st.insert("Children", handles_value(Vec::new()));
            st.insert("XData", tensor_from_vec(area.x.clone()));
            st.insert("YData", tensor_from_vec(area.y.clone()));
            st.insert("BaseValue", Value::Num(area.baseline));
            st.insert("Color", rgb_triplet_value(area.color));
            Ok(Value::Struct(st.finish()))
        }
        Some("type") => Ok(Value::String("area".into())),
        Some("parent") => Ok(Value::Num(super::state::encode_axes_handle(
            area_handle.figure,
            area_handle.axes_index,
        ))),
        Some("children") => Ok(handles_value(Vec::new())),
        Some("xdata") => Ok(tensor_from_vec(area.x.clone())),
        Some("ydata") => Ok(tensor_from_vec(area.y.clone())),
        Some("basevalue") => Ok(Value::Num(area.baseline)),
        Some("color") => Ok(rgb_triplet_value(area.color)),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported area property `{other}`"),
        )),
    }
}

fn apply_histogram_property(
    authority: &super::state::PropertyMutationTarget,

    hist: &super::state::HistogramHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let text_input = ValidatedStyleValue::new(value, builtin)?;
    match key {
        "normalization" => {
            let norm = text_input
                .text()
                .ok_or_else(|| {
                    plotting_error(
                        builtin,
                        format!("{builtin}: Normalization must be a string"),
                    )
                })?
                .trim()
                .to_ascii_lowercase();
            validate_histogram_normalization(&norm, builtin)?;
            let normalized = apply_histogram_normalization(
                &hist.raw_counts,
                &hist.bin_edges,
                &norm,
                hist.normalization_denominator,
            );
            let labels = histogram_labels_from_edges(&hist.bin_edges);
            super::state::update_histogram_plot_data_for_property(
                authority,
                hist.figure,
                hist.plot_index,
                labels,
                normalized,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            super::state::update_histogram_handle_for_plot_for_property(
                authority,
                hist.figure,
                hist.axes_index,
                hist.plot_index,
                norm,
                hist.raw_counts.clone(),
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "displayname" => {
            let display_name = text_input.text();
            super::state::update_plot_element_for_property(
                authority,
                hist.figure,
                hist.plot_index,
                |plot| {
                    if let runmat_plot::plots::figure::PlotElement::Bar(bar) = plot {
                        bar.label = display_name.clone();
                    }
                },
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            super::state::set_histogram_handle_display_name_for_property(
                authority,
                hist.figure,
                hist.axes_index,
                hist.plot_index,
                display_name,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "displaystyle" => {
            let display_style = text_input
                .text()
                .ok_or_else(|| {
                    plotting_error(builtin, format!("{builtin}: DisplayStyle must be a string"))
                })?
                .trim()
                .to_ascii_lowercase();
            let style = match display_style.as_str() {
                "bar" => PolarHistogramDisplayStyle::Bar,
                "stairs" => PolarHistogramDisplayStyle::Stairs,
                other => {
                    return Err(plotting_error(
                        builtin,
                        format!("{builtin}: unsupported histogram DisplayStyle `{other}`"),
                    ));
                }
            };
            if !hist.metadata.is_polar && display_style == "stairs" {
                return Err(plotting_error(
                    builtin,
                    format!(
                        "{builtin}: DisplayStyle 'stairs' is only supported for polar histograms"
                    ),
                ));
            }
            super::state::update_plot_element_for_property(
                authority,
                hist.figure,
                hist.plot_index,
                |plot| {
                    if let runmat_plot::plots::figure::PlotElement::Bar(bar) = plot {
                        if bar.is_polar_histogram() {
                            bar.set_polar_histogram_display_style(style);
                        }
                    }
                },
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            super::state::update_histogram_handle_metadata_for_plot_for_property(
                authority,
                hist.figure,
                hist.axes_index,
                hist.plot_index,
                |metadata| metadata.display_style = display_style.clone(),
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "facealpha" => {
            let alpha = patch_scalar_f64(value).ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: FaceAlpha must be numeric"))
            })?;
            let alpha = alpha.clamp(0.0, 1.0);
            super::state::update_plot_element_for_property(
                authority,
                hist.figure,
                hist.plot_index,
                |plot| {
                    if let runmat_plot::plots::figure::PlotElement::Bar(bar) = plot {
                        let mut color = bar.color;
                        color.w = alpha as f32;
                        bar.apply_face_style(color, bar.bar_width);
                    }
                },
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            super::state::update_histogram_handle_metadata_for_plot_for_property(
                authority,
                hist.figure,
                hist.axes_index,
                hist.plot_index,
                |metadata| metadata.face_alpha = alpha,
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        "facecolor" | "edgecolor" => {
            let Some(color_text) = text_input.text() else {
                return Err(plotting_error(
                    builtin,
                    format!("{builtin}: color property must be a string"),
                ));
            };
            let lower = color_text.trim().to_ascii_lowercase();
            let color = match lower.as_str() {
                "auto" => None,
                "none" if key == "edgecolor" => None,
                _ => Some(color_from_name_or_token(&lower).ok_or_else(|| {
                    plotting_error(builtin, format!("{builtin}: unsupported color `{lower}`"))
                })?),
            };
            super::state::update_plot_element_for_property(
                authority,
                hist.figure,
                hist.plot_index,
                |plot| {
                    if let runmat_plot::plots::figure::PlotElement::Bar(bar) = plot {
                        if key == "facecolor" {
                            if let Some(mut color) = color {
                                color.w = hist.metadata.face_alpha as f32;
                                bar.apply_face_style(color, bar.bar_width);
                            }
                        } else {
                            bar.apply_outline_style(color, bar.outline_width);
                        }
                    }
                },
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            super::state::update_histogram_handle_metadata_for_plot_for_property(
                authority,
                hist.figure,
                hist.axes_index,
                hist.plot_index,
                |metadata| {
                    if key == "facecolor" {
                        metadata.face_color = lower.clone();
                    } else {
                        metadata.edge_color = lower.clone();
                    }
                },
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            Ok(())
        }
        other => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported histogram property `{other}`"),
        )),
    }
}

fn apply_histogram2_property(
    authority: &super::state::PropertyMutationTarget,

    hist: &super::state::Histogram2HandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let mut next = hist.clone();
    apply_histogram2_property_to_state(&mut next, key, value, builtin)?;
    refresh_histogram2_chart(authority, next, builtin)
}

fn apply_histogram2_properties(
    authority: &super::state::PropertyMutationTarget,

    hist: &super::state::Histogram2HandleState,
    pairs: &[(String, &Value)],
    builtin: &'static str,
) -> BuiltinResult<()> {
    let mut next = hist.clone();
    for (key, value) in pairs {
        apply_histogram2_property_to_state(&mut next, key, value, builtin)?;
    }
    refresh_histogram2_chart(authority, next, builtin)
}

fn apply_histogram2_property_to_state(
    next: &mut super::state::Histogram2HandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let text_input = ValidatedStyleValue::new(value, builtin)?;
    match key {
        "normalization" => {
            next.normalization = text_input
                .text()
                .ok_or_else(|| {
                    plotting_error(
                        builtin,
                        format!("{builtin}: Normalization must be a string"),
                    )
                })?
                .trim()
                .to_ascii_lowercase();
            next.values = histogram2::apply_normalization_2d(
                &next.raw_counts,
                &next.x_bin_edges,
                &next.y_bin_edges,
                &next.normalization,
                next.normalization_denominator,
            )?;
        }
        "displaystyle" => {
            next.display_style = histogram2::parse_display_style(value)?;
        }
        "showemptybins" => {
            next.show_empty_bins = histogram2::option_bool(value, "ShowEmptyBins")?;
        }
        "facealpha" => {
            let alpha = histogram2::option_scalar(value, "FaceAlpha")?;
            histogram2::validate_face_alpha(alpha)?;
            next.face_alpha = alpha;
        }
        "displayname" => {
            next.display_name = text_input.text();
        }
        other => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported histogram2 property `{other}`"),
        ))?,
    }
    Ok(())
}

fn refresh_histogram2_chart(
    authority: &super::state::PropertyMutationTarget,

    next: super::state::Histogram2HandleState,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let color_limits = current_histogram2_color_limits(authority, &next, builtin)?;
    let surface = histogram2::build_surface_from_values(
        &next.values,
        &next.x_bin_edges,
        &next.y_bin_edges,
        next.display_style,
        next.show_empty_bins,
        next.face_alpha,
        next.display_name.as_deref(),
        color_limits,
    )?;
    super::state::update_plot_element_for_property(
        authority,
        next.figure,
        next.plot_index,
        |plot| {
            if let runmat_plot::plots::figure::PlotElement::Surface(existing) = plot {
                *existing = surface;
            }
        },
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    super::state::update_histogram2_handle_for_plot_for_property(
        authority,
        next.figure,
        next.axes_index,
        next.plot_index,
        |state| {
            state.values = next.values;
            state.raw_counts = next.raw_counts;
            state.x_bin_edges = next.x_bin_edges;
            state.y_bin_edges = next.y_bin_edges;
            state.normalization = next.normalization;
            state.display_style = next.display_style;
            state.show_empty_bins = next.show_empty_bins;
            state.face_alpha = next.face_alpha;
            state.display_name = next.display_name;
            state.data = next.data;
        },
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    Ok(())
}

fn current_histogram2_color_limits(
    authority: &super::state::PropertyMutationTarget,

    hist: &super::state::Histogram2HandleState,
    builtin: &'static str,
) -> BuiltinResult<Option<(f64, f64)>> {
    let figure = authority
        .figure_snapshot(hist.figure)
        .map_err(|err| map_figure_error(builtin, err))?;
    let plot = figure
        .plots()
        .nth(hist.plot_index)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid histogram2 handle")))?;
    let runmat_plot::plots::figure::PlotElement::Surface(surface) = plot else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid histogram2 handle"),
        ));
    };
    Ok(surface.color_limits)
}

fn apply_stem_property(
    authority: &super::state::PropertyMutationTarget,

    stem_handle: &super::state::StemHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let text_input = ValidatedStyleValue::new(value, builtin)?;
    let coordinate = match key {
        "xdata" => Some(0),
        "ydata" => Some(1),
        "zdata" => Some(2),
        _ => None,
    };
    if let Some(index) = coordinate {
        let data = line_numeric_data(value, key, builtin)?;
        let mut result = Ok(());
        super::state::update_stem_plot_for_property(
            authority,
            stem_handle.figure,
            stem_handle.plot_index,
            |stem| result = stem.set_coordinate(index, data),
        )
        .map_err(|err| map_figure_error(builtin, err))?;
        return result.map_err(|err| plotting_error(builtin, format!("{builtin}: {err}")));
    }
    super::state::update_stem_plot_for_property(
        authority,
        stem_handle.figure,
        stem_handle.plot_index,
        |stem| match key {
            "displayname" => {
                if let Some(s) = text_input.text() {
                    stem.label = Some(s.to_string());
                }
            }
            "visible" => {
                if let Some(v) = value_as_bool(value) {
                    stem.set_visible(v);
                }
            }
            "basevalue" => {
                if let Some(v) = value_as_f64(value) {
                    stem.baseline = v;
                }
            }
            "baseline" => {
                if let Some(v) = value_as_bool(value) {
                    stem.baseline_visible = v;
                }
            }
            "linewidth" => {
                if let Some(v) = value_as_f64(value) {
                    stem.line_width = v as f32;
                }
            }
            "linestyle" => {
                if let Some(s) = text_input.text() {
                    stem.line_style = parse_line_style_name_for_props(&s);
                }
            }
            "color" => {
                if let Ok(c) = parse_color_value(&LineStyleParseOptions::generic(builtin), value) {
                    if let Some(marker) = &mut stem.marker {
                        if marker.edge_color == stem.color {
                            marker.edge_color = c;
                        }
                        if marker.face_color == stem.color {
                            marker.face_color = c;
                        }
                    }
                    stem.color = c;
                }
            }
            "marker" => {
                if let Some(s) = text_input.text() {
                    stem.marker = marker_from_name(&s, stem.marker.clone());
                }
            }
            "markersize" => {
                if let Some(v) = value_as_f64(value) {
                    if let Some(marker) = &mut stem.marker {
                        marker.size = v as f32;
                    }
                }
            }
            "markerfacecolor" => {
                if let Some(marker) = &mut stem.marker {
                    if text_input
                        .text()
                        .is_some_and(|s| s.eq_ignore_ascii_case("none"))
                    {
                        marker.filled = false;
                        marker.face_color.w = 0.0;
                    } else if let Ok(c) =
                        parse_color_value(&LineStyleParseOptions::generic(builtin), value)
                    {
                        marker.face_color = c;
                        marker.filled = true;
                    }
                }
            }
            "markeredgecolor" => {
                if let Ok(c) = parse_color_value(&LineStyleParseOptions::generic(builtin), value) {
                    if let Some(marker) = &mut stem.marker {
                        marker.edge_color = c;
                    }
                }
            }
            "filled" => {
                if let Some(v) = value_as_bool(value) {
                    if let Some(marker) = &mut stem.marker {
                        marker.filled = v;
                    }
                }
            }
            _ => {}
        },
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    Ok(())
}

fn apply_errorbar_property(
    authority: &super::state::PropertyMutationTarget,

    error_handle: &super::state::ErrorBarHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let text_input = ValidatedStyleValue::new(value, builtin)?;
    super::state::update_errorbar_plot_for_property(
        authority,
        error_handle.figure,
        error_handle.plot_index,
        |errorbar| match key {
            "linewidth" => {
                if let Some(v) = value_as_f64(value) {
                    errorbar.line_width = v as f32;
                }
            }
            "linestyle" => {
                if let Some(s) = text_input.text() {
                    errorbar.line_style = parse_line_style_name_for_props(&s);
                }
            }
            "color" => {
                if let Ok(c) = parse_color_value(&LineStyleParseOptions::generic(builtin), value) {
                    errorbar.color = c;
                }
            }
            "capsize" => {
                if let Some(v) = value_as_f64(value) {
                    errorbar.cap_size = v as f32;
                }
            }
            "marker" => {
                if let Some(s) = text_input.text() {
                    errorbar.marker = marker_from_name(&s, errorbar.marker.clone());
                }
            }
            "markersize" => {
                if let Some(v) = value_as_f64(value) {
                    if let Some(marker) = &mut errorbar.marker {
                        marker.size = v as f32;
                    }
                }
            }
            _ => {}
        },
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    Ok(())
}

fn apply_quiver_property(
    authority: &super::state::PropertyMutationTarget,

    quiver_handle: &super::state::QuiverHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    if matches!(
        key,
        "xdata" | "ydata" | "zdata" | "udata" | "vdata" | "wdata"
    ) {
        return apply_quiver_data_property(authority, quiver_handle, key, value, builtin);
    }
    super::state::update_quiver_plot_for_property(
        authority,
        quiver_handle.figure,
        quiver_handle.plot_index,
        |quiver| match key {
            "color" => {
                if let Ok(c) = parse_color_value(&LineStyleParseOptions::generic(builtin), value) {
                    quiver.color = c;
                    quiver.mark_dirty();
                }
            }
            "linewidth" => {
                if let Some(v) = value_as_f64(value) {
                    quiver.line_width = v as f32;
                }
            }
            "autoscalefactor" => {
                if let Some(v) = value_as_f64(value) {
                    quiver.scale = v as f32;
                    quiver.mark_dirty();
                }
            }
            "maxheadsize" => {
                if let Some(v) = value_as_f64(value) {
                    quiver.head_size = v as f32;
                    quiver.mark_dirty();
                }
            }
            _ => {}
        },
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    Ok(())
}

fn apply_quiver_data_property(
    authority: &super::state::PropertyMutationTarget,

    quiver_handle: &super::state::QuiverHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    if matches!(key, "zdata" | "wdata") && !quiver_handle.is_3d {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported quiver property `{key}`"),
        ));
    }
    let figure = authority
        .figure_snapshot(quiver_handle.figure)
        .map_err(|err| map_figure_error(builtin, err))?;
    let plot = figure
        .plots()
        .nth(quiver_handle.plot_index)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid quiver handle")))?;
    let runmat_plot::plots::figure::PlotElement::Quiver(quiver) = plot else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid quiver handle"),
        ));
    };
    let expected_len = quiver
        .cpu_vector_data_len()
        .ok_or_else(|| quiver_data_unavailable_error(builtin))?;
    let tensor = Tensor::try_from(value).map_err(|err| {
        plotting_error(builtin, format!("{builtin}: {key} must be numeric: {err}"))
    })?;
    if tensor::tensor_element_len(&tensor) != expected_len {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: {key} length must match existing quiver data length"),
        ));
    }
    let data = super::common::numeric_plot_data(tensor)
        .map_err(|err| plotting_error(builtin, format!("{builtin}: {err}")))?;
    let component = match key {
        "xdata" => "x",
        "ydata" => "y",
        "zdata" => "z",
        "udata" => "u",
        "vdata" => "v",
        "wdata" => "w",
        _ => unreachable!("quiver data property was validated"),
    };
    let update_error = std::rc::Rc::new(std::cell::RefCell::new(None));
    let update_error_slot = std::rc::Rc::clone(&update_error);
    super::state::update_quiver_plot_for_property(
        authority,
        quiver_handle.figure,
        quiver_handle.plot_index,
        |quiver| {
            if let Err(err) = quiver.set_numeric_component(component, data) {
                *update_error_slot.borrow_mut() = Some(err);
            }
        },
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    if let Some(err) = update_error.borrow_mut().take() {
        return Err(plotting_error(builtin, format!("{builtin}: {err}")));
    }
    Ok(())
}

fn apply_image_property(
    authority: &super::state::PropertyMutationTarget,

    image_handle: &super::state::ImageHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let text_input = ValidatedStyleValue::new(value, builtin)?;
    if key == "colordata" {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: setting image CData is not implemented"),
        ));
    }
    if key == "cdatamapping" {
        let mapping = text_input
            .text()
            .map(|text| text.trim().to_ascii_lowercase())
            .ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: CDataMapping must be text"))
            })?;
        if !matches!(mapping.as_str(), "direct" | "scaled") {
            return Err(plotting_error(
                builtin,
                format!("{builtin}: CDataMapping must be 'direct' or 'scaled'"),
            ));
        }
        let renderer_limits = if mapping == "direct" {
            let integer = image_handle
                .c_data
                .as_ref()
                .is_some_and(|tensor| tensor.integer_storage().is_some());
            Some(crate::builtins::plotting::image::direct_colormap_limits(
                integer,
                authority
                    .colormap_length(image_handle.figure, image_handle.axes_index)
                    .map_err(|err| map_figure_error(builtin, err))?,
            ))
        } else {
            authority
                .figure_snapshot(image_handle.figure)
                .map_err(|err| map_figure_error(builtin, err))?
                .axes_metadata(image_handle.axes_index)
                .and_then(|metadata| metadata.color_limits)
        };
        super::state::update_image_plot_for_property(
            authority,
            image_handle.figure,
            image_handle.plot_index,
            |surface| {
                surface.color_mapping = if mapping == "direct" {
                    runmat_plot::plots::surface::SurfaceColorMapping::Direct
                } else {
                    runmat_plot::plots::surface::SurfaceColorMapping::Scaled
                };
                surface.set_color_limits(renderer_limits);
            },
        )
        .map_err(|err| map_figure_error(builtin, err))?;
        super::state::update_image_handle_for_plot_for_property(
            authority,
            image_handle.figure,
            image_handle.axes_index,
            image_handle.plot_index,
            |state| state.c_data_mapping = mapping,
        )
        .map_err(|err| map_figure_error(builtin, err))?;
        return Ok(());
    }
    let mut retained_mapping = None;
    super::state::update_image_plot_for_property(
        authority,
        image_handle.figure,
        image_handle.plot_index,
        |surface| match key {
            "xdata" => {
                if let Ok(tensor) = Tensor::try_from(value) {
                    surface.x_data = tensor.materialize_f64();
                }
            }
            "ydata" => {
                if let Ok(tensor) = Tensor::try_from(value) {
                    surface.y_data = tensor.materialize_f64();
                }
            }
            "cdatamapping" => {
                if let Some(text) = text_input.text() {
                    let normalized = text.trim().to_ascii_lowercase();
                    if normalized == "direct" {
                        surface.image_mode = true;
                    }
                    if matches!(normalized.as_str(), "direct" | "scaled") {
                        retained_mapping = Some(normalized);
                    }
                }
            }
            _ => {}
        },
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    if retained_mapping.is_some() {
        super::state::update_image_handle_for_plot_for_property(
            authority,
            image_handle.figure,
            image_handle.axes_index,
            image_handle.plot_index,
            |state| {
                if let Some(mapping) = retained_mapping {
                    state.c_data_mapping = mapping;
                }
            },
        )
        .map_err(|err| map_figure_error(builtin, err))?;
    }
    Ok(())
}

fn apply_heatmap_property(
    authority: &super::state::PropertyMutationTarget,

    handle: f64,
    heatmap_handle: &super::state::HeatmapHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    if heatmap_handle.confusion.is_some() {
        match key {
            "normalization" | "rowsummary" | "columnsummary" => {
                let mode = match key {
                    "normalization" => super::heatmap::normalization_name(value)?,
                    _ => super::heatmap::summary_name(value, key == "rowsummary")?,
                };
                return super::state::set_confusion_normalization(authority, handle, key, mode)
                    .map_err(|err| map_figure_error(builtin, err));
            }
            "title" | "xlabel" | "ylabel" | "fontsize" => {}
            _ => {
                return Err(plotting_error(
                    builtin,
                    format!("unsupported or read-only confusion chart property {key}"),
                ))
            }
        }
    }
    match key {
        "title" => apply_axes_property(
            authority,
            heatmap_handle.figure,
            heatmap_handle.axes_index,
            "title",
            value,
            builtin,
        ),
        "xlabel" => apply_axes_property(
            authority,
            heatmap_handle.figure,
            heatmap_handle.axes_index,
            "xlabel",
            value,
            builtin,
        ),
        "ylabel" => apply_axes_property(
            authority,
            heatmap_handle.figure,
            heatmap_handle.axes_index,
            "ylabel",
            value,
            builtin,
        ),
        "colorbar" | "colorbarvisible" => {
            let enabled = heatmap_on_off_value(value).ok_or_else(|| {
                plotting_error(
                    builtin,
                    format!("{builtin}: ColorbarVisible must be 'on', 'off', 0, or 1"),
                )
            })?;
            super::state::set_colorbar_enabled_for_axes_for_property(
                authority,
                heatmap_handle.figure,
                heatmap_handle.axes_index,
                enabled,
            )
            .map_err(|err| map_figure_error(builtin, err))
        }
        "gridvisible" => {
            let enabled = heatmap_on_off_value(value).ok_or_else(|| {
                plotting_error(
                    builtin,
                    format!("{builtin}: GridVisible must be 'on', 'off', 0, or 1"),
                )
            })?;
            super::state::set_grid_enabled_for_axes_for_property(
                authority,
                heatmap_handle.figure,
                heatmap_handle.axes_index,
                enabled,
                None,
            )
            .map_err(|err| map_figure_error(builtin, err))
        }
        "fontsize" => apply_axes_property(
            authority,
            heatmap_handle.figure,
            heatmap_handle.axes_index,
            "fontsize",
            value,
            builtin,
        ),
        "colormap" => apply_axes_property(
            authority,
            heatmap_handle.figure,
            heatmap_handle.axes_index,
            "colormap",
            value,
            builtin,
        ),
        "colorlimits" => {
            let public_value = Tensor::try_from(value)
                .map_err(|error| plotting_error(builtin, format!("{builtin}: {error}")))?;
            let public_limits =
                crate::builtins::plotting::heatmap::public_color_limits_for_value(value, builtin)?;
            let renderer_limits =
                crate::builtins::plotting::heatmap::renderer_color_limits_for_value(
                    &heatmap_handle.color_data,
                    value,
                    builtin,
                )?;
            super::state::set_color_limits_for_axes_for_property(
                authority,
                heatmap_handle.figure,
                heatmap_handle.axes_index,
                Some(public_limits),
            )
            .map_err(|err| map_figure_error(builtin, err))?;
            super::state::set_heatmap_color_limits_for_property(authority, handle, public_value)
                .map_err(|err| map_figure_error(builtin, err))?;
            super::state::update_plot_element_for_property(
                authority,
                heatmap_handle.figure,
                heatmap_handle.plot_index,
                |plot| {
                    if let runmat_plot::plots::figure::PlotElement::Surface(surface) = plot {
                        surface.set_color_limits(Some(renderer_limits));
                    }
                },
            )
            .map_err(|err| map_figure_error(builtin, err))
        }
        "xdisplaylabels" => {
            let labels = label_strings_from_value(value, builtin, "labels")?;
            if labels.len() != heatmap_handle.x_labels.len() {
                return Err(plotting_error(
                    builtin,
                    format!("{builtin}: XDisplayLabels length must match heatmap columns"),
                ));
            }
            super::state::set_heatmap_display_labels_for_property(
                authority,
                heatmap_handle.figure,
                heatmap_handle.axes_index,
                heatmap_handle.plot_index,
                Some(labels),
                None,
            )
            .map_err(|err| map_figure_error(builtin, err))
        }
        "ydisplaylabels" => {
            let labels = label_strings_from_value(value, builtin, "labels")?;
            if labels.len() != heatmap_handle.y_labels.len() {
                return Err(plotting_error(
                    builtin,
                    format!("{builtin}: YDisplayLabels length must match heatmap rows"),
                ));
            }
            super::state::set_heatmap_display_labels_for_property(
                authority,
                heatmap_handle.figure,
                heatmap_handle.axes_index,
                heatmap_handle.plot_index,
                None,
                Some(labels),
            )
            .map_err(|err| map_figure_error(builtin, err))
        }
        other => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported heatmap property `{other}`"),
        )),
    }
}

fn apply_area_property(
    authority: &super::state::PropertyMutationTarget,

    area_handle: &super::state::AreaHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    super::state::update_area_plot_for_property(
        authority,
        area_handle.figure,
        area_handle.plot_index,
        |area| match key {
            "color" => {
                if let Ok(c) = parse_color_value(&LineStyleParseOptions::generic(builtin), value) {
                    area.color = c;
                }
            }
            "basevalue" => {
                if let Some(v) = value_as_f64(value) {
                    area.baseline = v;
                    area.lower_y = None;
                }
            }
            _ => {}
        },
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    Ok(())
}

fn apply_line_property(
    authority: &super::state::PropertyMutationTarget,

    line_handle: &super::state::SimplePlotHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    apply_line_properties(authority, line_handle, &[(key.to_string(), value)], builtin)
}

#[derive(Clone, Copy)]
struct PlotUpdateGuard {
    child_handle: f64,
    revision: u64,
}

type PlotXY = (NumericPlotData, NumericPlotData);
type PlotXYZ = (NumericPlotData, NumericPlotData, NumericPlotData);

fn update_property_plot(
    authority: &super::state::PropertyMutationTarget,

    figure: FigureHandle,
    plot_index: usize,
    guard: Option<PlotUpdateGuard>,
    builtin: &'static str,
    updater: impl FnOnce(&mut runmat_plot::plots::figure::PlotElement),
) -> BuiltinResult<()> {
    let result = match guard {
        Some(guard) => super::state::update_plot_element_if_current(
            authority,
            guard.child_handle,
            figure,
            plot_index,
            guard.revision,
            updater,
        ),
        None => {
            super::state::update_plot_element_for_property(authority, figure, plot_index, updater)
        }
    };
    result.map_err(|err| map_figure_error(builtin, err))
}

fn apply_compass_properties(
    authority: &super::state::PropertyMutationTarget,
    plot: &super::state::SimplePlotHandleState,
    pairs: &[(String, &Value)],
    builtin: &'static str,
) -> BuiltinResult<()> {
    super::state::try_update_plot_element_for_property(
        authority,
        plot.figure,
        plot.plot_index,
        |elem| {
            let runmat_plot::plots::figure::PlotElement::Line(line) = elem else {
                return Err(plotting_error(builtin, "invalid compass handle"));
            };
            let mut next = line.clone();
            super::arrows::update(&mut next, pairs, builtin)?;
            *line = next;
            Ok(())
        },
    )
    .map_err(|e| map_figure_error(builtin, e))?
}

fn apply_line_properties(
    authority: &super::state::PropertyMutationTarget,

    line_handle: &super::state::SimplePlotHandleState,
    pairs: &[(String, &Value)],
    builtin: &'static str,
) -> BuiltinResult<()> {
    let current = authority
        .plot_snapshot(line_handle.figure, line_handle.plot_index)
        .map_err(|err| map_figure_error(builtin, err))?;
    let runmat_plot::plots::figure::PlotElement::Line(current_line) = current else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid line handle"),
        ));
    };

    let prepared = prepare_line_data_updates(pairs, builtin)?;
    let (current_x, current_y) = line_xy_data_for_properties(&current_line, builtin)?;
    apply_line_properties_with_data(
        authority,
        line_handle,
        pairs,
        builtin,
        (current_x, current_y),
        prepared,
        None,
    )
}

fn apply_line_properties_with_data(
    authority: &super::state::PropertyMutationTarget,

    line_handle: &super::state::SimplePlotHandleState,
    pairs: &[(String, &Value)],
    builtin: &'static str,
    (current_x, current_y): PlotXY,
    prepared: LineDataUpdates,
    guard: Option<PlotUpdateGuard>,
) -> BuiltinResult<()> {
    let style_pairs: Vec<_> = prepared
        .style_indices
        .iter()
        .map(|&index| (pairs[index].0.as_str(), pairs[index].1))
        .map(|(key, value)| Ok((key, ValidatedStyleValue::new(value, builtin)?)))
        .collect::<BuiltinResult<Vec<_>>>()?;

    let replace_x = prepared.x.is_some();
    let update_data = prepared.x.as_ref().is_some_and(|x| *x != current_x)
        || prepared.y.as_ref().is_some_and(|y| *y != current_y);
    let next_x = prepared.x.unwrap_or(current_x);
    let next_y = prepared.y.unwrap_or(current_y);
    if update_data && next_x.len() != next_y.len() {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: XData and YData must contain the same number of elements"),
        ));
    }
    update_property_plot(
        authority,
        line_handle.figure,
        line_handle.plot_index,
        guard,
        builtin,
        |plot| {
            if let runmat_plot::plots::figure::PlotElement::Line(line) = plot {
                if replace_x {
                    line.datetime_x = None;
                }
                if update_data {
                    let _ = line.update_numeric_data(next_x, next_y);
                }
                for (key, value) in &style_pairs {
                    apply_line_plot_properties(line, key, *value, builtin);
                }
            }
        },
    )?;
    Ok(())
}

fn apply_line_style_only(
    authority: &super::state::PropertyMutationTarget,

    line_handle: &super::state::SimplePlotHandleState,
    pairs: &[(String, &Value)],
    builtin: &'static str,
    guard: Option<PlotUpdateGuard>,
) -> BuiltinResult<()> {
    let prepared_pairs = ValidatedStylePairs::new(pairs, builtin)?;
    update_property_plot(
        authority,
        line_handle.figure,
        line_handle.plot_index,
        guard,
        builtin,
        |plot| {
            if let runmat_plot::plots::figure::PlotElement::Line(line) = plot {
                for (key, value) in prepared_pairs.iter() {
                    apply_line_plot_properties(line, key, value, builtin);
                }
            }
        },
    )
}

fn apply_animated_line_property(
    authority: &super::state::PropertyMutationTarget,

    line_handle: &super::state::AnimatedLineHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    apply_animated_line_properties(authority, line_handle, &[(key.to_string(), value)], builtin)
}

fn apply_animated_line_properties(
    authority: &super::state::PropertyMutationTarget,

    line_handle: &super::state::AnimatedLineHandleState,
    pairs: &[(String, &Value)],
    builtin: &'static str,
) -> BuiltinResult<()> {
    let mut maximum = None;
    let mut plot_pairs = Vec::new();
    for (key, value) in pairs {
        match key.as_str() {
            "maximumnumpoints" => {
                maximum = Some(animated_line_maximum_from_value(value, builtin)?);
            }
            _ => plot_pairs.push((key.clone(), *value)),
        }
    }

    if !plot_pairs.is_empty() {
        let simple = animated_line_simple_state(line_handle);
        if line_handle.is_3d {
            apply_line3_properties(authority, &simple, &plot_pairs, builtin)?;
        } else {
            if plot_pairs.iter().any(|(key, _)| key == "zdata") {
                return Err(plotting_error(
                    builtin,
                    format!("{builtin}: ZData requires a 3-D animated line"),
                ));
            }
            apply_line_properties(authority, &simple, &plot_pairs, builtin)?;
        }
    }

    if let Some(maximum) = maximum {
        super::state::set_animated_line_maximum_num_points_for_property(
            authority,
            line_handle,
            maximum,
        )
        .map_err(|err| map_figure_error(builtin, err))?;
    }
    Ok(())
}

pub(crate) fn animated_line_maximum_from_value(
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<Option<usize>> {
    if matches!(value, Value::Bool(_) | Value::LogicalArray(_)) {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: MaximumNumPoints must be numeric"),
        ));
    }
    let integer = match value {
        Value::Int(integer) => Some(integer.clone()),
        Value::Tensor(tensor) if tensor.len() == 1 => tensor
            .integer_storage()
            .and_then(|storage| storage.value_at(0)),
        _ => None,
    };
    if let Some(integer) = integer {
        let Some(maximum) = integer.try_to_usize() else {
            return Err(plotting_error(
                builtin,
                format!("{builtin}: MaximumNumPoints must be positive or Inf"),
            ));
        };
        if maximum == 0 {
            return Err(plotting_error(
                builtin,
                format!("{builtin}: MaximumNumPoints must be positive or Inf"),
            ));
        }
        return Ok(Some(maximum));
    }
    let Some(maximum) = value_as_f64(value) else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: MaximumNumPoints must be numeric"),
        ));
    };
    if maximum.is_infinite() && maximum.is_sign_positive() {
        return Ok(None);
    }
    if !maximum.is_finite() || maximum <= 0.0 {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: MaximumNumPoints must be positive or Inf"),
        ));
    }
    let rounded = maximum.round();
    if (rounded - maximum).abs() > f64::EPSILON {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: MaximumNumPoints must be a positive integer or Inf"),
        ));
    }
    if rounded > usize::MAX as f64 || (usize::BITS == 64 && rounded == usize::MAX as f64) {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: MaximumNumPoints is too large"),
        ));
    }
    Ok(Some(rounded as usize))
}

fn apply_reference_line_property(
    authority: &super::state::PropertyMutationTarget,

    line_handle: &super::state::SimplePlotHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let text_input = ValidatedStyleValue::new(value, builtin)?;
    super::state::update_plot_element_for_property(
        authority,
        line_handle.figure,
        line_handle.plot_index,
        |plot| {
            if let runmat_plot::plots::figure::PlotElement::ReferenceLine(line) = plot {
                match key {
                    "value" => {
                        if let Some(v) = value_as_f64(value) {
                            if v.is_finite() {
                                line.value = v;
                            }
                        }
                    }
                    "color" => {
                        if let Ok(c) =
                            parse_color_value(&LineStyleParseOptions::generic(builtin), value)
                        {
                            line.color = c;
                        }
                    }
                    "linewidth" => {
                        if let Some(v) = value_as_f64(value) {
                            if v > 0.0 {
                                line.line_width = v as f32;
                            }
                        }
                    }
                    "linestyle" => {
                        if let Some(s) = text_input.text() {
                            line.line_style = parse_line_style_name_for_props(&s);
                        }
                    }
                    "label" => {
                        line.label = text_input.text();
                    }
                    "labelorientation" => {
                        if let Some(s) = text_input.text() {
                            line.label_orientation = s.to_ascii_lowercase();
                        }
                    }
                    "displayname" => {
                        line.display_name = text_input.text();
                    }
                    "visible" => {
                        if let Some(v) = value_as_bool(value) {
                            line.visible = v;
                        } else if let Some(s) = text_input.text() {
                            line.visible =
                                !matches!(s.trim().to_ascii_lowercase().as_str(), "off" | "false");
                        }
                    }
                    _ => {}
                }
            }
        },
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    Ok(())
}

fn apply_stairs_property(
    authority: &super::state::PropertyMutationTarget,

    stairs_handle: &super::state::SimplePlotHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let text_input = ValidatedStyleValue::new(value, builtin)?;
    super::state::update_plot_element_for_property(
        authority,
        stairs_handle.figure,
        stairs_handle.plot_index,
        |plot| {
            if let runmat_plot::plots::figure::PlotElement::Stairs(stairs) = plot {
                match key {
                    "color" => {
                        if let Ok(c) =
                            parse_color_value(&LineStyleParseOptions::generic(builtin), value)
                        {
                            stairs.color = c;
                        }
                    }
                    "linewidth" => {
                        if let Some(v) = value_as_f64(value) {
                            stairs.line_width = v as f32;
                        }
                    }
                    "linestyle" => {
                        if let Some(name) = text_input.text() {
                            stairs.set_line_style(parse_line_style_name_for_props(&name));
                        }
                    }
                    "displayname" => {
                        stairs.label = text_input.text();
                    }
                    _ => {}
                }
            }
        },
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    Ok(())
}

fn apply_scatter_property(
    authority: &super::state::PropertyMutationTarget,

    scatter_handle: &super::state::SimplePlotHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    apply_scatter_properties(
        authority,
        scatter_handle,
        &[(key.to_string(), value)],
        builtin,
    )
}

fn apply_scatter_properties(
    authority: &super::state::PropertyMutationTarget,

    scatter_handle: &super::state::SimplePlotHandleState,
    pairs: &[(String, &Value)],
    builtin: &'static str,
) -> BuiltinResult<()> {
    let current = authority
        .plot_snapshot(scatter_handle.figure, scatter_handle.plot_index)
        .map_err(|err| map_figure_error(builtin, err))?;
    let runmat_plot::plots::figure::PlotElement::Scatter(current_scatter) = current else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid scatter handle"),
        ));
    };

    let prepared = prepare_scatter_data_updates(pairs, builtin)?;
    let (current_x, current_y) = scatter_xy_data_for_properties(&current_scatter, builtin)?;
    apply_scatter_properties_with_data(
        authority,
        scatter_handle,
        pairs,
        builtin,
        &current_scatter,
        (current_x, current_y),
        prepared,
        None,
    )
}

fn apply_scatter_properties_with_data(
    authority: &super::state::PropertyMutationTarget,

    scatter_handle: &super::state::SimplePlotHandleState,
    pairs: &[(String, &Value)],
    builtin: &'static str,
    current_scatter: &runmat_plot::plots::ScatterPlot,
    (current_x, current_y): PlotXY,
    prepared: ScatterDataUpdates,
    guard: Option<PlotUpdateGuard>,
) -> BuiltinResult<()> {
    let style_pairs: Vec<_> = prepared
        .style_indices
        .iter()
        .map(|&index| (pairs[index].0.as_str(), pairs[index].1))
        .map(|(key, value)| Ok((key, ValidatedStyleValue::new(value, builtin)?)))
        .collect::<BuiltinResult<Vec<_>>>()?;

    let polar_update = if prepared.theta.is_some() || prepared.r.is_some() {
        let current_x_render = current_x.materialize_f64();
        let current_y_render = current_y.materialize_f64();
        let current_theta = current_scatter
            .theta_data
            .clone()
            .unwrap_or_else(|| cartesian_theta(&current_x_render, &current_y_render));
        let current_r = current_scatter
            .r_data
            .clone()
            .unwrap_or_else(|| cartesian_radius(&current_x_render, &current_y_render));
        let next_theta = prepared.theta.unwrap_or_else(|| current_theta.clone());
        let next_r = prepared.r.unwrap_or_else(|| current_r.clone());
        (next_theta != current_theta || next_r != current_r).then_some((next_theta, next_r))
    } else {
        None
    };
    if let Some((theta, r)) = polar_update.as_ref() {
        validate_polar_scatter_data(theta, r, builtin)?;
    }
    let cartesian_changed = prepared.x.as_ref().is_some_and(|x| *x != current_x)
        || prepared.y.as_ref().is_some_and(|y| *y != current_y);
    let cartesian_update = cartesian_changed.then(|| {
        (
            prepared.x.unwrap_or(current_x),
            prepared.y.unwrap_or(current_y),
        )
    });
    if let Some((x, y)) = cartesian_update.as_ref() {
        if x.len() != y.len() || x.is_empty() {
            return Err(plotting_error(
                builtin,
                format!(
                    "{builtin}: XData and YData must contain the same nonzero number of elements"
                ),
            ));
        }
    }
    if cartesian_update.is_some() && polar_update.is_some() {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: cannot update Cartesian and polar coordinate properties together"),
        ));
    }

    let mut bubble_update = None;
    if let Some(values) = current_scatter.bubble_data() {
        let count = cartesian_update
            .as_ref()
            .map_or(current_scatter.len(), |(x, _)| x.len());
        if polar_update.is_some() {
            return Err(plotting_error(
                builtin,
                "Bubble charts require Cartesian coordinates",
            ));
        }
        for (key, input) in &style_pairs {
            if *key == "sizedata" {
                let sizes = super::point::tensor_from_value(input.value(), builtin)?;
                bubble_update = Some(super::point::bubble_sizes(&sizes, count, builtin)?);
            }
        }
        if bubble_update.is_none() && values.len() != 1 && values.len() != count {
            return Err(plotting_error(
                builtin,
                "SizeData must match the number of bubbles",
            ));
        }
    }

    update_property_plot(
        authority,
        scatter_handle.figure,
        scatter_handle.plot_index,
        guard,
        builtin,
        |plot| {
            if let runmat_plot::plots::figure::PlotElement::Scatter(scatter) = plot {
                if let Some((x, y)) = cartesian_update {
                    let _ = scatter.update_numeric_data(x, y);
                }
                if let Some((theta, r)) = polar_update {
                    replace_polar_scatter_data_unchecked(scatter, theta, r);
                }
                apply_scatter_style_pairs(scatter, &style_pairs, builtin);
                if let Some(values) = bubble_update {
                    scatter.set_bubble_data(values);
                }
            }
        },
    )?;
    Ok(())
}

fn apply_scatter_style_pairs(
    scatter: &mut runmat_plot::plots::ScatterPlot,
    pairs: &[(&str, ValidatedStyleValue<'_>)],
    builtin: &'static str,
) {
    for (key, text_input) in pairs {
        let value = text_input.value();
        match *key {
            "marker" => {
                if let Some(s) = text_input.text() {
                    scatter.marker_style = scatter_marker_from_name(&s, scatter.marker_style);
                }
            }
            "sizedata" => {
                if let Some(v) = value_as_f64(value) {
                    scatter.marker_size = marker_area_points2_to_diameter_px(v);
                }
            }
            "markerfacecolor" => {
                if let Ok(c) = parse_color_value(&LineStyleParseOptions::generic(builtin), value) {
                    let mut color = c;
                    color.w = scatter.color.w;
                    scatter.set_face_color(color);
                }
            }
            "markeredgecolor" => {
                if let Ok(c) = parse_color_value(&LineStyleParseOptions::generic(builtin), value) {
                    let mut color = c;
                    color.w = scatter.edge_color.w;
                    scatter.set_edge_color(color);
                }
            }
            "linewidth" => {
                if let Some(v) = value_as_f64(value) {
                    scatter.set_edge_thickness(v as f32);
                }
            }
            "visible" => {
                scatter.visible = heatmap_on_off_value(value).expect("validated visibility")
            }
            "markerfacealpha" => {
                let mut color = scatter.color;
                color.w = patch_scalar_f64(value).expect("validated alpha") as f32;
                if let Some(colors) = scatter.per_point_colors.as_mut() {
                    for c in colors {
                        c.w = color.w;
                    }
                }
                scatter.set_face_color(color);
            }
            "markeredgealpha" => {
                let mut color = scatter.edge_color;
                color.w = patch_scalar_f64(value).expect("validated alpha") as f32;
                scatter.set_edge_color(color);
            }
            "displayname" => scatter.label = text_input.text(),
            _ => {}
        }
    }
}

fn apply_scatter_style_only(
    authority: &super::state::PropertyMutationTarget,

    scatter_handle: &super::state::SimplePlotHandleState,
    pairs: &[(String, &Value)],
    builtin: &'static str,
    guard: Option<PlotUpdateGuard>,
) -> BuiltinResult<()> {
    let style_pairs: Vec<_> = pairs
        .iter()
        .map(|(name, value)| (name.as_str(), *value))
        .map(|(key, value)| Ok((key, ValidatedStyleValue::new(value, builtin)?)))
        .collect::<BuiltinResult<Vec<_>>>()?;
    update_property_plot(
        authority,
        scatter_handle.figure,
        scatter_handle.plot_index,
        guard,
        builtin,
        |plot| {
            if let runmat_plot::plots::figure::PlotElement::Scatter(scatter) = plot {
                apply_scatter_style_pairs(scatter, &style_pairs, builtin);
            }
        },
    )
}

fn validate_polar_scatter_data(
    theta: &[f64],
    r: &[f64],
    builtin: &'static str,
) -> BuiltinResult<()> {
    if theta.len() != r.len() {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: ThetaData and RData must contain the same number of elements"),
        ));
    }
    if theta.is_empty() {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: ThetaData and RData cannot be empty"),
        ));
    }
    Ok(())
}

fn replace_polar_scatter_data_unchecked(
    scatter: &mut runmat_plot::plots::ScatterPlot,
    theta: Vec<f64>,
    r: Vec<f64>,
) {
    let x_data = theta
        .iter()
        .zip(r.iter())
        .map(|(theta, r)| r * theta.cos())
        .collect();
    let y_data = theta
        .iter()
        .zip(r.iter())
        .map(|(theta, r)| r * theta.sin())
        .collect();
    let point_count = theta.len();
    scatter
        .update_data(x_data, y_data)
        .expect("validated polar scatter data can update cartesian scatter data");
    if scatter
        .per_point_sizes
        .as_ref()
        .is_some_and(|sizes| sizes.len() != point_count)
    {
        scatter.per_point_sizes = None;
    }
    if scatter
        .per_point_colors
        .as_ref()
        .is_some_and(|colors| colors.len() != point_count)
    {
        scatter.per_point_colors = None;
    }
    if scatter
        .color_values
        .as_ref()
        .is_some_and(|values| values.len() != point_count)
    {
        scatter.color_values = None;
        scatter.color_limits = None;
    }
    scatter.theta_data = Some(theta);
    scatter.r_data = Some(r);
}

fn scatter_size_data_value(scatter: &runmat_plot::plots::ScatterPlot) -> Value {
    if let Some(values) = scatter.bubble_data() {
        return if let [v] = values {
            Value::Num(*v)
        } else {
            tensor_from_vec(values.to_vec())
        };
    }
    match scatter.per_point_sizes.as_ref() {
        Some(sizes) => tensor_from_vec(
            sizes
                .iter()
                .map(|size| marker_diameter_px_to_area_points2(*size))
                .collect(),
        ),
        None => Value::Num(marker_diameter_px_to_area_points2(scatter.marker_size)),
    }
}

fn cartesian_theta(x: &[f64], y: &[f64]) -> Vec<f64> {
    x.iter().zip(y.iter()).map(|(x, y)| y.atan2(*x)).collect()
}

fn cartesian_radius(x: &[f64], y: &[f64]) -> Vec<f64> {
    x.iter().zip(y.iter()).map(|(x, y)| x.hypot(*y)).collect()
}

fn apply_bar_property(
    authority: &super::state::PropertyMutationTarget,

    bar_handle: &super::state::SimplePlotHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let text_input = ValidatedStyleValue::new(value, builtin)?;
    if key == "colordata" {
        let invalid = || {
            plotting_error(
                builtin,
                format!(
                    "{builtin}: bar CData requires one RGB row per bar with components in [0,1]"
                ),
            )
        };
        let Value::Tensor(t) = value else {
            return Err(invalid());
        };
        let [rows, 3] = t.shape() else {
            return Err(invalid());
        };
        let n = *rows;
        let data = tensor::tensor_values_f64(t);
        if n.checked_mul(3) != Some(data.len()) || data.iter().any(|v| !(0.0..=1.0).contains(v)) {
            return Err(invalid());
        }
        return super::state::try_update_plot_element_for_property(
            authority,
            bar_handle.figure,
            bar_handle.plot_index,
            |plot| {
                let runmat_plot::plots::figure::PlotElement::Bar(bar) = plot else {
                    return Err(invalid());
                };
                if n != bar.bar_count() {
                    return Err(invalid());
                }
                let colors = (0..n)
                    .map(|i| {
                        glam::Vec4::new(
                            data[i] as f32,
                            data[i + n] as f32,
                            data[i + 2 * n] as f32,
                            bar.color.w,
                        )
                    })
                    .collect();
                bar.set_per_bar_colors(colors);
                Ok(())
            },
        )
        .map_err(|err| map_figure_error(builtin, err))?;
    }
    let flat = key == "facecolor"
        && text_input
            .text()
            .is_some_and(|s| s.eq_ignore_ascii_case("flat"));
    let no_edge = key == "edgecolor"
        && text_input
            .text()
            .is_some_and(|s| s.eq_ignore_ascii_case("none"));
    let color = if matches!(key, "facecolor" | "color" | "edgecolor") && !flat && !no_edge {
        Some(parse_color_value(
            &LineStyleParseOptions::generic(builtin),
            value,
        )?)
    } else {
        None
    };
    let outline_style = if key == "linestyle" {
        let label = text_input
            .text()
            .ok_or_else(|| plotting_error(builtin, format!("{builtin}: LineStyle must be text")))?;
        Some(super::style::parse_line_style_name(
            &LineStyleParseOptions::generic(builtin),
            &label.to_ascii_lowercase(),
        )?)
    } else {
        None
    };
    super::state::update_plot_element_for_property(
        authority,
        bar_handle.figure,
        bar_handle.plot_index,
        |plot| {
            if let runmat_plot::plots::figure::PlotElement::Bar(bar) = plot {
                match key {
                    "facecolor" | "color" => {
                        if let Some(c) = color {
                            bar.clear_per_bar_colors();
                            bar.apply_face_style(c, bar.bar_width);
                        } else if bar.per_bar_colors().is_none() {
                            bar.set_per_bar_colors(vec![bar.color; bar.bar_count()]);
                        }
                    }
                    "edgecolor" => bar.apply_outline_style(color, bar.outline_width),
                    "linestyle" => {
                        if let Some(style) = outline_style {
                            bar.outline_style = style;
                        }
                    }
                    "barwidth" => {
                        if let Some(v) = value_as_f64(value) {
                            bar.bar_width = v as f32;
                        }
                    }
                    "displayname" => {
                        bar.label = text_input.text();
                    }
                    _ => {}
                }
            }
        },
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    Ok(())
}

#[derive(Clone, Debug)]
enum SurfacePropertyUpdate {
    FaceAlpha(f32),
    DisplayName(Option<String>),
    Visible(bool),
    Colormap(ColorMap),
    Shading(ShadingMode),
    Edges(bool, Option<glam::Vec4>),
    FlattenZ(bool),
    Lighting(bool),
    FaceColor(glam::Vec4),
    FaceNone,
    ColorDataMapping(runmat_plot::plots::surface::SurfaceColorMapping),
}

fn apply_surface_property(
    authority: &super::state::PropertyMutationTarget,

    surface_handle: &super::state::SimplePlotHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    if key == "colordata" {
        let data = line_numeric_data(value, "CData", builtin)?;
        return super::state::try_update_plot_element_for_property(
            authority,
            surface_handle.figure,
            surface_handle.plot_index,
            |plot| match plot {
                runmat_plot::plots::figure::PlotElement::Surface(surface) => {
                    surface.set_color_source(data)
                }
                _ => Err("invalid surface handle".into()),
            },
        )
        .map_err(|error| map_figure_error(builtin, error))?
        .map_err(|error| plotting_error(builtin, format!("{builtin}: {error}")));
    }
    if matches!(key, "xdata" | "ydata" | "zdata") {
        return apply_surface_data_property(authority, surface_handle, key, value, builtin);
    }

    let update = surface_property_update(key, value, builtin)?;
    super::state::update_plot_element_for_property(
        authority,
        surface_handle.figure,
        surface_handle.plot_index,
        |plot| {
            if let runmat_plot::plots::figure::PlotElement::Surface(surface) = plot {
                match &update {
                    SurfacePropertyUpdate::FaceAlpha(alpha) => surface.alpha = *alpha,
                    SurfacePropertyUpdate::DisplayName(label) => surface.label = label.clone(),
                    SurfacePropertyUpdate::Visible(visible) => surface.visible = *visible,
                    SurfacePropertyUpdate::Colormap(colormap) => {
                        surface.colormap = colormap.clone()
                    }
                    SurfacePropertyUpdate::Shading(shading) => surface.shading_mode = *shading,
                    SurfacePropertyUpdate::Edges(enabled, color) => {
                        surface.set_edges(*enabled, *color)
                    }
                    SurfacePropertyUpdate::FlattenZ(flatten_z) => surface.flatten_z = *flatten_z,
                    SurfacePropertyUpdate::Lighting(enabled) => surface.lighting_enabled = *enabled,
                    SurfacePropertyUpdate::FaceColor(color) => {
                        surface.colormap = ColorMap::Custom(*color, *color);
                        surface.shading_mode = ShadingMode::None;
                        surface.lighting_enabled = false;
                    }
                    SurfacePropertyUpdate::FaceNone => surface.alpha = 0.0,
                    SurfacePropertyUpdate::ColorDataMapping(mapping) => {
                        surface.set_color_mapping(*mapping);
                    }
                }
            }
        },
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    Ok(())
}

fn apply_surface_data_property(
    authority: &super::state::PropertyMutationTarget,

    surface_handle: &super::state::SimplePlotHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let current = authority
        .plot_snapshot(surface_handle.figure, surface_handle.plot_index)
        .map_err(|err| map_figure_error(builtin, err))?;
    let runmat_plot::plots::figure::PlotElement::Surface(current_surface) = current else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid surface handle"),
        ));
    };
    let z_grid = current_surface.z_data.clone().ok_or_else(|| {
        plotting_error(
            builtin,
            format!("{builtin}: changing {key} for GPU-only surface data is not supported yet"),
        )
    })?;
    let (x_len, y_len) = surface_grid_size(&z_grid)?;

    let next = match key {
        "xdata" => {
            let data = surface_coordinate_data_from_value(value, "XData", builtin)?;
            let (x_grid, y_grid, z_grid) = match data {
                SurfaceCoordinateData::Vector(axis) => {
                    if axis.len() != x_len {
                        return Err(plotting_error(
                            builtin,
                            format!("{builtin}: XData vector length must match surface column count {x_len}"),
                        ));
                    }
                    let y_grid = current_surface
                        .y_grid
                        .clone()
                        .unwrap_or_else(|| axis_to_y_grid(&current_surface.y_data, x_len));
                    (axis_to_x_grid(&axis, y_len), y_grid, z_grid)
                }
                SurfaceCoordinateData::Grid(grid) => {
                    validate_surface_grid_shape(&grid, x_len, y_len, "XData", builtin)?;
                    let y_grid = current_surface
                        .y_grid
                        .clone()
                        .unwrap_or_else(|| axis_to_y_grid(&current_surface.y_data, x_len));
                    (grid, y_grid, z_grid)
                }
            };
            SurfaceDataUpdate::CoordinateGrids {
                x_grid,
                y_grid,
                z_grid,
            }
        }
        "ydata" => {
            let data = surface_coordinate_data_from_value(value, "YData", builtin)?;
            let (x_grid, y_grid, z_grid) = match data {
                SurfaceCoordinateData::Vector(axis) => {
                    if axis.len() != y_len {
                        return Err(plotting_error(
                            builtin,
                            format!("{builtin}: YData vector length must match surface row count {y_len}"),
                        ));
                    }
                    let x_grid = current_surface
                        .x_grid
                        .clone()
                        .unwrap_or_else(|| axis_to_x_grid(&current_surface.x_data, y_len));
                    (x_grid, axis_to_y_grid(&axis, x_len), z_grid)
                }
                SurfaceCoordinateData::Grid(grid) => {
                    validate_surface_grid_shape(&grid, x_len, y_len, "YData", builtin)?;
                    let x_grid = current_surface
                        .x_grid
                        .clone()
                        .unwrap_or_else(|| axis_to_x_grid(&current_surface.x_data, y_len));
                    (x_grid, grid, z_grid)
                }
            };
            SurfaceDataUpdate::CoordinateGrids {
                x_grid,
                y_grid,
                z_grid,
            }
        }
        "zdata" => {
            let z_grid = surface_z_grid_from_value(value, y_len, x_len, builtin)?;
            if let (Some(x_grid), Some(y_grid)) = (
                current_surface.x_grid.clone(),
                current_surface.y_grid.clone(),
            ) {
                SurfaceDataUpdate::CoordinateGrids {
                    x_grid,
                    y_grid,
                    z_grid,
                }
            } else {
                SurfaceDataUpdate::AxisData {
                    x_data: current_surface.x_data.clone(),
                    y_data: current_surface.y_data.clone(),
                    z_grid,
                }
            }
        }
        other => {
            return Err(plotting_error(
                builtin,
                format!("{builtin}: unsupported surface property `{other}`"),
            ))
        }
    };

    super::state::update_plot_element_for_property(
        authority,
        surface_handle.figure,
        surface_handle.plot_index,
        |plot| {
            if let runmat_plot::plots::figure::PlotElement::Surface(surface) = plot {
                match &next {
                    SurfaceDataUpdate::AxisData {
                        x_data,
                        y_data,
                        z_grid,
                    } => {
                        let _ = surface.update_axis_data(
                            x_data.clone(),
                            y_data.clone(),
                            z_grid.clone(),
                        );
                    }
                    SurfaceDataUpdate::CoordinateGrids {
                        x_grid,
                        y_grid,
                        z_grid,
                    } => {
                        let _ = surface.update_coordinate_grids(
                            x_grid.clone(),
                            y_grid.clone(),
                            z_grid.clone(),
                        );
                    }
                }
            }
        },
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    Ok(())
}

enum SurfaceDataUpdate {
    AxisData {
        x_data: Vec<f64>,
        y_data: Vec<f64>,
        z_grid: Vec<Vec<f64>>,
    },
    CoordinateGrids {
        x_grid: Vec<Vec<f64>>,
        y_grid: Vec<Vec<f64>>,
        z_grid: Vec<Vec<f64>>,
    },
}

enum SurfaceCoordinateData {
    Vector(Vec<f64>),
    Grid(Vec<Vec<f64>>),
}

fn surface_property_update(
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<SurfacePropertyUpdate> {
    match key {
        "cdatamapping" => Ok(SurfacePropertyUpdate::ColorDataMapping(
            parse_color_data_mapping(value, builtin)?,
        )),
        "facealpha" | "alpha" => {
            let alpha = value_as_f64(value).ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: FaceAlpha must be numeric"))
            })?;
            Ok(SurfacePropertyUpdate::FaceAlpha(
                alpha.clamp(0.0, 1.0) as f32
            ))
        }
        "displayname" | "label" => Ok(SurfacePropertyUpdate::DisplayName(
            value_as_string(value)
                .map_err(|source| {
                    crate::builtins::plotting::plotting_error_with_source(
                        builtin,
                        source.to_string(),
                        source,
                    )
                })?
                .map(|s| s.to_string()),
        )),
        "visible" => {
            let visible = value_as_bool(value).ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: Visible must be logical"))
            })?;
            Ok(SurfacePropertyUpdate::Visible(visible))
        }
        "colormap" => {
            if let Some(name) = value_as_string(value).map_err(|source| {
                crate::builtins::plotting::plotting_error_with_source(
                    builtin,
                    source.to_string(),
                    source,
                )
            })? {
                return Ok(SurfacePropertyUpdate::Colormap(parse_colormap_name(
                    &name, builtin,
                )?));
            }
            let color = parse_color_value(&LineStyleParseOptions::generic(builtin), value)?;
            Ok(SurfacePropertyUpdate::Colormap(ColorMap::Custom(
                color, color,
            )))
        }
        "shading" => Ok(SurfacePropertyUpdate::Shading(surface_shading_from_value(
            value, builtin,
        )?)),
        "edgecolor" => {
            let (enabled, color) = super::style::surface_edges(
                &super::style::LineStyleParseOptions::generic(builtin),
                value,
            )?;
            Ok(SurfacePropertyUpdate::Edges(enabled, color))
        }
        "facecolor" | "color" => surface_face_color_update(value, builtin),
        "flattenz" => {
            let flatten_z = value_as_bool(value).ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: FlattenZ must be logical"))
            })?;
            Ok(SurfacePropertyUpdate::FlattenZ(flatten_z))
        }
        "lighting" => Ok(SurfacePropertyUpdate::Lighting(
            surface_lighting_from_value(value, builtin)?,
        )),
        other => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported surface property `{other}`"),
        )),
    }
}

fn apply_function_surface_property(
    authority: &super::state::PropertyMutationTarget,

    function_surface: &super::state::FunctionSurfaceHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    match key {
        "facealpha" | "alpha" | "displayname" | "label" | "facecolor" | "color" | "edgecolor"
        | "lighting" | "visible" | "colormap" => {
            let surface_handle = super::state::SimplePlotHandleState {
                figure: function_surface.figure,
                axes_index: function_surface.axes_index,
                plot_index: function_surface.plot_index,
            };
            apply_surface_property(authority, &surface_handle, key, value, builtin)
        }
        "meshdensity" | "xrange" | "yrange" | "function" | "xfunction" | "yfunction"
        | "zfunction" => Err(plotting_error(
            builtin,
            format!(
                "{builtin}: changing {key} after function surface sampling is not supported yet"
            ),
        )),
        _ => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported function surface property `{key}`"),
        )),
    }
}

fn apply_function_contour_property(
    authority: &super::state::PropertyMutationTarget,

    function_contour: &super::state::FunctionContourHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    match key {
        "linewidth" | "displayname" => {
            let contour_handle = super::state::SimplePlotHandleState {
                figure: function_contour.figure,
                axes_index: function_contour.axes_index,
                plot_index: function_contour.plot_index,
            };
            apply_contour_property(authority, &contour_handle, key, value, builtin)
        }
        "meshdensity" | "xrange" | "yrange" | "function" | "fill" => Err(plotting_error(
            builtin,
            format!("{builtin}: changing {key} after fcontour sampling is not supported yet"),
        )),
        _ => Ok(()),
    }
}

fn apply_binscatter_property(
    authority: &super::state::PropertyMutationTarget,

    binscatter: &super::state::BinscatterHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let text_input = ValidatedStyleValue::new(value, builtin)?;
    let mut next = binscatter.clone();
    match key {
        "numbins" => {
            next.num_bins = binscatter::parse_num_bins(value)?;
            next.auto_bins = false;
        }
        "showemptybins" => {
            next.show_empty_bins = binscatter::option_bool(value, "ShowEmptyBins")?;
        }
        "xlimits" => {
            next.x_limits_option = Some(binscatter::parse_limits(value, "XLimits")?);
        }
        "ylimits" => {
            next.y_limits_option = Some(binscatter::parse_limits(value, "YLimits")?);
        }
        "xdata" => {
            next.x_data = binscatter_numeric_data(value, "XData", builtin)?;
        }
        "ydata" => {
            next.y_data = binscatter_numeric_data(value, "YData", builtin)?;
        }
        "facealpha" => {
            let alpha = value_as_f64(value).ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: FaceAlpha must be numeric"))
            })?;
            binscatter::validate_face_alpha(alpha)?;
            next.face_alpha = alpha;
        }
        "displayname" => {
            next.display_name = text_input.text();
        }
        other => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported binscatter property `{other}`"),
        ))?,
    }
    recompute_binscatter_chart(authority, next, builtin)
}

fn binscatter_numeric_data(
    value: &Value,
    name: &str,
    builtin: &'static str,
) -> BuiltinResult<Tensor> {
    let tensor = tensor::value_to_tensor(value)
        .map_err(|_| plotting_error(builtin, format!("{builtin}: {name} must be numeric")))?;
    if tensor.shape().iter().filter(|&&dim| dim > 1).count() > 1 {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: {name} must be a real numeric vector"),
        ));
    }
    Ok(tensor)
}

fn recompute_binscatter_chart(
    authority: &super::state::PropertyMutationTarget,

    mut next: super::state::BinscatterHandleState,
    builtin: &'static str,
) -> BuiltinResult<()> {
    if next.x_data.len() != next.y_data.len() {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: XData and YData must contain the same number of elements"),
        ));
    }
    if next.auto_bins {
        next.num_bins = [
            binscatter::auto_bin_count(&next.x_data, next.x_limits_option.as_ref(), 100)?,
            binscatter::auto_bin_count(&next.y_data, next.y_limits_option.as_ref(), 100)?,
        ];
    }
    let color_limits = current_binscatter_color_limits(authority, &next, builtin)?;
    let chart = binscatter::build_binscatter_chart(
        &next.x_data,
        &next.y_data,
        next.num_bins,
        next.x_limits_option.as_ref(),
        next.y_limits_option.as_ref(),
        next.show_empty_bins,
        next.face_alpha,
        next.display_name.as_deref(),
        color_limits,
    )?;
    let x_limits = (
        *chart.x_bin_edges.first().unwrap_or(&0.0),
        *chart.x_bin_edges.last().unwrap_or(&1.0),
    );
    let y_limits = (
        *chart.y_bin_edges.first().unwrap_or(&0.0),
        *chart.y_bin_edges.last().unwrap_or(&1.0),
    );
    let surface = chart.surface.clone();
    super::state::update_image_plot_for_property(
        authority,
        next.figure,
        next.plot_index,
        |existing| {
            *existing = surface;
        },
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    super::state::update_binscatter_handle_for_plot_for_property(
        authority,
        next.figure,
        next.plot_index,
        |state| {
            state.values = chart.values;
            state.x_bin_edges = chart.x_bin_edges;
            state.y_bin_edges = chart.y_bin_edges;
            state.x_data = next.x_data;
            state.y_data = next.y_data;
            state.num_bins = next.num_bins;
            state.auto_bins = next.auto_bins;
            state.x_limits_option = next.x_limits_option;
            state.y_limits_option = next.y_limits_option;
            state.x_limits = x_limits;
            state.y_limits = y_limits;
            state.show_empty_bins = next.show_empty_bins;
            state.face_alpha = next.face_alpha;
            state.display_name = next.display_name;
        },
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    Ok(())
}

fn current_binscatter_color_limits(
    authority: &super::state::PropertyMutationTarget,

    binscatter: &super::state::BinscatterHandleState,
    builtin: &'static str,
) -> BuiltinResult<Option<(f64, f64)>> {
    let figure = authority
        .figure_snapshot(binscatter.figure)
        .map_err(|err| map_figure_error(builtin, err))?;
    let plot = figure
        .plots()
        .nth(binscatter.plot_index)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: invalid binscatter handle")))?;
    let runmat_plot::plots::figure::PlotElement::Surface(surface) = plot else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid binscatter handle"),
        ));
    };
    Ok(surface.color_limits)
}

fn apply_patch_property(
    authority: &super::state::PropertyMutationTarget,

    patch_handle: &super::state::SimplePlotHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let text_input = ValidatedStyleValue::new(value, builtin)?;
    if key == "cdatamapping" {
        let mapping = parse_color_data_mapping(value, builtin)?;
        return super::state::update_plot_element_for_property(
            authority,
            patch_handle.figure,
            patch_handle.plot_index,
            |plot| {
                if let runmat_plot::plots::figure::PlotElement::Patch(patch) = plot {
                    patch.set_color_mapping(mapping);
                }
            },
        )
        .map_err(|error| map_figure_error(builtin, error));
    }
    if matches!(key, "colordata" | "facevertexcdata") {
        let data = line_numeric_data(value, "CData", builtin)?;
        return super::state::try_update_plot_element_for_property(
            authority,
            patch_handle.figure,
            patch_handle.plot_index,
            |plot| match plot {
                runmat_plot::plots::figure::PlotElement::Patch(patch) => {
                    let (x, y, _, _, _, _) = patch.source_data();
                    let kind =
                        if key == "colordata" && x.is_some() && y.is_some() && data.len() != 1 {
                            runmat_plot::plots::PatchColorSourceKind::CoordinateGrid
                        } else {
                            runmat_plot::plots::PatchColorSourceKind::FaceVertex
                        };
                    patch.set_color_data_kind(data, kind)
                }
                _ => Err("invalid patch handle".into()),
            },
        )
        .map_err(|error| map_figure_error(builtin, error))?
        .map_err(|error| plotting_error(builtin, format!("{builtin}: {error}")));
    }
    if key == "facecolor"
        && text_input
            .text()
            .is_some_and(|text| text.trim().eq_ignore_ascii_case("interp"))
    {
        return super::state::try_update_plot_element_for_property(
            authority,
            patch_handle.figure,
            patch_handle.plot_index,
            |plot| match plot {
                runmat_plot::plots::figure::PlotElement::Patch(patch) => patch
                    .set_face_color_mode_checked(runmat_plot::plots::PatchFaceColorMode::Interp),
                _ => Err("invalid patch handle".into()),
            },
        )
        .map_err(|error| map_figure_error(builtin, error))?
        .map_err(|error| plotting_error(builtin, format!("{builtin}: {error}")));
    }
    if !matches!(
        key,
        "facecolor"
            | "color"
            | "edgecolor"
            | "facealpha"
            | "edgealpha"
            | "linewidth"
            | "displayname"
            | "visible"
    ) {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported patch property `{key}`"),
        ));
    }
    match key {
        "facealpha" | "edgealpha" => {
            let alpha = value_as_f64(value).ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: {key} must be numeric"))
            })?;
            if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
                return Err(plotting_error(
                    builtin,
                    format!("{builtin}: {key} must be in the range [0, 1]"),
                ));
            }
        }
        "linewidth" => {
            let width = patch_scalar_f64(value).ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: LineWidth must be numeric"))
            })?;
            if !width.is_finite() || width <= 0.0 {
                return Err(plotting_error(
                    builtin,
                    format!("{builtin}: LineWidth must be a positive finite value"),
                ));
            }
        }
        "visible" => {
            validate_patch_visible(value, builtin)?;
        }
        _ => {}
    }
    super::state::update_plot_element_for_property(
        authority,
        patch_handle.figure,
        patch_handle.plot_index,
        |plot| {
            if let runmat_plot::plots::figure::PlotElement::Patch(patch) = plot {
                match key {
                    "facecolor" | "color" => {
                        if let Some(text) = text_input.text() {
                            match text.trim().to_ascii_lowercase().as_str() {
                                "none" => patch.set_face_color_mode(
                                    runmat_plot::plots::PatchFaceColorMode::None,
                                ),
                                "flat" => patch.set_face_color_mode(
                                    runmat_plot::plots::PatchFaceColorMode::Flat,
                                ),
                                _ => {
                                    if let Ok(c) = parse_color_value(
                                        &LineStyleParseOptions::generic(builtin),
                                        value,
                                    ) {
                                        patch.set_face_color(c);
                                        patch.set_face_color_mode(
                                            runmat_plot::plots::PatchFaceColorMode::Color,
                                        );
                                    }
                                }
                            }
                        } else if let Ok(c) =
                            parse_color_value(&LineStyleParseOptions::generic(builtin), value)
                        {
                            patch.set_face_color(c);
                            patch
                                .set_face_color_mode(runmat_plot::plots::PatchFaceColorMode::Color);
                        }
                    }
                    "edgecolor" => {
                        if let Some(text) = text_input.text() {
                            if text.trim().eq_ignore_ascii_case("none") {
                                patch.set_edge_color_mode(
                                    runmat_plot::plots::PatchEdgeColorMode::None,
                                );
                            } else if text.trim().eq_ignore_ascii_case("flat") {
                                patch.set_edge_color_mode(
                                    runmat_plot::plots::PatchEdgeColorMode::Flat,
                                );
                            } else if let Ok(c) =
                                parse_color_value(&LineStyleParseOptions::generic(builtin), value)
                            {
                                patch.set_edge_color(c);
                                patch.set_edge_color_mode(
                                    runmat_plot::plots::PatchEdgeColorMode::Color,
                                );
                            }
                        } else if let Ok(c) =
                            parse_color_value(&LineStyleParseOptions::generic(builtin), value)
                        {
                            patch.set_edge_color(c);
                            patch
                                .set_edge_color_mode(runmat_plot::plots::PatchEdgeColorMode::Color);
                        }
                    }
                    "facealpha" => {
                        if let Some(v) = value_as_f64(value) {
                            patch.set_face_alpha(v as f32);
                        }
                    }
                    "edgealpha" => {
                        if let Some(v) = value_as_f64(value) {
                            patch.set_edge_alpha(v as f32);
                        }
                    }
                    "linewidth" => {
                        if let Some(v) = value_as_f64(value) {
                            patch.set_line_width(v as f32);
                        }
                    }
                    "displayname" => {
                        patch.set_label(text_input.text());
                    }
                    "visible" => {
                        if let Some(v) = value_as_bool(value) {
                            patch.set_visible(v);
                        }
                    }
                    _ => {}
                }
            }
        },
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    Ok(())
}

fn validate_patch_visible(value: &Value, builtin: &'static str) -> BuiltinResult<()> {
    if let Some(text) = value_as_string(value).map_err(|source| {
        crate::builtins::plotting::plotting_error_with_source(builtin, source.to_string(), source)
    })? {
        if matches!(text.trim().to_ascii_lowercase().as_str(), "on" | "off") {
            return Ok(());
        }
    } else if matches!(value, Value::Bool(_)) {
        return Ok(());
    } else if let Some(value) = patch_scalar_f64(value) {
        if value == 0.0 || value == 1.0 {
            return Ok(());
        }
    }
    Err(plotting_error(
        builtin,
        format!("{builtin}: Visible must be on/off or numeric/logical 0 or 1"),
    ))
}

fn patch_scalar_f64(value: &Value) -> Option<f64> {
    match value {
        Value::Tensor(tensor) if tensor.len() != 1 => None,
        _ => value_as_f64(value),
    }
}

fn apply_line3_property(
    authority: &super::state::PropertyMutationTarget,

    line_handle: &super::state::SimplePlotHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    apply_line3_properties(authority, line_handle, &[(key.to_string(), value)], builtin)
}

fn apply_line3_properties(
    authority: &super::state::PropertyMutationTarget,

    line_handle: &super::state::SimplePlotHandleState,
    pairs: &[(String, &Value)],
    builtin: &'static str,
) -> BuiltinResult<()> {
    let current = authority
        .plot_snapshot(line_handle.figure, line_handle.plot_index)
        .map_err(|err| map_figure_error(builtin, err))?;
    let runmat_plot::plots::figure::PlotElement::Line3(current_line) = current else {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: invalid line handle"),
        ));
    };

    let prepared = prepare_line3_data_updates(pairs, builtin)?;
    let (current_x, current_y, current_z) = line_xyz_data_for_properties(&current_line, builtin)?;
    apply_line3_properties_with_data(
        authority,
        line_handle,
        pairs,
        builtin,
        (current_x, current_y, current_z),
        prepared,
        None,
    )
}

fn apply_line3_properties_with_data(
    authority: &super::state::PropertyMutationTarget,

    line_handle: &super::state::SimplePlotHandleState,
    pairs: &[(String, &Value)],
    builtin: &'static str,
    (current_x, current_y, current_z): PlotXYZ,
    prepared: Line3DataUpdates,
    guard: Option<PlotUpdateGuard>,
) -> BuiltinResult<()> {
    let style_pairs: Vec<_> = prepared
        .style_indices
        .iter()
        .map(|&index| (pairs[index].0.as_str(), pairs[index].1))
        .map(|(key, value)| Ok((key, ValidatedStyleValue::new(value, builtin)?)))
        .collect::<BuiltinResult<Vec<_>>>()?;

    let update_data = prepared.x.as_ref().is_some_and(|x| *x != current_x)
        || prepared.y.as_ref().is_some_and(|y| *y != current_y)
        || prepared.z.as_ref().is_some_and(|z| *z != current_z);
    let next_x = prepared.x.unwrap_or(current_x);
    let next_y = prepared.y.unwrap_or(current_y);
    let next_z = prepared.z.unwrap_or(current_z);
    if update_data
        && (next_x.is_empty() || next_x.len() != next_y.len() || next_x.len() != next_z.len())
    {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: XData, YData, and ZData must contain the same nonzero number of elements"),
        ));
    }

    update_property_plot(
        authority,
        line_handle.figure,
        line_handle.plot_index,
        guard,
        builtin,
        |plot| {
            if let runmat_plot::plots::figure::PlotElement::Line3(line) = plot {
                if update_data {
                    let _ = line.update_numeric_data(next_x, next_y, next_z);
                }
                apply_line3_style_pairs(line, &style_pairs, builtin);
            }
        },
    )?;
    Ok(())
}

fn apply_line3_style_pairs(
    line: &mut runmat_plot::plots::Line3Plot,
    pairs: &[(&str, ValidatedStyleValue<'_>)],
    builtin: &'static str,
) {
    for (key, text_input) in pairs {
        let value = text_input.value();
        match *key {
            "color" => {
                if let Ok(c) = parse_color_value(&LineStyleParseOptions::generic(builtin), value) {
                    line.color = c;
                }
            }
            "linewidth" => {
                if let Some(v) = value_as_f64(value) {
                    line.line_width = v as f32;
                }
            }
            "linestyle" => {
                if let Some(s) = text_input.text() {
                    line.line_style = parse_line_style_name_for_props(&s);
                }
            }
            "displayname" => line.label = text_input.text(),
            "visible" => {
                if let Some(v) = value_as_bool(value) {
                    line.set_visible(v);
                } else if let Some(s) = text_input.text() {
                    line.set_visible(!matches!(
                        s.trim().to_ascii_lowercase().as_str(),
                        "off" | "false"
                    ));
                }
            }
            _ => {}
        }
    }
}

fn apply_line3_style_only(
    authority: &super::state::PropertyMutationTarget,

    line_handle: &super::state::SimplePlotHandleState,
    pairs: &[(String, &Value)],
    builtin: &'static str,
    guard: Option<PlotUpdateGuard>,
) -> BuiltinResult<()> {
    let style_pairs: Vec<_> = pairs
        .iter()
        .map(|(name, value)| (name.as_str(), *value))
        .map(|(key, value)| Ok((key, ValidatedStyleValue::new(value, builtin)?)))
        .collect::<BuiltinResult<Vec<_>>>()?;
    update_property_plot(
        authority,
        line_handle.figure,
        line_handle.plot_index,
        guard,
        builtin,
        |plot| {
            if let runmat_plot::plots::figure::PlotElement::Line3(line) = plot {
                apply_line3_style_pairs(line, &style_pairs, builtin);
            }
        },
    )
}

fn apply_scatter3_property(
    authority: &super::state::PropertyMutationTarget,

    scatter_handle: &super::state::SimplePlotHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    scatter3_data::apply(
        authority,
        scatter_handle,
        &[(key.to_owned(), value)],
        builtin,
    )
}

fn apply_pie_property(
    authority: &super::state::PropertyMutationTarget,

    pie_handle: &super::state::SimplePlotHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let text_input = ValidatedStyleValue::new(value, builtin)?;
    super::state::update_plot_element_for_property(
        authority,
        pie_handle.figure,
        pie_handle.plot_index,
        |plot| {
            if let runmat_plot::plots::figure::PlotElement::Pie(pie) = plot {
                if key == "displayname" {
                    pie.label = text_input.text();
                }
            }
        },
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    Ok(())
}

fn apply_contour_property(
    authority: &super::state::PropertyMutationTarget,

    contour_handle: &super::state::SimplePlotHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let text_input = ValidatedStyleValue::new(value, builtin)?;
    super::state::update_plot_element_for_property(
        authority,
        contour_handle.figure,
        contour_handle.plot_index,
        |plot| {
            if let runmat_plot::plots::figure::PlotElement::Contour(contour) = plot {
                if key == "displayname" {
                    contour.label = text_input.text();
                } else if key == "linewidth" {
                    if let Some(width) = value_as_f64(value) {
                        contour.line_width = (width as f32).max(0.5);
                    }
                }
            }
        },
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    Ok(())
}

fn apply_contour_fill_property(
    authority: &super::state::PropertyMutationTarget,

    fill_handle: &super::state::SimplePlotHandleState,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let text_input = ValidatedStyleValue::new(value, builtin)?;
    super::state::update_plot_element_for_property(
        authority,
        fill_handle.figure,
        fill_handle.plot_index,
        |plot| {
            if let runmat_plot::plots::figure::PlotElement::ContourFill(fill) = plot {
                if key == "displayname" {
                    fill.label = text_input.text();
                }
            }
        },
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    Ok(())
}

fn apply_line_plot_properties(
    line: &mut runmat_plot::plots::LinePlot,
    key: &str,
    text_input: ValidatedStyleValue<'_>,
    builtin: &'static str,
) {
    let value = text_input.value();
    match key {
        "color" => {
            if let Ok(c) = parse_color_value(&LineStyleParseOptions::generic(builtin), value) {
                line.color = c;
            }
        }
        "linewidth" => {
            if let Some(v) = value_as_f64(value) {
                line.line_width = v as f32;
            }
        }
        "linestyle" => {
            if let Some(s) = text_input.text() {
                line.line_style = parse_line_style_name_for_props(&s);
            }
        }
        "displayname" => {
            line.label = text_input.text();
        }
        "handlevisibility" => {
            if let Ok(visibility) =
                parse_handle_visibility(&LineStyleParseOptions::generic(builtin), value)
            {
                line.handle_visibility = visibility;
            }
        }
        "marker" => {
            if let Some(s) = text_input.text() {
                line.marker = marker_from_name(&s, line.marker.clone());
            }
        }
        "markersize" => {
            if let Some(v) = value_as_f64(value) {
                if let Some(marker) = &mut line.marker {
                    marker.size = v as f32;
                }
            }
        }
        "markerfacecolor" => {
            if let Ok(c) = parse_color_value(&LineStyleParseOptions::generic(builtin), value) {
                if let Some(marker) = &mut line.marker {
                    marker.face_color = c;
                }
            }
        }
        "markeredgecolor" => {
            if let Ok(c) = parse_color_value(&LineStyleParseOptions::generic(builtin), value) {
                if let Some(marker) = &mut line.marker {
                    marker.edge_color = c;
                }
            }
        }
        "filled" => {
            if let Some(v) = value_as_bool(value) {
                if let Some(marker) = &mut line.marker {
                    marker.filled = v;
                }
            }
        }
        "visible" => {
            if let Some(v) = value_as_bool(value) {
                line.set_visible(v);
            } else if let Some(s) = text_input.text() {
                line.set_visible(!matches!(
                    s.trim().to_ascii_lowercase().as_str(),
                    "off" | "false"
                ));
            }
        }
        _ => {}
    }
}

fn line_numeric_data(
    value: &Value,
    name: &str,
    builtin: &'static str,
) -> BuiltinResult<NumericPlotData> {
    let tensor = tensor::value_to_tensor(value)
        .map_err(|_| plotting_error(builtin, format!("{builtin}: {name} must be numeric")))?;
    let shape = tensor.shape().to_vec();
    let storage = tensor
        .into_numeric_storage()
        .map_err(|err| plotting_error(builtin, format!("{builtin}: {name}: {err}")))?;
    NumericPlotData::new(storage, shape)
        .map_err(|err| plotting_error(builtin, format!("{builtin}: {name}: {err}")))
}

fn line_xy_data_for_properties(
    line: &runmat_plot::plots::LinePlot,
    builtin: &'static str,
) -> BuiltinResult<(NumericPlotData, NumericPlotData)> {
    if let (Some(x), Some(y)) = line.source_data() {
        return Ok((x.clone(), y.clone()));
    }
    Err(plotting_error(
        builtin,
        format!("{builtin}: line source data requires async property access"),
    ))
}

fn line_xyz_data_for_properties(
    line: &runmat_plot::plots::Line3Plot,
    builtin: &'static str,
) -> BuiltinResult<(NumericPlotData, NumericPlotData, NumericPlotData)> {
    if let (Some(x), Some(y), Some(z)) = line.source_data() {
        return Ok((x.clone(), y.clone(), z.clone()));
    }
    Err(plotting_error(
        builtin,
        format!("{builtin}: plot3 source data requires async property access"),
    ))
}

fn scatter_xy_data_for_properties(
    scatter: &runmat_plot::plots::ScatterPlot,
    builtin: &'static str,
) -> BuiltinResult<(NumericPlotData, NumericPlotData)> {
    if let (Some(x), Some(y)) = scatter.source_data() {
        return Ok((x.clone(), y.clone()));
    }
    Err(plotting_error(
        builtin,
        format!("{builtin}: scatter source data requires async property access"),
    ))
}

fn numeric_plot_data_value(data: &NumericPlotData) -> Value {
    Value::Tensor(
        Tensor::from_numeric_storage(data.storage().clone(), data.shape().to_vec())
            .expect("validated graphics source data"),
    )
}

fn limits_from_optional_value(
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<Option<(f64, f64)>> {
    if let Some(text) = value_as_string(value).map_err(|source| {
        crate::builtins::plotting::plotting_error_with_source(builtin, source.to_string(), source)
    })? {
        let norm = text.trim().to_ascii_lowercase();
        if matches!(norm.as_str(), "auto" | "tight") {
            return Ok(None);
        }
    }
    Ok(Some(
        crate::builtins::plotting::op_common::limits::limits_from_value(value, builtin)?,
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TickMode {
    Auto,
    Manual,
}

use super::axis_ticks::ticks_from_value;

fn tick_mode_from_value(
    value: &Value,
    builtin: &'static str,
    property: &str,
) -> BuiltinResult<TickMode> {
    let mode = value_as_string(value)
        .map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                builtin,
                source.to_string(),
                source,
            )
        })?
        .ok_or_else(|| {
            plotting_error(builtin, format!("{builtin}: {property} must be a string"))
        })?;
    match mode.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(TickMode::Auto),
        "manual" => Ok(TickMode::Manual),
        _ => Err(plotting_error(
            builtin,
            format!("{builtin}: {property} must be 'auto' or 'manual'"),
        )),
    }
}

fn tick_format_from_value(
    value: &Value,
    builtin: &'static str,
    property: &'static str,
) -> BuiltinResult<String> {
    let format = value_as_string(value)
        .map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                builtin,
                source.to_string(),
                source,
            )
        })?
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: {property} must be text")))?;
    Ok(runmat_plot::core::plot_renderer::plot_utils::canonical_tick_label_format(&format))
}

/// Axes `TickLabelInterpreter`: 'tex' (default), 'latex' or 'none'.
pub(super) fn tick_label_interpreter_from_value(
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<String> {
    text_alignment(
        &ValidatedStyleValue::new(value, builtin)?,
        builtin,
        "TickLabelInterpreter",
        &["tex", "latex", "none"],
    )
}

fn finite_angle_from_value(
    value: &Value,
    builtin: &'static str,
    property: &'static str,
) -> BuiltinResult<f64> {
    let angle = scalar_numeric_value(value)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: {property} must be numeric")))?;
    if angle.is_finite() {
        Ok(angle)
    } else {
        Err(plotting_error(
            builtin,
            format!("{builtin}: {property} must be finite"),
        ))
    }
}

fn scalar_numeric_value(value: &Value) -> Option<f64> {
    match value {
        Value::Num(value) => Some(*value),
        Value::Int(value) => Some(value.to_f64()),
        Value::Tensor(tensor) if tensor::is_scalar_tensor(tensor) => {
            Some(tensor::tensor_values_f64(tensor)[0])
        }
        _ => None,
    }
}

fn tick_format_or_default(format: Option<&str>) -> String {
    runmat_plot::core::plot_renderer::plot_utils::canonical_tick_label_format(
        format.unwrap_or("%g"),
    )
}

fn x_bounds(bounds: Option<(f64, f64, f64, f64)>) -> Option<(f64, f64)> {
    bounds.map(|(x_min, x_max, _, _)| (x_min, x_max))
}

fn y_bounds(bounds: Option<(f64, f64, f64, f64)>) -> Option<(f64, f64)> {
    bounds.map(|(_, _, y_min, y_max)| (y_min, y_max))
}

fn ticks_or_auto(explicit: Option<&[f64]>, bounds: Option<(f64, f64)>) -> Vec<f64> {
    runmat_plot::plots::figure::numeric_ticks_for_readback(explicit, bounds).into_owned()
}

fn tick_value(data: Vec<f64>) -> Value {
    tensor_from_vec(data)
}

fn tick_mode_value<T: ?Sized>(ticks: Option<&T>) -> Value {
    Value::String(if ticks.is_some() { "manual" } else { "auto" }.into())
}

pub(super) fn tick_labels_from_value(
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<Vec<String>> {
    parse_tick_label_values(value, builtin, false)
}

fn set_manual_tick_labels(
    authority: &super::state::PropertyMutationTarget,
    handle: FigureHandle,
    axes_index: usize,
    axis: AxisTickDimension,
    value: &Value,
    builtin: &'static str,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<()> {
    let labels = tick_labels_from_value(value, builtin)?;
    #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
    let labels = if let Some(runtime) = runtime {
        match runtime.try_commit_axis_tick_label_property(authority, axis, labels)? {
            None => return Ok(()),
            Some(labels) => labels,
        }
    } else {
        labels
    };
    #[cfg(not(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host)))]
    let _ = runtime;

    let meta = super::state::axes_metadata_snapshot_for_property(authority, handle, axes_index)
        .map_err(|err| map_figure_error(builtin, err))?;
    let display_bounds = super::state::axis_display_bounds_snapshot_for_axes_for_property(
        authority, handle, axes_index,
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    let ticks = match axis {
        AxisTickDimension::X => ticks_or_auto(meta.x_ticks.as_deref(), x_bounds(display_bounds)),
        AxisTickDimension::Y => ticks_or_auto(meta.y_ticks.as_deref(), y_bounds(display_bounds)),
    };
    let count = ticks.len();
    let (x_ticks, y_ticks) = match axis {
        AxisTickDimension::X => (Some(ticks.into()), meta.y_ticks),
        AxisTickDimension::Y => (meta.x_ticks, Some(ticks.into())),
    };
    super::state::set_axis_ticks_for_axes_for_property(
        authority, handle, axes_index, x_ticks, y_ticks,
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    let labels = Some(labels_padded_to_ticks(labels, count).into());
    let (x_labels, y_labels) = match axis {
        AxisTickDimension::X => (labels, meta.y_tick_labels),
        AxisTickDimension::Y => (meta.x_tick_labels, labels),
    };
    super::state::set_axis_tick_labels_for_axes_for_property(
        authority, handle, axes_index, x_labels, y_labels,
    )
    .map_err(|err| map_figure_error(builtin, err))
}

fn parse_tick_label_values(
    value: &Value,
    builtin: &'static str,
    preserve_char_vectors: bool,
) -> BuiltinResult<Vec<String>> {
    match value {
        Value::String(runmat_value::StringElement::Text(s)) => Ok(vec![s.as_str().to_owned()]),
        Value::StringArray(strings) => strings
            .data()
            .iter()
            .map(|s| {
                s.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| plotting_error(builtin, "tick labels must be text"))
            })
            .collect(),
        Value::Object(object) if crate::builtins::table::is_categorical_operand(value) => {
            Ok(crate::builtins::table::categorical_observation_labels(object)?
                .into_iter()
                .map(|label| label.unwrap_or_else(|| "<undefined>".to_owned()))
                .collect())
        }
        Value::CharArray(chars) if chars.shape().iter().skip(2).any(|n| *n != 1) => Err(
            plotting_error(builtin, "tick labels require a character matrix without additional pages"),
        ),
        Value::CharArray(chars) => {
            // Canonical get returns a cell of char vectors. Unlike rows of
            // a padded char matrix, their trailing spaces are authored data.
            let labels = if preserve_char_vectors && chars.rows == 1 {
                runmat_value::decode_utf16_code_units(chars.data()).map(|text| vec![text])
            } else {
                char_array_rows(chars)
            };
            labels.map_err(|source| plotting_error_with_source(builtin, source.to_string(), source))
        }
        Value::Cell(cell) => {
            let mut labels = Vec::with_capacity(cell.data().len());
            for entry in cell.data() {
                labels.extend(parse_tick_label_values(entry, builtin, preserve_char_vectors)?);
            }
            Ok(labels)
        }
        Value::Tensor(tensor) if tensor::tensor_element_len(tensor) == 0 => Ok(Vec::new()),
        other => Err(plotting_error(
            builtin,
            format!("{builtin}: expected text, categorical labels or an empty numeric array, got {__vt_other}", __vt_other = crate::value_text!(other)),
        )),
    }
}

fn tick_labels_or_auto(
    explicit: Option<&[String]>,
    ticks: Option<&[f64]>,
    bounds: Option<(f64, f64)>,
    format: Option<&str>,
) -> Vec<String> {
    if let Some(labels) = explicit {
        return labels.to_vec();
    }
    let formatter = runmat_plot::core::plot_utils::TickLabelFormatter::new(format);
    ticks_or_auto(ticks, bounds)
        .into_iter()
        .map(|tick| formatter.format(tick))
        .collect()
}

fn labels_padded_to_ticks(mut labels: Vec<String>, tick_count: usize) -> Vec<String> {
    if labels.len() < tick_count {
        labels.resize(tick_count, String::new());
    }
    labels
}

fn tick_label_value(labels: Vec<String>) -> Value {
    let values = labels
        .iter()
        .map(|label| Value::CharArray(CharArray::new_row(label)))
        .collect::<Vec<_>>();
    Value::Cell(CellArray::new(values, 1, labels.len()).expect("valid tick-label cell array"))
}

fn char_array_rows(chars: &CharArray) -> Result<Vec<String>, runmat_value::Utf16DecodeError> {
    if chars.rows == 0 || chars.cols == 0 {
        return Ok(Vec::new());
    }
    (0..chars.rows)
        .map(|row| {
            let start = row * chars.cols;
            let end = start + chars.cols;
            Ok(
                runmat_value::decode_utf16_code_units(&chars.data()[start..end])?
                    .trim_end()
                    .to_string(),
            )
        })
        .collect()
}

fn parse_colormap_name(
    name: &str,
    builtin: &'static str,
) -> BuiltinResult<runmat_plot::plots::surface::ColorMap> {
    runmat_plot::plots::surface::ColorMap::from_name(name).ok_or_else(|| {
        plotting_error(
            builtin,
            format!("{builtin}: unknown colormap '{}'", name.trim()),
        )
    })
}

fn apply_axes_text_alias(
    authority: &super::state::PropertyMutationTarget,

    handle: FigureHandle,
    axes_index: usize,
    kind: PlotObjectKind,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let text_input = ValidatedStyleValue::new(value, builtin)?;
    if let Some(text) = text_input.text() {
        super::state::set_text_properties_for_axes_for_property(
            authority,
            handle,
            axes_index,
            kind,
            Some(text),
            None,
        )
        .map_err(|err| map_figure_error(builtin, err))?;
        return Ok(());
    }

    let source = selected_decoration_source(value, kind, builtin)?;
    let (_, src_axes) = source.child.figure_axes();
    let meta = super::state::axes_metadata_for_read(&source.figure, src_axes)
        .ok_or_else(|| map_figure_error(builtin, super::state::FigureError::InvalidAxesHandle))?;
    let (text, style) = match kind {
        PlotObjectKind::Title => (meta.title, meta.title_style),
        PlotObjectKind::Subtitle => (meta.subtitle, meta.subtitle_style),
        PlotObjectKind::XLabel => (meta.x_label, meta.x_label_style),
        PlotObjectKind::YLabel => (meta.y_label, meta.y_label_style),
        PlotObjectKind::ZLabel => (meta.z_label, meta.z_label_style),
        PlotObjectKind::Legend
        | PlotObjectKind::SuperTitle
        | PlotObjectKind::XAxis
        | PlotObjectKind::YAxis => unreachable!(),
    };
    super::state::set_text_properties_for_axes_for_property(
        authority,
        handle,
        axes_index,
        kind,
        text,
        Some(style),
    )
    .map_err(|err| map_figure_error(builtin, err))?;
    Ok(())
}

fn validate_axes_text_alias(
    kind: PlotObjectKind,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    if value_as_string(value)
        .map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                builtin,
                source.to_string(),
                source,
            )
        })?
        .is_some()
    {
        return Ok(());
    }

    selected_decoration_source(value, kind, builtin).map(|_| ())
}

fn collect_label_strings(builtin: &'static str, args: &[Value]) -> BuiltinResult<Vec<String>> {
    let mut labels = Vec::new();
    for arg in args {
        match arg {
            Value::StringArray(arr) => labels.extend(
                arr.data()
                    .iter()
                    .map(|s| {
                        s.as_str().map(str::to_owned).ok_or_else(|| {
                            plotting_error(builtin, "legend: labels must be strings or char arrays")
                        })
                    })
                    .collect::<BuiltinResult<Vec<_>>>()?,
            ),
            Value::Cell(cell) => {
                for row in 0..cell.rows {
                    for col in 0..cell.cols {
                        let value = cell.get(row, col).map_err(|err| {
                            plotting_error(builtin, format!("legend: invalid label cell: {err}"))
                        })?;
                        labels.push(
                            value_as_string(&value)
                                .map_err(|source| {
                                    crate::builtins::plotting::plotting_error_with_source(
                                        builtin,
                                        source.to_string(),
                                        source,
                                    )
                                })?
                                .ok_or_else(|| {
                                    plotting_error(
                                        builtin,
                                        "legend: labels must be strings or char arrays",
                                    )
                                })?,
                        );
                    }
                }
            }
            _ => labels.push(
                value_as_string(arg)
                    .map_err(|source| {
                        crate::builtins::plotting::plotting_error_with_source(
                            builtin,
                            source.to_string(),
                            source,
                        )
                    })?
                    .ok_or_else(|| {
                        plotting_error(builtin, "legend: labels must be strings or char arrays")
                    })?,
            ),
        }
    }
    Ok(labels)
}

pub(crate) fn handle_scalar(value: &Value, builtin: &'static str) -> BuiltinResult<f64> {
    match value {
        Value::Num(v) => Ok(*v),
        Value::Int(i) => Ok(i.to_f64()),
        Value::Tensor(t) if tensor::is_scalar_tensor(t) => Ok(tensor::tensor_value_f64(t, 0)),
        _ => Err(plotting_error(
            builtin,
            format!("{builtin}: expected plotting handle"),
        )),
    }
}

/// Legend `String`: a 1-by-n cell array of character vectors, as MATLAB reads it.
fn legend_labels_value(labels: Vec<String>) -> Value {
    let count = labels.len();
    let cells = labels
        .iter()
        .map(|label| Value::CharArray(runmat_value::CharArray::new_row(label)))
        .collect();
    Value::Cell(
        runmat_value::CellArray::new(cells, 1, count).expect("legend label shape matches data"),
    )
}

fn text_value(text: Option<String>) -> Value {
    match text {
        Some(text) if text.contains('\n') => {
            let lines: Vec<String> = text.split('\n').map(|s| s.to_string()).collect();
            let count = lines.len();
            Value::StringArray(
                StringArray::new(lines, vec![1, count]).expect("text line shape matches data"),
            )
        }
        Some(text) => Value::string(text),
        None => Value::string(String::new()),
    }
}

fn handles_value(handles: Vec<f64>) -> Value {
    let len = handles.len();
    Value::Tensor(Tensor::new(handles, vec![1, len]).expect("handle row vector"))
}

fn tensor_from_vec(data: Vec<f64>) -> Value {
    let len = data.len();
    Value::Tensor(Tensor::new(data, vec![1, len]).expect("property row vector"))
}

fn string_array_from_vec(data: Vec<String>) -> BuiltinResult<Value> {
    let cols = data.len();
    let array = StringArray::new(data, vec![1, cols])
        .map_err(|e| plotting_error("get", format!("get: {e}")))?;
    Ok(Value::StringArray(array))
}

pub(crate) fn label_strings_from_value(
    value: &Value,
    builtin: &'static str,
    label_context: &str,
) -> BuiltinResult<Vec<String>> {
    match value {
        Value::StringArray(array) => array
            .data()
            .iter()
            .map(|s| {
                s.as_str().map(str::to_owned).ok_or_else(|| {
                    plotting_error(builtin, format!("{label_context} must contain text"))
                })
            })
            .collect(),
        Value::Cell(cell) => cell
            .data()
            .iter()
            .map(|item| {
                value_as_text_string(item)
                    .map_err(|source| {
                        crate::builtins::plotting::plotting_error_with_source(
                            builtin,
                            source.to_string(),
                            source,
                        )
                    })?
                    .ok_or_else(|| {
                        plotting_error(
                            builtin,
                            format!("{builtin}: {label_context} must contain text values"),
                        )
                    })
            })
            .collect(),
        Value::CharArray(chars) if chars.rows == 1 => {
            Ok(vec![runmat_value::decode_utf16_code_units(chars.data())
                .map_err(|source| {
                    crate::builtins::plotting::plotting_error_with_source(
                        builtin,
                        source.to_string(),
                        source,
                    )
                })?])
        }
        Value::String(runmat_value::StringElement::Text(text)) => {
            Ok(vec![text.as_str().to_owned()])
        }
        Value::Tensor(tensor) => Ok((0..tensor.len())
            .map(|index| {
                format_numeric_label(
                    tensor
                        .numeric_value_at(index)
                        .expect("label index is within numeric storage"),
                )
            })
            .collect()),
        Value::Int(i) => Ok(vec![i.decimal_string()]),
        Value::Num(v) => Ok(vec![v.to_string()]),
        other => Err(plotting_error(
            builtin,
            format!(
                "{builtin}: unsupported {label_context} value {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn format_numeric_label(value: NumericScalar) -> String {
    match value {
        NumericScalar::F64(value) => value.to_string(),
        NumericScalar::F32(value) => value.to_string(),
        NumericScalar::I8(value) => value.to_string(),
        NumericScalar::I16(value) => value.to_string(),
        NumericScalar::I32(value) => value.to_string(),
        NumericScalar::I64(value) => value.to_string(),
        NumericScalar::U8(value) => value.to_string(),
        NumericScalar::U16(value) => value.to_string(),
        NumericScalar::U32(value) => value.to_string(),
        NumericScalar::U64(value) => value.to_string(),
    }
}

fn heatmap_on_off_value(value: &Value) -> Option<bool> {
    match value {
        Value::Bool(value) => Some(*value),
        Value::CharArray(chars) => {
            let mut units = chars.data().iter().map(|u| u.raw());
            while units
                .clone()
                .next()
                .is_some_and(|u| char::from_u32(u32::from(u)).is_some_and(char::is_whitespace))
            {
                units.next();
            }
            while units
                .clone()
                .next_back()
                .is_some_and(|u| char::from_u32(u32::from(u)).is_some_and(char::is_whitespace))
            {
                units.next_back();
            }
            let units = units.map(|u| if (65..=90).contains(&u) { u + 32 } else { u });
            if units.clone().eq("on".encode_utf16()) {
                Some(true)
            } else if units.eq("off".encode_utf16()) {
                Some(false)
            } else {
                None
            }
        }
        Value::String(runmat_value::StringElement::Text(text)) => heatmap_on_off_text(text),
        Value::Num(value) => numeric_on_off(*value),
        Value::Int(value) => numeric_on_off(value.to_f64()),
        Value::Tensor(tensor) if tensor::is_scalar_tensor(tensor) => tensor
            .numeric_value_at(0)
            .and_then(|value| numeric_on_off(value.materialize_f64())),
        _ => None,
    }
}

fn heatmap_numeric_scalar_f64(value: &Value) -> Option<f64> {
    match value {
        Value::Num(value) => Some(*value),
        Value::Int(value) => Some(value.to_f64()),
        Value::Tensor(tensor) if tensor::is_scalar_tensor(tensor) => tensor
            .numeric_value_at(0)
            .map(NumericScalar::materialize_f64),
        _ => None,
    }
}

fn heatmap_on_off_text(text: &str) -> Option<bool> {
    match text.trim().to_ascii_lowercase().as_str() {
        "on" => Some(true),
        "off" => Some(false),
        _ => None,
    }
}

fn numeric_on_off(value: f64) -> Option<bool> {
    if value == 0.0 {
        Some(false)
    } else if value == 1.0 {
        Some(true)
    } else {
        None
    }
}

fn surface_x_data_value(surface: &runmat_plot::plots::SurfacePlot) -> Value {
    if let (Some(source), _, _) = surface.source_data() {
        return numeric_plot_data_value(source);
    }
    surface
        .x_grid
        .as_ref()
        .map(|grid| surface_grid_to_tensor(grid))
        .unwrap_or_else(|| tensor_from_vec(surface.x_data.clone()))
}

fn surface_y_data_value(surface: &runmat_plot::plots::SurfacePlot) -> Value {
    if let (_, Some(source), _) = surface.source_data() {
        return numeric_plot_data_value(source);
    }
    surface
        .y_grid
        .as_ref()
        .map(|grid| surface_grid_to_tensor(grid))
        .unwrap_or_else(|| tensor_from_vec(surface.y_data.clone()))
}

fn surface_z_data_value(surface: &runmat_plot::plots::SurfacePlot) -> Value {
    if let (_, _, Some(source)) = surface.source_data() {
        return numeric_plot_data_value(source);
    }
    surface
        .z_data
        .as_ref()
        .map(|grid| surface_grid_to_tensor(grid))
        .unwrap_or_else(|| tensor_from_vec(Vec::new()))
}

fn surface_c_data_value(surface: &runmat_plot::plots::SurfacePlot) -> Value {
    surface
        .color_source()
        .map(numeric_plot_data_value)
        .unwrap_or_else(|| surface_z_data_value(surface))
}

fn surface_color_mapping_name(
    mapping: runmat_plot::plots::surface::SurfaceColorMapping,
) -> &'static str {
    match mapping {
        runmat_plot::plots::surface::SurfaceColorMapping::Scaled => "scaled",
        runmat_plot::plots::surface::SurfaceColorMapping::Direct => "direct",
    }
}

pub(crate) fn parse_color_data_mapping(
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<runmat_plot::plots::surface::SurfaceColorMapping> {
    let value = value_as_string(value)
        .map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                builtin,
                source.to_string(),
                source,
            )
        })?
        .ok_or_else(|| {
            plotting_error(
                builtin,
                format!("{builtin}: CDataMapping must be 'scaled' or 'direct'"),
            )
        })?;
    match value.trim().to_ascii_lowercase().as_str() {
        "scaled" => Ok(runmat_plot::plots::surface::SurfaceColorMapping::Scaled),
        "direct" => Ok(runmat_plot::plots::surface::SurfaceColorMapping::Direct),
        _ => Err(plotting_error(
            builtin,
            format!("{builtin}: CDataMapping must be 'scaled' or 'direct'"),
        )),
    }
}

fn surface_grid_to_tensor(grid: &[Vec<f64>]) -> Value {
    let cols = grid.len();
    let rows = grid.first().map_or(0, Vec::len);
    let mut data = Vec::with_capacity(rows * cols);
    for column in grid {
        data.extend(column.iter().copied());
    }
    Value::Tensor(Tensor::new(data, vec![rows, cols]).expect("surface grid"))
}

fn surface_coordinate_data_from_value(
    value: &Value,
    name: &str,
    builtin: &'static str,
) -> BuiltinResult<SurfaceCoordinateData> {
    let tensor = Tensor::try_from(value)
        .map_err(|_| plotting_error(builtin, format!("{builtin}: {name} must be numeric")))?;
    let data = tensor::tensor_values_f64(&tensor);
    if data.is_empty() {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: {name} must be non-empty"),
        ));
    }
    if tensor.shape().len() > 2 {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: {name} must be a vector or 2-D matrix"),
        ));
    }
    if data.iter().any(|value| !value.is_finite()) {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: {name} must contain finite coordinates"),
        ));
    }
    let (rows, cols) = super::common::surface_matrix_dimensions(&tensor);
    if rows == 1 || cols == 1 {
        return Ok(SurfaceCoordinateData::Vector(data));
    }
    let grid = super::common::tensor_to_surface_grid_matlab_xy(tensor, rows, cols, builtin)?;
    Ok(SurfaceCoordinateData::Grid(grid))
}

fn surface_z_grid_from_value(
    value: &Value,
    rows: usize,
    cols: usize,
    builtin: &'static str,
) -> BuiltinResult<Vec<Vec<f64>>> {
    let mut tensor = Tensor::try_from(value)
        .map_err(|_| plotting_error(builtin, format!("{builtin}: ZData must be numeric")))?;
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: grid dimensions overflowed")))?;
    if tensor::tensor_element_len(&tensor) != expected {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: ZData must contain exactly {expected} values"),
        ));
    }
    tensor = tensor::integer_tensor_to_f64(tensor)
        .map_err(|err| plotting_error(builtin, format!("{builtin}: {err}")))?;
    let (input_rows, input_cols) = super::common::surface_matrix_dimensions(&tensor);
    if input_rows == rows && input_cols == cols {
        return super::common::tensor_to_surface_grid_matlab_xy(tensor, rows, cols, builtin);
    }
    if input_rows == 1 || input_cols == 1 {
        tensor
            .reshape_in_place(vec![rows, cols])
            .map_err(|error| plotting_error(builtin, format!("{builtin}: {error}")))?;
        return super::common::tensor_to_surface_grid_matlab_xy(tensor, rows, cols, builtin);
    }
    Err(plotting_error(
        builtin,
        format!("{builtin}: ZData must have shape {rows}x{cols}"),
    ))
}

fn surface_grid_size(grid: &[Vec<f64>]) -> BuiltinResult<(usize, usize)> {
    let x_len = grid.len();
    let y_len = grid.first().map_or(0, Vec::len);
    if x_len == 0 || y_len == 0 || grid.iter().any(|row| row.len() != y_len) {
        return Err(plotting_error(
            "set",
            "set: surface source data is internally inconsistent",
        ));
    }
    Ok((x_len, y_len))
}

fn validate_surface_grid_shape(
    grid: &[Vec<f64>],
    x_len: usize,
    y_len: usize,
    name: &str,
    builtin: &'static str,
) -> BuiltinResult<()> {
    if grid.len() != x_len || grid.iter().any(|row| row.len() != y_len) {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: {name} matrix must have shape {y_len}x{x_len}"),
        ));
    }
    Ok(())
}

fn axis_to_x_grid(axis: &[f64], y_len: usize) -> Vec<Vec<f64>> {
    axis.iter().map(|&x| vec![x; y_len]).collect()
}

fn axis_to_y_grid(axis: &[f64], x_len: usize) -> Vec<Vec<f64>> {
    vec![axis.to_vec(); x_len]
}

fn surface_face_color_value(surface: &runmat_plot::plots::SurfacePlot) -> Value {
    match &surface.colormap {
        ColorMap::Custom(min, max) if (*min - *max).abs().max_element() < 1e-6 => {
            rgb_triplet_value(*min)
        }
        _ => Value::String("flat".into()),
    }
}

fn surface_edge_color_value(surface: &runmat_plot::plots::SurfacePlot) -> Value {
    if let Some(color) = surface.edge_color.filter(|_| surface.wireframe) {
        return rgb_triplet_value(color);
    }
    Value::String(if surface.wireframe { "flat" } else { "none" }.into())
}

fn surface_shading_name(shading: ShadingMode) -> &'static str {
    match shading {
        ShadingMode::Flat => "flat",
        ShadingMode::Smooth => "interp",
        ShadingMode::Faceted => "faceted",
        ShadingMode::None => "none",
    }
}

fn surface_shading_from_value(value: &Value, builtin: &'static str) -> BuiltinResult<ShadingMode> {
    let text = value_as_string(value)
        .map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                builtin,
                source.to_string(),
                source,
            )
        })?
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: Shading must be text")))?;
    match text.trim().to_ascii_lowercase().as_str() {
        "flat" => Ok(ShadingMode::Flat),
        "interp" | "gouraud" => Ok(ShadingMode::Smooth),
        "faceted" => Ok(ShadingMode::Faceted),
        "none" => Ok(ShadingMode::None),
        other => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported Shading `{other}`"),
        )),
    }
}

fn surface_lighting_name(enabled: bool) -> &'static str {
    if enabled {
        "gouraud"
    } else {
        "none"
    }
}

fn surface_lighting_from_value(value: &Value, builtin: &'static str) -> BuiltinResult<bool> {
    if let Some(text) = value_as_string(value).map_err(|source| {
        crate::builtins::plotting::plotting_error_with_source(builtin, source.to_string(), source)
    })? {
        return match text.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => Ok(false),
            "flat" | "gouraud" | "phong" | "auto" | "on" => Ok(true),
            other => Err(plotting_error(
                builtin,
                format!("{builtin}: unsupported Lighting `{other}`"),
            )),
        };
    }
    value_as_bool(value)
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: Lighting must be logical")))
}

fn surface_face_color_update(
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<SurfacePropertyUpdate> {
    if let Some(text) = value_as_string(value).map_err(|source| {
        crate::builtins::plotting::plotting_error_with_source(builtin, source.to_string(), source)
    })? {
        return match text.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(SurfacePropertyUpdate::FaceNone),
            "flat" => Ok(SurfacePropertyUpdate::Shading(ShadingMode::Flat)),
            "interp" => Ok(SurfacePropertyUpdate::Shading(ShadingMode::Smooth)),
            "texturemap" => Ok(SurfacePropertyUpdate::FlattenZ(true)),
            _ => parse_color_value(&LineStyleParseOptions::generic(builtin), value)
                .map(SurfacePropertyUpdate::FaceColor),
        };
    }
    parse_color_value(&LineStyleParseOptions::generic(builtin), value)
        .map(SurfacePropertyUpdate::FaceColor)
}

fn vertices_tensor(vertices: &[glam::Vec3]) -> Value {
    let rows = vertices.len();
    let cols = 3;
    let mut data = Vec::with_capacity(rows * cols);
    for col in 0..cols {
        for vertex in vertices {
            data.push(match col {
                0 => vertex.x as f64,
                1 => vertex.y as f64,
                _ => vertex.z as f64,
            });
        }
    }
    Value::Tensor(Tensor::new(data, vec![rows, cols]).expect("patch vertices"))
}

fn faces_tensor(faces: &[Vec<usize>]) -> Value {
    let rows = faces.len();
    let cols = faces.iter().map(|face| face.len()).max().unwrap_or(0);
    let mut data = Vec::with_capacity(rows * cols);
    for col in 0..cols {
        for face in faces {
            data.push(
                face.get(col)
                    .map(|idx| *idx as f64 + 1.0)
                    .unwrap_or(f64::NAN),
            );
        }
    }
    Value::Tensor(Tensor::new(data, vec![rows, cols]).expect("patch faces"))
}

fn patch_color_property(mode: runmat_plot::plots::PatchFaceColorMode, color: glam::Vec4) -> Value {
    match mode {
        runmat_plot::plots::PatchFaceColorMode::None => Value::String("none".into()),
        runmat_plot::plots::PatchFaceColorMode::Flat => Value::String("flat".into()),
        runmat_plot::plots::PatchFaceColorMode::Interp => Value::String("interp".into()),
        runmat_plot::plots::PatchFaceColorMode::Color => rgb_triplet_value(color),
    }
}

fn patch_edge_color_property(
    mode: runmat_plot::plots::PatchEdgeColorMode,
    color: glam::Vec4,
) -> Value {
    match mode {
        runmat_plot::plots::PatchEdgeColorMode::None => Value::String("none".into()),
        runmat_plot::plots::PatchEdgeColorMode::Flat => Value::String("flat".into()),
        runmat_plot::plots::PatchEdgeColorMode::Color => rgb_triplet_value(color),
    }
}

fn insert_line_marker_struct_props(
    st: &mut UnboundedStructValueBuilder,
    marker: Option<&runmat_plot::plots::line::LineMarkerAppearance>,
) {
    if let Some(marker) = marker {
        st.insert(
            "Marker",
            Value::String(marker_style_name(marker.kind).into()),
        );
        st.insert("MarkerSize", Value::Num(marker.size as f64));
        st.insert("MarkerFaceColor", rgb_triplet_value(marker.face_color));
        st.insert("MarkerEdgeColor", rgb_triplet_value(marker.edge_color));
        st.insert("Filled", Value::Bool(marker.filled));
    }
}

fn line_marker_property_value(
    marker: &Option<runmat_plot::plots::line::LineMarkerAppearance>,
    name: &str,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    match name {
        "marker" => Ok(Value::string(
            marker
                .as_ref()
                .map(|m| marker_style_name(m.kind).to_string())
                .unwrap_or_else(|| "none".into()),
        )),
        "markersize" => Ok(Value::Num(
            marker.as_ref().map(|m| m.size as f64).unwrap_or(0.0),
        )),
        "markerfacecolor" => Ok(marker
            .as_ref()
            .map(|m| rgb_triplet_value(m.face_color))
            .unwrap_or_else(|| Value::String("none".into()))),
        "markeredgecolor" => Ok(marker
            .as_ref()
            .map(|m| rgb_triplet_value(m.edge_color))
            .unwrap_or_else(|| Value::String("none".into()))),
        "filled" => Ok(Value::Bool(
            marker.as_ref().map(|m| m.filled).unwrap_or(false),
        )),
        other => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported line property `{other}`"),
        )),
    }
}

fn histogram_labels_from_edges(edges: &[f64]) -> Vec<String> {
    edges
        .windows(2)
        .map(|pair| format!("[{:.3}, {:.3})", pair[0], pair[1]))
        .collect()
}

pub(crate) fn validate_histogram_normalization(
    norm: &str,
    builtin: &'static str,
) -> BuiltinResult<()> {
    match norm {
        "count" | "probability" | "percentage" | "countdensity" | "pdf" | "cumcount" | "cdf" => {
            Ok(())
        }
        other => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported histogram normalization `{other}`"),
        )),
    }
}

pub(crate) fn apply_histogram_normalization(
    raw_counts: &[f64],
    edges: &[f64],
    norm: &str,
    normalization_denominator: f64,
) -> Vec<f64> {
    let widths: Vec<f64> = edges.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let total = normalization_denominator;
    match norm {
        "count" => raw_counts.to_vec(),
        "probability" => {
            if total > 0.0 {
                raw_counts.iter().map(|&c| c / total).collect()
            } else {
                vec![0.0; raw_counts.len()]
            }
        }
        "percentage" => {
            if total > 0.0 {
                raw_counts.iter().map(|&c| 100.0 * c / total).collect()
            } else {
                vec![0.0; raw_counts.len()]
            }
        }
        "countdensity" => raw_counts
            .iter()
            .zip(widths.iter())
            .map(|(&c, &w)| if w > 0.0 { c / w } else { 0.0 })
            .collect(),
        "pdf" => {
            if total > 0.0 {
                raw_counts
                    .iter()
                    .zip(widths.iter())
                    .map(|(&c, &w)| if w > 0.0 { c / (total * w) } else { 0.0 })
                    .collect()
            } else {
                vec![0.0; raw_counts.len()]
            }
        }
        "cumcount" => {
            let mut acc = 0.0;
            raw_counts
                .iter()
                .map(|&c| {
                    acc += c;
                    acc
                })
                .collect()
        }
        "cdf" => {
            if total > 0.0 {
                let mut acc = 0.0;
                raw_counts
                    .iter()
                    .map(|&c| {
                        acc += c;
                        acc / total
                    })
                    .collect()
            } else {
                vec![0.0; raw_counts.len()]
            }
        }
        _ => raw_counts.to_vec(),
    }
}

fn line_style_name(style: runmat_plot::plots::line::LineStyle) -> &'static str {
    match style {
        runmat_plot::plots::line::LineStyle::None => "none",
        runmat_plot::plots::line::LineStyle::Solid => "-",
        runmat_plot::plots::line::LineStyle::Dashed => "--",
        runmat_plot::plots::line::LineStyle::Dotted => ":",
        runmat_plot::plots::line::LineStyle::DashDot => "-.",
    }
}

fn parse_line_style_name_for_props(name: &str) -> runmat_plot::plots::line::LineStyle {
    match name.trim() {
        "none" => runmat_plot::plots::line::LineStyle::None,
        "--" | "dashed" => runmat_plot::plots::line::LineStyle::Dashed,
        ":" | "dotted" => runmat_plot::plots::line::LineStyle::Dotted,
        "-." | "dashdot" => runmat_plot::plots::line::LineStyle::DashDot,
        _ => runmat_plot::plots::line::LineStyle::Solid,
    }
}

fn marker_style_name(style: runmat_plot::plots::scatter::MarkerStyle) -> &'static str {
    match style {
        runmat_plot::plots::scatter::MarkerStyle::Circle => "o",
        runmat_plot::plots::scatter::MarkerStyle::Square => "s",
        runmat_plot::plots::scatter::MarkerStyle::Triangle => "^",
        runmat_plot::plots::scatter::MarkerStyle::Diamond => "d",
        runmat_plot::plots::scatter::MarkerStyle::Plus => "+",
        runmat_plot::plots::scatter::MarkerStyle::Cross => "x",
        runmat_plot::plots::scatter::MarkerStyle::Star => "*",
        runmat_plot::plots::scatter::MarkerStyle::Hexagon => "h",
    }
}

fn marker_from_name(
    name: &str,
    current: Option<runmat_plot::plots::line::LineMarkerAppearance>,
) -> Option<runmat_plot::plots::line::LineMarkerAppearance> {
    let mut marker = current.unwrap_or(runmat_plot::plots::line::LineMarkerAppearance {
        kind: runmat_plot::plots::scatter::MarkerStyle::Circle,
        size: 6.0,
        edge_color: glam::Vec4::new(0.0, 0.447, 0.741, 1.0),
        face_color: glam::Vec4::new(0.0, 0.447, 0.741, 1.0),
        filled: false,
    });
    marker.kind = match name.trim() {
        "o" => runmat_plot::plots::scatter::MarkerStyle::Circle,
        "s" => runmat_plot::plots::scatter::MarkerStyle::Square,
        "^" => runmat_plot::plots::scatter::MarkerStyle::Triangle,
        "d" => runmat_plot::plots::scatter::MarkerStyle::Diamond,
        "+" => runmat_plot::plots::scatter::MarkerStyle::Plus,
        "x" => runmat_plot::plots::scatter::MarkerStyle::Cross,
        "*" => runmat_plot::plots::scatter::MarkerStyle::Star,
        "h" => runmat_plot::plots::scatter::MarkerStyle::Hexagon,
        "none" => return None,
        _ => marker.kind,
    };
    Some(marker)
}

fn scatter_marker_from_name(
    name: &str,
    current: runmat_plot::plots::scatter::MarkerStyle,
) -> runmat_plot::plots::scatter::MarkerStyle {
    match name.trim() {
        "o" => runmat_plot::plots::scatter::MarkerStyle::Circle,
        "s" => runmat_plot::plots::scatter::MarkerStyle::Square,
        "^" => runmat_plot::plots::scatter::MarkerStyle::Triangle,
        "d" => runmat_plot::plots::scatter::MarkerStyle::Diamond,
        "+" => runmat_plot::plots::scatter::MarkerStyle::Plus,
        "x" => runmat_plot::plots::scatter::MarkerStyle::Cross,
        "*" => runmat_plot::plots::scatter::MarkerStyle::Star,
        "h" => runmat_plot::plots::scatter::MarkerStyle::Hexagon,
        _ => current,
    }
}

/// A color property as `get` returns it in MATLAB: a 1-by-3 RGB vector, whether it was set by
/// name ('r'), short name or triplet.
fn rgb_triplet_value(color: glam::Vec4) -> Value {
    Tensor::new(
        vec![color.x as f64, color.y as f64, color.z as f64],
        vec![1, 3],
    )
    .map(Value::Tensor)
    .unwrap_or_else(|_| Value::String(String::new().into()))
}

fn key_name(kind: PlotObjectKind) -> &'static str {
    match kind {
        PlotObjectKind::Title => "Title",
        PlotObjectKind::Subtitle => "Subtitle",
        PlotObjectKind::XLabel => "XLabel",
        PlotObjectKind::YLabel => "YLabel",
        PlotObjectKind::ZLabel => "ZLabel",
        PlotObjectKind::Legend => "Legend",
        PlotObjectKind::SuperTitle => "SGTitle",
        PlotObjectKind::XAxis => "XAxis",
        PlotObjectKind::YAxis => "YAxis",
    }
}

trait AxesMetadataExt {
    fn text_style_for(&self, kind: PlotObjectKind) -> TextStyle;
}

impl AxesMetadataExt for runmat_plot::plots::AxesMetadata {
    fn text_style_for(&self, kind: PlotObjectKind) -> TextStyle {
        match kind {
            PlotObjectKind::Title => self.title_style.clone(),
            PlotObjectKind::Subtitle => self.subtitle_style.clone(),
            PlotObjectKind::XLabel => self.x_label_style.clone(),
            PlotObjectKind::YLabel => self.y_label_style.clone(),
            PlotObjectKind::ZLabel => self.z_label_style.clone(),
            PlotObjectKind::Legend
            | PlotObjectKind::SuperTitle
            | PlotObjectKind::XAxis
            | PlotObjectKind::YAxis => TextStyle::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::IntegerStorage;

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn surface_property_rank_boundaries_keep_host_grid_geometry() {
        let scalar = Value::Tensor(Tensor::new(vec![7.0], Vec::new()).unwrap());
        assert!(surface_coordinate_data_from_value(&scalar, "XData", "set").is_err());
        assert!(surface_z_grid_from_value(&scalar, 1, 1, "set").is_err());

        let vector = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![4]).unwrap());
        let SurfaceCoordinateData::Vector(coordinates) =
            surface_coordinate_data_from_value(&vector, "XData", "set").unwrap()
        else {
            panic!("rank-one coordinates must stay a vector")
        };
        assert_eq!(coordinates, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(
            surface_z_grid_from_value(&vector, 2, 2, "set").unwrap(),
            vec![vec![1.0, 2.0], vec![3.0, 4.0]]
        );
    }

    #[test]
    fn label_strings_preserve_exact_uint64_text() {
        let labels = label_strings_from_value(
            &Value::Int(runmat_value::IntValue::U64(u64::MAX)),
            "legend",
            "labels",
        )
        .expect("labels");
        assert_eq!(labels, vec!["18446744073709551615"]);
        let unicode = Value::CharArray(CharArray::new_row("🦀"));
        assert_eq!(
            ValidatedStyleValue::new(&unicode, "set")
                .unwrap()
                .text()
                .as_deref(),
            Some("🦀")
        );
        let malformed = Value::CharArray(
            CharArray::from_code_units(vec![runmat_value::Utf16CodeUnit::from_raw(0xd800)], 1, 1)
                .unwrap(),
        );
        let Err(error) = ValidatedStyleValue::new(&malformed, "set") else {
            panic!("malformed text must fail before a mutation callback")
        };
        assert!(error
            .source
            .as_deref()
            .unwrap()
            .downcast_ref::<runmat_value::Utf16DecodeError>()
            .is_some());
        assert!(!super::super::style::value_text_equals_ascii(
            &malformed, "on", true
        ));
        let padded = Value::CharArray(CharArray::new_row("\u{2003} On\t"));
        assert!(super::super::style::value_text_equals_ascii(
            &padded, "on", true
        ));
    }

    #[test]
    fn numeric_property_helpers_read_typed_integer_storage() {
        let aspect_tensor =
            Tensor::new_integer(IntegerStorage::U16(vec![1, 2, 3]), vec![1, 3]).expect("aspect");
        let aspect = Value::Tensor(aspect_tensor);
        let position_tensor =
            Tensor::new_integer(IntegerStorage::U32(vec![10, 20, 300, 200]), vec![1, 4])
                .expect("position");
        let position = Value::Tensor(position_tensor);
        let text_tensor =
            Tensor::new_integer(IntegerStorage::I16(vec![-2, 5, 9]), vec![1, 3]).expect("text");
        let text = Value::Tensor(text_tensor);

        assert_eq!(
            data_aspect_ratio_from_value(&aspect, "daspect").expect("aspect"),
            [1.0, 2.0, 3.0]
        );
        assert_eq!(
            parse_figure_position(&position, "figure").expect("position"),
            [10.0, 20.0, 300.0, 200.0]
        );
        let parsed = parse_text_position(&text, "text").expect("text position");
        assert_eq!(parsed, glam::Vec3::new(-2.0, 5.0, 9.0));

        let zdata =
            Tensor::new_integer(IntegerStorage::I16(vec![1, 2, 3, 4]), vec![2, 2]).expect("zdata");
        let zgrid = surface_z_grid_from_value(&Value::Tensor(zdata), 2, 2, "surf").expect("zdata");
        assert_eq!(zgrid, vec![vec![1.0, 2.0], vec![3.0, 4.0]]);

        let scalar = Tensor::new_integer(IntegerStorage::U16(vec![7]), vec![1, 1]).expect("scalar");
        let scalar = Value::Tensor(scalar);
        assert_eq!(scalar_numeric_value(&scalar), Some(7.0));
        assert_eq!(handle_scalar(&scalar, "plot").expect("handle"), 7.0);

        let empty_labels =
            Tensor::new_integer(IntegerStorage::U16(Vec::new()), vec![1, 0]).expect("empty labels");
        assert_eq!(
            tick_labels_from_value(&Value::Tensor(empty_labels), "xticklabels").expect("labels"),
            Vec::<String>::new()
        );
    }
}
