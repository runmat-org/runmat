//! Axes property rendering from one authenticated metadata snapshot.

use super::super::state::{
    AxesDerivedQuery, AxesLimitProperty, AxesPropertySnapshot, GraphicsPropertySelection,
};
use super::axes_stored::AxesStoredProperty;
use super::*;
use crate::execution::RootedValue;
use runmat_plot::core::plot_utils::MajorTicks;

const AXES_DECORATIONS: &[PlotObjectKind] = &[
    PlotObjectKind::Title,
    PlotObjectKind::Subtitle,
    PlotObjectKind::XLabel,
    PlotObjectKind::YLabel,
    PlotObjectKind::ZLabel,
    PlotObjectKind::Legend,
    PlotObjectKind::XAxis,
    PlotObjectKind::YAxis,
];

fn selected_decorations(property: Option<&str>) -> &'static [PlotObjectKind] {
    match property.map(canonical_property_name).as_deref() {
        None => AXES_DECORATIONS,
        Some("title") => &[PlotObjectKind::Title],
        Some("subtitle") => &[PlotObjectKind::Subtitle],
        Some("xlabel") => &[PlotObjectKind::XLabel],
        Some("ylabel") => &[PlotObjectKind::YLabel],
        Some("zlabel") => &[PlotObjectKind::ZLabel],
        Some("legend") => &[PlotObjectKind::Legend],
        Some("xaxis") => &[PlotObjectKind::XAxis],
        Some("yaxis") => &[PlotObjectKind::YAxis],
        _ => &[],
    }
}

pub(super) fn get_compatibility(
    handle: FigureHandle,
    index: usize,
    property: Option<&str>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    let property = property.map(canonical_property_name);
    let snapshot = super::super::state::axes_property_snapshot_alias(
        handle,
        index,
        selected_decorations(property.as_deref()),
        reads_children(property.as_deref()),
        property.is_none(),
        derived_query(property.as_deref()),
    )
    .map_err(|error| map_figure_error(builtin, error))?;
    render(snapshot, property.as_deref(), None, builtin)
}

pub(super) fn get_selected(
    selection: &GraphicsPropertySelection,
    property: Option<&str>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    let property = property.map(canonical_property_name);
    let snapshot = selection
        .axes_snapshot(
            selected_decorations(property.as_deref()),
            reads_children(property.as_deref()),
            property.is_none(),
            derived_query(property.as_deref()),
        )
        .map_err(|error| map_figure_error(builtin, error))?;
    let typed_children = if snapshot.meta.presentation
        == runmat_plot::plots::figure::AxesPresentation::Ui
        && matches!(property.as_deref(), None | Some("children"))
    {
        let runtime = crate::context::legacy::active();
        Some(super::super::state::app_control::read_axes_children(
            runtime.as_ref(),
            selection,
            builtin,
        )?)
    } else if reads_children(property.as_deref()) {
        let runtime = crate::context::legacy::active();
        super::super::state::app_control::resolve_children(
            runtime.as_ref(),
            &snapshot.children,
            builtin,
        )?
    } else {
        None
    };
    render(snapshot, property.as_deref(), typed_children, builtin)
}

/// Ordinary axes report their chart handles as `Children`; title, label and
/// ruler text stay axes properties, as in MATLAB.
fn reads_children(property: Option<&str>) -> bool {
    matches!(property, None | Some("children"))
}

fn derived_query(property: Option<&str>) -> AxesDerivedQuery {
    match property {
        None => AxesDerivedQuery::All,
        Some("xlim" | "ylim") => AxesDerivedQuery::XyLimits,
        Some("zlim") => AxesDerivedQuery::ZLimits,
        Some("clim" | "colorlimits") => AxesDerivedQuery::ColorLimits,
        Some("xtick") => AxesDerivedQuery::XTicks,
        Some("ytick") => AxesDerivedQuery::YTicks,
        Some("xticklabel") => AxesDerivedQuery::XTickLabels,
        Some("yticklabel") => AxesDerivedQuery::YTickLabels,
        Some(_) => AxesDerivedQuery::None,
    }
}

fn render(
    snapshot: AxesPropertySnapshot,
    property: Option<&str>,
    typed_children: Option<RootedValue>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    let AxesPropertySnapshot {
        parent_receiver,
        selection,
        handle,
        index: axes_index,
        alias,
        meta,
        axes,
        derived,
        decorations,
        children,
        prepared_automatic_ticks: [prepared_x_ticks, prepared_y_ticks],
    } = snapshot;
    let app_grid = meta.app_grid_placement.is_some();
    let grid_property = |property| -> BuiltinResult<Value> {
        let selected = selection.as_ref().ok_or_else(|| {
            plotting_error(
                builtin,
                "grid axes properties require the exact UIAxes handle",
            )
        })?;
        let runtime = crate::context::legacy::active();
        super::super::state::app_axes::read_grid_property(
            runtime.as_ref(),
            selected,
            property,
            builtin,
        )
    };
    if app_grid {
        if let Some(
            property @ ("layout" | "parent" | "position" | "innerposition" | "outerposition"),
        ) = property
        {
            return grid_property(property);
        }
    }
    let object = |kind: PlotObjectKind| {
        decorations[kind as usize].map_or_else(|| handles_value(Vec::new()), Value::Num)
    };
    let display_bounds = derived.display_bounds;
    let x_ticks = meta
        .x_ticks
        .as_deref()
        .or(prepared_x_ticks.as_ref().map(MajorTicks::as_slice));
    let y_ticks = meta
        .y_ticks
        .as_deref()
        .or(prepared_y_ticks.as_ref().map(MajorTicks::as_slice));
    if let Some((name, stored)) =
        property.and_then(|name| Some((name, AxesStoredProperty::from_name(name)?)))
    {
        let value = stored
            .read(&meta, &meta)
            .ok_or_else(|| {
                plotting_error(
                    builtin,
                    format!("{builtin}: unsupported axes property `{name}`"),
                )
            })?
            .into_value();
        if let Some(selection) = selection {
            selection
                .ensure_current()
                .map_err(|error| map_figure_error(builtin, error))?;
        }
        return Ok(value);
    }
    let displayed_limit =
        |property| -> BuiltinResult<Value> { Ok(limit_value(derived.limit(property))) };
    let next_plot = || Value::string(meta.next_plot.unwrap_or(AxesNextPlot::Replace).as_str());
    let children = || {
        if let Some(children) = &typed_children {
            return children.value().clone();
        }
        handles_value(children.clone())
    };
    let parent = || -> BuiltinResult<Value> {
        if app_grid {
            return grid_property("parent");
        }
        // Even numeric axes aliases can belong to a retained figure. Resolve
        // the captured lease, never a replacement using the same number.
        let receiver = parent_receiver.as_ref().or_else(|| {
            selection
                .as_ref()
                .filter(|_| meta.presentation == runmat_plot::plots::figure::AxesPresentation::Ui)
                .map(|selection| selection.figure_receiver())
        });
        if let Some(receiver) = receiver {
            return super::super::state::graphics_receiver_object(receiver.clone())
                .map_err(|error| plotting_error_with_source(builtin, error.to_string(), error))?
                .ok_or_else(|| {
                    map_figure_error(builtin, super::super::state::FigureError::StalePlotSnapshot)
                });
        }
        Ok(Value::Num(handle.as_u32() as f64))
    };
    let box_mode = || {
        Value::string(if meta.square_plot_box || meta.frozen_plot_box.is_some() {
            "manual"
        } else {
            "auto"
        })
    };
    let box_ratio = || tensor_from_vec(meta.frozen_plot_box.unwrap_or([1.0; 3]).to_vec());
    let camera_mode = || {
        Value::string(if meta.camera_view_angle_manual {
            "manual"
        } else {
            "auto"
        })
    };
    let result = match property {
        None => {
            let mut st = runmat_value::UnboundedStructValueBuilder::new();
            st.insert(
                "Handle",
                Value::Num(alias.ok_or_else(|| {
                    map_figure_error(builtin, super::super::state::FigureError::InvalidAxesHandle)
                })?),
            );
            st.insert("Figure", Value::Num(handle.as_u32() as f64));
            st.insert("Rows", Value::Num(axes.rows as f64));
            st.insert("Cols", Value::Num(axes.cols as f64));
            st.insert("Index", Value::Num((axes_index + 1) as f64));
            st.insert("Title", object(PlotObjectKind::Title));
            st.insert("Subtitle", object(PlotObjectKind::Subtitle));
            st.insert("XLabel", object(PlotObjectKind::XLabel));
            st.insert("YLabel", object(PlotObjectKind::YLabel));
            st.insert("ZLabel", object(PlotObjectKind::ZLabel));
            st.insert("Legend", object(PlotObjectKind::Legend));
            st.insert("XAxis", object(PlotObjectKind::XAxis));
            st.insert("YAxis", object(PlotObjectKind::YAxis));
            st.insert(
                "LegendVisible",
                Value::Bool(meta.legend_enabled && meta.legend_style.visible),
            );
            st.insert("Type", Value::String("axes".into()));
            st.insert("Parent", parent()?);
            let position = if app_grid {
                st.insert("Layout", grid_property("layout")?);
                st.insert("InnerPosition", grid_property("innerposition")?);
                grid_property("position")?
            } else {
                figure_position_value(meta.position)
            };
            st.insert("Position", position.clone());
            st.insert("NextPlot", next_plot());
            if meta.presentation == runmat_plot::plots::figure::AxesPresentation::Ui {
                st.insert("OuterPosition", position);
            }
            st.insert("Units", Value::string(meta.units.clone()));
            st.insert("Children", children());
            st.insert("Grid", Value::Bool(meta.grid_enabled));
            st.insert("MinorGrid", Value::Bool(meta.minor_grid_enabled));
            st.insert(
                "HiddenLineRemoval",
                Value::String(on_off(meta.hidden_line_removal).into()),
            );
            st.insert("Box", Value::Bool(meta.box_enabled));
            st.insert("AxisEqual", Value::Bool(meta.axis_equal));
            st.insert("PlotBoxAspectRatio", box_ratio());
            st.insert("PlotBoxAspectRatioMode", box_mode());
            st.insert("CameraViewAngleMode", camera_mode());
            st.insert(
                "DataAspectRatio",
                tensor_from_vec(meta.data_aspect_ratio.to_vec()),
            );
            st.insert(
                "DataAspectRatioMode",
                Value::string(meta.data_aspect_ratio_mode.clone()),
            );
            st.insert("Colorbar", Value::Bool(meta.colorbar_enabled));
            st.insert(
                "Colormap",
                Value::string(format!("{:?}", meta.colormap).to_ascii_lowercase()),
            );
            st.insert("ColorLimits", displayed_limit(AxesLimitProperty::Color)?);
            st.insert("XLim", displayed_limit(AxesLimitProperty::X)?);
            st.insert("YLim", displayed_limit(AxesLimitProperty::Y)?);
            st.insert("ZLim", displayed_limit(AxesLimitProperty::Z)?);
            st.insert("CLim", displayed_limit(AxesLimitProperty::Color)?);
            st.insert(
                "XTick",
                tick_value(ticks_or_auto(x_ticks, x_bounds(display_bounds))),
            );
            st.insert(
                "YTick",
                tick_value(ticks_or_auto(y_ticks, y_bounds(display_bounds))),
            );
            st.insert("XTickMode", tick_mode_value(meta.x_ticks.as_ref()));
            st.insert("YTickMode", tick_mode_value(meta.y_ticks.as_ref()));
            st.insert(
                "XTickLabel",
                tick_label_value(tick_labels_or_auto(
                    meta.x_tick_labels.as_deref(),
                    x_ticks,
                    x_bounds(display_bounds),
                    meta.x_tick_format.as_deref(),
                )),
            );
            st.insert(
                "YTickLabel",
                tick_label_value(tick_labels_or_auto(
                    meta.y_tick_labels.as_deref(),
                    y_ticks,
                    y_bounds(display_bounds),
                    meta.y_tick_format.as_deref(),
                )),
            );
            st.insert(
                "XTickLabelMode",
                tick_mode_value(meta.x_tick_labels.as_ref()),
            );
            st.insert(
                "YTickLabelMode",
                tick_mode_value(meta.y_tick_labels.as_ref()),
            );
            st.insert(
                "XTickLabelFormat",
                Value::string(tick_format_or_default(meta.x_tick_format.as_deref())),
            );
            st.insert(
                "YTickLabelFormat",
                Value::string(tick_format_or_default(meta.y_tick_format.as_deref())),
            );
            st.insert(
                "XTickLabelRotation",
                Value::Num(meta.x_tick_label_rotation.unwrap_or(0.0)),
            );
            st.insert(
                "YTickLabelRotation",
                Value::Num(meta.y_tick_label_rotation.unwrap_or(0.0)),
            );
            st.insert(
                "TickLabelInterpreter",
                Value::string(
                    meta.tick_label_interpreter
                        .clone()
                        .unwrap_or_else(|| "tex".to_string()),
                ),
            );
            st.insert(
                "FontSize",
                Value::Num(meta.axes_style.font_size.unwrap_or(10.0) as f64),
            );
            st.insert("Visible", Value::Bool(meta.axes_style.visible));
            st.insert(
                "XScale",
                Value::String(if meta.x_log { "log" } else { "linear" }.into()),
            );
            st.insert(
                "YScale",
                Value::String(if meta.y_log { "log" } else { "linear" }.into()),
            );
            st.insert("YAxisLocation", Value::string(meta.y_axis_location.clone()));
            st.insert("YDir", Value::String(meta.y_direction.as_str().into()));
            Ok(Value::Struct(st.finish()))
        }
        Some("title") => Ok(object(PlotObjectKind::Title)),
        Some("subtitle") => Ok(object(PlotObjectKind::Subtitle)),
        Some("xlabel") => Ok(object(PlotObjectKind::XLabel)),
        Some("ylabel") => Ok(object(PlotObjectKind::YLabel)),
        Some("zlabel") => Ok(object(PlotObjectKind::ZLabel)),
        Some("legend") => Ok(object(PlotObjectKind::Legend)),
        Some("xaxis") => Ok(object(PlotObjectKind::XAxis)),
        Some("yaxis") => Ok(object(PlotObjectKind::YAxis)),
        Some("plotboxaspectratio") => Ok(box_ratio()),
        Some("plotboxaspectratiomode") => Ok(box_mode()),
        Some("cameraviewanglemode") => Ok(camera_mode()),
        Some("xlim") => displayed_limit(AxesLimitProperty::X),
        Some("ylim") => displayed_limit(AxesLimitProperty::Y),
        Some("zlim") => displayed_limit(AxesLimitProperty::Z),
        Some("clim" | "colorlimits") => displayed_limit(AxesLimitProperty::Color),
        Some("xtick") => Ok(tick_value(ticks_or_auto(x_ticks, x_bounds(display_bounds)))),
        Some("ytick") => Ok(tick_value(ticks_or_auto(y_ticks, y_bounds(display_bounds)))),
        Some("xticklabel") => Ok(tick_label_value(tick_labels_or_auto(
            meta.x_tick_labels.as_deref(),
            x_ticks,
            x_bounds(display_bounds),
            meta.x_tick_format.as_deref(),
        ))),
        Some("yticklabel") => Ok(tick_label_value(tick_labels_or_auto(
            meta.y_tick_labels.as_deref(),
            y_ticks,
            y_bounds(display_bounds),
            meta.y_tick_format.as_deref(),
        ))),
        Some("colororder") => Ok(crate::builtins::plotting::colororder::colors_to_tensor(
            meta.color_order
                .clone()
                .unwrap_or_else(super::super::state::default_color_order),
        )),
        // Toolbar and Interactions customization arrive in a later release;
        // reads return the default (no customized toolbar or interactions).
        Some("toolbar" | "interactions") => Ok(handles_value(Vec::new())),
        Some("layout") if meta.presentation == runmat_plot::plots::figure::AxesPresentation::Ui => {
            Ok(Value::Tensor(Tensor::zeros(vec![0, 0])))
        }
        Some("innerposition")
            if meta.presentation == runmat_plot::plots::figure::AxesPresentation::Ui =>
        {
            Ok(figure_position_value(meta.position))
        }
        Some("type") => Ok(Value::String("axes".into())),
        Some("parent") => parent(),
        Some("children") => Ok(children()),
        Some(other) => Err(plotting_error(
            builtin,
            format!("{builtin}: unsupported axes property `{other}`"),
        )),
    }?;
    if let Some(selection) = selection {
        selection
            .ensure_current()
            .map_err(|error| map_figure_error(builtin, error))?;
    }
    Ok(result)
}
