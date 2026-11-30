//! Validate initial axes properties before the graphics registry can change.

use super::super::state::SelectedAppFigure;
use super::*;
use runmat_plot::plots::figure::{AxesPositionUnits, UI_AXES_DEFAULT_POSITION};
use runmat_plot::plots::Figure;

pub(crate) struct AppAxesPlan {
    pub(crate) parent: Option<SelectedAppFigure>,
    pub(crate) edits: AppAxesEdits,
    /// Other name/value pairs, set on the new axes in caller order before
    /// its CreateFcn runs.
    pub(crate) deferred: Vec<Value>,
}

#[derive(Default)]
pub(crate) struct AppAxesEdits {
    // Preserve caller order for layout properties with the same owner.
    layout: Vec<LayoutEdit>,
    x_limits: Option<(f64, f64)>,
    y_limits: Option<(f64, f64)>,
    z_limits: Option<(f64, f64)>,
    font_size: Option<f32>,
    visible: Option<bool>,
    box_enabled: Option<bool>,
    next_plot: Option<AxesNextPlot>,
}

enum LayoutEdit {
    Position([f64; 4]),
    Units(AxesPositionUnits),
}

impl AppAxesEdits {
    pub(crate) fn resolve_grid_layout(&self) -> BuiltinResult<([f64; 4], AxesPositionUnits)> {
        let mut units = AxesPositionUnits::Pixels;
        for edit in &self.layout {
            match *edit {
                LayoutEdit::Position(_) => {
                    return Err(plotting_error(
                        "uiaxes",
                        "uiaxes: the grid lays out these axes",
                    ));
                }
                LayoutEdit::Units(target) => units = target,
            }
        }
        Ok((UI_AXES_DEFAULT_POSITION, units))
    }
    pub(crate) fn resolve_layout(
        &self,
        [_, _, width, height]: [f64; 4],
    ) -> BuiltinResult<([f64; 4], AxesPositionUnits)> {
        let mut position = UI_AXES_DEFAULT_POSITION;
        let mut units = AxesPositionUnits::Pixels;
        for edit in &self.layout {
            match *edit {
                LayoutEdit::Position(bounds) => position = bounds,
                LayoutEdit::Units(target) => {
                    position = units
                        .convert(position, target, [width, height])
                        .ok_or_else(|| {
                            plotting_error(
                                "uiaxes",
                                "uiaxes: Position cannot be represented in the requested Units",
                            )
                        })?;
                    units = target;
                }
            }
        }
        Ok((position, units))
    }

    pub(crate) fn apply(
        self,
        figure: &mut Figure,
        index: usize,
        (position, units): ([f64; 4], AxesPositionUnits),
    ) {
        figure.set_axes_position(index, position);
        figure.set_axes_units(index, units.as_str());
        if let Some(next) = self.next_plot {
            figure.set_axes_next_plot(index, Some(next));
        }
        figure.set_axes_limits(index, self.x_limits, self.y_limits);
        figure.set_axes_z_limits(index, self.z_limits);
        if let Some(enabled) = self.box_enabled {
            figure.set_axes_box_enabled(index, enabled);
        }
        if self.visible.is_some() || self.font_size.is_some() {
            let mut style = TextStyle {
                font_size: self.font_size,
                ..Default::default()
            };
            if let Some(visible) = self.visible {
                style.visible = visible;
            }
            figure.set_axes_style(index, style);
        }
    }
}

pub(crate) fn prepare_app_axes(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
    builtin: &'static str,
) -> BuiltinResult<AppAxesPlan> {
    let mut parent = None;
    let args = if matches!(args.first(), Some(Value::HandleObject(_))) {
        parent = Some(require_parent(
            runtime,
            args.first().expect("first argument exists"),
            builtin,
        )?);
        args.into_range(1..)?
    } else {
        args
    };
    let args = args.view();
    if !args.len().is_multiple_of(2) {
        return Err(plotting_error(
            builtin,
            "uiaxes: property arguments must come in name/value pairs",
        ));
    }
    let mut edits = AppAxesEdits::default();
    let mut deferred = Vec::new();
    for pair in args.chunks_exact(2) {
        let key = ValidatedStyleValue::new(&pair[0], builtin)?
            .text()
            .ok_or_else(|| plotting_error(builtin, "uiaxes: property names must be text"))?;
        let value = &pair[1];
        match canonical_property_name(&key).as_ref() {
            "parent" if parent.is_none() => parent = Some(require_parent(runtime, value, builtin)?),
            "parent" => return Err(plotting_error(builtin, "uiaxes: Parent specified twice")),
            "position" | "outerposition" => edits
                .layout
                .push(LayoutEdit::Position(parse_figure_position(value, builtin)?)),
            "units" => {
                let units = parse_axes_units(ValidatedStyleValue::new(value, builtin)?, builtin)?;
                let units = AxesPositionUnits::parse(&units).ok_or_else(|| {
                    plotting_error(
                        builtin,
                        "uiaxes: character units require host control-font metrics",
                    )
                })?;
                edits.layout.push(LayoutEdit::Units(units));
            }
            "xlim" => edits.x_limits = limits_from_optional_value(value, builtin)?,
            "ylim" => edits.y_limits = limits_from_optional_value(value, builtin)?,
            "zlim" => edits.z_limits = limits_from_optional_value(value, builtin)?,
            "fontsize" => edits.font_size = Some(parse_plot_font_size(value, builtin)?),
            "visible" => edits.visible = Some(parse_switch(value, "Visible", builtin)?),
            "box" => edits.box_enabled = Some(parse_switch(value, "Box", builtin)?),
            "nextplot" => {
                edits.next_plot = Some(parse_axes_next_plot(
                    ValidatedStyleValue::new(value, builtin)?,
                    builtin,
                )?);
            }
            _ => deferred.extend([pair[0].clone(), value.clone()]),
        }
    }
    Ok(AppAxesPlan {
        parent,
        edits,
        deferred,
    })
}

fn require_parent(
    runtime: Option<&crate::context::RuntimeContext>,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<SelectedAppFigure> {
    let selection = select_graphics_property(value, builtin)?
        .ok_or_else(|| plotting_error(builtin, "uiaxes: Parent must be a live app figure"))?;
    if matches!(
        selection.receiver().kind(),
        runmat_value::GraphicsReceiverKind::AppControl { .. }
    ) {
        if let Some(runtime) = runtime.filter(|runtime| cfg!(test) || admits_grid_child(runtime)) {
            return SelectedAppFigure::capture_grid_child(selection, runtime, builtin);
        }
    }
    SelectedAppFigure::capture(selection, builtin)
}

#[cfg(feature = "app-ui")]
fn admits_grid_child(runtime: &crate::context::RuntimeContext) -> bool {
    runtime.admits_app_controls("uiaxes")
}

#[cfg(not(feature = "app-ui"))]
fn admits_grid_child(_runtime: &crate::context::RuntimeContext) -> bool {
    false
}

fn parse_switch(value: &Value, name: &str, builtin: &'static str) -> BuiltinResult<bool> {
    ValidatedStyleValue::new(value, builtin)?;
    value_as_bool(value)
        .ok_or_else(|| plotting_error(builtin, format!("uiaxes: {name} must be 'on' or 'off'")))
}
