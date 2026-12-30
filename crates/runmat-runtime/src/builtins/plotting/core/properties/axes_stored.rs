//! Shared readback for Axes properties that live in committed metadata.

use super::*;
use runmat_plot::plots::figure::{
    AxesPresentation, AxesRulerStyle, TickDirection, YDirection, DEFAULT_AXES_LINE_WIDTH,
    DEFAULT_RULER_COLOR,
};
use runmat_plot::plots::AxesMetadata;

#[derive(Clone, Copy)]
pub(crate) enum AxesStoredProperty {
    Grid,
    DirectionGrid(usize),
    MinorGrid,
    Box,
    Visible,
    HiddenLineRemoval,
    AxisEqual,
    LegendVisible,
    Colorbar,
    Colormap,
    NextPlot,
    XScale,
    YScale,
    YDir,
    YAxisLocation,
    FontSize,
    Position,
    OuterPosition,
    Units,
    DataAspectRatio,
    DataAspectRatioMode,
    View,
    XTickMode,
    YTickMode,
    XTickLabelMode,
    YTickLabelMode,
    XTickLabelFormat,
    YTickLabelFormat,
    XTickLabelRotation,
    YTickLabelRotation,
    TickLabelInterpreter,
    Color,
    XColor,
    YColor,
    XDir,
    TickDir,
    FontName,
    GridLineStyle,
    LineWidth,
    PositionConstraint,
}

#[derive(Clone)]
pub(crate) enum AxesStoredValue<'a> {
    Logical(bool),
    Number(f64),
    Pair([f64; 2]),
    Triple([f64; 3]),
    Position([f64; 4]),
    Text(Cow<'a, str>),
}

impl<'a, 'b> PartialEq<AxesStoredValue<'b>> for AxesStoredValue<'a> {
    fn eq(&self, other: &AxesStoredValue<'b>) -> bool {
        use AxesStoredValue::*;
        match (self, other) {
            (Logical(left), Logical(right)) => left == right,
            (Number(left), Number(right)) => left == right,
            (Pair(left), Pair(right)) => left == right,
            (Triple(left), Triple(right)) => left == right,
            (Position(left), Position(right)) => left == right,
            (Text(left), Text(right)) => left.as_ref() == right.as_ref(),
            _ => false,
        }
    }
}

impl AxesStoredValue<'_> {
    pub(super) fn into_value(self) -> Value {
        match self {
            Self::Logical(value) => Value::Bool(value),
            Self::Number(value) => Value::Num(value),
            Self::Pair(value) => tensor_from_vec(value.to_vec()),
            Self::Triple(value) => tensor_from_vec(value.to_vec()),
            Self::Position(value) => figure_position_value(value),
            Self::Text(value) => Value::string(value.into_owned()),
        }
    }

    #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
    pub(crate) fn into_owned(self) -> AxesStoredValue<'static> {
        match self {
            Self::Logical(value) => AxesStoredValue::Logical(value),
            Self::Number(value) => AxesStoredValue::Number(value),
            Self::Pair(value) => AxesStoredValue::Pair(value),
            Self::Triple(value) => AxesStoredValue::Triple(value),
            Self::Position(value) => AxesStoredValue::Position(value),
            Self::Text(value) => AxesStoredValue::Text(Cow::Owned(value.into_owned())),
        }
    }
}

impl AxesStoredProperty {
    pub(super) fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "grid" => Self::Grid,
            "xgrid" => Self::DirectionGrid(0),
            "ygrid" => Self::DirectionGrid(1),
            "zgrid" => Self::DirectionGrid(2),
            "minorgrid" => Self::MinorGrid,
            "box" => Self::Box,
            "visible" => Self::Visible,
            "hiddenlineremoval" => Self::HiddenLineRemoval,
            "axisequal" => Self::AxisEqual,
            "legendvisible" => Self::LegendVisible,
            "colorbar" => Self::Colorbar,
            "colormap" => Self::Colormap,
            "nextplot" => Self::NextPlot,
            "xscale" => Self::XScale,
            "yscale" => Self::YScale,
            "ydir" => Self::YDir,
            "yaxislocation" => Self::YAxisLocation,
            "fontsize" => Self::FontSize,
            "position" => Self::Position,
            "outerposition" => Self::OuterPosition,
            "units" => Self::Units,
            "dataaspectratio" => Self::DataAspectRatio,
            "dataaspectratiomode" => Self::DataAspectRatioMode,
            "view" => Self::View,
            "xtickmode" => Self::XTickMode,
            "ytickmode" => Self::YTickMode,
            "xticklabelmode" => Self::XTickLabelMode,
            "yticklabelmode" => Self::YTickLabelMode,
            "xticklabelformat" => Self::XTickLabelFormat,
            "yticklabelformat" => Self::YTickLabelFormat,
            "xticklabelrotation" => Self::XTickLabelRotation,
            "ticklabelinterpreter" => Self::TickLabelInterpreter,
            "yticklabelrotation" => Self::YTickLabelRotation,
            "color" => Self::Color,
            "xcolor" => Self::XColor,
            "ycolor" => Self::YColor,
            "xdir" => Self::XDir,
            "tickdir" => Self::TickDir,
            "fontname" => Self::FontName,
            "gridlinestyle" => Self::GridLineStyle,
            "linewidth" => Self::LineWidth,
            "positionconstraint" => Self::PositionConstraint,
            _ => return None,
        })
    }

    pub(crate) fn read<'a>(
        self,
        meta: &'a AxesMetadata,
        layout: &'a AxesMetadata,
    ) -> Option<AxesStoredValue<'a>> {
        use AxesStoredValue::{Logical, Number, Pair, Position, Text, Triple};
        let text = |value: &'a str| Text(Cow::Borrowed(value));
        let tick_mode = |manual| text(if manual { "manual" } else { "auto" });
        let scale = |log| text(if log { "log" } else { "linear" });
        Some(match self {
            Self::Grid => Logical(meta.grid_enabled),
            Self::MinorGrid => Logical(meta.minor_grid_enabled),
            Self::Box => text(on_off(meta.box_enabled)),
            Self::DirectionGrid(i) => text(on_off(meta.major_grid_directions()[i])),
            Self::Visible => Logical(meta.axes_style.visible),
            Self::HiddenLineRemoval => text(on_off(meta.hidden_line_removal)),
            Self::AxisEqual => Logical(meta.axis_equal),
            Self::LegendVisible => Logical(meta.legend_enabled && meta.legend_style.visible),
            Self::Colorbar => Logical(meta.colorbar_enabled),
            Self::Colormap => Text(Cow::Owned(
                format!("{:?}", meta.colormap).to_ascii_lowercase(),
            )),
            Self::NextPlot => text(meta.next_plot.unwrap_or(AxesNextPlot::Replace).as_str()),
            Self::XScale => scale(meta.x_log),
            Self::YScale => scale(meta.y_log),
            Self::YDir => text(meta.y_direction.as_str()),
            Self::YAxisLocation => text(meta.y_axis_location.as_str()),
            Self::FontSize => Number(f64::from(meta.axes_style.font_size.unwrap_or(10.0))),
            Self::Position => Position(layout.position),
            Self::OuterPosition if meta.presentation == AxesPresentation::Ui => {
                Position(layout.position)
            }
            Self::OuterPosition => return None,
            Self::Units => text(layout.units.as_str()),
            Self::DataAspectRatio => Triple(meta.data_aspect_ratio),
            Self::DataAspectRatioMode => text(meta.data_aspect_ratio_mode.as_str()),
            Self::View => Pair([
                f64::from(meta.view_azimuth_deg.unwrap_or(-37.5)),
                f64::from(meta.view_elevation_deg.unwrap_or(30.0)),
            ]),
            Self::XTickMode => tick_mode(meta.x_ticks.is_some()),
            Self::YTickMode => tick_mode(meta.y_ticks.is_some()),
            Self::XTickLabelMode => tick_mode(meta.x_tick_labels.is_some()),
            Self::YTickLabelMode => tick_mode(meta.y_tick_labels.is_some()),
            Self::XTickLabelFormat => Text(Cow::Owned(tick_format_or_default(
                meta.x_tick_format.as_deref(),
            ))),
            Self::YTickLabelFormat => Text(Cow::Owned(tick_format_or_default(
                meta.y_tick_format.as_deref(),
            ))),
            Self::XTickLabelRotation => Number(meta.x_tick_label_rotation.unwrap_or(0.0)),
            Self::YTickLabelRotation => Number(meta.y_tick_label_rotation.unwrap_or(0.0)),
            Self::TickLabelInterpreter => Text(Cow::Owned(
                meta.tick_label_interpreter
                    .clone()
                    .unwrap_or_else(|| "tex".to_string()),
            )),
            Self::Color => match meta.ruler.color {
                Some([_, _, _, alpha]) if alpha <= 0.0 => text("none"),
                Some([r, g, b, _]) => rgb([r, g, b]),
                // Unset: the theme background the host draws behind the axes.
                None => {
                    let bg = crate::builtins::plotting::web::current_plot_theme_config()
                        .build_theme()
                        .get_background_color();
                    rgb([bg.x, bg.y, bg.z])
                }
            },
            Self::XColor if meta.ruler.hide_x_ruler => text("none"),
            Self::YColor if meta.ruler.hide_y_ruler => text("none"),
            Self::XColor => rgb(meta.ruler.x_color.unwrap_or(DEFAULT_RULER_COLOR)),
            Self::YColor => rgb(meta.ruler.y_color.unwrap_or(DEFAULT_RULER_COLOR)),
            Self::XDir => text(meta.ruler.x_direction.as_str()),
            Self::TickDir => text(meta.ruler.tick_dir.unwrap_or_default().as_str()),
            Self::FontName => text(meta.ruler.font_name.as_deref().unwrap_or("Helvetica")),
            Self::GridLineStyle => text(line_style_name(
                meta.ruler.grid_line_style.unwrap_or_default(),
            )),
            Self::LineWidth => Number(f64::from(
                meta.ruler.line_width.unwrap_or(DEFAULT_AXES_LINE_WIDTH),
            )),
            Self::PositionConstraint => text(if layout.ruler.inner_constraint {
                "innerposition"
            } else {
                "outerposition"
            }),
        })
    }
}

/// Colors read back at single precision, rounded to the stored 1e-4 grid.
fn rgb(color: [f32; 3]) -> AxesStoredValue<'static> {
    AxesStoredValue::Triple(color.map(|channel| (f64::from(channel) * 1e4).round() / 1e4))
}

/// A validated change to an axes' ruler style.
pub(super) type RulerEdit = Box<dyn FnOnce(&mut AxesRulerStyle)>;

/// Validate one ruler-style property and return the edit that stores it.
pub(super) fn ruler_edit(
    key: &str,
    value: &Value,
    input: ValidatedStyleValue<'_>,
    builtin: &'static str,
) -> BuiltinResult<RulerEdit> {
    let opts = LineStyleParseOptions::generic(builtin);
    let color = || -> BuiltinResult<[f32; 3]> {
        let color = parse_color_value(&opts, value)?;
        Ok([color.x, color.y, color.z])
    };
    let choice = |name: &str, choices: &[&'static str]| -> BuiltinResult<&'static str> {
        let text = input.text().map(|text| text.trim().to_ascii_lowercase());
        choices
            .iter()
            .copied()
            .find(|choice| text.as_deref() == Some(*choice))
            .ok_or_else(|| {
                plotting_error(
                    builtin,
                    format!(
                        "{builtin}: {name} must be {}",
                        choices
                            .iter()
                            .map(|choice| format!("'{choice}'"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                )
            })
    };
    Ok(match key {
        "color" => {
            let none = input
                .text()
                .is_some_and(|text| text.trim().eq_ignore_ascii_case("none"));
            let rgba = if none {
                [0.0, 0.0, 0.0, 0.0]
            } else {
                let [r, g, b] = color()?;
                [r, g, b, 1.0]
            };
            Box::new(move |style| style.color = Some(rgba))
        }
        "xcolor" | "ycolor" => {
            let x = key == "xcolor";
            let hidden = input
                .text()
                .is_some_and(|text| text.trim().eq_ignore_ascii_case("none"));
            let rgb = if hidden { None } else { Some(color()?) };
            Box::new(move |style| {
                if x {
                    style.x_color = rgb;
                    style.hide_x_ruler = hidden;
                } else {
                    style.y_color = rgb;
                    style.hide_y_ruler = hidden;
                }
            })
        }
        "xdir" => {
            let reverse = choice("XDir", &["normal", "reverse"])? == "reverse";
            Box::new(move |style| {
                style.x_direction = if reverse {
                    YDirection::Reverse
                } else {
                    YDirection::Normal
                }
            })
        }
        "fontname" => {
            let name = input
                .text()
                .filter(|s| !s.trim().is_empty() && !s.contains(char::is_control))
                .ok_or_else(|| {
                    plotting_error(
                        builtin,
                        format!("{builtin}: FontName must be a nonempty font family name"),
                    )
                })?;
            Box::new(move |style| style.font_name = Some(name))
        }
        "gridlinestyle" => {
            let name = choice("GridLineStyle", &["-", "--", ":", "-.", "none"])?;
            let stroke = parse_line_style_name_for_props(name);
            Box::new(move |style| style.grid_line_style = Some(stroke))
        }
        "tickdir" => {
            let direction =
                TickDirection::parse(choice("TickDir", &["in", "out", "both", "none"])?)
                    .expect("checked TickDir");
            Box::new(move |style| style.tick_dir = Some(direction))
        }
        "linewidth" => {
            let width = value_as_f64(value)
                .filter(|width| width.is_finite() && *width > 0.0)
                .ok_or_else(|| {
                    plotting_error(
                        builtin,
                        format!("{builtin}: LineWidth must be a positive finite scalar"),
                    )
                })?;
            Box::new(move |style| style.line_width = Some(width as f32))
        }
        "positionconstraint" => {
            let inner = choice("PositionConstraint", &["outerposition", "innerposition"])?
                == "innerposition";
            Box::new(move |style| style.inner_constraint = inner)
        }
        other => unreachable!("not a ruler property: {other}"),
    })
}

pub(super) fn view_angles(value: &Value, builtin: &'static str) -> BuiltinResult<[f32; 2]> {
    let tensor = Tensor::try_from(value)
        .map_err(|error| plotting_error(builtin, format!("{builtin}: {error}")))?;
    let data = tensor::tensor_values_f64(&tensor);
    if let [azimuth, elevation] = data.as_slice() {
        if let (Some(azimuth), Some(elevation)) = (
            finite_camera_angle(*azimuth),
            finite_camera_angle(*elevation),
        ) {
            return Ok([azimuth, elevation]);
        }
    }
    Err(plotting_error(
        builtin,
        format!("{builtin}: View must be a 2-element numeric vector finite in single-precision camera state"),
    ))
}

pub(super) fn y_direction(
    value: ValidatedStyleValue<'_>,
    builtin: &'static str,
) -> BuiltinResult<YDirection> {
    match value
        .text()
        .map(|text| text.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("normal") => Ok(YDirection::Normal),
        Some("reverse") => Ok(YDirection::Reverse),
        _ => Err(plotting_error(
            builtin,
            format!("{builtin}: YDir must be 'normal' or 'reverse'"),
        )),
    }
}

pub(super) fn y_axis_location(
    value: ValidatedStyleValue<'_>,
    builtin: &'static str,
) -> BuiltinResult<String> {
    let location = value
        .text()
        .ok_or_else(|| plotting_error(builtin, format!("{builtin}: YAxisLocation must be text")))?
        .trim()
        .to_ascii_lowercase();
    if matches!(location.as_str(), "left" | "right") {
        Ok(location)
    } else {
        Err(plotting_error(
            builtin,
            format!("{builtin}: YAxisLocation must be 'left' or 'right'"),
        ))
    }
}

#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
impl AxesStoredProperty {
    pub(super) fn normalize(
        self,
        value: &Value,
        key: &str,
    ) -> BuiltinResult<AxesStoredValue<'static>> {
        use AxesStoredValue::{Logical, Number, Pair, Position, Text, Triple};
        const NAME: &str = "waitfor";
        let input = ValidatedStyleValue::new(value, NAME)?;
        let toggle = || {
            value_as_bool(value).ok_or_else(|| {
                plotting_error(
                    NAME,
                    format!("waitfor: {key} must be logical or 'on'/'off'"),
                )
            })
        };
        let text = |value: &'static str| Text(Cow::Borrowed(value));
        Ok(match self {
            Self::Grid
            | Self::MinorGrid
            | Self::Visible
            | Self::AxisEqual
            | Self::LegendVisible
            | Self::Colorbar => Logical(toggle()?),
            Self::Box | Self::DirectionGrid(_) | Self::HiddenLineRemoval => text(on_off(toggle()?)),
            Self::Colormap => {
                let name = input
                    .text()
                    .ok_or_else(|| plotting_error(NAME, "waitfor: Colormap must be text"))?;
                Text(Cow::Owned(
                    format!("{:?}", parse_colormap_name(&name, NAME)?).to_ascii_lowercase(),
                ))
            }
            Self::NextPlot => text(parse_axes_next_plot(input, NAME)?.as_str()),
            Self::XScale | Self::YScale => text(scale_mode_from_value(value, NAME)?.as_str()),
            Self::YDir => text(y_direction(input, NAME)?.as_str()),
            Self::YAxisLocation => Text(Cow::Owned(y_axis_location(input, NAME)?)),
            Self::FontSize => Number(f64::from(parse_plot_font_size(value, NAME)?)),
            Self::Position | Self::OuterPosition => Position(parse_figure_position(value, NAME)?),
            Self::Units => Text(Cow::Owned(parse_axes_units(input, NAME)?)),
            Self::DataAspectRatio => Triple(data_aspect_ratio_from_value(value, NAME)?),
            Self::DataAspectRatioMode => text(data_aspect_ratio_mode_from_value(value, NAME)?),
            Self::View => Pair(view_angles(value, NAME)?.map(f64::from)),
            Self::XTickMode | Self::YTickMode | Self::XTickLabelMode | Self::YTickLabelMode => {
                text(match tick_mode_from_value(value, NAME, key)? {
                    TickMode::Auto => "auto",
                    TickMode::Manual => "manual",
                })
            }
            Self::XTickLabelFormat => Text(Cow::Owned(tick_format_from_value(
                value,
                NAME,
                "XTickLabelFormat",
            )?)),
            Self::YTickLabelFormat => Text(Cow::Owned(tick_format_from_value(
                value,
                NAME,
                "YTickLabelFormat",
            )?)),
            Self::XTickLabelRotation => {
                Number(finite_angle_from_value(value, NAME, "XTickLabelRotation")?)
            }
            Self::YTickLabelRotation => {
                Number(finite_angle_from_value(value, NAME, "YTickLabelRotation")?)
            }
            Self::TickLabelInterpreter => {
                Text(Cow::Owned(tick_label_interpreter_from_value(value, NAME)?))
            }
            Self::Color
            | Self::XColor
            | Self::YColor
            | Self::XDir
            | Self::TickDir
            | Self::FontName
            | Self::GridLineStyle
            | Self::LineWidth
            | Self::PositionConstraint => {
                let mut style = AxesRulerStyle::default();
                ruler_edit(&key.to_ascii_lowercase(), value, input, NAME)?(&mut style);
                let meta = AxesMetadata {
                    ruler: style,
                    ..Default::default()
                };
                self.read(&meta, &meta)
                    .expect("ruler properties always read")
                    .into_owned()
            }
        })
    }
}
