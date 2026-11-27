//! Shared readback for Axes properties that live in committed metadata.

use super::*;
use runmat_plot::plots::figure::{AxesPresentation, YDirection};
use runmat_plot::plots::AxesMetadata;

#[derive(Clone, Copy)]
pub(crate) enum AxesStoredProperty {
    Grid,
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

    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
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
            Self::Box => Logical(meta.box_enabled),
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
        })
    }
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

#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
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
            | Self::Box
            | Self::Visible
            | Self::AxisEqual
            | Self::LegendVisible
            | Self::Colorbar => Logical(toggle()?),
            Self::HiddenLineRemoval => text(on_off(toggle()?)),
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
                Number(tick_angle_from_value(value, NAME, "XTickLabelRotation")?)
            }
            Self::YTickLabelRotation => {
                Number(tick_angle_from_value(value, NAME, "YTickLabelRotation")?)
            }
            Self::TickLabelInterpreter => {
                Text(Cow::Owned(tick_label_interpreter_from_value(value, NAME)?))
            }
        })
    }
}
