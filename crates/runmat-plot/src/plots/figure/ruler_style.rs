//! Axes background, ruler colors, ruler line width, tick direction, x direction and
//! the position constraint. Unset fields keep the theme's look.
use super::YDirection;
use serde::{Deserialize, Serialize};

/// Axes `TickDir`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TickDirection {
    In,
    #[default]
    Out,
    Both,
    None,
}

impl TickDirection {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::In => "in",
            Self::Out => "out",
            Self::Both => "both",
            Self::None => "none",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Some(match text.trim().to_ascii_lowercase().as_str() {
            "in" => Self::In,
            "out" => Self::Out,
            "both" => Self::Both,
            "none" => Self::None,
            _ => return None,
        })
    }

    /// Tick end points along the outward normal of a ruler at `edge`.
    /// `outward` is +1 when outside the plot box lies at larger screen
    /// coordinates (bottom x ruler, right y ruler) and -1 otherwise.
    pub fn span(self, edge: f32, length: f32, outward: f32) -> (f32, f32) {
        match self {
            Self::Out => (edge, edge + outward * length),
            Self::In => (edge - outward * length, edge),
            Self::Both => (edge - outward * length, edge + outward * length),
            Self::None => (edge, edge),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AxesRulerStyle {
    #[serde(default, skip_serializing_if = "is_normal")]
    pub x_direction: YDirection,
    /// Axes `Color`: RGBA; alpha 0 is 'none'. `None` is the theme background.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<[f32; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_color: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y_color: Option<[f32; 3]>,
    /// An explicitly invisible ruler differs from an unset theme color.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hide_x_ruler: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hide_y_ruler: bool,
    /// Axes `LineWidth` in points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_width: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_dir: Option<TickDirection>,
    /// Requested family. Resolve it in the rendering context so a missing
    /// font on one device does not change the name saved with the figure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_name: Option<String>,
    /// Major grid stroke. Unset means solid, whereas LineStyle::None hides the lines.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_line_style: Option<crate::plots::LineStyle>,
    /// `PositionConstraint` is 'innerposition': Position names the plot box.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub inner_constraint: bool,
}

fn is_normal(direction: &YDirection) -> bool {
    *direction == YDirection::Normal
}

impl AxesRulerStyle {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// MATLAB's default ruler color, [0.15 0.15 0.15].
pub const DEFAULT_RULER_COLOR: [f32; 3] = [0.15, 0.15, 0.15];
/// MATLAB's default axes LineWidth in points.
pub const DEFAULT_AXES_LINE_WIDTH: f32 = 0.5;

impl super::Figure {
    pub fn axes_ruler_style(&self, axes_index: usize) -> AxesRulerStyle {
        self.axes_metadata(axes_index)
            .map(|meta| meta.ruler.clone())
            .unwrap_or_default()
    }

    pub fn update_axes_ruler_style(
        &mut self,
        axes_index: usize,
        edit: impl FnOnce(&mut AxesRulerStyle),
    ) {
        self.ensure_axes_metadata_capacity(axes_index + 1);
        edit(&mut self.axes_metadata[axes_index].ruler);
        self.dirty = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tick_spans_follow_the_outward_normal() {
        assert_eq!(TickDirection::Out.span(10., 3., 1.), (10., 13.));
        assert_eq!(TickDirection::In.span(10., 3., 1.), (7., 10.));
        assert_eq!(TickDirection::Both.span(10., 3., -1.), (13., 7.));
        assert_eq!(TickDirection::None.span(10., 3., 1.), (10., 10.));
    }

    #[test]
    fn default_ruler_style_serializes_empty_and_round_trips() {
        assert_eq!(
            serde_json::to_value(AxesRulerStyle::default()).unwrap(),
            serde_json::json!({})
        );
        let style = AxesRulerStyle {
            x_direction: YDirection::Reverse,
            color: Some([0.9, 0.9, 0.8, 1.0]),
            tick_dir: Some(TickDirection::Both),
            font_name: Some("Times New Roman".into()),
            grid_line_style: Some(crate::plots::LineStyle::DashDot),
            inner_constraint: true,
            ..Default::default()
        };
        let back: AxesRulerStyle =
            serde_json::from_value(serde_json::to_value(&style).unwrap()).unwrap();
        assert_eq!(back, style);
    }
}
