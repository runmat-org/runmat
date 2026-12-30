//! One typed chart-family identity projection; no property dispatcher lives here.

use super::{FunctionSurfaceFunctionState, PlotChildHandleState, PlotObjectKind};
use runmat_types::{standard as class, StaticClassIdentity};

impl PlotChildHandleState {
    pub fn class_identity(&self) -> StaticClassIdentity {
        self.chart_identity().0
    }

    pub(super) fn chart_identity(&self) -> (StaticClassIdentity, &'static str) {
        match self {
            Self::Decoration(decoration) => match decoration.kind {
                PlotObjectKind::Legend => (class::GRAPHICS_LEGEND, "legend"),
                PlotObjectKind::XAxis | PlotObjectKind::YAxis => {
                    (class::GRAPHICS_NUMERIC_RULER, "numericruler")
                }
                _ => (class::GRAPHICS_TEXT, "text"),
            },
            Self::ColorBar(_) => (class::GRAPHICS_COLOR_BAR, "colorbar"),
            Self::Histogram(_) => (class::GRAPHICS_HISTOGRAM, "histogram"),
            Self::Histogram2(_) => (class::GRAPHICS_HISTOGRAM2, "histogram2"),
            Self::Line(_) | Self::Line3(_) => (class::GRAPHICS_LINE, "line"),
            Self::AnimatedLine(_) => (class::GRAPHICS_ANIMATED_LINE, "animatedline"),
            Self::Bubble(_) => (class::GRAPHICS_BUBBLE_CHART, "bubblechart"),
            Self::Scatter(_) | Self::Scatter3(_) => (class::GRAPHICS_SCATTER, "scatter"),
            Self::BarBaseline(_) => (
                StaticClassIdentity::new("matlab.graphics.chart.primitive.BaseLine"),
                "baseline",
            ),
            Self::Bar(_) => (class::GRAPHICS_BAR, "bar"),
            Self::Stem(_) => (class::GRAPHICS_STEM, "stem"),
            Self::ErrorBar(_) => (class::GRAPHICS_ERROR_BAR, "errorbar"),
            Self::Stairs(_) => (class::GRAPHICS_STAIR, "stairs"),
            Self::Quiver(_) => (class::GRAPHICS_QUIVER, "quiver"),
            Self::Image(_) => (class::GRAPHICS_IMAGE, "image"),
            Self::Heatmap(state) if state.confusion.is_some() => {
                (class::GRAPHICS_CONFUSION_MATRIX, "confusionmatrixchart")
            }
            Self::BoxChart(_) => (class::GRAPHICS_BOX_CHART, "boxchart"),
            Self::Heatmap(_) => (class::GRAPHICS_HEATMAP, "heatmap"),
            Self::Binscatter(_) => (class::GRAPHICS_BINSCATTER, "binscatter"),
            Self::FunctionSurface(state) => match &state.function {
                FunctionSurfaceFunctionState::Explicit(_) => {
                    (class::GRAPHICS_FUNCTION_SURFACE, "functionsurface")
                }
                FunctionSurfaceFunctionState::Parametric { .. } => (
                    class::GRAPHICS_PARAMETERIZED_FUNCTION_SURFACE,
                    "functionsurface",
                ),
            },
            Self::FunctionContour(_) => (class::GRAPHICS_FUNCTION_CONTOUR, "functioncontour"),
            Self::Area(_) => (class::GRAPHICS_AREA, "area"),
            Self::Surface(_) => (class::GRAPHICS_SURFACE, "surface"),
            Self::Patch(_) => (class::GRAPHICS_PATCH, "patch"),
            Self::Rectangle(_) => (class::GRAPHICS_RECTANGLE, "rectangle"),
            Self::Contour(_) | Self::ContourFill(_) => (class::GRAPHICS_CONTOUR, "contour"),
            Self::ReferenceLine(_) => (class::GRAPHICS_CONSTANT_LINE, "constantline"),
            Self::ConstantRegion(_) => (class::GRAPHICS_CONSTANT_REGION, "constantregion"),
            Self::PolarCompassPlot(_) => (class::GRAPHICS_POLAR_COMPASS, "polarcompassplot"),
            Self::Pie(_) => (class::GRAPHICS_PIE, "pie"),
            Self::Canvas { kind, .. } => (
                StaticClassIdentity::new(match *kind {
                    "textbox" => "matlab.graphics.shape.TextBox",
                    "rectangle" => "matlab.graphics.shape.Rectangle",
                    "ellipse" => "matlab.graphics.shape.Ellipse",
                    "arrow" => "matlab.graphics.shape.Arrow",
                    "doublearrow" => "matlab.graphics.shape.DoubleEndArrow",
                    "textarrow" => "matlab.graphics.shape.TextArrow",
                    "line" => "matlab.graphics.shape.Line",
                    _ => unreachable!("validated annotation type"),
                }),
                *kind,
            ),
            Self::Text(_) => (class::GRAPHICS_TEXT, "text"),
            Self::TextScatter(_) => (class::GRAPHICS_TEXT_SCATTER, "textscatter"),
            Self::WordCloud(_) => (class::GRAPHICS_WORD_CLOUD, "wordcloud"),
            Self::StackedPlot(_) => (class::GRAPHICS_STACKED_LINE, "stackedplot"),
        }
    }
}
