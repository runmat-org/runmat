//! Specific graphics identities; property support remains owned by the chart.
//!
//! Standard spellings follow the public MathWorks graphics-object reference:
//! https://www.mathworks.com/help/matlab/graphics-object-properties.html
//! An identity is not a claim of every MATLAB property or callback capability.

use super::{standard, ClassIdentity, StaticClassIdentity};

pub const GRAPHICS_HANDLE: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.Graphics");
pub const GRAPHICS_PLACEHOLDER: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.GraphicsPlaceholder");

const APP_CONTROL_GRAPHICS_TYPES: &[(&str, StaticClassIdentity)] = &[
    ("uipanel", standard::UI_PANEL),
    ("uibuttongroup", standard::UI_BUTTON_GROUP),
    ("uitabgroup", standard::UI_TAB_GROUP),
    ("uitab", standard::UI_TAB),
    ("uigridlayout", standard::UI_GRID_LAYOUT),
    ("uilabel", standard::UI_LABEL),
    ("uibutton", standard::UI_PUSH_BUTTON),
    ("uistatebutton", standard::UI_STATE_BUTTON),
    ("uicheckbox", standard::UI_CHECK_BOX),
    ("uicontrol", standard::UI_CONTROL),
    ("uieditfield", standard::UI_EDIT_FIELD),
    ("uinumericeditfield", standard::UI_NUMERIC_EDIT_FIELD),
];

/// Containers MATLAB accepts as the parent of a UI component such as
/// `uiaxes`, `uipanel`, `uilabel`, `uibutton` or `uitable`.
pub const APP_COMPONENT_PARENTS: &[StaticClassIdentity] = &[
    standard::FIGURE,
    standard::UI_PANEL,
    standard::UI_TAB,
    standard::UI_BUTTON_GROUP,
    standard::UI_GRID_LAYOUT,
];

/// The container classes MATLAB accepts as the positional parent of the
/// named app constructor. `uistyle` takes no parent; a name that is not an
/// app constructor has none.
pub fn app_parent_classes(constructor: &str) -> &'static [StaticClassIdentity] {
    match constructor {
        "uitab" => &[standard::UI_TAB_GROUP],
        "uimenu" => &[
            standard::FIGURE,
            standard::UI_MENU,
            standard::UI_CONTEXT_MENU,
        ],
        "uicontextmenu" => &[standard::FIGURE],
        "uiaxes" | "uitable" => APP_COMPONENT_PARENTS,
        name if app_control_graphics_class(name).is_some() => APP_COMPONENT_PARENTS,
        _ => &[],
    }
}

pub fn app_control_graphics_leaf(class: &ClassIdentity) -> Option<StaticClassIdentity> {
    APP_CONTROL_GRAPHICS_TYPES
        .iter()
        .find_map(|&(_, member)| class.is(member).then_some(member))
}

pub fn app_control_graphics_type(class: StaticClassIdentity) -> Option<&'static str> {
    APP_CONTROL_GRAPHICS_TYPES
        .iter()
        .find_map(|&(name, member)| (class == member).then_some(name))
}

pub fn app_control_graphics_class(name: &str) -> Option<StaticClassIdentity> {
    APP_CONTROL_GRAPHICS_TYPES
        .iter()
        .find_map(|&(type_name, member)| (name == type_name).then_some(member))
}

pub const GRAPHICS_COLOR_BAR: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.illustration.ColorBar");
pub const GRAPHICS_HISTOGRAM: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.chart.primitive.Histogram");
pub const GRAPHICS_HISTOGRAM2: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.chart.primitive.Histogram2");
pub const GRAPHICS_LINE: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.chart.primitive.Line");
pub const GRAPHICS_ANIMATED_LINE: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.animation.AnimatedLine");
pub const GRAPHICS_BUBBLE_CHART: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.chart.primitive.BubbleChart");
pub const GRAPHICS_SCATTER: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.chart.primitive.Scatter");
pub const GRAPHICS_BAR: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.chart.primitive.Bar");
pub const GRAPHICS_STEM: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.chart.primitive.Stem");
pub const GRAPHICS_ERROR_BAR: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.chart.primitive.ErrorBar");
pub const GRAPHICS_STAIR: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.chart.primitive.Stair");
pub const GRAPHICS_QUIVER: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.chart.primitive.Quiver");
pub const GRAPHICS_IMAGE: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.primitive.Image");
pub const GRAPHICS_CONFUSION_MATRIX: StaticClassIdentity =
    StaticClassIdentity::new("mlearnlib.graphics.chart.ConfusionMatrixChart");
pub const GRAPHICS_BOX_CHART: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.chart.primitive.BoxChart");
pub const GRAPHICS_HEATMAP: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.chart.HeatmapChart");
pub const GRAPHICS_FUNCTION_SURFACE: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.function.FunctionSurface");
pub const GRAPHICS_PARAMETERIZED_FUNCTION_SURFACE: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.function.ParameterizedFunctionSurface");
pub const GRAPHICS_FUNCTION_CONTOUR: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.function.FunctionContour");
pub const GRAPHICS_AREA: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.chart.primitive.Area");
pub const GRAPHICS_SURFACE: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.primitive.Surface");
pub const GRAPHICS_RECTANGLE: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.primitive.Rectangle");
pub const GRAPHICS_PATCH: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.primitive.Patch");
pub const GRAPHICS_CONTOUR: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.chart.primitive.Contour");
pub const GRAPHICS_POLAR_COMPASS: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.chart.primitive.PolarCompassPlot");
pub const GRAPHICS_CONSTANT_REGION: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.chart.decoration.ConstantRegion");
pub const GRAPHICS_CONSTANT_LINE: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.chart.decoration.ConstantLine");
pub const GRAPHICS_TEXT: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.primitive.Text");
pub const GRAPHICS_LEGEND: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.illustration.Legend");
pub const GRAPHICS_NUMERIC_RULER: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.axis.decorator.NumericRuler");
pub const GRAPHICS_WORD_CLOUD: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.chart.WordCloudChart");
pub const GRAPHICS_STACKED_LINE: StaticClassIdentity =
    StaticClassIdentity::new("matlab.graphics.chart.StackedLineChart");

/// RunMat's aggregated bin-scatter chart, not a generic MATLAB Scatter object.
pub const GRAPHICS_BINSCATTER: StaticClassIdentity =
    StaticClassIdentity::new("runmat.graphics.chart.BinScatter");
/// RunMat's single pie-chart owner, not MATLAB's legacy patch/text output array.
pub const GRAPHICS_PIE: StaticClassIdentity = StaticClassIdentity::new("runmat.graphics.chart.Pie");
/// RunMat's text/marker aggregate, not an invented generic chart fallback.
pub const GRAPHICS_TEXT_SCATTER: StaticClassIdentity =
    StaticClassIdentity::new("runmat.graphics.chart.TextScatter");
