//! Existing property algorithms at the selected registry transaction boundary.

use super::super::*;
use super::transactions::{with_decoration_mut, DecorationTransition};

pub(crate) fn set_sg_title_properties_for_figure_for_property(
    property: &PropertyMutationTarget,

    handle: FigureHandle,
    text: Option<String>,
    style: Option<TextStyle>,
) -> Result<f64, FigureError> {
    let (object_handle, figure_clone) = with_decoration_mut(
        property,
        handle,
        0,
        PlotObjectKind::SuperTitle,
        DecorationTransition::CreateOrUpdate,
        |state| {
            if let Some(text) = text {
                state.figure.set_sg_title(text);
            }
            if let Some(style) = style {
                state.figure.set_sg_title_style(style);
            }
        },
    )?;
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok(object_handle)
}

/// The screen size `get(groot, 'ScreenSize')` reports, in pixels: the
/// primary display's logical size from the native host, else 1920x1080
/// (no native display, or before the host has started). Figure Units
/// 'normalized' are fractions of it.
pub(crate) fn screen_size_pixels() -> [f64; 2] {
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    if let Some(size) = runmat_plot::gui::host_loop::native_screen_size() {
        return size;
    }
    [1920.0, 1080.0]
}

/// Pixels per inch, as MATLAB lays out figures on a standard-resolution
/// display.
const FIGURE_PIXELS_PER_INCH: f64 = 96.0;

/// Figure Units: the units Position reads and writes in. The registry keeps
/// Position in pixels, whose origin is 1; every other unit starts at 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum FigureUnits {
    #[default]
    Pixels,
    Normalized,
    Inches,
    Centimeters,
    Points,
}

impl FigureUnits {
    pub(crate) fn parse(text: &str) -> Option<Self> {
        Some(match text.to_ascii_lowercase().as_str() {
            "pixels" => Self::Pixels,
            "normalized" => Self::Normalized,
            "inches" => Self::Inches,
            "centimeters" => Self::Centimeters,
            "points" => Self::Points,
            _ => return None,
        })
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Pixels => "pixels",
            Self::Normalized => "normalized",
            Self::Inches => "inches",
            Self::Centimeters => "centimeters",
            Self::Points => "points",
        }
    }

    /// Pixels per unit along x and y.
    fn scale(self) -> [f64; 2] {
        match self {
            Self::Pixels => [1.0, 1.0],
            Self::Normalized => screen_size_pixels(),
            Self::Inches => [FIGURE_PIXELS_PER_INCH; 2],
            Self::Centimeters => [FIGURE_PIXELS_PER_INCH / 2.54; 2],
            Self::Points => [FIGURE_PIXELS_PER_INCH / 72.0; 2],
        }
    }

    /// A rectangle `[left bottom width height]` in these units as pixels.
    pub(crate) fn to_pixels(self, rect: [f64; 4]) -> [f64; 4] {
        if self == Self::Pixels {
            return rect;
        }
        let [x, y] = self.scale();
        [
            1.0 + rect[0] * x,
            1.0 + rect[1] * y,
            rect[2] * x,
            rect[3] * y,
        ]
    }

    /// A pixel rectangle in these units.
    pub(crate) fn pixels_in_units(self, rect: [f64; 4]) -> [f64; 4] {
        if self == Self::Pixels {
            return rect;
        }
        let [x, y] = self.scale();
        [
            (rect[0] - 1.0) / x,
            (rect[1] - 1.0) / y,
            rect[2] / x,
            rect[3] / y,
        ]
    }
}

/// uifigure constructor properties the Runtime keeps outside the scene.
#[derive(Debug, Default)]
pub(crate) struct AppFigureLanguage {
    pub(crate) user_data: Option<runmat_value::Value>,
    pub(crate) theme_changed: Option<super::super::ThemeChangedCallback>,
    pub(crate) units: FigureUnits,
}

pub(crate) fn set_figure_units_for_property(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    units: FigureUnits,
) -> Result<(), FigureError> {
    let ((), figure_clone) = with_figure_mut_for_property(property, handle, |state| {
        state.units = units;
    })?;
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok(())
}

pub(crate) fn set_figure_name_for_property(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    name: String,
) -> Result<(), FigureError> {
    let ((), figure_clone) = with_figure_mut_for_property(property, handle, |state| {
        state.figure.set_name(name);
    })?;
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok(())
}

pub(crate) fn set_figure_tag_for_property(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    tag: String,
) -> Result<(), FigureError> {
    let ((), figure_clone) = with_figure_mut_for_property(property, handle, |state| {
        state.tag = tag;
    })?;
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok(())
}

pub(crate) fn set_figure_user_data_for_property(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    value: runmat_value::Value,
    builtin: &'static str,
) -> crate::BuiltinResult<()> {
    let runtime = crate::context::legacy::active();
    let token = callbacks::retain_value_in_context(runtime.as_ref(), value, builtin)?;
    let ((), figure_clone) = with_figure_mut_for_property(property, handle, |state| {
        state.user_data = Some(token);
    })
    .map_err(|error| map_figure_error(builtin, error))?;
    property
        .notify(handle, &figure_clone, FigureEventKind::Updated)
        .map_err(|error| map_figure_error(builtin, error))?;
    Ok(())
}

pub(crate) fn set_figure_number_title_for_property(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    enabled: bool,
) -> Result<(), FigureError> {
    let ((), figure_clone) = with_figure_mut_for_property(property, handle, |state| {
        state.figure.set_number_title(enabled);
    })?;
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok(())
}

pub(crate) fn set_figure_handle_visibility_for_property(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    mode: &'static str,
) -> Result<(), FigureError> {
    let ((), figure_clone) = with_figure_mut_for_property(property, handle, |state| {
        state.figure.handle_visibility = mode;
    })?;
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok(())
}

pub(crate) fn set_figure_visible_for_property(
    property: &PropertyMutationTarget,

    handle: FigureHandle,
    visible: bool,
) -> Result<(bool, Figure), FigureError> {
    let ((was_visible, now_visible), figure_clone) =
        with_figure_mut_for_property(property, handle, |state| {
            let was_visible = state.figure.visible;
            state.figure.set_visible(visible);
            (was_visible, state.figure.visible)
        })?;
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok((!was_visible && now_visible, figure_clone))
}

pub(crate) fn set_figure_position_for_property(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    position: [f64; 4],
) -> Result<(), FigureError> {
    let ((), figure_clone) = with_figure_mut_for_property(property, handle, |state| {
        // Position arrives in the Figure's Units.
        state.figure.set_position(state.units.to_pixels(position));
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        {
            state.observed_native_position = None;
        }
    })?;
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok(())
}

pub(crate) fn set_figure_background_color_for_property(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    color: Vec4,
) -> Result<(), FigureError> {
    let ((), figure_clone) = with_figure_mut_for_property(property, handle, |state| {
        state.figure.set_background_color(color);
    })?;
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok(())
}

pub(crate) fn set_figure_theme_for_property(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    edit: crate::builtins::plotting::figure::theme::ThemeEdit,
) -> Result<(), FigureError> {
    let ((), figure_clone) = with_figure_mut_for_property(property, handle, |state| {
        state.figure.theme_mode = edit.resolve(state.figure.theme_mode);
    })?;
    property.notify(handle, &figure_clone, FigureEventKind::Updated)?;
    Ok(())
}
