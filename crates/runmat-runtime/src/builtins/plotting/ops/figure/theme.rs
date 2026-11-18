//! MATLAB figure theme selection through the existing graphics property owner.

use runmat_plot::styling::FigureThemeMode;
use runmat_types::StaticClassIdentity;
use runmat_value::{CharArray, GraphicsReceiverKind, ObjectArray, UnboundedObjectBuilder, Value};

use super::super::{op_common::handles::numeric_handle_scalar, plotting_error, properties, state};
use crate::builtins::common::validation::value_text_scalar_string;
use crate::call::{BuiltinArguments, FunctionArgumentView};
use crate::context::{host_allocation::require_unbounded_workspace, RuntimeContext};
use crate::BuiltinResult;

const NAME: &str = "theme";
const GRAPHICS_THEME: StaticClassIdentity = StaticClassIdentity::new("GraphicsTheme");
const RESULT_WORKSPACE: &str = "theme values require an unrestricted graphics workspace";

#[derive(Clone, Copy)]
pub(crate) enum ThemeEdit {
    Palette(FigureThemeMode),
    Manual { auto_palette: FigureThemeMode },
}

impl ThemeEdit {
    pub(crate) fn palette(
        value: &Value,
        builtin: &'static str,
        allow_auto: bool,
    ) -> BuiltinResult<Self> {
        let color = match value {
            Value::Object(object) if object.is_class(GRAPHICS_THEME) => object
                .property("BaseColorStyle")
                .and_then(value_text_scalar_string),
            value => value_text_scalar_string(value),
        };
        let mode = match color.as_deref() {
            Some("light") => FigureThemeMode::Light,
            Some("dark") => FigureThemeMode::Dark,
            Some("auto") if allow_auto && !matches!(value, Value::Object(_)) => {
                FigureThemeMode::Auto
            }
            _ => {
                let expected = if allow_auto {
                    "'light', 'dark', 'auto', or a GraphicsTheme"
                } else {
                    "'light', 'dark', or a GraphicsTheme"
                };
                return Err(plotting_error(
                    builtin,
                    format!("{builtin}: expected {expected}"),
                ));
            }
        };
        Ok(Self::Palette(mode))
    }

    pub(crate) fn selection_mode(value: &Value, builtin: &'static str) -> BuiltinResult<Self> {
        match value_text_scalar_string(value).as_deref() {
            Some("auto") => Ok(Self::Palette(FigureThemeMode::Auto)),
            Some("manual") => Ok(Self::Manual {
                auto_palette: effective(FigureThemeMode::Auto),
            }),
            _ => Err(plotting_error(
                builtin,
                format!("{builtin}: ThemeMode must be 'auto' or 'manual'"),
            )),
        }
    }

    pub(crate) fn resolve(self, current: FigureThemeMode) -> FigureThemeMode {
        match self {
            Self::Palette(mode) => mode,
            Self::Manual { auto_palette } if current.is_auto() => auto_palette,
            Self::Manual { .. } => current,
        }
    }
}

fn effective(mode: FigureThemeMode) -> FigureThemeMode {
    if !mode.is_auto() {
        return mode;
    }
    let background = super::super::web::current_plot_theme_config()
        .build_theme()
        .get_background_color();
    let luma = 0.2126 * background.x + 0.7152 * background.y + 0.0722 * background.z;
    if luma >= 0.5 {
        FigureThemeMode::Light
    } else {
        FigureThemeMode::Dark
    }
}

fn chars(text: &str) -> Value {
    Value::CharArray(CharArray::new_row(text))
}

pub(crate) fn value(mode: FigureThemeMode) -> Value {
    let (name, style) = if effective(mode) == FigureThemeMode::Light {
        ("Light Theme", "light")
    } else {
        ("Dark Theme", "dark")
    };
    let mut theme =
        UnboundedObjectBuilder::with_property_capacity(GRAPHICS_THEME.display_name(), 2);
    theme.insert("Name".into(), chars(name));
    theme.insert("BaseColorStyle".into(), chars(style));
    Value::Object(theme.finish())
}

pub(crate) fn mode_value(mode: FigureThemeMode) -> Value {
    chars(if mode.is_auto() { "auto" } else { "manual" })
}

pub(crate) fn admit_property_read(builtin: &'static str) -> BuiltinResult<()> {
    crate::context::legacy::read_active(|runtime| {
        require_unbounded_workspace(runtime, builtin, RESULT_WORKSPACE)
    })
}

enum Target<'a> {
    Alias(state::FigureHandle),
    Selected(&'a Value),
}

impl<'a> Target<'a> {
    fn from_value(value: &'a Value) -> BuiltinResult<Self> {
        if let Some(selection) = properties::select_graphics_property(value, NAME)? {
            return match selection.receiver().kind() {
                GraphicsReceiverKind::Figure { .. } => Ok(Self::Selected(value)),
                _ => Err(invalid_target()),
            };
        }
        Self::from_numeric(numeric_handle_scalar(value).ok_or_else(invalid_target)?)
    }

    fn from_numeric(value: f64) -> BuiltinResult<Self> {
        if !value.is_finite() || value < 1.0 || value > f64::from(u32::MAX) || value.fract() != 0.0
        {
            return Err(invalid_target());
        }
        match properties::resolve_plot_handle(&Value::Num(value), NAME)? {
            properties::PlotHandle::Figure(handle) => Ok(Self::Alias(handle)),
            _ => Err(invalid_target()),
        }
    }

    async fn set(&self, runtime: Option<&RuntimeContext>, values: &[Value]) -> BuiltinResult<()> {
        let args = FunctionArgumentView::from_slice(values);
        match self {
            Self::Alias(handle) => properties::set_properties_with_runtime(
                runtime,
                properties::PlotHandle::Figure(*handle),
                args,
                NAME,
            ),
            Self::Selected(value) => {
                properties::set_receiver_properties_with_runtime(runtime, value, args, NAME)
                    .await?
                    .ok_or_else(invalid_target)
            }
        }
    }

    async fn get(&self) -> BuiltinResult<Value> {
        match self {
            Self::Alias(handle) => properties::get_properties(
                properties::PlotHandle::Figure(*handle),
                Some("Theme"),
                NAME,
            ),
            Self::Selected(value) => {
                properties::get_receiver_properties(value, Some("Theme"), NAME)
                    .await?
                    .ok_or_else(invalid_target)
            }
        }
    }
}

fn invalid_target() -> crate::RuntimeError {
    plotting_error(NAME, "theme: expected a live figure or an array of figures")
}

fn targets(value: &Value) -> BuiltinResult<(Vec<Target<'_>>, Option<&[usize]>)> {
    match value {
        Value::ObjectArray(array) => {
            let figures = array
                .data()
                .iter()
                .map(Target::from_value)
                .collect::<BuiltinResult<_>>()?;
            Ok((figures, Some(array.shape())))
        }
        Value::Tensor(tensor) if tensor.len() != 1 => {
            let figures = (0..tensor.len())
                .map(|index| {
                    let element = tensor.numeric_value_at(index).ok_or_else(invalid_target)?;
                    Target::from_numeric(element.materialize_f64())
                })
                .collect::<BuiltinResult<_>>()?;
            Ok((figures, Some(tensor.shape())))
        }
        value => Ok((vec![Target::from_value(value)?], None)),
    }
}

fn is_palette_argument(value: &Value) -> bool {
    matches!(
        value,
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
    ) || matches!(value, Value::Object(object) if object.is_class(GRAPHICS_THEME))
}

#[runmat_macros::runtime_builtin(
    name = "theme",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::figure::theme"
)]
pub async fn theme_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<Value> {
    let outputs = crate::output_count::current_output_count_in(runtime.as_ref());
    if arguments.len() > 2 || outputs.is_some_and(|outputs| outputs > 1) {
        return Err(plotting_error(
            NAME,
            "theme: expected at most two inputs and one output",
        ));
    }
    require_unbounded_workspace(runtime.as_ref(), NAME, RESULT_WORKSPACE)?;
    let (target, palette) = match arguments.len() {
        0 => (None, None),
        1 if is_palette_argument(&arguments[0]) => (None, Some(&arguments[0])),
        1 => (Some(&arguments[0]), None),
        _ => (Some(&arguments[0]), Some(&arguments[1])),
    };
    let edit = palette
        .map(|value| ThemeEdit::palette(value, NAME, true))
        .transpose()?;
    let (targets, shape) = if let Some(target) = target {
        targets(target)?
    } else {
        let handle = state::current_figure_handle();
        state::select_figure(handle);
        (vec![Target::Alias(handle)], None)
    };
    if let Some(edit) = edit {
        let settings = match edit {
            ThemeEdit::Palette(FigureThemeMode::Auto) => [chars("ThemeMode"), chars("auto")],
            ThemeEdit::Palette(FigureThemeMode::Light) => [chars("Theme"), chars("light")],
            ThemeEdit::Palette(FigureThemeMode::Dark) => [chars("Theme"), chars("dark")],
            ThemeEdit::Manual { .. } => [chars("ThemeMode"), chars("manual")],
        };
        for target in &targets {
            target.set(runtime.as_ref(), &settings).await?;
        }
    }
    if outputs == Some(0) {
        return Ok(Value::output_list(Vec::new()));
    }
    let mut output = Vec::with_capacity(targets.len());
    for target in &targets {
        output.push(target.get().await?);
    }
    if let Some(shape) = shape {
        return ObjectArray::new(GRAPHICS_THEME.display_name(), output, shape.to_vec())
            .map(Value::ObjectArray)
            .map_err(|error| plotting_error(NAME, format!("theme: {error}")));
    }
    output.pop().ok_or_else(invalid_target)
}

#[cfg(test)]
#[path = "theme/tests.rs"]
mod tests;
