//! RunMat `figure` builtin for selecting and creating plotting windows.

use runmat_builtins::{
    FIGURE_DESCRIPTOR, FIGURE_ERROR_TOO_MANY_OUTPUTS, FIGURE_INTEGER_PROPERTY_EXTENSION,
    FIGURE_INTEGER_TARGET_EXTENSION, FIGURE_NEXT_SELECTOR_EXTENSION,
    FIGURE_SINGLE_TARGET_EXTENSION,
};

use runmat_macros::runtime_builtin;
use runmat_value::{NumericDType, Value};

use super::op_common::handles::parse_optional_figure_handle;
use super::properties::{set_properties_with_runtime, validate_figure_property_value, PlotHandle};
use super::state::{new_figure_handle, select_figure};
use crate::builtins::plotting::plotting_error;

#[path = "figure/theme.rs"]
pub(crate) mod theme;

#[runtime_builtin(
    name = "figure",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::figure"
)]
pub fn figure_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    arguments: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<f64> {
    let _scope = runtime.as_ref().map(|runtime| runtime.enter());
    crate::output_count::validate_fixed_outputs(
        &FIGURE_DESCRIPTOR,
        &FIGURE_ERROR_TOO_MANY_OUTPUTS,
        "figure",
    )
    .map_err(super::coordinate_admission::terminal)?;
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "figure")?;
    work.finish(figure_impl(arguments.view(), runtime.as_ref(), &work))
}

fn figure_impl(
    rest: crate::call::FunctionArgumentView<'_>,
    runtime: Option<&crate::context::RuntimeContext>,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<f64> {
    ensure_figure_target_extensions(rest)?;
    let (target_info, property_args) = if rest.is_empty() {
        (None, rest)
    } else {
        match parse_optional_figure_target(&rest[0], rest.len())? {
            Some(handle) => (Some(FigureTarget::Existing(handle)), rest.range(1..)?),
            None if is_next_selector(&rest[0]) => (Some(FigureTarget::New), rest.range(1..)?),
            None => (Some(FigureTarget::New), rest),
        }
    };

    ensure_figure_integer_property_extensions(property_args)?;

    // Validate properties before any state modifications
    if !property_args.is_empty() {
        validate_figure_properties(
            property_args,
            target_info.as_ref().and_then(FigureTarget::target_figure),
        )?;
    }

    work.check()?;
    // Now that validation passed, create/select the figure
    let handle = match target_info {
        Some(FigureTarget::Existing(h)) => {
            select_figure(h);
            h
        }
        Some(FigureTarget::New) | None => new_figure_handle(),
    };

    // Apply properties after figure creation/selection
    if !property_args.is_empty() {
        set_properties_with_runtime(runtime, PlotHandle::Figure(handle), property_args, "figure")?;
    }
    Ok(handle.as_u32() as f64)
}

fn ensure_figure_target_extensions(
    args: crate::call::FunctionArgumentView<'_>,
) -> crate::BuiltinResult<()> {
    let Some(target) = args.first() else {
        return Ok(());
    };
    if is_typed_integer_target(target) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &FIGURE_INTEGER_TARGET_EXTENSION,
            "figure",
        )?;
    }
    if is_single_target(target) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &FIGURE_SINGLE_TARGET_EXTENSION,
            "figure",
        )?;
    }
    if is_next_selector(target) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &FIGURE_NEXT_SELECTOR_EXTENSION,
            "figure",
        )?;
    }
    Ok(())
}

fn is_typed_integer_target(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(tensor) if tensor.integer_storage().is_some())
}

fn is_single_target(value: &Value) -> bool {
    matches!(value, Value::Tensor(tensor) if tensor.numeric_dtype() == NumericDType::F32)
}

fn ensure_figure_integer_property_extensions(
    args: crate::call::FunctionArgumentView<'_>,
) -> crate::BuiltinResult<()> {
    if !args.len().is_multiple_of(2) {
        return Ok(());
    }
    for pair in args.chunks_exact(2) {
        let Some(property) = figure_property_name(&pair[0]) else {
            continue;
        };
        let value = &pair[1];
        if !is_typed_integer_target(value) || !is_supported_integer_property_route(&property) {
            continue;
        }
        crate::compatibility::ensure_builtin_extension_enabled(
            &FIGURE_INTEGER_PROPERTY_EXTENSION,
            "figure",
        )?;
        if matches!(
            property.as_str(),
            "position" | "color" | "currentaxes" | "sgtitle"
        ) {
            ensure_integer_property_exact_f64(value, &property)?;
        }
    }
    Ok(())
}

fn figure_property_name(value: &Value) -> Option<String> {
    crate::builtins::common::validation::value_text_scalar_string(value)
        .map(|text| text.trim().to_ascii_lowercase())
}

fn is_supported_integer_property_route(property: &str) -> bool {
    matches!(
        property,
        "position" | "color" | "numbertitle" | "visible" | "currentaxes" | "sgtitle"
    )
}

fn ensure_integer_property_exact_f64(value: &Value, property: &str) -> crate::BuiltinResult<()> {
    let exact = crate::builtins::common::validation::integer_is_exact_f64;
    let valid = match value {
        Value::Int(value) => exact(value),
        Value::Tensor(tensor) => tensor
            .integer_storage()
            .is_none_or(|storage| storage.exact_values().iter().all(exact)),
        _ => true,
    };
    if valid {
        Ok(())
    } else {
        Err(plotting_error(
            "figure",
            format!("figure: integer {property} values must be exactly representable as double"),
        ))
    }
}

enum FigureTarget {
    Existing(super::state::FigureHandle),
    New,
}

impl FigureTarget {
    fn target_figure(&self) -> Option<super::state::FigureHandle> {
        match self {
            FigureTarget::Existing(handle) => Some(*handle),
            FigureTarget::New => None,
        }
    }
}

fn validate_figure_properties(
    args: crate::call::FunctionArgumentView<'_>,
    target_figure: Option<super::state::FigureHandle>,
) -> crate::BuiltinResult<()> {
    if !args.len().is_multiple_of(2) {
        return Err(crate::builtins::plotting::plotting_error(
            "figure",
            "figure: property arguments must be name/value pairs",
        ));
    }
    for pair in args.chunks_exact(2) {
        validate_figure_property_value(&pair[0], &pair[1], target_figure, "figure")?;
    }
    Ok(())
}

fn parse_optional_figure_target(
    value: &Value,
    arg_count: usize,
) -> crate::BuiltinResult<Option<super::state::FigureHandle>> {
    let target =
        if let Some(text) = crate::builtins::common::validation::value_text_scalar_string(value) {
            super::op_common::handles::parse_string_handle_or_next(&text, "figure")
        } else if matches!(
            value,
            Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
        ) {
            Err(plotting_error(
                "figure",
                "figure: target or property name must be scalar text",
            ))
        } else {
            parse_optional_figure_handle(value, "figure")
        };
    match target {
        Ok(target) => Ok(target),
        Err(_) if starts_property_pairs(value, arg_count) => Ok(None),
        Err(_) if is_text(value) && !arg_count.is_multiple_of(2) => Err(plotting_error(
            "figure",
            "figure: property/value arguments must come in pairs",
        )),
        Err(err) => Err(err),
    }
}

fn starts_property_pairs(value: &Value, arg_count: usize) -> bool {
    is_text(value) && arg_count.is_multiple_of(2)
}

fn is_text(value: &Value) -> bool {
    crate::builtins::common::validation::value_is_text_scalar(value)
}

fn is_next_selector(value: &Value) -> bool {
    crate::builtins::common::validation::value_text_scalar_string(value)
        .is_some_and(|text| text.trim().eq_ignore_ascii_case("next"))
}

#[cfg(test)]
#[path = "figure_tests.rs"]
mod tests;
