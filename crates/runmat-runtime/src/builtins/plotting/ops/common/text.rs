use runmat_builtins::BuiltinErrorDescriptor;
use runmat_plot::plots::{LegendStyle, TextStyle};
use runmat_value::NumericScalar;
use runmat_value::Value;

use crate::builtins::plotting::properties::{parse_text_style_pairs, split_legend_style_pairs};
use crate::builtins::plotting::state::{
    axes_handle_exists, current_axes_state, decode_axes_handle, is_axes_handle_alias_number,
    set_text_properties_for_axes_for_property, FigureError, FigureHandle, LegendEdit,
    PlotObjectKind,
};
use crate::builtins::plotting::style::value_as_string;
use crate::builtins::plotting::{plotting_error, plotting_error_with_source};
use crate::BuiltinResult;

use super::handles::numeric_handle_scalar;
use super::{prepare_graphics_target, PreparedAxesTarget};

pub struct TextCommand {
    target: AnnotationAxes,
    text: String,
    subtitle: Option<String>,
    style: TextStyle,
}

enum AnnotationAxes {
    Legacy(Option<(FigureHandle, usize)>),
    Selected(PreparedAxesTarget),
}

impl TextCommand {
    /// Resolve the active axes only after checking text and style. Exact
    /// handle forms carry their selected lease through the state mutation.
    pub(crate) fn apply(
        self,
        builtin: &'static str,
        kind: PlotObjectKind,
        apply_legacy: impl FnOnce(FigureHandle, usize, &str, TextStyle) -> Result<f64, FigureError>,
    ) -> BuiltinResult<f64> {
        self.apply_handles(builtin, kind, apply_legacy)
            .map(|(handle, _)| handle)
    }

    pub(crate) fn has_subtitle(&self) -> bool {
        self.subtitle.is_some()
    }

    pub(crate) fn apply_handles(
        self,
        builtin: &'static str,
        kind: PlotObjectKind,
        apply_legacy: impl FnOnce(FigureHandle, usize, &str, TextStyle) -> Result<f64, FigureError>,
    ) -> BuiltinResult<(f64, Option<f64>)> {
        let mut second = None;
        let handle = match self.target {
            AnnotationAxes::Legacy(target) => {
                let (figure, axes) = target.unwrap_or_else(current_axes_target);
                if let Some(subtitle) = self.subtitle {
                    second = Some(
                        crate::builtins::plotting::state::set_figure_subtitle_for_axes(
                            figure,
                            axes,
                            &subtitle,
                            self.style.clone(),
                        )
                        .map_err(|e| map_figure_error(builtin, e))?,
                    );
                }
                apply_legacy(figure, axes, &self.text, self.style)
            }
            AnnotationAxes::Selected(target) => {
                let target = target.resolve(builtin)?;
                let (figure, axes) = target.coordinates();
                if let Some(subtitle) = self.subtitle {
                    second = Some(
                        set_text_properties_for_axes_for_property(
                            target.authority(),
                            figure,
                            axes,
                            PlotObjectKind::Subtitle,
                            Some(subtitle),
                            Some(self.style.clone()),
                        )
                        .map_err(|e| map_figure_error(builtin, e))?,
                    );
                }
                set_text_properties_for_axes_for_property(
                    target.authority(),
                    figure,
                    axes,
                    kind,
                    Some(self.text),
                    Some(self.style),
                )
            }
        }
        .map_err(|error| map_figure_error(builtin, error))?;
        Ok((handle, second))
    }
}

#[derive(Clone, Debug)]
pub struct LegendCommand {
    pub target: (FigureHandle, usize),
    pub edit: LegendEdit,
    pub labels: Option<Vec<String>>,
    /// `legend(subset, labels)`: plot indices named in order; other objects
    /// in the axes leave the legend.
    pub subset: Option<Vec<usize>>,
    pub style: LegendStyle,
}

pub fn value_as_text_lines(
    value: &Value,
) -> Result<Option<Vec<String>>, runmat_value::Utf16DecodeError> {
    Ok(match value {
        Value::String(runmat_value::StringElement::Text(text)) => {
            Some(vec![text.as_str().to_owned()])
        }
        Value::CharArray(chars) => Some(vec![runmat_value::decode_utf16_code_units(chars.data())?]),
        Value::StringArray(arr) => arr
            .data()
            .iter()
            .map(|text| text.as_str().map(str::to_owned))
            .collect(),
        Value::Cell(cell) => {
            let mut lines = Vec::new();
            for row in 0..cell.rows {
                for col in 0..cell.cols {
                    let value = &cell.data()[row * cell.cols + col];
                    let Some(line) = value_as_string(value)? else {
                        return Ok(None);
                    };
                    lines.push(line);
                }
            }
            Some(lines)
        }
        _ => None,
    })
}

pub fn value_as_text_string(
    value: &Value,
) -> Result<Option<String>, runmat_value::Utf16DecodeError> {
    Ok(value_as_text_lines(value)?.map(|lines| lines.join("\n")))
}

pub fn current_axes_target() -> (FigureHandle, usize) {
    let state = current_axes_state();
    (state.handle, state.active_index)
}

pub fn map_figure_error(builtin: &'static str, err: FigureError) -> crate::RuntimeError {
    let message = format!("{builtin}: {err}");
    plotting_error_with_source(builtin, message, err)
}

pub fn annotation_error(
    builtin: &'static str,
    descriptor: &'static BuiltinErrorDescriptor,
    source: crate::RuntimeError,
) -> crate::RuntimeError {
    if source.identifier().is_some() {
        return source;
    }
    let mut builder = crate::build_runtime_error(format!("{builtin}: {}", source.message))
        .with_builtin(builtin)
        .with_source(source);
    if let Some(identifier) = descriptor.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

pub fn parse_text_command(
    builtin: &'static str,
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<TextCommand> {
    if args.is_empty() {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: expected text input"),
        ));
    }
    let (target, rest) = split_annotation_axes(builtin, args)?;
    if rest.is_empty() {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: expected text input"),
        ));
    }

    let text = value_as_text_string(&rest[0]).map_err(|source| crate::builtins::plotting::plotting_error_with_source(builtin,source.to_string(),source))?.ok_or_else(|| {
        plotting_error(
            builtin,
            format!(
                "{builtin}: expected text as char array, string, string array, or cell array of strings"
            ),
        )
    })?;
    let style = parse_text_style_pairs(builtin, rest.range(1..)?)?;
    Ok(TextCommand {
        subtitle: None,
        target,
        text,
        style,
    })
}

pub fn parse_numeric_text_command(
    builtin: &'static str,
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<TextCommand> {
    if args.is_empty() {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: expected text input"),
        ));
    }
    let numeric_text_form = args.len() % 2 == 1
        && args
            .first()
            .is_some_and(|value| format_numeric_text(value).is_some());
    let (target, rest) = if numeric_text_form
        || (args.len() == 1 && !matches!(args.first(), Some(Value::HandleObject(_))))
    {
        (AnnotationAxes::Legacy(None), args)
    } else {
        split_annotation_axes(builtin, args)?
    };
    if rest.is_empty() {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: expected text input"),
        ));
    }
    let text = value_as_text_string(&rest[0]).map_err(|source| crate::builtins::plotting::plotting_error_with_source(builtin,source.to_string(),source))?
        .or_else(|| format_numeric_text(&rest[0]))
        .ok_or_else(|| {
            plotting_error(
                builtin,
                format!(
                    "{builtin}: expected text as char array, string, string array, cell array of strings, or numeric scalar"
                ),
            )
        })?;
    let subtitle = if builtin == "title" && rest.len() % 2 == 0 {
        Some(
            value_as_text_string(&rest[1])
                .map_err(|e| plotting_error_with_source(builtin, e.to_string(), e))?
                .ok_or_else(|| plotting_error(builtin, "title: expected subtitle text"))?,
        )
    } else {
        None
    };
    let start = if subtitle.is_some() { 2 } else { 1 };
    let style = parse_text_style_pairs(builtin, rest.range(start..)?)?;
    Ok(TextCommand {
        subtitle,
        target,
        text,
        style,
    })
}

fn split_annotation_axes<'a>(
    builtin: &'static str,
    args: crate::call::FunctionArgumentView<'a>,
) -> BuiltinResult<(AnnotationAxes, crate::call::FunctionArgumentView<'a>)> {
    if let Some(first @ Value::HandleObject(_)) = args.first() {
        let runtime = crate::context::legacy::active();
        if let Some(target) = prepare_graphics_target(runtime.as_ref(), builtin, first)? {
            return Ok((
                AnnotationAxes::Selected(target.into_axes(builtin)?),
                args.range(1..)?,
            ));
        }
    }
    let DeferredAxesArguments { target, rest } = split_axes_target_deferred(builtin, args)?;
    Ok((AnnotationAxes::Legacy(target), rest))
}

/// Format a numeric annotation scalar without routing native integers through binary64.
pub fn format_numeric_text(value: &Value) -> Option<String> {
    match value {
        Value::Int(value) => Some(value.decimal_string()),
        Value::Num(value) if value.is_finite() => Some(format!("{value}")),
        Value::Tensor(tensor) if tensor.len() == 1 => {
            format_numeric_scalar(tensor.numeric_value_at(0)?)
        }
        _ => None,
    }
}

fn format_numeric_scalar(value: NumericScalar) -> Option<String> {
    match value {
        NumericScalar::F64(value) if value.is_finite() => Some(format!("{value}")),
        NumericScalar::F32(value) if value.is_finite() => Some(format!("{value}")),
        NumericScalar::I8(value) => Some(value.to_string()),
        NumericScalar::I16(value) => Some(value.to_string()),
        NumericScalar::I32(value) => Some(value.to_string()),
        NumericScalar::I64(value) => Some(value.to_string()),
        NumericScalar::U8(value) => Some(value.to_string()),
        NumericScalar::U16(value) => Some(value.to_string()),
        NumericScalar::U32(value) => Some(value.to_string()),
        NumericScalar::U64(value) => Some(value.to_string()),
        _ => None,
    }
}

pub fn parse_legend_command(
    builtin: &'static str,
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<LegendCommand> {
    let (target, rest) = split_axes_target(builtin, args)?;
    let (rest, style) = split_legend_style_pairs(builtin, rest)?;

    if rest.is_empty() {
        return Ok(LegendCommand {
            target,
            edit: LegendEdit::Upsert,
            labels: None,
            subset: None,
            style,
        });
    }

    if rest.len() == 1 {
        if let Some(mode) = value_as_string(&rest[0]).map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                builtin,
                source.to_string(),
                source,
            )
        })? {
            let mode = mode.trim().to_ascii_lowercase();
            match mode.as_str() {
                "on" | "show" => {
                    return Ok(LegendCommand {
                        target,
                        edit: LegendEdit::Show,
                        labels: None,
                        subset: None,
                        style,
                    });
                }
                "off" | "hide" => {
                    return Ok(LegendCommand {
                        target,
                        edit: if mode == "off" {
                            LegendEdit::Remove
                        } else {
                            LegendEdit::Hide
                        },
                        labels: None,
                        subset: None,
                        style,
                    });
                }
                "boxon" => {
                    let mut style = style;
                    style.box_visible = Some(true);
                    return Ok(LegendCommand {
                        target,
                        edit: LegendEdit::Upsert,
                        labels: None,
                        subset: None,
                        style,
                    });
                }
                "boxoff" => {
                    let mut style = style;
                    style.box_visible = Some(false);
                    return Ok(LegendCommand {
                        target,
                        edit: LegendEdit::Upsert,
                        labels: None,
                        subset: None,
                        style,
                    });
                }
                _ => {}
            }
        }
    }

    // legend(subset, labels): the first operand lists the objects to name.
    let (target, subset, rest) = match legend_subset(builtin, &rest[0])? {
        Some((axes, plots)) if rest.len() > 1 => {
            let (_, labels) = rest.split_first().expect("subset precedes labels");
            (axes, Some(plots), labels)
        }
        _ => (target, None, rest),
    };
    let labels = collect_label_strings(builtin, rest)?;
    if labels.is_empty() {
        return Err(plotting_error(builtin, "legend: labels cannot be empty"));
    }
    Ok(LegendCommand {
        target,
        edit: LegendEdit::Upsert,
        labels: Some(labels),
        subset,
        style,
    })
}

/// Target axes and figure plot indices of a `legend(subset, labels)` call.
type LegendSubset = ((FigureHandle, usize), Vec<usize>);

/// The plot objects of a `legend(subset, labels)` call, in the order given,
/// with the axes they belong to. `None` when the operand is not a vector of
/// plot object handles.
fn legend_subset(builtin: &'static str, value: &Value) -> BuiltinResult<Option<LegendSubset>> {
    let handles: Vec<Value> = match value {
        Value::Num(_) | Value::HandleObject(_) => vec![value.clone()],
        Value::Tensor(tensor) if tensor.integer_storage().is_none() => {
            let values = crate::builtins::common::tensor::tensor_values_f64(tensor);
            if values.is_empty() {
                return Ok(None);
            }
            values.into_iter().map(Value::Num).collect()
        }
        _ => return Ok(None),
    };
    let mut axes = None;
    let mut plots = Vec::with_capacity(handles.len());
    for (position, handle) in handles.iter().enumerate() {
        let resolved =
            match crate::builtins::plotting::properties::resolve_plot_handle(handle, builtin) {
                Ok(crate::builtins::plotting::properties::PlotHandle::PlotChild(_, state)) => {
                    state.plot_index().map(|index| (state.figure_axes(), index))
                }
                _ => None,
            };
        let Some((owner, index)) = resolved else {
            if position == 0 {
                return Ok(None);
            }
            return Err(plotting_error(
                builtin,
                "legend: subset must list plot objects of one axes",
            ));
        };
        if axes.is_some_and(|axes| axes != owner) {
            return Err(plotting_error(
                builtin,
                "legend: subset must list plot objects of one axes",
            ));
        }
        axes = Some(owner);
        plots.push(index);
    }
    Ok(axes.map(|axes| (axes, plots)))
}

pub(crate) fn split_axes_target<'a>(
    builtin: &'static str,
    args: crate::call::FunctionArgumentView<'a>,
) -> BuiltinResult<((FigureHandle, usize), crate::call::FunctionArgumentView<'a>)> {
    let DeferredAxesArguments { target, rest } = split_axes_target_deferred(builtin, args)?;
    Ok((target.unwrap_or_else(current_axes_target), rest))
}

/// Resolve an explicit axes handle without creating the implicit current axes.
/// Callers with potentially pending preparation can publish the implicit scene
/// only after their input and cancellation checks have completed.
pub(crate) struct DeferredAxesArguments<'a> {
    pub(crate) target: Option<(FigureHandle, usize)>,
    pub(crate) rest: crate::call::FunctionArgumentView<'a>,
}

pub(crate) fn split_axes_target_deferred<'a>(
    builtin: &'static str,
    args: crate::call::FunctionArgumentView<'a>,
) -> BuiltinResult<DeferredAxesArguments<'a>> {
    if let Some(first) = args.first() {
        if let Some(target) = try_parse_axes_target(builtin, first) {
            if axes_handle_exists(target.0, target.1) {
                return Ok(DeferredAxesArguments {
                    target: Some(target),
                    rest: args.range(1..)?,
                });
            }
            return Err(plotting_error(
                builtin,
                format!("{builtin}: invalid axes handle"),
            ));
        }
        if numeric_handle_scalar(first).is_some_and(is_axes_handle_alias_number) {
            // An unissued or retired alias remains an explicit axes argument.
            // Do not reinterpret it as annotation text or a legend label.
            return Err(plotting_error(
                builtin,
                format!("{builtin}: invalid axes handle"),
            ));
        }
    }
    Ok(DeferredAxesArguments {
        target: None,
        rest: args,
    })
}

fn try_parse_axes_target(builtin: &'static str, value: &Value) -> Option<(FigureHandle, usize)> {
    if let Some(scalar) = numeric_handle_scalar(value) {
        return decode_axes_handle(scalar).ok();
    }
    // App axes (`uiaxes`) arrive as live graphics receivers.
    match prepare_graphics_target(None, builtin, value)
        .ok()??
        .handle()
    {
        crate::builtins::plotting::properties::PlotHandle::Axes(handle, index) => {
            Some((*handle, *index))
        }
        _ => None,
    }
}

#[cfg(test)]
pub(crate) fn retired_axes_alias_for_test() -> f64 {
    use crate::builtins::plotting::state::{close_figure, new_figure_handle, publish_axes_handle};
    let figure = new_figure_handle();
    let axes = current_axes_state();
    assert_eq!(axes.handle, figure);
    let alias = publish_axes_handle(axes.handle, axes.active_index).expect("live axes alias");
    close_figure(Some(figure)).expect("retire original axes with its Figure");
    assert!(is_axes_handle_alias_number(alias) && decode_axes_handle(alias).is_err());
    alias
}

fn collect_label_strings(
    builtin: &'static str,
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<Vec<String>> {
    let mut labels = Vec::new();
    for arg in args {
        match arg {
            Value::StringArray(arr) => labels.extend(
                arr.data()
                    .iter()
                    .map(|text| {
                        text.as_str().map(str::to_owned).ok_or_else(|| {
                            plotting_error(builtin, "legend: labels must be strings or char arrays")
                        })
                    })
                    .collect::<BuiltinResult<Vec<_>>>()?,
            ),
            Value::Cell(cell) => {
                for row in 0..cell.rows {
                    for col in 0..cell.cols {
                        let value = &cell.data()[row * cell.cols + col];
                        labels.push(
                            value_as_text_string(value)
                                .map_err(|source| {
                                    crate::builtins::plotting::plotting_error_with_source(
                                        builtin,
                                        source.to_string(),
                                        source,
                                    )
                                })?
                                .ok_or_else(|| {
                                    plotting_error(
                                        builtin,
                                        "legend: labels must be strings or char arrays",
                                    )
                                })?,
                        );
                    }
                }
            }
            _ => labels.push(
                value_as_text_string(arg)
                    .map_err(|source| {
                        crate::builtins::plotting::plotting_error_with_source(
                            builtin,
                            source.to_string(),
                            source,
                        )
                    })?
                    .ok_or_else(|| {
                        plotting_error(builtin, "legend: labels must be strings or char arrays")
                    })?,
            ),
        }
    }
    Ok(labels)
}

#[cfg(test)]
pub fn vec4_eq(a: Option<glam::Vec4>, b: glam::Vec4) -> bool {
    a.map(|v| (v - b).abs().max_element() < 1e-6)
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::{IntegerStorage, Tensor};

    #[test]
    fn axes_target_parser_reads_typed_integer_storage_exactly() {
        use crate::builtins::plotting::subplot::subplot_builtin;
        use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
        let _guard = lock_plot_registry();
        ensure_plot_test_env();
        crate::builtins::plotting::reset_plot_state();
        let encoded = subplot_builtin(Value::Num(1.0), Value::Num(3.0), Value::Num(3.0)).unwrap();
        // Grid position is not the registry index. Keep the selected target
        // and switch to a different live Axes before resolving its alias.
        let target = current_axes_target();
        let other = subplot_builtin(Value::Num(1.0), Value::Num(3.0), Value::Num(1.0)).unwrap();
        let current = current_axes_target();
        assert_eq!(target.0, current.0);
        assert_ne!(target.1, current.1);
        assert_ne!(encoded, other);
        assert!(encoded > f64::from(u32::MAX) && is_axes_handle_alias_number(encoded));
        let tensor =
            Tensor::new_integer(IntegerStorage::U64(vec![encoded as u64]), vec![1, 1]).unwrap();

        assert_eq!(
            try_parse_axes_target("legend", &Value::Tensor(tensor)),
            Some(target)
        );
    }
}
