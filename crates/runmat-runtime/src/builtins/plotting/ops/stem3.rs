//! Three-dimensional stem charts with one handle per input grid.
use crate::builtins::table::{
    is_tabular_object, parse_variable_selector_for_object, table_variable_names_from_object,
    table_variables, timetable_row_times,
};
use crate::call::FunctionArgumentView;
use crate::{BuiltinResult, RuntimeError};
use runmat_macros::runtime_builtin;
use runmat_plot::plots::StemPlot;
use runmat_value::{ObjectInstance, Tensor, Value};

use super::common::{gather_tensor_from_gpu_async, numeric_plot_data_triplet};
use super::coordinate_admission::CoordinateWork;
use super::op_common::axes_target::{prepare_axes_call, PreparedAxesTarget};
use super::patch::numeric_tensor_for_plot;
use super::state::{PlotRenderOptions, PreparedPlotTarget};
use super::style::{
    looks_like_option_name, marker_metadata_from_appearance, parse_line_style_args, value_as_f64,
    value_as_string, LineStyleParseOptions, ParsedLineStyle,
};

const NAME: &str = "stem3";

fn invalid(reason: impl AsRef<str>) -> RuntimeError {
    crate::runtime_error::semantic_error(
        "RunMat:stem3:InvalidArgument",
        format!("stem3: {}", reason.as_ref()),
    )
}

#[runtime_builtin(
    name = "stem3",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::stem3"
)]
pub async fn stem3_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<f64> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::STEM3_DESCRIPTOR,
        &runmat_builtins::COORDINATE_ERROR_TOO_MANY_OUTPUTS,
        NAME,
    )?;
    let runtime = runtime.as_ref();
    let work = CoordinateWork::admit(runtime, NAME)?;
    // A single height or a height followed by styling can coincide with a
    // numeric axes alias. Only resolve an explicit target before more data.
    let (axes, data) = if !matches!(args.first(), Some(Value::HandleObject(_)))
        && matches!(
            args.get(1),
            None | Some(Value::String(_) | Value::CharArray(_))
        ) {
        (PreparedAxesTarget::current(runtime), args.view())
    } else {
        prepare_axes_call(runtime, NAME, args.view())?
    };
    let mut labels = None;
    let (x, y, z, used) = match data.first() {
        None => {
            return Err(invalid(
                "expected Z, X,Y,Z or a table with three variable selectors",
            ))
        }
        Some(Value::Object(table)) if is_tabular_object(table) => {
            let (names, [a, b, c]) = columns(table, data)?;
            labels = Some(names);
            (
                coordinate(&a).await?,
                coordinate(&b).await?,
                coordinate(&c).await?,
                4,
            )
        }
        Some(height)
            if matches!(
                data.get(1),
                None | Some(Value::String(_) | Value::CharArray(_))
            ) =>
        {
            let z = coordinate(height).await?;
            let rows = match z.shape() {
                [r, _] => *r,
                _ => 1,
            };
            let axis = |horizontal: bool| {
                Tensor::new(
                    (0..z.len())
                        .map(|i| {
                            let idx = if horizontal { i / rows } else { i % rows };
                            (idx + 1) as f64
                        })
                        .collect(),
                    z.shape().to_vec(),
                )
                .map_err(invalid)
            };
            (axis(true)?, axis(false)?, z, 1)
        }
        Some(_) if data.len() >= 3 => (
            coordinate(&data[0]).await?,
            coordinate(&data[1]).await?,
            coordinate(&data[2]).await?,
            3,
        ),
        _ => return Err(invalid("supply Z alone or X, Y and Z together")),
    };
    let (mut parsed, base) = style(data.range(used..)?)?;
    let (x, y, z) = numeric_plot_data_triplet(x, y, z, NAME)?;
    let mut plot = StemPlot::new_with_source(x, y)
        .and_then(|plot| plot.with_heights(z))
        .map_err(invalid)?;
    work.check()?;
    let error = |err| super::properties::map_figure_error(NAME, err);
    let explicit = axes.is_explicit();
    let target = PreparedPlotTarget::prepare(axes.resolve(NAME)?, explicit).map_err(error)?;
    let hold = target.hold_enabled().map_err(error)?;
    let (line, color) = target
        .series_style(0, hold, !parsed.line_style_explicit, !parsed.color_explicit)
        .map_err(error)?;
    let appearance = &mut parsed.appearance;
    if let Some(line) = line {
        appearance.line_style = line;
    }
    if let Some(color) = color {
        appearance.color = color;
    }
    plot = plot
        .with_style(
            appearance.color,
            appearance.line_width,
            appearance.line_style,
            base,
        )
        .with_baseline_style(appearance.color, false);
    plot.set_marker(marker_metadata_from_appearance(appearance));
    plot.set_visible(appearance.visible.unwrap_or(true));
    plot.label = parsed.label;
    work.check()?;
    let mut created = None;
    let opts = PlotRenderOptions {
        axis_equal: Some(false),
        ..Default::default()
    };
    let result = target.render(runtime, NAME, opts, |figure, ax| {
        let index = figure.add_stem_plot_on_axes(plot, ax);
        if let Some([a, b, c]) = labels {
            figure.set_axes_xlabel(ax, a);
            figure.set_axes_ylabel(ax, b);
            figure.set_axes_zlabel(ax, c);
        }
        created = Some((ax, index));
        Ok(())
    });
    if let Err(err) = result {
        if created.is_none() || !super::state::presentation_unavailable(&err) {
            return Err(err);
        }
    }
    let (ax, index) = created.ok_or_else(|| invalid("unable to create chart"))?;
    work.finish(target.register_stem(ax, index).map_err(error))
}

fn columns(
    table: &ObjectInstance,
    data: FunctionArgumentView<'_>,
) -> BuiltinResult<([String; 3], [Value; 3])> {
    if data.len() < 4 {
        return Err(invalid("expected three table variable selectors"));
    }
    let names = table_variable_names_from_object(table)?;
    let variables = table_variables(table)?;
    let select = |key: &Value| -> BuiltinResult<(String, Value)> {
        if let Some(name) = value_as_string(key).map_err(|e| invalid(e.to_string()))? {
            if name == "Time" && !names.contains(&name) {
                if let Some(times) = timetable_row_times(table)? {
                    return Ok((name, times));
                }
            }
        }
        let mut selected = parse_variable_selector_for_object(Some(key), table, &names)?;
        if selected.len() != 1 {
            return Err(invalid("each selector must identify one variable"));
        }
        let name = selected.remove(0);
        let value = variables
            .fields
            .get(&name)
            .ok_or_else(|| invalid("table variable is missing"))?;
        Ok((name, value.clone()))
    };
    let (x, a) = select(&data[1])?;
    let (y, b) = select(&data[2])?;
    let (z, c) = select(&data[3])?;
    Ok(([x, y, z], [a, b, c]))
}

async fn coordinate(value: &Value) -> BuiltinResult<Tensor> {
    let tensor = match value {
        Value::GpuTensor(handle) => gather_tensor_from_gpu_async(handle.clone(), NAME).await?,
        Value::Bool(_) | Value::LogicalArray(_) | Value::Object(_) => {
            super::stackedplot::numeric_tensor_from_value(value, NAME)?
        }
        _ => numeric_tensor_for_plot(value.clone(), NAME)?,
    };
    if tensor.is_empty() || tensor.shape().len() > 2 {
        return Err(invalid("expected a nonempty vector or matrix"));
    }
    Ok(tensor)
}

fn style(options: FunctionArgumentView<'_>) -> BuiltinResult<(ParsedLineStyle, f64)> {
    // Seed circle defaults before applying a LineSpec and property overrides.
    let mut line = vec![
        Value::String("Marker".into()),
        Value::String("o".into()),
        Value::String("MarkerFaceColor".into()),
        Value::String("none".into()),
    ];
    let mut base = 0.;
    let mut i = 0;
    while i < options.len() {
        let key = value_as_string(&options[i])
            .map_err(|e| invalid(e.to_string()))?
            .ok_or_else(|| invalid("expected a line specification or property name"))?;
        if key.eq_ignore_ascii_case("filled") {
            line.push(Value::String("MarkerFaceColor".into()));
            line.push(Value::String("auto".into()));
            i += 1;
        } else if key.eq_ignore_ascii_case("basevalue") {
            let v = options
                .get(i + 1)
                .ok_or_else(|| invalid("missing BaseValue"))?;
            if matches!(v,Value::Tensor(t) if t.len()!=1) {
                return Err(invalid("BaseValue must be scalar"));
            }
            base = value_as_f64(v)
                .filter(|b| b.is_finite())
                .ok_or_else(|| invalid("BaseValue must be finite"))?;
            i += 2;
        } else {
            line.push(options[i].clone());
            i += 1;
            if looks_like_option_name(&key) {
                line.push(
                    options
                        .get(i)
                        .ok_or_else(|| invalid("missing property value"))?
                        .clone(),
                );
                i += 1;
            }
        }
    }
    Ok((
        parse_line_style_args(&line, &LineStyleParseOptions::generic(NAME))?,
        base,
    ))
}
