//! Cartesian arrows are individual lines. Polar compass plots keep one data source per set.
use super::{
    coordinate_admission::CoordinateWork,
    op_common::{
        apply_axes_target,
        polar::{complex_tensor_columns, tensor_columns, tensor_is_vector},
        split_leading_axes_arguments,
    },
    plot::build_line_plot_for_builtin,
    plotting_error, state,
    style::{
        parse_color_value, parse_line_style_arguments, parse_line_style_name, value_as_bool,
        value_as_f64, value_as_string, LineStyleParseOptions,
    },
};
use crate::builtins::table::{
    is_tabular_object, parse_variable_selector_for_object, table_variable_names_from_object,
    table_variables,
};
use crate::{
    call::{BuiltinArguments, FunctionArgumentView},
    context::RuntimeContext,
    BuiltinResult,
};
use runmat_builtins::{
    ArrowPlot, BuiltinCatalogEntry, COMPASSPLOT_CATALOG_ENTRY, COMPASS_CATALOG_ENTRY,
    FEATHER_CATALOG_ENTRY,
};
use runmat_macros::runtime_builtin;
use runmat_plot::plots::{line::CompassCoordinates, AxesKind, LinePlot};
use runmat_value::{ObjectInstance, Tensor, Value};
use std::sync::Arc;

#[runtime_builtin(
    name = "compass",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::arrows"
)]
pub fn compass_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    draw(runtime, args, &COMPASS_CATALOG_ENTRY)
}
#[runtime_builtin(
    name = "feather",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::arrows"
)]
pub fn feather_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    draw(runtime, args, &FEATHER_CATALOG_ENTRY)
}
#[runtime_builtin(
    name = "compassplot",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::arrows"
)]
pub fn compassplot_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    draw(runtime, args, &COMPASSPLOT_CATALOG_ENTRY)
}

fn real(v: &Value, name: &'static str) -> BuiltinResult<Tensor> {
    match v {
        Value::Tensor(t) if t.shape().len() <= 2 && !t.is_empty() => Ok(t.clone()),
        Value::Num(_) | Value::Int(_) => Tensor::try_from(v).map_err(|e| plotting_error(name, e)),
        _ => Err(plotting_error(
            name,
            "expected a nonempty real scalar, vector or matrix",
        )),
    }
}

fn complex(v: &Value, name: &'static str) -> BuiltinResult<Vec<Vec<(f64, f64)>>> {
    match v {
        Value::Complex(re, im) => Ok(vec![vec![(*re, *im)]]),
        Value::ComplexTensor(t) if t.shape().len() <= 2 && !t.shape().contains(&0) => {
            Ok(complex_tensor_columns(t))
        }
        _ => Ok(tensor_columns(&real(v, name)?)
            .into_iter()
            .map(|column| column.into_iter().map(|x| (x, 0.)).collect())
            .collect()),
    }
}
fn series(theta: Vec<f64>, radius: Vec<f64>) -> CompassCoordinates {
    CompassCoordinates {
        theta,
        radius,
        series: 1,
        theta_variable: None,
        radius_variable: None,
    }
}
fn polar_pair(t: &Tensor, r: &Tensor) -> BuiltinResult<Vec<CompassCoordinates>> {
    let bad = || plotting_error("compassplot", "incompatible angle and radius dimensions");
    match (tensor_is_vector(t), tensor_is_vector(r)) {
        (true, true) if t.len() == r.len() => {
            Ok(vec![series(t.materialize_f64(), r.materialize_f64())])
        }
        (false, false) if t.shape() == r.shape() => Ok(tensor_columns(t)
            .into_iter()
            .zip(tensor_columns(r))
            .map(|(a, b)| series(a, b))
            .collect()),
        (true, false) | (false, true) => {
            let (v, m) = if tensor_is_vector(t) { (t, r) } else { (r, t) };
            let rows = ArrowPlot::Polar
                .series_by_rows(m.shape(), v.len())
                .map_err(|_| bad())?;
            let groups = if rows {
                let values = m.materialize_f64();
                (0..m.shape()[0])
                    .map(|i| {
                        values
                            .iter()
                            .skip(i)
                            .step_by(m.shape()[0])
                            .copied()
                            .collect()
                    })
                    .collect()
            } else {
                tensor_columns(m)
            };
            let shared = v.materialize_f64();
            Ok(groups
                .into_iter()
                .map(|g| {
                    if tensor_is_vector(t) {
                        series(shared.clone(), g)
                    } else {
                        series(g, shared.clone())
                    }
                })
                .collect())
        }
        _ => Err(bad()),
    }
}
fn table_data(
    o: &ObjectInstance,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<Vec<CompassCoordinates>> {
    let name = "compassplot";
    let bad = || plotting_error(name, "expected matching table angle and radius variables");
    if args.len() < 3 {
        return Err(bad());
    }
    let names = table_variable_names_from_object(o)?;
    let vars = table_variables(o)?;
    let a = parse_variable_selector_for_object(args.get(1), o, &names)?;
    let b = parse_variable_selector_for_object(args.get(2), o, &names)?;
    if a.is_empty() || b.is_empty() || (a.len() != 1 && b.len() != 1 && a.len() != b.len()) {
        return Err(bad());
    }
    let mut sets = Vec::new();
    for i in 0..a.len().max(b.len()) {
        let (ta, rb) = (&a[i % a.len()], &b[i % b.len()]);
        let t = real(vars.fields.get(ta).ok_or_else(bad)?, name)?;
        let r = real(vars.fields.get(rb).ok_or_else(bad)?, name)?;
        for mut set in polar_pair(&t, &r)? {
            set.theta_variable = Some(ta.clone());
            set.radius_variable = Some(rb.clone());
            sets.push(set);
        }
    }
    Ok(sets)
}

fn arrow(x: &mut Vec<f64>, y: &mut Vec<f64>, start: f64, u: f64, v: f64) {
    let tip = start + u;
    x.extend([
        start,
        tip,
        tip - 0.15 * u + 0.075 * v,
        tip,
        tip - 0.15 * u - 0.075 * v,
    ]);
    y.extend([0., v, 0.85 * v + 0.075 * u, v, 0.85 * v - 0.075 * u]);
}
fn vertices(set: &CompassCoordinates) -> (Vec<f64>, Vec<f64>) {
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for (&t, &r) in set.theta.iter().zip(&set.radius) {
        if !x.is_empty() {
            x.push(f64::NAN);
            y.push(f64::NAN)
        }
        arrow(&mut x, &mut y, 0., r * t.cos(), r * t.sin());
    }
    (x, y)
}

fn data_or_style(args: FunctionArgumentView<'_>) -> bool {
    matches!(
        args.get(1),
        Some(Value::Num(_) | Value::Int(_) | Value::Tensor(_))
    )
}
fn lines(
    name: &'static str,
    kind: ArrowPlot,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<(Vec<LinePlot>, f64)> {
    let (uv, start) = if data_or_style(args) {
        let u = real(&args[0], name)?;
        let v = real(&args[1], name)?;
        if u.shape() != v.shape()
            && !(tensor_is_vector(&u) && tensor_is_vector(&v) && u.len() == v.len())
        {
            return Err(plotting_error(
                name,
                "arrow component dimensions must agree",
            ));
        }
        (
            u.materialize_f64()
                .into_iter()
                .zip(v.materialize_f64())
                .collect::<Vec<_>>(),
            2,
        )
    } else {
        (complex(&args[0], name)?.into_iter().flatten().collect(), 1)
    };
    let tail = args.range(start..)?;
    if kind == ArrowPlot::Compass && tail.len() > 1 {
        return Err(plotting_error(name, "expected a single line specification"));
    }
    let style = parse_line_style_arguments(tail, &LineStyleParseOptions::generic(name))?;
    let baseline = kind == ArrowPlot::Feather;
    let mut plots = Vec::new();
    let mut max = 0f64;
    for (i, (u, v)) in uv.into_iter().enumerate() {
        let (mut x, mut y) = (Vec::new(), Vec::new());
        arrow(
            &mut x,
            &mut y,
            if baseline { (i + 1) as f64 } else { 0. },
            u,
            v,
        );
        if u.is_finite() && v.is_finite() {
            max = max.max(u.hypot(v))
        }
        let mut line = build_line_plot_for_builtin(name, x, y, "", &style.appearance)?;
        line.label = style.label.clone();
        plots.push(line)
    }
    if baseline {
        let mut base = LinePlot::new(vec![0., (plots.len() + 1) as f64], vec![0., 0.])
            .map_err(|e| plotting_error(name, e))?;
        base.set_color(glam::Vec4::new(0., 0., 0., 1.));
        plots.push(base)
    }
    Ok((plots, max))
}
fn polar(
    args: FunctionArgumentView<'_>,
    target: super::op_common::AxesTarget,
) -> BuiltinResult<(Vec<LinePlot>, f64)> {
    let name = "compassplot";
    let (sets, start) = match &args[0] {
        Value::Object(o) if is_tabular_object(o) => (table_data(o, args)?, 3),
        _ if data_or_style(args) => (
            polar_pair(&real(&args[0], name)?, &real(&args[1], name)?)?,
            2,
        ),
        value => (
            complex(value, name)?
                .into_iter()
                .map(|col| {
                    let (theta, radius) = col
                        .into_iter()
                        .map(|(a, b)| (b.atan2(a), a.hypot(b)))
                        .unzip();
                    series(theta, radius)
                })
                .collect(),
            1,
        ),
    };
    let tail = args.range(start..)?;
    if !tail.len().is_multiple_of(2) {
        return Err(plotting_error(name, "expected property pairs"));
    }
    let pairs = tail
        .chunks_exact(2)
        .map(|p| {
            let key = value_as_string(&p[0])
                .ok()
                .flatten()
                .ok_or_else(|| plotting_error(name, "expected a property name"))?;
            Ok((key.to_ascii_lowercase(), p.get(1).expect("property pair")))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let (fig, axes) = target.unwrap_or_else(|| {
        let a = state::current_axes_state();
        (a.handle, a.active_index)
    });
    let mut plots = Vec::new();
    let mut max = 0f64;
    for (i, mut set) in sets.into_iter().enumerate() {
        set.series = i + 1;
        let (x, y) = vertices(&set);
        let mut line = LinePlot::new(x, y).map_err(|e| plotting_error(name, e))?;
        line.set_color(state::line_color_for_target_axes_series_index(fig, axes, i));
        line.compass = Some(Arc::new(set));
        update(&mut line, &pairs, name)?;
        for r in &line.compass.as_ref().expect("compass coordinates").radius {
            if r.is_finite() {
                max = max.max(r.abs())
            }
        }
        plots.push(line)
    }
    Ok((plots, max))
}

pub(super) fn update(
    line: &mut LinePlot,
    pairs: &[(String, &Value)],
    name: &'static str,
) -> BuiltinResult<()> {
    let opts = LineStyleParseOptions::generic(name);
    let mut changed = false;
    for (key, v) in pairs {
        let bad = || {
            plotting_error(
                name,
                format!("invalid compass plot property or value for {key}"),
            )
        };
        let text = || value_as_string(v).ok().flatten().ok_or_else(bad);
        match key.as_str() {
            "color" => line.set_color(parse_color_value(&opts, v)?),
            "linewidth" => {
                if matches!(v,Value::Tensor(t) if t.len()!=1) {
                    return Err(bad());
                }
                let w = value_as_f64(v).ok_or_else(bad)? as f32;
                if !w.is_finite() || w <= 0. {
                    return Err(bad());
                }
                line.set_line_width(w);
            }
            "linestyle" => line.set_line_style(parse_line_style_name(&opts, &text()?)?),
            "displayname" => line.label = Some(text()?),
            "visible" => line.set_visible(value_as_bool(v).ok_or_else(bad)?),
            "thetadata" | "rdata" => {
                let values = real(v, name)?;
                if !tensor_is_vector(&values) {
                    return Err(bad());
                }
                let data = Arc::make_mut(line.compass.as_mut().ok_or_else(bad)?);
                if key == "thetadata" {
                    data.theta = values.materialize_f64();
                    data.theta_variable = None
                } else {
                    data.radius = values.materialize_f64();
                    data.radius_variable = None
                }
                changed = true;
            }
            _ => return Err(bad()),
        }
    }
    if changed {
        let data = line.compass.as_ref().expect("compass coordinates");
        if data.theta.len() != data.radius.len() {
            return Err(plotting_error(name, "angle and radius lengths must agree"));
        }
        let (x, y) = vertices(data);
        line.update_data(x, y)
            .map_err(|e| plotting_error(name, e))?;
    }
    Ok(())
}

fn draw(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
    entry: &'static BuiltinCatalogEntry,
) -> BuiltinResult<Value> {
    let _scope = runtime.as_ref().map(|r| r.enter());
    let name = entry.identity.name;
    let kind = ArrowPlot::from_builtin(name);
    crate::output_count::validate_fixed_outputs(
        entry.descriptor,
        &entry.descriptor.errors[1],
        name,
    )?;
    let work = CoordinateWork::admit(runtime.as_ref(), name)?;
    let (target, args) = split_leading_axes_arguments(args, name)?;
    let data = args.view();
    if data.is_empty() {
        return Err(plotting_error(name, "missing arrow coordinates"));
    }
    let (plots, max) = if kind == ArrowPlot::Polar {
        polar(data, target)
    } else {
        lines(name, kind, data)
    }
    .map_err(|e| super::op_common::annotation_error(name, &entry.descriptor.errors[0], e))?;
    work.check()?;
    apply_axes_target(target, name)?;
    let figure = state::current_figure_handle();
    let mut indices = Vec::new();
    let radial = kind != ArrowPlot::Feather;
    let opts = state::PlotRenderOptions {
        axis_equal: radial.then_some(true),
        grid: radial.then_some(true),
        ..Default::default()
    };
    let result = state::render_active_plot(name, opts, |f, ax| {
        if radial {
            let limit = if max > 0. { max } else { 1. };
            f.set_axes_kind(ax, AxesKind::Polar);
            f.set_axes_axis_equal(ax, true);
            f.set_axes_limits(ax, Some((-limit, limit)), Some((-limit, limit)));
            f.set_axes_labels(ax, "", "");
        }
        for line in plots {
            indices.push((ax, f.add_line_plot_on_axes(line, ax)))
        }
        Ok(())
    });
    if let Err(e) = result {
        if !state::presentation_unavailable(&e) {
            return Err(e);
        }
    }
    let ids: Vec<_> = indices
        .into_iter()
        .map(|(ax, i)| match kind {
            ArrowPlot::Polar => state::register_polar_compass_handle(figure, ax, i),
            _ => state::register_line_handle(figure, ax, i),
        })
        .collect();
    work.finish(
        state::chart_objects(kind.handle(), name, &ids, runtime.as_ref(), true)?
            .ok_or_else(|| plotting_error(name, "missing arrow handles")),
    )
}
