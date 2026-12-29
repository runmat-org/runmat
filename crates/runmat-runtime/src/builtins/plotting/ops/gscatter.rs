//! Marker-only lines for observed combinations of grouping variables.
use std::collections::BTreeMap;

use glam::Vec4;
use runmat_macros::runtime_builtin;
use runmat_plot::{plots::LineStyle, styling::FigureThemeMode};
use runmat_value::{Tensor, Value};

use super::{
    colororder::parse_color_order,
    coordinate_admission::CoordinateWork,
    op_common::axes_target::prepare_axes_call,
    patch::numeric_tensor_for_plot,
    plotting_error,
    properties::map_figure_error,
    state::{self, PlotRenderOptions, PreparedPlotTarget},
    style::{
        color_from_token, marker_kind_from_token, marker_metadata_from_appearance, LineAppearance,
        MarkerAppearance, MarkerColor, MarkerKind,
    },
};
use crate::{
    builtins::{
        array::grouping::grp2idx::grp2idx_builtin,
        common::validation::{
            value_is_empty, value_is_vector, value_text_scalar_or_empty_char_string as text,
        },
        image::color::hsv2rgb::hsv_to_rgb_unit,
    },
    BuiltinResult, RuntimeError,
};

const NAME: &str = "gscatter";

fn invalid(detail: &str) -> RuntimeError {
    plotting_error(NAME, format!("{NAME}: {detail}"))
}

#[derive(Default)]
struct Group {
    label: String,
    x: Vec<f64>,
    y: Vec<f64>,
}

// Use grp2idx for each variable so categorical levels retain declared order,
// numeric levels sort numerically and text levels follow first appearance.
// Group by indices, since separate combinations can have identical labels.
async fn groups(
    g: &Value,
    x: &[f64],
    y: &[f64],
    work: &CoordinateWork<'_>,
) -> BuiltinResult<Vec<Group>> {
    let vars = match g {
        Value::Cell(cell)
            if !cell
                .data()
                .iter()
                .all(|v| matches!(v,Value::CharArray(a) if a.rows<=1)) =>
        {
            if !value_is_vector(g)? {
                return Err(invalid("expected a vector of grouping variables"));
            }
            cell.data()
        }
        _ => std::slice::from_ref(g),
    };
    let mut columns = Vec::new();
    for var in vars {
        work.check()?;
        let host = crate::gather_if_needed_async(var).await?;
        let Value::OutputList(out) = grp2idx_builtin(host).await? else {
            return Err(invalid("expected grouped observations"));
        };
        let [Value::Tensor(ids), Value::Cell(names), _] = out.as_slice() else {
            return Err(invalid("expected group indices and labels"));
        };
        if ids.len() != x.len() {
            return Err(invalid(
                "each grouping variable must have one entry per point",
            ));
        }
        let names = names
            .data()
            .iter()
            .map(|name| text(name).ok_or_else(|| invalid("invalid group label")))
            .collect::<BuiltinResult<Vec<_>>>()?;
        columns.push((ids.materialize_f64(), names));
    }
    let mut grouped = BTreeMap::<Vec<usize>, Group>::new();
    for i in 0..x.len() {
        if i % 4096 == 0 {
            work.check()?;
        }
        if columns.iter().any(|(ids, _)| ids[i].is_nan()) {
            continue;
        }
        let key = columns.iter().map(|(ids, _)| ids[i] as usize - 1).collect();
        let group = grouped.entry(key).or_insert_with_key(|key| Group {
            label: columns
                .iter()
                .zip(key)
                .map(|((_, labels), &k)| labels[k].as_str())
                .collect::<Vec<_>>()
                .join(","),
            ..Default::default()
        });
        group.x.push(x[i]);
        group.y.push(y[i]);
    }
    Ok(grouped.into_values().collect())
}

fn vector(value: &Value) -> BuiltinResult<Tensor> {
    if !value_is_vector(value)? && !value_is_empty(value) {
        return Err(invalid("expected a numeric vector"));
    }
    numeric_tensor_for_plot(value.clone(), NAME)
}

fn colors(input: Option<&Value>, n: usize) -> BuiltinResult<Vec<Vec4>> {
    let colors = match input {
        Some(v @ Value::Tensor(_)) => parse_color_order(v)?,
        Some(v) => text(v)
            .ok_or_else(|| invalid("expected short color names or RGB rows"))?
            .chars()
            .map(|c| color_from_token(c).ok_or_else(|| invalid("invalid color")))
            .collect::<BuiltinResult<_>>()?,
        None if n > 12 => (0..n)
            .map(|i| {
                let (r, g, b) = hsv_to_rgb_unit(i as f64 / n as f64, 1., 1.);
                Vec4::new(r as f32, g as f32, b as f32, 1.)
            })
            .collect(),
        None => parse_color_order(&Value::from("gem12"))?,
    };
    if colors.is_empty() {
        return Err(invalid("expected at least one color"));
    }
    Ok(colors)
}

fn label(value: Option<&Value>, index: usize) -> BuiltinResult<String> {
    if let Some(v) = value {
        return text(v).ok_or_else(|| invalid("expected an axis label"));
    }
    let name = crate::callsite::arg_text(index).unwrap_or_default();
    let mut chars = name.trim().chars();
    Ok(
        if chars.next().is_some_and(char::is_alphabetic)
            && chars.all(|c| c.is_alphanumeric() || c == '_')
        {
            name.trim().to_owned()
        } else {
            String::new()
        },
    )
}

#[runtime_builtin(
    name = "gscatter",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::gscatter"
)]
pub async fn gscatter_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    if matches!(crate::output_count::current_output_count(),Some(n) if n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:plotting:TooManyOutputs",
            "gscatter: expected at most one output".to_string(),
        ));
    }
    let work = CoordinateWork::admit(runtime.as_ref(), NAME)?;
    let (axes, data) = prepare_axes_call(runtime.as_ref(), NAME, args.view())?;
    let explicit = axes.is_explicit();
    let filled = data.len() > 3
        && data
            .last()
            .and_then(text)
            .is_some_and(|t| t.eq_ignore_ascii_case("filled"));
    let data = data.range(..data.len() - usize::from(filled))?;
    if !(3..=9).contains(&data.len()) {
        return Err(invalid(
            "expected x, y, groups and optional marker, legend and label arguments",
        ));
    }
    let x = vector(&data[0])?;
    let y = vector(&data[1])?;
    if x.shape() != y.shape() {
        return Err(invalid("x and y must be vectors of the same size"));
    }
    let option = |i| data.get(i).filter(|v| !value_is_empty(v));
    let legend = match option(6) {
        None => true,
        Some(v) => match text(v).map(|s| s.to_ascii_lowercase()).as_deref() {
            Some("on") => true,
            Some("off") => false,
            _ => return Err(invalid("expected 'on' or 'off' for the legend")),
        },
    };
    let x_label = label(data.get(7), usize::from(explicit))?;
    let y_label = label(data.get(8), usize::from(explicit) + 1)?;
    let symbols = match option(4) {
        None => ".".to_string(),
        Some(v) => text(v)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| invalid("expected marker symbols"))?,
    };
    let markers = symbols
        .chars()
        .map(|c| match c {
            'n' => Ok(None),
            _ => marker_kind_from_token(c)
                .map(Some)
                .ok_or_else(|| invalid("invalid marker symbol")),
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let sizes = match option(5) {
        Some(v) => vector(v)?.materialize_f64(),
        None => vec![(100.0 / (x.len().max(1) as f64).sqrt())
            .clamp(1., 15.)
            .ceil()],
    };
    if sizes.is_empty()
        || sizes
            .iter()
            .any(|&v| !(v as f32).is_finite() || v as f32 <= 0.0)
    {
        return Err(invalid("expected positive finite marker sizes"));
    }
    let groups = groups(&data[2], &x.materialize_f64(), &y.materialize_f64(), &work).await?;
    let colors = colors(option(3), groups.len())?;
    let dark = (option(3).is_none() && groups.len() <= 12)
        .then(|| parse_color_order(&Value::from("glow12")))
        .transpose()?;
    let mut lines = Vec::with_capacity(groups.len());
    for (i, group) in groups.into_iter().enumerate() {
        work.check()?;
        let marker = markers[i % markers.len()].map(|kind| {
            let interior = !matches!(
                kind,
                MarkerKind::Plus | MarkerKind::Star | MarkerKind::Cross | MarkerKind::Point
            );
            MarkerAppearance {
                kind,
                size: Some(sizes[i % sizes.len()] as f32),
                edge_color: MarkerColor::Auto,
                face_color: if kind == MarkerKind::Point || filled && interior {
                    MarkerColor::Auto
                } else {
                    MarkerColor::None
                },
            }
        });
        let style = LineAppearance {
            line_style: LineStyle::None,
            color: colors[i % colors.len()],
            marker,
            ..Default::default()
        };
        let mut line = runmat_plot::plots::LinePlot::new(group.x, group.y)
            .map_err(|e| invalid(&e))?
            .with_label(group.label)
            .with_style(style.color, style.line_width, LineStyle::None);
        line.prepare_host_bounds(|| work.check())?;
        lines.push((line, style));
    }
    let opts = PlotRenderOptions {
        x_label: &x_label,
        y_label: &y_label,
        ..Default::default()
    };
    let target = PreparedPlotTarget::prepare(axes.resolve(NAME)?, explicit)
        .map_err(|e| map_figure_error(NAME, e))?;
    let theme = runmat_plot::styling::export_theme_config();
    let mut created = Vec::with_capacity(lines.len());
    work.check()?;
    let render = target.render(runtime.as_ref(), NAME, opts, |figure, index| {
        work.check_invocation()?;
        let dark = dark.filter(|_| {
            theme.for_figure(figure.theme_mode).base_figure_palette() == FigureThemeMode::Dark
        });
        for (i, (mut line, mut style)) in lines.into_iter().enumerate() {
            if let Some(palette) = &dark {
                style.color = palette[i % palette.len()];
                line.set_color(style.color);
            }
            line.set_marker(marker_metadata_from_appearance(&style));
            created.push((index, figure.add_line_plot_on_axes(line, index)));
        }
        figure.set_axes_legend_enabled(index, legend);
        figure.publish_prepared_axes_geometry(index);
        Ok(())
    });
    if let Err(e) = render {
        if created.is_empty() || !state::presentation_unavailable(&e) {
            return Err(e);
        }
    }
    if created.is_empty() {
        return runmat_value::ObjectArray::empty(runmat_types::standard::GRAPHICS_LINE, vec![0, 1])
            .map(Value::ObjectArray)
            .map_err(|e| invalid(&e));
    }
    let ids = created
        .into_iter()
        .map(|(ax, p)| {
            target
                .register_line(ax, p)
                .map_err(|e| map_figure_error(NAME, e))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    state::chart_objects(
        runmat_types::standard::GRAPHICS_LINE,
        NAME,
        &ids,
        runtime.as_ref(),
        true,
    )?
    .ok_or_else(|| invalid("expected line handles"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::{
        common::test_support::builtin_arguments,
        plotting::tests::{ensure_plot_test_env, lock_plot_registry},
    };
    use runmat_plot::plots::PlotElement;
    use runmat_value::{CellArray, StringArray};

    #[test]
    fn observed_combinations_keep_level_order_and_cycle_styles_independently() {
        let _guard = lock_plot_registry();
        ensure_plot_test_env();
        state::reset_hold_state_for_run();
        let figure = state::import_figure(runmat_plot::plots::Figure::new());
        let ax = Value::Num(state::encode_axes_handle(figure, 0));
        let col = |data: Vec<f64>| {
            let n = data.len();
            Value::Tensor(Tensor::new(data, vec![n, 1]).unwrap())
        };
        let names = Value::StringArray(
            StringArray::new(
                vec!["z".into(), "a".into(), "z".into(), "a".into(), "z".into()],
                vec![5, 1],
            )
            .unwrap(),
        );
        let categories = col(vec![2., 1., 1., f64::NAN, 2.]);
        let grouped = Value::Cell(CellArray::new(vec![names, categories], 1, 2).unwrap());
        let mut args = vec![
            ax,
            col(vec![2., 4., 6., 8., 10.]),
            col(vec![1., 2., 3., 4., 5.]),
            grouped,
            Value::from("rb"),
            Value::from("o+"),
            col(vec![5., 7., 9.]),
            Value::from("on"),
            Value::from("X"),
            Value::from("Y"),
            Value::from("filled"),
        ];
        let run =
            |args| futures::executor::block_on(gscatter_builtin(None, builtin_arguments(args)));
        let result = run(args.clone()).unwrap();
        assert!(matches!(result,Value::ObjectArray(h) if h.shape()==[3,1]));
        args[6] = Value::Num(-1.);
        assert!(run(args).is_err());
        let fig = state::clone_figure(figure).unwrap();
        assert!(fig.legend_is_visible());
        assert_eq!(fig.x_label.as_deref(), Some("X"));
        let lines = fig
            .plots()
            .map(|p| match p {
                PlotElement::Line(line) => line,
                _ => panic!("expected a line"),
            })
            .collect::<Vec<_>>();
        assert_eq!(lines.len(), 3);
        for (i, (label, n)) in [("z,1", 1), ("z,2", 2), ("a,1", 1)].into_iter().enumerate() {
            let line = lines[i];
            assert_eq!(line.label.as_deref(), Some(label));
            assert_eq!(line.len(), n);
            assert_eq!(line.line_style, LineStyle::None);
            assert_eq!(
                line.color,
                color_from_token(if i == 1 { 'b' } else { 'r' }).unwrap()
            );
            let marker = line.marker.as_ref().unwrap();
            assert_eq!(marker.filled, i != 1);
            assert_eq!(marker.size, [5., 7., 9.][i]);
        }
    }
}
