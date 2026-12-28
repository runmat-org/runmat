//! Draw a parent forest with the same node positions as treelayout.
use super::{
    coordinate_admission::CoordinateWork,
    plot::build_line_plot_for_builtin,
    state,
    style::{parse_line_style_args, value_as_string, LineAppearance, LineStyleParseOptions},
};
use crate::{call::BuiltinArguments, context::RuntimeContext, BuiltinResult};
use runmat_builtins::TREEPLOT_CATALOG_ENTRY;
use runmat_macros::runtime_builtin;
use runmat_plot::plots::line::LineStyle;
use runmat_value::Value;

const NAME: &str = "treeplot";
fn invalid(reason: impl AsRef<str>) -> crate::RuntimeError {
    crate::build_runtime_error(format!("treeplot: {}", reason.as_ref()))
        .with_builtin(NAME)
        .with_identifier("RunMat:treeplot:InvalidArgument")
        .build()
}

fn appearance(value: Option<&Value>, nodes: bool) -> BuiltinResult<LineAppearance> {
    let token = match value {
        None => String::new(),
        Some(Value::CharArray(c)) if c.data().is_empty() => String::new(),
        Some(Value::CharArray(c)) if !c.is_text_row() => {
            return Err(invalid("expected a style string"))
        }
        Some(v) => value_as_string(v)
            .ok()
            .flatten()
            .ok_or_else(|| invalid("expected a style string"))?,
    };
    let opts = LineStyleParseOptions::generic(NAME);
    let style = parse_line_style_args(
        &[Value::string(if token.is_empty() {
            if nodes { "ro" } else { "b-" }.to_owned()
        } else {
            token
        })],
        &opts,
    )
    .map_err(|e| invalid(e.message))?;
    let mut line = style.appearance;
    if nodes {
        if style.line_style_explicit && line.line_style != LineStyle::None {
            return Err(invalid("node style accepts a marker and color"));
        }
        if !style.color_explicit {
            line.color = glam::Vec4::new(1., 0., 0., 1.);
        }
        if line.marker.is_none() {
            line.marker = parse_line_style_args(&[Value::String("o".into())], &opts)?
                .appearance
                .marker
        }
        line.line_style = LineStyle::None;
    } else {
        if !style.color_explicit {
            line.color = glam::Vec4::new(0., 0., 1., 1.)
        }
        if !style.line_style_explicit && line.marker.is_some() {
            line.line_style = LineStyle::None;
        }
    }
    Ok(line)
}

#[runtime_builtin(
    name = "treeplot",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::treeplot"
)]
pub fn treeplot_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    let _scope = runtime.as_ref().map(|r| r.enter());
    let desc = TREEPLOT_CATALOG_ENTRY.descriptor;
    crate::output_count::validate_fixed_outputs(desc, &desc.errors[1], NAME)?;
    let work = CoordinateWork::admit(runtime.as_ref(), NAME)?;
    let args = args.view();
    if !desc.accepts_input_count(args.len()) {
        return Err(invalid(
            "expected parent indices and optional node and edge styles",
        ));
    }
    let p = &args[0];
    match p {
        Value::Tensor(t) if matches!(t.shape(), [_] | [1, _] | []) && !t.is_empty() => {}
        Value::Num(_) | Value::Int(_) => {}
        _ => return Err(invalid("expected a nonempty row vector of parent indices")),
    }
    let node_style = appearance(args.get(1), true)?;
    let edge_style = appearance(args.get(2), false)?;
    let (parents, x, y) = crate::builtins::graph::layout_for_plot(p)
        .map_err(|e| invalid(e.message.trim_start_matches("treelayout: ")))?;
    let height = y.iter().fold(0.0f64, |n, v| n.max(-*v));
    let mut ex = Vec::new();
    let mut ey = Vec::new();
    for (i, &parent) in parents.iter().enumerate() {
        if parent != 0 {
            ex.extend_from_slice(&[x[i], x[parent - 1], f64::NAN]);
            ey.extend_from_slice(&[y[i], y[parent - 1], f64::NAN]);
        }
    }
    let mut edges = build_line_plot_for_builtin(NAME, ex, ey, "", &edge_style)?;
    let mut nodes = build_line_plot_for_builtin(NAME, x, y, "", &node_style)?;
    edges.label = None;
    nodes.label = None;
    work.check()?;
    let figure = state::current_figure_handle();
    let mut location = None;
    let result = state::render_active_plot(NAME, state::PlotRenderOptions::default(), |f, axes| {
        let e = f.add_line_plot_on_axes(edges, axes);
        let n = f.add_line_plot_on_axes(nodes, axes);
        f.set_axes_labels(axes, format!("height = {height}"), String::new());
        f.set_axes_ticks(axes, Some(Vec::new()), Some(Vec::new()));
        location = Some((axes, [e, n]));
        Ok(())
    });
    if let Err(e) = result {
        if !state::presentation_unavailable(&e) {
            return Err(e);
        }
    }
    let (axes, indices) = location.ok_or_else(|| invalid("could not attach tree to axes"))?;
    let ids = indices.map(|i| state::register_line_handle(figure, axes, i));
    state::chart_objects(
        runmat_types::standard::GRAPHICS_LINE,
        NAME,
        &ids,
        runtime.as_ref(),
        true,
    )?;
    work.finish(Ok(Value::output_list(vec![])))
}
