//! Normalized figure annotations live above the axes, including after cla.
use super::{
    op_common::axes_target::{prepare_graphics_target, PreparedGraphicsTarget},
    plotting_error,
    properties::PlotHandle,
    state::{self, FigureHandle},
    style::{
        parse_color_value, value_as_bool, value_as_f64, value_as_string, LineStyleParseOptions,
    },
};
use crate::BuiltinResult;
use glam::Vec4;
use runmat_macros::runtime_builtin;
use runmat_plot::plots::figure::FigureAnnotation as Shape;
use runmat_value::{Tensor, Value};
const NAME: &str = "annotation";
fn text(v: &Value) -> Option<String> {
    value_as_string(v).ok().flatten()
}
fn segment(kind: &str) -> bool {
    matches!(kind, "arrow" | "textarrow" | "doublearrow" | "line")
}
fn vector<const N: usize>(value: &Value) -> Option<[f64; N]> {
    let Value::Tensor(t) = value else { return None };
    if t.len() != N || t.shape().len() > 2 || !t.shape().contains(&1) {
        return None;
    }
    let v = t.materialize_f64();
    if v.iter().all(|x| x.is_finite() && (*x as f32).is_finite()) {
        v.as_slice().try_into().ok()
    } else {
        None
    }
}
#[runtime_builtin(
    name = "annotation",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::annotation"
)]
pub fn annotation_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let bad = || {
        plotting_error(
            NAME,
            "expected a shape name, normalized coordinates and complete property pairs",
        )
    };
    if crate::output_count::current_output_count().unwrap_or(0) > 1 {
        return Err(bad());
    }
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), NAME)?;
    let mut i = 0;
    let first = args.first().ok_or_else(bad)?;
    let target = if matches!(first, Value::CharArray(_) | Value::String(_)) {
        None
    } else {
        let prepared = prepare_graphics_target(runtime.as_ref(), NAME, first)?.ok_or_else(bad)?;
        if !matches!(prepared.handle(), PlotHandle::Figure(_)) {
            return Err(bad());
        };
        i += 1;
        Some(prepared)
    };
    let name = text(args.get(i).ok_or_else(bad)?).ok_or_else(bad)?;
    let kind = [
        "line",
        "arrow",
        "doublearrow",
        "textarrow",
        "textbox",
        "rectangle",
        "ellipse",
    ]
    .into_iter()
    .find(|t| name.eq_ignore_ascii_case(t))
    .ok_or_else(bad)?;
    i += 1;
    let black = Some(Vec4::new(0., 0., 0., 1.));
    let mut a = Shape {
        id: 0,
        horizontal_alignment: "left",
        vertical_alignment: "middle",
        font_name: "Helvetica".into(),
        fit_box_to_text: false,
        line_style: "-",
        kind,
        position: [0.3, 0.3, 0.1, 0.1],
        text: String::new(),
        color: black,
        edge: black,
        fill: None,
        font_size: 10.,
        width: 0.5,
        visible: true,
    };
    if args
        .get(i)
        .is_some_and(|v| !matches!(v, Value::CharArray(_) | Value::String(_)))
    {
        if segment(kind) {
            let [x, u] = vector(&args[i]).ok_or_else(bad)?;
            let [y, v] = vector(args.get(i + 1).ok_or_else(bad)?).ok_or_else(bad)?;
            a.position = [x, y, u - x, v - y];
            i += 2;
        } else {
            update(&mut a, "position", &args[i], NAME)?;
            i += 1;
        }
    }
    while i < args.len() {
        let k = text(&args[i]).ok_or_else(bad)?;
        update(
            &mut a,
            &k.to_ascii_lowercase(),
            args.get(i + 1).ok_or_else(bad)?,
            NAME,
        )?;
        i += 2;
    }
    work.check()?;
    let target = target.unwrap_or_else(|| {
        PreparedGraphicsTarget::figure_alias(runtime.as_ref(), state::current_axes_state().handle)
    });
    let PlotHandle::Figure(figure) = target.handle() else {
        return Err(bad());
    };
    work.finish((|| {
        let (id, class) = state::add_canvas_shape(target.authority(), *figure, a)
            .map_err(|e| plotting_error(NAME, e.to_string()))?;
        state::chart_objects(class, NAME, &[id], runtime.as_ref(), true)?
            .ok_or_else(|| plotting_error(NAME, "missing annotation receiver"))
    })())
}

pub(super) fn update(
    a: &mut Shape,
    key: &str,
    v: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let bad = || {
        plotting_error(
            builtin,
            format!("invalid annotation property or value for {key}"),
        )
    };
    let color = || {
        if text(v).is_some_and(|s| s.eq_ignore_ascii_case("none")) {
            Ok(None)
        } else {
            parse_color_value(&LineStyleParseOptions::generic(builtin), v).map(Some)
        }
    };
    let choice = |options: &[&'static str]| {
        let name = text(v).ok_or_else(bad)?;
        options
            .iter()
            .copied()
            .find(|s| name.eq_ignore_ascii_case(s))
            .ok_or_else(bad)
    };
    match key {
        "horizontalalignment" if a.kind == "textbox" => {
            a.horizontal_alignment = choice(&["left", "center", "right"])?
        }
        "verticalalignment" if a.kind == "textbox" => {
            a.vertical_alignment = choice(&["top", "middle", "bottom"])?
        }
        "linestyle" if a.kind == "textbox" => a.line_style = choice(&["-", "none"])?,
        "fontname" if a.kind == "textbox" => {
            a.font_name = text(v).filter(|s| !s.trim().is_empty()).ok_or_else(bad)?
        }
        "fitboxtotext" if a.kind == "textbox" => {
            a.fit_box_to_text = value_as_bool(v).ok_or_else(bad)?
        }
        "string" if matches!(a.kind, "textbox" | "textarrow") => {
            a.text = text(v).ok_or_else(bad)?
        }
        "units" if text(v).is_some_and(|s| s.eq_ignore_ascii_case("normalized")) => {}
        "visible" => a.visible = value_as_bool(v).ok_or_else(bad)?,
        "linewidth" | "fontsize" => {
            if matches!(v,Value::Tensor(t) if t.len()!=1) {
                return Err(bad());
            }
            let n = value_as_f64(v)
                .filter(|x| *x > 0. && (*x as f32).is_finite())
                .ok_or_else(bad)? as f32;
            if key == "linewidth" {
                a.width = n
            } else {
                a.font_size = n
            }
        }
        "color" => {
            a.color = color()?;
            if a.kind != "textbox" {
                a.edge = a.color
            }
        }
        "edgecolor" => a.edge = color()?,
        "textcolor" if a.kind == "textarrow" => a.color = color()?,
        "facecolor" | "backgroundcolor" if !segment(a.kind) => a.fill = color()?,
        "position" => {
            let p: [f64; 4] = vector(v).ok_or_else(bad)?;
            if !segment(a.kind) && (p[2] < 0. || p[3] < 0.) {
                return Err(bad());
            }
            a.position = p;
        }
        "x" | "y" if segment(a.kind) => {
            let [s, t] = vector(v).ok_or_else(bad)?;
            let i = usize::from(key == "y");
            a.position[i] = s;
            a.position[i + 2] = t - s;
        }
        _ => return Err(bad()),
    }
    Ok(())
}

pub(super) fn read(
    a: &Shape,
    f: FigureHandle,
    key: Option<&str>,
    builtin: &'static str,
) -> BuiltinResult<Value> {
    let row = |v: Vec<f64>| {
        let len = v.len();
        Value::Tensor(Tensor::new(v, vec![1, len]).expect("row"))
    };
    let rgb = |c: Option<Vec4>| {
        c.map_or_else(
            || Value::string("none"),
            |v| row(vec![v.x as f64, v.y as f64, v.z as f64]),
        )
    };
    let [x, y, w, h] = a.position;
    Ok(match key {
        None => {
            let mut fields = runmat_value::UnboundedStructValueBuilder::new();
            for k in [
                "Parent",
                "Type",
                "Units",
                "Visible",
                "Position",
                "Color",
                "LineWidth",
            ] {
                fields.insert(k, read(a, f, Some(&k.to_ascii_lowercase()), builtin)?);
            }
            if matches!(a.kind, "textbox" | "textarrow") {
                fields.insert("String", Value::string(a.text.clone()));
            }
            if a.kind == "textbox" {
                for k in [
                    "HorizontalAlignment",
                    "VerticalAlignment",
                    "LineStyle",
                    "FontName",
                    "FontSize",
                    "FitBoxToText",
                    "EdgeColor",
                    "BackgroundColor",
                ] {
                    fields.insert(k, read(a, f, Some(&k.to_ascii_lowercase()), builtin)?);
                }
            }
            Value::Struct(fields.finish())
        }
        Some("horizontalalignment") if a.kind == "textbox" => Value::string(a.horizontal_alignment),
        Some("verticalalignment") if a.kind == "textbox" => Value::string(a.vertical_alignment),
        Some("linestyle") if a.kind == "textbox" => Value::string(a.line_style),
        Some("fontname") if a.kind == "textbox" => Value::string(a.font_name.clone()),
        Some("fitboxtotext") if a.kind == "textbox" => {
            Value::string(if a.fit_box_to_text { "on" } else { "off" })
        }
        Some("type") => Value::string(a.kind),
        Some("parent") => {
            let receiver = state::figure_graphics_receiver(f)
                .map_err(|e| plotting_error(builtin, e.to_string()))?
                .ok_or_else(|| plotting_error(builtin, "invalid figure"))?;
            state::retain_figure_object(
                receiver,
                crate::context::legacy::active().as_ref(),
                builtin,
            )?
        }
        Some("children") => row(vec![]),
        Some("units") => Value::string("normalized"),
        Some("visible") => Value::string(if a.visible { "on" } else { "off" }),
        Some("position") => row(a.position.to_vec()),
        Some("x") if segment(a.kind) => row(vec![x, x + w]),
        Some("y") if segment(a.kind) => row(vec![y, y + h]),
        Some("string") if matches!(a.kind, "textbox" | "textarrow") => {
            Value::string(a.text.clone())
        }
        Some("color") if a.kind != "textbox" => rgb(a.edge),
        Some("color" | "textcolor") => rgb(a.color),
        Some("facecolor" | "backgroundcolor") => rgb(a.fill),
        Some("edgecolor") => rgb(a.edge),
        Some("fontsize") => Value::Num(a.font_size as f64),
        Some("linewidth") => Value::Num(a.width as f64),
        _ => return Err(plotting_error(builtin, "unknown annotation property")),
    })
}
