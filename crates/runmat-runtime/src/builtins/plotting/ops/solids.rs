//! Surface series for 3-D bars and individual patches for tetrahedra.
use crate::builtins::common::tensor::tensor_values_f64;
use crate::call::FunctionArgumentView;
use crate::{BuiltinResult, RuntimeError};
use runmat_macros::runtime_builtin;
use runmat_plot::plots::{NumericPlotData, PlotElement, ShadingMode, SurfacePlot};
use runmat_value::{Tensor, Value};

use super::common::gather_tensor_from_gpu_async;
use super::coordinate_admission::CoordinateWork;
use super::op_common::{apply_axes_target, split_leading_axes_arguments};
use super::patch::{numeric_tensor_for_plot, parse_patch_plot};
use super::state::{self, PlotRenderOptions};
use super::style::{parse_color_value, value_as_string, LineStyleParseOptions};

#[runtime_builtin(
    name = "bar3",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::solids"
)]
pub async fn bar3_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    draw(runtime, args, "bar3").await
}
#[runtime_builtin(
    name = "bar3h",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::solids"
)]
pub async fn bar3h_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    draw(runtime, args, "bar3h").await
}
#[runtime_builtin(
    name = "tetramesh",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::solids"
)]
pub async fn tetramesh_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    draw(runtime, args, "tetramesh").await
}

async fn draw(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
    name: &'static str,
) -> BuiltinResult<Value> {
    if matches!(crate::output_count::current_output_count(),Some(n) if n>1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:plotting:TooManyOutputs",
            format!("{name}: expected at most one output"),
        ));
    }
    let work = CoordinateWork::admit(runtime.as_ref(), name)?;
    let (axes, args) = split_leading_axes_arguments(args, name)?;
    let plots = if name == "tetramesh" {
        tetrahedra(args.view(), &work).await?
    } else {
        bars(args.view(), name, &work).await?
    };
    // Publish all series together. A malformed later cell must not clear a
    // previous chart or leave a partially registered set of handles.
    let mut indices = Vec::with_capacity(plots.len());
    work.check()?;
    apply_axes_target(axes, name)?;
    let figure = super::current_figure_handle();
    let result = state::render_active_plot(
        name,
        PlotRenderOptions {
            axis_equal: Some(false),
            ..Default::default()
        },
        |fig, ax| {
            fig.try_reserve_plot_elements(plots.len())
                .map_err(|e| invalid(name, e.to_string()))?;
            for plot in plots {
                indices.push((ax, fig.add_plot_element_on_axes(plot, ax)));
            }
            Ok(())
        },
    );
    if let Err(err) = result {
        if indices.is_empty() || !state::presentation_unavailable(&err) {
            return Err(err);
        }
    }
    let handles = indices
        .into_iter()
        .map(|(ax, idx)| {
            if name == "tetramesh" {
                state::register_patch_handle(figure, ax, idx)
            } else {
                state::register_surface_handle(figure, ax, idx)
            }
        })
        .collect();
    work.finish(Ok(super::line::handles_value(handles)))
}

fn invalid(name: &str, msg: impl AsRef<str>) -> RuntimeError {
    crate::runtime_error::semantic_error(
        &format!("RunMat:{name}:InvalidArgument"),
        format!("{name}: {}", msg.as_ref()),
    )
}

async fn numeric(value: &Value, name: &'static str) -> BuiltinResult<Tensor> {
    match value {
        Value::GpuTensor(handle) => gather_tensor_from_gpu_async(handle.clone(), name).await,
        Value::Object(_) if name != "tetramesh" => {
            super::stackedplot::numeric_tensor_from_value(value, name)
        }
        _ => numeric_tensor_for_plot(value.clone(), name),
    }
}

fn text(value: &Value) -> bool {
    matches!(value, Value::String(_) | Value::CharArray(_))
}

#[derive(PartialEq, Clone, Copy)]
enum Layout {
    Detached,
    Grouped,
    Stacked,
}

async fn bars(
    args: FunctionArgumentView<'_>,
    name: &'static str,
    work: &CoordinateWork<'_>,
) -> BuiltinResult<Vec<PlotElement>> {
    let bad = |s: &str| invalid(name, s);
    let mut pos = None;
    let mut width = None;
    let mut layout = None;
    let mut color = None;
    let Some((first, mut rest)) = args.split_first() else {
        return Err(bad("expected bar heights"));
    };
    let mut data = numeric(first, name).await?;
    if let Some((next, tail)) = rest.split_first().filter(|(v, _)| !text(v)) {
        let second = numeric(next, name).await?;
        if second.len() == 1 {
            width = Some(tensor_values_f64(&second)[0]);
        } else {
            pos = Some(data);
            data = second;
        }
        rest = tail;
    }
    for option in rest.iter() {
        if let Some(word) = value_as_string(option).map_err(|e| invalid(name, e.to_string()))? {
            let style = match word.trim().to_ascii_lowercase().as_str() {
                "detached" => Layout::Detached,
                "grouped" => Layout::Grouped,
                "stacked" => Layout::Stacked,
                _ => {
                    if color.is_some() {
                        return Err(bad("expected only one bar color"));
                    }
                    color = Some(parse_color_value(
                        &LineStyleParseOptions::generic(name),
                        option,
                    )?);
                    continue;
                }
            };
            if layout.replace(style).is_some() {
                return Err(bad("expected only one group style"));
            }
        } else {
            let w = numeric(option, name).await?;
            if width.is_some() || w.len() != 1 {
                return Err(bad("expected one scalar width"));
            }
            width = Some(tensor_values_f64(&w)[0]);
        }
    }
    let width = width.unwrap_or(0.8);
    if !width.is_finite() || width <= 0. {
        return Err(bad("width must be a positive finite scalar"));
    }
    let (m, n) = match data.shape() {
        [_] | [1, _] | [_, 1] => (data.len(), 1),
        [m, n] => (*m, *n),
        _ => return Err(bad("expected a vector or matrix of bar heights")),
    };
    if m == 0 || n == 0 {
        return Err(bad("expected nonempty bar heights"));
    }
    let positions = if let Some(p) = pos {
        if !matches!(p.shape(), [_] | [1, _] | [_, 1]) || p.len() != m {
            return Err(bad("expected one position per row"));
        }
        tensor_values_f64(&p)
    } else {
        (1..=m).map(|i| i as f64).collect()
    };
    if positions.iter().any(|p| !p.is_finite()) {
        return Err(bad("bar positions must be finite"));
    }
    let mut sorted = positions.clone();
    sorted.sort_unstable_by(f64::total_cmp);
    let step = sorted
        .windows(2)
        .map(|w| w[1] - w[0])
        .reduce(f64::min)
        .unwrap_or(1.);
    if step <= 0. {
        return Err(bad("bar positions must be unique"));
    }
    let values = tensor_values_f64(&data);
    if values.iter().any(|v| v.is_infinite()) {
        return Err(bad("bar heights must not be infinite"));
    }
    let layout = if n == 1 {
        Layout::Detached
    } else {
        layout.unwrap_or(Layout::Detached)
    };
    let mut positive = vec![0.; m];
    let mut negative = vec![0.; m];
    let mut plots = Vec::with_capacity(n);
    let rows = m
        .checked_mul(6)
        .filter(|rows| *rows <= u32::MAX as usize / 4)
        .ok_or_else(|| bad("bar grid exceeds the surface index limit"))?;
    for j in 0..n {
        work.check()?;
        let grid = || {
            (0..4)
                .map(|_| Vec::with_capacity(rows))
                .collect::<Vec<Vec<f64>>>()
        };
        let [mut x, mut y, mut z] = [(); 3].map(|_| grid());
        let center = if layout == Layout::Detached {
            j as f64 + 1.
        } else {
            1.
        };
        let (span, shift) = if layout == Layout::Grouped {
            let pitch = step / n as f64;
            (pitch * width, (j as f64 - (n - 1) as f64 * 0.5) * pitch)
        } else {
            (step * width, 0.)
        };
        for (i, &p) in positions.iter().enumerate() {
            let v = values[i + m * j];
            let mut base = 0.;
            if layout == Layout::Stacked && v.is_finite() {
                let stack = if v < 0. {
                    &mut negative[i]
                } else {
                    &mut positive[i]
                };
                base = *stack;
                *stack += v;
            }
            // One 6-by-4 surface block per bar. The middle square is the
            // cap, its four neighbours are sides, and NaN rows separate bars.
            for c in 0..4 {
                let u = center + if c < 2 { -0.5 } else { 0.5 } * width;
                for r in 0..6 {
                    let w = p + shift + if r < 2 { -0.5 } else { 0.5 } * span;
                    let corner = (c == 0 || c == 3) && (r == 0 || r == 3);
                    let h = if r >= 4 || corner || v.is_nan() {
                        f64::NAN
                    } else if (1..=2).contains(&c) && (1..=2).contains(&r) {
                        base + v
                    } else {
                        base
                    };
                    x[c].push(u);
                    y[c].push(w);
                    z[c].push(h);
                }
            }
        }
        let error = |e: String| invalid(name, e);
        let mut surface = if name == "bar3h" {
            // The renderer accepts holes in Z only. Retain the actual Y/Z
            // grids for handle reads and mask the same vertices in render Z.
            let source = |g: &Vec<Vec<f64>>| {
                NumericPlotData::from_f64(g.iter().flatten().copied().collect(), vec![rows, 4])
                    .map_err(error)
            };
            let heights = source(&z)?;
            let locations = source(&y)?;
            for (h, p) in z.iter_mut().flatten().zip(y.iter_mut().flatten()) {
                if h.is_nan() {
                    *h = 0.;
                    *p = f64::NAN;
                }
            }
            let mut surface = SurfacePlot::from_coordinate_grids(x, z, y).map_err(error)?;
            let sx = surface.source_data().0.cloned();
            surface.set_source_data(sx, Some(heights), Some(locations));
            surface
        } else {
            SurfacePlot::from_coordinate_grids(x, y, z).map_err(error)?
        };
        let colors = if let Some(rgb) = color {
            let values = [rgb.x, rgb.y, rgb.z]
                .into_iter()
                .flat_map(|v| std::iter::repeat_n(v as f64, rows * 4))
                .collect();
            NumericPlotData::from_f64(values, vec![rows, 4, 3])
        } else {
            NumericPlotData::from_f64(vec![j as f64 + 1.; rows * 4], vec![rows, 4])
        }
        .map_err(error)?;
        surface.set_color_source(colors).map_err(error)?;
        surface.shading_mode = ShadingMode::Faceted;
        plots.push(PlotElement::Surface(surface));
    }
    Ok(plots)
}

fn field<'a>(value: &'a Value, key: &str) -> Option<&'a Value> {
    match value {
        Value::Object(o) => o.properties().get(key),
        Value::Struct(s) => s.fields.get(key),
        _ => None,
    }
}

async fn tetrahedra(
    args: FunctionArgumentView<'_>,
    work: &CoordinateWork<'_>,
) -> BuiltinResult<Vec<PlotElement>> {
    const NAME: &str = "tetramesh";
    let bad = |s: &str| invalid(NAME, s);
    let error = |e: String| invalid(NAME, e);
    let (t, x, mut rest) = match args.first() {
        Some(obj @ (Value::Object(_) | Value::Struct(_))) => (
            field(obj, "ConnectivityList").ok_or_else(|| bad("missing ConnectivityList"))?,
            field(obj, "Points").ok_or_else(|| bad("missing Points"))?,
            args.range(1..)?,
        ),
        Some(t) if args.len() >= 2 => (t, &args[1], args.range(2..)?),
        _ => return Err(bad("expected T,X or a triangulation")),
    };
    let t = numeric(t, NAME).await?;
    let x = numeric(x, NAME).await?;
    let &[m, 4] = t.shape() else {
        return Err(bad("T must have four columns"));
    };
    let &[n, 3] = x.shape() else {
        return Err(bad("X must have three columns"));
    };
    if m == 0 || n < 4 {
        return Err(bad("expected at least one tetrahedron and four points"));
    }
    let t = tensor_values_f64(&t);
    let points = x.into_numeric_storage().map_err(error)?;
    let colors = if let Some((c, tail)) = rest.split_first().filter(|(v, _)| !text(v)) {
        rest = tail;
        let c = numeric(c, NAME).await?;
        if c.len() != m || !matches!(c.shape(), [_] | [1, _] | [_, 1]) {
            return Err(bad("expected one color index per tetrahedron"));
        }
        Some(c.into_numeric_storage().map_err(error)?)
    } else {
        None
    };
    if !rest.len().is_multiple_of(2) {
        return Err(bad("expected patch property pairs"));
    }
    let mut options = Vec::new();
    for pair in rest.chunks_exact(2) {
        let key = value_as_string(&pair[0])
            .map_err(|e| error(e.to_string()))?
            .ok_or_else(|| bad("expected a patch property name"))?;
        match key.to_ascii_lowercase().as_str() {
            "faces" | "vertices" | "xdata" | "ydata" | "zdata" => {
                return Err(bad("cannot replace tetrahedron coordinates"))
            }
            "linestyle" => {
                if super::style::value_text_equals_ascii(&pair[1], "-", true) {
                    continue;
                }
                if super::style::value_text_equals_ascii(&pair[1], "none", true) {
                    options.extend([Value::string("EdgeColor"), Value::string("none")]);
                    continue;
                }
                return Err(bad("patch edges support solid lines or none"));
            }
            _ => options.extend([pair[0].clone(), pair[1].clone()]),
        }
    }
    // Gather only the four local vertices using the original numeric storage.
    // Reverse the winding for a negative signed volume to keep faces outward.
    let mut plots = Vec::with_capacity(m);
    for i in 0..m {
        work.check_invocation()?;
        let mut ids = [0; 4];
        for k in 0..4 {
            let index = t[i + m * k];
            if !index.is_finite() || index.fract() != 0. || index < 1. || index > n as f64 {
                return Err(bad("T must contain one-based vertex indices into X"));
            }
            let id = index as usize - 1;
            if ids[..k].contains(&id) {
                return Err(bad("each tetrahedron must have four distinct vertices"));
            }
            ids[k] = id;
        }
        let indices: Vec<_> = (0..3)
            .flat_map(|axis| ids.map(|idx| idx + n * axis))
            .collect();
        let vertices =
            Tensor::from_numeric_storage(points.gather(&indices).map_err(error)?, vec![4, 3])
                .map_err(error)?;
        let v = tensor_values_f64(&vertices);
        if !v.iter().all(|p| p.is_finite()) {
            return Err(bad("X must contain finite coordinates"));
        }
        let [a, b, c, d] = [0, 1, 2, 3].map(|k| glam::DVec3::new(v[k], v[k + 4], v[k + 8]));
        let mut faces = vec![1., 1., 1., 2., 3., 2., 4., 3., 2., 4., 3., 4.];
        if (b - a).cross(c - a).dot(d - a) < 0. {
            faces[4..].rotate_left(4);
        }
        let color = match &colors {
            Some(c) => Value::Tensor(
                Tensor::from_numeric_storage(c.gather(&[i]).map_err(error)?, vec![1, 1])
                    .map_err(error)?,
            ),
            None => Value::Num(i as f64 + 1.),
        };
        let mut props = vec![
            Value::string("Faces"),
            Value::Tensor(Tensor::new(faces, vec![4, 3]).map_err(error)?),
            Value::string("Vertices"),
            Value::Tensor(vertices),
            Value::string("FaceVertexCData"),
            color,
            Value::string("CDataMapping"),
            Value::string("direct"),
            Value::string("LineWidth"),
            Value::Num(0.5),
        ];
        props.extend(options.iter().cloned());
        let mut patch = parse_patch_plot(props).map_err(|e| bad(&e.message))?;
        patch.set_force_3d(true);
        plots.push(PlotElement::Patch(patch));
    }
    Ok(plots)
}
