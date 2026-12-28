//! Mesh skirts surround the perimeter. Waterfall patches close each row separately.
use super::color_input;
use crate::builtins::common::tensor::tensor_values_f64;
use crate::builtins::plotting::{
    coordinate_admission::CoordinateWork,
    op_common::{apply_axes_target, split_leading_axes_arguments},
    patch::{numeric_tensor_for_plot, parse_patch_plot, render_patch},
    style::{parse_surface_style_args, SurfaceStyleDefaults},
};
use crate::{BuiltinResult, RuntimeError};
use runmat_macros::runtime_builtin;
use runmat_plot::plots::{ColorMap, NumericPlotData, ShadingMode, SurfacePlot};
use runmat_value::{Tensor, Value};

#[runtime_builtin(
    name = "meshz",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::surf::curtains"
)]
pub fn meshz_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<f64> {
    draw(runtime, args, "meshz")
}
#[runtime_builtin(
    name = "waterfall",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::surf::curtains"
)]
pub fn waterfall_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<f64> {
    draw(runtime, args, "waterfall")
}

fn draw(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
    name: &'static str,
) -> BuiltinResult<f64> {
    if matches!(crate::output_count::current_output_count(),Some(n) if n>1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:plotting:TooManyOutputs",
            format!("{name}: expected at most one output"),
        ));
    }
    let work = CoordinateWork::admit(runtime.as_ref(), name)?;
    let bad = |msg: &str| {
        crate::runtime_error::semantic_error(
            &format!("RunMat:{name}:InvalidArgument"),
            format!("{name}: {msg}"),
        )
    };
    let (axes, args) = split_leading_axes_arguments(args, name)?;
    let color_input::ParsedSurfaceInput {
        x,
        y,
        z,
        color,
        rest,
    } = color_input::parse(args).map_err(|e| bad(&e.message))?;
    let numeric = |v| numeric_tensor_for_plot(v, name);
    let z = numeric(z)?;
    let &[m, n] = z.shape() else {
        return Err(bad("expected a matrix of heights"));
    };
    if m < 2 || n < 2 {
        return Err(bad("Z must have at least two rows and two columns"));
    }
    let axis = |v, len| -> BuiltinResult<Vec<f64>> {
        let t = numeric(v)?;
        if t.shape() != z.shape() && !(t.len() == len && matches!(t.shape(), [_] | [1, _] | [_, 1]))
        {
            return Err(bad("X and Y must match the grid or provide one coordinate per column and row respectively"));
        }
        Ok(tensor_values_f64(&t))
    };
    let x = axis(x, n)?;
    let y = axis(y, m)?;
    let colors = color.map(numeric).transpose()?;
    let channels = match colors.as_ref().map(|t| t.shape()) {
        None => 1,
        Some(s) if s == z.shape() => 1,
        Some([r, c, 3]) if (*r, *c) == (m, n) => 3,
        _ => {
            return Err(bad(
                "expected an m-by-n color matrix or m-by-n-by-3 RGB array",
            ))
        }
    };
    let z = tensor_values_f64(&z);
    let colors = colors.as_ref().map(tensor_values_f64);
    let c = colors.as_deref().unwrap_or(&z);
    let floor = z
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .reduce(f64::min)
        .ok_or_else(|| bad("expected at least one finite height"))?;
    let waterfall = name == "waterfall";
    let rows = if waterfall { m } else { m + 2 };
    let cols = n + 2;
    let count = rows * cols;
    let mut xyz = [
        Vec::with_capacity(count),
        Vec::with_capacity(count),
        Vec::with_capacity(count),
    ];
    let mut data = vec![0.; channels * count];
    for j in 0..cols {
        work.check()?;
        let col = j.clamp(1, n) - 1;
        for i in 0..rows {
            let row = if waterfall { i } else { i.clamp(1, m) - 1 };
            let k = row + col * m;
            let skirt = j == 0 || j == n + 1 || (!waterfall && (i == 0 || i == m + 1));
            xyz[0].push(if x.len() == n { x[col] } else { x[k] });
            xyz[1].push(if y.len() == m { y[row] } else { y[k] });
            xyz[2].push(if skirt { floor } else { z[k] });
            for channel in 0..channels {
                data[channel * count + i + j * rows] = c[channel * m * n + k];
            }
        }
    }
    let invalid = |e: String| -> RuntimeError { bad(&e) };
    if waterfall {
        let tensor = |v, r, c| {
            Tensor::new(v, vec![r, c])
                .map(Value::Tensor)
                .map_err(invalid)
        };
        let mut props = vec![
            Value::string("Vertices"),
            tensor(xyz.into_iter().flatten().collect(), count, 3)?,
            Value::string("Faces"),
            tensor((1..=count).map(|i| i as f64).collect(), rows, cols)?,
            Value::string("FaceVertexCData"),
            tensor(data, count, channels)?,
            Value::string("FaceColor"),
            Value::string("white"),
            Value::string("EdgeColor"),
            Value::string("flat"),
        ];
        props.extend(rest.iter().cloned());
        let mut patch = parse_patch_plot(props).map_err(|e| bad(&e.message))?;
        patch.set_force_3d(true);
        work.check()?;
        work.finish(render_patch(axes, patch, name))
    } else {
        let style = parse_surface_style_args(
            name,
            rest.view(),
            SurfaceStyleDefaults::new(
                ColorMap::Parula,
                ShadingMode::Faceted,
                true,
                1.,
                false,
                true,
            ),
        )?;
        let [x, y, z] = xyz.map(|v| v.chunks_exact(rows).map(|col| col.to_vec()).collect());
        let mut surface = SurfacePlot::from_coordinate_grids(x, y, z).map_err(invalid)?;
        let shape = if channels == 1 {
            vec![rows, cols]
        } else {
            vec![rows, cols, 3]
        };
        surface
            .set_color_source(NumericPlotData::from_f64(data, shape).map_err(invalid)?)
            .map_err(invalid)?;
        style.apply_to_plot(&mut surface);
        work.check()?;
        apply_axes_target(axes, name)?;
        work.finish(super::render_surface(surface))
    }
}
