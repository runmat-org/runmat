//! Bicubic surface normals at grid vertices.
use glam::DVec3;
use runmat_builtins::SurfnormGrid;
use runmat_macros::runtime_builtin;
use runmat_plot::plots::{ColorMap, Line3Plot, ShadingMode, SurfacePlot};
use runmat_value::{Tensor, Value};

use super::common::{gather_tensor_from_gpu_async, tensor_to_surface_grid_matlab_xy};
use super::coordinate_admission::CoordinateWork;
use super::mesh::numeric_plot_data_from_tensor;
use super::op_common::{apply_axes_target, split_leading_axes_arguments, AxesTarget};
use super::state::{self, render_active_plot, PlotRenderOptions};
use super::style::{parse_surface_style_args, SurfaceStyle, SurfaceStyleDefaults};
use crate::builtins::common::tensor::tensor_values_f64_cow;
use crate::{BuiltinResult, RuntimeError};

const NAME: &str = "surfnorm";

fn invalid(detail: impl AsRef<str>) -> RuntimeError {
    crate::runtime_error::semantic_error(
        "RunMat:surfnorm:InvalidArgument",
        format!("surfnorm: {}", detail.as_ref()),
    )
}

#[runtime_builtin(
    name = "surfnorm",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::surfnorm"
)]
pub async fn surfnorm_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    let count = crate::output_count::current_output_count()
        .or_else(crate::output_context::requested_output_count)
        .unwrap_or(3);
    if count > 3 {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:surfnorm:TooManyOutputs",
            "surfnorm: expected at most three outputs",
        ));
    }
    let work = CoordinateWork::admit(runtime.as_ref(), NAME)?;
    let (axes, args) = split_leading_axes_arguments(args, NAME)?;
    let n = match args.get(1) {
        None | Some(Value::String(_) | Value::CharArray(_)) => 1,
        _ => 3,
    };
    if args.len() < n || (args.len() - n) % 2 != 0 {
        return Err(invalid(
            "expected Z or X,Y,Z followed by surface property pairs",
        ));
    }
    let mut grid = SurfnormGrid::default();
    let mut read = |t: Tensor| -> BuiltinResult<Tensor> {
        let &[rows, cols] = t.shape() else {
            return Err(invalid("expected a matrix"));
        };
        grid.include(&[Some(rows), Some(cols)]).map_err(invalid)?;
        Ok(t)
    };
    let mut tensor = Vec::with_capacity(n);
    for i in 0..n {
        let input = match &args[i] {
            Value::Tensor(t) => t.clone(),
            Value::GpuTensor(handle) => gather_tensor_from_gpu_async(handle.clone(), NAME).await?,
            _ => return Err(invalid("expected real numeric matrices")),
        };
        tensor.push(read(input)?);
    }
    let style = parse_surface_style_args(
        NAME,
        args.view().range(n..)?,
        SurfaceStyleDefaults::new(
            ColorMap::Parula,
            ShadingMode::Faceted,
            false,
            1.,
            false,
            true,
        ),
    )?;
    let z = tensor.pop().expect("validated Z");
    let rows = z.shape()[0];
    let cols = z.shape()[1];
    let (x, y) = if n == 1 {
        let axis = |by_column: bool| {
            Tensor::new(
                (0..z.len())
                    .map(|i| {
                        let index = if by_column { i / rows } else { i % rows };
                        (index + 1) as f64
                    })
                    .collect(),
                vec![rows, cols],
            )
            .map_err(invalid)
        };
        (axis(true)?, axis(false)?)
    } else {
        let y = tensor.pop().expect("validated Y");
        (tensor.pop().expect("validated X"), y)
    };
    work.check()?;
    let coordinates = [x, y, z];
    let normals = vertex_normals(&coordinates, &work)?;
    if count == 0 {
        render(axes, coordinates, &normals, style, &work)?;
        return work.finish(Ok(Value::output_list(Vec::new())));
    }
    let single = coordinates.iter().any(|t| t.as_f32_slice().is_some());
    let mut outputs = Vec::with_capacity(count);
    for axis in 0..count {
        let component = if single {
            Tensor::from_f32(
                normals.iter().map(|p| p[axis] as f32).collect(),
                vec![rows, cols],
            )
        } else {
            Tensor::new(normals.iter().map(|p| p[axis]).collect(), vec![rows, cols])
        }
        .map_err(invalid)?;
        outputs.push(Value::Tensor(component));
    }
    work.finish(Ok(Value::output_list(outputs)))
}

// Evaluate one cubic midpoint at index k - 1/2. Near an edge, folding
// quadratic extrapolation into the cubic weights leaves a three-point stencil.
fn midpoint(k: usize, len: usize, sample: impl Fn(usize) -> DVec3) -> DVec3 {
    if k >= 2 && k + 2 <= len {
        return ((sample(k - 1) + sample(k)) * 9.0 - (sample(k - 2) + sample(k + 1))) / 16.0;
    }
    let left = k < 2;
    let at = |i| sample(if left { i } else { len - 1 - i });
    if k == 0 || k == len {
        (at(0) * 15.0 - at(1) * 10.0 + at(2) * 3.0) / 8.0
    } else {
        (at(0) * 3.0 + at(1) * 6.0 - at(2)) / 8.0
    }
}

fn vertex_normals(
    coordinates: &[Tensor; 3],
    work: &CoordinateWork<'_>,
) -> BuiltinResult<Vec<DVec3>> {
    let [x, y, z] = coordinates.each_ref().map(tensor_values_f64_cow);
    let rows = coordinates[2].shape()[0];
    let cols = coordinates[2].shape()[1];
    let mut out = Vec::with_capacity(z.len());
    let mut horizontal = vec![DVec3::ZERO; rows];
    let mut previous = vec![DVec3::ZERO; rows + 1];
    let mut next = previous.clone();
    for c in 0..=cols {
        work.check_invocation()?;
        for (r, value) in horizontal.iter_mut().enumerate() {
            *value = midpoint(c, cols, |j| {
                let i = j * rows + r;
                DVec3::new(x[i], y[i], z[i])
            });
        }
        for (r, value) in next.iter_mut().enumerate() {
            *value = midpoint(r, rows, |i| horizontal[i]);
        }
        if c > 0 {
            for r in 0..rows {
                out.push((next[r + 1] - previous[r]).cross(previous[r + 1] - next[r]));
            }
        }
        std::mem::swap(&mut previous, &mut next);
    }
    Ok(out)
}

fn render(
    axes: AxesTarget,
    coordinates: [Tensor; 3],
    normals: &[DVec3],
    style: SurfaceStyle,
    work: &CoordinateWork<'_>,
) -> BuiltinResult<()> {
    let rows = coordinates[2].shape()[0];
    let cols = coordinates[2].shape()[1];
    let grid = |t: &Tensor| tensor_to_surface_grid_matlab_xy(t.clone(), rows, cols, NAME);
    let [x, y, z] = &coordinates;
    let mut surface =
        SurfacePlot::from_coordinate_grids(grid(x)?, grid(y)?, grid(z)?).map_err(invalid)?;
    surface.set_source_data(
        Some(numeric_plot_data_from_tensor(x)),
        Some(numeric_plot_data_from_tensor(y)),
        Some(numeric_plot_data_from_tensor(z)),
    );
    style.apply_to_plot(&mut surface);
    // Scale only the drawn segments to a typical grid interval. Numeric
    // outputs retain the unnormalized diagonal cross products.
    let [x, y, z] = coordinates.each_ref().map(tensor_values_f64_cow);
    let bounds = surface.bounds();
    let spacing = (bounds.max - bounds.min).length() as f64 / (rows as f64).hypot(cols as f64);
    let [mut xs, mut ys, mut zs] = [(); 3].map(|_| Vec::with_capacity(3 * normals.len()));
    for (i, normal) in normals.iter().enumerate() {
        let start = DVec3::new(x[i], y[i], z[i]);
        let end = start + normal.normalize_or_zero() * spacing;
        xs.extend([start.x, end.x, f64::NAN]);
        ys.extend([start.y, end.y, f64::NAN]);
        zs.extend([start.z, end.z, f64::NAN]);
    }
    let mut lines = Line3Plot::new(xs, ys, zs).map_err(invalid)?;
    lines.visible = style.visible.unwrap_or(true);
    work.check()?;
    apply_axes_target(axes, NAME)?;
    let figure = super::current_figure_handle();
    let mut created = None;
    let result = render_active_plot(
        NAME,
        PlotRenderOptions {
            axis_equal: Some(false),
            ..Default::default()
        },
        |fig, ax| {
            let s = fig.add_surface_plot_on_axes(surface, ax);
            let l = fig.add_line3_plot_on_axes(lines, ax);
            created = Some((ax, s, l));
            Ok(())
        },
    );
    if let Some((ax, s, l)) = created {
        state::register_surface_handle(figure, ax, s);
        state::register_line3_handle(figure, ax, l);
        if result.as_ref().is_err_and(state::presentation_unavailable) {
            return Ok(());
        }
    }
    result.map(|_| ())
}
