//! Matrix plots reuse the sparse search, line and surface paths.
use super::{
    op_common::{apply_axes_target, current_axes_target, split_leading_axes_arguments},
    plotting_error, state,
    style::{value_as_f64, value_as_string},
};
use crate::builtins::common::shape::{value_dimensions, value_numel};
use crate::call::{BuiltinArguments, FunctionArgumentView};
use crate::context::RuntimeContext;
use crate::BuiltinResult;
use runmat_macros::runtime_builtin;
use runmat_value::{Tensor, Value};

#[runtime_builtin(
    name = "spy",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::matrix_plots"
)]
pub async fn spy_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    let invalid = || {
        plotting_error(
            "spy",
            "expected a matrix, optional marker specification and positive marker size",
        )
    };
    if !runmat_builtins::SPY_CATALOG_ENTRY
        .descriptor
        .accepts_counts(
            args.len(),
            crate::output_count::current_output_count().unwrap_or(0),
        )
    {
        return Err(invalid());
    }
    let dims = value_dimensions(&args[0]).await?;
    if dims.len() > 2 {
        return Err(invalid());
    }
    let (m, n) = match dims.as_slice() {
        [m, n] => (*m, *n),
        [n] => (1, *n),
        _ => (1, 1),
    };
    let mut marker = String::from("b.");
    let mut size = None;
    for (i, arg) in args.iter().enumerate().skip(1) {
        if let Some(spec) = value_as_string(arg).map_err(|_| invalid())? {
            if i != 1 || spec.is_empty() {
                return Err(invalid());
            }
            marker = spec;
        } else {
            if i + 1 != args.len() || value_numel(arg).await? != 1 {
                return Err(invalid());
            }
            size = Some(
                value_as_f64(arg)
                    .filter(|x| x.is_finite() && *x > 0.)
                    .ok_or_else(invalid)?,
            );
        }
    }
    let found = crate::builtins::array::indexing::find::evaluate(
        args[0].clone(),
        FunctionArgumentView::from_slice(&[]),
    )
    .await?;
    let x = found.column_value()?;
    let count = value_numel(&x).await?;
    let mut inputs = vec![x, found.row_value()?, Value::String(marker.into())];
    if let Some(size) = size {
        inputs.extend([Value::String("MarkerSize".into()), Value::Num(size)])
    }
    super::plot::plot_builtin_with_runtime(
        runtime.as_ref(),
        BuiltinArguments::from_borrowed(&inputs, runtime.as_ref())?,
    )
    .await?;
    let (fig, ax) = current_axes_target();
    state::set_axis_equal_and_limits(
        true,
        Some((0.5, n.max(1) as f64 + 0.5)),
        Some((0.5, m.max(1) as f64 + 0.5)),
    );
    state::set_y_direction_for_axes(fig, ax, runmat_plot::plots::figure::YDirection::Reverse)
        .map_err(|_| invalid())?;
    state::set_xlabel_for_axes(fig, ax, &format!("nz = {count}"), Default::default())
        .map_err(|_| invalid())?;
    Ok(Value::Bool(true))
}

#[runtime_builtin(
    name = "pcolor",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::matrix_plots"
)]
pub async fn pcolor_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<f64> {
    let (target, args) = split_leading_axes_arguments(args, "pcolor")?;
    let bad = || {
        plotting_error(
            "pcolor",
            "expected optional X and Y and a color matrix of at least two rows and columns",
        )
    };
    if args.is_empty() || crate::output_count::current_output_count().unwrap_or(0) > 1 {
        return Err(bad());
    }
    let index = if args.len() >= 3 && value_as_string(&args[1]).ok().flatten().is_none() {
        2
    } else {
        0
    };
    let dims = value_dimensions(&args[index]).await?;
    if !matches!(dims.as_slice(),[m,n] if *m>=2 && *n>=2) {
        return Err(bad());
    }
    let mut inputs: Vec<Value> = args.iter().cloned().collect();
    let count = dims[0].checked_mul(dims[1]).ok_or_else(bad)?;
    inputs.insert(
        index,
        Value::Tensor(Tensor::new(vec![0.; count], dims).map_err(|_| bad())?),
    );
    apply_axes_target(target, "pcolor")?;
    let handle = super::surf::render_with_shading(
        BuiltinArguments::from_borrowed(&inputs, runtime.as_ref())?,
        runmat_plot::plots::ShadingMode::Faceted,
    )
    .await?;
    let (fig, ax) = current_axes_target();
    state::set_view_for_axes(fig, ax, 0., 90.).map_err(|_| bad())?;
    Ok(handle)
}

#[runtime_builtin(
    name = "alpha",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::matrix_plots"
)]
pub fn alpha_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    use super::properties::{resolve_plot_handle, set_properties_with_runtime, PlotHandle};
    use state::PlotChildHandleState as Chart;
    let invalid = || {
        plotting_error(
            "alpha",
            "expected optional graphics target and a scalar opacity from zero to one",
        )
    };
    if !runmat_builtins::ALPHA_CATALOG_ENTRY
        .descriptor
        .accepts_counts(
            args.len(),
            crate::output_count::current_output_count().unwrap_or(0),
        )
    {
        return Err(invalid());
    }
    let value = &args[args.len() - 1];
    if matches!(value,Value::Tensor(t) if t.len()!=1) {
        return Err(invalid());
    }
    let opacity = value_as_f64(value)
        .or_else(|| value_as_string(value).ok().flatten()?.parse().ok())
        .filter(|a| (0.0..=1.0).contains(a))
        .ok_or_else(invalid)?;
    let target = if args.len() == 2 {
        resolve_plot_handle(&args[0], "alpha")?
    } else {
        let (fig, ax) = current_axes_target();
        PlotHandle::Axes(fig, ax)
    };
    let handles = match target {
        PlotHandle::Axes(fig, ax) => state::plot_child_handles_for_axes(fig, ax)
            .into_iter()
            .map(|id| resolve_plot_handle(&Value::Num(id), "alpha"))
            .collect::<BuiltinResult<Vec<_>>>()?,
        PlotHandle::PlotChild(..) => vec![target],
        _ => return Err(invalid()),
    };
    for handle in handles {
        let PlotHandle::PlotChild(_, child) = &handle else {
            continue;
        };
        let key = match **child {
            Chart::Surface(_)
            | Chart::Patch(_)
            | Chart::Histogram(_)
            | Chart::Histogram2(_)
            | Chart::Binscatter(_) => "FaceAlpha",
            Chart::Scatter(_) => "MarkerFaceAlpha",
            _ => continue,
        };
        let pair = [Value::String(key.into()), Value::Num(opacity)];
        set_properties_with_runtime(
            runtime.as_ref(),
            handle,
            FunctionArgumentView::from_slice(&pair),
            "alpha",
        )?;
    }
    Ok(Value::Bool(true))
}

// Compute second-order tangents in grid coordinates, including at the
// perimeter. Crossing these also handles nonuniform and parametric grids.
fn tangent(at: impl Fn(usize) -> glam::DVec3, i: usize, len: usize) -> glam::DVec3 {
    if i == 0 {
        4. * at(1) - 3. * at(0) - at(2)
    } else if i == len - 1 {
        3. * at(i) - 4. * at(i - 1) + at(i - 2)
    } else {
        at(i + 1) - at(i - 1)
    }
}

fn direction(az: f64, el: f64) -> glam::DVec3 {
    let (sa, ca) = az.to_radians().sin_cos();
    let (se, ce) = el.to_radians().sin_cos();
    glam::DVec3::new(sa * ce, -ca * ce, se)
}

async fn surface_numbers(v: &Value) -> BuiltinResult<Vec<f64>> {
    super::mesh::numeric_plot_data_from_value(v, "surfl")
        .await?
        .map(|data| data.materialize_f64())
        .ok_or_else(|| plotting_error("surfl", "expected real numeric surface data"))
}

#[runtime_builtin(
    name = "surfl",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::matrix_plots"
)]
pub async fn surfl_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<f64> {
    use glam::DVec3;
    const NAME: &str = "surfl";
    let (target, args) = split_leading_axes_arguments(args, NAME)?;
    let bad = || {
        plotting_error(NAME,"expected Z or X,Y,Z with a grid at least 3 by 3, optional light direction and reflectance coefficients")
    };
    if args.is_empty() || crate::output_count::current_output_count().unwrap_or(0) > 1 {
        return Err(bad());
    }
    let n = args
        .iter()
        .take_while(|v| !matches!(v, Value::String(_) | Value::CharArray(_)))
        .count();
    if n == 0 || n > 5 {
        return Err(bad());
    }
    if args
        .get(n)
        .and_then(|v| value_as_string(v).ok().flatten())
        .is_some_and(|v| v.eq_ignore_ascii_case("light"))
    {
        return Err(plotting_error(
            NAME,
            "separate light objects are unsupported, use colormap lighting",
        ));
    }
    let grid = if n == 3 && value_numel(&args[2]).await? == 4 {
        1
    } else if n >= 3 {
        3
    } else {
        1
    };
    let (x, y, z, _) = super::op_common::surface_inputs::parse_surface_call_args_matlab_xy(
        args.range(..grid)?,
        NAME,
    )?;
    let shape = value_dimensions(&z).await?;
    let [rows, cols] = shape.as_slice() else {
        return Err(bad());
    };
    let (m, p) = (*rows, *cols);
    if m < 3 || p < 3 {
        return Err(bad());
    }
    let xv = surface_numbers(&x).await?;
    let yv = surface_numbers(&y).await?;
    let zv = surface_numbers(&z).await?;
    for (axis, values, len) in [(&x, &xv, p), (&y, &yv, m)] {
        let dims = value_dimensions(axis).await?;
        if dims != shape && !(values.len() == len && dims.contains(&1) && dims.len() == 2) {
            return Err(bad());
        }
    }
    let (fig, ax) = target.unwrap_or_else(current_axes_target);
    let meta =
        state::axes_metadata_snapshot(fig, ax).map_err(|e| plotting_error(NAME, e.to_string()))?;
    let az = meta.view_azimuth_deg.unwrap_or(-37.5) as f64;
    let el = meta.view_elevation_deg.unwrap_or(30.) as f64;
    let eye = direction(az, el);
    let mut light = direction(az + 45., el);
    let mut k = [0.55, 0.6, 0.4, 10.];
    for i in grid..n {
        let dims = value_dimensions(&args[i]).await?;
        let values = surface_numbers(&args[i]).await?;
        if dims.len() != 2 || !dims.contains(&1) || values.iter().any(|x| !x.is_finite()) {
            return Err(bad());
        }
        match (i - grid, values.as_slice()) {
            (0, [a, b]) => light = direction(*a, *b),
            (0, [a, b, c]) => light = DVec3::new(*a, *b, *c).try_normalize().ok_or_else(bad)?,
            (1, [a, b, c, d]) if *d >= 0. => k = [*a, *b, *c, *d],
            _ => return Err(bad()),
        }
    }
    let at = |r: usize, c: usize| {
        let i = r + c * m;
        DVec3::new(
            xv[if xv.len() == p { c } else { i }],
            yv[if yv.len() == m { r } else { i }],
            zv[i],
        )
    };
    let mut data = Vec::with_capacity(zv.len());
    for c in 0..p {
        for r in 0..m {
            let u = tangent(|j| at(r, j), c, p);
            let v = tangent(|j| at(j, c), r, m);
            let mut normal = u.cross(v).normalize_or_zero();
            if normal.dot(eye) < 0. {
                normal = -normal
            }
            let cosine = light.dot(normal);
            let reflection = 2. * cosine * normal - light;
            let specular = if cosine > 0. {
                reflection.dot(eye).clamp(0., 1.).powf(k[3])
            } else {
                0.
            };
            data.push(k[0] + k[1] * cosine.max(0.) + k[2] * specular);
        }
    }
    let mut inputs = vec![
        x,
        y,
        z,
        Value::Tensor(Tensor::new(data, shape).map_err(|_| bad())?),
    ];
    inputs.extend(args.iter().skip(n).cloned());
    apply_axes_target(target, NAME)?;
    super::surf::surf_builtin(BuiltinArguments::from_borrowed(&inputs, runtime.as_ref())?).await
}
