//! MATLAB-compatible `sphere` builtin.
use runmat_builtins::BuiltinErrorDescriptor;
use runmat_builtins::{
    SPHERE_DEFAULT_N as DEFAULT_N, SPHERE_MAX_COORDINATE_ELEMENTS as MAX_COORDINATE_ELEMENTS,
    SPHERE_WHOLE_COUNT_TOLERANCE,
};
pub use runmat_builtins::{
    SPHERE_ERROR_ARG_COUNT, SPHERE_ERROR_INTERNAL, SPHERE_ERROR_INVALID_N,
    SPHERE_ERROR_OUTPUT_COUNT, SPHERE_ERROR_TOO_LARGE, SPHERE_TYPED_N_EXTENSION,
};

use runmat_macros::runtime_builtin;
use runmat_plot::plots::SurfacePlot;
use runmat_value::{IntValue, Tensor, Value};

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::common::tensor;
use crate::builtins::plotting::state::{render_active_plot, PlotRenderOptions};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const BUILTIN_NAME: &str = "sphere";

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::plotting::sphere")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "sphere",
    op_kind: GpuOpKind::PlotRender,
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::NewHandle,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "sphere generates dense host coordinate tensors and renders statement-form calls as a 3-D surface mesh.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::plotting::sphere")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "sphere",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "sphere materializes coordinate tensors and terminates fusion chains.",
};

fn sphere_error(
    descriptor: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    let mut builder = build_runtime_error(format!("{}: {}", descriptor.message, detail.as_ref()))
        .with_builtin(BUILTIN_NAME);
    if let Some(identifier) = descriptor.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runtime_builtin(
    name = "sphere",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::sphere"
)]
pub async fn sphere_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "sphere")?;
    let _arguments = args.fork();
    work.finish(sphere_impl(args, &work).await)
}

async fn sphere_impl(
    args: crate::call::BuiltinArguments,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<Value> {
    if matches!(crate::output_count::current_output_count(), Some(n) if n > 3) {
        return Err(sphere_error(
            &SPHERE_ERROR_OUTPUT_COUNT,
            "requested output count exceeds [X,Y,Z]",
        ));
    }

    if let Some(value) = args.first().filter(|_| args.len() == 1) {
        if crate::builtins::common::validation::value_has_native_integer_class(value) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &SPHERE_TYPED_N_EXTENSION,
                BUILTIN_NAME,
            )?;
        }
    }

    let n = match args.len() {
        0 => DEFAULT_N,
        1 => parse_n_value(&args[0]).await?,
        _ => {
            return Err(sphere_error(
                &SPHERE_ERROR_ARG_COUNT,
                "use sphere or sphere(n)",
            ))
        }
    };

    if is_plot_form_call() {
        let (x, y, z) = make_sphere_tensors(n, true, true, true)?;
        work.check()?;
        render_sphere_plot(x, y, z, work)?;
        return Ok(Value::output_list(Vec::new()));
    }

    build_output(n)
}

fn is_plot_form_call() -> bool {
    matches!(crate::output_count::current_output_count(), Some(0))
        || (crate::output_context::requested_output_count() == Some(0)
            && crate::output_count::current_output_count().is_none())
}

fn build_output(n: usize) -> BuiltinResult<Value> {
    match crate::output_count::current_output_count() {
        Some(0) => Ok(Value::output_list(Vec::new())),
        Some(1) => {
            let (x, _, _) = make_sphere_tensors(n, true, false, false)?;
            Ok(Value::output_list(vec![Value::Tensor(x)]))
        }
        Some(2) => {
            let (x, y, _) = make_sphere_tensors(n, true, true, false)?;
            Ok(Value::output_list(vec![Value::Tensor(x), Value::Tensor(y)]))
        }
        Some(3) => {
            let (x, y, z) = make_sphere_tensors(n, true, true, true)?;
            Ok(Value::output_list(vec![
                Value::Tensor(x),
                Value::Tensor(y),
                Value::Tensor(z),
            ]))
        }
        Some(_) => Err(sphere_error(
            &SPHERE_ERROR_OUTPUT_COUNT,
            "requested output count exceeds [X,Y,Z]",
        )),
        None => {
            let (x, _, _) = make_sphere_tensors(n, true, false, false)?;
            Ok(Value::Tensor(x))
        }
    }
}

fn render_sphere_plot(
    x: Tensor,
    y: Tensor,
    z: Tensor,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> BuiltinResult<()> {
    let x_grid = tensor_to_plot_grid(x)?;
    let y_grid = tensor_to_plot_grid(y)?;
    let z_grid = tensor_to_plot_grid(z)?;
    let mut plot = Some(
        SurfacePlot::from_coordinate_grids(x_grid, y_grid, z_grid)
            .map_err(|err| sphere_error(&SPHERE_ERROR_INTERNAL, err))?,
    );
    let opts = PlotRenderOptions {
        axis_equal: Some(true),
        ..Default::default()
    };
    work.check()?;
    let render_result = render_active_plot(BUILTIN_NAME, opts, move |figure, axes| {
        figure.add_surface_plot_on_axes(plot.take().expect("sphere plot consumed once"), axes);
        Ok(())
    });

    if let Err(err) = render_result {
        if crate::builtins::plotting::state::presentation_unavailable(&err) {
            return Ok(());
        }
        let mapped = sphere_error(
            &SPHERE_ERROR_INTERNAL,
            format!("could not render sphere surface: {}", err.message),
        );
        return Err(build_runtime_error(mapped.message)
            .with_builtin(BUILTIN_NAME)
            .with_identifier(
                SPHERE_ERROR_INTERNAL
                    .identifier
                    .expect("sphere internal identifier"),
            )
            .with_source(err)
            .build());
    }
    Ok(())
}

fn tensor_to_plot_grid(tensor: Tensor) -> BuiltinResult<Vec<Vec<f64>>> {
    let rows = tensor.rows();
    let cols = tensor.cols();
    if rows == 0 || cols == 0 || tensor.len() != rows * cols {
        return Err(sphere_error(
            &SPHERE_ERROR_INTERNAL,
            "coordinate tensor has invalid shape",
        ));
    }
    let values = tensor.materialize_f64();
    let mut grid = vec![vec![0.0; rows]; cols];
    for (col, col_values) in grid.iter_mut().enumerate() {
        for (row, cell) in col_values.iter_mut().enumerate() {
            *cell = values[row + rows * col];
        }
    }
    Ok(grid)
}

async fn parse_n_value(value: &Value) -> BuiltinResult<usize> {
    if let Some(raw) = exact_integer_scalar(value) {
        return parse_n_integer(&raw);
    }
    let Some(raw) = tensor::scalar_f64_from_value_async(value)
        .await
        .map_err(|err| sphere_error(&SPHERE_ERROR_INVALID_N, err))?
    else {
        return Err(sphere_error(
            &SPHERE_ERROR_INVALID_N,
            "n must contain exactly one numeric value",
        ));
    };
    parse_n_number(raw)
}

fn parse_n_number(raw: f64) -> BuiltinResult<usize> {
    if !raw.is_finite() {
        return Err(sphere_error(&SPHERE_ERROR_INVALID_N, "n must be finite"));
    }
    let rounded = raw.round();
    if (rounded - raw).abs() > SPHERE_WHOLE_COUNT_TOLERANCE
        || rounded < 0.0
        || rounded > usize::MAX as f64
        || (usize::BITS == 64 && rounded == usize::MAX as f64)
    {
        return Err(sphere_error(
            &SPHERE_ERROR_INVALID_N,
            "n must be a non-negative integer representable on this platform",
        ));
    }
    let n = rounded as usize;
    validate_grid_size(n)?;
    Ok(n)
}

fn exact_integer_scalar(value: &Value) -> Option<IntValue> {
    match value {
        Value::Int(value) => Some(value.clone()),
        Value::Tensor(tensor) if tensor::is_scalar_tensor(tensor) => tensor
            .integer_storage()
            .and_then(|storage| storage.value_at(0)),
        _ => None,
    }
}

fn parse_n_integer(raw: &IntValue) -> BuiltinResult<usize> {
    let Some(n) = raw.try_to_usize() else {
        return Err(sphere_error(
            &SPHERE_ERROR_INVALID_N,
            "n must be a non-negative integer representable on this platform",
        ));
    };
    validate_grid_size(n)?;
    Ok(n)
}

fn validate_grid_size(n: usize) -> BuiltinResult<usize> {
    let size = n
        .checked_add(1)
        .ok_or_else(|| sphere_error(&SPHERE_ERROR_TOO_LARGE, "n + 1 overflowed"))?;
    let elements = size.checked_mul(size).ok_or_else(|| {
        sphere_error(
            &SPHERE_ERROR_TOO_LARGE,
            "coordinate grid element count overflowed",
        )
    })?;
    if elements > MAX_COORDINATE_ELEMENTS {
        return Err(sphere_error(
            &SPHERE_ERROR_TOO_LARGE,
            format!("maximum supported coordinate elements is {MAX_COORDINATE_ELEMENTS}"),
        ));
    }
    Ok(size)
}

fn make_sphere_tensors(
    n: usize,
    want_x: bool,
    want_y: bool,
    want_z: bool,
) -> BuiltinResult<(Tensor, Tensor, Tensor)> {
    let size = validate_grid_size(n)?;
    let elements = size * size;
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut z = Vec::new();
    if want_x {
        x.try_reserve_exact(elements)
            .map_err(|err| sphere_error(&SPHERE_ERROR_TOO_LARGE, err.to_string()))?;
    }
    if want_y {
        y.try_reserve_exact(elements)
            .map_err(|err| sphere_error(&SPHERE_ERROR_TOO_LARGE, err.to_string()))?;
    }
    if want_z {
        z.try_reserve_exact(elements)
            .map_err(|err| sphere_error(&SPHERE_ERROR_TOO_LARGE, err.to_string()))?;
    }

    for col in 0..size {
        let theta = sphere_theta(col, n);
        let (sin_theta, cos_theta) = theta.sin_cos();
        for row in 0..size {
            let phi = sphere_phi(row, n);
            let (sin_phi, cos_phi) = phi.sin_cos();
            if want_x {
                let x_val = cos_phi * cos_theta;
                x.push(if x_val.abs() < 1e-15 { 0.0 } else { x_val });
            }
            if want_y {
                let y_val = cos_phi * sin_theta;
                y.push(if y_val.abs() < 1e-15 { 0.0 } else { y_val });
            }
            if want_z {
                z.push(if sin_phi.abs() < 1e-15 { 0.0 } else { sin_phi });
            }
        }
    }

    let shape = vec![size, size];
    let x = make_optional_tensor(x, shape.clone(), want_x)?;
    let y = make_optional_tensor(y, shape.clone(), want_y)?;
    let z = make_optional_tensor(z, shape, want_z)?;
    Ok((x, y, z))
}

fn make_optional_tensor(data: Vec<f64>, shape: Vec<usize>, wanted: bool) -> BuiltinResult<Tensor> {
    if wanted {
        Tensor::new(data, shape).map_err(|err| sphere_error(&SPHERE_ERROR_INTERNAL, err))
    } else {
        Tensor::new(Vec::new(), vec![0, 0]).map_err(|err| sphere_error(&SPHERE_ERROR_INTERNAL, err))
    }
}

fn sphere_theta(col: usize, n: usize) -> f64 {
    if n == 0 {
        -std::f64::consts::PI
    } else {
        -std::f64::consts::PI + 2.0 * std::f64::consts::PI * (col as f64) / (n as f64)
    }
}

fn sphere_phi(row: usize, n: usize) -> f64 {
    if n == 0 {
        -std::f64::consts::FRAC_PI_2
    } else {
        -std::f64::consts::FRAC_PI_2 + std::f64::consts::PI * (row as f64) / (n as f64)
    }
}

#[cfg(test)]
#[path = "sphere_tests.rs"]
mod tests;
