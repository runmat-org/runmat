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
    if !(1..=3).contains(&args.len())
        || crate::output_count::current_output_count().unwrap_or(0) > 0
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
