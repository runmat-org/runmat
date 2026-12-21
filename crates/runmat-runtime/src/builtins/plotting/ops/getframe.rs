//! Capture an offscreen snapshot of a figure or an axes region.
use crate::{call::BuiltinArguments, context::RuntimeContext, BuiltinResult, RuntimeError};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

fn invalid(reason: &str) -> RuntimeError {
    crate::build_runtime_error(format!("getframe: {reason}"))
        .with_identifier("RunMat:getframe:InvalidInput")
        .with_builtin("getframe")
        .build()
}

#[runtime_builtin(
    name = "getframe",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::plotting::getframe"
)]
pub async fn getframe_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    if requested_outputs.unwrap_or(0) > 1 {
        return Err(crate::build_runtime_error("getframe returns one output")
            .with_identifier("RunMat:graphics:TooManyOutputs")
            .with_builtin("getframe")
            .build());
    }
    if args.len() > 2 {
        return Err(invalid("expected up to two inputs and one output"));
    }
    #[cfg(not(feature = "plot-core"))]
    {
        let _ = runtime;
        Err(invalid("figure rendering is unavailable in this build"))
    }
    #[cfg(feature = "plot-core")]
    capture(runtime.as_ref(), args).await
}

#[cfg(feature = "plot-core")]
async fn capture(runtime: Option<&RuntimeContext>, args: BuiltinArguments) -> BuiltinResult<Value> {
    use super::{
        properties::{resolve_plot_handle, PlotHandle},
        state,
    };
    use runmat_plot::plots::figure::AxesPositionUnits;
    use runmat_value::{NumericStorage, Tensor};
    let (handle, axes) = if args.is_empty() {
        let target = state::PropertyMutationTarget::alias().with_runtime(runtime);
        let current = state::current_axes_state_for_property(&target)
            .map_err(|_| invalid("no current axes"))?;
        (current.handle, Some(current.active_index))
    } else {
        match resolve_plot_handle(&args[0], "getframe")? {
            PlotHandle::Figure(handle) => (handle, None),
            PlotHandle::Axes(handle, index) => (handle, Some(index)),
            _ => return Err(invalid("expected a figure or axes handle")),
        }
    };
    let scene = state::clone_figure(handle).ok_or_else(|| invalid("figure has been closed"))?;
    let [_, _, width, height] = scene.position.map(f64::round);
    let extent = 1.0..=f64::from(runmat_builtins::PRINT_MAX_EXPORT_DIMENSION);
    if !extent.contains(&width) || !extent.contains(&height) {
        return Err(invalid("invalid figure dimensions"));
    }
    let mut bounds = [0., 0., width, height];
    if let Some(index) = axes {
        let meta = scene
            .axes_metadata(index)
            .filter(|_| scene.axes_is_live(index))
            .ok_or_else(|| invalid("axes have been deleted"))?;
        bounds = AxesPositionUnits::parse(&meta.units)
            .and_then(|u| u.convert(meta.position, AxesPositionUnits::Pixels, [width, height]))
            .ok_or_else(|| invalid("invalid axes position"))?;
    }
    if args.len() == 2 {
        let rect =
            Tensor::try_from(&args[1]).map_err(|_| invalid("expected a numeric rectangle"))?;
        if !matches!(rect.shape(), [1, 4] | [4, 1] | [4]) {
            return Err(invalid("expected [left bottom width height]"));
        }
        let v = super::common::numeric_vector(rect);
        bounds = [bounds[0] + v[0], bounds[1] + v[1], v[2], v[3]];
    }
    let [x, y, w, h] = bounds.map(f64::round);
    if !(x >= 0. && y >= 0. && w >= 1. && h >= 1. && x + w <= width && y + h <= height) {
        return Err(invalid("capture rectangle must lie inside the figure"));
    }
    let rgba = crate::execution::staged_file::await_cancellable(
        runtime,
        "getframe",
        super::render_figure_rgba_bytes(scene, width as u32, height as u32),
    )
    .await??;
    let (left, top, cols, rows, stride) = (
        x as usize,
        (height - y - h) as usize,
        w as usize,
        h as usize,
        width as usize,
    );
    if rgba.len() != stride * (height as usize) * 4 {
        return Err(invalid("unexpected image dimensions"));
    }
    // Rendering uses top-down interleaved RGBA. Matrix rows start at the
    // top too, but channels occupy separate column-major planes.
    let mut rgb = vec![0u8; rows * cols * 3];
    let mut cooperation =
        crate::execution::staged_file::StagedCpuCooperation::new(runtime, "getframe");
    for col in 0..cols {
        cooperation.completed(rows * 3).await?;
        for row in 0..rows {
            let src = 4 * ((top + row) * stride + left + col);
            for channel in 0..3 {
                rgb[row + rows * (col + cols * channel)] = rgba[src + channel];
            }
        }
    }
    let pixels = Tensor::from_numeric_storage(NumericStorage::U8(rgb), vec![rows, cols, 3])
        .map_err(|_| invalid("invalid image storage"))?;
    let mut frame = runmat_value::UnboundedStructValueBuilder::new();
    frame.insert("cdata", Value::Tensor(pixels));
    frame.insert("colormap", Value::Tensor(Tensor::zeros(vec![0, 0])));
    Ok(Value::Struct(frame.finish()))
}
