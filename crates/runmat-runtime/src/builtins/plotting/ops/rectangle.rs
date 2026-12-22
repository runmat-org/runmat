//! Data-space rectangles use the patch renderer and their own graphics identity.
use super::{
    op_common::{apply_axes_target, split_leading_axes_arguments},
    plotting_error, state,
    style::{
        parse_color_value, value_as_bool, value_as_f64, value_as_string, LineStyleParseOptions,
    },
};
use crate::BuiltinResult;
use runmat_macros::runtime_builtin;
use runmat_plot::plots::{PatchEdgeColorMode, PatchFaceColorMode, PatchPlot};
use runmat_value::Value;
const NAME: &str = "rectangle";

#[runtime_builtin(
    name = "rectangle",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::rectangle"
)]
pub fn rectangle_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<f64> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::RECTANGLE_DESCRIPTOR,
        &runmat_builtins::RECTANGLE_ERROR_TOO_MANY_OUTPUTS,
        NAME,
    )?;
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), NAME)?;
    let (target, args) = split_leading_axes_arguments(args, NAME)?;
    let args = args.view();
    if !args.len().is_multiple_of(2) {
        return Err(plotting_error(NAME, "rectangle requires property pairs"));
    }
    let mut plot =
        PatchPlot::rectangle([0., 0., 1., 1.], [0., 0.]).map_err(|e| plotting_error(NAME, e))?;
    // Scalar corner diameters depend on the final dimensions.
    for positions in [true, false] {
        for pair in args.chunks_exact(2) {
            let key = value_as_string(&pair[0])
                .ok()
                .flatten()
                .ok_or_else(|| plotting_error(NAME, "expected a property name"))?
                .to_ascii_lowercase();
            if (key == "position") == positions {
                update(&mut plot, &key, &pair[1], NAME)?;
            }
        }
    }
    work.check()?;
    apply_axes_target(target, NAME)?;
    let figure_handle = state::current_figure_handle();
    let mut location = None;
    let result =
        state::append_active_plot(NAME, state::PlotRenderOptions::default(), |figure, axes| {
            location = Some((axes, figure.add_patch_plot_on_axes(plot, axes)));
            Ok(())
        });
    if let Err(e) = result {
        if !state::presentation_unavailable(&e) {
            return Err(e);
        }
    }
    let (axes, index) =
        location.ok_or_else(|| plotting_error(NAME, "could not attach rectangle to axes"))?;
    work.finish(Ok(state::register_rectangle_handle(
        figure_handle,
        axes,
        index,
    )))
}

pub(super) fn update(
    plot: &mut PatchPlot,
    key: &str,
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let bad = || {
        plotting_error(
            builtin,
            format!("invalid rectangle property or value for {key}"),
        )
    };
    let scalar = || {
        if matches!(value,Value::Tensor(t) if t.len()!=1) {
            return Err(bad());
        }
        value_as_f64(value)
            .filter(|n| n.is_finite() && (*n as f32).is_finite())
            .ok_or_else(bad)
    };
    let text = || value_as_string(value).ok().flatten();
    let vector = |n: usize| {
        let Value::Tensor(t) = value else {
            return Err(bad());
        };
        if t.len() != n || t.shape().len() > 2 || t.shape().iter().filter(|&&d| d > 1).count() > 1 {
            return Err(bad());
        }
        Ok(t.materialize_f64())
    };
    match key {
        "position" | "curvature" => {
            let (mut pos, mut cur) = plot.rectangle_geometry().ok_or_else(bad)?;
            if key == "position" {
                pos.copy_from_slice(&vector(4)?);
            } else if matches!(value,Value::Tensor(t) if t.len()==2) {
                cur.copy_from_slice(&vector(2)?);
            } else {
                let d = scalar()?;
                if !(0.0..=1.0).contains(&d) {
                    return Err(bad());
                }
                let diameter = d * pos[2].min(pos[3]);
                cur = [diameter / pos[2], diameter / pos[3]];
            }
            plot.set_rectangle_geometry(pos, cur)
                .map_err(|e| plotting_error(builtin, e))?;
        }
        "facecolor" | "edgecolor" => {
            let none = text().is_some_and(|s| s.eq_ignore_ascii_case("none"));
            let color = if none {
                None
            } else {
                Some(parse_color_value(
                    &LineStyleParseOptions::generic(builtin),
                    value,
                )?)
            };
            if key == "facecolor" {
                if let Some(c) = color {
                    plot.set_face_color(c);
                    plot.set_face_color_mode(PatchFaceColorMode::Color)
                } else {
                    plot.set_face_color_mode(PatchFaceColorMode::None)
                }
            } else if let Some(c) = color {
                plot.set_edge_color(c);
                plot.set_edge_color_mode(PatchEdgeColorMode::Color)
            } else {
                plot.set_edge_color_mode(PatchEdgeColorMode::None)
            }
        }
        "linewidth" => {
            let x = scalar()?;
            if x <= 0. {
                return Err(bad());
            }
            plot.set_line_width(x as f32);
        }
        "facealpha" | "edgealpha" => {
            let x = scalar()?;
            if !(0.0..=1.0).contains(&x) {
                return Err(bad());
            }
            if key == "facealpha" {
                plot.set_face_alpha(x as f32)
            } else {
                plot.set_edge_alpha(x as f32)
            }
        }
        "displayname" => plot.set_label(Some(text().ok_or_else(bad)?)),
        "visible" => plot.set_visible(value_as_bool(value).ok_or_else(bad)?),
        _ => return Err(bad()),
    }
    Ok(())
}
