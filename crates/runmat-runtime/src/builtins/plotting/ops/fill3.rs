//! MATLAB-compatible `fill3` builtin.
use runmat_builtins::BuiltinErrorDescriptor;
pub use runmat_builtins::{
    FILL3_ERROR_INTERNAL, FILL3_ERROR_INVALID_ARGUMENT,
    FILL3_INTEGER_AXES_EXTENSION as INTEGER_AXES_EXTENSION,
};

use runmat_macros::runtime_builtin;
use runmat_value::{Tensor, Value};

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};

use super::op_common::{apply_axes_target, split_leading_axes_arguments};
use super::plotting_error;
use super::state::{render_active_plot, PlotRenderOptions};
use crate::{build_runtime_error, RuntimeError};

const BUILTIN_NAME: &str = "fill3";

fn fill3_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    let mut builder = build_runtime_error(format!("{}: {}", error.message, detail.as_ref()))
        .with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn map_fill3_invalid_argument(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let mapped = fill3_error_with_detail(&FILL3_ERROR_INVALID_ARGUMENT, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn map_fill3_internal(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let mapped = fill3_error_with_detail(&FILL3_ERROR_INTERNAL, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::plotting::fill3")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "fill3",
    op_kind: GpuOpKind::PlotRender,
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "fill3 is a plotting sink. It lowers MATLAB fill3 argument groups to patch plots and renders through the shared patch machinery.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::plotting::fill3")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "fill3",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "fill3 performs rendering and terminates fusion graphs.",
};

#[runtime_builtin(
    name = "fill3",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::fill3"
)]
pub fn fill3_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    if matches!(crate::output_count::current_output_count(), Some(n) if n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:plotting:TooManyOutputs",
            "fill3: expected at most one output",
        ));
    }
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "fill3")?;
    let _arguments = args.fork();
    work.finish(fill3_impl(args, &work))
}

fn fill3_impl(
    args: crate::call::BuiltinArguments,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<Value> {
    gate_typed_integer_axes_alias(args.view())?;
    let (axes_target, args) =
        split_leading_axes_arguments(args, BUILTIN_NAME).map_err(map_fill3_invalid_argument)?;

    let patch_arg_groups =
        parse_fill3_patch_arg_groups(args).map_err(map_fill3_invalid_argument)?;
    let mut plots = patch_arg_groups
        .into_iter()
        .map(|args| {
            let mut plot =
                super::patch::parse_patch_plot(args).map_err(map_fill3_invalid_argument)?;
            plot.set_force_3d(true);
            Ok(plot)
        })
        .collect::<crate::BuiltinResult<Vec<_>>>()?;
    work.check()?;
    apply_axes_target(axes_target, BUILTIN_NAME).map_err(map_fill3_invalid_argument)?;

    let mut plots_opt = Some(std::mem::take(&mut plots));
    let plot_indices_out = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let plot_indices_slot = std::rc::Rc::clone(&plot_indices_out);
    let figure_handle = crate::builtins::plotting::current_figure_handle();
    work.check()?;
    let render_result = render_active_plot(
        BUILTIN_NAME,
        PlotRenderOptions {
            // MATLAB leaves the data aspect free; `axis equal` sets it.
            axis_equal: Some(false),
            ..Default::default()
        },
        move |figure, axes| {
            let plots = plots_opt.take().expect("fill3 plots consumed once");
            let mut plot_indices = Vec::with_capacity(plots.len());
            for plot in plots {
                let plot_index = figure.add_patch_plot_on_axes(plot, axes);
                plot_indices.push((axes, plot_index));
            }
            figure.set_axes_view(axes, -37.5, 30.0);
            *plot_indices_slot.borrow_mut() = plot_indices;
            Ok(())
        },
    );

    let plot_indices = plot_indices_out.borrow().clone();
    if plot_indices.is_empty() {
        return render_result.map(|_| Value::Num(f64::NAN));
    }
    if let Err(err) = render_result {
        if !crate::builtins::plotting::state::presentation_unavailable(&err) {
            return Err(map_fill3_internal(err));
        }
    }
    let handles = plot_indices
        .into_iter()
        .map(|(axes, plot_index)| {
            crate::builtins::plotting::state::register_patch_handle(figure_handle, axes, plot_index)
        })
        .collect::<Vec<_>>();
    Ok(handles_value(handles))
}

fn parse_fill3_patch_arg_groups(
    arguments: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Vec<Vec<Value>>> {
    let args = arguments.view();
    if args.len() < 4 {
        return Err(plotting_error(
            BUILTIN_NAME,
            "fill3: expected X, Y, Z, and C data",
        ));
    }

    let property_start = find_trailing_property_start(args);
    let positional = args.range(..property_start)?;
    let properties = args.range(property_start..)?;
    if positional.len() < 4 {
        return Err(plotting_error(
            BUILTIN_NAME,
            "fill3: expected X, Y, Z, and C data",
        ));
    }

    let mut groups = Vec::new();
    let mut offset = 0;
    while offset < positional.len() {
        let remaining = positional.len() - offset;
        if remaining < 4 {
            return Err(plotting_error(
                BUILTIN_NAME,
                "fill3: each polygon group must include X, Y, Z, and C data",
            ));
        }

        let color_name = if super::patch::is_color_literal(&positional[offset + 3])? {
            "FaceColor"
        } else {
            "CData"
        };
        let columns = super::patch::split_coordinate_group_columns(
            &[
                positional[offset].clone(),
                positional[offset + 1].clone(),
                positional[offset + 2].clone(),
            ],
            &positional[offset + 3],
            BUILTIN_NAME,
        )?;
        offset += 4;
        for (coordinates, color) in columns {
            let mut group = vec![
                Value::String("XData".into()),
                coordinates[0].clone(),
                Value::String("YData".into()),
                coordinates[1].clone(),
                Value::String("ZData".into()),
                coordinates[2].clone(),
                Value::String(color_name.into()),
                color,
            ];
            group.extend(properties.iter().cloned());
            groups.push(group);
        }
    }

    Ok(groups)
}

fn gate_typed_integer_axes_alias(
    args: crate::call::FunctionArgumentView<'_>,
) -> crate::BuiltinResult<()> {
    let Some(first) = args.first() else {
        return Ok(());
    };
    let typed_integer = matches!(first, Value::Int(_))
        || matches!(first, Value::Tensor(tensor) if tensor.integer_storage().is_some())
        || matches!(first, Value::GpuTensor(handle) if runmat_accelerate_api::handle_integer_type(handle).is_some());
    if typed_integer && super::properties::resolve_plot_handle(first, BUILTIN_NAME).is_ok() {
        crate::compatibility::ensure_builtin_extension_enabled(
            &INTEGER_AXES_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    Ok(())
}

fn find_trailing_property_start(args: crate::call::FunctionArgumentView<'_>) -> usize {
    for idx in (4..=args.len()).step_by(4) {
        if args
            .range(idx..)
            .expect("bounded property suffix")
            .iter()
            .step_by(2)
            .all(is_string_like)
        {
            return idx;
        }
    }
    args.len()
}

fn is_string_like(value: &Value) -> bool {
    matches!(value, Value::CharArray(_) | Value::String(_))
}

fn handles_value(handles: Vec<f64>) -> Value {
    if handles.len() == 1 {
        Value::Num(handles[0])
    } else {
        let len = handles.len();
        Value::Tensor(Tensor::new_2d(handles, 1, len).expect("valid handle vector"))
    }
}

#[cfg(test)]
#[path = "fill3_tests.rs"]
mod tests;
