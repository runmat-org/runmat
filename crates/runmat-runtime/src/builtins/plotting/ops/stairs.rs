//! MATLAB-compatible `stairs` builtin.

use runmat_builtins::BuiltinErrorDescriptor;
pub use runmat_builtins::{STAIRS_ERROR_INTERNAL, STAIRS_ERROR_INVALID_ARGUMENT};

use runmat_accelerate_api::{self, GpuTensorHandle, ProviderPrecision};
use runmat_macros::runtime_builtin;
use runmat_plot::gpu::line::{
    self, LineGpuInputs as MarkerGpuInputs, LineGpuParams as MarkerGpuParams,
};
use runmat_plot::gpu::stairs::{StairsGpuInputs, StairsGpuParams};
use runmat_plot::gpu::ScalarType;
use runmat_plot::plots::NumericPlotData;
use runmat_plot::plots::{LineMarkerAppearance, LineStyle, StairsPlot};
#[cfg(test)]
use runmat_value::Tensor;
use runmat_value::Value;

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};

use super::common::numeric_plot_data_pair;
use super::gpu_helpers::gpu_xy_bounds_async;
use super::op_common::line_inputs::NumericInput as StairsInput;
use super::op_common::{apply_axes_target, split_leading_axes_arguments};
use super::plotting_error;
use super::state::{render_active_plot, PlotRenderOptions};
use super::style::{
    marker_metadata_from_appearance, parse_line_style_args, LineAppearance, LineStyleParseOptions,
    DEFAULT_LINE_MARKER_SIZE,
};
use std::convert::TryFrom;

use crate::BuiltinResult;
use crate::{build_runtime_error, RuntimeError};
const BUILTIN_NAME: &str = "stairs";

fn stairs_error_with_detail(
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

fn map_stairs_invalid_argument(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    stairs_error_with_detail(&STAIRS_ERROR_INVALID_ARGUMENT, err.message)
}

fn map_stairs_internal(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    stairs_error_with_detail(&STAIRS_ERROR_INTERNAL, err.message)
}

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::plotting::stairs")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "stairs",
    op_kind: GpuOpKind::PlotRender,
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    // Plotting is a sink, but can consume gpuArray inputs zero-copy when a shared WGPU context exists.
    residency: ResidencyPolicy::InheritInputs,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Stairs plots terminate fusion graphs; gpuArray inputs may remain on device when shared plotting context is installed.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::plotting::stairs")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "stairs",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "stairs performs I/O and therefore terminates fusion graphs.",
};

#[runtime_builtin(
    name = "stairs",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::stairs"
)]
pub async fn stairs_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::STAIRS_DESCRIPTOR,
        &runmat_builtins::COORDINATE_ERROR_TOO_MANY_OUTPUTS,
        "stairs",
    )?;
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "stairs")?;
    // Keep the original rooted owner alive even when helpers extract native data.
    let _arguments = args.fork();
    work.finish(stairs_impl(args, &work).await)
        .map(super::plot::line_handles_value)
}

async fn stairs_impl(
    args: crate::call::BuiltinArguments,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<Vec<f64>> {
    let (axes_target, mut args) =
        split_leading_axes_arguments(args, BUILTIN_NAME).map_err(map_stairs_invalid_argument)?;

    // stairs(Y, ...) when the second argument is a LineSpec or option name.
    let mut implicit_x = false;
    let data_len = match args.iter().nth(1) {
        Some(Value::CharArray(_) | Value::String(_) | Value::StringArray(_)) => 1,
        _ => args.len().min(2),
    };
    let (x, y, rest): (Value, Value, Vec<Value>) = match data_len {
        0 => {
            return Err(stairs_error_with_detail(
                &STAIRS_ERROR_INVALID_ARGUMENT,
                "expected Y data or X/Y data after optional axes handle",
            ));
        }
        1 => {
            let y = args.pop_front().expect("one arg");
            let x = infer_stairs_x_from_y(&y).map_err(map_stairs_invalid_argument)?;
            implicit_x = true;
            (x, y, args.into_iter().collect())
        }
        _ => {
            let mut iter = args.into_iter();
            let x = iter.next().expect("x");
            let y = iter.next().expect("y");
            let rest = iter.collect();
            (x, y, rest)
        }
    };

    let parsed_style = parse_line_style_args(&rest, &LineStyleParseOptions::stairs())
        .map_err(map_stairs_invalid_argument)?;
    let color_explicit = parsed_style.color_explicit;
    let base_appearance = parsed_style.appearance;
    // A matrix argument draws one stairstep line per column (MATLAB's plot orientation rules).
    let pairs = super::plot::split_matrix_series(BUILTIN_NAME, x, y, implicit_x, None)
        .map_err(map_stairs_invalid_argument)?;
    let single = pairs.len() == 1;
    let mut plots = Vec::with_capacity(pairs.len());
    for (series, (x, y)) in pairs.into_iter().enumerate() {
        let label = match (&parsed_style.label, single) {
            (Some(label), _) => label.clone(),
            (None, true) => "Data".to_string(),
            (None, false) => format!("Series {}", series + 1),
        };
        let mut appearance = base_appearance.clone();
        if !single && !color_explicit {
            appearance.color =
                crate::builtins::plotting::state::line_color_for_series_index(series);
        }
        let marker_meta = marker_metadata_from_appearance(&appearance);
        let x_input =
            StairsInput::from_value(x, BUILTIN_NAME).map_err(map_stairs_invalid_argument)?;
        let y_input =
            StairsInput::from_value(y, BUILTIN_NAME).map_err(map_stairs_invalid_argument)?;
        // Provider work may suspend. Finish it before selecting axes or publishing
        // any plot, so cancellation and failed downloads leave figure state intact.
        let mut prepared = None;
        // The GPU stairs shader draws solid steps only; other LineStyles draw
        // through the host stroke path.
        if let (Some(x_gpu), Some(y_gpu), LineStyle::Solid) = (
            x_input.gpu_handle(),
            y_input.gpu_handle(),
            appearance.line_style,
        ) {
            prepared = build_stairs_gpu_plot(
                BUILTIN_NAME,
                x_gpu,
                y_gpu,
                &appearance,
                marker_meta.clone(),
                &label,
            )
            .await?;
        }
        let plot = match prepared {
            Some(plot) => plot,
            None => {
                let x = x_input
                    .into_tensor_async(BUILTIN_NAME)
                    .await
                    .map_err(map_stairs_invalid_argument)?;
                let y = y_input
                    .into_tensor_async(BUILTIN_NAME)
                    .await
                    .map_err(map_stairs_invalid_argument)?;
                let (x, y) = numeric_plot_data_pair(x, y, BUILTIN_NAME)
                    .map_err(map_stairs_invalid_argument)?;
                build_stairs_plot(x, y, &appearance, marker_meta.clone(), &label)
                    .map_err(map_stairs_invalid_argument)?
            }
        };
        plots.push(plot);
        work.check()?;
    }
    apply_axes_target(axes_target, BUILTIN_NAME).map_err(map_stairs_invalid_argument)?;
    let opts = PlotRenderOptions::default();
    let plot_index_out = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let plot_index_slot = std::rc::Rc::clone(&plot_index_out);
    let figure_handle = crate::builtins::plotting::current_figure_handle();
    let mut plots = Some(plots);
    work.check()?;
    let render_result = render_active_plot(BUILTIN_NAME, opts, move |figure, axes| {
        for plot in plots.take().expect("stairs plots consumed once") {
            let plot_index = figure.add_stairs_plot_on_axes(plot, axes);
            plot_index_slot.borrow_mut().push((axes, plot_index));
        }
        Ok(())
    });
    let created = plot_index_out.borrow().clone();
    if created.is_empty() {
        return render_result.map(|_| Vec::new());
    }
    let handles = created
        .into_iter()
        .map(|(axes, plot_index)| {
            crate::builtins::plotting::state::register_stairs_handle(
                figure_handle,
                axes,
                plot_index,
            )
        })
        .collect();
    if let Err(err) = render_result {
        if crate::builtins::plotting::state::presentation_unavailable(&err) {
            return Ok(handles);
        }
        return Err(map_stairs_internal(err));
    }
    Ok(handles)
}

fn build_stairs_plot(
    x: NumericPlotData,
    y: NumericPlotData,
    appearance: &LineAppearance,
    marker_meta: Option<LineMarkerAppearance>,
    label: &str,
) -> BuiltinResult<StairsPlot> {
    if x.len() != y.len() {
        return Err(plotting_error(
            BUILTIN_NAME,
            "stairs: X and Y inputs must share the same length",
        ));
    }
    if x.len() < 2 {
        return Err(plotting_error(
            BUILTIN_NAME,
            "stairs: inputs must contain at least two elements",
        ));
    }
    let mut plot = StairsPlot::new_with_source(x, y)
        .map_err(|e| plotting_error(BUILTIN_NAME, format!("stairs: {e}")))?
        .with_style(appearance.color, appearance.line_width)
        .with_label(label);
    plot.set_line_style(appearance.line_style);
    apply_stairs_marker_metadata(&mut plot, marker_meta);
    if let Some(visible) = appearance.visible {
        plot.set_visible(visible);
    }
    Ok(plot)
}

fn infer_stairs_x_from_y(y: &Value) -> BuiltinResult<Value> {
    StairsInput::implicit_x(y, BUILTIN_NAME, 1)
}

async fn build_stairs_gpu_plot(
    name: &'static str,
    x: &GpuTensorHandle,
    y: &GpuTensorHandle,
    appearance: &LineAppearance,
    marker_meta: Option<LineMarkerAppearance>,
    label: &str,
) -> BuiltinResult<Option<StairsPlot>> {
    let mut gpu_exports = super::gpu_helpers::GpuBufferExports::default();
    if runmat_accelerate_api::handle_precision(x) != runmat_accelerate_api::handle_precision(y) {
        return Ok(None);
    }
    let (Some(x_ref), Some(y_ref)) = (gpu_exports.export(x, name)?, gpu_exports.export(y, name)?)
    else {
        return Ok(None);
    };
    let context = super::gpu_helpers::ensure_shared_wgpu_context(name)?;

    if x_ref.len < 2 {
        return Err(plotting_error(
            name,
            format!("{name}: inputs must contain at least two elements"),
        ));
    }
    if x_ref.len != y_ref.len {
        return Err(plotting_error(
            name,
            format!("{name}: X and Y inputs must have identical lengths"),
        ));
    }
    if x_ref.precision != y_ref.precision {
        return Ok(None);
    }

    let len_u32 = u32::try_from(x_ref.len).map_err(|_| {
        plotting_error(name, format!("{name}: point count exceeds supported range"))
    })?;
    let scalar = ScalarType::from_is_f64(x_ref.precision == ProviderPrecision::F64);

    let inputs = StairsGpuInputs {
        x_buffer: x_ref.clone().into(),
        y_buffer: y_ref.clone().into(),
        len: len_u32,
        scalar,
    };
    let params = StairsGpuParams {
        color: appearance.color,
    };

    let gpu_vertices = context
        .access
        .with_shared(|emission| {
            runmat_plot::gpu::stairs::pack_vertices_from_xy(emission, &inputs, &params)
        })
        .map_err(|error| error.to_string())
        .and_then(|result| result)
        .map_err(|e| plotting_error(name, format!("{name}: failed to build GPU vertices: {e}")))?;

    let marker_gpu = if let Some(marker) = marker_meta.clone() {
        let marker_inputs = MarkerGpuInputs {
            x_buffer: x_ref.clone().into(),
            y_buffer: y_ref.clone().into(),
            len: len_u32,
            scalar,
        };
        let marker_params = MarkerGpuParams {
            color: marker.face_color,
            half_width_px: 0.0,
            viewport_width_px: 1.0,
            viewport_height_px: 1.0,
            x_min: 0.0,
            x_span: 1.0,
            y_min: 0.0,
            y_span: 1.0,
            x_log: false,
            y_log: false,
            line_style: LineStyle::Solid,
            marker_size: marker.size.max(DEFAULT_LINE_MARKER_SIZE),
        };
        Some(
            context
                .access
                .with_shared(|emission| {
                    line::pack_marker_vertices_from_xy(emission, &marker_inputs, &marker_params)
                })
                .map_err(|error| error.to_string())
                .and_then(|result| result)
                .map_err(|e| {
                    plotting_error(
                        name,
                        format!("{name}: failed to build marker vertices: {e}"),
                    )
                })?,
        )
    } else {
        None
    };

    let bounds = gpu_xy_bounds_async(x, y, "stairs").await?;
    let vertex_count = (x_ref.len - 1) * 4;
    let mut plot =
        StairsPlot::from_gpu_buffer(appearance.color, gpu_vertices, vertex_count, bounds)
            .with_style(appearance.color, appearance.line_width)
            .with_gpu_source_inputs(inputs)
            .with_label(label);
    apply_stairs_marker_metadata(&mut plot, marker_meta);
    plot.set_marker_gpu_vertices(marker_gpu);
    if let Some(visible) = appearance.visible {
        plot.set_visible(visible);
    }
    Ok(Some(plot))
}

fn apply_stairs_marker_metadata(plot: &mut StairsPlot, marker_meta: Option<LineMarkerAppearance>) {
    if let Some(marker) = marker_meta {
        plot.set_marker(Some(marker));
    } else {
        plot.set_marker(None);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use runmat_builtins::STAIRS_DESCRIPTOR;
    fn stairs_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
        futures::executor::block_on(super::stairs_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(args),
        ))
        .map(|handles| super::super::plot::first_line_handle(&handles))
    }
    use crate::builtins::plotting::get::get_builtin;
    use crate::builtins::plotting::state::current_axes_handle_for_figure;
    use crate::builtins::plotting::tests::ensure_plot_test_env;
    use crate::builtins::plotting::{
        clear_figure, clone_figure, configure_subplot, current_figure_handle,
        reset_hold_state_for_run,
    };
    use runmat_value::IntegerStorage;

    fn setup_plot_tests() {
        ensure_plot_test_env();
        reset_hold_state_for_run();
        let _ = clear_figure(None);
    }

    fn tensor_from(data: &[f64]) -> Tensor {
        Tensor::new(data.to_vec(), vec![data.len()]).expect("stairs test vector")
    }

    fn cleared_int_value(storage: IntegerStorage, shape: Vec<usize>) -> Value {
        let tensor = Tensor::new_integer(storage, shape).expect("integer tensor");
        Value::Tensor(tensor)
    }

    #[test]
    fn infer_stairs_x_reads_typed_integer_length_without_mirror() {
        for y in [
            Value::Num(4.0),
            Value::Int(runmat_value::IntValue::U64(9_007_199_254_740_993)),
        ] {
            let Value::Tensor(x) = infer_stairs_x_from_y(&y).expect("scalar implicit axis") else {
                panic!("tensor axis")
            };
            assert_eq!(x.materialize_f64(), vec![1.0]);
        }
        let x = infer_stairs_x_from_y(&cleared_int_value(
            IntegerStorage::I16(vec![4, 5, 6]),
            vec![1, 3],
        ))
        .expect("x");

        let Value::Tensor(x) = x else {
            panic!("expected tensor");
        };
        assert_eq!(x.materialize_f64(), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn stairs_graphics_properties_preserve_wide_integer_source_storage() {
        let _guard = crate::builtins::plotting::tests::lock_plot_registry();
        setup_plot_tests();
        let wide = 9_007_199_254_740_993_u64;
        let handle = stairs_builtin(vec![
            cleared_int_value(IntegerStorage::U64(vec![wide, wide + 2]), vec![1, 2]),
            cleared_int_value(IntegerStorage::I16(vec![-3, 4]), vec![2, 1]),
        ])
        .expect("stairs");
        let Value::Tensor(x) =
            get_builtin(vec![Value::Num(handle), Value::from("XData")]).expect("XData")
        else {
            panic!("expected XData tensor");
        };
        let Value::Tensor(y) =
            get_builtin(vec![Value::Num(handle), Value::from("YData")]).expect("YData")
        else {
            panic!("expected YData tensor");
        };
        assert_eq!(
            x.integer_storage(),
            Some(&IntegerStorage::U64(vec![wide, wide + 2]))
        );
        assert_eq!(y.integer_storage(), Some(&IntegerStorage::I16(vec![-3, 4])));
        assert_eq!(x.shape(), [1, 2]);
        assert_eq!(y.shape(), [2, 1]);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn stairs_requires_matching_lengths() {
        setup_plot_tests();
        let res = stairs_builtin(vec![
            Value::Tensor(tensor_from(&[0.0, 1.0])),
            Value::Tensor(tensor_from(&[0.0])),
        ]);
        assert!(res.is_err());
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn stairs_requires_minimum_length() {
        setup_plot_tests();
        let res = stairs_builtin(vec![
            Value::Tensor(tensor_from(&[0.0])),
            Value::Tensor(tensor_from(&[1.0])),
        ]);
        assert!(res.is_err());
    }

    #[test]
    fn stairs_catalog_infers_host_double_handle() {
        use runmat_types::*;
        let numeric = ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        });
        let input = ValueFact::proven(
            numeric.clone(),
            ShapeFact::from(vec![Some(3), Some(1)]),
            StorageFact::Dense,
        );
        let request = CallRequest {
            arguments: vec![input; 2],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        };
        let result =
            runmat_builtins::infer_catalog_call(&runmat_builtins::STAIRS_CATALOG_ENTRY, &request);
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert_eq!(result.outputs.len(), 1);
        let output = &result.outputs[0];
        assert_eq!(output.kind, numeric);
        assert_eq!(output.shape, ShapeFact::Scalar);
        assert_eq!(output.storage, StorageFact::Dense);
        assert_eq!(output.residency, ResidencyFact::Host);
    }

    #[test]
    fn stairs_accepts_leading_axes_handle() {
        let _guard = crate::builtins::plotting::tests::lock_plot_registry();
        setup_plot_tests();
        configure_subplot(1, 2, 1).unwrap();
        let fig_handle = current_figure_handle();
        let ax = current_axes_handle_for_figure(fig_handle).unwrap();
        let _ = stairs_builtin(vec![
            Value::Num(ax),
            Value::Tensor(tensor_from(&[0.0, 1.0, 2.0])),
            Value::Tensor(tensor_from(&[1.0, 2.0, 1.5])),
        ]);
        let fig = clone_figure(fig_handle).unwrap();
        assert_eq!(fig.plot_axes_indices(), &[1]);
    }

    #[test]
    fn stairs_ax_y_shorthand_infers_one_based_x_on_target_axes() {
        let _guard = crate::builtins::plotting::tests::lock_plot_registry();
        setup_plot_tests();
        configure_subplot(1, 2, 1).unwrap();
        let fig_handle = current_figure_handle();
        let ax = current_axes_handle_for_figure(fig_handle).unwrap();
        let _ = stairs_builtin(vec![
            Value::Num(ax),
            Value::Tensor(tensor_from(&[2.0, 4.0, 3.0])),
        ])
        .unwrap();
        let fig = clone_figure(fig_handle).unwrap();
        assert_eq!(fig.plot_axes_indices(), &[1]);
        let runmat_plot::plots::PlotElement::Stairs(plot) = fig.plots().next().unwrap() else {
            panic!("expected stairs plot")
        };
        assert_eq!(plot.x, vec![1.0, 2.0, 3.0]);
        assert_eq!(plot.y, vec![2.0, 4.0, 3.0]);
    }

    #[test]
    fn stairs_y_shorthand_infers_one_based_x() {
        let _guard = crate::builtins::plotting::tests::lock_plot_registry();
        setup_plot_tests();
        let _ = stairs_builtin(vec![Value::Tensor(tensor_from(&[2.0, 4.0, 3.0]))]).unwrap();
        let fig = clone_figure(current_figure_handle()).unwrap();
        let plot = fig.plots().next().unwrap();
        let runmat_plot::plots::PlotElement::Stairs(plot) = plot else {
            panic!("expected stairs plot")
        };
        assert_eq!(plot.x, vec![1.0, 2.0, 3.0]);
        assert_eq!(plot.y, vec![2.0, 4.0, 3.0]);
    }

    #[test]
    fn stairs_y_with_line_spec_and_name_value_options() {
        let _guard = crate::builtins::plotting::tests::lock_plot_registry();
        setup_plot_tests();
        let _ = stairs_builtin(vec![
            Value::Tensor(tensor_from(&[2.0, 4.0, 3.0])),
            Value::from("r--"),
            Value::from("LineWidth"),
            Value::Num(2.0),
        ])
        .unwrap();
        let fig = clone_figure(current_figure_handle()).unwrap();
        let plot = fig.plots().next().unwrap();
        let runmat_plot::plots::PlotElement::Stairs(plot) = plot else {
            panic!("expected stairs plot")
        };
        assert_eq!(plot.x, vec![1.0, 2.0, 3.0]);
        assert_eq!(plot.y, vec![2.0, 4.0, 3.0]);
        assert_eq!(plot.line_width, 2.0);
    }

    #[test]
    fn stairs_descriptor_signatures_cover_supported_forms() {
        let labels: Vec<&str> = STAIRS_DESCRIPTOR
            .signatures
            .iter()
            .map(|sig| sig.label)
            .collect();
        assert!(labels.contains(&"h = stairs(Y)"));
        assert!(labels.contains(&"h = stairs(X, Y)"));
        assert!(labels.contains(&"h = stairs(X, Y, Name, Value, ...)"));
        assert!(labels.contains(&"h = stairs(ax, Y)"));
        assert!(labels.contains(&"h = stairs(ax, X, Y)"));
        assert!(labels.contains(&"h = stairs(ax, X, Y, Name, Value, ...)"));
    }

    #[test]
    fn stairs_missing_input_uses_stable_identifier() {
        let _guard = crate::builtins::plotting::tests::lock_plot_registry();
        setup_plot_tests();
        let err = stairs_builtin(vec![]).expect_err("missing args should fail");
        assert_eq!(err.identifier(), STAIRS_ERROR_INVALID_ARGUMENT.identifier);
    }
}
