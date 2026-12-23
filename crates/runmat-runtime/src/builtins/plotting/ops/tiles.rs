//! Fixed-size tiled chart layouts backed by the ordinary subplot registry.
use super::{op_common::cmd_parsing::scalar_from_value, state};
use crate::{call::BuiltinArguments, context::RuntimeContext, BuiltinResult, RuntimeError};
use runmat_macros::runtime_builtin;
use runmat_value::{Tensor, UnboundedObjectBuilder, Value};
const CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("matlab.graphics.layout.TiledChartLayout");
fn invalid(detail: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("Chart layout: {detail}"))
        .with_identifier("RunMat:graphics:InvalidLayout")
        .build()
}
fn positive(v: &Value) -> BuiltinResult<u32> {
    u32::try_from(scalar_from_value(v, "tiledlayout")?).map_err(invalid)
}
fn layout_id(v: &Value) -> BuiltinResult<Option<u32>> {
    match v {
        Value::Object(obj) if obj.class_name().is(CLASS) => obj
            .properties()
            .get("__runmat_layout_id")
            .ok_or_else(|| invalid("missing layout identity"))
            .and_then(positive)
            .map(Some),
        _ => Ok(None),
    }
}
#[runtime_builtin(
    name = "tiledlayout",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::tiles"
)]
pub fn tiledlayout_builtin(
    runtime: Option<RuntimeContext>,
    rows: Value,
    columns: Value,
) -> BuiltinResult<Value> {
    let entry = &runmat_builtins::TILEDLAYOUT_CATALOG_ENTRY;
    crate::output_count::validate_fixed_outputs(
        entry.descriptor,
        &entry.descriptor.errors[1],
        "tiledlayout",
    )?;
    let rows = positive(&rows)?;
    let cols = positive(&columns)?;
    if !matches!(rows.checked_mul(cols), Some(1..=1_000_000)) {
        return Err(invalid("expected between 1 and 1000000 tiles"));
    }
    let property = state::PropertyMutationTarget::alias().with_runtime(runtime.as_ref());
    let grid = Tensor::new(vec![rows as f64, cols as f64], vec![1, 2]).map_err(invalid)?;
    let (handle, id) = state::start_tile_layout(&property, rows, cols)?;
    let mut layout = UnboundedObjectBuilder::new(CLASS);
    layout.insert("GridSize".into(), Value::Tensor(grid));
    layout.insert("Parent".into(), Value::Num(handle.as_u32() as f64));
    layout.insert("__runmat_layout_id".into(), Value::Num(id as f64));
    Ok(Value::Object(layout.finish()))
}
#[runtime_builtin(
    name = "nexttile",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::tiles"
)]
pub fn nexttile_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    let entry = &runmat_builtins::NEXTTILE_CATALOG_ENTRY;
    crate::output_count::validate_fixed_outputs(
        entry.descriptor,
        &entry.descriptor.errors[1],
        "nexttile",
    )?;
    let id = args.get(0).map(layout_id).transpose()?.flatten();
    let mut pos = None;
    let mut span = None;
    for arg in args.iter().skip(usize::from(id.is_some())) {
        if let Value::Tensor(t) = arg {
            if t.shape() == [1, 2] && span.is_none() {
                let read = |i| {
                    positive(&Value::Num(
                        crate::builtins::common::tensor::tensor_value_f64(t, i),
                    ))
                };
                span = Some([read(0)?, read(1)?]);
                continue;
            }
        }
        if span.is_some() || pos.is_some() {
            return Err(invalid("expected an optional index followed by a span"));
        }
        pos = Some(positive(arg)?);
    }
    let property = state::PropertyMutationTarget::alias().with_runtime(runtime.as_ref());
    let alias = state::select_tile(&property, id, pos, span.unwrap_or([1, 1])).map_err(invalid)?;
    state::tile_axes_object(alias as u64, runtime.as_ref())
}
#[runtime_builtin(
    name = "exportgraphics",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::plotting::tiles"
)]
pub async fn exportgraphics_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    target: Value,
    filename: Value,
    options: BuiltinArguments,
) -> BuiltinResult<Value> {
    if requested_outputs.unwrap_or(0) > 0 {
        return Err(invalid("exportgraphics has no output"));
    }
    let text = crate::builtins::common::validation::value_text_scalar_string;
    if !text(&filename).is_some_and(|s| s.to_ascii_lowercase().ends_with(".png")) {
        return Err(invalid("expected a PNG file name"));
    }
    let dpi = match options.len() {
        0 => 150,
        2 if text(&options[0]).is_some_and(|s| s.eq_ignore_ascii_case("resolution")) => {
            positive(&options[1])?
        }
        _ => return Err(invalid("expected Resolution and a positive integer")),
    };
    let snapshot = if let Some(id) = layout_id(&target)? {
        let property = state::PropertyMutationTarget::alias().with_runtime(runtime.as_ref());
        let handle = state::tile_figure(&property, id).map_err(invalid)?;
        state::export_scene(&property, handle, None, Some(id)).map_err(invalid)?
    } else {
        capture_target(runtime.as_ref(), "exportgraphics", &target)?
    };
    let values = [
        Value::Num(snapshot.handle.as_u32() as f64),
        filename,
        Value::string("-dpng".to_owned()),
        Value::string(format!("-r{dpi}")),
    ];
    let args = BuiltinArguments::from_borrowed(&values, runtime.as_ref())?;
    super::print::execute_selection(runtime, Some(0), args, Some(snapshot)).await?;
    Ok(Value::output_list(Vec::new()))
}

pub(super) fn capture_target(
    runtime: Option<&RuntimeContext>,
    builtin: &'static str,
    value: &Value,
) -> BuiltinResult<state::ExportScene> {
    use super::properties::{map_figure_error, PlotHandle};
    let bad =
        || crate::builtins::plotting::plotting_error(builtin, "expected a live figure or axes");
    let prepared = super::op_common::axes_target::prepare_graphics_target(runtime, builtin, value)?
        .ok_or_else(bad)?;
    let (handle, axes) = match *prepared.handle() {
        PlotHandle::Figure(handle) => (handle, None),
        PlotHandle::Axes(handle, index) => (handle, Some(index)),
        _ => return Err(bad()),
    };
    state::export_scene(prepared.authority(), handle, axes, None)
        .map_err(|e| map_figure_error(builtin, e))
}
