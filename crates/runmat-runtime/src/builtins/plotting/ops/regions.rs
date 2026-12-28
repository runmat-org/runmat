//! Axes-relative bands for xregion and yregion.
use super::{
    coordinate_admission::CoordinateWork,
    op_common::{annotation_error, apply_axes_target, split_leading_axes_arguments},
    plotting_error, state,
    style::{
        parse_color_value, parse_line_style_name, value_as_bool, value_as_f64, value_as_string,
        LineStyleParseOptions,
    },
};
use crate::{call::BuiltinArguments, context::RuntimeContext, BuiltinResult};
use runmat_builtins::{
    BuiltinCatalogEntry, RegionLayout, XREGION_CATALOG_ENTRY, YREGION_CATALOG_ENTRY,
};
use runmat_macros::runtime_builtin;
use runmat_plot::plots::{ReferenceLine, ReferenceLineOrientation as Orientation};
use runmat_types::standard;
use runmat_value::{Tensor, Value};

#[runtime_builtin(
    name = "xregion",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::regions"
)]
pub fn xregion_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    regions(runtime, args, &XREGION_CATALOG_ENTRY, Orientation::Vertical)
}
#[runtime_builtin(
    name = "yregion",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::regions"
)]
pub fn yregion_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    regions(
        runtime,
        args,
        &YREGION_CATALOG_ENTRY,
        Orientation::Horizontal,
    )
}

fn coordinates(v: &Value, name: &'static str) -> BuiltinResult<Tensor> {
    match v {
        Value::Object(o) if o.is_class(standard::DATETIME) => {
            crate::builtins::datetime::serials_from_datetime_value(v)
        }
        Value::Object(o) if o.is_class(standard::DURATION) => {
            crate::builtins::duration::duration_tensor_from_duration_value(v)
        }
        Value::Object(o) if o.is_class(standard::CATEGORICAL) => {
            match o.properties().get("Codes") {
                Some(Value::Tensor(t)) => Ok(t.clone()),
                _ => Err(plotting_error(name, "missing category coordinates")),
            }
        }
        Value::Tensor(t) => Ok(t.clone()),
        Value::Num(_) | Value::Int(_) => Tensor::try_from(v).map_err(|e| plotting_error(name, e)),
        _ => Err(plotting_error(name, "expected real region coordinates")),
    }
}

fn regions(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
    entry: &'static BuiltinCatalogEntry,
    orientation: Orientation,
) -> BuiltinResult<Value> {
    let name = entry.identity.name;
    crate::output_count::validate_fixed_outputs(
        entry.descriptor,
        &entry.descriptor.errors[1],
        name,
    )?;
    let work = CoordinateWork::admit(runtime.as_ref(), name)?;
    let invalid = |e| annotation_error(name, &entry.descriptor.errors[0], e);
    let (target, args) = split_leading_axes_arguments(args, name).map_err(invalid)?;
    let view = args.view();
    let first = view
        .first()
        .ok_or_else(|| invalid(plotting_error(name, "missing region coordinates")))?;
    // A property tail has even length in both forms.
    let paired = view.len().is_multiple_of(2);
    let a = coordinates(first, name).map_err(invalid)?;
    let b = if paired {
        Some(coordinates(&view[1], name).map_err(invalid)?)
    } else {
        None
    };
    let layout = RegionLayout::parse(a.shape(), b.as_ref().map(|v| v.shape()))
        .map_err(|e| invalid(plotting_error(name, e)))?;
    let a = a.materialize_f64();
    let b = b.as_ref().map(|v| v.materialize_f64());
    let mut template = ReferenceLine::region(orientation, [0., 0.]);
    let mut override_value = false;
    for pair in view.range((if paired { 2 } else { 1 })..)?.chunks_exact(2) {
        let key = value_as_string(&pair[0])
            .ok()
            .flatten()
            .ok_or_else(|| invalid(plotting_error(name, "expected property name")))?
            .to_ascii_lowercase();
        override_value |= key == "value";
        update(&mut template, &key, &pair[1], name).map_err(invalid)?;
    }
    let mut indices = Vec::new();
    indices
        .try_reserve_exact(layout.count())
        .map_err(|e| plotting_error(name, e.to_string()))?;
    work.check()?;
    apply_axes_target(target, name)?;
    let figure_handle = state::current_figure_handle();
    let result =
        state::append_active_plot(name, state::PlotRenderOptions::default(), |figure, axes| {
            for i in 0..layout.count() {
                let mut line = template.clone();
                if !override_value {
                    line.region.as_mut().expect("region template").bounds = match layout {
                        RegionLayout::Rows(n) => [a[i], a[i + n]],
                        RegionLayout::Columns(_) => [a[2 * i], a[2 * i + 1]],
                        RegionLayout::Vectors(_) => [a[i], b.as_ref().expect("paired bounds")[i]],
                    };
                }
                indices.push((axes, figure.add_reference_line_on_axes(line, axes)));
            }
            Ok(())
        });
    if let Err(e) = result {
        if !state::presentation_unavailable(&e) {
            return Err(e);
        }
    }
    let ids: Vec<_> = indices
        .into_iter()
        .map(|(axes, index)| state::register_constant_region_handle(figure_handle, axes, index))
        .collect();
    work.finish(
        state::chart_objects(
            standard::GRAPHICS_CONSTANT_REGION,
            name,
            &ids,
            runtime.as_ref(),
            true,
        )?
        .ok_or_else(|| plotting_error(name, "missing region receiver")),
    )
}

pub(super) fn update(
    line: &mut ReferenceLine,
    key: &str,
    value: &Value,
    name: &'static str,
) -> BuiltinResult<()> {
    let bad = || plotting_error(name, format!("invalid region property or value for {key}"));
    let text = || {
        value_as_string(value)
            .ok()
            .flatten()
            .map(|s| s.to_ascii_lowercase())
            .ok_or_else(bad)
    };
    let scalar = || {
        if matches!(value,Value::Tensor(t) if t.len()!=1) {
            return Err(bad());
        }
        value_as_f64(value)
            .filter(|v| v.is_finite() && (*v as f32).is_finite())
            .ok_or_else(bad)
    };
    let region = line.region.as_mut().ok_or_else(bad)?;
    let opts = LineStyleParseOptions::generic(name);
    match key {
        "value" => {
            let t = coordinates(value, name)?;
            if t.len() != 2 || t.shape().len() > 2 {
                return Err(bad());
            }
            region.bounds.copy_from_slice(&t.materialize_f64());
        }
        "layer" => {
            region.top = match text()?.as_str() {
                "top" => true,
                "bottom" => false,
                _ => return Err(bad()),
            }
        }
        "interceptaxis" => {
            line.orientation = match text()?.as_str() {
                "x" => Orientation::Vertical,
                "y" => Orientation::Horizontal,
                _ => return Err(bad()),
            }
        }
        "facecolor" | "edgecolor" => {
            let none = matches!(text().as_deref(), Ok("none"));
            if key == "facecolor" {
                if !none {
                    let mut color = parse_color_value(&opts, value)?;
                    color.w = line.color.w;
                    line.color = color;
                }
                region.face = !none;
            } else {
                region.edge = if none {
                    None
                } else {
                    Some(parse_color_value(&opts, value)?.truncate().to_array())
                };
            }
        }
        "facealpha" | "edgealpha" => {
            let n = scalar()?;
            if !(0.0..=1.0).contains(&n) {
                return Err(bad());
            }
            if key == "facealpha" {
                line.color.w = n as f32
            } else {
                region.edge_alpha = n as f32
            }
        }
        "linewidth" => {
            let n = scalar()? as f32;
            if n <= 0. {
                return Err(bad());
            }
            line.line_width = n;
        }
        "linestyle" => line.line_style = parse_line_style_name(&opts, &text()?)?,
        "displayname" => {
            line.display_name = Some(value_as_string(value).ok().flatten().ok_or_else(bad)?)
        }
        "visible" => line.visible = value_as_bool(value).ok_or_else(bad)?,
        _ => return Err(bad()),
    }
    Ok(())
}
