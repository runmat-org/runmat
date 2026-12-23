use super::*;
use crate::builtins::plotting::{
    plotting_error,
    state::{chart_objects, BoxChartData},
    style::{parse_color_value, LineStyleParseOptions},
};

const CHART: &str = "boxchart";
fn error(message: &str) -> RuntimeError {
    plotting_error(CHART, message)
}

pub(super) async fn create(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if crate::output_count::current_output_count().is_some_and(|n| n > 1) {
        return Err(error("boxchart returns one output"));
    }
    let _sources = args.fork();
    let (target, mut args) = split_leading_axes_arguments(args, CHART)?;
    let prefix = if args.len().is_multiple_of(2) { 2 } else { 1 };
    if runmat_builtins::BOXCHART_DESCRIPTOR
        .option_names(prefix, args.len())
        .is_none()
    {
        return Err(error(
            "supply sample data with optional groups and property pairs",
        ));
    }
    let group = if prefix == 2 { args.pop_front() } else { None };
    let y = args.pop_front().expect("checked sample argument");
    let mut options = BoxplotOptions {
        box_style: BoxStyle::Filled,
        outlier_marker: Some(MarkerStyle::Circle),
        outlier_color: None,
        ..Default::default()
    };
    while let Some(name) = args.pop_front() {
        let value = args.pop_front().expect("paired options");
        match options::text_scalar(&name, "property")?
            .to_ascii_lowercase()
            .as_str()
        {
            "boxwidth" => {
                let width = options::scalar(&value, "BoxWidth")?;
                if !width.is_finite() || width <= 0. {
                    return Err(error("BoxWidth must be positive and finite"));
                }
                options.widths = vec![width];
            }
            "boxfacecolor" => {
                options.box_colors = vec![parse_color_value(
                    &LineStyleParseOptions::generic(CHART),
                    &value,
                )?]
            }
            "orientation" => {
                options.orientation = match options::text_scalar(&value, "Orientation")?
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "horizontal" => Orientation::Horizontal,
                    "vertical" => Orientation::Vertical,
                    _ => return Err(error("expected horizontal or vertical orientation")),
                }
            }
            _ => return Err(error("unsupported boxchart property")),
        }
    }
    let mut work = cooperation::BoxplotCooperation::new(runtime);
    ensure_sample_group_extensions(&y, group.as_ref(), &mut work).await?;
    admission::admit_host_visible(&y, group.as_ref(), &mut work).await?;
    let y = gather_value(y).await?;
    let samples = Tensor::try_from(&y).map_err(|_| error("expected numeric samples"))?;
    let groups = if let Some(group) = group {
        let group = gather_value(group).await?;
        let x = Tensor::try_from(&group).map_err(|_| error("expected numeric groups"))?;
        if (x.rows() > 1 && x.cols() > 1)
            || (samples.rows() > 1 && samples.cols() > 1)
            || tensor::tensor_element_len(&x) != tensor::tensor_element_len(&samples)
        {
            return Err(error(
                "groups and samples must be vectors of the same length",
            ));
        }
        Some(x)
    } else {
        None
    };
    let mut layout = groups::build_box_layout_cooperative(
        y,
        groups.clone().map(Value::Tensor),
        &options,
        &mut work,
    )
    .await?;
    if layout.boxes.is_empty() {
        return Err(error("expected at least one nonmissing sample"));
    }
    // Numeric groups use their own coordinates, including gaps.
    if groups.is_some() {
        for slot in &mut layout.slots {
            let x = match slot.key.as_slice() {
                [KeyAtom::Number(value)] => *value,
                [KeyAtom::Integer(value)] if value.to_i128().abs() <= 9007199254740991 => {
                    value.to_i128() as f64
                }
                _ => {
                    return Err(error(
                        "expected numeric group coordinates representable as doubles",
                    ))
                }
            };
            if !x.is_finite() {
                return Err(error("expected finite group coordinates"));
            }
            slot.position = x;
            if let Some(index) = slot.box_index {
                layout.boxes[index].position = x;
            }
        }
    }
    let prepared = plot::prepare_box_layout_cooperative(&layout, &options, &mut work).await?;
    let data = BoxChartData {
        samples,
        groups,
        width: options.widths[0],
        horizontal: matches!(options.orientation, Orientation::Horizontal),
        face: options.box_colors[0],
    };
    apply_axes_target(target, CHART)?;
    let ids = plot::publish(prepared, &options, Some(data))?;
    chart_objects(
        runmat_types::standard::GRAPHICS_BOX_CHART,
        CHART,
        &ids,
        runtime,
        true,
    )?
    .ok_or_else(|| error("expected a live box chart"))
}
