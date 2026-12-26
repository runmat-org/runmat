use super::*;
use crate::builtins::plotting::{
    plotting_error,
    state::{chart_objects, BoxChartData},
    style::{parse_color_value, LineStyleParseOptions},
};

use crate::builtins::table;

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
    let tabular = args.first().is_some_and(table::is_table_value);
    let table = if tabular { args.pop_front() } else { None };
    let prefix = if args.len().is_multiple_of(2) { 2 } else { 1 };
    if args.len() < prefix {
        return Err(error("supply sample data or table variable selectors"));
    }
    let group = if prefix == 2 { args.pop_front() } else { None };
    let y = args.pop_front().expect("checked sample argument");
    let series = match table {
        Some(Value::Object(object)) => {
            let names = table::table_variable_names_from_object(&object)?;
            let columns = table::table_variables_ref(&object)?
                .ok_or_else(|| error("missing table columns"))?;
            let select = |selector: &Value| -> BuiltinResult<Vec<String>> {
                let selected =
                    table::parse_variable_selector_for_object(Some(selector), &object, &names)?;
                if selected.is_empty() {
                    return Err(error("select at least one table variable"));
                }
                Ok(selected)
            };
            let ys = select(&y)?;
            let xs = group.as_ref().map(select).transpose()?.unwrap_or_default();
            if xs.len() > 1 && ys.len() > 1 && xs.len() != ys.len() {
                return Err(error(
                    "select equal numbers of variables or one shared variable",
                ));
            }
            let column = |name: &String| {
                columns
                    .fields
                    .get(name)
                    .cloned()
                    .ok_or_else(|| error("missing table variable"))
            };
            let mut rows = Vec::new();
            for i in 0..ys.len().max(xs.len()) {
                let name = &ys[i % ys.len()];
                let group = if xs.is_empty() {
                    None
                } else {
                    Some(column(&xs[i % xs.len()])?)
                };
                rows.push((group, column(name)?, Some(name.clone())));
            }
            rows
        }
        _ => vec![(group, y, None)],
    };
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
    // Prepare all series before changing the active axes.
    let mut charts = Vec::with_capacity(series.len());
    for (i, (group, y, label)) in series.into_iter().enumerate() {
        let mut work = cooperation::BoxplotCooperation::new(runtime);
        ensure_sample_group_extensions(&y, group.as_ref(), &mut work).await?;
        admission::admit_host_visible(&y, group.as_ref(), &mut work).await?;
        let y = gather_value(y).await?;
        let samples = Tensor::try_from(&y).map_err(|_| error("expected numeric samples"))?;
        if label.is_some() && samples.cols() != 1 {
            return Err(error("select a single-column sample variable"));
        }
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
        if groups.is_none() {
            if let Some(name) = label {
                for slot in &mut layout.slots {
                    slot.label = name.clone();
                    slot.key.clear();
                    slot.position = (i + 1) as f64;
                    if let Some(index) = slot.box_index {
                        layout.boxes[index].position = slot.position;
                    }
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
        charts.push((prepared, data));
    }
    apply_axes_target(target, CHART)?;
    let ids = plot::publish_charts(charts, &options)?;
    chart_objects(
        runmat_types::standard::GRAPHICS_BOX_CHART,
        CHART,
        &ids,
        runtime,
        true,
    )?
    .ok_or_else(|| error("expected a live box chart"))
}
