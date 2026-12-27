use super::*;
use crate::builtins::plotting::{
    plotting_error,
    state::{chart_objects, BoxChartData, BoxChartGroups},
    style::{parse_color_value, LineStyleParseOptions},
};
use runmat_builtins::{boxchart_prefix, BoxChartOption};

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
    let prefix = boxchart_prefix(args.len())
        .ok_or_else(|| error("supply sample data or table variable selectors"))?;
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
    let mut color_group = None;
    let mut explicit_face = false;
    while let Some(name) = args.pop_front() {
        let value = args.pop_front().expect("paired options");
        match BoxChartOption::parse(&options::text_scalar(&name, "property")?) {
            Some(BoxChartOption::GroupByColor) => {
                if color_group.replace(value).is_some() {
                    return Err(error("specify GroupByColor only once"));
                }
            }
            Some(BoxChartOption::Width) => {
                let width = options::scalar(&value, "BoxWidth")?;
                if !width.is_finite() || width <= 0. {
                    return Err(error("BoxWidth must be positive and finite"));
                }
                options.widths = vec![width];
            }
            Some(BoxChartOption::FaceColor) => {
                explicit_face = true;
                options.box_colors = vec![parse_color_value(
                    &LineStyleParseOptions::generic(CHART),
                    &value,
                )?]
            }
            Some(BoxChartOption::Orientation) => {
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
    let palette = crate::builtins::plotting::state::default_color_order();
    let colors = match color_group {
        Some(value) => Some(gather_value(value).await?),
        None => None,
    };
    for (i, (group, y, label)) in series.into_iter().enumerate() {
        let mut work = cooperation::BoxplotCooperation::new(runtime);
        if value_is_logical_numeric(&y) || group.as_ref().is_some_and(value_is_logical_numeric) {
            return Err(error("samples and position coordinates must be numeric"));
        }
        admission::admit_host_visible(&y, group.as_ref(), &mut work).await?;
        let y = gather_value(y).await?;
        let samples = tensor::value_into_tensor_for(CHART, y)
            .map_err(|_| error("expected numeric samples"))?;
        if label.is_some() && samples.cols() != 1 {
            return Err(error("select a single-column sample variable"));
        }
        if (colors.is_some() || group.is_some()) && samples.rows() > 1 && samples.cols() > 1 {
            return Err(error("grouped samples must be a vector"));
        }
        // Keep declared positions stable when a color partition omits a level.
        let mut positions = std::collections::HashMap::new();
        let groups = if let Some(Value::Object(obj)) = &group {
            let labels = table::categorical_label_view(obj)?;
            if labels.len() != samples.len()
                || labels.shape().len() > 2
                || labels.shape().iter().filter(|&&n| n > 1).count() > 1
            {
                return Err(error(
                    "groups and samples must be vectors of the same length",
                ));
            }
            for (i, name) in table::categorical_categories(obj)?.into_iter().enumerate() {
                positions.insert(name, (i + 1) as f64);
                work.completed(1).await?;
            }
            group
        } else if let Some(value) = group {
            let group = gather_value(value).await?;
            let x = tensor::value_into_tensor_for(CHART, group)
                .map_err(|_| error("expected numeric or categorical group coordinates"))?;
            if (x.rows() > 1 && x.cols() > 1) || x.len() != samples.len() {
                return Err(error(
                    "groups and samples must be vectors of the same length",
                ));
            }
            Some(Value::Tensor(x))
        } else {
            None
        };
        let partitions = match colors.as_ref() {
            Some(value) => color_partitions(value, samples.len(), &mut work).await?,
            None => vec![],
        };
        let count = partitions.len().max(1);
        for index in 0..count {
            let mut style = options.clone();
            let mut samples = samples.clone();
            let mut groups = groups.clone();
            if let Some(rows) = partitions.get(index) {
                samples = select_vector(runtime, samples, rows)?;
                groups = groups
                    .map(|x| match x {
                        Value::Tensor(x) => select_vector(runtime, x, rows).map(Value::Tensor),
                        Value::Object(obj) => table::select_categorical_vector(runtime, &obj, rows),
                        _ => Err(error("expected numeric or categorical coordinates")),
                    })
                    .transpose()?;
                if !explicit_face {
                    style.box_colors = vec![palette[index % palette.len()]];
                }
                style.widths[0] /= count as f64;
            }
            let mut layout = groups::build_box_layout_cooperative(
                Value::Tensor(samples.clone()),
                groups.clone(),
                &style,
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
                        [KeyAtom::Text(name)] => *positions
                            .get(name)
                            .ok_or_else(|| error("unknown category"))?,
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
                if let Some(name) = &label {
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
            // Leave ticks at the group centers and move only the rendered boxes.
            if count > 1 {
                let delta = (index as f64 - (count - 1) as f64 / 2.) * style.widths[0];
                for item in &mut layout.boxes {
                    item.position += delta;
                }
            }
            let prepared = plot::prepare_box_layout_cooperative(&layout, &style, &mut work).await?;
            let groups = match groups {
                None => None,
                Some(Value::Tensor(t)) => Some(BoxChartGroups::Numeric(t)),
                Some(Value::Object(obj)) => Some(BoxChartGroups::Categories(
                    table::CategoricalSnapshot::capture(&obj)?,
                )),
                _ => return Err(error("expected numeric or categorical coordinates")),
            };
            let data = BoxChartData {
                samples,
                groups,
                width: options.widths[0],
                horizontal: matches!(options.orientation, Orientation::Horizontal),
                face: style.box_colors[0],
            };
            charts.push((prepared, data));
        }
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

fn select_vector(
    runtime: Option<&crate::context::RuntimeContext>,
    x: Tensor,
    rows: &[usize],
) -> BuiltinResult<Tensor> {
    let n = x.len();
    let column = Value::Tensor(
        x.reshape(vec![n, 1])
            .map_err(|_| error("invalid vector shape"))?,
    );
    match table::select_rows_in_context(runtime, &column, rows)? {
        Value::Tensor(t) => Ok(t),
        other => tensor::value_into_tensor_for(CHART, other)
            .map_err(|_| error("invalid selected values")),
    }
}

pub(super) async fn color_partitions(
    colors: &Value,
    n: usize,
    work: &mut cooperation::BoxplotCooperation,
) -> BuiltinResult<Vec<Vec<usize>>> {
    let mut partitions = std::collections::BTreeMap::new();
    if let Value::Object(object) = colors {
        let labels = table::categorical_label_view(object)?;
        if labels.len() != n || labels.shape().iter().filter(|&&d| d > 1).count() > 1 {
            return Err(error("GroupByColor must be a vector matching the samples"));
        }
        for i in 0..n {
            if let Some(code) = labels.observation_index_at(i)? {
                partitions
                    .entry(vec![KeyAtom::Number(code as f64)])
                    .or_insert_with(Vec::new)
                    .push(i);
            }
            work.completed(1).await?;
        }
    } else {
        let (r, c) = crate::builtins::common::validation::value_shape_2d(colors);
        if !crate::builtins::common::validation::value_is_vector(colors)?
            || (r != 1 && c != 1)
            || r.checked_mul(c) != Some(n)
        {
            return Err(error("GroupByColor must be a vector matching the samples"));
        }
        if let Value::Cell(cell) = colors {
            for item in cell.data() {
                if !matches!(item,Value::CharArray(a) if a.rows<=1) {
                    return Err(error("color group cells must contain character vectors"));
                }
                work.completed(1).await?;
            }
        }
        let column;
        let colors = match colors {
            Value::CharArray(chars) if chars.rows == 1 => {
                column = Value::CharArray(
                    CharArray::from_code_units(chars.data().to_vec(), n, 1)
                        .map_err(|_| error("invalid color labels"))?,
                );
                &column
            }
            _ => colors,
        };
        let keys = groups::labels::group_labels_cooperative(colors, n, work)
            .await
            .map_err(|err| err.into_runtime())?;
        for (i, key) in keys.into_iter().enumerate() {
            if let Some(key) = key {
                partitions.entry(key).or_insert_with(Vec::new).push(i);
            }
            work.completed(1).await?;
        }
    }
    if partitions.is_empty() {
        return Err(error("no nonmissing color groups"));
    }
    Ok(partitions.into_values().collect())
}
