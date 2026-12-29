//! Plot binary linkage rows in merge order. Original observation numbers,
//! displayed leaf numbers and tick positions are deliberately separate.
use super::{
    coordinate_admission::CoordinateWork,
    op_common::text::{map_figure_error, split_axes_target_deferred, value_as_text_lines},
    patch::numeric_tensor_for_plot,
    plot::build_line_plot_for_builtin,
    plotting_error,
    properties::{resolve_plot_handle, PlotHandle},
    state,
    style::{value_as_string, LineAppearance, MarkerAppearance, MarkerColor, MarkerKind},
};
use crate::{call::FunctionArgumentView, BuiltinResult};
use glam::Vec4;
use runmat_plot::plots::{figure::YDirection, LinePlot, LineStyle};
use runmat_value::{ObjectArray, Tensor, Value};

const NAME: &str = "dendrogram";
fn invalid(message: impl std::fmt::Display) -> crate::RuntimeError {
    plotting_error(NAME, format!("dendrogram: {message}"))
}

fn number(v: &Value) -> BuiltinResult<f64> {
    let t = numeric_tensor_for_plot(v.clone(), NAME)?;
    if t.len() != 1 {
        return Err(invalid("expected a numeric scalar"));
    }
    Ok(t.materialize_f64()[0])
}

fn flag(v: &Value) -> BuiltinResult<bool> {
    if let Value::Bool(b) = v {
        return Ok(*b);
    }
    match number(v)? {
        0. => Ok(false),
        1. => Ok(true),
        _ => Err(invalid("expected 0 or 1")),
    }
}

fn index(value: f64, count: usize) -> BuiltinResult<usize> {
    if value >= 1. && value <= count as f64 && value.fract() == 0. {
        Ok(value as usize - 1)
    } else {
        Err(invalid(format!(
            "expected an integer index from 1 to {count}"
        )))
    }
}

fn indices(value: &Value, n: usize) -> BuiltinResult<Vec<usize>> {
    let t = numeric_tensor_for_plot(value.clone(), NAME)?;
    if t.len() != n || !matches!(t.shape(), [_] | [1, _] | [_, 1]) {
        return Err(invalid("expected one index per observation in a vector"));
    }
    t.materialize_f64().iter().map(|&v| index(v, n)).collect()
}

struct Options {
    leaves: usize,
    horizontal: bool,
    reverse: bool,
    reorder: Option<Vec<usize>>,
    check_crossing: bool,
    labels: Option<Vec<String>>,
    threshold: Option<f64>,
    clusters: Option<Vec<usize>>,
    markers: bool,
    cut: bool,
    parent: Option<state::FigureHandle>,
}

impl Options {
    fn parse(mut args: FunctionArgumentView<'_>, n: usize, max: f64) -> BuiltinResult<Self> {
        let token = |v: &Value| {
            value_as_string(v)
                .ok()
                .flatten()
                .map(|s| s.to_ascii_lowercase())
                .ok_or_else(|| invalid("expected text"))
        };
        let mut opts = Self {
            leaves: n.min(30),
            horizontal: false,
            reverse: false,
            reorder: None,
            check_crossing: true,
            labels: None,
            threshold: None,
            clusters: None,
            markers: false,
            cut: false,
            parent: None,
        };
        if let Some((p, rest)) = args.split_first() {
            if !matches!(
                p,
                Value::CharArray(_) | Value::String(_) | Value::StringArray(_)
            ) {
                let limit = number(p)?;
                if limit < 0. || limit.fract() != 0. {
                    return Err(invalid("P must be a nonnegative integer"));
                }
                opts.leaves = if limit == 0. {
                    n
                } else {
                    n.min(limit as usize)
                };
                args = rest;
            }
        }
        while let Some((key, rest)) = args.split_first() {
            let (v, next) = rest
                .split_first()
                .ok_or_else(|| invalid("expected a value for each option"))?;
            args = next;
            match token(key)?.as_str() {
                "orientation" => {
                    (opts.horizontal, opts.reverse) = match token(v)?.as_str() {
                        "top" => (false, false),
                        "bottom" => (false, true),
                        "left" => (true, true),
                        "right" => (true, false),
                        _ => return Err(invalid("Orientation must be top, bottom, left or right")),
                    };
                }
                "reorder" => opts.reorder = Some(indices(v, n)?),
                "checkcrossing" => opts.check_crossing = flag(v)?,
                "showmarkers" => opts.markers = flag(v)?,
                "showcut" => opts.cut = flag(v)?,
                "colorthreshold" => {
                    let threshold = if matches!(token(v).as_deref(), Ok("default")) {
                        0.7 * max
                    } else {
                        number(v)?
                    };
                    if threshold.is_nan() {
                        return Err(invalid("invalid ColorThreshold"));
                    }
                    opts.threshold = Some(threshold);
                }
                "clusterindices" => {
                    let groups = indices(v, n)?;
                    let mut used = vec![false; n];
                    for &g in &groups {
                        used[g] = true;
                    }
                    if used.iter().skip_while(|&&x| x).any(|&x| x) {
                        return Err(invalid("cluster numbers must be consecutive starting at 1"));
                    }
                    opts.clusters = Some(groups);
                }
                "labels" => {
                    let labels = value_as_text_lines(v)
                        .map_err(invalid)?
                        .filter(|l| l.len() == n)
                        .ok_or_else(|| invalid("expected one text label per observation"))?;
                    opts.labels = Some(labels);
                }
                "parent" => {
                    let PlotHandle::Figure(figure) = resolve_plot_handle(v, NAME)? else {
                        return Err(invalid("expected a parent figure"));
                    };
                    opts.parent = Some(figure);
                }
                other => return Err(invalid(format!("unknown option {other}"))),
            }
        }
        Ok(opts)
    }
}

struct Merge {
    children: [usize; 2],
    height: f64,
}
struct Tree {
    merges: Vec<Merge>,
    max: f64,
}

impl Tree {
    fn read(t: &Tensor) -> BuiltinResult<Self> {
        let &[rows, 3] = t.shape() else {
            return Err(invalid("expected a three-column linkage matrix"));
        };
        if rows == 0 {
            return Err(invalid("expected at least one merge"));
        }
        let data = t.materialize_f64();
        let n = rows + 1;
        let mut used = vec![false; 2 * rows];
        let mut first: Vec<_> = (0..n).collect();
        let mut merges = Vec::with_capacity(rows);
        let mut max = 0.0_f64;
        for i in 0..rows {
            let mut children = [index(data[i], n + i)?, index(data[rows + i], n + i)?];
            for &id in &children {
                if std::mem::replace(&mut used[id], true) {
                    return Err(invalid("a linkage node cannot be merged twice"));
                }
            }
            if first[children[0]] > first[children[1]] {
                children.swap(0, 1);
            }
            first.push(first[children[0]]);
            let height = data[2 * rows + i];
            if !height.is_finite() || height < 0. {
                return Err(invalid("linkage heights must be finite and nonnegative"));
            }
            max = max.max(height);
            merges.push(Merge { children, height });
        }
        Ok(Self { merges, max })
    }

    // Start with the last P-1 merges. Propagate their leaf roots down to
    // observations in one reverse pass, including in very deep, skewed trees.
    fn layout(&self, opts: &Options) -> BuiltinResult<Layout> {
        let n = self.merges.len() + 1;
        let hidden = n - opts.leaves;
        let mut roots: Vec<_> = (0..n + hidden).collect();
        for i in (0..hidden).rev() {
            for &child in &self.merges[i].children {
                roots[child] = roots[n + i];
            }
        }
        let mut leaves = Vec::with_capacity(opts.leaves);
        let mut leaf_id = vec![usize::MAX; roots.len()];
        let mut map = Vec::with_capacity(n);
        for &root in &roots[..n] {
            if leaf_id[root] == usize::MAX {
                leaf_id[root] = leaves.len();
                leaves.push(root);
            }
            map.push(leaf_id[root]);
        }
        let mut order = Vec::with_capacity(opts.leaves);
        if let Some(indices) = &opts.reorder {
            let mut seen = vec![false; n];
            for &id in indices {
                if std::mem::replace(&mut seen[id], true) {
                    return Err(invalid("Reorder must be a permutation"));
                }
                if order.last() != Some(&map[id]) {
                    order.push(map[id]);
                }
            }
            if order.len() != leaves.len() {
                return Err(invalid(
                    "Reorder separates observations in a collapsed leaf",
                ));
            }
        } else {
            let mut stack = vec![2 * n - 2];
            while let Some(id) = stack.pop() {
                if id < n + hidden {
                    order.push(leaf_id[id]);
                } else {
                    let [a, b] = self.merges[id - n].children;
                    stack.extend([b, a]);
                }
            }
        }
        let mut positions = vec![0.; 2 * n - 1];
        let mut spans = vec![(0, 0); 2 * n - 1];
        let mut labels = Vec::with_capacity(leaves.len());
        for (pos, &id) in order.iter().enumerate() {
            let root = leaves[id];
            positions[root] = (pos + 1) as f64;
            spans[root] = (pos, pos);
            labels.push(match &opts.labels {
                Some(labels) if root < n => labels[root].clone(),
                Some(_) => String::new(),
                None => (id + 1).to_string(),
            });
        }
        let mut crossing = false;
        for (i, merge) in self.merges.iter().enumerate().skip(hidden) {
            let [a, b] = merge.children;
            let ((al, ar), (bl, br)) = (spans[a], spans[b]);
            crossing |= ar + 1 != bl && br + 1 != al;
            spans[n + i] = (al.min(bl), ar.max(br));
            positions[n + i] = (positions[a] + positions[b]) * 0.5;
        }
        if crossing && opts.check_crossing {
            crate::warnings::emit(crate::warnings::WarningRequest {
                builtin: NAME,
                identifier: "RunMat:dendrogram:CrossingBranches",
                message: "The specified leaf order causes crossing branches.",
                show_identifier: true,
            })?;
        }
        Ok(Layout {
            order,
            map,
            positions,
            leaves,
            labels,
        })
    }
}
struct Layout {
    order: Vec<usize>,
    map: Vec<usize>,
    positions: Vec<f64>,
    leaves: Vec<usize>,
    labels: Vec<String>,
}

impl Tree {
    // A branch inherits a group only if all its descendants belong to it.
    fn groups(&self, opts: &Options) -> (Vec<Option<usize>>, Option<f64>) {
        let n = self.merges.len() + 1;
        let mut groups = vec![None; 2 * n - 1];
        if let Some(ids) = &opts.clusters {
            for (dst, &id) in groups.iter_mut().zip(ids) {
                *dst = Some(id);
            }
            let (mut lower, mut upper) = (0.0_f64, f64::INFINITY);
            for (i, m) in self.merges.iter().enumerate() {
                let [a, b] = m.children;
                if groups[a].is_some() && groups[a] == groups[b] {
                    groups[n + i] = groups[a];
                    lower = lower.max(m.height);
                } else {
                    upper = upper.min(m.height);
                }
            }
            let cut =
                (upper.is_finite() && lower <= upper).then_some(lower + (upper - lower) * 0.5);
            return (groups, cut);
        }
        let cut = opts.threshold.filter(|&v| v > 0. && v < self.max);
        if let Some(limit) = cut {
            let mut next = 0;
            for (i, m) in self.merges.iter().enumerate().rev() {
                if m.height < limit {
                    let id = *groups[n + i].get_or_insert_with(|| {
                        next += 1;
                        next - 1
                    });
                    for &child in &m.children {
                        if child >= n && self.merges[child - n].height < limit {
                            groups[child] = Some(id);
                        }
                    }
                }
            }
        }
        (groups, cut)
    }

    fn lines(
        &self,
        opts: &Options,
        layout: &Layout,
        work: &CoordinateWork<'_>,
    ) -> BuiltinResult<Vec<LinePlot>> {
        let n = self.merges.len() + 1;
        let hidden = n - opts.leaves;
        let (groups, cut) = self.groups(opts);
        let palette = super::colororder::parse_color_order(&Value::from("gem12"))?;
        let count = groups.iter().flatten().max().map_or(0, |&i| i + 1);
        let black = Vec4::new(0., 0., 0., 1.);
        let color = |id: usize| {
            if count <= palette.len() {
                palette[id]
            } else {
                let (r, g, b) = crate::builtins::image::color::hsv2rgb::hsv_to_rgb_unit(
                    id as f64 / count as f64,
                    1.,
                    1.,
                );
                Vec4::new(r as f32, g as f32, b as f32, 1.)
            }
        };
        let mut lines = Vec::new();
        let mut push = |x, y, style| {
            let (x, y) = if opts.horizontal { (y, x) } else { (x, y) };
            let mut line = build_line_plot_for_builtin(NAME, x, y, "", &style)?;
            line.label = None;
            lines.push(line);
            Ok::<_, crate::RuntimeError>(())
        };
        let height = |node: usize| {
            if node < n + hidden {
                0.
            } else {
                self.merges[node - n].height
            }
        };
        for (i, m) in self.merges.iter().enumerate().skip(hidden) {
            if i % 1024 == 0 {
                work.check()?;
            }
            let [a, b] = m.children;
            let (x, y) = (layout.positions[a], layout.positions[b]);
            let default = if count == 0 { palette[0] } else { black };
            push(
                vec![x, x, y, y],
                vec![height(a), m.height, m.height, height(b)],
                LineAppearance {
                    color: groups[n + i].map_or(default, color),
                    ..Default::default()
                },
            )?;
        }
        if let Some(y) = cut.filter(|_| opts.cut) {
            push(
                vec![0.5, opts.leaves as f64 + 0.5],
                vec![y, y],
                LineAppearance {
                    color: black,
                    line_style: LineStyle::Dashed,
                    ..Default::default()
                },
            )?;
        }
        if opts.markers {
            for &root in &layout.leaves {
                let fill = groups[root]
                    .filter(|_| opts.clusters.is_some())
                    .map_or(MarkerColor::None, |id| MarkerColor::Color(color(id)));
                push(
                    vec![layout.positions[root]],
                    vec![0.],
                    LineAppearance {
                        color: black,
                        line_style: LineStyle::None,
                        marker: Some(MarkerAppearance {
                            kind: MarkerKind::Circle,
                            size: None,
                            edge_color: MarkerColor::Color(black),
                            face_color: fill,
                        }),
                        ..Default::default()
                    },
                )?;
            }
        }
        Ok(lines)
    }
}

fn output_vector(values: Vec<usize>, row: bool) -> BuiltinResult<Value> {
    let n = values.len();
    let shape = if row { vec![1, n] } else { vec![n, 1] };
    Tensor::new(values.into_iter().map(|v| (v + 1) as f64).collect(), shape)
        .map(Value::Tensor)
        .map_err(invalid)
}

#[runmat_macros::runtime_builtin(
    name = "dendrogram",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::dendrogram"
)]
pub async fn dendrogram_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    let count = crate::output_count::current_output_count().unwrap_or(1);
    if count > 3 {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:plotting:TooManyOutputs",
            "dendrogram: expected at most three outputs",
        ));
    }
    let _scope = runtime.as_ref().map(|r| r.enter());
    let work = CoordinateWork::admit(runtime.as_ref(), NAME)?;
    let split = split_axes_target_deferred(NAME, args.view())?;
    let (data, rest) = split
        .rest
        .split_first()
        .ok_or_else(|| invalid("expected a linkage matrix"))?;
    let tree = Tree::read(&numeric_tensor_for_plot(data.clone(), NAME)?)?;
    let opts = Options::parse(rest, tree.merges.len() + 1, tree.max)?;
    let target = match (split.target, opts.parent) {
        (Some(_), Some(_)) => return Err(invalid("specify either axes or Parent")),
        (_, Some(figure)) => {
            let axes = state::current_axes_handle_for_figure(figure)
                .map_err(|e| map_figure_error(NAME, e))?;
            Some(state::decode_axes_handle(axes).map_err(|e| map_figure_error(NAME, e))?)
        }
        (target, None) => target,
    };
    let layout = tree.layout(&opts)?;
    let lines = tree.lines(&opts, &layout, &work)?;
    let ticks = (1..=opts.leaves).map(|i| i as f64).collect();
    let labels = layout.labels;
    let mut location = None;
    work.check()?;
    if let Some((figure, index)) = target {
        state::select_axes_for_figure(figure, index).map_err(|e| map_figure_error(NAME, e))?;
    }
    let figure = state::current_figure_handle();
    let result = state::render_active_plot(NAME, state::PlotRenderOptions::default(), |f, axes| {
        let indices: Vec<_> = lines
            .into_iter()
            .map(|line| f.add_line_plot_on_axes(line, axes))
            .collect();
        location = Some((axes, indices));
        let limit = Some((0.5, opts.leaves as f64 + 0.5));
        let direction = if opts.reverse {
            YDirection::Reverse
        } else {
            YDirection::Normal
        };
        if opts.horizontal {
            f.set_axes_limits(axes, None, limit);
            f.set_axes_ticks(axes, None, Some(ticks));
            f.set_axes_tick_labels(axes, None, Some(labels));
            f.update_axes_ruler_style(axes, |style| style.x_direction = direction);
            f.set_axes_y_direction(axes, YDirection::Normal);
        } else {
            f.set_axes_limits(axes, limit, None);
            f.set_axes_ticks(axes, Some(ticks), None);
            f.set_axes_tick_labels(axes, Some(labels), None);
            f.update_axes_ruler_style(axes, |style| style.x_direction = YDirection::Normal);
            f.set_axes_y_direction(axes, direction);
        }
        Ok(())
    });
    if let Err(err) = result {
        if !state::presentation_unavailable(&err) {
            return Err(err);
        }
    }
    let (axes, indices) = location.ok_or_else(|| invalid("could not attach lines to axes"))?;
    let ids: Vec<_> = indices
        .into_iter()
        .map(|i| state::register_line_handle(figure, axes, i))
        .collect();
    let (branches, annotations) = ids.split_at(opts.leaves - 1);
    let class = runmat_types::standard::GRAPHICS_LINE;
    state::chart_objects(class, NAME, annotations, runtime.as_ref(), true)?;
    let handles = match state::chart_objects(class, NAME, branches, runtime.as_ref(), true)? {
        Some(value) => value,
        None => Value::ObjectArray(ObjectArray::empty(class, vec![0, 1]).map_err(invalid)?),
    };
    if count == 1 {
        return work.finish(Ok(handles));
    }
    let mut out = vec![handles];
    if count >= 2 {
        out.push(output_vector(layout.map, false)?);
    }
    if count >= 3 {
        out.push(output_vector(layout.order, true)?);
    }
    work.finish(Ok(crate::output_count::output_list_with_padding(
        count, out,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::common::test_support::builtin_arguments;
    use crate::builtins::plotting::{
        clear_figure, reset_hold_state_for_run,
        tests::{ensure_plot_test_env, lock_plot_registry},
    };
    use futures::executor::block_on;

    fn tree() -> Tensor {
        // First join 1 and 3. Next join 2 and 4, then join the two pairs.
        Tensor::new(vec![1., 2., 5., 3., 4., 6., 1., 2., 4.], vec![3, 3]).unwrap()
    }

    #[test]
    fn collapsed_leaf_keeps_its_identity_in_a_reordered_horizontal_tree() {
        let _guard = lock_plot_registry();
        ensure_plot_test_env();
        reset_hold_state_for_run();
        let _ = clear_figure(None);
        let _out = crate::output_count::push_output_count(Some(3)).unwrap();
        let args = builtin_arguments(vec![
            Value::Tensor(tree()),
            Value::Num(3.),
            Value::from("Reorder"),
            Value::Tensor(Tensor::new(vec![4., 2., 1., 3.], vec![1, 4]).unwrap()),
            Value::from("Orientation"),
            Value::from("left"),
            Value::from("ColorThreshold"),
            Value::from("default"),
            Value::from("ShowCut"),
            Value::Bool(true),
            Value::from("ShowMarkers"),
            Value::Bool(true),
        ]);
        let out = block_on(dendrogram_builtin(crate::context::legacy::active(), args)).unwrap();
        let Value::OutputList(values) = out else {
            panic!("three outputs expected")
        };
        assert_eq!(values.len(), 3);
        assert!(matches!(&values[0],Value::ObjectArray(handles) if handles.shape()==[2,1]));
        assert_eq!(
            values[1],
            Value::Tensor(Tensor::new(vec![1., 2., 1., 3.], vec![4, 1]).unwrap())
        );
        assert_eq!(
            values[2],
            Value::Tensor(Tensor::new(vec![3., 2., 1.], vec![1, 3]).unwrap())
        );
    }

    #[test]
    fn linkage_numbering_and_reorder_obey_the_visible_tree() {
        let t = Tree::read(&tree()).unwrap();
        let mut opts = Options::parse(FunctionArgumentView::from_slice(&[]), 4, t.max).unwrap();
        let layout = t.layout(&opts).unwrap();
        assert_eq!(layout.order, [0, 2, 1, 3]);
        assert_eq!(layout.positions, [1., 3., 2., 4., 1.5, 3.5, 2.5]);
        opts.threshold = Some(3.);
        assert_eq!(t.groups(&opts).0[4..], [Some(1), Some(0), None]);
        opts.clusters = Some(vec![0, 1, 0, 1]);
        assert_eq!(t.groups(&opts).0[4..], [Some(0), Some(1), None]);
        opts.leaves = 3;
        opts.reorder = Some(vec![0, 1, 2, 3]);
        assert!(t.layout(&opts).is_err());
        opts.reorder = Some(vec![0, 2, 1, 1]);
        assert!(t.layout(&opts).is_err());
        for link in [1., 5., 0., 1.5, f64::NAN] {
            let malformed = Tensor::new(vec![1., 2., link, 4., 1., 2.], vec![2, 3]).unwrap();
            assert!(Tree::read(&malformed).is_err());
        }
    }
}
