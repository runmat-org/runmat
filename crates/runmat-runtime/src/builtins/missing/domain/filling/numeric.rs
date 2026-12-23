mod stable;

pub(in crate::builtins::missing::domain) enum Summary {
    Mean,
    Median,
}

pub(super) fn fill_summary_numeric(data: &mut [f64], lines: &FillLines, summary: Summary) {
    for line in lines.iter() {
        if !(0..line.length).any(|offset| data[line.start + offset * line.stride].is_nan()) {
            continue;
        }
        let values = (0..line.length)
            .map(|offset| data[line.start + offset * line.stride])
            .filter(|value| !value.is_nan())
            .collect();
        let replacement = summary_value(values, &summary);
        for offset in 0..line.length {
            let index = line.start + offset * line.stride;
            if data[index].is_nan() {
                data[index] = replacement;
            }
        }
    }
}

pub(in crate::builtins::missing::domain) fn summary_value(
    mut vals: Vec<f64>,
    summary: &Summary,
) -> f64 {
    if vals.is_empty() {
        return f64::NAN;
    }
    match summary {
        Summary::Mean => stable::mean(&vals),
        Summary::Median => {
            let mid = vals.len() / 2;
            let even = vals.len().is_multiple_of(2);
            let (lower, middle, _) = vals.select_nth_unstable_by(mid, f64::total_cmp);
            if even {
                let lower_middle = lower
                    .iter()
                    .copied()
                    .max_by(f64::total_cmp)
                    .expect("a nonempty even sample has a lower median");
                stable::midpoint(lower_middle, *middle)
            } else {
                *middle
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Neighbor {
    Previous,
    Next,
}

pub(super) fn fill_neighbor_numeric(data: &mut [f64], lines: &FillLines, dir: Neighbor) {
    for line in lines.iter() {
        fill_line_numeric(data, line.start, line.length, line.stride, dir);
    }
}

pub(super) fn fill_line_numeric(
    data: &mut [f64],
    start: usize,
    len: usize,
    step: usize,
    dir: Neighbor,
) {
    match dir {
        Neighbor::Previous => {
            let mut last = None;
            for i in 0..len {
                let idx = start + i * step;
                if data[idx].is_nan() {
                    if let Some(value) = last {
                        data[idx] = value;
                    }
                } else {
                    last = Some(data[idx]);
                }
            }
        }
        Neighbor::Next => {
            let mut next = None;
            for i in (0..len).rev() {
                let idx = start + i * step;
                if data[idx].is_nan() {
                    if let Some(value) = next {
                        data[idx] = value;
                    }
                } else {
                    next = Some(data[idx]);
                }
            }
        }
    }
}

pub(super) fn fill_nearest_numeric(data: &mut [f64], lines: &FillLines) {
    for line in lines.iter() {
        fill_nearest_line_numeric(data, line.start, line.length, line.stride);
    }
}

pub(super) fn fill_nearest_line_numeric(data: &mut [f64], start: usize, len: usize, step: usize) {
    let mut runs = super::runs::MissingRuns::new(len);
    while let Some(run) = runs.next(|position| data[start + position * step].is_nan()) {
        for position in run.start..run.end {
            if let Some(selected) = run.nearest_source(position) {
                data[start + position * step] = data[start + selected * step];
            }
        }
    }
}

pub(super) fn fill_linear_numeric(data: &mut [f64], lines: &FillLines) {
    for line in lines.iter() {
        fill_linear_line(data, line.start, line.length, line.stride);
    }
}

pub(super) fn fill_linear_line(data: &mut [f64], start: usize, len: usize, step: usize) {
    let mut i = 0;
    while i < len {
        let idx = start + i * step;
        if !data[idx].is_nan() {
            i += 1;
            continue;
        }
        let run_start = i;
        while i < len && data[start + i * step].is_nan() {
            i += 1;
        }
        let run_end = i;
        let prev = (run_start > 0).then(|| data[start + (run_start - 1) * step]);
        let next = (run_end < len).then(|| data[start + run_end * step]);
        match (prev, next) {
            (Some(a), Some(b)) if !a.is_nan() && !b.is_nan() => {
                let span = (run_end - run_start + 1) as f64;
                for (offset, pos) in (run_start..run_end).enumerate() {
                    data[start + pos * step] =
                        stable::interpolation(a, b, (offset + 1) as f64 / span);
                }
            }
            (Some(a), _) if !a.is_nan() => {
                for pos in run_start..run_end {
                    data[start + pos * step] = a;
                }
            }
            (_, Some(b)) if !b.is_nan() => {
                for pos in run_start..run_end {
                    data[start + pos * step] = b;
                }
            }
            _ => {}
        }
    }
}
use super::lines::FillLines;

#[cfg(test)]
mod tests;
