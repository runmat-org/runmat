use super::*;

pub(super) async fn interpolate_point(
    spec: &InterpolantSpec,
    values: &[f64],
    point: &[f64],
    series_offset: usize,
    work: &mut CubicWork<'_>,
) -> BuiltinResult<f64> {
    if spec.method == InterpMethod::Cubic && work.record() {
        work.flush().await?;
    }
    if point.iter().any(|value| value.is_nan()) {
        return Ok(f64::NAN);
    }
    if point_outside_grid(spec, point) {
        return extrapolate_point(spec, values, point, series_offset);
    }
    Ok(match spec.method {
        InterpMethod::Linear => interpolate_linear(spec, values, point, series_offset),
        InterpMethod::Cubic => interpolate_cubic(spec, values, point, series_offset, work).await?,
        InterpMethod::Nearest => interpolate_nearest(spec, values, point, series_offset),
        InterpMethod::Next => interpolate_step(spec, values, point[0], series_offset, true),
        InterpMethod::Previous => interpolate_step(spec, values, point[0], series_offset, false),
        InterpMethod::Pchip | InterpMethod::Spline | InterpMethod::Makima => {
            unreachable!("higher-order methods use evaluate_piecewise_interpolant")
        }
    })
}

pub(super) fn point_outside_grid(spec: &InterpolantSpec, point: &[f64]) -> bool {
    point.iter().enumerate().any(|(dim, coord)| {
        *coord < spec.grid_vectors[dim][0]
            || *coord > spec.grid_vectors[dim][spec.grid_vectors[dim].len() - 1]
    })
}

pub(super) fn extrapolate_point(
    spec: &InterpolantSpec,
    values: &[f64],
    point: &[f64],
    series_offset: usize,
) -> BuiltinResult<f64> {
    Ok(match spec.extrapolation {
        ExtrapolationMethod::None => f64::NAN,
        ExtrapolationMethod::Cubic => {
            return Err(unsupported(
                "cubic extrapolation outside the sample grid is not supported; choose 'none', 'nearest', or 'linear'",
            ));
        }
        ExtrapolationMethod::Linear => interpolate_linear(spec, values, point, series_offset),
        ExtrapolationMethod::Nearest => interpolate_nearest(spec, values, point, series_offset),
        ExtrapolationMethod::Next => interpolate_step(spec, values, point[0], series_offset, true),
        ExtrapolationMethod::Previous => {
            interpolate_step(spec, values, point[0], series_offset, false)
        }
        ExtrapolationMethod::Pchip | ExtrapolationMethod::Spline | ExtrapolationMethod::Makima => {
            unreachable!("piecewise extrapolation uses evaluate_piecewise_interpolant")
        }
    })
}

pub(super) fn is_piecewise_method(method: InterpMethod) -> bool {
    matches!(
        method,
        InterpMethod::Pchip | InterpMethod::Spline | InterpMethod::Makima
    )
}

pub(super) fn is_step_method(method: InterpMethod) -> bool {
    matches!(method, InterpMethod::Next | InterpMethod::Previous)
}

pub(super) fn is_step_extrapolation(method: ExtrapolationMethod) -> bool {
    matches!(
        method,
        ExtrapolationMethod::Next | ExtrapolationMethod::Previous
    )
}

/// Keys cubic-convolution weights for the four samples around a uniform cell.
/// `t` is the position from the left sample to the right sample of the cell.
pub(super) fn keys_cubic_cell_weights(t: f64) -> [f64; 4] {
    debug_assert!((0.0..=1.0).contains(&t));
    let u = 1.0 - t;
    [
        -0.5 * t * u * u,
        u * (1.0 + t - 1.5 * t * t),
        t * (1.0 + u - 1.5 * u * u),
        -0.5 * u * t * t,
    ]
}

#[derive(Clone, Copy, Default)]
struct CubicAxis {
    first: usize,
    stride: usize,
    weights: [f64; 4],
}

impl CubicAxis {
    fn at(grid: &[f64], coord: f64, stride: usize) -> Self {
        let (first, weights) =
            match grid.binary_search_by(|sample| sample.partial_cmp(&coord).unwrap()) {
                Ok(index) => (index, [1.0, 0.0, 0.0, 0.0]),
                Err(hi) => {
                    let lo = hi - 1;
                    let t = (coord - grid[lo]) / (grid[hi] - grid[lo]);
                    let [a, b, c, d] = keys_cubic_cell_weights(t);
                    // Fold Keys (1981), equations 19 and 25, into the
                    // weights. Each ghost sample is 3*edge - 3*next + third.
                    if lo == 0 {
                        (0, [b + 3.0 * a, c - 3.0 * a, d + a, 0.0])
                    } else if hi == grid.len() - 1 {
                        (lo - 1, [a + d, b - 3.0 * d, c + 3.0 * d, 0.0])
                    } else {
                        (lo - 1, [a, b, c, d])
                    }
                }
            };
        Self {
            first,
            stride,
            weights,
        }
    }
}

/// Check the invocation token within one N-D stencil and offer the owning
/// executor a turn when its work quantum is exhausted.
pub(super) struct CubicWork<'a> {
    owner: Option<(
        &'a crate::context::RuntimeContext,
        crate::execution::CpuCooperationBudget,
    )>,
    pending: u64,
    limit: u64,
}

impl<'a> CubicWork<'a> {
    const MAX_TAPS_BETWEEN_CHECKS: u64 = 512;

    pub(super) fn new(runtime: Option<&'a crate::context::RuntimeContext>) -> Self {
        Self::with_owner(runtime.map(|runtime| (runtime, runtime.cpu_cooperation())))
    }

    fn with_owner(
        owner: Option<(
            &'a crate::context::RuntimeContext,
            crate::execution::CpuCooperationBudget,
        )>,
    ) -> Self {
        let limit = owner
            .as_ref()
            .map_or(Self::MAX_TAPS_BETWEEN_CHECKS, |(_, budget)| {
                Self::limit(budget)
            });
        Self {
            owner,
            pending: 0,
            limit,
        }
    }

    #[cfg(test)]
    pub(super) fn with_test_budget(
        runtime: &'a crate::context::RuntimeContext,
        budget: crate::execution::CpuCooperationBudget,
    ) -> Self {
        Self::with_owner(Some((runtime, budget)))
    }

    fn limit(budget: &crate::execution::CpuCooperationBudget) -> u64 {
        budget
            .remaining_until_turn()
            .map_or(Self::MAX_TAPS_BETWEEN_CHECKS, |remaining| {
                remaining.get().min(Self::MAX_TAPS_BETWEEN_CHECKS)
            })
    }

    fn record(&mut self) -> bool {
        if self.owner.is_none() {
            return false;
        }
        self.pending += 1;
        self.pending == self.limit
    }

    pub(super) async fn flush(&mut self) -> BuiltinResult<()> {
        if let Some((runtime, budget)) = &mut self.owner {
            budget
                .checkpoint(self.pending)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(Some(*runtime)))?;
            require_cubic_workspace(Some(*runtime))?;
            self.pending = 0;
            self.limit = Self::limit(budget);
        }
        Ok(())
    }
}

async fn interpolate_cubic(
    spec: &InterpolantSpec,
    values: &[f64],
    point: &[f64],
    series_offset: usize,
    work: &mut CubicWork<'_>,
) -> BuiltinResult<f64> {
    // At four or more samples per axis, a grid whose size fits usize cannot
    // have more axes than this. Keep per-point stencil storage on the stack.
    const MAX_RANK: usize = (usize::BITS as usize - 1) / 2;
    let mut axes = [CubicAxis::default(); MAX_RANK];
    let mut stride = 1;
    for ((axis, grid), &coordinate) in axes.iter_mut().zip(&spec.grid_vectors).zip(point) {
        *axis = CubicAxis::at(grid, coordinate, stride);
        stride *= grid.len();
    }
    let mut frames = [CubicFrame::default(); MAX_RANK];
    let outer = point.len() - 1;
    let mut depth = outer;
    frames[depth].offset = series_offset;
    loop {
        let axis = axes[depth];
        let frame = &mut frames[depth];
        if let Some((index, weight)) = frame.next_tap(axis) {
            let offset = frame.offset + (axis.first + index) * axis.stride;
            if depth == 0 {
                frame.append(values[offset] * weight);
            } else {
                depth -= 1;
                frames[depth] = CubicFrame {
                    offset,
                    parent_weight: weight,
                    ..CubicFrame::default()
                };
            }
            if work.record() {
                work.flush().await?;
            }
        } else {
            let value = frame
                .sum
                .expect("a cubic stencil contains a nonzero weight");
            if depth == outer {
                return Ok(value);
            }
            let weighted = value * frame.parent_weight;
            depth += 1;
            frames[depth].append(weighted);
        }
    }
}

/// One axis in the same separable reduction order as recursive evaluation.
/// The owned stack can pause between taps of a single query.
#[derive(Clone, Copy, Default)]
struct CubicFrame {
    offset: usize,
    next: usize,
    parent_weight: f64,
    sum: Option<f64>,
}

impl CubicFrame {
    fn next_tap(&mut self, axis: CubicAxis) -> Option<(usize, f64)> {
        while let Some(&weight) = axis.weights.get(self.next) {
            let index = self.next;
            self.next += 1;
            if weight != 0.0 {
                return Some((index, weight));
            }
        }
        None
    }

    fn append(&mut self, value: f64) {
        self.sum = Some(self.sum.map_or(value, |previous| previous + value));
    }
}

pub(super) fn evaluate_piecewise_scalar(
    spec: &InterpolantSpec,
    values: &[f64],
    pp: &PiecewisePolynomial,
    coord: f64,
    series_offset: usize,
) -> f64 {
    if coord.is_nan() {
        return f64::NAN;
    }
    let grid = &spec.grid_vectors[0];
    let in_range = coord >= grid[0] && coord <= grid[grid.len() - 1];
    if !in_range {
        match spec.extrapolation {
            ExtrapolationMethod::None => return f64::NAN,
            ExtrapolationMethod::Cubic => {
                unreachable!("cubic extrapolation requires cubic interpolation")
            }
            ExtrapolationMethod::Nearest => {
                let idx = if coord < grid[0] { 0 } else { grid.len() - 1 };
                return values[series_offset + idx];
            }
            ExtrapolationMethod::Next => {
                return interpolate_step(spec, values, coord, series_offset, true);
            }
            ExtrapolationMethod::Previous => {
                return interpolate_step(spec, values, coord, series_offset, false);
            }
            ExtrapolationMethod::Linear => {
                return interpolate_linear(spec, values, &[coord], series_offset);
            }
            ExtrapolationMethod::Pchip
            | ExtrapolationMethod::Spline
            | ExtrapolationMethod::Makima => {}
        }
    }
    eval_pp_scalar(pp, 0, coord, &Extrapolation::Extrapolate)
}

pub(super) fn interpolate_linear(
    spec: &InterpolantSpec,
    values: &[f64],
    point: &[f64],
    series_offset: usize,
) -> f64 {
    let mut brackets = Vec::with_capacity(point.len());
    for (dim, &coord) in point.iter().enumerate() {
        let Some(bracket) = bracket_for_linear(&spec.grid_vectors[dim], coord, spec.extrapolation)
        else {
            return f64::NAN;
        };
        brackets.push(bracket);
    }
    if brackets.len() >= usize::BITS as usize {
        return f64::NAN;
    }
    let corners = 1usize << brackets.len();
    let mut acc = 0.0;
    for corner in 0..corners {
        let mut weight = 1.0;
        let mut subs = Vec::with_capacity(brackets.len());
        for (dim, bracket) in brackets.iter().enumerate() {
            if (corner >> dim) & 1 == 0 {
                weight *= 1.0 - bracket.t;
                subs.push(bracket.lo);
            } else {
                weight *= bracket.t;
                subs.push(bracket.hi);
            }
        }
        acc += weight * values[series_offset + column_major_offset(&subs, spec.values.shape())];
    }
    acc
}

pub(super) fn bracket_for_linear(
    grid: &[f64],
    coord: f64,
    extrapolation: ExtrapolationMethod,
) -> Option<Bracket> {
    if coord < grid[0] || coord > grid[grid.len() - 1] {
        match extrapolation {
            ExtrapolationMethod::None => return None,
            ExtrapolationMethod::Nearest => {
                let idx = if coord < grid[0] { 0 } else { grid.len() - 1 };
                return Some(Bracket {
                    lo: idx,
                    hi: idx,
                    t: 0.0,
                });
            }
            _ => {}
        }
    }
    let lo = if coord <= grid[0] {
        0
    } else if coord >= grid[grid.len() - 1] {
        grid.len() - 2
    } else {
        match grid.binary_search_by(|probe| probe.partial_cmp(&coord).unwrap()) {
            Ok(idx) => {
                return Some(Bracket {
                    lo: idx,
                    hi: idx,
                    t: 0.0,
                })
            }
            Err(idx) => idx - 1,
        }
    };
    let hi = lo + 1;
    let t = (coord - grid[lo]) / (grid[hi] - grid[lo]);
    Some(Bracket { lo, hi, t })
}

pub(super) fn interpolate_nearest(
    spec: &InterpolantSpec,
    values: &[f64],
    point: &[f64],
    series_offset: usize,
) -> f64 {
    let mut subs = Vec::with_capacity(point.len());
    for (dim, &coord) in point.iter().enumerate() {
        let Some(idx) = nearest_index(&spec.grid_vectors[dim], coord, spec.extrapolation) else {
            return f64::NAN;
        };
        subs.push(idx);
    }
    values[series_offset + column_major_offset(&subs, spec.values.shape())]
}

pub(super) fn nearest_index(
    grid: &[f64],
    coord: f64,
    extrapolation: ExtrapolationMethod,
) -> Option<usize> {
    if coord < grid[0] {
        return (extrapolation != ExtrapolationMethod::None).then_some(0);
    }
    if coord > grid[grid.len() - 1] {
        return (extrapolation != ExtrapolationMethod::None).then_some(grid.len() - 1);
    }
    match grid.binary_search_by(|probe| probe.partial_cmp(&coord).unwrap()) {
        Ok(idx) => Some(idx),
        Err(idx) => {
            let lo = idx - 1;
            let hi = idx;
            if coord - grid[lo] < grid[hi] - coord {
                Some(lo)
            } else {
                Some(hi)
            }
        }
    }
}

pub(super) fn interpolate_step(
    spec: &InterpolantSpec,
    values: &[f64],
    coord: f64,
    series_offset: usize,
    next: bool,
) -> f64 {
    let grid = &spec.grid_vectors[0];
    if coord < grid[0] || coord > grid[grid.len() - 1] {
        if spec.extrapolation == ExtrapolationMethod::None {
            return f64::NAN;
        }
        let idx = if coord < grid[0] { 0 } else { grid.len() - 1 };
        return values[series_offset + idx];
    }
    let idx = match grid.binary_search_by(|probe| probe.partial_cmp(&coord).unwrap()) {
        Ok(idx) => idx,
        Err(idx) if next => idx,
        Err(idx) => idx.saturating_sub(1),
    };
    values[series_offset + idx.min(grid.len() - 1)]
}

pub(super) fn column_major_offset(subs: &[usize], shape: &[usize]) -> usize {
    let mut stride = 1usize;
    let mut offset = 0usize;
    for (dim, &sub) in subs.iter().enumerate() {
        offset += sub * stride;
        stride *= shape.get(dim).copied().unwrap_or(1);
    }
    offset
}

pub(super) fn unravel_column_major(mut linear: usize, shape: &[usize]) -> Vec<usize> {
    shape
        .iter()
        .map(|&dim| {
            let sub = if dim == 0 { 0 } else { linear % dim };
            if dim > 0 {
                linear /= dim;
            }
            sub
        })
        .collect()
}

pub(super) fn interp_method_name(method: InterpMethod) -> &'static str {
    match method {
        InterpMethod::Linear => "linear",
        InterpMethod::Cubic => "cubic",
        InterpMethod::Nearest => "nearest",
        InterpMethod::Next => "next",
        InterpMethod::Previous => "previous",
        InterpMethod::Pchip => "pchip",
        InterpMethod::Spline => "spline",
        InterpMethod::Makima => "makima",
    }
}

pub(super) fn extrap_method_name(method: ExtrapolationMethod) -> &'static str {
    match method {
        ExtrapolationMethod::Linear => "linear",
        ExtrapolationMethod::Cubic => "cubic",
        ExtrapolationMethod::Nearest => "nearest",
        ExtrapolationMethod::Next => "next",
        ExtrapolationMethod::Previous => "previous",
        ExtrapolationMethod::Pchip => "pchip",
        ExtrapolationMethod::Spline => "spline",
        ExtrapolationMethod::Makima => "makima",
        ExtrapolationMethod::None => "none",
    }
}
