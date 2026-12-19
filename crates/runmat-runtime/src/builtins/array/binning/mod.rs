pub mod discretize;
pub(crate) mod interval;
pub(crate) mod numeric;

// Start with two significant digits in the width. Refine the decimal grid
// if rounding would leave an outer bin empty. Keep the enclosing interpolation
// for ranges where a decimal grid loses precision or overflows.
pub(crate) fn rounded_edges(min: f64, max: f64, bins: usize) -> Option<Vec<f64>> {
    let width = (max - min) / bins as f64;
    if !width.is_normal() {
        return None;
    }
    let mut unit = 10f64.powi(width.log10().floor() as i32 - 1);
    for _ in 0..9 {
        let first = (min / unit).floor();
        let step = ((max / unit - first) / bins as f64).ceil();
        let edge = |i: usize| (first + step * i as f64) * unit;
        let last = edge(bins);
        if edge(0).is_finite()
            && last.is_finite()
            && edge(0) <= min
            && last >= max
            && edge(1) > min
            && edge(bins - 1) < max
            && first.abs().max((first + step * bins as f64).abs()) < 2f64.powi(52)
        {
            let mut edges = Vec::new();
            edges.try_reserve_exact(bins.checked_add(1)?).ok()?;
            edges.extend((0..=bins).map(edge));
            return Some(edges);
        }
        unit /= 10.0;
    }
    None
}
