//! The range of a shown component over every stored value, for a component the run's stored plot
//! ranges (scalars and norms) don't cover.
use super::FieldData;
use std::collections::VecDeque;
use std::sync::Mutex;

/// Ranges kept: a camera move redraws the same component, and a run's results don't change.
const KEPT_RANGES: usize = 32;

#[derive(Clone, Debug, PartialEq)]
struct RangeKey {
    run_id: String,
    field_id: String,
    title: String,
    value_count: usize,
    /// The state of a frequency study the values belong to.
    frequency: Option<u64>,
    /// The stored range of the same field, which changes with its values.
    stored: Option<[u64; 2]>,
}

static RANGES: Mutex<VecDeque<(RangeKey, (f64, f64))>> = Mutex::new(VecDeque::new());

/// The lowest and highest value of `field`'s shown component over every stored value set: the
/// numbers `fea.results_extrema` returns. Where an element holds several sets the surface shows
/// their mean, which lies inside this range.
pub(super) fn component_range(
    run_id: &str,
    field: &FieldData,
    stored: Option<(f64, f64)>,
) -> Result<(f64, f64), String> {
    let key = RangeKey {
        run_id: run_id.into(),
        field_id: field.label.clone(),
        title: field.shown.title(),
        value_count: field.value_count,
        frequency: field.frequency_hz.map(f64::to_bits),
        stored: stored.map(|(low, high)| [low.to_bits(), high.to_bits()]),
    };
    let kept = |ranges: &VecDeque<(RangeKey, (f64, f64))>| {
        ranges
            .iter()
            .find(|(candidate, _)| *candidate == key)
            .map(|(_, range)| *range)
    };
    if let Some(range) = RANGES.lock().ok().and_then(|ranges| kept(&ranges)) {
        return Ok(range);
    }
    let range = scan(field)?;
    if let Ok(mut ranges) = RANGES.lock() {
        if ranges.len() == KEPT_RANGES {
            ranges.pop_front();
        }
        ranges.push_back((key, range));
    }
    Ok(range)
}

/// What a component of a mode shape is drawn against.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ModeScale {
    /// The shape's peak: its largest displacement magnitude, or for a stress recovered from it its
    /// largest von Mises stress. The legend reads 1 there.
    pub(super) peak: f64,
    /// The drawn range. It spans the peak on both sides of zero whatever the component reaches, so
    /// a direction the mode doesn't move in is drawn as zero and not as its rounding noise.
    pub(super) range: (f64, f64),
}

/// The scale of the component `field` shows of a mode shape. `whole` is the same field shown by its
/// default number, and `stored` the run's stored range of it.
pub(super) fn mode_scale(
    run_id: &str,
    field: &FieldData,
    whole: &FieldData,
    stored: Option<(f64, f64)>,
) -> Result<ModeScale, String> {
    let peak = match stored.filter(|_| whole.shown.is_stored_range()) {
        Some((_, largest)) => largest,
        None => component_range(run_id, whole, stored)?.1,
    };
    let (low, high) = component_range(run_id, field, stored)?;
    // A principal stress can exceed the von Mises stress.
    let reach = peak.max(high).max(-low);
    let low = if field.shown.signed() { -reach } else { 0.0 };
    Ok(ModeScale {
        peak,
        range: (low, reach),
    })
}

fn scan(field: &FieldData) -> Result<(f64, f64), String> {
    let set = field.components;
    let per_read = (super::FIELD_PAGE_VALUES / set).max(1) * set;
    let (mut minimum, mut maximum) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut start = 0;
    while start < field.value_count {
        let values = field.range(start, per_read.min(field.value_count - start))?;
        for stored in values.chunks_exact(set) {
            let value = field.shown.value(stored);
            if !value.is_finite() {
                return Err(format!("field '{}' has a non-finite value", field.label));
            }
            minimum = minimum.min(value);
            maximum = maximum.max(value);
        }
        start += values.len();
    }
    Ok((minimum, maximum))
}
