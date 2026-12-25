//! The range of a stored field, read from the stored values once per saved result and kept.
use super::{amplitudes, drawn_value};
use crate::analysis::*;
use runmat_execution::Digest;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

/// Ranges kept. One is a few numbers and the field's name; the values are not kept.
const KEPT_RANGES: usize = 4096;

/// The smallest and largest value a view colours `selection` of a saved run by.
///
/// The first request reads the field, one stored block at a time. Requests that arrive meanwhile
/// wait for that read. Later ones reuse its result as long as the saved record is the same.
pub(in crate::analysis) fn drawn_range(
    run_id: &str,
    selection: &AnalysisFieldSelection,
) -> Result<(f64, f64), String> {
    // The snapshot of the result store comes before the lock of the range: a request never waits
    // for the store while another one waits for its range.
    storage::with_result_reads(|| {
        let record = storage::record_digest(run_id)?
            .ok_or_else(|| format!("no stored result has run id `{run_id}`"))?;
        let range = kept_range(record, selection)?;
        let mut range = range.lock().map_err(|_| POISONED.to_string())?;
        if range.is_none() {
            *range = Some(read_range(run_id, selection)?);
        }
        range.ok_or_else(|| POISONED.to_string())
    })
    .map_err(|error| error.to_string())?
}

const POISONED: &str = "field range lock poisoned";

type Range = Arc<Mutex<Option<(f64, f64)>>>;
/// The content digest of the saved record, the field, and its sample as text.
type Key = (Digest, String, String);

struct Ranges {
    entries: BTreeMap<Key, Range>,
    order: VecDeque<Key>,
}

static RANGES: Mutex<Ranges> = Mutex::new(Ranges {
    entries: BTreeMap::new(),
    order: VecDeque::new(),
});

/// The place of one range. Another result, field or sample has its own.
fn kept_range(record: Digest, selection: &AnalysisFieldSelection) -> Result<Range, String> {
    let sample = format!(
        "{:?} {:?}",
        selection.sample, selection.transient_sample_index
    );
    let key = (record, selection.field_id.clone(), sample);
    let mut ranges = RANGES.lock().map_err(|_| POISONED.to_string())?;
    if let Some(range) = ranges.entries.get(&key) {
        return Ok(range.clone());
    }
    if ranges.order.len() == KEPT_RANGES {
        if let Some(oldest) = ranges.order.pop_front() {
            ranges.entries.remove(&oldest);
        }
    }
    let range = Range::default();
    ranges.order.push_back(key.clone());
    ranges.entries.insert(key, range.clone());
    Ok(range)
}

fn read_range(run_id: &str, selection: &AnalysisFieldSelection) -> Result<(f64, f64), String> {
    #[cfg(test)]
    tests::note_read(run_id, selection);
    let field_id = &selection.field_id;
    let page = |offset, limit| {
        let options = AnalysisFieldRequestOptions {
            offset: Some(offset),
            limit: Some(limit),
        };
        match storage::load_field_values(run_id, selection, options)? {
            storage::AnalysisFieldPageLookup::Page(page) => Ok(page),
            _ => Err(format!("field '{field_id}' can't be read")),
        }
    };
    let layout = page(0, 1)?;
    let total = layout.total_count;
    let components = layout.descriptor.component_count.unwrap_or(1).max(1);
    let sets = total / components;
    let sets_per_entity = if layout.descriptor.location == AnalysisFieldLocation::Element {
        let elements = storage::load_render_tile_index(run_id)?
            .map(|index| index.volume_element_count)
            .filter(|&elements| elements > 0 && sets.is_multiple_of(elements));
        elements.map_or(1, |elements| (sets / elements).max(1))
    } else {
        1
    };
    let width = match layout.values {
        AnalysisFieldPageValues::Real(_) => 1,
        AnalysisFieldPageValues::ComplexInterleaved(_) => 2,
    };
    let block = runmat_analysis_fea::execution::DEFAULT_ANALYSIS_CHUNK_BYTES
        / (width * std::mem::size_of::<f64>());
    let entity = components * sets_per_entity;
    let mut range: Option<(f64, f64)> = None;
    let mut offset = 0;
    // The start of an entity whose rest lies in the next block.
    let mut open: Vec<f64> = Vec::new();
    while offset < total {
        let page = page(offset, block)?;
        if page.count == 0 || page.offset != offset || page.total_count != total {
            return Err(format!("field '{field_id}' page is incomplete"));
        }
        offset += page.count;
        match &page.values {
            AnalysisFieldPageValues::Real(values) => open.extend(values),
            AnalysisFieldPageValues::ComplexInterleaved(pairs) => open.extend(amplitudes(pairs)),
        }
        let whole = open.len() / entity * entity;
        for sets in open[..whole].chunks_exact(entity) {
            let value = drawn_value(sets, components);
            if !value.is_finite() {
                return Err(format!("field '{field_id}' has a non-finite value"));
            }
            let (minimum, maximum) = range.get_or_insert((value, value));
            *minimum = minimum.min(value);
            *maximum = maximum.max(value);
        }
        open.drain(..whole);
    }
    if !open.is_empty() {
        return Err(format!("field '{field_id}' page is incomplete"));
    }
    range.ok_or_else(|| format!("field '{field_id}' has no values"))
}

#[cfg(test)]
pub(in crate::analysis) mod tests;
