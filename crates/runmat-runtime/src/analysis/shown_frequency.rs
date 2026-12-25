//! The frequency a view shows of a frequency study's field when the request names none.
//!
//! The picture, its legend, the extremes and the probe all take their frequency here, so they
//! always speak of the same one. A caller that pages raw values names its frequency itself.
use super::*;
use runmat_analysis_fea::results::field::RecoveredFieldSample;

/// The candidate with the largest peak, and that peak; the first one of equal peaks. This is
/// the frequency of a sweep a view shows: its resonant response.
pub fn largest_peak<T, E>(
    candidates: impl IntoIterator<Item = T>,
    mut peak: impl FnMut(&T) -> Result<f64, E>,
) -> Result<Option<(T, f64)>, E> {
    let mut best: Option<(T, f64)> = None;
    for candidate in candidates {
        let value = peak(&candidate)?;
        if best.as_ref().is_none_or(|(_, largest)| value > *largest) {
            best = Some((candidate, value));
        }
    }
    Ok(best)
}

/// Whether reading one place of a frequency study's field, with no component named, gives the
/// number a view colours that place by. It does for one value set per node or element that is a
/// scalar or a vector. A tensor is coloured by the root of its summed squares, which no
/// component names: it is shown at no frequency until a request can say what it wants to see.
pub(in crate::analysis) fn reads_as_drawn(
    run_id: &str,
    location: AnalysisFieldLocation,
    components: usize,
    value_count: usize,
) -> Result<bool, String> {
    if !matches!(components, 1 | 3) {
        return Ok(false);
    }
    Ok(match location {
        AnalysisFieldLocation::Node => true,
        AnalysisFieldLocation::Element => storage::load_render_tile_index(run_id)?
            .is_some_and(|index| index.volume_element_count == value_count / components),
        _ => false,
    })
}

/// The selection a view reads `field_id` with: at the frequency where the drawn field is
/// largest in a frequency study, and without a sample in every other run. A field that
/// [`reads_as_drawn`] refuses keeps no sample too; its reader then asks for one.
///
/// The first request reads the field at every frequency; [`field_range`] keeps the ranges, so
/// later ones read nothing.
pub(in crate::analysis) fn shown_selection(
    run_id: &str,
    field_id: &str,
) -> Result<AnalysisFieldSelection, String> {
    storage::with_result_reads(|| choose(run_id, field_id)).map_err(|error| error.to_string())?
}

fn choose(run_id: &str, field_id: &str) -> Result<AnalysisFieldSelection, String> {
    // An empty page tells the samples of the field without reading a value.
    let describe = |selection: &AnalysisFieldSelection| {
        let nothing = AnalysisFieldRequestOptions {
            offset: Some(0),
            limit: Some(0),
        };
        storage::load_field_page(run_id, selection, nothing)
    };
    let unnamed = AnalysisFieldSelection::new(field_id, None);
    let samples = match describe(&unnamed)? {
        storage::AnalysisFieldPageLookup::SampleSelectionRequired(samples) => samples,
        // One sample, or none: every reader finds it without a name.
        _ => return Ok(unnamed),
    };
    let at = |sample| AnalysisFieldSelection::new(field_id, Some(sample));
    let sampled_by_frequency = samples
        .iter()
        .all(|sample| matches!(sample, RecoveredFieldSample::FrequencyHertz(_)));
    let Some(&first) = samples.first().filter(|_| sampled_by_frequency) else {
        return Ok(unnamed);
    };
    let field = match describe(&at(first))? {
        storage::AnalysisFieldPageLookup::Page(page) => page,
        // An acoustic sweep lists its samples before it looks for the field.
        _ => return Ok(at(first)),
    };
    let components = field.descriptor.component_count.unwrap_or(1).max(1);
    let location = field.descriptor.location;
    if !reads_as_drawn(run_id, location, components, field.total_count)? {
        return Ok(unnamed);
    }
    let largest = largest_peak(samples, |&sample| {
        field_range::drawn_range(run_id, &at(sample)).map(|(_, maximum)| maximum)
    })?;
    Ok(largest.map_or(unnamed, |(sample, _)| at(sample)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_largest_peak_is_the_first_of_equal_ones() {
        let peaks = [1.0, 3.0, 3.0, 2.0];
        let largest = largest_peak(0..4, |&index| Ok::<_, String>(peaks[index]));
        assert_eq!(largest, Ok(Some((1, 3.0))));
        let failed = largest_peak(0..4, |_| Err::<f64, _>("unreadable"));
        assert_eq!(failed, Err("unreadable"));
        assert_eq!(largest_peak([0; 0], |_| Ok::<_, String>(1.0)), Ok(None));
    }
}
