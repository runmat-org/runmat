//! What a reader says when a field has several samples and the request names none.
use runmat_analysis_fea::results::field::RecoveredFieldSample;

/// The refusal of a request for `field_id` that names none of its `samples`: how many there are
/// and of which kind. The app, the command line and scripts all show this sentence, and not
/// each of them can name a sample, so it names no option.
pub(in crate::analysis) fn refusal(field_id: &str, samples: &[RecoveredFieldSample]) -> String {
    let all = |kind: fn(&RecoveredFieldSample) -> bool| samples.iter().all(kind);
    let (place, kind) = if all(|sample| matches!(sample, RecoveredFieldSample::FrequencyHertz(_))) {
        ("at", "frequencies")
    } else if all(|sample| matches!(sample, RecoveredFieldSample::ModeIndex(_))) {
        ("for", "modes")
    } else if all(|sample| matches!(sample, RecoveredFieldSample::TimeSeconds(_))) {
        ("at", "times")
    } else if all(|sample| matches!(sample, RecoveredFieldSample::LoadFactor(_))) {
        ("at", "load factors")
    } else {
        ("for", "states")
    };
    let count = samples.len();
    format!(
        "FEA field '{field_id}' has values {place} {count} {kind}; only one can be shown at a time"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refusal_counts_the_samples_and_names_their_kind() {
        use RecoveredFieldSample::*;
        let said = |samples: &[RecoveredFieldSample]| refusal("structural.stress", samples);
        let expected = |values: &str| {
            format!(
                "FEA field 'structural.stress' has values {values}; only one can be shown at a time"
            )
        };
        let frequencies = [80.0, 90.0, 100.0].map(FrequencyHertz);
        assert_eq!(said(&frequencies), expected("at 3 frequencies"));
        assert_eq!(said(&[1, 2].map(ModeIndex)), expected("for 2 modes"));
        assert_eq!(said(&[0.0, 0.5].map(TimeSeconds)), expected("at 2 times"));
        assert_eq!(
            said(&[0.5, 1.0].map(LoadFactor)),
            expected("at 2 load factors")
        );
        assert_eq!(said(&[TimeSeconds(0.5), Final]), expected("for 2 states"));
    }
}
