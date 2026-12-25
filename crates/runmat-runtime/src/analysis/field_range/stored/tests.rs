use super::*;
use runmat_analysis_fea::results::field::RecoveredFieldSample;

/// One read of a whole field: run, field and sample.
pub(in crate::analysis) type FieldRead = (String, String, Option<RecoveredFieldSample>);

static READS: Mutex<Vec<FieldRead>> = Mutex::new(Vec::new());

pub(super) fn note_read(run_id: &str, selection: &AnalysisFieldSelection) {
    let read = (
        run_id.to_string(),
        selection.field_id.clone(),
        selection.sample,
    );
    READS.lock().unwrap().push(read);
}

/// The reads of whole fields `work` makes to find ranges.
pub(in crate::analysis) fn reads_during(work: impl FnOnce()) -> Vec<FieldRead> {
    READS.lock().unwrap().clear();
    work();
    std::mem::take(&mut *READS.lock().unwrap())
}

/// Forgets every range, as in a new process.
pub(in crate::analysis) fn forget_ranges() {
    let mut ranges = RANGES.lock().unwrap();
    ranges.entries.clear();
    ranges.order.clear();
}

#[test]
fn ranges_are_kept_apart_by_result_field_and_sample_and_do_not_grow_without_bound() {
    let _guard = crate::analysis::tests::analysis_test_guard();
    forget_ranges();
    let [first, second] = ["first", "second"].map(Digest::sha256);
    let of = |field: &str, hertz: f64| {
        let sample = Some(RecoveredFieldSample::FrequencyHertz(hertz));
        AnalysisFieldSelection::new(field, sample)
    };
    let range = kept_range(first, &of("a", 1.0)).unwrap();
    assert!(Arc::ptr_eq(
        &range,
        &kept_range(first, &of("a", 1.0)).unwrap()
    ));
    for (record, selection) in [
        (second, of("a", 1.0)),
        (first, of("b", 1.0)),
        (first, of("a", 1.0f64.next_up())),
        (first, AnalysisFieldSelection::new("a", None)),
    ] {
        assert!(!Arc::ptr_eq(
            &range,
            &kept_range(record, &selection).unwrap()
        ));
    }
    for index in 0..KEPT_RANGES + 10 {
        kept_range(second, &of("c", index as f64)).unwrap();
    }
    let ranges = RANGES.lock().unwrap();
    assert_eq!(ranges.entries.len(), KEPT_RANGES);
    assert_eq!(ranges.order.len(), KEPT_RANGES);
}
