use super::*;

#[test]
fn nearest_sources_use_original_boundaries_and_previous_on_ties() {
    let missing = [true, false, true, true, true, false, true];
    let mut runs = MissingRuns::new(missing.len());
    let mut sources = Vec::new();
    while let Some(run) = runs.next(|index| missing[index]) {
        sources.extend((run.start..run.end).map(|index| run.nearest_source(index)));
    }
    assert_eq!(sources, vec![Some(1), Some(1), Some(1), Some(5), Some(5)]);
}

#[test]
fn long_missing_run_is_scanned_linearly_and_all_missing_has_no_source() {
    let length = 10_000;
    let mut calls = 0;
    let mut runs = MissingRuns::new(length);
    let run = runs
        .next(|_| {
            calls += 1;
            true
        })
        .unwrap();
    assert_eq!((run.start, run.end), (0, length));
    assert_eq!(run.nearest_source(0), None);
    assert_eq!(run.nearest_source(length - 1), None);
    assert!(runs
        .next(|_| panic!("terminal cursor must not inspect data"))
        .is_none());
    assert_eq!(calls, length + 1);
    assert!(MissingRuns::new(0).next(|_| panic!("empty line")).is_none());
}
